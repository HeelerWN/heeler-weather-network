//! Live NOAA GOES-19 (GOES-East) ABI Satellite + GLM Total Lightning + Active Fire Hotspot Service.
//!
//! Invokes `backend/goes_worker.py` (100% FOSS zero-quota NOAA AWS Open Data `noaa-goes19`,
//! 0 MB GPU VRAM, ~2.5s wall time, 1-slot semaphore, 45s `kill_on_drop` timeout, 5-min SQLite
//! cache `goes19_arkansas:v1` + 45-min stale fallback + autonomous scheduler pre-warming).
//!
//! Provides:
//! - Crisp Web-Mercator satellite overlays (`IR Tops`, `Daytime Visible`, `Fog/Low Stratus BTD`)
//! - Real-time 5-minute GLM total lightning flashes + lightning-jump detection
//! - Verified active GOES-19 wildfire thermal hotspots (`ABI-L2-FDCC`)
//! - Compact 32x32 Arkansas cloud/IR/fog grid for Hours 1–6 daytime cloud/fog temperature
//!   nudging and live `heeler-met:14b-v4` satellite briefing context.

use crate::cache::CacheStore;
use anyhow::{anyhow, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use tokio::process::Command;
use tokio::sync::Semaphore;
use tracing::{info, warn};

const GOES_CACHE_KEY: &str = "goes19_arkansas:v2";
const GOES_TTL_SECS: i64 = 280; // 4m40s (<300s scheduler interval to avoid phase-slip skips)
const GOES_MAX_STALE_SECS: i64 = 2700; // 45-minute cap on stale fallback

const DOM_SOUTH: f64 = 32.29;
const DOM_NORTH: f64 = 37.21;
const DOM_WEST: f64 = -95.52;
const DOM_EAST: f64 = -88.79;

static GOES_SEM: OnceLock<Semaphore> = OnceLock::new();

fn goes_semaphore() -> &'static Semaphore {
    GOES_SEM.get_or_init(|| Semaphore::new(1))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesOverlays {
    pub ir_url: String,
    pub fog_url: Option<String>,
    pub vis_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ci_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesTimelineFrame {
    pub scan_time_utc: String,
    pub scan_label_ct: String,
    pub ir_url: String,
    pub fog_url: Option<String>,
    pub vis_url: Option<String>,
    #[serde(default)]
    pub is_daytime: bool,
    #[serde(default)]
    pub lightning_points: Vec<GoesLightningPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesLightningJumpCell {
    pub lat: f64,
    pub lon: f64,
    pub rate_fpm: f64,
    pub sigma: f64,
    pub nearest_hub: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesPreRadarCiHotspot {
    pub lat: f64,
    pub lon: f64,
    pub prob_pct: f64,
    pub tb13_c: f64,
    pub cooling_15m_c: f64,
    pub nearest_hub: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesSummary {
    pub min_cloud_top_c: f64,
    pub cold_top_coverage_pct: f64,
    pub overshooting_top_pct: f64,
    pub max_15m_cooling_c: f64,
    pub convective_initiation_pct: f64,
    #[serde(default)]
    pub pre_radar_ci_max_pct: f64,
    #[serde(default)]
    pub pre_radar_ci_cells: usize,
    pub fog_stratus_coverage_pct: f64,
    pub statewide_cloud_pct: f64,
    pub glm_flashes_5m: usize,
    pub glm_flashes_prior_5m: usize,
    pub lightning_jump: bool,
    #[serde(default)]
    pub lightning_jump_cells: Vec<GoesLightningJumpCell>,
    #[serde(default)]
    pub ci_hotspots: Vec<GoesPreRadarCiHotspot>,
    pub fire_hotspot_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesLightningPoint {
    pub lat: f64,
    pub lon: f64,
    pub energy_fj: f64,
    pub age_min: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesFireHotspot {
    pub lat: f64,
    pub lon: f64,
    pub frp_mw: Option<f64>,
    pub temp_f: Option<f64>,
    pub confidence: String,
    pub mask_code: i32,
    pub nearest_hub: String,
    #[serde(default)]
    pub persistent_frames: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesResponse {
    pub satellite: String,
    pub source: String,
    pub scan_time_utc: String,
    pub scan_label_ct: String,
    pub generated_utc: String,
    pub is_daytime: bool,
    pub sun_elevation_deg: f64,
    pub bounds: [[f64; 2]; 2],
    pub domain_bounds: [[f64; 2]; 2],
    pub overlays: GoesOverlays,
    #[serde(default)]
    pub frames: Vec<GoesTimelineFrame>,
    pub summary: GoesSummary,
    pub lightning_points: Vec<GoesLightningPoint>,
    pub fire_hotspots: Vec<GoesFireHotspot>,
    pub grid_size: usize,
    #[serde(default)]
    pub grid_ir_c: Vec<f64>,
    #[serde(default)]
    pub grid_btd_c: Vec<f64>,
    #[serde(default)]
    pub grid_vis_albedo: Vec<f64>,
    #[serde(default)]
    pub grid_cloud_pct: Vec<f64>,
    #[serde(default)]
    pub grid_ci_prob_pct: Vec<f64>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct GoesPointSample {
    pub ir_c: f64,
    pub btd_c: f64,
    pub vis_albedo: f64,
    pub cloud_pct: f64,
    pub nearby_glm_flashes: usize,
}

impl GoesResponse {
    /// Age of the satellite scan in minutes (None if unparseable).
    pub fn scan_age_minutes(&self) -> Option<f64> {
        let dt = DateTime::parse_from_rfc3339(&self.scan_time_utc).ok()?;
        let age = (Utc::now() - dt.with_timezone(&Utc)).num_seconds() as f64 / 60.0;
        Some(age.max(0.0))
    }

    /// Bilinearly sample GOES-19 IR, Fog/Stratus BTD, Visible Albedo, Cloud %, and nearby
    /// GLM lightning (within ~25 mi) at any `(lat, lon)` inside the Arkansas + 50-mile domain.
    pub fn sample_point(&self, lat: f64, lon: f64) -> Option<GoesPointSample> {
        let n = self.grid_size;
        if n < 2
            || self.grid_ir_c.len() < n * n
            || self.grid_btd_c.len() < n * n
            || self.grid_cloud_pct.len() < n * n
        {
            return None;
        }
        if !(DOM_SOUTH..=DOM_NORTH).contains(&lat) || !(DOM_WEST..=DOM_EAST).contains(&lon) {
            return None;
        }
        let rf = ((DOM_NORTH - lat) / (DOM_NORTH - DOM_SOUTH) * (n - 1) as f64).clamp(0.0, (n - 1) as f64);
        let cf = ((lon - DOM_WEST) / (DOM_EAST - DOM_WEST) * (n - 1) as f64).clamp(0.0, (n - 1) as f64);
        let r0 = (rf.floor() as usize).min(n - 2);
        let c0 = (cf.floor() as usize).min(n - 2);
        let dr = rf - r0 as f64;
        let dc = cf - c0 as f64;

        let bilerp = |arr: &[f64]| -> f64 {
            let v00 = arr[r0 * n + c0];
            let v01 = arr[r0 * n + (c0 + 1)];
            let v10 = arr[(r0 + 1) * n + c0];
            let v11 = arr[(r0 + 1) * n + (c0 + 1)];
            (1.0 - dr) * ((1.0 - dc) * v00 + dc * v01) + dr * ((1.0 - dc) * v10 + dc * v11)
        };

        let vis_albedo = if self.grid_vis_albedo.len() >= n * n {
            bilerp(&self.grid_vis_albedo)
        } else {
            -1.0
        };

        // Count GLM flashes within ~25 miles (~0.36° lat / ~0.44° lon)
        let cos_lat = lat.to_radians().cos().max(0.2);
        let nearby_glm = self
            .lightning_points
            .iter()
            .filter(|p| {
                let dlat = (p.lat - lat) * 69.0;
                let dlon = (p.lon - lon) * 69.0 * cos_lat;
                (dlat * dlat + dlon * dlon) <= 25.0 * 25.0
            })
            .count();

        Some(GoesPointSample {
            ir_c: bilerp(&self.grid_ir_c),
            btd_c: bilerp(&self.grid_btd_c),
            vis_albedo,
            cloud_pct: bilerp(&self.grid_cloud_pct),
            nearby_glm_flashes: nearby_glm,
        })
    }

    /// Estimate Hours 1–6 daytime temperature nudge (°F) when live GOES-19 satellite imagery
    /// reveals stubborn low stratus/fog or unexpected full sun contradicting model cloud cover.
    ///
    /// Strictly gated:
    /// - Returns `0.0` at night or low sun (`sun_elevation_deg < 10°`)
    /// - Returns `0.0` if satellite scan is older than 30 minutes
    /// - Bounded to `[-2.5°F, +2.0°F]` so it gently corrects fog/stratus busts without overriding fronts.
    pub fn daytime_cloud_temp_nudge_f(&self, lat: f64, lon: f64, model_cloud_pct: f64) -> f64 {
        if !self.is_daytime || self.sun_elevation_deg < 10.0 {
            return 0.0;
        }
        if self.scan_age_minutes().unwrap_or(99.0) > 30.0 {
            return 0.0;
        }
        let Some(pt) = self.sample_point(lat, lon) else {
            return 0.0;
        };

        // Scale solar heating sensitivity by sun elevation (10° -> 0.45, 35°+ -> 1.0)
        // Daytime liquid fog/stratus has NEGATIVE (T13 - T7) BTD due to 3.9 µm solar reflection!
        let sun_scale = ((self.sun_elevation_deg - 5.0) / 30.0).clamp(0.4, 1.0);
        let is_fog_or_stratus = if self.is_daytime {
            pt.btd_c <= -3.5 && pt.ir_c > -15.0 && pt.vis_albedo >= 0.42
        } else {
            pt.btd_c >= 1.8 && pt.ir_c > -22.0
        };

        // Case 1: Stubborn overcast / valley fog / thick stratus where model expects mostly sunny
        // Guard against winter snowpack false positives: snowpack sits near -5°C..+2°C with weak BTD,
        // whereas warm-season stratus (>= +4°C), cold clouds (<= -5°C), or negative-BTD liquid fog are real clouds!
        let not_clear_snowpack = pt.ir_c <= -5.0 || pt.ir_c >= 4.0 || is_fog_or_stratus;
        if pt.cloud_pct >= 72.0 && model_cloud_pct <= 45.0 && not_clear_snowpack {
            let gap = ((pt.cloud_pct - model_cloud_pct) / 60.0).clamp(0.5, 1.0);
            let boost = if is_fog_or_stratus || pt.vis_albedo >= 0.45 {
                1.0
            } else {
                0.8
            };
            return (-2.5 * gap * sun_scale * boost).clamp(-2.5, 0.0);
        }

        // Case 2: Clear full sun confirmed by GOES visible+IR where model expects overcast
        if pt.cloud_pct <= 22.0
            && model_cloud_pct >= 72.0
            && (pt.vis_albedo < 0.0 || pt.vis_albedo <= 0.22)
        {
            let gap = ((model_cloud_pct - pt.cloud_pct) / 60.0).clamp(0.5, 1.0);
            return (2.0 * gap * sun_scale).clamp(0.0, 2.0);
        }

        0.0
    }

    /// Returns true if a fresh (<45 min) GOES-19 scan detects low stratus / valley fog at `(lat, lon)`.
    pub fn local_fog_detected(&self, lat: f64, lon: f64) -> bool {
        if self.scan_age_minutes().unwrap_or(99.0) > 45.0 {
            return false;
        }
        self.sample_point(lat, lon)
            .map(|p| {
                if self.is_daytime {
                    p.btd_c <= -4.0 && p.ir_c > -15.0 && p.vis_albedo >= 0.45
                } else {
                    p.btd_c >= 2.0 && p.ir_c > -22.0
                }
            })
            .unwrap_or(false)
    }

    /// Build a concise, plain-English GOES-19 satellite + GLM lightning briefing note for
    /// `heeler-met:14b-v4` prompts. Returns `None` during benign clear conditions so the LLM
    /// never invents irrelevant satellite chatter.
    pub fn ai_satellite_note(&self, lat: f64, lon: f64) -> Option<String> {
        if self.scan_age_minutes().unwrap_or(99.0) > 45.0 {
            return None;
        }
        let s = &self.summary;
        let pt = self.sample_point(lat, lon);
        let mut signals: Vec<String> = Vec::new();

        if s.glm_flashes_5m > 0 {
            let local_txt = pt
                .filter(|p| p.nearby_glm_flashes > 0)
                .map(|p| format!(" ({} flashes within 25 mi of this town)", p.nearby_glm_flashes))
                .unwrap_or_default();
            if s.lightning_jump {
                let jump_hub = s
                    .lightning_jump_cells
                    .first()
                    .map(|c| format!(" (peak +{:.1}σ / {:.0} fl/min near {})", c.sigma, c.rate_fpm, c.nearest_hub))
                    .unwrap_or_default();
                signals.push(format!(
                    "LIGHTNING JUMP detected on GOES-19 GLM: {} total flashes in last 5 min vs ~{} prior 5 min{}{} — rapid storm intensification underway",
                    s.glm_flashes_5m, s.glm_flashes_prior_5m, local_txt, jump_hub
                ));
            } else {
                signals.push(format!(
                    "GOES-19 GLM active total lightning: {} flashes in last 5 min across Arkansas domain{}",
                    s.glm_flashes_5m, local_txt
                ));
            }
        }

        // Gate convective cloud-top & CI alerts against thin advecting winter cirrus (e.g. sunny 7%-cloud days!)
        // by requiring either active GLM lightning, opaque daytime cloud, or widespread/deep cold tops.
        let opaque_convection = s.glm_flashes_5m > 0
            || s.cold_top_coverage_pct >= 8.0
            || (s.statewide_cloud_pct >= 30.0 && s.cold_top_coverage_pct >= 3.0);

        if s.min_cloud_top_c <= -60.0 && (s.glm_flashes_5m > 0 || s.cold_top_coverage_pct >= 2.0) {
            signals.push(format!(
                "deep severe overshooting cloud tops down to {:.0}°C on Band 13 IR",
                s.min_cloud_top_c
            ));
        } else if s.min_cloud_top_c <= -42.0 && opaque_convection {
            signals.push(format!(
                "active convective cloud tops down to {:.0}°C covering ~{:.0}% of domain",
                s.min_cloud_top_c, s.cold_top_coverage_pct
            ));
        }

        if s.max_15m_cooling_c >= 12.0
            && s.convective_initiation_pct >= 2.5
            && s.min_cloud_top_c <= -30.0
            && opaque_convection
        {
            signals.push(format!(
                "rapid 15-min cloud-top cooling up to -{:.0}°C (early convective initiation signal)",
                s.max_15m_cooling_c
            ));
        }

        let local_fog = self.local_fog_detected(lat, lon);
        if local_fog || s.fog_stratus_coverage_pct >= 15.0 {
            signals.push(format!(
                "low stratus / river-valley fog deck visible on GOES-19 (covering ~{:.0}% of domain{})",
                s.fog_stratus_coverage_pct,
                if local_fog { ", directly over this town" } else { "" }
            ));
        }

        if s.fire_hotspot_count > 0 {
            signals.push(format!(
                "{} active GOES-19 thermal fire hotspot(s) detected in domain",
                s.fire_hotspot_count
            ));
        }

        if signals.is_empty() {
            return None;
        }

        Some(format!(
            "As of {} ({}): {}.",
            self.scan_label_ct,
            self.satellite,
            signals.join("; ")
        ))
    }

    /// Strict town-local GOES-19 satellite & GLM lightning note for `/api/home` briefings so
    /// distant 150-mile storms, fog banks, or wildfires NEVER bleed into dry/clear town forecasts.
    pub fn ai_local_satellite_note(&self, lat: f64, lon: f64) -> Option<String> {
        if self.scan_age_minutes().unwrap_or(99.0) > 45.0 {
            return None;
        }
        let pt = self.sample_point(lat, lon)?;
        let mut signals: Vec<String> = Vec::new();
        if pt.nearby_glm_flashes > 0 {
            let nearby_jump = self.summary.lightning_jump_cells.iter().find(|c| {
                let dlat = (c.lat - lat) * 69.0;
                let dlon = (c.lon - lon) * 69.0 * lat.to_radians().cos();
                dlat.hypot(dlon) <= 25.0
            });
            if let Some(jc) = nearby_jump {
                signals.push(format!(
                    "GOES-19 GLM LIGHTNING JUMP (+{:.1}σ, {:.0} fl/min) with {} flashes within 25 mi of this town — rapid storm intensification nearby",
                    jc.sigma, jc.rate_fpm, pt.nearby_glm_flashes
                ));
            } else {
                signals.push(format!(
                    "GOES-19 GLM active lightning: {} flashes detected within 25 mi of this town in last 5 min",
                    pt.nearby_glm_flashes
                ));
            }
        }
        if pt.ir_c <= -42.0 && pt.cloud_pct >= 65.0 && (pt.nearby_glm_flashes > 0 || pt.ir_c <= -52.0) {
            signals.push(format!(
                "deep convective cloud tops near {:.0}°C overhead on GOES-19 IR",
                pt.ir_c
            ));
        }
        let local_fog = if self.is_daytime {
            pt.btd_c <= -4.0 && pt.ir_c > -15.0 && pt.vis_albedo >= 0.45
        } else {
            pt.btd_c >= 2.0 && pt.ir_c > -22.0
        };
        if local_fog {
            signals.push("low stratus / river-valley fog deck directly overhead on GOES-19".to_string());
        }
        if signals.is_empty() {
            return None;
        }
        Some(format!(
            "As of {} ({}): {}.",
            self.scan_label_ct,
            self.satellite,
            signals.join("; ")
        ))
    }

    /// Infer approximate forecast model cloud percentage from an hourly sky condition string.
    pub fn infer_model_cloud_pct(condition: &str) -> f64 {
        let c = condition.to_lowercase();
        if c.contains("clear") && !c.contains("mostly") && !c.contains("mainly")
            || c == "sunny"
        {
            10.0
        } else if c == "fair" || c.contains("fair ") {
            15.0
        } else if c.contains("mostly sunny") || c.contains("mostly clear") || c.contains("mainly clear") {
            25.0
        } else if c.contains("partly") {
            50.0
        } else if c.contains("mostly cloudy") {
            78.0
        } else if c.contains("overcast")
            || c.contains("cloudy")
            || c.contains("fog")
            || c.contains("rain")
            || c.contains("storm")
            || c.contains("drizzle")
            || c.contains("snow")
            || c.contains("sleet")
            || c.contains("wintry")
            || c.contains("freezing")
        {
            92.0
        } else {
            50.0
        }
    }
}

fn find_goes_worker_script() -> Result<PathBuf> {
    let candidates = [
        PathBuf::from("backend/goes_worker.py"),
        PathBuf::from("../backend/goes_worker.py"),
        PathBuf::from("/home/HeelerWN/Desktop/HeelerWN AI systm/backend/goes_worker.py"),
    ];
    for p in &candidates {
        if p.exists() {
            return Ok(p.clone());
        }
    }
    Err(anyhow!("backend/goes_worker.py not found"))
}

fn find_goes_python() -> String {
    let candidates = [
        "backend/.venv/bin/python",
        "../backend/.venv/bin/python",
        "/home/HeelerWN/Desktop/HeelerWN AI systm/backend/.venv/bin/python",
        "python3",
    ];
    for p in candidates {
        if Path::new(p).exists() {
            return p.to_string();
        }
    }
    "python3".to_string()
}

/// Non-blocking cache read for `/api/home`, `/api/precip`, `/api/severe`, `/api/wildfire`.
pub fn get_cached_goes(cache: &CacheStore) -> Option<GoesResponse> {
    if let Some(fresh) = cache.get_fresh::<GoesResponse>(GOES_CACHE_KEY) {
        return Some(fresh);
    }
    cache
        .get_stale::<GoesResponse>(GOES_CACHE_KEY)
        .filter(|s| s.scan_age_minutes().unwrap_or(99.0) <= (GOES_MAX_STALE_SECS as f64 / 60.0))
}

/// Fetch or refresh the live GOES-19 satellite + GLM lightning + fire hotspot snapshot.
pub async fn fetch_goes_snapshot(cache: &CacheStore, data_dir: &str) -> Result<GoesResponse> {
    if let Some(fresh) = cache.get_fresh::<GoesResponse>(GOES_CACHE_KEY) {
        return Ok(fresh);
    }

    let _permit = goes_semaphore()
        .acquire()
        .await
        .map_err(|_| anyhow!("GOES semaphore closed"))?;

    if let Some(fresh) = cache.get_fresh::<GoesResponse>(GOES_CACHE_KEY) {
        return Ok(fresh);
    }

    let script = find_goes_worker_script()?;
    let python = find_goes_python();
    let radar_cache = Path::new(data_dir).join("radar_cache");

    let mut cmd = Command::new(&python);
    cmd.arg(&script)
        .arg("--out-dir")
        .arg(&radar_cache)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let out = match tokio::time::timeout(std::time::Duration::from_secs(45), cmd.output()).await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            warn!("GOES-19 worker spawn error: {}", e);
            if let Some(stale) = get_cached_goes(cache) {
                return Ok(stale);
            }
            return Err(anyhow!("GOES-19 worker failed to start: {}", e));
        }
        Err(_) => {
            warn!("GOES-19 worker timed out after 45s");
            if let Some(stale) = get_cached_goes(cache) {
                return Ok(stale);
            }
            return Err(anyhow!("GOES-19 satellite worker timed out"));
        }
    };

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        warn!("GOES-19 worker exited {}: {}", out.status, stderr.trim());
        if let Some(stale) = get_cached_goes(cache) {
            return Ok(stale);
        }
        return Err(anyhow!("GOES-19 worker error: {}", stderr.trim()));
    }

    let parsed: GoesResponse = serde_json::from_slice(&out.stdout).map_err(|e| {
        let snippet = String::from_utf8_lossy(&out.stdout);
        anyhow!(
            "Failed to parse GOES-19 JSON: {} (head: {})",
            e,
            snippet.chars().take(160).collect::<String>()
        )
    })?;

    info!(
        "GOES-19 refreshed: scan={} frames={} cloud={:.0}% fog={:.0}% minIR={:.1}°C GLM5m={} fires={} ({}ms)",
        parsed.scan_label_ct,
        parsed.frames.len(),
        parsed.summary.statewide_cloud_pct,
        parsed.summary.fog_stratus_coverage_pct,
        parsed.summary.min_cloud_top_c,
        parsed.summary.glm_flashes_5m,
        parsed.summary.fire_hotspot_count,
        parsed.elapsed_ms,
    );

    cache.set(GOES_CACHE_KEY, &parsed, GOES_TTL_SECS);
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_goes(is_daytime: bool, sun_elev: f64, cloud_pct: f64, btd_c: f64, vis_albedo: f64, glm_5m: usize) -> GoesResponse {
        let n = 4usize;
        GoesResponse {
            satellite: "GOES-19 (GOES-East)".into(),
            source: "NOAA AWS Open Data".into(),
            scan_time_utc: Utc::now().to_rfc3339(),
            scan_label_ct: "1:15 PM CST".into(),
            generated_utc: Utc::now().to_rfc3339(),
            is_daytime,
            sun_elevation_deg: sun_elev,
            bounds: [[32.2, -95.6], [37.3, -88.7]],
            domain_bounds: [[DOM_SOUTH, DOM_WEST], [DOM_NORTH, DOM_EAST]],
            overlays: GoesOverlays {
                ir_url: "/api/radar/image/goes_ir_test.png".into(),
                fog_url: Some("/api/radar/image/goes_fog_test.png".into()),
                vis_url: if is_daytime { Some("/api/radar/image/goes_vis_test.png".into()) } else { None },
                ci_url: None,
            },
            frames: vec![],
            summary: GoesSummary {
                min_cloud_top_c: -55.0,
                cold_top_coverage_pct: 12.0,
                overshooting_top_pct: 0.0,
                max_15m_cooling_c: 14.0,
                convective_initiation_pct: 4.0,
                pre_radar_ci_max_pct: 0.0,
                pre_radar_ci_cells: 0,
                ci_hotspots: vec![],
                fog_stratus_coverage_pct: if btd_c >= 2.0 { 28.0 } else { 2.0 },
                statewide_cloud_pct: cloud_pct,
                glm_flashes_5m: glm_5m,
                glm_flashes_prior_5m: 5,
                lightning_jump: glm_5m >= 20,
                lightning_jump_cells: vec![],
                fire_hotspot_count: 1,
            },
            lightning_points: if glm_5m > 0 {
                vec![GoesLightningPoint {
                    lat: 35.07,
                    lon: -91.88,
                    energy_fj: 120.0,
                    age_min: 0.5,
                }]
            } else {
                vec![]
            },
            fire_hotspots: vec![],
            grid_size: n,
            grid_ir_c: vec![-5.0; n * n],
            grid_btd_c: vec![btd_c; n * n],
            grid_vis_albedo: vec![vis_albedo; n * n],
            grid_cloud_pct: vec![cloud_pct; n * n],
            grid_ci_prob_pct: vec![0.0; n * n],
            elapsed_ms: 2100,
        }
    }

    #[test]
    fn daytime_stubborn_fog_cools_and_night_is_gated_zero() {
        // Daytime sunlit liquid fog/stratus has NEGATIVE BTD (T13 - T7 < 0 due to 3.9 µm solar reflection)
        let fog_day = sample_goes(true, 35.0, 90.0, -3.8, 0.55, 0);
        let nudge = fog_day.daytime_cloud_temp_nudge_f(35.07, -91.88, 20.0);
        assert!(nudge <= -2.0 && nudge >= -2.5, "expected ~-2.5°F cool nudge, got {}", nudge);

        let clear_day = sample_goes(true, 40.0, 10.0, 0.2, 0.12, 0);
        let warm = clear_day.daytime_cloud_temp_nudge_f(35.07, -91.88, 90.0);
        assert!(warm >= 1.5 && warm <= 2.0, "expected ~+2.0°F warm nudge, got {}", warm);

        let night = sample_goes(false, -25.0, 95.0, 3.5, -1.0, 0);
        assert_eq!(night.daytime_cloud_temp_nudge_f(35.07, -91.88, 10.0), 0.0);
    }

    #[test]
    fn ai_satellite_note_surfaces_lightning_jump_and_cooling() {
        let storm = sample_goes(true, 45.0, 80.0, 0.5, 0.65, 28);
        let note = storm.ai_satellite_note(35.07, -91.88).expect("should produce note");
        assert!(note.contains("LIGHTNING JUMP"));
        assert!(note.contains("1 flashes within 25 mi"));
        assert!(note.contains("rapid 15-min cloud-top cooling"));
    }
}
