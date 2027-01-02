//! Phase 3: Heeler AI 0–2 Hour Arkansas NEXRAD Storm Nowcaster (`ArkansasRadarNowcastNet`).
//!
//! Fetches the 4 latest live 15-minute NOAA MRMS 1 km `ReflectivityAtLowestAltitude` (RALA) scans
//! (with automatic Tier-2 fallback to IEM N0Q mosaic), runs our PyTorch-trained semi-Lagrangian
//! flow + residual UNet (`backend/nowcast_worker.py`, ~78 ms CPU inference, 0 MB GPU VRAM),
//! renders 9 crisp Web-Mercator transparent NWS Base Reflectivity PNGs (`Now` + `+15m` .. `+120m`)
//! served via `/api/radar/image/nowcast_*.png`, and caches the payload in SQLite for 8 minutes
//! (with 60-minute stale fallback + autonomous scheduler pre-warming).

use crate::cache::CacheStore;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use tokio::process::Command;
use tokio::sync::Semaphore;
use tracing::{info, warn};

const NOWCAST_CACHE_KEY: &str = "ar_radar_nowcast:v1";
const NOWCAST_TTL_SECS: i64 = 280; // 4m40s (<300s live refresher interval to avoid phase-slip skips)

static NOWCAST_SEM: OnceLock<Semaphore> = OnceLock::new();

fn nowcast_semaphore() -> &'static Semaphore {
    NOWCAST_SEM.get_or_init(|| Semaphore::new(1))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NowcastFrame {
    pub offset_min: i32,
    pub label: String,
    pub valid_time_utc: String,
    pub valid_label_ct: String,
    pub image_url: String,
    pub max_dbz: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob35_image_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_prob_35dbz_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_prob_45dbz_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NowcastSummary {
    pub storm_motion: String,
    pub storm_speed_mph: f64,
    pub current_max_dbz_ar: f64,
    pub forecast_max_dbz_ar: f64,
    pub rain_coverage_2h_pct: f64,
    pub storm_coverage_2h_pct: f64,
    pub peak_2h_rain_in: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_prob_35dbz_2h_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_prob_45dbz_2h_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NowcastVerifiedMetrics {
    pub unseen_csi_20: Option<f64>,
    pub unseen_csi_35: Option<f64>,
    pub unseen_csi_45: Option<f64>,
    pub optical_flow_csi_20: Option<f64>,
    pub optical_flow_csi_35: Option<f64>,
    pub wet_mae_dbz: Option<f64>,
    pub outbreaks_trained: Option<u32>,
    #[serde(default)]
    pub ci_recall_35: Option<f64>,
    #[serde(default)]
    pub v1_csi_20: Option<f64>,
    #[serde(default)]
    pub v1_csi_35: Option<f64>,
    #[serde(default)]
    pub v1_csi_45: Option<f64>,
    #[serde(default)]
    pub v1_ci_recall_35: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goes_pre_radar_ci_auc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linda_p_bss_35: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linda_p_auc_35: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linda_p_bss_45: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linda_p_auc_45: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NowcastResponse {
    pub model: String,
    pub source: String,
    #[serde(default)]
    pub goes_fused: bool,
    pub base_time_utc: String,
    pub base_label_ct: String,
    pub generated_utc: String,
    pub inference_ms: u64,
    pub total_ms: u64,
    pub bounds: [[f64; 2]; 2],
    pub summary: NowcastSummary,
    pub verified_metrics: Option<NowcastVerifiedMetrics>,
    pub frames: Vec<NowcastFrame>,
}

impl NowcastResponse {
    /// Builds a concise, plain-English 0–2 hr AI radar nowcast fact string for `heeler-met:14b-v4`
    /// prompts ONLY when meaningful rain or storm echoes (>= 30 dBZ) are present or projected over
    /// Arkansas. Returns `None` during quiet skies so the LLM never invents phantom storm chatter.
    pub fn ai_nowcast_note(&self) -> Option<String> {
        let cur = self.summary.current_max_dbz_ar;
        let fcst = self.summary.forecast_max_dbz_ar;
        if cur < 30.0 && fcst < 30.0 {
            return None;
        }

        let peak = cur.max(fcst);
        let intensity = if peak >= 50.0 {
            "intense storm cores"
        } else if peak >= 40.0 {
            "strong thunderstorm cores"
        } else {
            "moderate-to-heavy rain echoes"
        };

        let mut parts = vec![format!(
            "As of {}, {} are tracked over Arkansas ({}), peaking near {:.0} dBZ now and projected near {:.0} dBZ over the next 2 hours across ~{:.0}% of the state",
            self.base_label_ct,
            intensity,
            self.summary.storm_motion,
            cur,
            fcst,
            self.summary.rain_coverage_2h_pct,
        )];

        if self.summary.storm_coverage_2h_pct >= 1.0 {
            parts.push(format!(
                "strong-core (>=35 dBZ) swath ~{:.0}%",
                self.summary.storm_coverage_2h_pct
            ));
        }

        if self.summary.peak_2h_rain_in >= 0.15 {
            parts.push(format!(
                "localized 2-hr radar rainfall peaks up to ~{:.2}\"",
                self.summary.peak_2h_rain_in
            ));
        }

        Some(format!(
            "{}. (Near-term 0–2 hr AI radar timing guidance only; defer life-safety actions to official NWS warnings.)",
            parts.join("; ")
        ))
    }

    /// Point-scoped (25-mile / 40 km radius) 0–2 hr AI radar nowcast note for a specific Arkansas
    /// town's `/api/home` briefing. Samples our native `128×128` `nowcast_ar128.bin` raster so
    /// storms in Pine Bluff NEVER leak into a dry Fayetteville briefing.
    pub fn ai_nowcast_note_for_point(&self, lat: f64, lon: f64, city_name: &str) -> Option<String> {
        let b = crate::services::ar_rasters::load_raster_bundle("nowcast_ar128.bin")?;
        let scan_ts = chrono::DateTime::parse_from_rfc3339(&b.timestamp_utc)
            .ok()?
            .with_timezone(&chrono::Utc);
        let age_min_i64 = (chrono::Utc::now() - scan_ts).num_minutes();
        if age_min_i64.abs() > 25 {
            return None;
        }
        let age_min = age_min_i64.max(0) as i32;
        let mut cur_max = b
            .sample_neighborhood_stats("f:000:dbz", lat, lon, 40.0, 20.0)
            .map(|(mx, _, _)| mx)
            .unwrap_or(0.0);
        let mut fut_max = 0.0_f64;
        let mut first_arrival_min: Option<i32> = None;
        let mut fut_qpf_layers: Vec<&'static str> = Vec::with_capacity(8);
        for (step, qpf_layer) in [
            (15, "f:015:qpf_in"),
            (30, "f:030:qpf_in"),
            (45, "f:045:qpf_in"),
            (60, "f:060:qpf_in"),
            (75, "f:075:qpf_in"),
            (90, "f:090:qpf_in"),
            (105, "f:105:qpf_in"),
            (120, "f:120:qpf_in"),
        ] {
            let dbz_layer = format!("f:{:03}:dbz", step);
            if step <= age_min {
                // Elapsed lead since radar scan time is valid NOW — fold into cur_max, not future arrival!
                if let Some((mx, _, _)) = b.sample_neighborhood_stats(&dbz_layer, lat, lon, 40.0, 20.0) {
                    if mx > cur_max {
                        cur_max = mx;
                    }
                }
                continue;
            }
            fut_qpf_layers.push(qpf_layer);
            if let Some((mx, _, _)) = b.sample_neighborhood_stats(&dbz_layer, lat, lon, 40.0, 20.0) {
                if mx > fut_max {
                    fut_max = mx;
                }
            }
            if first_arrival_min.is_none() {
                if let Some((near_mx, _, _)) =
                    b.sample_neighborhood_stats(&dbz_layer, lat, lon, 20.0, 22.0)
                {
                    if near_mx >= 22.0 {
                        first_arrival_min = Some((step - age_min).max(5));
                    }
                }
            }
        }
        // True Eulerian cell-wise accumulation peak (`max_x sum_t`, NOT `sum_t max_x` which inflates moving storms 3-5x!)
        let local_2h_qpf = if fut_qpf_layers.is_empty() {
            0.0
        } else {
            b.sample_neighborhood_sum_max(&fut_qpf_layers, lat, lon, 25.0)
                .unwrap_or(0.0)
        };
        if cur_max < 28.0 && fut_max < 28.0 {
            return None;
        }
        let peak = cur_max.max(fut_max);
        let intensity = if peak >= 50.0 {
            "intense thunderstorm cores"
        } else if peak >= 40.0 {
            "strong thunderstorm cores"
        } else {
            "moderate-to-heavy rain echoes"
        };
        let timing_str = if cur_max >= 28.0 {
            "already within 25 miles now".to_string()
        } else if let Some(arr_m) = first_arrival_min {
            format!("approaching within ~{} minutes", arr_m)
        } else {
            "tracking within 25 miles over the next 2 hours".to_string()
        };
        let mut parts = vec![format!(
            "Within 25 miles of {} as of {}, {} ({}) are {}, peaking near {:.0} dBZ now and {:.0} dBZ over the next 2 hours",
            city_name,
            self.base_label_ct,
            intensity,
            self.summary.storm_motion,
            timing_str,
            cur_max,
            fut_max,
        )];
        if local_2h_qpf >= 0.10 {
            parts.push(format!(
                "localized 2-hr radar rainfall up to ~{:.2}\"",
                local_2h_qpf.min(6.0)
            ));
        }
        Some(format!(
            "{}. (Near-term 0–2 hr local radar timing guidance only; defer life-safety actions to official NWS warnings.)",
            parts.join("; ")
        ))
    }
}

/// IMPROVER / PySTEPS seamless 0–2 hr local hourly nowcast sample (`16 km` neighborhood
/// exceedance probability + Marshall-Palmer QPF + peak storm intensity).
#[derive(Debug, Clone, Copy)]
pub struct NowcastHourlySample {
    pub pop_pct: f64,
    pub qpf_in: f64,
    pub peak_dbz: f64,
    pub storm_nep: f64,
    pub lead_mid_min: f64,
}

/// Samples our live `128×128` `nowcast_ar128.bin` raster over a 1-hour Central Time slot
/// (`slot_start_utc` .. `slot_start_utc + 60m`) using UK Met Office IMPROVER neighborhood
/// exceedance probability (`NEP`, 16 km radius) so convective cells don't miss towns by 5 miles.
/// Returns `None` if the raster is absent, stale (>25 min old), or outside the 0–135 min horizon.
/// Returns exact clock-aligned 15-minute nowcast step offsets (0..=120) falling strictly inside
/// `[start_min, end_min)` relative to `scan_ts`, guaranteeing Hour 0 ALWAYS includes `step = 0`
/// across all 60 minutes (`:00..:59`) and Hour +1 ALWAYS receives 4 non-overlapping steps!
pub fn select_nowcast_steps_for_hour(start_min: i64, end_min: i64) -> Vec<i64> {
    let lead_mid_min = (start_min + end_min) as f64 * 0.5;
    if lead_mid_min < -32.0 || lead_mid_min > 135.0 {
        return Vec::new();
    }
    [0i64, 15, 30, 45, 60, 75, 90, 105, 120]
        .into_iter()
        .filter(|&step| step >= start_min && step < end_min)
        .collect()
}

pub fn sample_nowcast_hourly_window(
    lat: f64,
    lon: f64,
    slot_start_utc: chrono::DateTime<chrono::Utc>,
) -> Option<NowcastHourlySample> {
    let b = crate::services::ar_rasters::load_raster_bundle("nowcast_ar128.bin")?;
    let scan_ts = chrono::DateTime::parse_from_rfc3339(&b.timestamp_utc)
        .ok()?
        .with_timezone(&chrono::Utc);
    let age_min = (chrono::Utc::now() - scan_ts).num_minutes();
    if !(-5..=25).contains(&age_min) {
        return None;
    }

    let start_min = (slot_start_utc - scan_ts).num_minutes();
    let end_min = start_min + 60;
    let lead_mid_min = (start_min + end_min) as f64 * 0.5;
    let steps = select_nowcast_steps_for_hour(start_min, end_min);
    if steps.is_empty() {
        return None;
    }

    let mut max_nep_rain = 0.0_f64;
    let mut max_nep_storm = 0.0_f64;
    let mut peak_dbz = 0.0_f64;
    let mut point_peak_dbz = 0.0_f64;
    let mut qpf_sum = 0.0_f64;
    let mut step_hits = 0usize;

    for step in steps {
        let dbz_layer = format!("f:{:03}:dbz", step);
        if let Some((mx, _mean, nep)) =
            b.sample_neighborhood_stats(&dbz_layer, lat, lon, 16.0, 20.0)
        {
            max_nep_rain = max_nep_rain.max(nep);
            peak_dbz = peak_dbz.max(mx);
            step_hits += 1;
        }
        if let Some((_, _, snep)) =
            b.sample_neighborhood_stats(&dbz_layer, lat, lon, 18.0, 38.0)
        {
            max_nep_storm = max_nep_storm.max(snep);
        }
        if let Some(pt_dbz) = b.sample_bilinear(&dbz_layer, lat, lon) {
            point_peak_dbz = point_peak_dbz.max(pt_dbz);
        }
        let qpf_layer = format!("f:{:03}:qpf_in", step);
        if let Some(q) = b.sample_bilinear(&qpf_layer, lat, lon) {
            qpf_sum += q.max(0.0);
        }
        // LINDA-P calibrated flow-aligned anisotropic storm exceedance probability `P(Z >= 35 / 45 dBZ)`
        if step > 0 {
            let p35_layer = format!("f:{:03}:prob35", step);
            if let Some((p35_mx, _, _)) =
                b.sample_neighborhood_stats(&p35_layer, lat, lon, 16.0, 0.35)
            {
                let p35 = p35_mx.clamp(0.0, 1.0);
                max_nep_rain = max_nep_rain.max(p35);
                max_nep_storm = max_nep_storm.max(p35 * 0.85);
            }
            let p45_layer = format!("f:{:03}:prob45", step);
            if let Some((p45_mx, _, _)) =
                b.sample_neighborhood_stats(&p45_layer, lat, lon, 16.0, 0.25)
            {
                max_nep_storm = max_nep_storm.max(p45_mx.clamp(0.0, 1.0));
            }
        }
    }

    if step_hits == 0 {
        return None;
    }

    // Scale summed 15-min QPF proportionally to a full 60-minute slot (4 steps)
    let qpf_in = (qpf_sum * (4.0 / step_hits as f64)).clamp(0.0, 4.0);
    // Calibrated IMPROVER rain probability: combines 16 km neighborhood coverage (NEP)
    // with direct over-town echo confirmation, keeping completely dry skies at 0%.
    let mut pop_pct = if peak_dbz < 15.0 {
        0.0
    } else {
        (max_nep_rain * 100.0).clamp(0.0, 100.0)
    };
    if point_peak_dbz >= 42.0 {
        pop_pct = pop_pct.max(95.0);
    } else if point_peak_dbz >= 35.0 {
        pop_pct = pop_pct.max(85.0);
    } else if point_peak_dbz >= 25.0 {
        pop_pct = pop_pct.max(65.0);
    } else if peak_dbz >= 22.0 {
        pop_pct = pop_pct.max((max_nep_rain * 85.0).max(15.0));
    }

    Some(NowcastHourlySample {
        pop_pct: pop_pct.clamp(0.0, 100.0),
        qpf_in,
        peak_dbz,
        storm_nep: max_nep_storm,
        lead_mid_min,
    })
}

/// Samples live 0–2 hr Dual-Pol calibrated radar nowcast total QPF (`(point_2h_in, nbr_20km_max_2h_in)`)
/// from `nowcast_ar128.bin` for seamless IMPROVER fusion into `/api/precip` (`1d` rain/all timeframe).
pub fn sample_nowcast_2h_qpf_point(lat: f64, lon: f64) -> Option<(f64, f64)> {
    let b = crate::services::ar_rasters::load_raster_bundle("nowcast_ar128.bin")?;
    let scan_ts = chrono::DateTime::parse_from_rfc3339(&b.timestamp_utc)
        .ok()?
        .with_timezone(&chrono::Utc);
    let age_min = (chrono::Utc::now() - scan_ts).num_minutes();
    if !(-5..=25).contains(&age_min) {
        return None;
    }
    let layers = [
        "f:015:qpf_in", "f:030:qpf_in", "f:045:qpf_in", "f:060:qpf_in",
        "f:075:qpf_in", "f:090:qpf_in", "f:105:qpf_in", "f:120:qpf_in",
    ];
    let mut pt_sum = 0.0_f64;
    let mut any = false;
    for l in &layers {
        if let Some(q) = b.sample_bilinear(l, lat, lon) {
            pt_sum += q.max(0.0);
            any = true;
        }
    }
    if !any {
        return None;
    }
    let nbr_max = b
        .sample_neighborhood_sum_max(&layers, lat, lon, 20.0)
        .unwrap_or(pt_sum);
    Some((pt_sum.clamp(0.0, 6.0), nbr_max.clamp(0.0, 6.0)))
}

/// Regime-adaptive IMPROVER / PySTEPS smooth cosine blending weight between radar nowcast and NWP
/// conditioned on live MRMS convective fraction (`conv_frac` in `[0.0, 1.0]`):
/// - Pure convective (`1.0`): shorter extrapolation skill lifetime (plateau 20m -> zero by 105m; crossover ~52m)
/// - Pure stratiform (`0.0`): longer Lagrangian persistence (plateau 40m -> zero by 145m; crossover ~82m)
/// - Mixed/neutral (`0.5`): classic 30m -> 125m curve (crossover ~68m)
pub fn improver_nowcast_weight_for_regime(lead_mid_min: f64, convective_frac: f64) -> f64 {
    let cf = convective_frac.clamp(0.0, 1.0);
    let t_start = 40.0 - 20.0 * cf; // 40m stratiform -> 20m convective
    let t_end = 145.0 - 40.0 * cf;  // 145m stratiform -> 105m convective
    if lead_mid_min <= t_start {
        0.85
    } else if lead_mid_min >= t_end {
        0.0
    } else {
        let u = (lead_mid_min - t_start) / (t_end - t_start);
        0.85 * 0.5 * (1.0 + (std::f64::consts::PI * u).cos())
    }
}

/// IMPROVER / PySTEPS smooth cosine blending weight between radar nowcast (1.0) and NWP (0.0)
/// as a function of lead time in minutes (`0–30m -> 0.85`, `68m -> 0.50`, `>=125m -> 0.0`).
#[allow(dead_code)]
pub fn improver_nowcast_weight(lead_mid_min: f64) -> f64 {
    improver_nowcast_weight_for_regime(lead_mid_min, 0.5)
}

/// Non-blocking fresh cache lookup for live AI prompt injection (never triggers worker subprocess
/// on forecast endpoints and never injects stale radar positions older than the 8-min TTL).
pub fn get_cached_nowcast(cache: &CacheStore) -> Option<NowcastResponse> {
    cache.get_fresh::<NowcastResponse>(NOWCAST_CACHE_KEY)
}

fn resolve_first_existing(env_var: &str, candidates: &[&str]) -> Option<PathBuf> {
    if let Ok(v) = std::env::var(env_var) {
        let p = PathBuf::from(v.trim());
        if p.exists() {
            return Some(p);
        }
    }
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

pub async fn fetch_radar_nowcast(cache: &CacheStore, data_dir: &str) -> Result<NowcastResponse> {
    if let Some(cached) = cache.get_fresh::<NowcastResponse>(NOWCAST_CACHE_KEY) {
        return Ok(cached);
    }

    let _permit = nowcast_semaphore()
        .acquire()
        .await
        .map_err(|e| anyhow!("nowcast semaphore closed: {}", e))?;

    // Double-check cache after waiting on semaphore (prevents thundering herd)
    if let Some(cached) = cache.get_fresh::<NowcastResponse>(NOWCAST_CACHE_KEY) {
        return Ok(cached);
    }

    let py_bin = resolve_first_existing(
        "HEELER_NOWCAST_PYTHON",
        &[
            "../training/.venv/bin/python",
            "training/.venv/bin/python",
            "/home/HeelerWN/Desktop/HeelerWN AI systm/training/.venv/bin/python",
        ],
    )
    .ok_or_else(|| anyhow!("Nowcast Python environment not found"))?;

    let worker_script = resolve_first_existing(
        "HEELER_NOWCAST_SCRIPT",
        &[
            "../backend/nowcast_worker.py",
            "backend/nowcast_worker.py",
            "/home/HeelerWN/Desktop/HeelerWN AI systm/backend/nowcast_worker.py",
        ],
    )
    .ok_or_else(|| anyhow!("backend/nowcast_worker.py not found"))?;

    let metrics_path = Path::new(data_dir).join("ar_nowcast_metrics.json");
    let (metrics_ver, explicit_rollback) = std::fs::read_to_string(&metrics_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map(|v| {
            let en = v.get("enabled").and_then(|x| x.as_bool()).unwrap_or(true);
            let ver = v.get("version").and_then(|x| x.as_u64()).unwrap_or(3);
            if !en {
                (1_u64, true)
            } else {
                (ver, ver < 3)
            }
        })
        .unwrap_or((3, false));

    // Respect `ar_nowcast_metrics.json` automated rollback (`enabled: false` or `version < 3`) by
    // skipping `HEELER_NOWCAST_MODEL` env override when a rollback has been triggered!
    let env_key = if explicit_rollback {
        "HEELER_NOWCAST_ROLLBACK_OVERRIDE"
    } else {
        "HEELER_NOWCAST_MODEL"
    };
    let model_path = if metrics_ver >= 3 {
        resolve_first_existing(
            env_key,
            &[
                "/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v3.pt",
                "../training/models/ar_radar_nowcast_v3.pt",
                "training/models/ar_radar_nowcast_v3.pt",
                "/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v2.pt",
                "../training/models/ar_radar_nowcast_v2.pt",
                "training/models/ar_radar_nowcast_v2.pt",
                "/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v1.pt",
            ],
        )
    } else if metrics_ver >= 2 {
        resolve_first_existing(
            env_key,
            &[
                "/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v2.pt",
                "../training/models/ar_radar_nowcast_v2.pt",
                "training/models/ar_radar_nowcast_v2.pt",
                "/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v1.pt",
                "../training/models/ar_radar_nowcast_v1.pt",
                "training/models/ar_radar_nowcast_v1.pt",
            ],
        )
    } else {
        resolve_first_existing(
            env_key,
            &[
                "/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v1.pt",
                "../training/models/ar_radar_nowcast_v1.pt",
                "training/models/ar_radar_nowcast_v1.pt",
                "/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v2.pt",
                "/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v3.pt",
            ],
        )
    }
    .ok_or_else(|| anyhow!("ar_radar_nowcast checkpoint not found"))?;

    let dem_path = Path::new(data_dir).join("ar_dem_grid.bin");
    let radar_cache_dir = Path::new(data_dir).join("radar_cache");

    let mut cmd = Command::new(&py_bin);
    cmd.env("OMP_NUM_THREADS", "16")
        .env("MKL_NUM_THREADS", "16")
        .env("OPENBLAS_NUM_THREADS", "16")
        .arg(&worker_script)
        .arg("--model")
        .arg(&model_path)
        .arg("--dem")
        .arg(&dem_path)
        .arg("--metrics")
        .arg(&metrics_path)
        .arg("--out-dir")
        .arg(&radar_cache_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let bounded_stale = || -> Option<NowcastResponse> {
        let stale = cache.get_stale::<NowcastResponse>(NOWCAST_CACHE_KEY)?;
        let ts = chrono::DateTime::parse_from_rfc3339(&stale.generated_utc)
            .ok()?
            .with_timezone(&chrono::Utc);
        if (chrono::Utc::now() - ts).num_minutes() <= 60 {
            Some(stale)
        } else {
            None
        }
    };

    let output = match tokio::time::timeout(std::time::Duration::from_secs(75), cmd.output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => {
            warn!("nowcast_worker.py spawn failed: {}", e);
            if let Some(stale) = bounded_stale() {
                return Ok(stale);
            }
            return Err(anyhow!("nowcast_worker.py spawn failed: {}", e));
        }
        Err(_) => {
            warn!("nowcast_worker.py timed out after 75s (process killed)");
            if let Some(stale) = bounded_stale() {
                return Ok(stale);
            }
            return Err(anyhow!("nowcast_worker.py timed out after 75s"));
        }
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        warn!("nowcast_worker.py failed: {}", stderr.trim());
        if let Some(stale) = bounded_stale() {
            return Ok(stale);
        }
        return Err(anyhow!("nowcast_worker.py exited with {}", output.status));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: NowcastResponse = serde_json::from_str(stdout.trim()).map_err(|e| {
        anyhow!(
            "Failed to parse nowcast_worker JSON ({}): {}",
            e,
            &stdout.chars().take(240).collect::<String>()
        )
    })?;

    info!(
        "Generated Heeler AI 0–2 Hr Radar Nowcast ({}, base {}, inf={}ms, total={}ms, motion='{}', max={:.1} dBZ)",
        parsed.source,
        parsed.base_label_ct,
        parsed.inference_ms,
        parsed.total_ms,
        parsed.summary.storm_motion,
        parsed.summary.forecast_max_dbz_ar,
    );

    cache.set(NOWCAST_CACHE_KEY, &parsed, NOWCAST_TTL_SECS);
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nowcast_response_deserializes_cleanly() {
        let sample = r#"{
            "model":"ArkansasRadarNowcastNet v1",
            "source":"NOAA MRMS 1km RALA (Live)",
            "base_time_utc":"2026-12-17T02:40:00Z",
            "base_label_ct":"8:40 PM CST",
            "generated_utc":"2026-12-17T02:41:00Z",
            "inference_ms":78,
            "total_ms":3400,
            "bounds":[[32.2,-95.6],[37.3,-88.7]],
            "summary":{
                "storm_motion":"Moving ENE ~23 mph",
                "storm_speed_mph":23.5,
                "current_max_dbz_ar":32.1,
                "forecast_max_dbz_ar":43.8,
                "rain_coverage_2h_pct":14.7,
                "storm_coverage_2h_pct":6.0,
                "peak_2h_rain_in":0.49
            },
            "verified_metrics":{"unseen_csi_20":0.633,"unseen_csi_35":0.287,"unseen_csi_45":0.096,"optical_flow_csi_20":0.525,"optical_flow_csi_35":0.228,"wet_mae_dbz":9.635,"outbreaks_trained":30},
            "frames":[{"offset_min":0,"label":"Now","valid_time_utc":"2026-12-17T02:40:00Z","valid_label_ct":"8:40 PM CST","image_url":"/api/radar/image/nowcast_test_p000.png","max_dbz":32.1}]
        }"#;
        let parsed: NowcastResponse = serde_json::from_str(sample).expect("valid nowcast json");
        assert_eq!(parsed.frames.len(), 1);
        assert_eq!(parsed.summary.storm_motion, "Moving ENE ~23 mph");
    }

    #[test]
    fn ai_nowcast_note_gates_quiet_skies_and_summarizes_active_storms() {
        let mut resp = NowcastResponse {
            model: "ArkansasRadarNowcastNet v1".to_string(),
            source: "NOAA MRMS 1km RALA (Live)".to_string(),
            goes_fused: false,
            base_time_utc: "2026-12-17T02:40:00Z".to_string(),
            base_label_ct: "8:40 PM CST".to_string(),
            generated_utc: "2026-12-17T02:41:00Z".to_string(),
            inference_ms: 75,
            total_ms: 3200,
            bounds: [[32.2, -95.6], [37.3, -88.7]],
            summary: NowcastSummary {
                storm_motion: "Calm / Light".to_string(),
                storm_speed_mph: 0.0,
                current_max_dbz_ar: 12.0,
                forecast_max_dbz_ar: 18.5,
                rain_coverage_2h_pct: 0.4,
                storm_coverage_2h_pct: 0.0,
                peak_2h_rain_in: 0.02,
                max_prob_35dbz_2h_pct: None,
                max_prob_45dbz_2h_pct: None,
            },
            verified_metrics: None,
            frames: vec![],
        };

        assert!(
            resp.ai_nowcast_note().is_none(),
            "Quiet skies (<30 dBZ) must not emit an AI nowcast prompt note"
        );

        resp.summary.storm_motion = "Moving ENE ~38 mph".to_string();
        resp.summary.storm_speed_mph = 38.0;
        resp.summary.current_max_dbz_ar = 46.2;
        resp.summary.forecast_max_dbz_ar = 52.4;
        resp.summary.rain_coverage_2h_pct = 24.0;
        resp.summary.storm_coverage_2h_pct = 9.5;
        resp.summary.peak_2h_rain_in = 1.15;

        let note = resp
            .ai_nowcast_note()
            .expect("Active storms (>=30 dBZ) should emit a plain-English note");
        assert!(note.contains("intense storm cores"));
        assert!(note.contains("Moving ENE ~38 mph"));
        assert!(note.contains("46 dBZ"));
        assert!(note.contains("52 dBZ"));
        assert!(note.contains("1.15\""));
        assert!(note.contains("official NWS warnings"));
    }

    #[test]
    fn improver_nowcast_weight_decays_smoothly() {
        assert!((improver_nowcast_weight(15.0) - 0.85).abs() < 1e-6);
        assert!((improver_nowcast_weight(30.0) - 0.85).abs() < 1e-6);
        let w75 = improver_nowcast_weight(77.5);
        assert!((w75 - 0.425).abs() < 0.01, "midpoint cosine weight expected ~0.425, got {}", w75);
        assert_eq!(improver_nowcast_weight(125.0), 0.0);
        assert_eq!(improver_nowcast_weight(180.0), 0.0);
    }

    #[test]
    fn clock_aligned_nowcast_window_covers_all_60_minutes_without_blackout() {
        // Exhaustively verify every minute `:00`..`:59` of an hour:
        // Hour 0 (`-minute`..`60-minute`) MUST ALWAYS have >= 1 step (fixes the `:51..:59` 9-minute blackout!),
        // and Hour +1 (`60-minute`..`120-minute`) MUST ALWAYS have exact 4 non-overlapping 15-min steps!
        for minute in 0..60_i64 {
            let h0_start = -minute;
            let h0_end = 60 - minute;
            let h1_start = 60 - minute;
            let h1_end = 120 - minute;

            let s0 = select_nowcast_steps_for_hour(h0_start, h0_end);
            let s1 = select_nowcast_steps_for_hour(h1_start, h1_end);

            assert!(
                !s0.is_empty(),
                "Hour 0 at :{minute:02} must never black out (got empty steps for [{h0_start}, {h0_end}))"
            );
            assert_eq!(
                s1.len(),
                4,
                "Hour +1 at :{minute:02} must cover exact 4 quarter-hour steps (got {:?})",
                s1
            );
            // Zero overlap between Hour 0 and Hour +1 steps
            for step in &s0 {
                assert!(
                    !s1.contains(step),
                    "Hour 0 and Hour +1 overlapped on step {step} at :{minute:02}"
                );
            }
        }
    }
}
