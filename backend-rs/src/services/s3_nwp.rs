//! Direct Zero-Quota AWS S3 Operational NOAA/NSSL GRIB2 Ingestion Service:
//! - NOAA NBM v4.3 2.5 km (`s3://noaa-nbm-grib2-pds`) — True 12h continuous TMAX/TMIN + PoP12 + Snow/Ice/TSTM
//! - NOAA HRRR 3 km (`s3://noaa-hrrr-bdp-pds`) — MLCAPE/MLCIN, 0–1/0–3 km SRH, 0–6 km shear, STP/SCP, Winter P-Type, HRRR-Smoke
//! - NOAA RTMA 2.5 km (`s3://noaa-rtma-pds`) — Hourly 2.5 km Arkansas terrain temperature/dewpoint analysis
//! - NSSL MRMS 1 km Severe (`s3://noaa-mrms-pds`) — Live 2-min MESH hail, 0–2 km AzShear rotation, PrecipFlag
//!
//! 100% FOSS / Open-Data. Every worker runs behind a 1-slot tokio semaphore with `kill_on_drop`
//! timeout protection and SQLite caching + bounded stale fallback so visitor requests never block.

use crate::cache::CacheStore;
use crate::config::domain_locations;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::OnceLock;
use tokio::process::Command;
use tokio::sync::Semaphore;
use tracing::{info, warn};

pub const NBM_S3_CACHE_KEY: &str = "noaa_nbm_s3:v2";
pub const HRRR_S3_CACHE_KEY: &str = "noaa_hrrr_s3:v2";
pub const RTMA_S3_CACHE_KEY: &str = "noaa_rtma_s3:v1";
pub const MRMS_SEVERE_CACHE_KEY: &str = "noaa_mrms_severe:v1";
pub const ECMWF_S3_CACHE_KEY: &str = "ecmwf_s3_upper_air:v1";

const NBM_TTL_SECS: i64 = 10_800; // 3 hours
const HRRR_TTL_SECS: i64 = 3_600; // 1 hour
const RTMA_TTL_SECS: i64 = 1_800; // 30 minutes
const MRMS_TTL_SECS: i64 = 600; // 10 minutes
const ECMWF_TTL_SECS: i64 = 21_600; // 6 hours

static NBM_SEM: OnceLock<Semaphore> = OnceLock::new();
static HRRR_SEM: OnceLock<Semaphore> = OnceLock::new();
static RTMA_SEM: OnceLock<Semaphore> = OnceLock::new();
static MRMS_SEM: OnceLock<Semaphore> = OnceLock::new();
static ECMWF_SEM: OnceLock<Semaphore> = OnceLock::new();

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NbmCityDay {
    pub date: String,
    pub tmax_f: Option<f64>,
    pub tmax_p10_f: Option<f64>,
    pub tmax_p90_f: Option<f64>,
    pub tmin_f: Option<f64>,
    pub tmin_p10_f: Option<f64>,
    pub tmin_p90_f: Option<f64>,
    pub pop12_max_pct: u8,
    pub qpf_in: f64,
    pub snow_p50_in: f64,
    pub snow_p90_in: f64,
    pub ice_in: f64,
    pub tstm_max_pct: u8,
    pub gust_max_mph: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NbmHourlyPoint {
    pub time_ct: String,
    pub temp_f: Option<f64>,
    pub dew_f: Option<f64>,
    pub wind_mph: Option<f64>,
    pub gust_mph: Option<f64>,
    pub cloud_pct: Option<f64>,
    pub pop_pct: Option<f64>,
    pub qpf_in: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NbmS3Snapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub resolution_km: f64,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub cities: HashMap<String, Vec<NbmCityDay>>,
    #[serde(default)]
    pub hourly: HashMap<String, Vec<NbmHourlyPoint>>,
}

impl NbmS3Snapshot {
    /// Looks up true 12h NBM v4.3 daily guidance for an exact hub ID or nearest AR hub within 20 miles.
    pub fn lookup_day(&self, city_id: &str, lat: f64, lon: f64, date_iso: &str) -> Option<&NbmCityDay> {
        let rows = self.cities.get(city_id).or_else(|| {
            let mut best: Option<(f64, &Vec<NbmCityDay>)> = None;
            for loc in domain_locations() {
                if let Some(r) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 20.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, r));
                    }
                }
            }
            best.map(|(_, r)| r)
        })?;
        rows.iter().find(|r| r.date == date_iso)
    }

    /// Looks up exact 2.5 km NBM hourly point (`YYYY-MM-DDTHH:00` CT) for hub or nearest hub within 20 miles.
    pub fn lookup_hourly(
        &self,
        city_id: &str,
        lat: f64,
        lon: f64,
        time_ct: &str,
    ) -> Option<&NbmHourlyPoint> {
        let key_hr = time_ct.get(0..16).unwrap_or(time_ct);
        let rows = self.hourly.get(city_id).or_else(|| {
            let mut best: Option<(f64, &Vec<NbmHourlyPoint>)> = None;
            for loc in domain_locations() {
                if let Some(r) = self.hourly.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 20.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, r));
                    }
                }
            }
            best.map(|(_, r)| r)
        })?;
        rows.iter().find(|r| r.time_ct == key_hr)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HrrrCityMetrics {
    pub mlcape_jkg: i32,
    pub mlcin_jkg: i32,
    pub mucape_jkg: i32,
    pub srh_0_1km: i32,
    pub srh_0_3km: i32,
    pub shear_0_6km_kt: i32,
    pub stp: f64,
    pub scp: f64,
    pub uh25_max: f64,
    pub gust_mph: i32,
    pub refc_dbz: f64,
    pub smoke_ugm3: f64,
    pub winter_ptype: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HrrrArPeaks {
    pub stp: f64,
    pub top_stp_city: Option<String>,
    pub scp: f64,
    pub mlcape_jkg: i32,
    pub mucape_jkg: i32,
    pub srh_0_1km: i32,
    pub srh_0_3km: i32,
    pub shear_0_6km_kt: i32,
    pub uh25_max: f64,
    pub smoke_ugm3: f64,
    pub top_smoke_city: Option<String>,
    pub winter_cities: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HrrrHourlyPoint {
    pub time_ct: String,
    pub temp_f: Option<f64>,
    pub dew_f: Option<f64>,
    pub wind_mph: Option<f64>,
    pub wind_dir_deg: i32,
    pub cloud_pct: Option<f64>,
    pub qpf_in: Option<f64>,
    pub pres_hpa: f64,
    pub winter_ptype: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HrrrS3Snapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub resolution_km: f64,
    pub max_forecast_hour: u16,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub ar_peaks: HrrrArPeaks,
    pub cities: HashMap<String, HrrrCityMetrics>,
    #[serde(default)]
    pub hourly: HashMap<String, Vec<HrrrHourlyPoint>>,
}

impl HrrrS3Snapshot {
    pub fn lookup_city(&self, city_id: &str, lat: f64, lon: f64) -> Option<&HrrrCityMetrics> {
        self.cities.get(city_id).or_else(|| {
            let mut best: Option<(f64, &HrrrCityMetrics)> = None;
            for loc in domain_locations() {
                if let Some(m) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 35.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, m));
                    }
                }
            }
            best.map(|(_, m)| m)
        })
    }

    pub fn lookup_hourly(
        &self,
        city_id: &str,
        lat: f64,
        lon: f64,
        time_ct: &str,
    ) -> Option<&HrrrHourlyPoint> {
        let key_hr = time_ct.get(0..16).unwrap_or(time_ct);
        let rows = self.hourly.get(city_id).or_else(|| {
            let mut best: Option<(f64, &Vec<HrrrHourlyPoint>)> = None;
            for loc in domain_locations() {
                if let Some(r) = self.hourly.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 25.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, r));
                    }
                }
            }
            best.map(|(_, r)| r)
        })?;
        rows.iter().find(|r| r.time_ct == key_hr)
    }

    pub fn ai_severe_facts(&self) -> Option<String> {
        let p = &self.ar_peaks;
        if p.stp >= 0.3 || p.scp >= 1.0 || p.mlcape_jkg >= 250 || p.uh25_max >= 25.0 {
            let loc = p
                .top_stp_city
                .as_ref()
                .map(|c| format!(" near {}", c))
                .unwrap_or_default();
            Some(format!(
                "Direct 3km NOAA HRRR ({}, out to f{:02}): AR peak STP={:.2}{}, SCP={:.1}, MLCAPE={} J/kg, 0-1km SRH={} m²/s², 0-6km shear={} kt, max 2-5km UH={:.0} m²/s².",
                self.cycle_label,
                self.max_forecast_hour,
                p.stp,
                loc,
                p.scp,
                p.mlcape_jkg,
                p.srh_0_1km,
                p.shear_0_6km_kt,
                p.uh25_max
            ))
        } else {
            None
        }
    }

    pub fn ai_home_note(&self, city_id: &str, lat: f64, lon: f64) -> Option<String> {
        let c = self.lookup_city(city_id, lat, lon)?;
        let mut parts: Vec<String> = Vec::new();
        if matches!(c.winter_ptype.as_str(), "Freezing Rain" | "Sleet" | "Snow") {
            parts.push(format!("HRRR 3km categorical winter precip-type: {}", c.winter_ptype));
        }
        if c.smoke_ugm3 >= 20.0 {
            parts.push(format!("HRRR-Smoke near-surface smoke plume {:.0} µg/m³ (haze/air quality impact)", c.smoke_ugm3));
        }
        if c.stp >= 0.5 || c.uh25_max >= 35.0 {
            parts.push(format!(
                "HRRR 3km severe corridor (STP={:.1}, MLCAPE={} J/kg, 0-1km SRH={} m²/s², UH={:.0})",
                c.stp, c.mlcape_jkg, c.srh_0_1km, c.uh25_max
            ));
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!("{} ({}): {}.", self.cycle_label, self.max_forecast_hour, parts.join("; ")))
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RtmaCityObs {
    pub temp_f: Option<f64>,
    pub dewpoint_f: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RtmaS3Snapshot {
    pub analysis_utc: String,
    pub analysis_label: String,
    pub grid_size: usize,
    pub dom_south: f64,
    pub dom_north: f64,
    pub dom_west: f64,
    pub dom_east: f64,
    pub grid_temp_f: Vec<f64>,
    pub grid_dewpoint_f: Vec<f64>,
    pub cities: HashMap<String, RtmaCityObs>,
    pub elapsed_ms: u64,
}

impl RtmaS3Snapshot {
    /// Bilinear interpolation of the 32x32 2.5 km NOAA RTMA Arkansas analysis grid at any `(lat, lon)`.
    pub fn sample_point(&self, lat: f64, lon: f64) -> Option<(f64, f64)> {
        let n = self.grid_size;
        if n < 2 || self.grid_temp_f.len() != n * n || self.grid_dewpoint_f.len() != n * n {
            return None;
        }
        if lat < self.dom_south - 0.1 || lat > self.dom_north + 0.1 || lon < self.dom_west - 0.1 || lon > self.dom_east + 0.1 {
            return None;
        }
        let fy = ((self.dom_north - lat) / (self.dom_north - self.dom_south)).clamp(0.0, 1.0) * (n - 1) as f64;
        let fx = ((lon - self.dom_west) / (self.dom_east - self.dom_west)).clamp(0.0, 1.0) * (n - 1) as f64;
        let r0 = (fy.floor() as usize).min(n - 2);
        let c0 = (fx.floor() as usize).min(n - 2);
        let ty = fy - r0 as f64;
        let tx = fx - c0 as f64;

        let bilerp = |grid: &[f64]| -> f64 {
            let v00 = grid[r0 * n + c0];
            let v01 = grid[r0 * n + c0 + 1];
            let v10 = grid[(r0 + 1) * n + c0];
            let v11 = grid[(r0 + 1) * n + c0 + 1];
            let top = v00 * (1.0 - tx) + v01 * tx;
            let bot = v10 * (1.0 - tx) + v11 * tx;
            top * (1.0 - ty) + bot * ty
        };

        let t = bilerp(&self.grid_temp_f);
        let d = bilerp(&self.grid_dewpoint_f);
        if t.is_finite() && d.is_finite() && (-40.0..=130.0).contains(&t) {
            Some(((t * 10.0).round() / 10.0, (d * 10.0).round() / 10.0))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MrmsHailHotspot {
    pub lat: f64,
    pub lon: f64,
    pub mesh_in: f64,
    pub nearest_hub: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MrmsRotationHotspot {
    pub lat: f64,
    pub lon: f64,
    pub azshear_e3: f64,
    pub nearest_hub: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MrmsPrecipFlagPct {
    pub snow: f64,
    pub hail: f64,
    pub convective: f64,
    pub stratiform: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MrmsSevereSnapshot {
    pub scan_utc: String,
    pub max_mesh_in: f64,
    pub max_azshear_0_2km_e3: f64,
    pub hail_hotspots: Vec<MrmsHailHotspot>,
    pub rotation_hotspots: Vec<MrmsRotationHotspot>,
    pub precip_flag_pct: MrmsPrecipFlagPct,
    pub elapsed_ms: u64,
}

impl MrmsSevereSnapshot {
    pub fn ai_severe_note(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if self.max_mesh_in >= 0.50 {
            let loc = self
                .hail_hotspots
                .first()
                .map(|h| format!(" near {}", h.nearest_hub))
                .unwrap_or_default();
            parts.push(format!("MRMS 60-min max hail MESH {:.2}\"{}", self.max_mesh_in, loc));
        }
        if self.max_azshear_0_2km_e3 >= 4.0 {
            let loc = self
                .rotation_hotspots
                .first()
                .map(|r| format!(" near {}", r.nearest_hub))
                .unwrap_or_default();
            parts.push(format!(
                "MRMS 0-2 km low-level rotation AzShear {:.1}x10⁻³ s⁻¹{}",
                self.max_azshear_0_2km_e3, loc
            ));
        }
        if self.precip_flag_pct.snow >= 1.0 {
            parts.push(format!("MRMS live radar snow coverage {:.1}% of AR domain", self.precip_flag_pct.snow));
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!("Live 1km NSSL MRMS radar ({}): {}.", self.scan_utc, parts.join("; ")))
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcmwfDayProfile {
    pub date: String,
    pub winter_profile: String,
    pub t850_c: f64,
    pub t925_c: f64,
    pub warm_nose_c: f64,
    pub pwat_in: f64,
    pub llj_850_kt: i32,
    pub lapse_700_500_c_km: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcmwfCityMetrics {
    pub pwat_max_in: f64,
    pub pwat_pct_normal: i32,
    pub llj_850_max_kt: i32,
    pub lapse_700_500_max_c_km: f64,
    pub min_sfc_c: Option<f64>,
    pub warm_nose_c: Option<f64>,
    pub winter_profile: String,
    #[serde(default)]
    pub days: Vec<EcmwfDayProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EcmwfArSummary {
    pub pwat_max_in: f64,
    pub pwat_pct_normal: i32,
    pub top_pwat_city: Option<String>,
    pub llj_850_max_kt: i32,
    pub lapse_700_500_max_c_km: f64,
    #[serde(default)]
    pub winter_column_cities: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcmwfS3Snapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub resolution_km: f64,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub ar_summary: EcmwfArSummary,
    pub cities: HashMap<String, EcmwfCityMetrics>,
}

impl EcmwfS3Snapshot {
    pub fn lookup_city(&self, city_id: &str, lat: f64, lon: f64) -> Option<&EcmwfCityMetrics> {
        self.cities.get(city_id).or_else(|| {
            let mut best: Option<(f64, &EcmwfCityMetrics)> = None;
            for loc in domain_locations() {
                if let Some(m) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 40.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, m));
                    }
                }
            }
            best.map(|(_, m)| m)
        })
    }

    pub fn lookup_day(
        &self,
        city_id: &str,
        lat: f64,
        lon: f64,
        date_iso: &str,
    ) -> Option<&EcmwfDayProfile> {
        self.lookup_city(city_id, lat, lon)?
            .days
            .iter()
            .find(|d| d.date == date_iso)
    }

    pub fn ai_upper_air_note(&self) -> Option<String> {
        let s = &self.ar_summary;
        let mut parts: Vec<String> = Vec::new();
        if s.pwat_pct_normal >= 145 && s.pwat_max_in >= 1.0 {
            let loc = s
                .top_pwat_city
                .as_ref()
                .map(|c| format!(" near {}", c))
                .unwrap_or_default();
            parts.push(format!(
                "PWAT surge {:.2}\" ({}% of monthly normal{})",
                s.pwat_max_in, s.pwat_pct_normal, loc
            ));
        }
        if s.llj_850_max_kt >= 35 {
            parts.push(format!("850 hPa low-level jet up to {} kt", s.llj_850_max_kt));
        }
        if s.lapse_700_500_max_c_km >= 6.8 {
            parts.push(format!(
                "steep 700–500 hPa mid-level lapse rates {:.1}°C/km",
                s.lapse_700_500_max_c_km
            ));
        }
        if !s.winter_column_cities.is_empty() {
            parts.push(format!(
                "sub-freezing thermal column profile: {}",
                s.winter_column_cities.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
            ));
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!(
                "Direct {} upper-air diagnostics: {}.",
                self.cycle_label,
                parts.join("; ")
            ))
        }
    }
}

pub fn get_cached_ecmwf_s3(cache: &CacheStore) -> Option<EcmwfS3Snapshot> {
    if let Some(f) = cache.get_fresh::<EcmwfS3Snapshot>(ECMWF_S3_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<EcmwfS3Snapshot>(ECMWF_S3_CACHE_KEY)
        .filter(|(_, age)| *age <= 86_400)
        .map(|(v, _)| v)
}

pub async fn fetch_ecmwf_s3_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<EcmwfS3Snapshot> {
    if let Some(f) = cache.get_fresh::<EcmwfS3Snapshot>(ECMWF_S3_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = ECMWF_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("ECMWF S3 semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<EcmwfS3Snapshot>(ECMWF_S3_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<EcmwfS3Snapshot>("ecmwf_s3_worker.py", &lut_dir, 90).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 {} refreshed in {}ms ({} records, AR max PWAT={:.2}\" {}% normal, LLJ850={} kt, lapse={:.1}°C/km).",
                snap.cycle_label,
                snap.elapsed_ms,
                snap.records_decoded,
                snap.ar_summary.pwat_max_in,
                snap.ar_summary.pwat_pct_normal,
                snap.ar_summary.llj_850_max_kt,
                snap.ar_summary.lapse_700_500_max_c_km
            );
            cache.set(ECMWF_S3_CACHE_KEY, &snap, ECMWF_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 ECMWF IFS upper-air refresh error: {}", e);
            if let Some(stale) = get_cached_ecmwf_s3(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

fn resolve_python_and_worker(script_filename: &str) -> (String, String) {
    let py = std::env::var("HEELER_PYTHON_BIN").unwrap_or_else(|_| {
        if Path::new("../backend/.venv/bin/python").exists() {
            "../backend/.venv/bin/python".to_string()
        } else {
            "backend/.venv/bin/python".to_string()
        }
    });
    let rel_up = format!("../backend/{}", script_filename);
    let script = if Path::new(&rel_up).exists() {
        rel_up
    } else {
        format!("backend/{}", script_filename)
    };
    (py, script)
}

async fn run_json_worker<T: serde::de::DeserializeOwned>(
    script_filename: &str,
    cache_dir: &str,
    timeout_secs: u64,
) -> Result<T> {
    let (py, script) = resolve_python_and_worker(script_filename);
    let mut cmd = Command::new(&py);
    cmd.kill_on_drop(true)
        .arg(&script)
        .arg("--cache-dir")
        .arg(cache_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let child = cmd
        .spawn()
        .map_err(|e| anyhow!("Failed to spawn {} ({}): {}", script_filename, py, e))?;
    let output = tokio::time::timeout(
        std::time::Duration::from_secs(timeout_secs),
        child.wait_with_output(),
    )
    .await
    .map_err(|_| anyhow!("{} timed out after {}s", script_filename, timeout_secs))??;

    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!("{} failed: {}", script_filename, err.trim()));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<T>(stdout.trim())
        .map_err(|e| anyhow!("Invalid JSON from {}: {}", script_filename, e))
}

pub fn get_cached_nbm_s3(cache: &CacheStore) -> Option<NbmS3Snapshot> {
    if let Some(f) = cache.get_fresh::<NbmS3Snapshot>(NBM_S3_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<NbmS3Snapshot>(NBM_S3_CACHE_KEY)
        .filter(|(_, age)| *age <= 43_200)
        .map(|(v, _)| v)
}

pub fn get_cached_hrrr_s3(cache: &CacheStore) -> Option<HrrrS3Snapshot> {
    if let Some(f) = cache.get_fresh::<HrrrS3Snapshot>(HRRR_S3_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<HrrrS3Snapshot>(HRRR_S3_CACHE_KEY)
        .filter(|(_, age)| *age <= 21_600)
        .map(|(v, _)| v)
}

pub fn get_cached_rtma_s3(cache: &CacheStore) -> Option<RtmaS3Snapshot> {
    if let Some(f) = cache.get_fresh::<RtmaS3Snapshot>(RTMA_S3_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<RtmaS3Snapshot>(RTMA_S3_CACHE_KEY)
        .filter(|(_, age)| *age <= 7_200)
        .map(|(v, _)| v)
}

pub fn get_cached_mrms_severe(cache: &CacheStore) -> Option<MrmsSevereSnapshot> {
    if let Some(f) = cache.get_fresh::<MrmsSevereSnapshot>(MRMS_SEVERE_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<MrmsSevereSnapshot>(MRMS_SEVERE_CACHE_KEY)
        .filter(|(_, age)| *age <= 2_700)
        .map(|(v, _)| v)
}

pub async fn fetch_nbm_s3_snapshot(cache: &CacheStore, data_dir: &str) -> Result<NbmS3Snapshot> {
    if let Some(f) = cache.get_fresh::<NbmS3Snapshot>(NBM_S3_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = NBM_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("NBM S3 semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<NbmS3Snapshot>(NBM_S3_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<NbmS3Snapshot>("nbm_worker.py", &lut_dir, 90).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 NOAA NBM v4.3 ({}) refreshed in {}ms ({} records, {} AR hubs).",
                snap.cycle_label,
                snap.elapsed_ms,
                snap.records_decoded,
                snap.cities.len()
            );
            cache.set(NBM_S3_CACHE_KEY, &snap, NBM_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 NBM v4.3 refresh error: {}", e);
            if let Some(stale) = get_cached_nbm_s3(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_hrrr_s3_snapshot(cache: &CacheStore, data_dir: &str) -> Result<HrrrS3Snapshot> {
    if let Some(f) = cache.get_fresh::<HrrrS3Snapshot>(HRRR_S3_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = HRRR_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("HRRR S3 semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<HrrrS3Snapshot>(HRRR_S3_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<HrrrS3Snapshot>("hrrr_worker.py", &lut_dir, 75).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 NOAA HRRR 3km ({}, f{:02}) refreshed in {}ms (AR peak STP={:.2}, MLCAPE={}, SRH0-1={}, smoke={:.1} µg/m³).",
                snap.cycle_label,
                snap.max_forecast_hour,
                snap.elapsed_ms,
                snap.ar_peaks.stp,
                snap.ar_peaks.mlcape_jkg,
                snap.ar_peaks.srh_0_1km,
                snap.ar_peaks.smoke_ugm3
            );
            cache.set(HRRR_S3_CACHE_KEY, &snap, HRRR_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 HRRR 3km refresh error: {}", e);
            if let Some(stale) = get_cached_hrrr_s3(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_rtma_s3_snapshot(cache: &CacheStore, data_dir: &str) -> Result<RtmaS3Snapshot> {
    if let Some(f) = cache.get_fresh::<RtmaS3Snapshot>(RTMA_S3_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = RTMA_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("RTMA S3 semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<RtmaS3Snapshot>(RTMA_S3_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<RtmaS3Snapshot>("rtma_worker.py", &lut_dir, 45).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 NOAA RTMA 2.5km ({}) refreshed in {}ms ({}x{} AR terrain grid).",
                snap.analysis_label, snap.elapsed_ms, snap.grid_size, snap.grid_size
            );
            cache.set(RTMA_S3_CACHE_KEY, &snap, RTMA_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 RTMA 2.5km refresh error: {}", e);
            if let Some(stale) = get_cached_rtma_s3(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_mrms_severe_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<MrmsSevereSnapshot> {
    if let Some(f) = cache.get_fresh::<MrmsSevereSnapshot>(MRMS_SEVERE_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = MRMS_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("MRMS S3 semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<MrmsSevereSnapshot>(MRMS_SEVERE_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<MrmsSevereSnapshot>("mrms_severe_worker.py", &lut_dir, 45).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 NSSL MRMS 1km Severe ({}) refreshed in {}ms (max MESH={:.2}\", max AzShear={:.1}e-3, snow={:.1}%).",
                snap.scan_utc,
                snap.elapsed_ms,
                snap.max_mesh_in,
                snap.max_azshear_0_2km_e3,
                snap.precip_flag_pct.snow
            );
            cache.set(MRMS_SEVERE_CACHE_KEY, &snap, MRMS_TTL_SECS);
            // Record daily peak MRMS 1 km MESH hail & 0-2 km AzShear within 25 miles of each tracked hub
            // so rural Arkansas hail/mesocyclone events verify accurately alongside SPC Local Storm Reports!
            if snap.max_mesh_in >= 0.25 || snap.max_azshear_0_2km_e3 >= 4.0 {
                let now_u = chrono::Utc::now();
                let off = crate::services::ensemble::central_utc_offset_hours(now_u);
                let today_ct = (now_u + chrono::Duration::hours(off))
                    .format("%Y-%m-%d")
                    .to_string();
                for hub_id in crate::services::verification::VERIFICATION_HUB_IDS {
                    let loc = crate::config::find_location(Some(hub_id));
                    let local_mesh = snap
                        .hail_hotspots
                        .iter()
                        .filter(|h| {
                            crate::services::nws::haversine_miles(loc.lat, loc.lon, h.lat, h.lon)
                                <= 25.0
                        })
                        .map(|h| h.mesh_in)
                        .fold(0.0_f64, f64::max);
                    let local_az = snap
                        .rotation_hotspots
                        .iter()
                        .filter(|r| {
                            crate::services::nws::haversine_miles(loc.lat, loc.lon, r.lat, r.lon)
                                <= 25.0
                        })
                        .map(|r| r.azshear_e3 * 1e-3)
                        .fold(0.0_f64, f64::max);
                    cache.record_mrms_severe_peak(&today_ct, hub_id, local_mesh, local_az);
                }
            }
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 MRMS 1km Severe refresh error: {}", e);
            if let Some(stale) = get_cached_mrms_severe(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtma_bilinear_sampling_interpolates_accurately() {
        let snap = RtmaS3Snapshot {
            analysis_utc: "2026-12-20T23:00:00Z".into(),
            analysis_label: "Dec 20 23Z RTMA 2.5km".into(),
            grid_size: 2,
            dom_south: 33.0,
            dom_north: 37.0,
            dom_west: -95.0,
            dom_east: -89.0,
            // Row 0 (North=37): W=40, E=50; Row 1 (South=33): W=60, E=70
            grid_temp_f: vec![40.0, 50.0, 60.0, 70.0],
            grid_dewpoint_f: vec![30.0, 35.0, 45.0, 50.0],
            cities: HashMap::new(),
            elapsed_ms: 100,
        };
        let (t, d) = snap.sample_point(35.0, -92.0).expect("center point");
        assert!((t - 55.0).abs() < 0.1, "expected 55.0F, got {}", t);
        assert!((d - 40.0).abs() < 0.1, "expected 40.0F, got {}", d);
        assert!(snap.sample_point(42.0, -92.0).is_none());
    }

    #[test]
    fn hrrr_and_mrms_ai_notes_gate_on_active_signals() {
        let quiet_mrms = MrmsSevereSnapshot {
            scan_utc: "2026-12-20T23:52:00Z".into(),
            max_mesh_in: 0.0,
            max_azshear_0_2km_e3: 1.2,
            hail_hotspots: vec![],
            rotation_hotspots: vec![],
            precip_flag_pct: MrmsPrecipFlagPct::default(),
            elapsed_ms: 1500,
        };
        assert!(quiet_mrms.ai_severe_note().is_none());

        let active_mrms = MrmsSevereSnapshot {
            max_mesh_in: 1.75,
            hail_hotspots: vec![MrmsHailHotspot {
                lat: 35.08,
                lon: -91.90,
                mesh_in: 1.75,
                nearest_hub: "Beebe".into(),
            }],
            ..quiet_mrms
        };
        let note = active_mrms.ai_severe_note().expect("active hail note");
        assert!(note.contains("1.75\"") && note.contains("Beebe"));

        let ec_active = EcmwfS3Snapshot {
            cycle_utc: "2026-12-20T12:00:00Z".into(),
            cycle_label: "Dec 20 12Z ECMWF IFS 0.25°".into(),
            resolution_km: 25.0,
            records_decoded: 84,
            elapsed_ms: 14000,
            ar_summary: EcmwfArSummary {
                pwat_max_in: 1.45,
                pwat_pct_normal: 220,
                top_pwat_city: Some("Texarkana".into()),
                llj_850_max_kt: 48,
                lapse_700_500_max_c_km: 7.4,
                winter_column_cities: vec!["Harrison (Freezing Rain)".into()],
            },
            cities: HashMap::new(),
        };
        let ec_note = ec_active.ai_upper_air_note().expect("active upper air note");
        assert!(ec_note.contains("220%") && ec_note.contains("48 kt") && ec_note.contains("Freezing Rain"));
    }
}
