//! Direct Zero-Quota AWS S3 Operational NOAA/NSSL GRIB2 Ingestion Service:
//! - NOAA NBM v5.1 2.5 km (`s3://noaa-nbm-grib2-pds`) — True 12h continuous TMAX/TMIN + PoP12 + Snow/Ice/PTYPE/SNOWLR/TSTM
//! - NOAA HRRR 3 km (`s3://noaa-hrrr-bdp-pds`) — MLCAPE/MLCIN, 0–1/0–3 km SRH, 0–6 km shear, STP/SCP, Winter P-Type, HRRR-Smoke
//! - NOAA RTMA 2.5 km (`s3://noaa-rtma-pds`) — Hourly 2.5 km Arkansas terrain temperature/dewpoint analysis
//! - NSSL MRMS 1 km Severe (`s3://noaa-mrms-pds`) — Live 2-min MESH hail, 0–2 km AzShear rotation, PrecipFlag
//! - NOAA GFS 0.25° (`s3://noaa-gfs-bdp-pds`) — Direct zero-quota severe backup, 500 hPa synoptic backup & 10/100 hPa SPV/v'T'
//!
//! 100% FOSS / Open-Data. Every worker runs behind a 1-slot tokio semaphore with `kill_on_drop`
//! timeout protection and SQLite caching + bounded stale fallback so visitor requests never block.

use crate::cache::CacheStore;
use crate::config::domain_locations;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::OnceLock;
use tokio::process::Command;
use tokio::sync::Semaphore;
use tracing::{info, warn};

pub const NBM_S3_CACHE_KEY: &str = "noaa_nbm_s3:v3";
pub const HRRR_S3_CACHE_KEY: &str = "noaa_hrrr_s3:v3";
pub const RTMA_S3_CACHE_KEY: &str = "noaa_rtma_s3:v1";
pub const MRMS_SEVERE_CACHE_KEY: &str = "noaa_mrms_severe:v1";
pub const ECMWF_S3_CACHE_KEY: &str = "ecmwf_s3_upper_air:v1";
pub const RRFS_S3_CACHE_KEY: &str = "noaa_rrfs_s3:v1";
pub const ECMWF_AIFS_CACHE_KEY: &str = "ecmwf_aifs_s3:v1";
pub const ECMWF_AIFS_ENS_CACHE_KEY: &str = "ecmwf_aifs_ens_s3:v1";
pub const NOAA_AIGFS_CACHE_KEY: &str = "noaa_aigfs_s3:v1";
pub const NOAA_AIGEFS_ENS_CACHE_KEY: &str = "noaa_aigefs_ens_s3:v1";
pub const NOAA_NMME_CACHE_KEY: &str = "noaa_nmme_seasonal:v1";
pub const NOAA_GEFS_D48_CACHE_KEY: &str = "noaa_gefs_d48_severe:v1";
pub const HRRR_SUBHF_CACHE_KEY: &str = "noaa_hrrr_subhf:v1";
pub const GFS_S3_SEVERE_CACHE_KEY: &str = "noaa_gfs_s3_severe:v1";
pub const GFS_S3_SYNOPTIC_CACHE_KEY: &str = "noaa_gfs_s3_synoptic:v1";
pub const FLASH_HYDRO_CACHE_KEY: &str = "noaa_nssl_flash_hydro:v1";
pub const DWD_ICON_DIRECT_CACHE_KEY: &str = "dwd_icon_direct:v1";
pub const DWD_ICON_EPS_DIRECT_CACHE_KEY: &str = "dwd_icon_eps_direct:v1";
pub const ECCC_DIRECT_CACHE_KEY: &str = "eccc_direct:v1";
pub const ECCC_GEPS_DIRECT_CACHE_KEY: &str = "eccc_geps_direct:v1";
pub const URMA_LATEST_CACHE_KEY: &str = "noaa_urma_s3:v1";

const NBM_TTL_SECS: i64 = 10_800; // 3 hours
const HRRR_TTL_SECS: i64 = 3_600; // 1 hour
const RTMA_TTL_SECS: i64 = 1_800; // 30 minutes
const MRMS_TTL_SECS: i64 = 600; // 10 minutes
const FLASH_HYDRO_TTL_SECS: i64 = 900; // 15 minutes
const ECMWF_TTL_SECS: i64 = 21_600; // 6 hours
const RRFS_TTL_SECS: i64 = 7_200; // 2 hours
const ECMWF_AIFS_TTL_SECS: i64 = 21_600; // 6 hours
const ECMWF_AIFS_ENS_TTL_SECS: i64 = 21_600; // 6 hours
const NOAA_AIGFS_TTL_SECS: i64 = 21_600; // 6 hours
const NOAA_AIGEFS_ENS_TTL_SECS: i64 = 21_600; // 6 hours
const NOAA_NMME_TTL_SECS: i64 = 86_400; // 24 hours (updates monthly around the 8th)
const NOAA_GEFS_D48_TTL_SECS: i64 = 21_600; // 6 hours
const HRRR_SUBHF_TTL_SECS: i64 = 1_800; // 30 minutes
const GFS_S3_SEVERE_TTL_SECS: i64 = 10_800; // 3 hours
const GFS_S3_SYNOPTIC_TTL_SECS: i64 = 21_600; // 6 hours
const DWD_ICON_TTL_SECS: i64 = 14_400; // 4 hours (refreshes every 6h cycle)
const ECCC_TTL_SECS: i64 = 14_400; // 4 hours (refreshes every 6h/12h cycle)
const URMA_LATEST_TTL_SECS: i64 = 3_600; // 1 hour

static NBM_SEM: OnceLock<Semaphore> = OnceLock::new();
static HRRR_SEM: OnceLock<Semaphore> = OnceLock::new();
static RTMA_SEM: OnceLock<Semaphore> = OnceLock::new();
static MRMS_SEM: OnceLock<Semaphore> = OnceLock::new();
static FLASH_HYDRO_SEM: OnceLock<Semaphore> = OnceLock::new();
static ECMWF_SEM: OnceLock<Semaphore> = OnceLock::new();
static RRFS_SEM: OnceLock<Semaphore> = OnceLock::new();
static ECMWF_AIFS_SEM: OnceLock<Semaphore> = OnceLock::new();
static ECMWF_AIFS_ENS_SEM: OnceLock<Semaphore> = OnceLock::new();
static NOAA_AIGFS_SEM: OnceLock<Semaphore> = OnceLock::new();
static NOAA_AIGEFS_ENS_SEM: OnceLock<Semaphore> = OnceLock::new();
static NOAA_NMME_SEM: OnceLock<Semaphore> = OnceLock::new();
static NOAA_GEFS_D48_SEM: OnceLock<Semaphore> = OnceLock::new();
static HRRR_SUBHF_SEM: OnceLock<Semaphore> = OnceLock::new();
static GFS_S3_SEVERE_SEM: OnceLock<Semaphore> = OnceLock::new();
static GFS_S3_SYNOPTIC_SEM: OnceLock<Semaphore> = OnceLock::new();
static DWD_ICON_DET_SEM: OnceLock<Semaphore> = OnceLock::new();
static DWD_ICON_ENS_SEM: OnceLock<Semaphore> = OnceLock::new();
static ECCC_DET_SEM: OnceLock<Semaphore> = OnceLock::new();
static ECCC_ENS_SEM: OnceLock<Semaphore> = OnceLock::new();
static URMA_LATEST_SEM: OnceLock<Semaphore> = OnceLock::new();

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
    #[serde(default)]
    pub snow_p10_in: f64,
    pub snow_p50_in: f64,
    pub snow_p90_in: f64,
    #[serde(default)]
    pub snow_prob_1in_pct: u8,
    #[serde(default)]
    pub snow_prob_4in_pct: u8,
    #[serde(default)]
    pub snowlr_p50: Option<f64>,
    pub ice_in: f64,
    #[serde(default)]
    pub ice_p10_in: f64,
    #[serde(default)]
    pub ice_p50_in: f64,
    #[serde(default)]
    pub ice_p90_in: f64,
    #[serde(default)]
    pub ice_prob_010_pct: u8,
    #[serde(default)]
    pub ice_prob_025_pct: u8,
    #[serde(default)]
    pub ptype_rain_pct: u8,
    #[serde(default)]
    pub ptype_fzra_pct: u8,
    #[serde(default)]
    pub ptype_snow_pct: u8,
    #[serde(default)]
    pub ptype_sleet_pct: u8,
    pub tstm_max_pct: u8,
    pub gust_max_mph: u16,
    #[serde(default)]
    pub min_vis_mi: Option<f64>,
    #[serde(default)]
    pub vis_lt1_max_pct: u8,
    #[serde(default)]
    pub fzfg_min_vis_mi: Option<f64>,
    #[serde(default)]
    pub fzfg_vis_lt1_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GfsS3SevereCity {
    pub peak_cape: i32,
    pub peak_gust_mph: i32,
    pub min_frz_ft: i32,
    pub srh_0_1km: i32,
    pub srh_0_3km: i32,
    pub shear_0_6km_kt: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GfsS3SevereSnapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub regional_frz_ft: i32,
    pub ar_peak_srh_0_1km: i32,
    pub ar_peak_srh_0_3km: i32,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub cities: HashMap<String, GfsS3SevereCity>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GfsS3SynopticPoint {
    pub lat: f64,
    pub lon: f64,
    pub z500_dam: Option<f64>,
    pub u500_kt: Option<f64>,
    pub v500_kt: Option<f64>,
    pub t850_c: Option<f64>,
    pub jet250_kt: Option<f64>,
    pub prmsl_hpa: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GfsS3SpvPoint {
    pub fh: u16,
    pub date: String,
    pub u10_60n_ms: Option<f64>,
    pub t10_polar_c: Option<f64>,
    pub vt100_hem_kms: Option<f64>,
    pub vt100_na_kms: Option<f64>,
    pub vt100_sib_kms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GfsS3SynopticSnapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub lats: Vec<f64>,
    pub lons: Vec<f64>,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub synoptic_days: HashMap<String, Vec<GfsS3SynopticPoint>>,
    #[serde(default)]
    pub spv_series: Vec<GfsS3SpvPoint>,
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
    #[serde(default)]
    pub vis_mi: Option<f64>,
    #[serde(default)]
    pub vis_lt1_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NbmS3Snapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub resolution_km: f64,
    #[serde(default)]
    pub raster_grid_n: Option<usize>,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub cities: HashMap<String, Vec<NbmCityDay>>,
    #[serde(default)]
    pub hourly: HashMap<String, Vec<NbmHourlyPoint>>,
}

impl NbmS3Snapshot {
    /// Looks up true 12h NBM v4.3 daily guidance: exact hub match first, then native 2.5 km
    /// `128×128` Arkansas statewide raster interpolation for all 3,605 towns & custom map clicks,
    /// falling back to nearest hub within 20 miles only if the raster file is absent.
    pub fn lookup_day(&self, city_id: &str, lat: f64, lon: f64, date_iso: &str) -> Option<Cow<'_, NbmCityDay>> {
        if let Some(rows) = self.cities.get(city_id) {
            if let Some(r) = rows.iter().find(|r| r.date == date_iso) {
                return Some(Cow::Borrowed(r));
            }
        }
        if let Some(raster_day) = crate::services::ar_rasters::sample_nbm_day(&self.cycle_utc, lat, lon, date_iso) {
            return Some(Cow::Owned(raster_day));
        }
        let mut best: Option<(f64, &Vec<NbmCityDay>)> = None;
        for loc in domain_locations() {
            if let Some(r) = self.cities.get(&loc.id) {
                let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                if d <= 20.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                    best = Some((d, r));
                }
            }
        }
        best?.1.iter().find(|r| r.date == date_iso).map(Cow::Borrowed)
    }

    /// Looks up exact 2.5 km NBM hourly point (`YYYY-MM-DDTHH:00` CT): exact hub match first,
    /// then native `128×128` statewide raster bilinear+temporal interpolation for all 3,605 towns.
    pub fn lookup_hourly(
        &self,
        city_id: &str,
        lat: f64,
        lon: f64,
        time_ct: &str,
    ) -> Option<Cow<'_, NbmHourlyPoint>> {
        let key_hr = time_ct.get(0..16).unwrap_or(time_ct);
        if let Some(rows) = self.hourly.get(city_id) {
            if let Some(r) = rows.iter().find(|r| r.time_ct == key_hr) {
                return Some(Cow::Borrowed(r));
            }
        }
        if let Some(raster_hr) = crate::services::ar_rasters::sample_nbm_hourly(&self.cycle_utc, lat, lon, key_hr) {
            return Some(Cow::Owned(raster_hr));
        }
        let mut best: Option<(f64, &Vec<NbmHourlyPoint>)> = None;
        for loc in domain_locations() {
            if let Some(r) = self.hourly.get(&loc.id) {
                let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                if d <= 20.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                    best = Some((d, r));
                }
            }
        }
        best?.1.iter().find(|r| r.time_ct == key_hr).map(Cow::Borrowed)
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
    #[serde(default)]
    pub shear_0_3km_kt: i32,
    #[serde(default)]
    pub shear_0_1km_kt: i32,
    #[serde(default)]
    pub sherbs3: f64,
    #[serde(default)]
    pub mosh: f64,
    #[serde(default)]
    pub cape_0_3km_jkg: i32,
    #[serde(default)]
    pub muli_k: Option<f64>,
    pub stp: f64,
    pub scp: f64,
    pub uh25_max: f64,
    pub gust_mph: i32,
    pub refc_dbz: f64,
    pub smoke_ugm3: f64,
    pub winter_ptype: String,
    #[serde(default)]
    pub snow_depth_in: f64,
    #[serde(default)]
    pub soil_moisture_pct: Option<f64>,
    #[serde(default)]
    pub min_vis_mi: Option<f64>,
    #[serde(default)]
    pub min_fzfg_vis_mi: Option<f64>,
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
    #[serde(default)]
    pub shear_0_3km_kt: i32,
    #[serde(default)]
    pub sherbs3: f64,
    #[serde(default)]
    pub mosh: f64,
    #[serde(default)]
    pub cape_0_3km_jkg: i32,
    pub uh25_max: f64,
    pub smoke_ugm3: f64,
    pub top_smoke_city: Option<String>,
    pub winter_cities: Vec<String>,
    #[serde(default)]
    pub max_snow_depth_in: f64,
    #[serde(default)]
    pub top_snow_city: Option<String>,
    #[serde(default)]
    pub min_soil_moisture_pct: Option<f64>,
    #[serde(default)]
    pub driest_soil_city: Option<String>,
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
    #[serde(default)]
    pub vis_mi: Option<f64>,
    pub winter_ptype: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HrrrS3Snapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub resolution_km: f64,
    pub max_forecast_hour: u16,
    #[serde(default)]
    pub raster_grid_n: Option<usize>,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub ar_peaks: HrrrArPeaks,
    pub cities: HashMap<String, HrrrCityMetrics>,
    #[serde(default)]
    pub hourly: HashMap<String, Vec<HrrrHourlyPoint>>,
}

impl HrrrS3Snapshot {
    pub fn lookup_city(&self, city_id: &str, lat: f64, lon: f64) -> Option<Cow<'_, HrrrCityMetrics>> {
        if let Some(m) = self.cities.get(city_id) {
            return Some(Cow::Borrowed(m));
        }
        if let Some(rm) = crate::services::ar_rasters::sample_hrrr_city(&self.cycle_utc, lat, lon) {
            return Some(Cow::Owned(rm));
        }
        let mut best: Option<(f64, &HrrrCityMetrics)> = None;
        for loc in domain_locations() {
            if let Some(m) = self.cities.get(&loc.id) {
                let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                if d <= 35.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                    best = Some((d, m));
                }
            }
        }
        best.map(|(_, m)| Cow::Borrowed(m))
    }

    pub fn lookup_hourly(
        &self,
        city_id: &str,
        lat: f64,
        lon: f64,
        time_ct: &str,
    ) -> Option<Cow<'_, HrrrHourlyPoint>> {
        let key_hr = time_ct.get(0..16).unwrap_or(time_ct);
        if let Some(rows) = self.hourly.get(city_id) {
            if let Some(r) = rows.iter().find(|r| r.time_ct == key_hr) {
                return Some(Cow::Borrowed(r));
            }
        }
        if let Some(rh) = crate::services::ar_rasters::sample_hrrr_hourly(&self.cycle_utc, lat, lon, key_hr) {
            return Some(Cow::Owned(rh));
        }
        let mut best: Option<(f64, &Vec<HrrrHourlyPoint>)> = None;
        for loc in domain_locations() {
            if let Some(r) = self.hourly.get(&loc.id) {
                let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                if d <= 25.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                    best = Some((d, r));
                }
            }
        }
        best?.1.iter().find(|r| r.time_ct == key_hr).map(Cow::Borrowed)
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
        if c.snow_depth_in >= 1.0 {
            parts.push(format!(
                "HRRR 3km snowpack on ground ({:.1}\" — strong overnight radiative cooling & daytime albedo suppression)",
                c.snow_depth_in
            ));
        }
        let cur_month = chrono::Datelike::month(&chrono::Utc::now());
        if (4..=10).contains(&cur_month) {
            if let Some(sm) = c.soil_moisture_pct.filter(|&v| v >= 1.5 && v <= 16.0) {
                parts.push(format!(
                    "dry flash-drought topsoil ({:.0}% moisture availability — heightened afternoon dry-soil heating)",
                    sm
                ));
            }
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
    /// Bilinear interpolation of the native 2.5 km NOAA RTMA Arkansas analysis grid at any `(lat, lon)`.
    /// Prefers the live `128×128` RAM raster when available and falls back to the embedded `32×32` JSON grid.
    pub fn sample_point(&self, lat: f64, lon: f64) -> Option<(f64, f64)> {
        if let Some(pt) = crate::services::ar_rasters::sample_rtma_point(&self.analysis_utc, lat, lon) {
            return Some(pt);
        }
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
    #[serde(default)]
    pub max_azshear_3_6km_e3: f64,
    pub hail_hotspots: Vec<MrmsHailHotspot>,
    pub rotation_hotspots: Vec<MrmsRotationHotspot>,
    #[serde(default)]
    pub mid_rotation_hotspots: Vec<MrmsRotationHotspot>,
    pub precip_flag_pct: MrmsPrecipFlagPct,
    pub elapsed_ms: u64,
}

impl MrmsSevereSnapshot {
    /// Exact max-pooled 1 km MRMS Severe lookup `(mesh_in, azshear_e3, pflag)` at any Arkansas `(lat, lon)`.
    #[allow(dead_code)]
    pub fn sample_point(&self, lat: f64, lon: f64) -> Option<(f64, f64, i32)> {
        crate::services::ar_rasters::sample_mrms_point(lat, lon)
    }

    pub fn ai_severe_note(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if self.max_mesh_in >= 0.75 {
            let loc = self
                .hail_hotspots
                .first()
                .map(|h| format!(" near {}", h.nearest_hub))
                .unwrap_or_default();
            parts.push(format!("live radar hail core near {:.2}\"{}", self.max_mesh_in, loc));
        }
        // Only cite MRMS low-level rotation if colocated within ~30 mi of an active >=0.75" hail-bearing storm core
        // (prevents Ozark/Ouachita terrain clear-air AzShear clutter near Van Buren/Mena from polluting AI briefings!)
        if self.max_mesh_in >= 0.75 && self.max_azshear_0_2km_e3 >= 8.0 {
            if let Some(rot) = self.rotation_hotspots.iter().find(|r| {
                r.azshear_e3 >= 8.0
                    && self.hail_hotspots.iter().any(|h| {
                        h.mesh_in >= 0.75
                            && (r.lat - h.lat).abs() <= 0.45
                            && (r.lon - h.lon).abs() <= 0.50
                    })
            }) {
                parts.push(format!(
                    "localized storm rotation near {}",
                    rot.nearest_hub
                ));
            }
        }
        if self.precip_flag_pct.snow >= 1.0 {
            parts.push(format!("live radar snow coverage {:.1}% of AR domain", self.precip_flag_pct.snow));
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!("Live 1km radar scan ({}): {}.", self.scan_utc, parts.join("; ")))
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcmwfDayProfile {
    pub date: String,
    pub winter_profile: String,
    pub t850_c: f64,
    pub t925_c: f64,
    #[serde(default)]
    pub tw850_c: Option<f64>,
    pub warm_nose_c: f64,
    #[serde(default)]
    pub bourgouin_pa_jkg: Option<f64>,
    #[serde(default)]
    pub bourgouin_na_jkg: Option<f64>,
    #[serde(default)]
    pub ice_nucleation: Option<bool>,
    pub pwat_in: f64,
    pub llj_850_kt: i32,
    #[serde(default)]
    pub shear_0_3km_kt: Option<i32>,
    #[serde(default)]
    pub omega_700_pa_s: Option<f64>,
    pub lapse_700_500_c_km: f64,
    #[serde(default)]
    pub lapse_0_3km_c_km: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcmwfCityMetrics {
    pub pwat_max_in: f64,
    pub pwat_pct_normal: i32,
    pub llj_850_max_kt: i32,
    #[serde(default)]
    pub shear_0_3km_max_kt: Option<i32>,
    pub lapse_700_500_max_c_km: f64,
    #[serde(default)]
    pub lapse_0_3km_max_c_km: Option<f64>,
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
    match run_json_worker::<EcmwfS3Snapshot>("ecmwf_s3_worker.py", &lut_dir, 120).await {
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

/// Physical Arkansas land-surface bust protection from 3 km HRRR/RRFS `SNOD` (snow depth)
/// and surface soil moisture (`MSTAV` %):
/// 1. Post-Snowpack Radiative Cooling & Albedo (`snow_depth_in >= 1.0"`): NWP models under-cool
///    calm clear Arkansas nights over fresh snowpack by 3–7°F and over-warm sunny snow-covered afternoons.
/// 2. Warm-Season Flash-Drought Dry-Soil Sensible Heating (`Apr–Oct`, `soil_moisture_pct <= 22%`, sunny):
///    When topsoil moisture collapses, reduced evapotranspiration drives 1.5–3°F hotter afternoons.
pub fn snow_soil_albedo_temp_shift_f(
    snow_depth_in: f64,
    soil_moisture_pct: Option<f64>,
    high_phase: f64,
    cloud_pct: f64,
    wind_mph: f64,
    month: u32,
) -> f64 {
    let cloud_f = (cloud_pct / 100.0).clamp(0.0, 1.0);
    let sun_f = (1.0 - cloud_f).clamp(0.0, 1.0);
    let calm_clear = (sun_f * (1.0 - (wind_mph / 11.0).clamp(0.0, 1.0))).clamp(0.0, 1.0);

    let mut shift = 0.0_f64;
    if snow_depth_in.is_finite() && snow_depth_in >= 1.0 {
        let snow_scale = ((snow_depth_in - 1.0) / 4.0).clamp(0.0, 1.0);
        // Strong nocturnal snow-emissivity radiative cooling on calm clear nights (-1.4 to -4.0°F)
        let night_cool = -(1.4 + 2.6 * snow_scale) * calm_clear * (1.0 - high_phase);
        // Sunny daytime snow-albedo suppression (-0.8 to -2.2°F)
        let day_cool = -(0.8 + 1.4 * snow_scale) * sun_f * high_phase;
        shift += night_cool + day_cool;
    } else if (4..=10).contains(&month) {
        if let Some(sm) = soil_moisture_pct.filter(|v| v.is_finite() && *v >= 1.5 && *v <= 16.0) {
            let dry_f = ((16.0 - sm) / 10.0).clamp(0.0, 1.0);
            // Warm-season dry-soil sensible heating boosts sunny afternoon highs (+0.4 to +2.4°F)
            shift += 2.4 * dry_f * sun_f * high_phase;
        }
    }
    shift.clamp(-4.5, 2.5)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RrfsCityMetrics {
    pub mlcape_jkg: i32,
    pub srh_0_1km: i32,
    pub uh25_max: f64,
    pub gust_mph: i32,
    pub refc_dbz: f64,
    #[serde(default)]
    pub snow_depth_in: f64,
    #[serde(default)]
    pub soilw_10cm: Option<f64>,
    #[serde(default)]
    pub soil_moisture_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RrfsHourlyPoint {
    pub time_ct: String,
    pub temp_f: Option<f64>,
    pub dew_f: Option<f64>,
    pub wind_mph: Option<f64>,
    pub cloud_pct: Option<f64>,
    pub qpf_in: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RrfsArPeaks {
    pub mlcape_jkg: i32,
    pub srh_0_1km: i32,
    pub uh25_max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RrfsS3Snapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub resolution_km: f64,
    pub max_forecast_hour: u16,
    #[serde(default)]
    pub raster_grid_n: Option<usize>,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub ar_peaks: RrfsArPeaks,
    pub cities: HashMap<String, RrfsCityMetrics>,
    #[serde(default)]
    pub hourly: HashMap<String, Vec<RrfsHourlyPoint>>,
}

impl RrfsS3Snapshot {
    pub fn lookup_city(&self, city_id: &str, lat: f64, lon: f64) -> Option<Cow<'_, RrfsCityMetrics>> {
        if let Some(m) = self.cities.get(city_id) {
            return Some(Cow::Borrowed(m));
        }
        if let Some(rm) = crate::services::ar_rasters::sample_rrfs_city(&self.cycle_utc, lat, lon) {
            return Some(Cow::Owned(rm));
        }
        let mut best: Option<(f64, &RrfsCityMetrics)> = None;
        for loc in domain_locations() {
            if let Some(m) = self.cities.get(&loc.id) {
                let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                if d <= 30.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                    best = Some((d, m));
                }
            }
        }
        best.map(|(_, m)| Cow::Borrowed(m))
    }

    pub fn lookup_hourly(
        &self,
        city_id: &str,
        lat: f64,
        lon: f64,
        time_ct: &str,
    ) -> Option<Cow<'_, RrfsHourlyPoint>> {
        let key_hr = time_ct.get(0..16).unwrap_or(time_ct);
        if let Some(rows) = self.hourly.get(city_id) {
            if let Some(r) = rows.iter().find(|r| r.time_ct == key_hr) {
                return Some(Cow::Borrowed(r));
            }
        }
        if let Some(rh) = crate::services::ar_rasters::sample_rrfs_hourly(&self.cycle_utc, lat, lon, key_hr) {
            return Some(Cow::Owned(rh));
        }
        let mut best: Option<(f64, &Vec<RrfsHourlyPoint>)> = None;
        for loc in domain_locations() {
            if let Some(r) = self.hourly.get(&loc.id) {
                let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                if d <= 25.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                    best = Some((d, r));
                }
            }
        }
        best?.1.iter().find(|r| r.time_ct == key_hr).map(Cow::Borrowed)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AifsCityDay {
    pub date: String,
    pub tmax_f: Option<f64>,
    pub tmin_f: Option<f64>,
    pub qpf_in: f64,
    pub wind_max_mph: u16,
    pub gh500_dam: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcmwfAifsSnapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub resolution_km: f64,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub cities: HashMap<String, Vec<AifsCityDay>>,
}

impl EcmwfAifsSnapshot {
    pub fn lookup_day(&self, city_id: &str, lat: f64, lon: f64, date_iso: &str) -> Option<&AifsCityDay> {
        let rows = self.cities.get(city_id).or_else(|| {
            let mut best: Option<(f64, &Vec<AifsCityDay>)> = None;
            for loc in domain_locations() {
                if let Some(r) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 35.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, r));
                    }
                }
            }
            best.map(|(_, r)| r)
        })?;
        rows.iter().find(|r| r.date == date_iso)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AifsEnsCityDay {
    pub date: String,
    pub high_p10_f: Option<f64>,
    pub high_p50_f: Option<f64>,
    pub high_p90_f: Option<f64>,
    pub low_p10_f: Option<f64>,
    pub low_p50_f: Option<f64>,
    pub low_p90_f: Option<f64>,
    #[serde(default)]
    pub pop_pct: u8,
    #[serde(default)]
    pub snow_prob_pct: u8,
    #[serde(default)]
    pub qpf_p50_in: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcmwfAifsEnsSnapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub member_count: usize,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub cities: HashMap<String, Vec<AifsEnsCityDay>>,
}

impl EcmwfAifsEnsSnapshot {
    #[allow(dead_code)]
    pub fn lookup_day(&self, city_id: &str, lat: f64, lon: f64, date_iso: &str) -> Option<&AifsEnsCityDay> {
        let rows = self.cities.get(city_id).or_else(|| {
            let mut best: Option<(f64, &Vec<AifsEnsCityDay>)> = None;
            for loc in domain_locations() {
                if let Some(r) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 35.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, r));
                    }
                }
            }
            best.map(|(_, r)| r)
        })?;
        rows.iter().find(|r| r.date == date_iso)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoaaAigefsEnsSnapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub member_count: usize,
    #[serde(default)]
    pub total_pool_members: usize,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub cities: HashMap<String, Vec<AifsEnsCityDay>>,
}

impl NoaaAigefsEnsSnapshot {
    #[allow(dead_code)]
    pub fn lookup_day(&self, city_id: &str, lat: f64, lon: f64, date_iso: &str) -> Option<&AifsEnsCityDay> {
        let rows = self.cities.get(city_id).or_else(|| {
            let mut best: Option<(f64, &Vec<AifsEnsCityDay>)> = None;
            for loc in domain_locations() {
                if let Some(r) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 35.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, r));
                    }
                }
            }
            best.map(|(_, r)| r)
        })?;
        rows.iter().find(|r| r.date == date_iso)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NmmeRegionMetrics {
    pub temp_anomaly_f: Option<f64>,
    pub precip_anomaly_pct: Option<i32>,
    pub prob_above_temp_pct: u8,
    pub prob_near_temp_pct: u8,
    pub prob_below_temp_pct: u8,
    pub prob_above_precip_pct: u8,
    pub prob_near_precip_pct: u8,
    pub prob_below_precip_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NmmeMonthSlice {
    pub lead_idx: usize,
    pub month: u32,
    pub year: i32,
    pub month_label: String,
    pub temp_anomaly_f: Option<f64>,
    pub precip_anomaly_pct: Option<i32>,
    pub prob_above_temp_pct: u8,
    pub prob_near_temp_pct: u8,
    pub prob_below_temp_pct: u8,
    pub prob_above_precip_pct: u8,
    pub prob_near_precip_pct: u8,
    pub prob_below_precip_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoaaNmmeSnapshot {
    pub init_ym: String,
    pub init_label: String,
    #[serde(default)]
    pub models_used: Vec<String>,
    pub model_count: usize,
    pub lead_1m_idx: usize,
    pub lead_3m_idx: usize,
    pub elapsed_ms: u64,
    pub horizon_1m: HashMap<String, NmmeRegionMetrics>,
    pub horizon_3m: HashMap<String, NmmeRegionMetrics>,
    #[serde(default)]
    pub monthly_slices: Vec<NmmeMonthSlice>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GefsDay48FeaturesSnapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    /// date_iso -> city_id -> 21-feature CSU GEFS-MLP vector
    pub days: HashMap<String, HashMap<String, Vec<f64>>>,
}

impl GefsDay48FeaturesSnapshot {
    pub fn lookup_features(&self, city_id: &str, lat: f64, lon: f64, date_iso: &str) -> Option<&[f64]> {
        let by_city = self.days.get(date_iso)?;
        if let Some(v) = by_city.get(city_id) {
            return Some(v.as_slice());
        }
        let mut best: Option<(f64, &Vec<f64>)> = None;
        for loc in domain_locations() {
            if let Some(v) = by_city.get(&loc.id) {
                let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                if d <= 45.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                    best = Some((d, v));
                }
            }
        }
        best.map(|(_, v)| v.as_slice())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AigfsCityDay {
    pub date: String,
    pub tmax_f: Option<f64>,
    pub tmin_f: Option<f64>,
    pub dew_max_f: Option<f64>,
    #[serde(default)]
    pub qpf_in: f64,
    #[serde(default)]
    pub wind_max_mph: i32,
    pub gh500_dam: Option<f64>,
    pub t850_c: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoaaAigfsSnapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub cities: HashMap<String, Vec<AigfsCityDay>>,
}

impl NoaaAigfsSnapshot {
    #[allow(dead_code)]
    pub fn lookup_day(&self, city_id: &str, lat: f64, lon: f64, date_iso: &str) -> Option<&AigfsCityDay> {
        let rows = self.cities.get(city_id).or_else(|| {
            let mut best: Option<(f64, &Vec<AigfsCityDay>)> = None;
            for loc in domain_locations() {
                if let Some(r) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 35.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, r));
                    }
                }
            }
            best.map(|(_, r)| r)
        })?;
        rows.iter().find(|r| r.date == date_iso)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HrrrSubhfCity {
    pub peak_refc_dbz: f64,
    pub peak_gust_mph: i32,
    pub peak_15m_rain_in: f64,
    pub max_15m_temp_drop_f: f64,
    pub storm_arrival_ct: Option<String>,
    pub storm_peak_ct: Option<String>,
    pub storm_end_ct: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HrrrSubhfArSummary {
    pub active_storms: bool,
    pub active_hub_count: usize,
    pub max_refc_dbz: f64,
    pub max_gust_mph: i32,
    pub max_15m_rain_in: f64,
    pub first_arrival_hub: Option<String>,
    pub first_arrival_ct: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HrrrSubhourlySnapshot {
    pub cycle_utc: String,
    pub cycle_label: String,
    pub resolution_km: f64,
    pub window_hours: u16,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub ar_summary: HrrrSubhfArSummary,
    pub cities: HashMap<String, HrrrSubhfCity>,
}

impl HrrrSubhourlySnapshot {
    pub fn lookup_city(&self, city_id: &str, lat: f64, lon: f64) -> Option<&HrrrSubhfCity> {
        self.cities.get(city_id).or_else(|| {
            let mut best: Option<(f64, &HrrrSubhfCity)> = None;
            for loc in domain_locations() {
                if let Some(m) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 25.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, m));
                    }
                }
            }
            best.map(|(_, m)| m)
        })
    }

    pub fn ai_city_timing_note(&self, city_id: &str, lat: f64, lon: f64) -> Option<String> {
        let c = self.lookup_city(city_id, lat, lon)?;
        if let Some(ref arr) = c.storm_arrival_ct {
            let end_s = c.storm_end_ct.as_deref().unwrap_or(arr);
            let mut note = format!(
                "15-min HRRR storm timing ({}): convective line/core arrives ~{}, clears ~{} (peak {:.0} dBZ, gusts {} mph",
                self.cycle_label, arr, end_s, c.peak_refc_dbz, c.peak_gust_mph
            );
            if c.peak_15m_rain_in >= 0.25 {
                note.push_str(&format!(", 15-min rain burst {:.2}\"", c.peak_15m_rain_in));
            }
            if c.max_15m_temp_drop_f >= 5.0 {
                note.push_str(&format!(", sharp {:.0}°F/15m outflow drop", c.max_15m_temp_drop_f));
            }
            note.push_str(").");
            Some(note)
        } else {
            None
        }
    }

    pub fn ai_domain_timing_note(&self) -> Option<String> {
        let s = &self.ar_summary;
        if !s.active_storms {
            return None;
        }
        let first = match (&s.first_arrival_hub, &s.first_arrival_ct) {
            (Some(h), Some(t)) => format!("; first impact near {} around {}", h, t),
            _ => String::new(),
        };
        Some(format!(
            "15-Min HRRR 0–6h storm tracker ({}): {} AR hubs impacted, peak {:.0} dBZ / {} mph gusts / {:.2}\" 15-min rain burst{}.",
            self.cycle_label, s.active_hub_count, s.max_refc_dbz, s.max_gust_mph, s.max_15m_rain_in, first
        ))
    }
}

pub fn get_cached_rrfs_s3(cache: &CacheStore) -> Option<RrfsS3Snapshot> {
    if let Some(f) = cache.get_fresh::<RrfsS3Snapshot>(RRFS_S3_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<RrfsS3Snapshot>(RRFS_S3_CACHE_KEY)
        .filter(|(_, age)| *age <= 28_800)
        .map(|(v, _)| v)
}

pub fn get_cached_ecmwf_aifs(cache: &CacheStore) -> Option<EcmwfAifsSnapshot> {
    if let Some(f) = cache.get_fresh::<EcmwfAifsSnapshot>(ECMWF_AIFS_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<EcmwfAifsSnapshot>(ECMWF_AIFS_CACHE_KEY)
        .filter(|(_, age)| *age <= 86_400)
        .map(|(v, _)| v)
}

pub fn get_cached_ecmwf_aifs_ens(cache: &CacheStore) -> Option<EcmwfAifsEnsSnapshot> {
    if let Some(f) = cache.get_fresh::<EcmwfAifsEnsSnapshot>(ECMWF_AIFS_ENS_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<EcmwfAifsEnsSnapshot>(ECMWF_AIFS_ENS_CACHE_KEY)
        .filter(|(_, age)| *age <= 86_400)
        .map(|(v, _)| v)
}

pub fn get_cached_noaa_aigfs(cache: &CacheStore) -> Option<NoaaAigfsSnapshot> {
    if let Some(f) = cache.get_fresh::<NoaaAigfsSnapshot>(NOAA_AIGFS_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<NoaaAigfsSnapshot>(NOAA_AIGFS_CACHE_KEY)
        .filter(|(_, age)| *age <= 86_400)
        .map(|(v, _)| v)
}

pub fn get_cached_noaa_aigefs_ens(cache: &CacheStore) -> Option<NoaaAigefsEnsSnapshot> {
    if let Some(f) = cache.get_fresh::<NoaaAigefsEnsSnapshot>(NOAA_AIGEFS_ENS_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<NoaaAigefsEnsSnapshot>(NOAA_AIGEFS_ENS_CACHE_KEY)
        .filter(|(_, age)| *age <= 86_400)
        .map(|(v, _)| v)
}

pub fn get_cached_noaa_nmme(cache: &CacheStore) -> Option<NoaaNmmeSnapshot> {
    if let Some(f) = cache.get_fresh::<NoaaNmmeSnapshot>(NOAA_NMME_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<NoaaNmmeSnapshot>(NOAA_NMME_CACHE_KEY)
        .filter(|(_, age)| *age <= 1_209_600) // Up to 14 days stale OK for monthly seasonal NMME
        .map(|(v, _)| v)
}

pub fn get_cached_gefs_d48(cache: &CacheStore) -> Option<GefsDay48FeaturesSnapshot> {
    if let Some(f) = cache.get_fresh::<GefsDay48FeaturesSnapshot>(NOAA_GEFS_D48_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<GefsDay48FeaturesSnapshot>(NOAA_GEFS_D48_CACHE_KEY)
        .filter(|(_, age)| *age <= 86_400)
        .map(|(v, _)| v)
}

pub fn get_cached_hrrr_subhf(cache: &CacheStore) -> Option<HrrrSubhourlySnapshot> {
    if let Some(f) = cache.get_fresh::<HrrrSubhourlySnapshot>(HRRR_SUBHF_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<HrrrSubhourlySnapshot>(HRRR_SUBHF_CACHE_KEY)
        .filter(|(_, age)| *age <= 10_800)
        .map(|(v, _)| v)
}

pub async fn fetch_rrfs_s3_snapshot(cache: &CacheStore, data_dir: &str) -> Result<RrfsS3Snapshot> {
    if let Some(f) = cache.get_fresh::<RrfsS3Snapshot>(RRFS_S3_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = RRFS_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("RRFS semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<RrfsS3Snapshot>(RRFS_S3_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<RrfsS3Snapshot>("rrfs_s3_worker.py", &lut_dir, 110).await {
        Ok(snap) => {
            info!(
                "Direct Operational NOAA {} (f{:02}) refreshed in {}ms ({} records, AR max UH={:.0}, MLCAPE={}).",
                snap.cycle_label, snap.max_forecast_hour, snap.elapsed_ms, snap.records_decoded,
                snap.ar_peaks.uh25_max, snap.ar_peaks.mlcape_jkg
            );
            cache.set(RRFS_S3_CACHE_KEY, &snap, RRFS_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct NOAA RRFS 3km refresh error: {}", e);
            if let Some(stale) = get_cached_rrfs_s3(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_ecmwf_aifs_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<EcmwfAifsSnapshot> {
    if let Some(f) = cache.get_fresh::<EcmwfAifsSnapshot>(ECMWF_AIFS_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = ECMWF_AIFS_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("ECMWF AIFS semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<EcmwfAifsSnapshot>(ECMWF_AIFS_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<EcmwfAifsSnapshot>("ecmwf_aifs_worker.py", &lut_dir, 110).await {
        Ok(snap) => {
            info!(
                "Direct Open-Data {} refreshed in {}ms ({} records, {} AR hubs).",
                snap.cycle_label, snap.elapsed_ms, snap.records_decoded, snap.cities.len()
            );
            cache.set(ECMWF_AIFS_CACHE_KEY, &snap, ECMWF_AIFS_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct ECMWF AIFS 0.25° refresh error: {}", e);
            if let Some(stale) = get_cached_ecmwf_aifs(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_ecmwf_aifs_ens_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<EcmwfAifsEnsSnapshot> {
    if let Some(f) = cache.get_fresh::<EcmwfAifsEnsSnapshot>(ECMWF_AIFS_ENS_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = ECMWF_AIFS_ENS_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("ECMWF AIFS-ENS semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<EcmwfAifsEnsSnapshot>(ECMWF_AIFS_ENS_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<EcmwfAifsEnsSnapshot>("aifs_ens_worker.py", &lut_dir, 150).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 {} refreshed in {}ms ({} members, {} records, {} AR hubs).",
                snap.cycle_label, snap.elapsed_ms, snap.member_count, snap.records_decoded, snap.cities.len()
            );
            cache.set(ECMWF_AIFS_ENS_CACHE_KEY, &snap, ECMWF_AIFS_ENS_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct ECMWF AIFS-ENS 0.25° refresh error: {}", e);
            if let Some(stale) = get_cached_ecmwf_aifs_ens(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_noaa_aigfs_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<NoaaAigfsSnapshot> {
    if let Some(f) = cache.get_fresh::<NoaaAigfsSnapshot>(NOAA_AIGFS_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = NOAA_AIGFS_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("NOAA AIGFS semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<NoaaAigfsSnapshot>(NOAA_AIGFS_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<NoaaAigfsSnapshot>("aigfs_worker.py", &lut_dir, 120).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 {} refreshed in {}ms ({} records, {} AR hubs).",
                snap.cycle_label, snap.elapsed_ms, snap.records_decoded, snap.cities.len()
            );
            cache.set(NOAA_AIGFS_CACHE_KEY, &snap, NOAA_AIGFS_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct NOAA AIGFS 0.25° refresh error: {}", e);
            if let Some(stale) = get_cached_noaa_aigfs(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_noaa_aigefs_ens_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<NoaaAigefsEnsSnapshot> {
    if let Some(f) = cache.get_fresh::<NoaaAigefsEnsSnapshot>(NOAA_AIGEFS_ENS_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = NOAA_AIGEFS_ENS_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("NOAA AIGEFS-ENS semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<NoaaAigefsEnsSnapshot>(NOAA_AIGEFS_ENS_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<NoaaAigefsEnsSnapshot>("aigefs_ens_worker.py", &lut_dir, 150).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 {} refreshed in {}ms ({}/{} members, {} records, {} AR hubs).",
                snap.cycle_label, snap.elapsed_ms, snap.member_count, snap.total_pool_members, snap.records_decoded, snap.cities.len()
            );
            cache.set(NOAA_AIGEFS_ENS_CACHE_KEY, &snap, NOAA_AIGEFS_ENS_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct NOAA EAGLE AIGEFS 0.25° ensemble refresh error: {}", e);
            if let Some(stale) = get_cached_noaa_aigefs_ens(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_noaa_nmme_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<NoaaNmmeSnapshot> {
    if let Some(f) = cache.get_fresh::<NoaaNmmeSnapshot>(NOAA_NMME_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = NOAA_NMME_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("NOAA NMME semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<NoaaNmmeSnapshot>(NOAA_NMME_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<NoaaNmmeSnapshot>("nmme_worker.py", &lut_dir, 90).await {
        Ok(snap) => {
            info!(
                "Official Hindcast-Debiased {} refreshed in {}ms ({} climate models: {}).",
                snap.init_label, snap.elapsed_ms, snap.model_count, snap.models_used.join(", ")
            );
            cache.set(NOAA_NMME_CACHE_KEY, &snap, NOAA_NMME_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Official NOAA NMME seasonal refresh error: {}", e);
            if let Some(stale) = get_cached_noaa_nmme(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_gefs_d48_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<GefsDay48FeaturesSnapshot> {
    if let Some(f) = cache.get_fresh::<GefsDay48FeaturesSnapshot>(NOAA_GEFS_D48_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = NOAA_GEFS_D48_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("NOAA GEFS D4-8 semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<GefsDay48FeaturesSnapshot>(NOAA_GEFS_D48_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<GefsDay48FeaturesSnapshot>("gefs_d48_worker.py", &lut_dir, 45).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 {} refreshed in {}ms ({} records, {} convective days).",
                snap.cycle_label, snap.elapsed_ms, snap.records_decoded, snap.days.len()
            );
            cache.set(NOAA_GEFS_D48_CACHE_KEY, &snap, NOAA_GEFS_D48_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct NOAA GEFS Days 4–8 severe feature refresh error: {}", e);
            if let Some(stale) = get_cached_gefs_d48(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_hrrr_subhf_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<HrrrSubhourlySnapshot> {
    if let Some(f) = cache.get_fresh::<HrrrSubhourlySnapshot>(HRRR_SUBHF_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = HRRR_SUBHF_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("HRRR subhf semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<HrrrSubhourlySnapshot>(HRRR_SUBHF_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<HrrrSubhourlySnapshot>("hrrr_subhourly_worker.py", &lut_dir, 90).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 {} refreshed in {}ms ({} records, active_storms={}, max_dBZ={:.0}, max_gust={} mph).",
                snap.cycle_label, snap.elapsed_ms, snap.records_decoded,
                snap.ar_summary.active_storms, snap.ar_summary.max_refc_dbz, snap.ar_summary.max_gust_mph
            );
            cache.set(HRRR_SUBHF_CACHE_KEY, &snap, HRRR_SUBHF_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct HRRR 15-min sub-hourly refresh error: {}", e);
            if let Some(stale) = get_cached_hrrr_subhf(cache) {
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

async fn run_json_worker_args<T: serde::de::DeserializeOwned>(
    script_filename: &str,
    extra_args: &[&str],
    timeout_secs: u64,
) -> Result<T> {
    let (py, script) = resolve_python_and_worker(script_filename);
    let mut cmd = Command::new(&py);
    cmd.kill_on_drop(true)
        .arg(&script)
        .args(extra_args)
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

async fn run_json_worker<T: serde::de::DeserializeOwned>(
    script_filename: &str,
    cache_dir: &str,
    timeout_secs: u64,
) -> Result<T> {
    run_json_worker_args(script_filename, &["--cache-dir", cache_dir], timeout_secs).await
}

pub fn get_cached_gfs_s3_severe(cache: &CacheStore) -> Option<GfsS3SevereSnapshot> {
    if let Some(f) = cache.get_fresh::<GfsS3SevereSnapshot>(GFS_S3_SEVERE_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<GfsS3SevereSnapshot>(GFS_S3_SEVERE_CACHE_KEY)
        .filter(|(_, age)| *age <= 43_200)
        .map(|(v, _)| v)
}

pub async fn fetch_gfs_s3_severe_snapshot(cache: &CacheStore, data_dir: &str) -> Result<GfsS3SevereSnapshot> {
    if let Some(f) = cache.get_fresh::<GfsS3SevereSnapshot>(GFS_S3_SEVERE_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = GFS_S3_SEVERE_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("GFS S3 severe semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<GfsS3SevereSnapshot>(GFS_S3_SEVERE_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker_args::<GfsS3SevereSnapshot>(
        "gfs_s3_synoptic_worker.py",
        &["--mode", "severe", "--cache-dir", &lut_dir],
        45,
    )
    .await
    {
        Ok(snap) => {
            info!(
                "Direct AWS S3 NOAA GFS 0.25° Severe ({}) refreshed in {}ms (frz={}ft, SRH0-1={}).",
                snap.cycle_label, snap.elapsed_ms, snap.regional_frz_ft, snap.ar_peak_srh_0_1km
            );
            cache.set(GFS_S3_SEVERE_CACHE_KEY, &snap, GFS_S3_SEVERE_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 GFS 0.25° severe refresh error: {}", e);
            if let Some(stale) = get_cached_gfs_s3_severe(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub fn get_cached_gfs_s3_synoptic(cache: &CacheStore) -> Option<GfsS3SynopticSnapshot> {
    if let Some(f) = cache.get_fresh::<GfsS3SynopticSnapshot>(GFS_S3_SYNOPTIC_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<GfsS3SynopticSnapshot>(GFS_S3_SYNOPTIC_CACHE_KEY)
        .filter(|(_, age)| *age <= 86_400)
        .map(|(v, _)| v)
}

pub async fn fetch_gfs_s3_synoptic_snapshot(cache: &CacheStore, data_dir: &str) -> Result<GfsS3SynopticSnapshot> {
    if let Some(f) = cache.get_fresh::<GfsS3SynopticSnapshot>(GFS_S3_SYNOPTIC_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = GFS_S3_SYNOPTIC_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("GFS S3 synoptic semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<GfsS3SynopticSnapshot>(GFS_S3_SYNOPTIC_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker_args::<GfsS3SynopticSnapshot>(
        "gfs_s3_synoptic_worker.py",
        &["--mode", "synoptic", "--cache-dir", &lut_dir],
        60,
    )
    .await
    {
        Ok(snap) => {
            info!(
                "Direct AWS S3 NOAA GFS 0.25° Synoptic+SPV ({}) refreshed in {}ms ({} days, {} SPV steps).",
                snap.cycle_label,
                snap.elapsed_ms,
                snap.synoptic_days.len(),
                snap.spv_series.len()
            );
            cache.set(GFS_S3_SYNOPTIC_CACHE_KEY, &snap, GFS_S3_SYNOPTIC_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 GFS 0.25° synoptic refresh error: {}", e);
            if let Some(stale) = get_cached_gfs_s3_synoptic(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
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
    match run_json_worker::<NbmS3Snapshot>("nbm_worker.py", &lut_dir, 120).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 NOAA NBM v5.1 ({}) refreshed in {}ms ({} records, {} AR hubs).",
                snap.cycle_label,
                snap.elapsed_ms,
                snap.records_decoded,
                snap.cities.len()
            );
            cache.set(NBM_S3_CACHE_KEY, &snap, NBM_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 NBM v5.1 refresh error: {}", e);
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
                // Align strictly to 12Z–12Z SPC convective day (00:00–11:59 UTC belongs to previous date!)
                let conv_day = (chrono::Utc::now() - chrono::Duration::hours(12))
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
                    cache.record_mrms_severe_peak(&conv_day, hub_id, local_mesh, local_az);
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlashHydroHotspot {
    pub lat: f64,
    pub lon: f64,
    pub ffg_ratio_pct: f64,
    pub crest_unit_q: f64,
    pub nearest_hub: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlashHydroCity {
    pub ffg_ratio_pct: f64,
    pub crest_unit_q: f64,
    pub soil_sat_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlashHydroSnapshot {
    pub scan_utc: String,
    pub max_ffg_ratio_pct: f64,
    pub max_crest_unit_q_cms_km2: f64,
    pub mean_soil_sat_pct: Option<f64>,
    pub p05_soil_sat_pct: Option<f64>,
    pub p95_soil_sat_pct: Option<f64>,
    pub flash_flood_tier: String,
    #[serde(default)]
    pub hotspots: Vec<FlashHydroHotspot>,
    #[serde(default)]
    pub cities: HashMap<String, FlashHydroCity>,
    pub elapsed_ms: u64,
}

impl FlashHydroSnapshot {
    pub fn ai_hydro_note(&self) -> Option<String> {
        if self.max_ffg_ratio_pct < 60.0 && self.max_crest_unit_q_cms_km2 < 1.0 {
            return None;
        }
        let loc = self
            .hotspots
            .first()
            .map(|h| format!(" near {}", h.nearest_hub))
            .unwrap_or_default();
        let soil_txt = self
            .mean_soil_sat_pct
            .map(|s| format!(", statewide topsoil saturation {:.0}%", s))
            .unwrap_or_default();
        Some(format!(
            "Live 1km NOAA NSSL FLASH hydrology ({}): {} — peak {:.0}% of Flash Flood Guidance & CREST unit streamflow {:.2} m³/s/km²{}{}.",
            self.scan_utc,
            self.flash_flood_tier,
            self.max_ffg_ratio_pct,
            self.max_crest_unit_q_cms_km2,
            loc,
            soil_txt
        ))
    }
}

pub fn get_cached_flash_hydro(cache: &CacheStore) -> Option<FlashHydroSnapshot> {
    cache
        .get_fresh::<FlashHydroSnapshot>(FLASH_HYDRO_CACHE_KEY)
        .or_else(|| {
            cache
                .get_stale_with_age::<FlashHydroSnapshot>(FLASH_HYDRO_CACHE_KEY)
                .filter(|(_, age)| *age <= 3_600)
                .map(|(v, _)| v)
        })
}

pub async fn fetch_flash_hydro_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<FlashHydroSnapshot> {
    if let Some(f) = cache.get_fresh::<FlashHydroSnapshot>(FLASH_HYDRO_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = FLASH_HYDRO_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("FLASH hydrology semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<FlashHydroSnapshot>(FLASH_HYDRO_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker::<FlashHydroSnapshot>("flash_hydro_worker.py", &lut_dir, 45).await {
        Ok(snap) => {
            info!(
                "Direct AWS S3 NSSL FLASH 1km Hydrology ({}) refreshed in {}ms (max FFG={:.0}%, CREST Q={:.2}, mean soil sat={:?}%, tier={}).",
                snap.scan_utc,
                snap.elapsed_ms,
                snap.max_ffg_ratio_pct,
                snap.max_crest_unit_q_cms_km2,
                snap.mean_soil_sat_pct,
                snap.flash_flood_tier
            );
            cache.set(FLASH_HYDRO_CACHE_KEY, &snap, FLASH_HYDRO_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 NSSL FLASH 1km refresh error: {}", e);
            if let Some(stale) = get_cached_flash_hydro(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectGlobalHourlyPoint {
    pub time_ct: String,
    pub lead_h: u16,
    pub temp_f: Option<f64>,
    pub dew_f: Option<f64>,
    pub wind_mph: Option<f64>,
    pub gust_mph: Option<f64>,
    pub cloud_pct: Option<f64>,
    #[serde(default)]
    pub qpf_step_in: f64,
    #[serde(default = "default_step_hours")]
    pub step_hours: u8,
}

fn default_step_hours() -> u8 {
    3
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectGlobalDailyPoint {
    pub date: String,
    pub tmax_f: Option<f64>,
    pub tmin_f: Option<f64>,
    #[serde(default)]
    pub qpf_in: f64,
    pub wind_max_mph: Option<f64>,
    pub dew_mean_f: Option<f64>,
    pub cloud_mean_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DirectGlobalCitySeries {
    #[serde(default)]
    pub hourly: Vec<DirectGlobalHourlyPoint>,
    #[serde(default)]
    pub daily: Vec<DirectGlobalDailyPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectGlobalDetSnapshot {
    pub model: String,
    pub cycle_utc: String,
    pub cycle_label: String,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub cities: HashMap<String, DirectGlobalCitySeries>,
}

impl DirectGlobalDetSnapshot {
    pub fn lookup_city(&self, city_id: &str, lat: f64, lon: f64) -> Option<&DirectGlobalCitySeries> {
        if let Some(c) = self.cities.get(city_id) {
            return Some(c);
        }
        let mut best: Option<(f64, &DirectGlobalCitySeries)> = None;
        for loc in domain_locations() {
            if let Some(c) = self.cities.get(&loc.id) {
                let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                if d <= 38.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                    best = Some((d, c));
                }
            }
        }
        best.map(|(_, c)| c)
    }

    pub fn lookup_day(
        &self,
        city_id: &str,
        lat: f64,
        lon: f64,
        date_iso: &str,
    ) -> Option<&DirectGlobalDailyPoint> {
        self.lookup_city(city_id, lat, lon)?
            .daily
            .iter()
            .find(|r| r.date == date_iso)
    }

    /// Linearly interpolates 3-hourly / 6-hourly direct DWD ICON or ECCC RDPS/GDPS guidance onto
    /// any target Central-Time hour `YYYY-MM-DDTHH:00` (distributing step QPF evenly across `step_hours`).
    pub fn sample_hourly_interpolated(
        &self,
        city_id: &str,
        lat: f64,
        lon: f64,
        time_ct: &str,
    ) -> Option<(f64, Option<f64>, Option<f64>, Option<f64>, Option<f64>, f64)> {
        let series = &self.lookup_city(city_id, lat, lon)?.hourly;
        if series.is_empty() {
            return None;
        }
        let key_hr = time_ct.get(0..16).unwrap_or(time_ct);
        if let Some((idx, exact)) = series.iter().enumerate().find(|(_, h)| h.time_ct == key_hr) {
            let t = exact.temp_f?;
            let inferred_step = if idx > 0 && exact.lead_h > series[idx - 1].lead_h {
                (exact.lead_h - series[idx - 1].lead_h).max(1) as f64
            } else {
                exact.step_hours.max(1) as f64
            };
            let eff_step = (exact.step_hours.max(1) as f64).max(inferred_step);
            let q_hr = exact.qpf_step_in / eff_step;
            return Some((t, exact.dew_f, exact.wind_mph, exact.gust_mph, exact.cloud_pct, q_hr));
        }
        let parse_ct = |s: &str| -> Option<i64> {
            chrono::NaiveDateTime::parse_from_str(s.get(0..16)?, "%Y-%m-%dT%H:%M")
                .ok()
                .map(|dt| dt.and_utc().timestamp())
        };
        let target_ts = parse_ct(key_hr)?;
        for pair in series.windows(2) {
            let (Some(t0), Some(t1)) = (parse_ct(&pair[0].time_ct), parse_ct(&pair[1].time_ct)) else {
                continue;
            };
            if target_ts >= t0 && target_ts <= t1 && t1 > t0 && (t1 - t0) <= 6 * 3600 {
                let f = (target_ts - t0) as f64 / (t1 - t0) as f64;
                let lerp_opt = |a: Option<f64>, b: Option<f64>| -> Option<f64> {
                    match (a, b) {
                        (Some(va), Some(vb)) => Some(va + f * (vb - va)),
                        (Some(va), None) => Some(va),
                        (None, Some(vb)) => Some(vb),
                        _ => None,
                    }
                };
                let tf = lerp_opt(pair[0].temp_f, pair[1].temp_f)?;
                let gap_hrs = ((t1 - t0) / 3600).max(1) as f64;
                let eff_step = (pair[1].step_hours.max(1) as f64).max(gap_hrs);
                let q_hr = pair[1].qpf_step_in / eff_step;
                return Some((
                    tf,
                    lerp_opt(pair[0].dew_f, pair[1].dew_f),
                    lerp_opt(pair[0].wind_mph, pair[1].wind_mph),
                    lerp_opt(pair[0].gust_mph, pair[1].gust_mph),
                    lerp_opt(pair[0].cloud_pct, pair[1].cloud_pct),
                    q_hr,
                ));
            }
        }
        None
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectEnsCityDay {
    pub date: String,
    pub high_p10_f: Option<f64>,
    #[serde(default)]
    pub high_p25_f: Option<f64>,
    pub high_p50_f: Option<f64>,
    #[serde(default)]
    pub high_p75_f: Option<f64>,
    pub high_p90_f: Option<f64>,
    pub low_p10_f: Option<f64>,
    #[serde(default)]
    pub low_p25_f: Option<f64>,
    pub low_p50_f: Option<f64>,
    #[serde(default)]
    pub low_p75_f: Option<f64>,
    pub low_p90_f: Option<f64>,
    #[serde(default)]
    pub pop_pct: u8,
    #[serde(default)]
    pub snow_prob_pct: u8,
    #[serde(default)]
    pub ice_prob_pct: u8,
    #[serde(default)]
    pub qpf_p50_in: f64,
    #[serde(default)]
    pub qpf_p90_in: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectEnsSnapshot {
    pub model: String,
    pub cycle_utc: String,
    pub cycle_label: String,
    pub member_count: usize,
    #[serde(default)]
    pub sampled_members: usize,
    pub records_decoded: usize,
    pub elapsed_ms: u64,
    pub cities: HashMap<String, Vec<DirectEnsCityDay>>,
}

impl DirectEnsSnapshot {
    pub fn lookup_day(
        &self,
        city_id: &str,
        lat: f64,
        lon: f64,
        date_iso: &str,
    ) -> Option<&DirectEnsCityDay> {
        let rows = self.cities.get(city_id).or_else(|| {
            let mut best: Option<(f64, &Vec<DirectEnsCityDay>)> = None;
            for loc in domain_locations() {
                if let Some(r) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 38.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, r));
                    }
                }
            }
            best.map(|(_, r)| r)
        })?;
        rows.iter().find(|r| r.date == date_iso)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UrmaCityPoint {
    pub temp_f: Option<f64>,
    pub dewpoint_f: Option<f64>,
    pub wind_mph: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UrmaLatestSnapshot {
    pub analysis_utc: String,
    pub analysis_label: String,
    pub grid_pixels: usize,
    pub valid_temp_pixels: usize,
    #[serde(default)]
    pub mean_analysis_err_f: f64,
    pub cities: HashMap<String, UrmaCityPoint>,
    pub elapsed_ms: u64,
}

pub fn get_cached_dwd_icon_direct(cache: &CacheStore) -> Option<DirectGlobalDetSnapshot> {
    cache
        .get_fresh::<DirectGlobalDetSnapshot>(DWD_ICON_DIRECT_CACHE_KEY)
        .or_else(|| {
            cache
                .get_stale_with_age::<DirectGlobalDetSnapshot>(DWD_ICON_DIRECT_CACHE_KEY)
                .filter(|(_, age)| *age <= 64_800)
                .map(|(v, _)| v)
        })
}

pub fn get_cached_dwd_icon_eps_direct(cache: &CacheStore) -> Option<DirectEnsSnapshot> {
    cache
        .get_fresh::<DirectEnsSnapshot>(DWD_ICON_EPS_DIRECT_CACHE_KEY)
        .or_else(|| {
            cache
                .get_stale_with_age::<DirectEnsSnapshot>(DWD_ICON_EPS_DIRECT_CACHE_KEY)
                .filter(|(_, age)| *age <= 64_800)
                .map(|(v, _)| v)
        })
}

pub fn get_cached_eccc_direct(cache: &CacheStore) -> Option<DirectGlobalDetSnapshot> {
    cache
        .get_fresh::<DirectGlobalDetSnapshot>(ECCC_DIRECT_CACHE_KEY)
        .or_else(|| {
            cache
                .get_stale_with_age::<DirectGlobalDetSnapshot>(ECCC_DIRECT_CACHE_KEY)
                .filter(|(_, age)| *age <= 64_800)
                .map(|(v, _)| v)
        })
}

pub fn get_cached_eccc_geps_direct(cache: &CacheStore) -> Option<DirectEnsSnapshot> {
    cache
        .get_fresh::<DirectEnsSnapshot>(ECCC_GEPS_DIRECT_CACHE_KEY)
        .or_else(|| {
            cache
                .get_stale_with_age::<DirectEnsSnapshot>(ECCC_GEPS_DIRECT_CACHE_KEY)
                .filter(|(_, age)| *age <= 86_400)
                .map(|(v, _)| v)
        })
}

pub fn get_cached_urma_latest(cache: &CacheStore) -> Option<UrmaLatestSnapshot> {
    cache
        .get_fresh::<UrmaLatestSnapshot>(URMA_LATEST_CACHE_KEY)
        .or_else(|| {
            cache
                .get_stale_with_age::<UrmaLatestSnapshot>(URMA_LATEST_CACHE_KEY)
                .filter(|(_, age)| *age <= 43_200)
                .map(|(v, _)| v)
        })
}

pub async fn fetch_dwd_icon_direct_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<DirectGlobalDetSnapshot> {
    if let Some(f) = cache.get_fresh::<DirectGlobalDetSnapshot>(DWD_ICON_DIRECT_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = DWD_ICON_DET_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("DWD ICON det semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<DirectGlobalDetSnapshot>(DWD_ICON_DIRECT_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker_args::<DirectGlobalDetSnapshot>(
        "dwd_icon_worker.py",
        &["--mode", "det", "--cache-dir", &lut_dir],
        150,
    )
    .await
    {
        Ok(snap) => {
            info!(
                "Direct Open-Data {} refreshed in {}ms ({} records, {} hubs).",
                snap.cycle_label,
                snap.elapsed_ms,
                snap.records_decoded,
                snap.cities.len()
            );
            cache.set(DWD_ICON_DIRECT_CACHE_KEY, &snap, DWD_ICON_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct DWD ICON 13km refresh error (Open-Meteo backup remains active): {}", e);
            if let Some(stale) = get_cached_dwd_icon_direct(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_dwd_icon_eps_direct_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<DirectEnsSnapshot> {
    if let Some(f) = cache.get_fresh::<DirectEnsSnapshot>(DWD_ICON_EPS_DIRECT_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = DWD_ICON_ENS_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("DWD ICON-EPS semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<DirectEnsSnapshot>(DWD_ICON_EPS_DIRECT_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker_args::<DirectEnsSnapshot>(
        "dwd_icon_worker.py",
        &["--mode", "ens", "--cache-dir", &lut_dir],
        135,
    )
    .await
    {
        Ok(snap) => {
            info!(
                "Direct Open-Data {} refreshed in {}ms ({}/{} members, {} records).",
                snap.cycle_label,
                snap.elapsed_ms,
                snap.sampled_members,
                snap.member_count,
                snap.records_decoded
            );
            cache.set(DWD_ICON_EPS_DIRECT_CACHE_KEY, &snap, DWD_ICON_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct DWD ICON-EPS 40m refresh error (Open-Meteo backup remains active): {}", e);
            if let Some(stale) = get_cached_dwd_icon_eps_direct(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_eccc_direct_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<DirectGlobalDetSnapshot> {
    if let Some(f) = cache.get_fresh::<DirectGlobalDetSnapshot>(ECCC_DIRECT_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = ECCC_DET_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("ECCC RDPS/GDPS semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<DirectGlobalDetSnapshot>(ECCC_DIRECT_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker_args::<DirectGlobalDetSnapshot>(
        "eccc_worker.py",
        &["--mode", "det", "--cache-dir", &lut_dir],
        150,
    )
    .await
    {
        Ok(snap) => {
            info!(
                "Direct ECCC MSC Datamart {} refreshed in {}ms ({} records, {} hubs).",
                snap.cycle_label,
                snap.elapsed_ms,
                snap.records_decoded,
                snap.cities.len()
            );
            cache.set(ECCC_DIRECT_CACHE_KEY, &snap, ECCC_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct ECCC RDPS/GDPS refresh error (Open-Meteo backup remains active): {}", e);
            if let Some(stale) = get_cached_eccc_direct(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_eccc_geps_direct_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<DirectEnsSnapshot> {
    if let Some(f) = cache.get_fresh::<DirectEnsSnapshot>(ECCC_GEPS_DIRECT_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = ECCC_ENS_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("ECCC GEPS semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<DirectEnsSnapshot>(ECCC_GEPS_DIRECT_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker_args::<DirectEnsSnapshot>(
        "eccc_worker.py",
        &["--mode", "ens", "--cache-dir", &lut_dir],
        135,
    )
    .await
    {
        Ok(snap) => {
            info!(
                "Direct ECCC MSC Datamart {} refreshed in {}ms ({}/{} members, {} records).",
                snap.cycle_label,
                snap.elapsed_ms,
                snap.sampled_members,
                snap.member_count,
                snap.records_decoded
            );
            cache.set(ECCC_GEPS_DIRECT_CACHE_KEY, &snap, ECCC_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct ECCC GEPS 21m refresh error (Open-Meteo backup remains active): {}", e);
            if let Some(stale) = get_cached_eccc_geps_direct(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

pub async fn fetch_urma_latest_snapshot(
    cache: &CacheStore,
    data_dir: &str,
) -> Result<UrmaLatestSnapshot> {
    if let Some(f) = cache.get_fresh::<UrmaLatestSnapshot>(URMA_LATEST_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = URMA_LATEST_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("NOAA URMA semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<UrmaLatestSnapshot>(URMA_LATEST_CACHE_KEY) {
        return Ok(f);
    }
    let lut_dir = format!("{}/radar_cache", data_dir);
    match run_json_worker_args::<UrmaLatestSnapshot>(
        "urma_spatial_worker.py",
        &["--mode", "latest", "--cache-dir", &lut_dir],
        60,
    )
    .await
    {
        Ok(snap) => {
            info!(
                "Direct AWS S3 {} refreshed in {}ms ({}/{} valid 2.5km pixels, mean err {:.2}°F).",
                snap.analysis_label,
                snap.elapsed_ms,
                snap.valid_temp_pixels,
                snap.grid_pixels,
                snap.mean_analysis_err_f
            );
            cache.set(URMA_LATEST_CACHE_KEY, &snap, URMA_LATEST_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("Direct AWS S3 NOAA URMA 2.5km refresh error: {}", e);
            if let Some(stale) = get_cached_urma_latest(cache) {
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
            max_azshear_3_6km_e3: 1.8,
            hail_hotspots: vec![],
            rotation_hotspots: vec![],
            mid_rotation_hotspots: vec![],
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

        // Verify post-snowpack radiative cold trap & warm-season flash-drought dry-soil physics
        let snow_night = snow_soil_albedo_temp_shift_f(4.0, Some(30.0), 0.0, 5.0, 2.0, 1);
        assert!(snow_night <= -2.5 && snow_night >= -4.5, "snow night cooling expected -2.5..-4.5, got {}", snow_night);
        let snow_day = snow_soil_albedo_temp_shift_f(4.0, Some(30.0), 1.0, 10.0, 5.0, 1);
        assert!(snow_day <= -1.0 && snow_day >= -2.5, "snow daytime albedo cooling expected -1.0..-2.5, got {}", snow_day);
        let aug_drought = snow_soil_albedo_temp_shift_f(0.0, Some(8.0), 1.0, 10.0, 6.0, 8);
        assert!(aug_drought >= 1.2 && aug_drought <= 2.5, "August dry-soil heating expected +1.2..+2.5, got {}", aug_drought);
        let dec_dry_soil = snow_soil_albedo_temp_shift_f(0.0, Some(8.0), 1.0, 10.0, 6.0, 12);
        assert_eq!(dec_dry_soil, 0.0, "Winter dormant soil must NOT trigger summer drought boost");
        let water_pixel = snow_soil_albedo_temp_shift_f(0.0, Some(0.0), 1.0, 10.0, 6.0, 8);
        assert_eq!(water_pixel, 0.0, "Water-masked 0.0% pixel must NOT trigger drought boost");

        // Verify 15-min HRRR sub-hourly storm timing note
        let mut sub_cities = HashMap::new();
        sub_cities.insert("little-rock-ar".into(), HrrrSubhfCity {
            peak_refc_dbz: 58.0,
            peak_gust_mph: 62,
            peak_15m_rain_in: 0.48,
            max_15m_temp_drop_f: 7.5,
            storm_arrival_ct: Some("4:15 PM CT".into()),
            storm_peak_ct: Some("4:30 PM CT".into()),
            storm_end_ct: Some("5:00 PM CT".into()),
        });
        let sub_snap = HrrrSubhourlySnapshot {
            cycle_utc: "2026-04-15T18:00:00Z".into(),
            cycle_label: "Apr 15 18Z HRRR 15-Min".into(),
            resolution_km: 3.0,
            window_hours: 6,
            records_decoded: 96,
            elapsed_ms: 15000,
            ar_summary: HrrrSubhfArSummary {
                active_storms: true,
                active_hub_count: 1,
                max_refc_dbz: 58.0,
                max_gust_mph: 62,
                max_15m_rain_in: 0.48,
                first_arrival_hub: Some("Little Rock".into()),
                first_arrival_ct: Some("4:15 PM CT".into()),
            },
            cities: sub_cities,
        };
        let tnote = sub_snap.ai_city_timing_note("little-rock-ar", 34.7465, -92.2896).expect("active timing");
        assert!(tnote.contains("4:15 PM CT") && tnote.contains("62 mph") && tnote.contains("outflow drop"));
    }
}
