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
const NOWCAST_TTL_SECS: i64 = 480; // 8 minutes (matches MRMS/NEXRAD cadence cleanly)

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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NowcastResponse {
    pub model: String,
    pub source: String,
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

    let model_path = resolve_first_existing(
        "HEELER_NOWCAST_MODEL",
        &[
            "/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v1.pt",
            "../training/models/ar_radar_nowcast_v1.pt",
            "training/models/ar_radar_nowcast_v1.pt",
        ],
    )
    .ok_or_else(|| anyhow!("ar_radar_nowcast_v1.pt checkpoint not found"))?;

    let dem_path = Path::new(data_dir).join("ar_dem_grid.bin");
    let metrics_path = Path::new(data_dir).join("ar_nowcast_metrics.json");
    let radar_cache_dir = Path::new(data_dir).join("radar_cache");

    let mut cmd = Command::new(&py_bin);
    cmd.arg(&worker_script)
        .arg("--model")
        .arg(&model_path)
        .arg("--dem")
        .arg(&dem_path)
        .arg("--metrics")
        .arg(&metrics_path)
        .arg("--out-dir")
        .arg(&radar_cache_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = tokio::time::timeout(std::time::Duration::from_secs(45), cmd.output())
        .await
        .map_err(|_| anyhow!("nowcast_worker.py timed out after 45s"))??;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        warn!("nowcast_worker.py failed: {}", stderr.trim());
        if let Some(stale) = cache.get_stale::<NowcastResponse>(NOWCAST_CACHE_KEY) {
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
}
