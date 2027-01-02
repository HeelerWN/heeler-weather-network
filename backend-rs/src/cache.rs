use crate::models::{
    HazardDiagnosticVerificationSummary, OcvAuditSummary, SpatialRegionScore,
    SpatialVerificationSummary, StormVerificationDayRow, StormVerificationScorecard,
    VerificationProviderStat, VerificationScorecard,
};
use crate::services::webpush::PushSubscriptionRecord;
use anyhow::Result;
use chrono::{Duration as ChronoDuration, Utc};
use rusqlite::{params, Connection};
use serde::{de::DeserializeOwned, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, RwLock};

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct TrafficDailyRecord {
    pub date: String,
    pub unique_sessions: usize,
    pub peak_active: usize,
    pub peak_at: Option<String>,
    pub pings: u64,
    pub desktop_web: usize,
    pub mobile_web: usize,
    pub pwa: usize,
    pub desktop_app: usize,
}

#[derive(Debug, Clone, Default)]
pub struct AdaptiveCalibration {
    /// Combined rolling 30-day skill weight multiplier (fallback / display)
    pub model_multipliers: HashMap<String, f64>,
    /// Separate High-temperature verified skill multiplier (clamped 0.40..=1.75)
    pub high_model_multipliers: HashMap<String, f64>,
    /// Separate Low-temperature verified skill multiplier (clamped 0.40..=1.75)
    pub low_model_multipliers: HashMap<String, f64>,
    /// Separate Precipitation Brier-skill weight multiplier (clamped 0.55..=1.55)
    pub precip_model_multipliers: HashMap<String, f64>,
    /// Per-model rolling 14-day High & Low online bias (`forecast - actual`, °F to subtract BEFORE blending)
    /// across ALL 8 models so biased global models (GFS/AI-GFS/UKMO/GEM) stop compressing diurnal range!
    pub model_high_bias_f: HashMap<String, f64>,
    pub model_low_bias_f: HashMap<String, f64>,
    /// Overall exogenous diurnal high-temperature bias correction (°F to subtract)
    pub high_bias_corr_f: f64,
    /// Overall exogenous diurnal low-temperature bias correction (°F to subtract)
    pub low_bias_corr_f: f64,
    /// Clear/Dry radiative-regime diurnal high & low bias corrections (°F to subtract)
    pub clear_high_bias_corr_f: f64,
    pub clear_low_bias_corr_f: f64,
    /// Cloudy/Wet damped-regime diurnal high & low bias corrections (°F to subtract)
    pub cloudy_high_bias_corr_f: f64,
    pub cloudy_low_bias_corr_f: f64,
    /// Rolling 14-day hourly temperature bias (°F to subtract) across 4 local CT diurnal blocks:
    /// [0]=Night 0-5 AM, [1]=Morning 6-11 AM, [2]=Afternoon 12-5 PM, [3]=Evening 6-11 PM
    pub hourly_temp_bias_by_block: [f64; 4],
    /// Rolling 14-day hourly wind-speed bias (mph to subtract)
    pub hourly_wind_bias_mph: f64,
    /// Causal trailing 30-day CORP Isotonic PAV monotonic 21-knot table (`x = 0.00..=1.00` step `0.05`)
    /// fitted strictly on verified prior days (`target_date < today_ct`) with Empirical Bayes identity shrinkage.
    pub pop_isotonic_knots_21: Option<[f64; 21]>,
    /// Number of verified station-day samples informing this calibration
    #[allow(dead_code)]
    pub sample_count: usize,
}

impl AdaptiveCalibration {
    /// Smoothly blends Clear/Dry vs Cloudy/Wet regime diurnal High & Low bias corrections
    /// based on forecasted `clear_frac` in `0.0..=1.0` (1.0 = sunny/dry, 0.0 = overcast/rainy).
    pub fn daily_bias_for_sky(&self, clear_frac: f64) -> (f64, f64) {
        let cf = clear_frac.clamp(0.0, 1.0);
        let hi = self.clear_high_bias_corr_f * cf + self.cloudy_high_bias_corr_f * (1.0 - cf);
        let lo = self.clear_low_bias_corr_f * cf + self.cloudy_low_bias_corr_f * (1.0 - cf);
        (hi, lo)
    }

    pub fn high_mult(&self, model: &str) -> f64 {
        self.high_model_multipliers
            .get(model)
            .or_else(|| self.model_multipliers.get(model))
            .copied()
            .unwrap_or(1.0)
    }

    pub fn low_mult(&self, model: &str) -> f64 {
        self.low_model_multipliers
            .get(model)
            .or_else(|| self.model_multipliers.get(model))
            .copied()
            .unwrap_or(1.0)
    }

    pub fn precip_mult(&self, model: &str) -> f64 {
        self.precip_model_multipliers
            .get(model)
            .copied()
            .unwrap_or(1.0)
    }

    /// Applies causal trailing 30-day CORP PAV isotonic recalibration to `raw_pop_pct` (`0..=100`).
    pub fn apply_pop_isotonic(&self, raw_pop_pct: f64) -> f64 {
        let p = (raw_pop_pct / 100.0).clamp(0.0, 1.0);
        let Some(ref knots) = self.pop_isotonic_knots_21 else {
            return raw_pop_pct.clamp(0.0, 100.0);
        };
        let scaled = (p * 20.0).clamp(0.0, 20.0);
        let i0 = (scaled.floor() as usize).min(19);
        let frac = scaled - (i0 as f64);
        let cal = knots[i0] * (1.0 - frac) + knots[i0 + 1] * frac;
        (cal * 100.0).clamp(0.0, 100.0)
    }
}

/// Exact Pool-Adjacent-Violators (PAV) monotonic isotonic calibrator (Dimitriadis, Gneiting & Jordan 2021 PNAS CORP),
/// returning 21 Empirical-Bayes shrunk monotonic knots across `x in [0.00, 0.05, ..., 1.00]`.
pub fn fit_corp_pav_knots_21(pairs: &[(f64, f64)]) -> Option<[f64; 21]> {
    if pairs.len() < 35 {
        return None;
    }
    let mut sorted: Vec<(f64, f64)> = pairs
        .iter()
        .copied()
        .filter(|(p, y)| p.is_finite() && y.is_finite())
        .map(|(p, y)| (p.clamp(0.0, 1.0), y.clamp(0.0, 1.0)))
        .collect();
    if sorted.len() < 35 {
        return None;
    }
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    // Each PAV block stores (x_min, x_max, sum_y, count)
    let mut blocks: Vec<(f64, f64, f64, usize)> = Vec::with_capacity(sorted.len());
    for (x, y) in sorted {
        blocks.push((x, x, y, 1));
        while blocks.len() >= 2 {
            let n = blocks.len();
            let mean_prev = blocks[n - 2].2 / (blocks[n - 2].3 as f64);
            let mean_curr = blocks[n - 1].2 / (blocks[n - 1].3 as f64);
            if mean_prev > mean_curr + 1e-12 {
                let last = blocks.pop().unwrap();
                let prev = blocks.last_mut().unwrap();
                prev.1 = last.1;
                prev.2 += last.2;
                prev.3 += last.3;
            } else {
                break;
            }
        }
    }
    if blocks.is_empty() {
        return None;
    }

    let pts: Vec<(f64, f64)> = blocks
        .iter()
        .map(|(x0, x1, sy, cnt)| (0.5 * (*x0 + *x1), (*sy / (*cnt as f64)).clamp(0.0, 1.0)))
        .collect();
    let n_tot = pairs.len() as f64;
    // Empirical Bayes shrinkage toward identity diagonal (`alpha <= 0.45`) prevents small-window step artifacts
    let alpha = ((n_tot / (n_tot + 120.0)) * 0.45).clamp(0.0, 0.45);
    let mut knots = [0.0_f64; 21];
    for i in 0..21 {
        let kx = (i as f64) * 0.05;
        let pav_y = if kx <= pts[0].0 {
            // Smoothly anchor 0.00 toward 0 so dry 0% forecasts stay near 0%
            let t = if pts[0].0 > 1e-6 { (kx / pts[0].0).clamp(0.0, 1.0) } else { 1.0 };
            pts[0].1 * t
        } else if kx >= pts[pts.len() - 1].0 {
            let last_x = pts[pts.len() - 1].0;
            let last_y = pts[pts.len() - 1].1;
            let t = if last_x < 0.999999 { ((kx - last_x) / (1.0 - last_x)).clamp(0.0, 1.0) } else { 0.0 };
            last_y + (1.0 - last_y) * t
        } else {
            let mut y_interp = kx;
            for w in pts.windows(2) {
                if kx >= w[0].0 && kx <= w[1].0 {
                    let span = (w[1].0 - w[0].0).max(1e-6);
                    let f = ((kx - w[0].0) / span).clamp(0.0, 1.0);
                    y_interp = w[0].1 * (1.0 - f) + w[1].1 * f;
                    break;
                }
            }
            y_interp
        };
        let shrunk = (1.0 - alpha) * kx + alpha * pav_y;
        knots[i] = if i == 0 {
            shrunk.clamp(0.0, 1.0)
        } else {
            shrunk.max(knots[i - 1]).clamp(0.0, 1.0)
        };
    }
    // Never activate if wet or dry diversity is absent (e.g. 100% dry drought month)
    let wet_cnt = pairs.iter().filter(|(_, y)| *y >= 0.5).count();
    if wet_cnt < 4 || wet_cnt + 4 > pairs.len() {
        return None;
    }
    Some(knots)
}

/// Computes the tight exclusive lexicographical upper bound for a UTF-8 prefix string
/// so SQLite can use an O(log N) B-tree range scan (`key >= prefix AND key < upper`).
fn prefix_range_upper_bound(prefix: &str) -> Option<String> {
    let mut chars: Vec<char> = prefix.chars().collect();
    while let Some(c) = chars.pop() {
        if let Some(next_c) = char::from_u32(c as u32 + 1) {
            chars.push(next_c);
            return Some(chars.into_iter().collect());
        }
    }
    None
}

const L1_KV_MAX_ENTRIES: usize = 512;
const L1_KV_MAX_BYTES: usize = 64 * 1024 * 1024; // 64 MiB cap (safe on 64 GB workstation)
const L1_KV_MAX_SINGLE_BYTES: usize = 4 * 1024 * 1024; // Skip giant >4 MiB blobs

struct L1KvEntry {
    payload: String,
    updated_at: i64,
    ttl_secs: i64,
}

#[derive(Default)]
struct L1KvCache {
    map: HashMap<String, L1KvEntry>,
    total_bytes: usize,
}

impl L1KvCache {
    fn insert(&mut self, key: String, payload: String, updated_at: i64, ttl_secs: i64) {
        let sz = payload.len();
        if sz > L1_KV_MAX_SINGLE_BYTES {
            if let Some(old) = self.map.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(old.payload.len());
            }
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.payload.len());
        }
        // Evict oldest entries by `updated_at` whenever entry or byte ceiling would be exceeded
        if self.map.len() >= L1_KV_MAX_ENTRIES || self.total_bytes + sz > L1_KV_MAX_BYTES {
            let mut by_age: Vec<(i64, String)> = self
                .map
                .iter()
                .map(|(k, v)| (v.updated_at, k.clone()))
                .collect();
            by_age.sort_unstable_by_key(|(ts, _)| *ts);
            let target_entries = (L1_KV_MAX_ENTRIES * 3) / 4;
            let target_bytes = (L1_KV_MAX_BYTES * 3) / 4;
            for (_, evict_k) in by_age {
                if self.map.len() < target_entries && self.total_bytes + sz <= target_bytes {
                    break;
                }
                if let Some(removed) = self.map.remove(&evict_k) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.payload.len());
                }
            }
        }
        self.total_bytes += sz;
        self.map.insert(
            key,
            L1KvEntry {
                payload,
                updated_at,
                ttl_secs,
            },
        );
    }

    fn insert_if_newer(&mut self, key: String, payload: String, updated_at: i64, ttl_secs: i64) {
        if let Some(existing) = self.map.get(&key) {
            if existing.updated_at >= updated_at {
                return;
            }
        }
        self.insert(key, payload, updated_at, ttl_secs);
    }

    fn prune_expired(&mut self, now: i64, grace_secs: i64) {
        self.map.retain(|_, v| (v.updated_at + v.ttl_secs + grace_secs) >= now);
        self.total_bytes = self.map.values().map(|v| v.payload.len()).sum();
    }
}

pub struct CacheStore {
    conn: Mutex<Connection>,
    l1_kv: RwLock<L1KvCache>,
    adaptive_cal_cache: Mutex<HashMap<(String, i64), (i64, AdaptiveCalibration)>>,
}

impl CacheStore {
    pub fn open(db_path: &str) -> Result<Self> {
        if let Some(parent) = Path::new(db_path).parent() {
            std::fs::create_dir_all(parent)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
        let conn = Connection::open(db_path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for suffix in ["", "-wal", "-shm"] {
                let p = format!("{}{}", db_path, suffix);
                if Path::new(&p).exists() {
                    let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600));
                }
            }
        }
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA busy_timeout = 5000;
            PRAGMA synchronous = NORMAL;
            PRAGMA temp_store = MEMORY;
            PRAGMA mmap_size = 536870912;
            PRAGMA cache_size = -131072;
            PRAGMA wal_autocheckpoint = 1000;
            PRAGMA journal_size_limit = 67108864;
            CREATE TABLE IF NOT EXISTS kv_cache (
                key TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                updated_at INTEGER NOT NULL,
                ttl_secs INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS forecast_archive (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location_id TEXT NOT NULL,
                target_date TEXT NOT NULL,
                source_mode TEXT NOT NULL,
                high_min_f INTEGER NOT NULL,
                high_max_f INTEGER NOT NULL,
                low_min_f INTEGER NOT NULL,
                low_max_f INTEGER NOT NULL,
                precip_chance_pct INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS verification_forecasts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                station_id TEXT NOT NULL,
                location_id TEXT NOT NULL,
                target_date TEXT NOT NULL,
                lead_days INTEGER NOT NULL,
                provider TEXT NOT NULL,
                high_f REAL NOT NULL,
                low_f REAL NOT NULL,
                precip_prob_pct REAL NOT NULL,
                precip_in REAL NOT NULL,
                issued_at TEXT NOT NULL,
                UNIQUE(station_id, target_date, lead_days, provider)
            );
            CREATE INDEX IF NOT EXISTS idx_vf_date_provider
                ON verification_forecasts(target_date, provider);
            CREATE TABLE IF NOT EXISTS verification_observations (
                station_id TEXT NOT NULL,
                obs_date TEXT NOT NULL,
                actual_high_f REAL,
                actual_low_f REAL,
                actual_precip_in REAL,
                recorded_at TEXT NOT NULL,
                PRIMARY KEY(station_id, obs_date)
            );
            CREATE INDEX IF NOT EXISTS idx_vo_obs_date
                ON verification_observations(obs_date);
            CREATE TABLE IF NOT EXISTS verification_hourly (
                station_id TEXT NOT NULL,
                target_hour_ct TEXT NOT NULL,
                local_hour_ct INTEGER NOT NULL,
                pred_temp_f REAL NOT NULL,
                pred_wind_mph REAL,
                actual_temp_f REAL,
                actual_wind_mph REAL,
                issued_at TEXT NOT NULL,
                PRIMARY KEY(station_id, target_hour_ct)
            );
            CREATE INDEX IF NOT EXISTS idx_verif_hourly_ct
                ON verification_hourly(target_hour_ct);
            CREATE TABLE IF NOT EXISTS verification_storm_events (
                target_date TEXT NOT NULL,
                location_id TEXT NOT NULL,
                station_id TEXT NOT NULL,
                pred_severe_prob_pct INTEGER NOT NULL,
                pred_tornado_prob_pct INTEGER NOT NULL,
                pred_wind_prob_pct INTEGER NOT NULL,
                pred_hail_prob_pct INTEGER NOT NULL,
                pred_qpf_in REAL NOT NULL,
                actual_spc_reports INTEGER,
                actual_tornado_reports INTEGER,
                actual_wind_reports INTEGER,
                actual_hail_reports INTEGER,
                actual_qpe_in REAL,
                qpe_source TEXT,
                mrms_max_mesh_in REAL DEFAULT 0.0,
                mrms_max_azshear REAL DEFAULT 0.0,
                verified_at TEXT,
                issued_at TEXT NOT NULL,
                PRIMARY KEY(target_date, location_id)
            );
            CREATE INDEX IF NOT EXISTS idx_vse_date
                ON verification_storm_events(target_date);
            CREATE TABLE IF NOT EXISTS feedback_submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                created_ts INTEGER NOT NULL,
                category TEXT NOT NULL,
                name TEXT NOT NULL,
                contact TEXT NOT NULL,
                location TEXT NOT NULL,
                message TEXT NOT NULL,
                client_key TEXT NOT NULL,
                client_app TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_feedback_client_ts
                ON feedback_submissions(client_key, created_ts);
            CREATE TABLE IF NOT EXISTS push_subscriptions (
                endpoint TEXT PRIMARY KEY,
                p256dh TEXT NOT NULL,
                auth TEXT NOT NULL,
                county TEXT NOT NULL,
                location_name TEXT NOT NULL,
                alert_scope TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS push_sent_log (
                alert_id TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                sent_ts INTEGER NOT NULL,
                PRIMARY KEY(alert_id, endpoint)
            );
            CREATE TABLE IF NOT EXISTS traffic_daily (
                date TEXT PRIMARY KEY,
                unique_sessions INTEGER NOT NULL DEFAULT 0,
                peak_active INTEGER NOT NULL DEFAULT 0,
                peak_at TEXT,
                pings INTEGER NOT NULL DEFAULT 0,
                desktop_web INTEGER NOT NULL DEFAULT 0,
                mobile_web INTEGER NOT NULL DEFAULT 0,
                pwa INTEGER NOT NULL DEFAULT 0,
                desktop_app INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS verification_spatial_scores (
                target_date TEXT NOT NULL,
                region TEXT NOT NULL,
                pixel_count INTEGER NOT NULL,
                tmax_mae_f REAL,
                tmin_mae_f REAL,
                tmax_bias_f REAL,
                tmin_bias_f REAL,
                qpe_mae_in REAL,
                fss_010_25km REAL,
                fss_050_25km REAL,
                nbm_tmax_mae_f REAL,
                nbm_tmin_mae_f REAL,
                nbm_qpe_mae_in REAL,
                nbm_fss_010_25km REAL,
                verified_at TEXT NOT NULL,
                PRIMARY KEY(target_date, region)
            );
            CREATE INDEX IF NOT EXISTS idx_vss_date
                ON verification_spatial_scores(target_date);
            CREATE TABLE IF NOT EXISTS verification_pavement_skin (
                target_hour_utc TEXT PRIMARY KEY,
                pred_skin_f REAL NOT NULL,
                pred_road_f REAL NOT NULL,
                pred_bridge_f REAL NOT NULL,
                actual_skin_f REAL,
                verified_at TEXT
            );
            CREATE TABLE IF NOT EXISTS verification_fzfg_daily (
                station_id TEXT NOT NULL,
                target_date TEXT NOT NULL,
                max_pred_prob_pct REAL NOT NULL,
                obs_checked INTEGER NOT NULL DEFAULT 0,
                obs_fzfg_hit INTEGER NOT NULL DEFAULT 0,
                min_vis_mi REAL,
                min_temp_f REAL,
                PRIMARY KEY(station_id, target_date)
            );
            CREATE TABLE IF NOT EXISTS verification_arrival_windows (
                station_id TEXT NOT NULL,
                event_date TEXT NOT NULL,
                hazard_kind TEXT NOT NULL,
                t10_epoch INTEGER NOT NULL,
                t50_epoch INTEGER NOT NULL,
                t90_epoch INTEGER NOT NULL,
                prob_pct INTEGER NOT NULL,
                actual_onset_epoch INTEGER,
                checked_final INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(station_id, event_date, hazard_kind)
            );
            CREATE TABLE IF NOT EXISTS verification_qvp_changeovers (
                site_id TEXT NOT NULL,
                alert_hour_utc TEXT NOT NULL,
                bright_band_km REAL NOT NULL,
                descent_rate_m_hr REAL NOT NULL,
                alert_epoch INTEGER NOT NULL,
                winter_obs_hit INTEGER,
                PRIMARY KEY(site_id, alert_hour_utc)
            );
            CREATE TABLE IF NOT EXISTS ocv_audit_daily (
                date_ct TEXT PRIMARY KEY,
                briefings_audited INTEGER NOT NULL DEFAULT 0,
                claim_rewrites INTEGER NOT NULL DEFAULT 0,
                active_warning_overrides INTEGER NOT NULL DEFAULT 0,
                intervened_briefings INTEGER NOT NULL DEFAULT 0
            );
            ",
        )?;
        let _ = conn.execute(
            "ALTER TABLE ocv_audit_daily ADD COLUMN intervened_briefings INTEGER NOT NULL DEFAULT 0",
            [],
        );
        for spatial_col_sql in [
            "ALTER TABLE verification_spatial_scores ADD COLUMN nbm_tmax_mae_f REAL",
            "ALTER TABLE verification_spatial_scores ADD COLUMN nbm_tmin_mae_f REAL",
            "ALTER TABLE verification_spatial_scores ADD COLUMN nbm_qpe_mae_in REAL",
            "ALTER TABLE verification_spatial_scores ADD COLUMN nbm_fss_010_25km REAL",
        ] {
            let _ = conn.execute(spatial_col_sql, []);
        }
        // Idempotent migration: add MRMS 1 km severe hail (MESH) & rotation (AzShear) ground-truth columns
        let _ = conn.execute(
            "ALTER TABLE verification_storm_events ADD COLUMN mrms_max_mesh_in REAL DEFAULT 0.0",
            [],
        );
        let _ = conn.execute(
            "ALTER TABLE verification_storm_events ADD COLUMN mrms_max_azshear REAL DEFAULT 0.0",
            [],
        );
        // Idempotent migration: persist true issued [p10, p90] interval bounds for closed-loop online ACI
        // plus meteorological sky/moisture predictors for live ML-MOS auto-retraining!
        for col_sql in [
            "ALTER TABLE verification_forecasts ADD COLUMN high_min_f REAL",
            "ALTER TABLE verification_forecasts ADD COLUMN high_max_f REAL",
            "ALTER TABLE verification_forecasts ADD COLUMN low_min_f REAL",
            "ALTER TABLE verification_forecasts ADD COLUMN low_max_f REAL",
            "ALTER TABLE verification_forecasts ADD COLUMN cloud_cover_pct REAL",
            "ALTER TABLE verification_forecasts ADD COLUMN rh_mean_pct REAL",
            "ALTER TABLE verification_forecasts ADD COLUMN wind_mean_mph REAL",
            "ALTER TABLE verification_forecasts ADD COLUMN dewpoint_mean_f REAL",
            "ALTER TABLE verification_forecasts ADD COLUMN raw_pop_pct REAL",
        ] {
            let _ = conn.execute(col_sql, []);
        }
        Ok(Self {
            conn: Mutex::new(conn),
            l1_kv: RwLock::new(L1KvCache::default()),
            adaptive_cal_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn get_fresh<T: DeserializeOwned>(&self, key: &str) -> Option<T> {
        let now = Utc::now().timestamp();
        // Fast concurrent L1 RAM read path (zero SQLite mutex contention across all 32 CPU threads!)
        if let Ok(guard) = self.l1_kv.read() {
            if let Some(entry) = guard.map.get(key) {
                return if now - entry.updated_at <= entry.ttl_secs {
                    serde_json::from_str(&entry.payload).ok()
                } else {
                    None
                };
            }
        }
        let row: Option<(String, i64, i64)> = {
            let conn = self.conn.lock().ok()?;
            let mut stmt = conn
                .prepare_cached("SELECT payload, updated_at, ttl_secs FROM kv_cache WHERE key = ?1")
                .ok()?;
            stmt.query_row(params![key], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .ok()
        };
        if let Some((payload, updated_at, ttl_secs)) = row {
            let is_fresh = now - updated_at <= ttl_secs;
            let parsed = if is_fresh {
                serde_json::from_str(&payload).ok()
            } else {
                None
            };
            if let Ok(mut guard) = self.l1_kv.write() {
                guard.insert_if_newer(key.to_string(), payload, updated_at, ttl_secs);
            }
            return parsed;
        }
        None
    }

    pub fn get_stale<T: DeserializeOwned>(&self, key: &str) -> Option<T> {
        if let Ok(guard) = self.l1_kv.read() {
            if let Some(entry) = guard.map.get(key) {
                return serde_json::from_str(&entry.payload).ok();
            }
        }
        let row: Option<(String, i64, i64)> = {
            let conn = self.conn.lock().ok()?;
            let mut stmt = conn
                .prepare_cached("SELECT payload, updated_at, ttl_secs FROM kv_cache WHERE key = ?1")
                .ok()?;
            stmt.query_row(params![key], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .ok()
        };
        let (payload, updated_at, ttl_secs) = row?;
        let parsed = serde_json::from_str(&payload).ok();
        if let Ok(mut guard) = self.l1_kv.write() {
            guard.insert_if_newer(key.to_string(), payload, updated_at, ttl_secs);
        }
        parsed
    }

    /// Returns `(value, age_secs)` for an existing cache entry regardless of TTL,
    /// enabling bounded Stale-While-Revalidate (SWR) on `/api/home`.
    pub fn get_stale_with_age<T: DeserializeOwned>(&self, key: &str) -> Option<(T, i64)> {
        if let Ok(guard) = self.l1_kv.read() {
            if let Some(entry) = guard.map.get(key) {
                let parsed = serde_json::from_str(&entry.payload).ok()?;
                let age = (Utc::now().timestamp() - entry.updated_at).max(0);
                return Some((parsed, age));
            }
        }
        let row: Option<(String, i64, i64)> = {
            let conn = self.conn.lock().ok()?;
            let mut stmt = conn
                .prepare_cached("SELECT payload, updated_at, ttl_secs FROM kv_cache WHERE key = ?1")
                .ok()?;
            stmt.query_row(params![key], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .ok()
        };
        let (payload, updated_at, ttl_secs) = row?;
        let parsed = serde_json::from_str(&payload).ok()?;
        let age = (Utc::now().timestamp() - updated_at).max(0);
        if let Ok(mut guard) = self.l1_kv.write() {
            guard.insert_if_newer(key.to_string(), payload, updated_at, ttl_secs);
        }
        Some((parsed, age))
    }

    /// Returns the most recently updated entry matching `prefix*` (e.g. `home:pt-35.20--91.95:primary:`)
    /// using an O(log N) binary B-tree range scan on the PRIMARY KEY index instead of a LIKE full-table scan.
    pub fn get_latest_by_prefix_with_age<T: DeserializeOwned>(
        &self,
        prefix: &str,
    ) -> Option<(T, i64)> {
        if prefix.is_empty() {
            return None;
        }
        let conn = self.conn.lock().ok()?;
        let row: Option<(String, i64)> = if let Some(upper) = prefix_range_upper_bound(prefix) {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT payload, updated_at FROM kv_cache
                     WHERE key >= ?1 AND key < ?2
                     ORDER BY updated_at DESC LIMIT 1",
                )
                .ok()?;
            stmt.query_row(params![prefix, upper], |r| Ok((r.get(0)?, r.get(1)?)))
                .ok()
        } else {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT payload, updated_at FROM kv_cache
                     WHERE key >= ?1
                     ORDER BY updated_at DESC LIMIT 1",
                )
                .ok()?;
            stmt.query_row(params![prefix], |r| Ok((r.get(0)?, r.get(1)?)))
                .ok()
        };
        let (payload, updated_at) = row?;
        let parsed = serde_json::from_str(&payload).ok()?;
        let age = (Utc::now().timestamp() - updated_at).max(0);
        Some((parsed, age))
    }

    pub fn set<T: Serialize>(&self, key: &str, value: &T, ttl_secs: i64) {
        let Ok(payload) = serde_json::to_string(value) else {
            return;
        };
        let now = Utc::now().timestamp();
        if let Ok(conn) = self.conn.lock() {
            if let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO kv_cache (key, payload, updated_at, ttl_secs)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(key) DO UPDATE SET
                   payload = excluded.payload,
                   updated_at = excluded.updated_at,
                   ttl_secs = excluded.ttl_secs",
            ) {
                let _ = stmt.execute(params![key, payload, now, ttl_secs]);
            }
        }
        if let Ok(mut guard) = self.l1_kv.write() {
            guard.insert(key.to_string(), payload, now, ttl_secs);
        }
    }

    /// Prunes entries expired more than 24 hours ago (retaining 24h stale fallback data
    /// in case an upstream agency goes offline overnight) and truncates the SQLite WAL.
    pub fn maintain(&self) -> usize {
        let now = Utc::now().timestamp();
        let grace_secs = 24 * 3600;
        if let Ok(mut guard) = self.l1_kv.write() {
            guard.prune_expired(now, grace_secs);
        }
        let Ok(conn) = self.conn.lock() else {
            return 0;
        };
        let deleted = conn
            .execute(
                "DELETE FROM kv_cache WHERE (updated_at + ttl_secs + ?1) < ?2",
                params![grace_secs, now],
            )
            .unwrap_or(0);
        // Prune old push_sent_log (> 7d), forecast_archive (> 180d), and verification_hourly (> 90d)
        let _ = conn.execute(
            "DELETE FROM push_sent_log WHERE sent_ts < ?1",
            params![now - 7 * 86400],
        );
        let archive_cutoff = (Utc::now() - ChronoDuration::days(180))
            .format("%Y-%m-%d")
            .to_string();
        let _ = conn.execute(
            "DELETE FROM forecast_archive WHERE target_date < ?1",
            params![archive_cutoff],
        );
        let hourly_cutoff = (Utc::now() - ChronoDuration::days(90))
            .format("%Y-%m-%d")
            .to_string();
        let _ = conn.execute(
            "DELETE FROM verification_hourly WHERE target_hour_ct < ?1",
            params![hourly_cutoff],
        );
        let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        deleted
    }

    #[allow(clippy::too_many_arguments)]
    pub fn archive_forecast(
        &self,
        location_id: &str,
        target_date: &str,
        source_mode: &str,
        high_min_f: i32,
        high_max_f: i32,
        low_min_f: i32,
        low_max_f: i32,
        precip_chance_pct: u8,
    ) {
        if let Ok(conn) = self.conn.lock() {
            if let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO forecast_archive
                 (location_id, target_date, source_mode, high_min_f, high_max_f, low_min_f, low_max_f, precip_chance_pct, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            ) {
                let _ = stmt.execute(params![
                    location_id,
                    target_date,
                    source_mode,
                    high_min_f,
                    high_max_f,
                    low_min_f,
                    low_max_f,
                    precip_chance_pct as i32,
                    Utc::now().to_rfc3339()
                ]);
            }
        }
    }

    pub fn archived_count(&self) -> i64 {
        let Ok(conn) = self.conn.lock() else {
            return 0;
        };
        conn.query_row("SELECT COUNT(*) FROM forecast_archive", [], |r| r.get(0))
            .unwrap_or(0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_verification_forecast(
        &self,
        station_id: &str,
        location_id: &str,
        target_date: &str,
        lead_days: i32,
        provider: &str,
        high_f: f64,
        low_f: f64,
        precip_prob_pct: f64,
        precip_in: f64,
    ) {
        if !high_f.is_finite() || !low_f.is_finite() {
            return;
        }
        let safe_pop = if precip_prob_pct.is_finite() {
            precip_prob_pct
        } else {
            -1.0
        };
        // Negative sentinel (< 0.0) preserves any existing non-zero precip_in on conflict
        // so /api/home daily updates never overwrite QPF logged by verification.rs!
        let safe_precip = if precip_in.is_finite() {
            if precip_in < 0.0 { -1.0 } else { precip_in }
        } else {
            -1.0
        };
        // Immutable canonical-lead lock (D-02): once the first synoptic snapshot for (station, date, lead, provider)
        // is logged, high_f/low_f/precip_in/issued_at NEVER get mutated by later 6-hourly runs (preventing 24h Day-1
        // forecasts from drifting into 6h evening forecasts or dry 0.0" mornings ratcheting to wet!). Only fill
        // previously-missing (< 0.0) PoP or QPF metadata.
        if let Ok(conn) = self.conn.lock() {
            if let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO verification_forecasts
                 (station_id, location_id, target_date, lead_days, provider, high_f, low_f, precip_prob_pct, precip_in, issued_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(station_id, target_date, lead_days, provider) DO UPDATE SET
                   precip_prob_pct = CASE WHEN verification_forecasts.precip_prob_pct < 0.0 AND excluded.precip_prob_pct >= 0.0
                                          THEN excluded.precip_prob_pct ELSE verification_forecasts.precip_prob_pct END,
                   precip_in = CASE WHEN verification_forecasts.precip_in < 0.0 AND excluded.precip_in >= 0.0
                                    THEN excluded.precip_in ELSE verification_forecasts.precip_in END",
            ) {
                let _ = stmt.execute(params![
                    station_id,
                    location_id,
                    target_date,
                    lead_days,
                    provider,
                    high_f,
                    low_f,
                    safe_pop,
                    safe_precip,
                    Utc::now().to_rfc3339()
                ]);
            }
        }
    }

    /// Attaches exact issued [p10, p90] interval bounds (for true closed-loop online ACI coverage)
    /// and/or daily meteorological sky/moisture predictors to an existing `verification_forecasts` row
    /// WITHOUT overwriting the fair 6-hourly p50 high_f/low_f verification snapshot!
    #[allow(clippy::too_many_arguments)]
    pub fn record_verification_intervals_and_meta(
        &self,
        station_id: &str,
        target_date: &str,
        lead_days: i32,
        provider: &str,
        high_min_f: Option<f64>,
        high_max_f: Option<f64>,
        low_min_f: Option<f64>,
        low_max_f: Option<f64>,
        cloud_cover_pct: Option<f64>,
        rh_mean_pct: Option<f64>,
        wind_mean_mph: Option<f64>,
        dewpoint_mean_f: Option<f64>,
    ) {
        if let Ok(conn) = self.conn.lock() {
            if let Ok(mut stmt) = conn.prepare_cached(
                "UPDATE verification_forecasts SET
                   high_min_f = COALESCE(high_min_f, ?5),
                   high_max_f = COALESCE(high_max_f, ?6),
                   low_min_f = COALESCE(low_min_f, ?7),
                   low_max_f = COALESCE(low_max_f, ?8),
                   cloud_cover_pct = COALESCE(cloud_cover_pct, ?9),
                   rh_mean_pct = COALESCE(rh_mean_pct, ?10),
                   wind_mean_mph = COALESCE(wind_mean_mph, ?11),
                   dewpoint_mean_f = COALESCE(dewpoint_mean_f, ?12)
                 WHERE station_id = ?1 AND target_date = ?2 AND lead_days = ?3 AND provider = ?4",
            ) {
                let _ = stmt.execute(params![
                    station_id,
                    target_date,
                    lead_days,
                    provider,
                    high_min_f,
                    high_max_f,
                    low_min_f,
                    low_max_f,
                    cloud_cover_pct,
                    rh_mean_pct,
                    wind_mean_mph,
                    dewpoint_mean_f,
                ]);
            }
        }
    }

    /// Records pre-PAV `raw_pop_pct` on `verification_forecasts` (`COALESCE` preserves first locked snapshot)
    /// so trailing CORP PAV recalibration fits strictly open-loop without closed-loop oscillation or legacy v8 mixing.
    pub fn record_verification_raw_pop_pct(
        &self,
        station_id: &str,
        target_date: &str,
        lead_days: i32,
        provider: &str,
        raw_pop_pct: f64,
    ) {
        if !raw_pop_pct.is_finite() || !(0.0..=100.0).contains(&raw_pop_pct) {
            return;
        }
        if let Ok(conn) = self.conn.lock() {
            let _ = conn.execute(
                "UPDATE verification_forecasts
                 SET raw_pop_pct = COALESCE(raw_pop_pct, ?5)
                 WHERE station_id = ?1 AND target_date = ?2 AND lead_days = ?3 AND provider = ?4",
                params![station_id, target_date, lead_days, provider, raw_pop_pct],
            );
        }
    }

    pub fn upsert_verification_observation(
        &self,
        station_id: &str,
        obs_date: &str,
        actual_high_f: Option<f64>,
        actual_low_f: Option<f64>,
        actual_precip_in: Option<f64>,
    ) {
        if let Ok(conn) = self.conn.lock() {
            if let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO verification_observations
                 (station_id, obs_date, actual_high_f, actual_low_f, actual_precip_in, recorded_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(station_id, obs_date) DO UPDATE SET
                   actual_high_f = COALESCE(excluded.actual_high_f, verification_observations.actual_high_f),
                   actual_low_f = COALESCE(excluded.actual_low_f, verification_observations.actual_low_f),
                   actual_precip_in = COALESCE(excluded.actual_precip_in, verification_observations.actual_precip_in),
                   recorded_at = excluded.recorded_at",
            ) {
                let _ = stmt.execute(params![
                    station_id,
                    obs_date,
                    actual_high_f,
                    actual_low_f,
                    actual_precip_in,
                    Utc::now().to_rfc3339()
                ]);
            }
        }
        if let Ok(mut cal_map) = self.adaptive_cal_cache.lock() {
            cal_map.clear();
        }
    }

    /// Computes rolling N-day head-to-head verification statistics (Heeler vs. NWS vs. 6 component models)
    /// against actual observed Arkansas ASOS highs, lows, and daily precipitation.
    pub fn compute_verification_scorecard(
        &self,
        window_days: i64,
        stations_tracked: usize,
        last_run: Option<String>,
    ) -> VerificationScorecard {
        let cutoff = (Utc::now() - ChronoDuration::days(window_days))
            .format("%Y-%m-%d")
            .to_string();

        let provider_order: [(&str, &str); 17] = [
            ("heeler_ai", "Heeler Weather Network"),
            ("nws_official", "National Weather Service (NWS)"),
            ("noaa_nbm_s3", "NOAA NBM v5.1 2.5km (Direct S3)"),
            ("ncep_nbm_conus", "NOAA NBM 2.5km"),
            ("gfs_hrrr", "NOAA HRRR 3km"),
            ("ncep_rrfs_conus", "NOAA RRFS v1 3km"),
            ("ecmwf_ifs", "ECMWF IFS 9km (Euro)"),
            ("ecmwf_aifs_s3", "ECMWF AIFS v2 (Direct Open Data)"),
            ("ecmwf_aifs025_single", "ECMWF AIFS (Euro AI)"),
            ("dwd_icon_direct", "DWD ICON 13km (Direct Open Data)"),
            ("eccc_direct", "ECCC RDPS 10km + GDPS 15km (Direct)"),
            ("gfs_seamless", "NOAA GFS"),
            ("icon_seamless", "DWD ICON"),
            ("gem_seamless", "CMC RDPS+GEM"),
            ("ukmo_seamless", "UK Met Office 10km"),
            ("ncep_aigfs025", "NOAA AIGFS v1.1"),
            ("ecmwf_ifs025", "ECMWF IFS 25km (Legacy)"),
        ];

        self.flush_ocv_telemetry();
        let Ok(conn) = self.conn.lock() else {
            return VerificationScorecard {
                window_days: window_days as u32,
                stations_tracked,
                pending_forecasts: 0,
                observed_station_days: 0,
                adaptive_calibration_active: false,
                last_verification_run: last_run,
                matched_nws_heeler_mae_f: None,
                matched_nws_official_mae_f: None,
                matched_nws_samples: None,
                matched_nws_dm_p_value: None,
                nws_includes_legacy_12h_periods: false,
                unseen_stations_count: None,
                unseen_matched_samples: None,
                unseen_heeler_mae_f: None,
                unseen_nbm_mae_f: None,
                unseen_dm_p_value: None,
                long_range_verified_samples: None,
                long_range_combined_mae_f: None,
                spatial_urma_mrms: None,
                hazard_diagnostics: None,
                ocv_audit: None,
                providers: Vec::new(),
            };
        };

        let pending_forecasts: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM verification_forecasts vf
                 LEFT JOIN verification_observations vo
                   ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
                 WHERE vo.obs_date IS NULL",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);

        let observed_station_days: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM verification_observations WHERE obs_date >= ?1",
                params![cutoff],
                |r| r.get(0),
            )
            .unwrap_or(0);

        struct Acc {
            n_hi: usize,
            abs_hi: f64,
            bias_hi: f64,
            within3_hi: usize,
            n_lo: usize,
            abs_lo: f64,
            bias_lo: f64,
            within3_lo: usize,
            n_pcp: usize,
            brier_sum: f64,
            pcp_pairs: Vec<(f64, f64)>,
            n_cold_ext: usize,
            abs_cold_ext: f64,
            n_heat_ext: usize,
            abs_heat_ext: f64,
            n_heavy_pcp_all: usize,
            heavy_brier_all_sum: f64,
            n_crps: usize,
            crps_sum: f64,
            n_tw_heat: usize,
            tw_heat_sum: f64,
            n_tw_cold: usize,
            tw_cold_sum: f64,
        }
        // 7 Arkansas ASOS/AWOS airports permanently quarantined from ML-MOS historical & live retraining
        const SPATIAL_HOLDOUT_ICAOS: [&str; 7] = [
            "KORK", "KSUZ", "KBDQ", "KDRP", "KASG", "KROG", "KSLG",
        ];
        // Epoch when `fetch_nws_daily_benchmark` upgraded from 10-hub 12h periods to 32-hub 24h `[00:00–23:59 CT]` hourly-aligned extrema
        const NWS_24H_EPOCH: &str = "2027-01-02T06:00:00Z";
        let (pre_epoch_nws, post_epoch_nws): (i64, i64) = conn
            .query_row(
                "SELECT
                    COALESCE(SUM(CASE WHEN vf.issued_at < ?2 THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN vf.issued_at >= ?2 THEN 1 ELSE 0 END), 0)
                 FROM verification_forecasts vf
                 INNER JOIN verification_observations vo
                   ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
                 WHERE vf.target_date >= ?1
                   AND vf.lead_days BETWEEN 1 AND 3
                   AND vf.provider = 'nws_official'",
                params![cutoff, NWS_24H_EPOCH],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap_or((0, 0));
        let filter_legacy_nws = post_epoch_nws >= 10;
        let nws_includes_legacy_12h_periods = !filter_legacy_nws && pre_epoch_nws > 0;

        let mut stats: HashMap<String, Acc> = HashMap::new();
        // Exact matched (station_id, target_date, lead_days) intersection for apples-to-apples comparison vs Heeler
        let mut heeler_by_key: HashMap<(String, String, i32), (f64, f64, Option<f64>, Option<f64>)> = HashMap::new();
        let mut provider_by_key: HashMap<String, HashMap<(String, String, i32), (f64, f64)>> = HashMap::new();

        if let Ok(mut stmt) = conn.prepare(
            "SELECT vf.provider, vf.high_f, vf.low_f, vf.precip_prob_pct, vf.precip_in,
                    vf.high_min_f, vf.high_max_f, vf.low_min_f, vf.low_max_f,
                    vo.actual_high_f, vo.actual_low_f, vo.actual_precip_in,
                    vf.station_id, vf.target_date, vf.lead_days
             FROM verification_forecasts vf
             INNER JOIN verification_observations vo
               ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
             WHERE vf.target_date >= ?1
               AND vf.lead_days BETWEEN 1 AND 3
               AND NOT (vf.provider = 'noaa_nbm_s3' AND vf.issued_at < '2026-12-30T13:30:00Z')
               AND (?2 = 0 OR NOT (vf.provider = 'nws_official' AND vf.issued_at < ?3))",
        ) {
            if let Ok(rows) = stmt.query_map(
                params![cutoff, i32::from(filter_legacy_nws), NWS_24H_EPOCH],
                |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, f64>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, f64>(4).unwrap_or(0.0),
                    r.get::<_, Option<f64>>(5).unwrap_or(None),
                    r.get::<_, Option<f64>>(6).unwrap_or(None),
                    r.get::<_, Option<f64>>(7).unwrap_or(None),
                    r.get::<_, Option<f64>>(8).unwrap_or(None),
                    r.get::<_, Option<f64>>(9)?,
                    r.get::<_, Option<f64>>(10)?,
                    r.get::<_, Option<f64>>(11)?,
                    r.get::<_, String>(12)?,
                    r.get::<_, String>(13)?,
                    r.get::<_, i32>(14)?,
                ))
            }) {
                for row in rows.flatten() {
                    let (
                        prov, f_hi, f_lo, f_pop, f_qpf,
                        h_min, h_max, l_min, l_max,
                        a_hi, a_lo, a_pcp,
                        stn_id, t_date, lead_d,
                    ) = row;
                    if prov == "heeler_ai" {
                        heeler_by_key.insert((stn_id, t_date, lead_d), (f_hi, f_lo, a_hi, a_lo));
                    } else {
                        provider_by_key
                            .entry(prov.clone())
                            .or_default()
                            .insert((stn_id, t_date, lead_d), (f_hi, f_lo));
                    }
                    let entry = stats.entry(prov).or_insert(Acc {
                        n_hi: 0,
                        abs_hi: 0.0,
                        bias_hi: 0.0,
                        within3_hi: 0,
                        n_lo: 0,
                        abs_lo: 0.0,
                        bias_lo: 0.0,
                        within3_lo: 0,
                        n_pcp: 0,
                        brier_sum: 0.0,
                        pcp_pairs: Vec::new(),
                        n_cold_ext: 0,
                        abs_cold_ext: 0.0,
                        n_heat_ext: 0,
                        abs_heat_ext: 0.0,
                        n_heavy_pcp_all: 0,
                        heavy_brier_all_sum: 0.0,
                        n_crps: 0,
                        crps_sum: 0.0,
                        n_tw_heat: 0,
                        tw_heat_sum: 0.0,
                        n_tw_cold: 0,
                        tw_cold_sum: 0.0,
                    });
                    if let Some(oh) = a_hi {
                        let err = f_hi - oh;
                        entry.n_hi += 1;
                        entry.abs_hi += err.abs();
                        entry.bias_hi += err;
                        if err.abs() <= 3.0 {
                            entry.within3_hi += 1;
                        }
                        // Diagnostic conditional extreme MAE retained ONLY as secondary descriptive readout;
                        // primary extreme scoring uses strictly proper all-days twCRPS below (Lerch et al. 2017)!
                        if oh >= 92.0 {
                            entry.n_heat_ext += 1;
                            entry.abs_heat_ext += err.abs();
                        }
                        // Strictly apples-to-apples probabilistic CRPS & twCRPS:
                        // ONLY score providers that actually issued probabilistic uncertainty bounds (`hi_b > lo_b`).
                        // Purely deterministic point models get `temp_crps_f: None` rather than having deterministic MAE masquerade as CRPS!
                        if let (Some(lo_b), Some(hi_b)) = (h_min, h_max) {
                            if hi_b > lo_b {
                                let sig_h = ((hi_b - lo_b) / 2.5631).clamp(0.5, 20.0);
                                entry.n_crps += 1;
                                entry.crps_sum += gaussian_or_det_crps(f_hi, sig_h, oh);
                                entry.n_tw_heat += 1;
                                entry.tw_heat_sum += twcrps_upper_threshold(f_hi, sig_h, oh, 92.0);
                            }
                        }
                    }
                    if let Some(ol) = a_lo {
                        let err = f_lo - ol;
                        entry.n_lo += 1;
                        entry.abs_lo += err.abs();
                        entry.bias_lo += err;
                        if err.abs() <= 3.0 {
                            entry.within3_lo += 1;
                        }
                        if ol <= 28.0 {
                            entry.n_cold_ext += 1;
                            entry.abs_cold_ext += err.abs();
                        }
                        if let (Some(lo_b), Some(hi_b)) = (l_min, l_max) {
                            if hi_b > lo_b {
                                let sig_l = ((hi_b - lo_b) / 2.5631).clamp(0.5, 20.0);
                                entry.n_crps += 1;
                                entry.crps_sum += gaussian_or_det_crps(f_lo, sig_l, ol);
                                entry.n_tw_cold += 1;
                                entry.tw_cold_sum += twcrps_lower_threshold(f_lo, sig_l, ol, 28.0);
                            }
                        }
                    }
                    if let Some(op) = a_pcp {
                        // Skip `-1.0` missing-PoP sentinel (verification.rs writes -1.0 when PoP is unavailable)
                        if (0.0..=100.0).contains(&f_pop) {
                            let p = (f_pop / 100.0).clamp(0.0, 1.0);
                            let y = if op >= 0.01 { 1.0 } else { 0.0 };
                            entry.n_pcp += 1;
                            entry.brier_sum += (p - y).powi(2);
                            entry.pcp_pairs.push((p, y));
                            // D-01 Forecaster's Dilemma fix: strictly proper ALL-DAYS >=0.50" exceedance Brier score
                            // (evaluated on BOTH heavy-rain days AND dry/light days so constant over-forecasting is penalized!).
                            // Providers without point QPF log `-1.0` and are excluded rather than forced into a discontinuous fallback.
                            if f_qpf >= 0.0 && f_qpf.is_finite() {
                                // Scheuerer & Hamill (2015) Censored Shifted Gamma exceedance P(QPF >= 0.50" | f_qpf, f_pop)
                                let p_heavy = if f_qpf > 0.0 || p >= 0.15 {
                                    let mu = (0.04 + 0.92 * f_qpf + 0.14 * p * p).max(0.01);
                                    let sigma = (0.58 * mu.powf(0.68)).max(0.02);
                                    let shift = -(0.32 * mu * (1.0 - p)).clamp(0.0, 4.0);
                                    let k = ((mu / sigma).powi(2)).clamp(0.05, 120.0);
                                    let sc = ((sigma * sigma) / mu).max(1e-4);
                                    let exc = 1.0 - crate::services::ml_mos::regularized_gamma_p(
                                        k,
                                        (0.50 - shift).max(0.0) / sc,
                                    );
                                    exc.clamp(0.0, 0.98).min(p.max(0.03))
                                } else {
                                    0.0
                                };
                                let y_heavy = if op >= 0.50 { 1.0 } else { 0.0 };
                                entry.n_heavy_pcp_all += 1;
                                entry.heavy_brier_all_sum += (p_heavy - y_heavy).powi(2);
                            }
                        }
                    }
                }
            }
        }

        let round2 = |v: f64| (v * 100.0).round() / 100.0;
        let round3 = |v: f64| (v * 1000.0).round() / 1000.0;
        let round1 = |v: f64| (v * 10.0).round() / 10.0;

        // Compute exact matched (station_id, target_date, lead_days) head-to-head MAE + Hering-Genton (2011)
        // spatially-aggregated Diebold-Mariano significance p-value on daily loss differentials vs Heeler
        let compute_matched = |pid: &str| -> (Option<f64>, Option<f64>, Option<f64>, Option<usize>, Option<f64>) {
            let Some(pmap) = provider_by_key.get(pid) else {
                return (None, None, None, None, None);
            };
            let mut h_err = 0.0_f64;
            let mut p_err = 0.0_f64;
            let mut t_cnt = 0usize;
            let mut pair_cnt = 0usize;
            // Group loss differentials by target_date to account for spatial correlation across 32 AR hubs
            let mut daily_diffs: std::collections::BTreeMap<String, (f64, usize)> = std::collections::BTreeMap::new();
            for (k, &(phi, plo)) in pmap {
                if let Some(&(hhi, hlo, a_hi, a_lo)) = heeler_by_key.get(k) {
                    pair_cnt += 1;
                    let mut d_sum = 0.0_f64;
                    let mut d_n = 0usize;
                    if let Some(oh) = a_hi {
                        let he = (hhi - oh).abs();
                        let pe = (phi - oh).abs();
                        h_err += he;
                        p_err += pe;
                        t_cnt += 1;
                        d_sum += pe - he;
                        d_n += 1;
                    }
                    if let Some(ol) = a_lo {
                        let he = (hlo - ol).abs();
                        let pe = (plo - ol).abs();
                        h_err += he;
                        p_err += pe;
                        t_cnt += 1;
                        d_sum += pe - he;
                        d_n += 1;
                    }
                    if d_n > 0 {
                        let e = daily_diffs.entry(k.1.clone()).or_insert((0.0, 0));
                        e.0 += d_sum / d_n as f64;
                        e.1 += 1;
                    }
                }
            }
            if t_cnt == 0 || pair_cnt == 0 {
                return (None, None, None, None, None);
            }
            let hm = h_err / t_cnt as f64;
            let pm = p_err / t_cnt as f64;
            let dated_series: Vec<(String, f64)> = daily_diffs
                .iter()
                .filter(|(_, (_, n))| *n > 0)
                .map(|(d, (s, n))| (d.clone(), s / *n as f64))
                .collect();
            let dm_p = diebold_mariano_hac_dated_p_value(&dated_series).map(round3);
            (Some(round2(hm)), Some(round2(pm)), Some(round2(pm - hm)), Some(pair_cnt), dm_p)
        };

        let (matched_nws_heeler_mae_f, matched_nws_official_mae_f, _, matched_nws_samples, matched_nws_dm_p_value) =
            compute_matched("nws_official");

        // Spatially held-out verification across the 7 Arkansas airports with ZERO ML-MOS training overlap
        let compute_unseen_vs = |pid: &str| -> (Option<f64>, Option<f64>, Option<usize>, Option<f64>) {
            let Some(pmap) = provider_by_key.get(pid) else {
                return (None, None, None, None);
            };
            let mut h_err = 0.0_f64;
            let mut p_err = 0.0_f64;
            let mut t_cnt = 0usize;
            let mut pair_cnt = 0usize;
            let mut daily_diffs: std::collections::BTreeMap<String, (f64, usize)> = std::collections::BTreeMap::new();
            for (k, &(phi, plo)) in pmap {
                if !SPATIAL_HOLDOUT_ICAOS.contains(&k.0.as_str()) {
                    continue;
                }
                if let Some(&(hhi, hlo, a_hi, a_lo)) = heeler_by_key.get(k) {
                    pair_cnt += 1;
                    let mut d_sum = 0.0_f64;
                    let mut d_n = 0usize;
                    if let Some(oh) = a_hi {
                        let he = (hhi - oh).abs();
                        let pe = (phi - oh).abs();
                        h_err += he;
                        p_err += pe;
                        t_cnt += 1;
                        d_sum += pe - he;
                        d_n += 1;
                    }
                    if let Some(ol) = a_lo {
                        let he = (hlo - ol).abs();
                        let pe = (plo - ol).abs();
                        h_err += he;
                        p_err += pe;
                        t_cnt += 1;
                        d_sum += pe - he;
                        d_n += 1;
                    }
                    if d_n > 0 {
                        let e = daily_diffs.entry(k.1.clone()).or_insert((0.0, 0));
                        e.0 += d_sum / d_n as f64;
                        e.1 += 1;
                    }
                }
            }
            if t_cnt == 0 || pair_cnt == 0 {
                return (None, None, None, None);
            }
            let dated_series: Vec<(String, f64)> = daily_diffs
                .iter()
                .filter(|(_, (_, n))| *n > 0)
                .map(|(d, (s, n))| (d.clone(), s / *n as f64))
                .collect();
            let dm_p = diebold_mariano_hac_dated_p_value(&dated_series).map(round3);
            (
                Some(round2(h_err / t_cnt as f64)),
                Some(round2(p_err / t_cnt as f64)),
                Some(pair_cnt),
                dm_p,
            )
        };
        let unseen_nbm_om = compute_unseen_vs("ncep_nbm_conus");
        let unseen_nbm_s3 = compute_unseen_vs("noaa_nbm_s3");
        let (unseen_heeler_mae_f, unseen_nbm_mae_f, unseen_matched_samples, unseen_dm_p_value) =
            if unseen_nbm_om.2.unwrap_or(0) >= unseen_nbm_s3.2.unwrap_or(0) && unseen_nbm_om.2.unwrap_or(0) > 0 {
                unseen_nbm_om
            } else {
                unseen_nbm_s3
            };
        let unseen_stations_count = unseen_matched_samples.map(|_| SPATIAL_HOLDOUT_ICAOS.len());

        // D-16: Compute verified Long-Range Days 6-14 performance from already-logged `heeler_long_range%` rows
        let (long_range_verified_samples, long_range_combined_mae_f) = conn
            .query_row(
                "SELECT COUNT(*), AVG(ABS(vf.high_f - vo.actual_high_f) + ABS(vf.low_f - vo.actual_low_f)) * 0.5
                 FROM verification_forecasts vf
                 INNER JOIN verification_observations vo
                   ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
                 WHERE vf.target_date >= ?1
                   AND vf.lead_days BETWEEN 6 AND 14
                   AND vf.provider LIKE 'heeler_long_range%'
                   AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL",
                params![cutoff],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<f64>>(1)?)),
            )
            .ok()
            .map(|(n, m)| {
                if n > 0 {
                    (Some(n as usize), m.filter(|v| v.is_finite()).map(round2))
                } else {
                    (None, None)
                }
            })
            .unwrap_or((None, None));

        let mut providers = Vec::new();
        let mut total_verified_heeler = 0usize;

        for (pid, label) in provider_order {
            if let Some(a) = stats.get(pid) {
                let samples = a.n_hi.max(a.n_lo);
                if pid == "heeler_ai" {
                    total_verified_heeler = samples;
                }
                let hi_mae = (a.n_hi > 0).then(|| round2(a.abs_hi / a.n_hi as f64));
                let lo_mae = (a.n_lo > 0).then(|| round2(a.abs_lo / a.n_lo as f64));
                let total_t = a.n_hi + a.n_lo;
                let comb_mae = (total_t > 0)
                    .then(|| round2((a.abs_hi + a.abs_lo) / total_t as f64));
                let within3 = (total_t > 0)
                    .then(|| round1(((a.within3_hi + a.within3_lo) as f64 / total_t as f64) * 100.0));
                let hi_bias = (a.n_hi > 0).then(|| round2(a.bias_hi / a.n_hi as f64));
                let lo_bias = (a.n_lo > 0).then(|| round2(a.bias_lo / a.n_lo as f64));
                let brier = (a.n_pcp > 0).then(|| round2(a.brier_sum / a.n_pcp as f64));
                let cold_ext_mae = (a.n_cold_ext > 0).then(|| round2(a.abs_cold_ext / a.n_cold_ext as f64));
                let heat_ext_mae = (a.n_heat_ext > 0).then(|| round2(a.abs_heat_ext / a.n_heat_ext as f64));
                let heavy_brier = (a.n_heavy_pcp_all > 0).then(|| round3(a.heavy_brier_all_sum / a.n_heavy_pcp_all as f64));
                let temp_crps_f = (a.n_crps > 0).then(|| round2(a.crps_sum / a.n_crps as f64));
                let twcrps_heat_f = (a.n_tw_heat > 0).then(|| round3(a.tw_heat_sum / a.n_tw_heat as f64));
                let twcrps_cold_f = (a.n_tw_cold > 0).then(|| round3(a.tw_cold_sum / a.n_tw_cold as f64));
                let (precip_bss, precip_mcb, precip_dsc) = if a.pcp_pairs.len() >= 10 {
                    let (bss, mcb, dsc) = corp_brier_decomposition(&a.pcp_pairs);
                    (bss.map(round3), Some(round3(mcb)), Some(round3(dsc)))
                } else {
                    (None, None, None)
                };
                let (m_heeler, m_prov, m_delta, m_samples, m_dm_p) = if pid == "heeler_ai" {
                    (comb_mae, comb_mae, comb_mae.map(|_| 0.0), (samples > 0).then_some(samples), None)
                } else {
                    compute_matched(pid)
                };

                providers.push(VerificationProviderStat {
                    provider_id: pid.to_string(),
                    label: label.to_string(),
                    samples,
                    high_mae_f: hi_mae,
                    low_mae_f: lo_mae,
                    combined_mae_f: comb_mae,
                    high_bias_f: hi_bias,
                    low_bias_f: lo_bias,
                    within_3f_pct: within3,
                    precip_brier: brier,
                    extreme_cold_mae_f: cold_ext_mae,
                    extreme_heat_mae_f: heat_ext_mae,
                    heavy_precip_brier: heavy_brier,
                    temp_crps_f,
                    twcrps_heat_f,
                    twcrps_cold_f,
                    precip_bss,
                    precip_mcb,
                    precip_dsc,
                    matched_heeler_mae_f: m_heeler,
                    matched_provider_mae_f: m_prov,
                    matched_delta_f: m_delta,
                    matched_samples: m_samples,
                    matched_dm_p_value: m_dm_p,
                });
            } else {
                providers.push(VerificationProviderStat {
                    provider_id: pid.to_string(),
                    label: label.to_string(),
                    samples: 0,
                    high_mae_f: None,
                    low_mae_f: None,
                    combined_mae_f: None,
                    high_bias_f: None,
                    low_bias_f: None,
                    within_3f_pct: None,
                    precip_brier: None,
                    extreme_cold_mae_f: None,
                    extreme_heat_mae_f: None,
                    heavy_precip_brier: None,
                    temp_crps_f: None,
                    twcrps_heat_f: None,
                    twcrps_cold_f: None,
                    precip_bss: None,
                    precip_mcb: None,
                    precip_dsc: None,
                    matched_heeler_mae_f: None,
                    matched_provider_mae_f: None,
                    matched_delta_f: None,
                    matched_samples: None,
                    matched_dm_p_value: None,
                });
            }
        }

        // WMO/NCEP matched-pair ranking: rank providers by apples-to-apples `matched_delta_f` vs Heeler
        // (same stations, same dates, same lead times) so newly added 1-day models can never skip harder days!
        // Falls back cleanly to raw `combined_mae_f` when Heeler has no verified samples yet.
        let has_heeler_baseline = total_verified_heeler > 0;
        if providers.iter().any(|p| p.combined_mae_f.is_some()) {
            providers.sort_by(|a, b| {
                let rank_key = |p: &VerificationProviderStat| -> (u8, f64, f64) {
                    if p.samples == 0 || p.combined_mae_f.is_none() {
                        return (2, 999.0, 999.0);
                    }
                    if has_heeler_baseline {
                        if let Some(d) = p.matched_delta_f {
                            return (0, d, p.combined_mae_f.unwrap_or(99.0));
                        }
                        return (1, p.combined_mae_f.unwrap_or(99.0), 999.0);
                    }
                    (0, p.combined_mae_f.unwrap_or(99.0), 0.0)
                };
                let ka = rank_key(a);
                let kb = rank_key(b);
                ka.0.cmp(&kb.0)
                    .then_with(|| ka.1.partial_cmp(&kb.1).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| ka.2.partial_cmp(&kb.2).unwrap_or(std::cmp::Ordering::Equal))
            });
        }

        let spatial_urma_mrms = Self::query_spatial_verification_summary(&conn, &cutoff);
        let hazard_diagnostics = Self::query_hazard_diagnostic_summary(&conn, &cutoff);
        let ocv_audit = Self::query_ocv_audit_summary(&conn, &cutoff, window_days as u32);

        VerificationScorecard {
            window_days: window_days as u32,
            stations_tracked,
            pending_forecasts,
            observed_station_days,
            adaptive_calibration_active: total_verified_heeler >= 10,
            last_verification_run: last_run,
            matched_nws_heeler_mae_f,
            matched_nws_official_mae_f,
            matched_nws_samples,
            matched_nws_dm_p_value,
            nws_includes_legacy_12h_periods,
            unseen_stations_count,
            unseen_matched_samples,
            unseen_heeler_mae_f,
            unseen_nbm_mae_f,
            unseen_dm_p_value,
            long_range_verified_samples,
            long_range_combined_mae_f,
            spatial_urma_mrms,
            hazard_diagnostics,
            ocv_audit,
            providers,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_spatial_verification_score(
        &self,
        target_date: &str,
        region: &str,
        pixel_count: usize,
        tmax_mae_f: Option<f64>,
        tmin_mae_f: Option<f64>,
        tmax_bias_f: Option<f64>,
        tmin_bias_f: Option<f64>,
        qpe_mae_in: Option<f64>,
        fss_010_25km: Option<f64>,
        fss_050_25km: Option<f64>,
        nbm_tmax_mae_f: Option<f64>,
        nbm_tmin_mae_f: Option<f64>,
        nbm_qpe_mae_in: Option<f64>,
        nbm_fss_010_25km: Option<f64>,
    ) {
        let Ok(conn) = self.conn.lock() else {
            return;
        };
        let now_iso = Utc::now().to_rfc3339();
        let _ = conn.execute(
            "INSERT INTO verification_spatial_scores (
                target_date, region, pixel_count, tmax_mae_f, tmin_mae_f,
                tmax_bias_f, tmin_bias_f, qpe_mae_in, fss_010_25km, fss_050_25km,
                nbm_tmax_mae_f, nbm_tmin_mae_f, nbm_qpe_mae_in, nbm_fss_010_25km, verified_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
             ON CONFLICT(target_date, region) DO UPDATE SET
                pixel_count = excluded.pixel_count,
                tmax_mae_f = COALESCE(excluded.tmax_mae_f, verification_spatial_scores.tmax_mae_f),
                tmin_mae_f = COALESCE(excluded.tmin_mae_f, verification_spatial_scores.tmin_mae_f),
                tmax_bias_f = COALESCE(excluded.tmax_bias_f, verification_spatial_scores.tmax_bias_f),
                tmin_bias_f = COALESCE(excluded.tmin_bias_f, verification_spatial_scores.tmin_bias_f),
                qpe_mae_in = COALESCE(excluded.qpe_mae_in, verification_spatial_scores.qpe_mae_in),
                fss_010_25km = COALESCE(excluded.fss_010_25km, verification_spatial_scores.fss_010_25km),
                fss_050_25km = COALESCE(excluded.fss_050_25km, verification_spatial_scores.fss_050_25km),
                nbm_tmax_mae_f = COALESCE(excluded.nbm_tmax_mae_f, verification_spatial_scores.nbm_tmax_mae_f),
                nbm_tmin_mae_f = COALESCE(excluded.nbm_tmin_mae_f, verification_spatial_scores.nbm_tmin_mae_f),
                nbm_qpe_mae_in = COALESCE(excluded.nbm_qpe_mae_in, verification_spatial_scores.nbm_qpe_mae_in),
                nbm_fss_010_25km = COALESCE(excluded.nbm_fss_010_25km, verification_spatial_scores.nbm_fss_010_25km),
                verified_at = excluded.verified_at",
            params![
                target_date,
                region,
                pixel_count as i64,
                tmax_mae_f,
                tmin_mae_f,
                tmax_bias_f,
                tmin_bias_f,
                qpe_mae_in,
                fss_010_25km,
                fss_050_25km,
                nbm_tmax_mae_f,
                nbm_tmin_mae_f,
                nbm_qpe_mae_in,
                nbm_fss_010_25km,
                now_iso,
            ],
        );
    }

    pub fn flush_ocv_telemetry(&self) {
        let (aud, rew, warn_ov, interv) = crate::services::ai_analyst::drain_ocv_telemetry_deltas();
        if aud == 0 && rew == 0 && warn_ov == 0 && interv == 0 {
            return;
        }
        let Ok(conn) = self.conn.lock() else {
            return;
        };
        let now_u = Utc::now();
        let off = crate::services::solar::us_central_offset_hours_utc(now_u) as i64;
        let date_ct = (now_u + ChronoDuration::hours(off)).format("%Y-%m-%d").to_string();
        let _ = conn.execute(
            "INSERT INTO ocv_audit_daily (date_ct, briefings_audited, claim_rewrites, active_warning_overrides, intervened_briefings)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(date_ct) DO UPDATE SET
               briefings_audited = ocv_audit_daily.briefings_audited + excluded.briefings_audited,
               claim_rewrites = ocv_audit_daily.claim_rewrites + excluded.claim_rewrites,
               active_warning_overrides = ocv_audit_daily.active_warning_overrides + excluded.active_warning_overrides,
               intervened_briefings = ocv_audit_daily.intervened_briefings + excluded.intervened_briefings",
            params![date_ct, aud as i64, rew as i64, warn_ov as i64, interv as i64],
        );
    }

    pub fn upsert_pavement_skin_forecast(
        &self,
        target_hour_utc: &str,
        pred_skin_f: f64,
        pred_road_f: f64,
        pred_bridge_f: f64,
    ) {
        if !pred_skin_f.is_finite() || !pred_road_f.is_finite() || !pred_bridge_f.is_finite() {
            return;
        }
        let Ok(conn) = self.conn.lock() else { return };
        // Lock the first pre-arrival thermal-spun-up prediction immutably (`DO NOTHING` prevents +1h refreshes overwriting +12h leads!)
        let _ = conn.execute(
            "INSERT INTO verification_pavement_skin (target_hour_utc, pred_skin_f, pred_road_f, pred_bridge_f)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(target_hour_utc) DO NOTHING",
            params![target_hour_utc, pred_skin_f, pred_road_f, pred_bridge_f],
        );
    }

    pub fn record_pavement_skin_observation(&self, target_hour_utc: &str, actual_skin_f: f64) -> bool {
        if !actual_skin_f.is_finite() {
            return false;
        }
        let Ok(conn) = self.conn.lock() else { return false };
        let now_iso = Utc::now().to_rfc3339();
        conn.execute(
            "UPDATE verification_pavement_skin
             SET actual_skin_f = ?2, verified_at = ?3
             WHERE target_hour_utc = ?1",
            params![target_hour_utc, actual_skin_f, now_iso],
        )
        .map(|n| n > 0)
        .unwrap_or(false)
    }

    pub fn upsert_fzfg_daily_forecast(&self, station_id: &str, target_date: &str, max_pred_prob_pct: f64) {
        if station_id.is_empty() || !max_pred_prob_pct.is_finite() {
            return;
        }
        let Ok(conn) = self.conn.lock() else { return };
        let _ = conn.execute(
            "INSERT INTO verification_fzfg_daily (station_id, target_date, max_pred_prob_pct)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(station_id, target_date) DO UPDATE SET
               max_pred_prob_pct = CASE
                 WHEN verification_fzfg_daily.obs_checked = 0 THEN MAX(verification_fzfg_daily.max_pred_prob_pct, excluded.max_pred_prob_pct)
                 ELSE verification_fzfg_daily.max_pred_prob_pct
               END",
            params![station_id, target_date, max_pred_prob_pct.clamp(0.0, 100.0)],
        );
    }

    pub fn record_fzfg_live_obs(
        &self,
        station_id: &str,
        target_date: &str,
        is_fzfg_hit: bool,
        vis_mi: Option<f64>,
        temp_f: Option<f64>,
    ) {
        let Ok(conn) = self.conn.lock() else { return };
        let _ = conn.execute(
            "UPDATE verification_fzfg_daily
             SET obs_checked = 1,
                 obs_fzfg_hit = MAX(obs_fzfg_hit, ?3),
                 min_vis_mi = CASE
                   WHEN ?4 IS NULL THEN min_vis_mi
                   WHEN min_vis_mi IS NULL THEN ?4
                   ELSE MIN(min_vis_mi, ?4)
                 END,
                 min_temp_f = CASE
                   WHEN ?5 IS NULL THEN min_temp_f
                   WHEN min_temp_f IS NULL THEN ?5
                   ELSE MIN(min_temp_f, ?5)
                 END
             WHERE station_id = ?1 AND target_date = ?2",
            params![station_id, target_date, i32::from(is_fzfg_hit), vis_mi, temp_f],
        );
    }

    pub fn upsert_arrival_window_forecast(
        &self,
        station_id: &str,
        event_date: &str,
        hazard_kind: &str,
        t10_epoch: i64,
        t50_epoch: i64,
        t90_epoch: i64,
        prob_pct: u8,
    ) {
        if station_id.is_empty() || t90_epoch < t10_epoch {
            return;
        }
        let Ok(conn) = self.conn.lock() else { return };
        // Lock the first pre-arrival window issued for `(station_id, event_date, hazard_kind)` (`DO NOTHING` on conflict)
        let _ = conn.execute(
            "INSERT INTO verification_arrival_windows (
                station_id, event_date, hazard_kind, t10_epoch, t50_epoch, t90_epoch, prob_pct
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(station_id, event_date, hazard_kind) DO NOTHING",
            params![station_id, event_date, hazard_kind, t10_epoch, t50_epoch, t90_epoch, i64::from(prob_pct)],
        );
    }

    pub fn record_arrival_window_obs(&self, station_id: &str, hazard_kind: &str, now_epoch: i64, triggered: bool) {
        let Ok(conn) = self.conn.lock() else { return };
        if triggered {
            let _ = conn.execute(
                "UPDATE verification_arrival_windows
                 SET actual_onset_epoch = ?3, checked_final = 1
                 WHERE station_id = ?1
                   AND hazard_kind = ?2
                   AND actual_onset_epoch IS NULL
                   AND ?3 BETWEEN (t10_epoch - 43200) AND (t90_epoch + 43200)",
                params![station_id, hazard_kind, now_epoch],
            );
        }
        // Finalize expired windows (>12h past t90) so non-events and late busts are cleanly accounted without right-censoring
        let _ = conn.execute(
            "UPDATE verification_arrival_windows
             SET checked_final = 1
             WHERE station_id = ?1 AND hazard_kind = ?2 AND checked_final = 0 AND ?3 > (t90_epoch + 43200)",
            params![station_id, hazard_kind, now_epoch],
        );
    }

    pub fn upsert_qvp_rapid_collapse_alert(
        &self,
        site_id: &str,
        alert_hour_utc: &str,
        bright_band_km: f64,
        descent_rate_m_hr: f64,
        alert_epoch: i64,
    ) {
        let Ok(conn) = self.conn.lock() else { return };
        let _ = conn.execute(
            "INSERT INTO verification_qvp_changeovers (
                site_id, alert_hour_utc, bright_band_km, descent_rate_m_hr, alert_epoch, winter_obs_hit
             ) VALUES (?1, ?2, ?3, ?4, ?5, 0)
             ON CONFLICT(site_id, alert_hour_utc) DO NOTHING",
            params![site_id, alert_hour_utc, bright_band_km, descent_rate_m_hr, alert_epoch],
        );
    }

    pub fn record_qvp_winter_obs_hit(&self, site_id: &str, now_epoch: i64) {
        let Ok(conn) = self.conn.lock() else { return };
        let _ = conn.execute(
            "UPDATE verification_qvp_changeovers
             SET winter_obs_hit = 1
             WHERE site_id = ?1
               AND ?2 BETWEEN (alert_epoch - 1800) AND (alert_epoch + 10800)",
            params![site_id, now_epoch],
        );
    }

    fn query_hazard_diagnostic_summary(
        conn: &Connection,
        cutoff_date: &str,
    ) -> Option<HazardDiagnosticVerificationSummary> {
        let r2 = |v: Option<f64>| v.filter(|x| x.is_finite()).map(|x| (x * 100.0).round() / 100.0);
        let r3 = |v: Option<f64>| v.filter(|x| x.is_finite()).map(|x| (x * 1000.0).round() / 1000.0);
        let r1 = |v: Option<f64>| v.filter(|x| x.is_finite()).map(|x| (x * 10.0).round() / 10.0);
        let cutoff_iso = format!("{}T00:00Z", cutoff_date);
        let today_ct = (Utc::now()
            + ChronoDuration::hours(crate::services::solar::us_central_offset_hours_utc(Utc::now()) as i64))
            .format("%Y-%m-%d")
            .to_string();

        let (skin_n, skin_mae, skin_bias): (i64, Option<f64>, Option<f64>) = conn
            .query_row(
                "SELECT COUNT(*), AVG(ABS(pred_skin_f - actual_skin_f)), AVG(pred_skin_f - actual_skin_f)
                 FROM verification_pavement_skin
                 WHERE target_hour_utc >= ?1 AND actual_skin_f IS NOT NULL",
                params![cutoff_iso],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap_or((0, None, None));

        let (fz_n, fz_hits, fz_brier, fz_tp, fz_fp): (i64, i64, Option<f64>, i64, i64) = conn
            .query_row(
                "SELECT COUNT(*),
                        COALESCE(SUM(obs_fzfg_hit), 0),
                        AVG(((max_pred_prob_pct / 100.0) - CAST(obs_fzfg_hit AS REAL)) * ((max_pred_prob_pct / 100.0) - CAST(obs_fzfg_hit AS REAL))),
                        COALESCE(SUM(CASE WHEN max_pred_prob_pct >= 25.0 AND obs_fzfg_hit = 1 THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN max_pred_prob_pct >= 25.0 AND obs_fzfg_hit = 0 THEN 1 ELSE 0 END), 0)
                 FROM verification_fzfg_daily
                 WHERE target_date >= ?1 AND target_date < ?2 AND obs_checked = 1",
                params![cutoff_date, today_ct],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .unwrap_or((0, 0, None, 0, 0));
        let fz_pod = (fz_hits > 0).then(|| (fz_tp as f64 / fz_hits as f64) * 100.0);
        let fz_far = ((fz_tp + fz_fp) > 0).then(|| (fz_fp as f64 / (fz_tp + fz_fp) as f64) * 100.0);

        let now_ep = Utc::now().timestamp();
        let (arr_n, arr_cap, arr_mae_h): (i64, Option<f64>, Option<f64>) = conn
            .query_row(
                "SELECT COUNT(*),
                        AVG(CASE WHEN actual_onset_epoch IS NOT NULL AND actual_onset_epoch BETWEEN t10_epoch AND t90_epoch THEN 100.0 ELSE 0.0 END),
                        AVG(CASE WHEN actual_onset_epoch IS NOT NULL THEN ABS(actual_onset_epoch - t50_epoch) / 3600.0 ELSE NULL END)
                 FROM verification_arrival_windows
                 WHERE event_date >= ?1
                   AND (checked_final = 1 OR ?2 > (t90_epoch + 43200))",
                params![cutoff_date, now_ep],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap_or((0, None, None));

        let (qvp_n, qvp_hit_pct): (i64, Option<f64>) = conn
            .query_row(
                "SELECT COUNT(*), AVG(CAST(winter_obs_hit AS REAL) * 100.0)
                 FROM verification_qvp_changeovers
                 WHERE alert_hour_utc >= ?1 AND alert_epoch <= ?2",
                params![cutoff_iso, now_ep - 10800],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap_or((0, None));

        let uscrn_50 = crate::services::road_weather::current_uscrn_batesville_obs()
            .and_then(|u| u.soil_50cm_f)
            .and_then(|v| r1(Some(v)));

        Some(HazardDiagnosticVerificationSummary {
            uscrn_skin_verified_hours: skin_n.max(0) as usize,
            uscrn_skin_mae_f: (skin_n > 0).then(|| r2(skin_mae)).flatten(),
            uscrn_skin_bias_f: (skin_n > 0).then(|| r2(skin_bias)).flatten(),
            uscrn_latest_soil_50cm_f: uscrn_50,
            fzfg_verified_station_days: fz_n.max(0) as usize,
            fzfg_observed_events: fz_hits.max(0) as usize,
            fzfg_brier_score: (fz_n > 0).then(|| r3(fz_brier)).flatten(),
            fzfg_pod_pct: r1(fz_pod),
            fzfg_far_pct: r1(fz_far),
            arrival_windows_verified: arr_n.max(0) as usize,
            arrival_capture_80pct: (arr_n > 0).then(|| r1(arr_cap)).flatten(),
            arrival_t50_mae_hours: (arr_n > 0).then(|| r2(arr_mae_h)).flatten(),
            qvp_alerts_verified: qvp_n.max(0) as usize,
            qvp_changeover_hit_rate_pct: (qvp_n > 0).then(|| r1(qvp_hit_pct)).flatten(),
        })
    }

    fn query_ocv_audit_summary(
        conn: &Connection,
        cutoff_date: &str,
        window_days: u32,
    ) -> Option<OcvAuditSummary> {
        let (aud, rew, warn_ov, interv): (i64, i64, i64, i64) = conn
            .query_row(
                "SELECT COALESCE(SUM(briefings_audited), 0),
                        COALESCE(SUM(claim_rewrites), 0),
                        COALESCE(SUM(active_warning_overrides), 0),
                        COALESCE(SUM(CASE WHEN intervened_briefings > 0 THEN intervened_briefings ELSE MIN(briefings_audited, claim_rewrites + active_warning_overrides) END), 0)
                 FROM ocv_audit_daily
                 WHERE date_ct >= ?1",
                params![cutoff_date],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap_or((0, 0, 0, 0));
        let aud_u = aud.max(0) as u64;
        let rew_u = rew.max(0) as u64;
        let warn_u = warn_ov.max(0) as u64;
        let touched = (interv.max(0) as u64).min(aud_u);
        let clean_pct = if aud_u > 0 {
            (((aud_u - touched) as f64 / aud_u as f64) * 1000.0).round() / 10.0
        } else {
            100.0
        };
        Some(OcvAuditSummary {
            window_days,
            briefings_audited: aud_u,
            claim_rewrites: rew_u,
            active_warning_overrides: warn_u,
            clean_pass_rate_pct: clean_pct,
        })
    }

    fn query_spatial_verification_summary(
        conn: &Connection,
        cutoff: &str,
    ) -> Option<SpatialVerificationSummary> {
        let (verified_days, latest_date): (i64, Option<String>) = conn
            .query_row(
                "SELECT COUNT(DISTINCT target_date), MAX(target_date)
                 FROM verification_spatial_scores
                 WHERE target_date >= ?1",
                params![cutoff],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok()?;
        if verified_days <= 0 {
            return None;
        }
        let region_order = [
            "Full 128×128 Domain",
            "Statewide (AR)",
            "Ozark Plateaus",
            "Arkansas River Valley",
            "Ouachita Mountains",
            "West Gulf Coastal Plain",
            "Mississippi Alluvial Plain (Delta)",
            "Crowley's Ridge",
        ];
        let r2 = |v: Option<f64>| v.filter(|x| x.is_finite()).map(|x| (x * 100.0).round() / 100.0);
        let r3 = |v: Option<f64>| v.filter(|x| x.is_finite()).map(|x| (x * 1000.0).round() / 1000.0);
        let mut regions = Vec::new();
        let mut total_pixel_samples = 0usize;
        let mut sw_tmax = None;
        let mut sw_tmin = None;
        let mut sw_comb = None;
        let mut sw_qpe = None;
        let mut sw_fss10 = None;
        let mut sw_fss50 = None;
        let mut sw_nbm_comb = None;
        let mut sw_delta_comb = None;
        let mut sw_dm_p = None;

        for reg_name in region_order {
            if let Ok((sum_px, avg_px, hi_m, lo_m, hi_b, lo_b, qp_m, f10, f50, nbm_hi_m, nbm_lo_m, nbm_f10)) = conn.query_row(
                "SELECT SUM(pixel_count), AVG(pixel_count),
                        AVG(tmax_mae_f), AVG(tmin_mae_f),
                        AVG(tmax_bias_f), AVG(tmin_bias_f),
                        AVG(qpe_mae_in), AVG(fss_010_25km), AVG(fss_050_25km),
                        AVG(nbm_tmax_mae_f), AVG(nbm_tmin_mae_f), AVG(nbm_fss_010_25km)
                 FROM verification_spatial_scores
                 WHERE target_date >= ?1 AND region = ?2",
                params![cutoff, reg_name],
                |r| {
                    Ok((
                        r.get::<_, Option<i64>>(0)?,
                        r.get::<_, Option<f64>>(1)?,
                        r.get::<_, Option<f64>>(2)?,
                        r.get::<_, Option<f64>>(3)?,
                        r.get::<_, Option<f64>>(4)?,
                        r.get::<_, Option<f64>>(5)?,
                        r.get::<_, Option<f64>>(6)?,
                        r.get::<_, Option<f64>>(7)?,
                        r.get::<_, Option<f64>>(8)?,
                        r.get::<_, Option<f64>>(9)?,
                        r.get::<_, Option<f64>>(10)?,
                        r.get::<_, Option<f64>>(11)?,
                    ))
                },
            ) {
                let Some(spx) = sum_px.filter(|&n| n > 0) else {
                    continue;
                };
                let tmax_mae = r2(hi_m);
                let tmin_mae = r2(lo_m);
                let comb_raw = match (hi_m, lo_m) {
                    (Some(a), Some(b)) if a.is_finite() && b.is_finite() => Some(0.5 * (a + b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    _ => None,
                };
                let nbm_comb_raw = match (nbm_hi_m, nbm_lo_m) {
                    (Some(a), Some(b)) if a.is_finite() && b.is_finite() => Some(0.5 * (a + b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    _ => None,
                };
                let comb_mae = r2(comb_raw);
                let nbm_combined_mae_f = r2(nbm_comb_raw);
                let matched_delta_mae_f = match (comb_raw, nbm_comb_raw) {
                    (Some(h), Some(n)) => r2(Some(n - h)),
                    _ => None,
                };
                let mut dated_diffs: Vec<(String, f64)> = Vec::new();
                if let Ok(mut dstmt) = conn.prepare(
                    "SELECT target_date,
                            0.5 * (nbm_tmax_mae_f + nbm_tmin_mae_f) - 0.5 * (tmax_mae_f + tmin_mae_f)
                     FROM verification_spatial_scores
                     WHERE target_date >= ?1 AND region = ?2
                       AND tmax_mae_f IS NOT NULL AND tmin_mae_f IS NOT NULL
                       AND nbm_tmax_mae_f IS NOT NULL AND nbm_tmin_mae_f IS NOT NULL
                     ORDER BY target_date ASC",
                ) {
                    if let Ok(drows) = dstmt.query_map(params![cutoff, reg_name], |r| {
                        Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
                    }) {
                        for pair in drows.flatten() {
                            if pair.1.is_finite() {
                                dated_diffs.push(pair);
                            }
                        }
                    }
                }
                let spatial_dm_p_value = diebold_mariano_hac_dated_p_value(&dated_diffs).and_then(|p| r3(Some(p)));

                let score = SpatialRegionScore {
                    region: reg_name.to_string(),
                    pixel_count: avg_px.unwrap_or(0.0).round() as usize,
                    tmax_mae_f: tmax_mae,
                    tmin_mae_f: tmin_mae,
                    combined_mae_f: comb_mae,
                    tmax_bias_f: r2(hi_b),
                    tmin_bias_f: r2(lo_b),
                    qpe_mae_in: r3(qp_m),
                    fss_010_25km: r3(f10),
                    fss_050_25km: r3(f50),
                    nbm_combined_mae_f,
                    matched_delta_mae_f,
                    nbm_fss_010_25km: r3(nbm_f10),
                    spatial_dm_p_value,
                };
                if reg_name == "Full 128×128 Domain" {
                    total_pixel_samples = spx as usize;
                }
                if reg_name == "Statewide (AR)"
                    || (sw_comb.is_none() && reg_name == "Full 128×128 Domain")
                {
                    sw_tmax = score.tmax_mae_f;
                    sw_tmin = score.tmin_mae_f;
                    sw_comb = score.combined_mae_f;
                    sw_qpe = score.qpe_mae_in;
                    sw_fss10 = score.fss_010_25km;
                    sw_fss50 = score.fss_050_25km;
                    sw_nbm_comb = score.nbm_combined_mae_f;
                    sw_delta_comb = score.matched_delta_mae_f;
                    sw_dm_p = score.spatial_dm_p_value;
                }
                regions.push(score);
            }
        }
        if regions.is_empty() {
            return None;
        }
        if total_pixel_samples == 0 {
            total_pixel_samples = regions
                .iter()
                .filter(|r| r.region != "Statewide (AR)")
                .map(|r| r.pixel_count * (verified_days as usize))
                .sum();
        }
        Some(SpatialVerificationSummary {
            grid_resolution: "128×128 (16,384 pixels, ~4.4 km; NOAA URMA 2.5 km + MRMS 1 km QPE Pass2)".into(),
            verified_days: verified_days as usize,
            total_pixel_samples,
            latest_verified_date: latest_date,
            statewide_tmax_mae_f: sw_tmax,
            statewide_tmin_mae_f: sw_tmin,
            statewide_combined_mae_f: sw_comb,
            statewide_qpe_mae_in: sw_qpe,
            statewide_fss_010_25km: sw_fss10,
            statewide_fss_050_25km: sw_fss50,
            statewide_nbm_combined_mae_f: sw_nbm_comb,
            statewide_matched_delta_mae_f: sw_delta_comb,
            statewide_dm_p_value: sw_dm_p,
            regions,
        })
    }

    /// Computes Bayesian-shrunk rolling 30-day adaptive skill weights & diurnal station bias corrections
    /// directly from verified Arkansas ASOS errors. Safe (no-op / neutral 1.0 weights) when sample count < 5.
    pub fn compute_adaptive_calibration(
        &self,
        station_id: &str,
        window_days: i64,
    ) -> AdaptiveCalibration {
        let now_ts = Utc::now().timestamp();
        let cache_k = (station_id.to_string(), window_days);
        if let Ok(guard) = self.adaptive_cal_cache.lock() {
            if let Some((cached_at, cal)) = guard.get(&cache_k) {
                if now_ts - *cached_at <= 900 {
                    return cal.clone();
                }
            }
        }
        let cutoff = (Utc::now() - ChronoDuration::days(window_days))
            .format("%Y-%m-%d")
            .to_string();
        let Ok(conn) = self.conn.lock() else {
            return AdaptiveCalibration::default();
        };

        // 1. Statewide 30-day per-model High MAE, Low MAE, Combined MAE & Precip Brier skill multipliers
        // D-02 Matched-Sample Hygiene: compute each model's skill relative to the exact matched
        // (station_id, target_date, lead_days) intersection so sporadic models never jump ahead on easy days!
        let mut model_comb: HashMap<String, (f64, usize)> = HashMap::new();
        let mut model_hi: HashMap<String, (f64, usize)> = HashMap::new();
        let mut model_lo: HashMap<String, (f64, usize)> = HashMap::new();
        let mut model_brier: HashMap<String, (f64, usize)> = HashMap::new();

        if let Ok(mut stmt) = conn.prepare(
            "WITH obs_rows AS (
                SELECT CASE WHEN vf.provider = 'ecmwf_ifs025' THEN 'ecmwf_ifs' ELSE vf.provider END AS prov,
                       vf.station_id, vf.target_date, vf.lead_days,
                       ABS(vf.high_f - vo.actual_high_f) AS hi_err,
                       ABS(vf.low_f - vo.actual_low_f) AS lo_err,
                       (ABS(vf.high_f - vo.actual_high_f) + ABS(vf.low_f - vo.actual_low_f)) * 0.5 AS comb_err,
                       CASE WHEN vo.actual_precip_in IS NOT NULL AND vf.precip_prob_pct >= 0.0 AND vf.precip_prob_pct <= 100.0 THEN
                           ((vf.precip_prob_pct / 100.0) - (CASE WHEN vo.actual_precip_in >= 0.01 THEN 1.0 ELSE 0.0 END)) *
                           ((vf.precip_prob_pct / 100.0) - (CASE WHEN vo.actual_precip_in >= 0.01 THEN 1.0 ELSE 0.0 END))
                       ELSE NULL END AS brier_err
                FROM verification_forecasts vf
                INNER JOIN verification_observations vo
                  ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
                WHERE vf.target_date >= ?1
                  AND vf.lead_days BETWEEN 1 AND 3
                  AND vf.provider NOT IN ('heeler_ai', 'nws_official')
                  AND vf.provider NOT LIKE 'heeler_long_range%'
                  AND NOT (vf.provider = 'noaa_nbm_s3' AND vf.issued_at < '2026-12-30T13:30:00Z')
                  AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL
             ),
             key_consensus AS (
                SELECT station_id, target_date, lead_days,
                       AVG(hi_err) AS c_hi, AVG(lo_err) AS c_lo, AVG(comb_err) AS c_comb,
                       AVG(brier_err) AS c_brier, COUNT(DISTINCT prov) AS n_prov
                FROM obs_rows
                GROUP BY station_id, target_date, lead_days
                HAVING COUNT(DISTINCT prov) >= 2
             )
             SELECT o.prov,
                    AVG(o.hi_err / MAX(k.c_hi, 0.75)) * 2.5 AS rel_hi,
                    AVG(o.lo_err / MAX(k.c_lo, 0.75)) * 2.5 AS rel_lo,
                    AVG(o.comb_err / MAX(k.c_comb, 0.75)) * 2.5 AS rel_comb,
                    AVG(CASE WHEN o.brier_err IS NOT NULL AND k.c_brier IS NOT NULL
                             THEN (o.brier_err + 0.025) / (k.c_brier + 0.025) * 0.10 ELSE NULL END) AS rel_brier,
                    COUNT(*) AS n
             FROM obs_rows o
             INNER JOIN key_consensus k
               ON o.station_id = k.station_id AND o.target_date = k.target_date AND o.lead_days = k.lead_days
             GROUP BY o.prov",
        ) {
            if let Ok(rows) = stmt.query_map(params![cutoff], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, f64>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, Option<f64>>(4)?,
                    r.get::<_, i64>(5).map(|v| v.max(0) as usize)?,
                ))
            }) {
                for (prov, hi_m, lo_m, comb_m, brier_opt, n) in rows.flatten() {
                    if n >= 5 && hi_m.is_finite() && lo_m.is_finite() && comb_m.is_finite() {
                        model_hi.insert(prov.clone(), (hi_m.max(0.5), n));
                        model_lo.insert(prov.clone(), (lo_m.max(0.5), n));
                        model_comb.insert(prov.clone(), (comb_m.max(0.5), n));
                        if let Some(b) = brier_opt.filter(|v| v.is_finite()) {
                            model_brier.insert(prov, (b.max(0.025), n));
                        }
                    }
                }
            }
        }

        let build_mults = |scores: &HashMap<String, (f64, usize)>, exp: f64, lo_c: f64, hi_c: f64, exclude_from_avg: &[&str]| -> (HashMap<String, f64>, usize) {
            let mut out = HashMap::new();
            let mut max_n = 0usize;
            if !scores.is_empty() {
                let active_vals: Vec<f64> = scores
                    .iter()
                    .filter(|(k, _)| !exclude_from_avg.contains(&k.as_str()))
                    .map(|(_, (m, _))| *m)
                    .collect();
                let avg: f64 = if active_vals.len() >= 2 {
                    active_vals.iter().sum::<f64>() / active_vals.len() as f64
                } else {
                    scores.values().map(|(m, _)| *m).sum::<f64>() / scores.len() as f64
                };
                for (prov, (m, n)) in scores {
                    max_n = max_n.max(*n);
                    let shrink = (*n as f64) / (*n as f64 + 10.0);
                    let raw_ratio = (avg / m).powf(exp).clamp(lo_c, hi_c);
                    let damped = 1.0 + (raw_ratio - 1.0) * shrink;
                    out.insert(prov.clone(), damped.clamp(lo_c, hi_c));
                }
            }
            (out, max_n)
        };

        // Exclude zero-temp-prior Day 0-2 models (`ukmo_seamless`, `ncep_aigfs025`) from the temp `avg` baseline
        // so high-MAE non-temp models cannot inflate `avg` and falsely reward mediocre models over NBM!
        const TEMP_AVG_EXCL: &[&str] = &["ukmo_seamless", "ncep_aigfs025"];
        let (multipliers, n_comb) = build_mults(&model_comb, 1.4, 0.40, 1.75, TEMP_AVG_EXCL);
        let (high_multipliers, _) = build_mults(&model_hi, 1.4, 0.40, 1.75, TEMP_AVG_EXCL);
        let (low_multipliers, _) = build_mults(&model_lo, 1.4, 0.40, 1.75, TEMP_AVG_EXCL);
        let (precip_multipliers, _) = build_mults(&model_brier, 1.0, 0.55, 1.55, &[]);
        let mut total_samples = n_comb;

        // 1b. Hierarchical Empirical Bayes Per-Station + Statewide rolling per-model High & Low bias
        // (`forecast - actual`) across ALL 10 NWP/AI models + direct AWS S3 NBM v4.3.
        // Pools 14-day statewide prior with 30-day station-specific residual (`st_w = st_n / (st_n + 8)`)
        // so Ozark cold hollows (KFYV/KHRO) and urban stations (KLIT) get localized per-model debiasing!
        let regime_cutoff = (Utc::now() - ChronoDuration::days(window_days.min(14)))
            .format("%Y-%m-%d")
            .to_string();
        let mut sw_model_bias: HashMap<String, (Option<f64>, Option<f64>, usize)> = HashMap::new();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT CASE WHEN vf.provider = 'ecmwf_ifs025' THEN 'ecmwf_ifs' ELSE vf.provider END AS prov,
                    AVG(vf.high_f - vo.actual_high_f) AS hi_bias,
                    AVG(vf.low_f - vo.actual_low_f) AS lo_bias,
                    COUNT(*) AS n
             FROM verification_forecasts vf
             INNER JOIN verification_observations vo
               ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
             WHERE vf.target_date >= ?1
               AND vf.lead_days <= 3
               AND vf.provider IN (
                   'ncep_nbm_conus', 'noaa_nbm_s3', 'ecmwf_aifs_s3', 'gfs_hrrr', 'ncep_rrfs_conus', 'ecmwf_ifs',
                   'ecmwf_ifs025', 'ecmwf_aifs025_single', 'icon_seamless', 'dwd_icon_direct', 'gfs_seamless',
                   'ncep_aigfs025', 'ukmo_seamless', 'gem_seamless', 'eccc_direct'
               )
               AND NOT (vf.provider = 'noaa_nbm_s3' AND vf.issued_at < '2026-12-30T13:30:00Z')
               AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL
             GROUP BY prov",
        ) {
            if let Ok(rows) = stmt.query_map(params![regime_cutoff], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<f64>>(1)?,
                    r.get::<_, Option<f64>>(2)?,
                    r.get::<_, i64>(3).map(|v| v.max(0) as usize)?,
                ))
            }) {
                for (prov, hb_opt, lb_opt, n) in rows.flatten() {
                    if n >= 5 {
                        sw_model_bias.insert(prov, (hb_opt, lb_opt, n));
                    }
                }
            }
        }

        let mut st_model_bias: HashMap<String, (Option<f64>, Option<f64>, usize)> = HashMap::new();
        if !station_id.is_empty() {
            if let Ok(mut stmt) = conn.prepare(
                "SELECT CASE WHEN vf.provider = 'ecmwf_ifs025' THEN 'ecmwf_ifs' ELSE vf.provider END AS prov,
                        AVG(vf.high_f - vo.actual_high_f) AS hi_bias,
                        AVG(vf.low_f - vo.actual_low_f) AS lo_bias,
                        COUNT(*) AS n
                 FROM verification_forecasts vf
                 INNER JOIN verification_observations vo
                   ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
                 WHERE vf.target_date >= ?1
                   AND vf.station_id = ?2
                   AND vf.lead_days <= 3
                   AND vf.provider IN (
                       'ncep_nbm_conus', 'noaa_nbm_s3', 'ecmwf_aifs_s3', 'gfs_hrrr', 'ncep_rrfs_conus', 'ecmwf_ifs',
                       'ecmwf_ifs025', 'ecmwf_aifs025_single', 'icon_seamless', 'dwd_icon_direct', 'gfs_seamless',
                       'ncep_aigfs025', 'ukmo_seamless', 'gem_seamless', 'eccc_direct'
                   )
                   AND NOT (vf.provider = 'noaa_nbm_s3' AND vf.issued_at < '2026-12-30T13:30:00Z')
                   AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL
                 GROUP BY prov",
            ) {
                if let Ok(rows) = stmt.query_map(params![cutoff, station_id], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<f64>>(1)?,
                        r.get::<_, Option<f64>>(2)?,
                        r.get::<_, i64>(3).map(|v| v.max(0) as usize)?,
                    ))
                }) {
                    for (prov, hb_opt, lb_opt, n) in rows.flatten() {
                        if n >= 3 {
                            st_model_bias.insert(prov, (hb_opt, lb_opt, n));
                        }
                    }
                }
            }
        }

        let mut model_high_bias_f: HashMap<String, f64> = HashMap::new();
        let mut model_low_bias_f: HashMap<String, f64> = HashMap::new();
        let mut all_provs: std::collections::HashSet<String> = sw_model_bias.keys().cloned().collect();
        all_provs.extend(st_model_bias.keys().cloned());
        for prov in all_provs {
            let sw = sw_model_bias.get(&prov);
            let st = st_model_bias.get(&prov);
            let (hb_opt, lb_opt, eff_n) = match (sw, st) {
                (Some((swh, swl, swn)), Some((sth, stl, stn))) => {
                    let st_w = (*stn as f64) / (*stn as f64 + 8.0);
                    let hb = match (swh, sth) {
                        (Some(a), Some(b)) => Some(st_w * b + (1.0 - st_w) * a),
                        (Some(a), None) => Some(*a),
                        (None, Some(b)) => Some(*b),
                        (None, None) => None,
                    };
                    let lb = match (swl, stl) {
                        (Some(a), Some(b)) => Some(st_w * b + (1.0 - st_w) * a),
                        (Some(a), None) => Some(*a),
                        (None, Some(b)) => Some(*b),
                        (None, None) => None,
                    };
                    (hb, lb, (*swn).max(*stn))
                }
                (Some((swh, swl, swn)), None) => (*swh, *swl, *swn),
                (None, Some((sth, stl, stn))) => (*sth, *stl, *stn),
                (None, None) => (None, None, 0),
            };
            if eff_n >= 5 {
                let shrink = (eff_n as f64) / (eff_n as f64 + 8.0);
                if let Some(hb) = hb_opt.filter(|v| v.is_finite()) {
                    model_high_bias_f.insert(prov.clone(), (hb * shrink * 0.85).clamp(-6.0, 6.0));
                }
                if let Some(lb) = lb_opt.filter(|v| v.is_finite()) {
                    model_low_bias_f.insert(prov, (lb * shrink * 0.85).clamp(-6.0, 6.0));
                }
            }
        }

        // 2. Exogenous (feedback-loop-free) diurnal High & Low bias measured across ALL 8 core
        // Arkansas NWP/AI models matching ensemble.rs prior weights, split by Clear/Dry vs Cloudy/Wet sky regime.
        // IMPORTANT: Condition strictly on FORECASTED diurnal range & precip (known pre-event),
        // NEVER on observed actual_high - actual_low (which causes target-conditioned selection bias!).
        let query_raw_bias = |since: &str, stn: Option<&str>, regime: u8| -> Option<(f64, f64, usize)> {
            let regime_clause = match regime {
                1 => " AND (vf.precip_in < 0.0 OR vf.precip_in < 0.05) AND vf.precip_prob_pct >= 0.0 AND vf.precip_prob_pct < 35.0",
                2 => " AND (vf.precip_in >= 0.05 OR vf.precip_prob_pct >= 35.0)",
                _ => "",
            };
            let stn_clause = if stn.is_some() { " AND vf.station_id = ?2" } else { "" };
            let sql = format!(
                "SELECT
                    SUM((vf.high_f - vo.actual_high_f) * CASE vf.provider
                        WHEN 'ncep_nbm_conus' THEN 2.40
                        WHEN 'gfs_hrrr' THEN 1.55
                        WHEN 'ncep_rrfs_conus' THEN 1.45
                        WHEN 'ecmwf_ifs' THEN 1.35
                        WHEN 'ecmwf_ifs025' THEN 1.25
                        WHEN 'ecmwf_aifs025_single' THEN 1.15
                        WHEN 'icon_seamless' THEN 0.90
                        WHEN 'gem_seamless' THEN 0.65
                        WHEN 'gfs_seamless' THEN 0.65
                        ELSE 0.0 END) /
                    NULLIF(SUM(CASE vf.provider
                        WHEN 'ncep_nbm_conus' THEN 2.40
                        WHEN 'gfs_hrrr' THEN 1.55
                        WHEN 'ncep_rrfs_conus' THEN 1.45
                        WHEN 'ecmwf_ifs' THEN 1.35
                        WHEN 'ecmwf_ifs025' THEN 1.25
                        WHEN 'ecmwf_aifs025_single' THEN 1.15
                        WHEN 'icon_seamless' THEN 0.90
                        WHEN 'gem_seamless' THEN 0.65
                        WHEN 'gfs_seamless' THEN 0.65
                        ELSE 0.0 END), 0.0),
                    SUM((vf.low_f - vo.actual_low_f) * CASE vf.provider
                        WHEN 'ncep_nbm_conus' THEN 3.10
                        WHEN 'gfs_hrrr' THEN 1.65
                        WHEN 'ncep_rrfs_conus' THEN 1.45
                        WHEN 'ecmwf_aifs025_single' THEN 1.20
                        WHEN 'ecmwf_ifs' THEN 1.15
                        WHEN 'ecmwf_ifs025' THEN 1.10
                        WHEN 'gem_seamless' THEN 0.95
                        WHEN 'icon_seamless' THEN 0.70
                        WHEN 'gfs_seamless' THEN 0.35
                        ELSE 0.0 END) /
                    NULLIF(SUM(CASE vf.provider
                        WHEN 'ncep_nbm_conus' THEN 3.10
                        WHEN 'gfs_hrrr' THEN 1.65
                        WHEN 'ncep_rrfs_conus' THEN 1.45
                        WHEN 'ecmwf_aifs025_single' THEN 1.20
                        WHEN 'ecmwf_ifs' THEN 1.15
                        WHEN 'ecmwf_ifs025' THEN 1.10
                        WHEN 'gem_seamless' THEN 0.95
                        WHEN 'icon_seamless' THEN 0.70
                        WHEN 'gfs_seamless' THEN 0.35
                        ELSE 0.0 END), 0.0),
                    COUNT(DISTINCT vf.station_id || '|' || vf.target_date || '|' || vf.lead_days)
                 FROM verification_forecasts vf
                 INNER JOIN verification_observations vo
                   ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
                 WHERE vf.target_date >= ?1
                   AND vf.lead_days BETWEEN 1 AND 3
                   {stn_clause}
                   AND vf.provider IN (
                       'ncep_nbm_conus', 'gfs_hrrr', 'ncep_rrfs_conus', 'ecmwf_ifs', 'ecmwf_ifs025',
                       'ecmwf_aifs025_single', 'icon_seamless', 'gfs_seamless', 'gem_seamless'
                   )
                   AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL
                   {regime_clause}"
            );
            let mut stmt = conn.prepare(&sql).ok()?;
            let res = if let Some(s) = stn {
                stmt.query_row(params![since, s], |r| {
                    Ok((
                        r.get::<_, Option<f64>>(0)?,
                        r.get::<_, Option<f64>>(1)?,
                        r.get::<_, i64>(2).map(|v| v.max(0) as usize)?,
                    ))
                })
            } else {
                stmt.query_row(params![since], |r| {
                    Ok((
                        r.get::<_, Option<f64>>(0)?,
                        r.get::<_, Option<f64>>(1)?,
                        r.get::<_, i64>(2).map(|v| v.max(0) as usize)?,
                    ))
                })
            };
            match res {
                Ok((Some(hb), Some(lb), n)) if n > 0 => Some((hb, lb, n)),
                _ => None,
            }
        };

        let pool_regime = |regime: u8| -> (f64, f64, usize) {
            let sw = query_raw_bias(&regime_cutoff, None, regime);
            let st = query_raw_bias(&cutoff, Some(station_id), regime);
            let (hb, lb, eff_n) = match (sw, st) {
                (Some((sw_h, sw_l, sw_n)), Some((st_h, st_l, st_n))) => {
                    let st_w = (st_n as f64) / (st_n as f64 + 12.0);
                    (
                        st_w * st_h + (1.0 - st_w) * sw_h,
                        st_w * st_l + (1.0 - st_w) * sw_l,
                        sw_n.max(st_n),
                    )
                }
                (Some((sw_h, sw_l, sw_n)), None) => (sw_h, sw_l, sw_n),
                (None, Some((st_h, st_l, st_n))) => (st_h, st_l, st_n),
                (None, None) => (0.0, 0.0, 0),
            };
            if eff_n >= 5 {
                let shrink = (eff_n as f64) / (eff_n as f64 + 10.0);
                (
                    (hb * shrink * 0.85).clamp(-4.0, 4.0),
                    (lb * shrink * 0.85).clamp(-4.0, 4.0),
                    eff_n,
                )
            } else {
                (0.0, 0.0, eff_n)
            }
        };

        let (high_bias_corr, low_bias_corr, eff_all) = pool_regime(0);
        total_samples = total_samples.max(eff_all);

        let (clr_h, clr_l, eff_clr) = pool_regime(1);
        let (clear_high_bias_corr_f, clear_low_bias_corr_f) = if eff_clr >= 5 {
            (clr_h, clr_l)
        } else {
            (high_bias_corr, low_bias_corr)
        };

        let (cld_h, cld_l, eff_cld) = pool_regime(2);
        // If we haven't seen 5+ cloudy/wet days yet in the recent window, gently damp to 35% of overall bias
        // so a dry sunny week's diurnal correction never overshoots an incoming overcast/rainy day!
        let (cloudy_high_bias_corr_f, cloudy_low_bias_corr_f) = if eff_cld >= 5 {
            (cld_h, cld_l)
        } else {
            (high_bias_corr * 0.35, low_bias_corr * 0.35)
        };

        // 3. Rolling 14-day hourly diurnal block temperature & wind-speed self-calibration
        let mut hourly_temp_bias_by_block = [0.0_f64; 4];
        let mut hourly_wind_bias_mph = 0.0_f64;
        let hr_cutoff = format!("{}T00:00", regime_cutoff);
        // Heavily damp hourly self-calibration (`0.30` max ±1.5°F) so post-calibrated logs never oscillate!
        if let Ok(mut stmt) = conn.prepare(
            "SELECT CAST(local_hour_ct / 6 AS INTEGER) AS blk,
                    AVG(pred_temp_f - actual_temp_f),
                    COUNT(*)
             FROM verification_hourly
             WHERE target_hour_ct >= ?1
               AND actual_temp_f IS NOT NULL
             GROUP BY blk",
        ) {
            if let Ok(rows) = stmt.query_map(params![hr_cutoff], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, Option<f64>>(1)?,
                    r.get::<_, i64>(2).map(|v| v.max(0) as usize)?,
                ))
            }) {
                for (blk, bias_opt, n) in rows.flatten() {
                    if (0..4).contains(&blk) && n >= 8 {
                        if let Some(b) = bias_opt {
                            let shrink = (n as f64) / (n as f64 + 16.0);
                            hourly_temp_bias_by_block[blk as usize] = (b * shrink * 0.42).clamp(-1.8, 1.8);
                        }
                    }
                }
            }
        }
        if let Ok(mut stmt) = conn.prepare(
            "SELECT AVG(pred_wind_mph - actual_wind_mph), COUNT(*)
             FROM verification_hourly
             WHERE target_hour_ct >= ?1
               AND pred_wind_mph IS NOT NULL AND actual_wind_mph IS NOT NULL",
        ) {
            if let Ok((Some(wb), n)) = stmt.query_row(params![hr_cutoff], |r| {
                Ok((r.get::<_, Option<f64>>(0)?, r.get::<_, i64>(1).map(|v| v.max(0) as usize)?))
            }) {
                if n >= 12 {
                    let shrink = (n as f64) / (n as f64 + 20.0);
                    hourly_wind_bias_mph = (wb * shrink * 0.60).clamp(-4.0, 4.0);
                }
            }
        }

        // 4. Causal open-loop trailing 30-day CORP Isotonic PAV recalibration for `heeler_ai` PoP
        //    Strictly queries pre-PAV `vf.raw_pop_pct` (`IS NOT NULL` -> excludes legacy pre-v9 rows and
        //    eliminates closed-loop feedback oscillation!) and `vf.target_date < today_ct` (zero leakage).
        let today_ct_str = (Utc::now()
            + ChronoDuration::hours(crate::services::solar::us_central_offset_hours_utc(Utc::now()) as i64))
            .format("%Y-%m-%d")
            .to_string();
        let mut pop_pairs: Vec<(f64, f64)> = Vec::new();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT vf.raw_pop_pct / 100.0,
                    CASE WHEN vo.actual_precip_in >= 0.01 THEN 1.0 ELSE 0.0 END
             FROM verification_forecasts vf
             INNER JOIN verification_observations vo
               ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
             WHERE vf.target_date >= ?1
               AND vf.target_date < ?2
               AND vf.provider = 'heeler_ai'
               AND vf.lead_days BETWEEN 1 AND 3
               AND vf.raw_pop_pct BETWEEN 0.0 AND 100.0
               AND vo.actual_precip_in IS NOT NULL",
        ) {
            if let Ok(rows) = stmt.query_map(params![cutoff, today_ct_str], |r| {
                Ok((r.get::<_, f64>(0)?, r.get::<_, f64>(1)?))
            }) {
                for pair in rows.flatten() {
                    pop_pairs.push(pair);
                }
            }
        }
        let pop_isotonic_knots_21 = fit_corp_pav_knots_21(&pop_pairs);

        let out = AdaptiveCalibration {
            model_multipliers: multipliers,
            high_model_multipliers: high_multipliers,
            low_model_multipliers: low_multipliers,
            precip_model_multipliers: precip_multipliers,
            model_high_bias_f,
            model_low_bias_f,
            high_bias_corr_f: high_bias_corr,
            low_bias_corr_f: low_bias_corr,
            clear_high_bias_corr_f,
            clear_low_bias_corr_f,
            cloudy_high_bias_corr_f,
            cloudy_low_bias_corr_f,
            hourly_temp_bias_by_block,
            hourly_wind_bias_mph,
            pop_isotonic_knots_21,
            sample_count: total_samples,
        };
        if let Ok(mut guard) = self.adaptive_cal_cache.lock() {
            if guard.len() > 128 {
                guard.clear();
            }
            guard.insert(cache_k, (now_ts, out.clone()));
        }
        out
    }

    /// Computes TRUE closed-loop rolling empirical 80% interval coverage for online Adaptive Conformal
    /// Inference (ACI — Gibbs & Candès 2021, NeurIPS) strictly from verified Day 1–2 `heeler_ai` rows
    /// that have persisted issued `[high_min_f, high_max_f]` / `[low_min_f, low_max_f]` interval bounds!
    /// Never evaluates fixed scalar thresholds that fight Seasonal Mondrian CQR-r!
    /// Returns `(high_cov_80, low_cov_80)` in `[0.0, 1.0]` when >= 15 interval-logged verified samples exist.
    pub fn compute_rolling_aci_coverage(&self, window_days: i64) -> (Option<f64>, Option<f64>) {
        let cutoff = (Utc::now() - ChronoDuration::days(window_days))
            .format("%Y-%m-%d")
            .to_string();
        let Ok(conn) = self.conn.lock() else {
            return (None, None);
        };
        if let Ok(mut stmt) = conn.prepare_cached(
            "SELECT
                AVG(CASE WHEN vo.actual_high_f >= vf.high_min_f AND vo.actual_high_f <= vf.high_max_f THEN 1.0 ELSE 0.0 END),
                AVG(CASE WHEN vo.actual_low_f >= vf.low_min_f AND vo.actual_low_f <= vf.low_max_f THEN 1.0 ELSE 0.0 END),
                COUNT(*)
             FROM verification_forecasts vf
             INNER JOIN verification_observations vo
               ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
             WHERE vf.provider = 'heeler_ai'
               AND vf.lead_days BETWEEN 1 AND 2
               AND vf.target_date >= ?1
               AND vf.high_min_f IS NOT NULL AND vf.high_max_f IS NOT NULL
               AND vf.low_min_f IS NOT NULL AND vf.low_max_f IS NOT NULL
               AND vo.actual_high_f IS NOT NULL
               AND vo.actual_low_f IS NOT NULL",
        ) {
            if let Ok((hi_c, lo_c, n)) = stmt.query_row(params![cutoff], |r| {
                Ok((
                    r.get::<_, Option<f64>>(0)?,
                    r.get::<_, Option<f64>>(1)?,
                    r.get::<_, i64>(2).map(|v| v.max(0) as usize)?,
                ))
            }) {
                if n >= 15 {
                    return (hi_c, lo_c);
                }
            }
        }
        (None, None)
    }

    /// Logs a pre-arrival hourly temperature & wind forecast for one of our tracked Arkansas ASOS hubs.
    /// Uses INSERT OR IGNORE so the original pre-hour forecast stays locked once written (zero leakage).
    pub fn upsert_hourly_verification_forecast(
        &self,
        station_id: &str,
        target_hour_ct: &str,
        local_hour_ct: u32,
        pred_temp_f: f64,
        pred_wind_mph: Option<f64>,
    ) {
        if let Ok(conn) = self.conn.lock() {
            let now_iso = Utc::now().to_rfc3339();
            let _ = conn.execute(
                "INSERT OR IGNORE INTO verification_hourly
                 (station_id, target_hour_ct, local_hour_ct, pred_temp_f, pred_wind_mph, issued_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    station_id,
                    target_hour_ct,
                    local_hour_ct as i64,
                    pred_temp_f,
                    pred_wind_mph,
                    now_iso
                ],
            );
        }
    }

    /// Records live FAA ASOS observed temperature & wind against any matching pre-logged hourly forecast
    /// and prunes hourly rows older than 30 days to keep SQLite compact.
    pub fn record_hourly_verification_obs(
        &self,
        station_id: &str,
        target_hour_ct: &str,
        actual_temp_f: f64,
        actual_wind_mph: Option<f64>,
    ) -> bool {
        let Ok(conn) = self.conn.lock() else {
            return false;
        };
        let changed = conn
            .execute(
                "UPDATE verification_hourly
                 SET actual_temp_f = ?1,
                     actual_wind_mph = COALESCE(?2, actual_wind_mph)
                 WHERE station_id = ?3
                   AND target_hour_ct = ?4
                   AND actual_temp_f IS NULL",
                params![actual_temp_f, actual_wind_mph, station_id, target_hour_ct],
            )
            .unwrap_or(0);
        if changed > 0 {
            let cutoff = format!(
                "{}T00:00",
                (Utc::now() - ChronoDuration::days(90)).format("%Y-%m-%d")
            );
            let _ = conn.execute(
                "DELETE FROM verification_hourly WHERE target_hour_ct < ?1",
                params![cutoff],
            );
            drop(conn);
            if let Ok(mut cal_map) = self.adaptive_cal_cache.lock() {
                cal_map.clear();
            }
        }
        changed > 0
    }

    /// Logs Day 1 Severe probabilities & Day 1 QPF for a tracked Arkansas hub.
    /// Locks pre-storm predictions (`INSERT OR IGNORE`) while allowing QPF or Severe fields
    /// to fill in if one arrived first before the storm window closes.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_storm_verification_forecast(
        &self,
        target_date: &str,
        location_id: &str,
        station_id: &str,
        pred_severe_prob_pct: u8,
        pred_tornado_prob_pct: u8,
        pred_wind_prob_pct: u8,
        pred_hail_prob_pct: u8,
        pred_qpf_in: Option<f64>,
    ) {
        if let Ok(conn) = self.conn.lock() {
            let now_iso = Utc::now().to_rfc3339();
            let qpf_val = pred_qpf_in
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(-1.0);
            let _ = conn.execute(
                "INSERT INTO verification_storm_events
                 (target_date, location_id, station_id, pred_severe_prob_pct,
                  pred_tornado_prob_pct, pred_wind_prob_pct, pred_hail_prob_pct,
                  pred_qpf_in, issued_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, MAX(0.0, ?8), ?9)
                 ON CONFLICT(target_date, location_id) DO UPDATE SET
                   pred_severe_prob_pct = CASE
                     WHEN verified_at IS NULL AND excluded.pred_severe_prob_pct > pred_severe_prob_pct
                     THEN excluded.pred_severe_prob_pct ELSE pred_severe_prob_pct END,
                   pred_tornado_prob_pct = CASE
                     WHEN verified_at IS NULL AND excluded.pred_tornado_prob_pct > pred_tornado_prob_pct
                     THEN excluded.pred_tornado_prob_pct ELSE pred_tornado_prob_pct END,
                   pred_wind_prob_pct = CASE
                     WHEN verified_at IS NULL AND excluded.pred_wind_prob_pct > pred_wind_prob_pct
                     THEN excluded.pred_wind_prob_pct ELSE pred_wind_prob_pct END,
                   pred_hail_prob_pct = CASE
                     WHEN verified_at IS NULL AND excluded.pred_hail_prob_pct > pred_hail_prob_pct
                     THEN excluded.pred_hail_prob_pct ELSE pred_hail_prob_pct END,
                   pred_qpf_in = CASE
                     WHEN verified_at IS NULL AND ?8 >= 0.0 THEN MAX(pred_qpf_in, ?8) ELSE pred_qpf_in END",
                params![
                    target_date,
                    location_id,
                    station_id,
                    pred_severe_prob_pct as i64,
                    pred_tornado_prob_pct as i64,
                    pred_wind_prob_pct as i64,
                    pred_hail_prob_pct as i64,
                    qpf_val,
                    now_iso
                ],
            );
        }
    }

    /// Records verified NOAA SPC 25-mile storm report counts + MRMS/ASOS 24h rainfall (QPE) for a hub-day.
    #[allow(clippy::too_many_arguments)]
    pub fn record_storm_verification_obs(
        &self,
        target_date: &str,
        location_id: &str,
        station_id: &str,
        actual_spc_reports: usize,
        actual_tornado_reports: usize,
        actual_wind_reports: usize,
        actual_hail_reports: usize,
        actual_qpe_in: Option<f64>,
        qpe_source: &str,
    ) -> bool {
        let Ok(conn) = self.conn.lock() else {
            return false;
        };
        let safe_qpe = actual_qpe_in.filter(|v| v.is_finite() && *v >= 0.0);
        let now_iso = Utc::now().to_rfc3339();
        let updated = conn
            .execute(
                "UPDATE verification_storm_events
                 SET actual_spc_reports = ?1,
                     actual_tornado_reports = ?2,
                     actual_wind_reports = ?3,
                     actual_hail_reports = ?4,
                     actual_qpe_in = ?5,
                     qpe_source = ?6,
                     verified_at = ?7
                 WHERE target_date = ?8 AND location_id = ?9",
                params![
                    actual_spc_reports as i64,
                    actual_tornado_reports as i64,
                    actual_wind_reports as i64,
                    actual_hail_reports as i64,
                    safe_qpe,
                    qpe_source,
                    now_iso,
                    target_date,
                    location_id
                ],
            )
            .unwrap_or(0);
        if updated == 0 {
            // Also seed observed ground truth when a calm day wasn't pre-logged yet? No — only score pre-logged forecasts!
            let _ = station_id;
            return false;
        }
        true
    }

    /// Atomically updates daily peak NSSL MRMS 1 km hail (`MESH_Max_60min` in inches) and
    /// 0–2 km mesocyclone rotation (`AzShear` in s⁻¹) for a tracked hub-day so rural Arkansas
    /// hail/rotation events verify accurately even without human SPC Local Storm Reports.
    pub fn record_mrms_severe_peak(
        &self,
        target_date: &str,
        location_id: &str,
        mesh_in: f64,
        azshear: f64,
    ) {
        if !mesh_in.is_finite() || !azshear.is_finite() {
            return;
        }
        if mesh_in < 0.25 && azshear < 0.004 {
            return;
        }
        if let Ok(conn) = self.conn.lock() {
            let _ = conn.execute(
                "UPDATE verification_storm_events
                 SET mrms_max_mesh_in = MAX(COALESCE(mrms_max_mesh_in, 0.0), ?1),
                     mrms_max_azshear = MAX(COALESCE(mrms_max_azshear, 0.0), ?2)
                 WHERE target_date = ?3 AND location_id = ?4",
                params![mesh_in.max(0.0), azshear.max(0.0), target_date, location_id],
            );
        }
    }

    pub fn get_observed_precip_in(&self, station_id: &str, obs_date: &str) -> Option<f64> {
        let Ok(conn) = self.conn.lock() else {
            return None;
        };
        conn.query_row(
            "SELECT actual_precip_in FROM verification_observations WHERE station_id = ?1 AND obs_date = ?2",
            params![station_id, obs_date],
            |r| r.get::<_, Option<f64>>(0),
        )
        .ok()
        .flatten()
    }

    /// Computes rolling 60-day Severe Storm & Rainfall QPF verification scorecard + safe auto-calibration factors.
    pub fn compute_storm_verification_scorecard(
        &self,
        window_days: i64,
    ) -> StormVerificationScorecard {
        let cutoff = (Utc::now() - ChronoDuration::days(window_days))
            .format("%Y-%m-%d")
            .to_string();
        let mut out = StormVerificationScorecard {
            window_days: window_days as u32,
            logged_hub_days: 0,
            verified_hub_days: 0,
            pending_hub_days: 0,
            total_spc_reports_25mi: 0,
            severe_brier_score: None,
            severe_hit_rate_pct: None,
            severe_false_alarm_pct: None,
            qpf_mae_in: None,
            qpf_bias_in: None,
            calibration_active: false,
            severe_prob_scale: 1.0,
            qpf_scale: 1.0,
            qpe_source: "NOAA MRMS 1km Multi-Sensor QPE + AR ASOS".to_string(),
            recent_days: Vec::new(),
        };
        let Ok(conn) = self.conn.lock() else {
            return out;
        };

        out.logged_hub_days = conn
            .query_row(
                "SELECT COUNT(*) FROM verification_storm_events WHERE target_date >= ?1",
                params![cutoff],
                |r| r.get::<_, i64>(0).map(|v| v.max(0) as usize),
            )
            .unwrap_or(0);

        let mut brier_sum = 0.0_f64;
        let mut pred_sev_sum = 0.0_f64;
        let mut obs_sev_sum = 0.0_f64;
        let mut qpf_abs_sum = 0.0_f64;
        let mut qpf_bias_sum = 0.0_f64;
        let mut qpf_pred_wet_sum = 0.0_f64;
        let mut qpf_obs_wet_sum = 0.0_f64;
        let mut hits = 0usize;
        let mut misses = 0usize;
        let mut false_alarms = 0usize;
        let mut n_verified = 0usize;
        let mut n_qpe_verified = 0usize;

        if let Ok(mut stmt) = conn.prepare(
            "SELECT pred_severe_prob_pct, pred_qpf_in, actual_spc_reports, actual_qpe_in,
                    COALESCE(mrms_max_mesh_in, 0.0), COALESCE(mrms_max_azshear, 0.0)
             FROM verification_storm_events
             WHERE target_date >= ?1 AND verified_at IS NOT NULL",
        ) {
            if let Ok(rows) = stmt.query_map(params![cutoff], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, Option<i64>>(2)?,
                    r.get::<_, Option<f64>>(3)?,
                    r.get::<_, f64>(4)?,
                    r.get::<_, f64>(5)?,
                ))
            }) {
                for (p_sev, p_qpf, rpts_opt, a_qpe_opt, mrms_mesh, mrms_az) in rows.flatten() {
                    n_verified += 1;
                    let rpts_u = rpts_opt.unwrap_or(0).max(0) as usize;
                    out.total_spc_reports_25mi += rpts_u;
                    // Rural Arkansas radar ground truth: MRMS MESH >= 1.0" severe hail OR convective-gated
                    // 0-2 km AzShear >= 0.014 s^-1 with MESH >= 0.60" (eliminates clear-air radar clutter FPs!).
                    let mrms_severe_verified =
                        mrms_mesh >= 1.0 || (mrms_az >= 0.014 && mrms_mesh >= 0.60);
                    let event_occurred = rpts_u > 0 || mrms_severe_verified;
                    let p_prob = (p_sev.clamp(0, 100) as f64) / 100.0;
                    let obs_sev = if event_occurred { 1.0 } else { 0.0 };
                    brier_sum += (p_prob - obs_sev) * (p_prob - obs_sev);
                    pred_sev_sum += p_prob;
                    obs_sev_sum += obs_sev;

                    let fcst_sev = p_sev >= 15;
                    match (fcst_sev, event_occurred) {
                        (true, true) => hits += 1,
                        (false, true) => misses += 1,
                        (true, false) => false_alarms += 1,
                        (false, false) => {}
                    }

                    if let Some(a_qpe) = a_qpe_opt.filter(|v| v.is_finite() && *v >= 0.0) {
                        if p_qpf.is_finite() {
                            n_qpe_verified += 1;
                            qpf_abs_sum += (p_qpf - a_qpe).abs();
                            qpf_bias_sum += p_qpf - a_qpe;
                            if p_qpf >= 0.05 || a_qpe >= 0.05 {
                                qpf_pred_wet_sum += p_qpf;
                                qpf_obs_wet_sum += a_qpe;
                            }
                        }
                    }
                }
            }
        }

        out.verified_hub_days = n_verified;
        out.pending_hub_days = out.logged_hub_days.saturating_sub(n_verified);
        if n_verified > 0 {
            let nf = n_verified as f64;
            out.severe_brier_score = Some(((brier_sum / nf) * 1000.0).round() / 1000.0);
            if n_qpe_verified > 0 {
                let nqf = n_qpe_verified as f64;
                out.qpf_mae_in = Some(((qpf_abs_sum / nqf) * 100.0).round() / 100.0);
                out.qpf_bias_in = Some(((qpf_bias_sum / nqf) * 100.0).round() / 100.0);
            }
            if hits + misses > 0 {
                out.severe_hit_rate_pct =
                    Some(((hits as f64 / (hits + misses) as f64) * 1000.0).round() / 10.0);
            }
            if hits + false_alarms > 0 {
                out.severe_false_alarm_pct = Some(
                    ((false_alarms as f64 / (hits + false_alarms) as f64) * 1000.0).round() / 10.0,
                );
            }
            // Safe, heavily damped auto-calibration once 40+ verified Arkansas hub-days exist
            if n_verified >= 40 {
                out.calibration_active = true;
                if pred_sev_sum >= 1.5 && obs_sev_sum >= 1.0 {
                    let raw_s = (obs_sev_sum / pred_sev_sum).clamp(0.85, 1.15);
                    out.severe_prob_scale = ((1.0 + (raw_s - 1.0) * 0.5) * 100.0).round() / 100.0;
                }
                if qpf_pred_wet_sum >= 2.0 && qpf_obs_wet_sum >= 0.5 {
                    let raw_q = (qpf_obs_wet_sum / qpf_pred_wet_sum).clamp(0.80, 1.20);
                    out.qpf_scale = ((1.0 + (raw_q - 1.0) * 0.5) * 100.0).round() / 100.0;
                }
            }
        }

        if let Ok(mut stmt) = conn.prepare(
            "SELECT target_date,
                    COUNT(*),
                    MAX(pred_severe_prob_pct),
                    SUM(COALESCE(actual_spc_reports, 0)),
                    AVG(pred_qpf_in),
                    COALESCE(AVG(actual_qpe_in), 0.0),
                    MAX(COALESCE(qpe_source, 'ASOS'))
             FROM verification_storm_events
             WHERE target_date >= ?1 AND verified_at IS NOT NULL
             GROUP BY target_date
             ORDER BY target_date DESC
             LIMIT 14",
        ) {
            if let Ok(rows) = stmt.query_map(params![cutoff], |r| {
                Ok(StormVerificationDayRow {
                    date: r.get(0)?,
                    hubs_verified: r.get::<_, i64>(1).map(|v| v.max(0) as usize)?,
                    max_pred_severe_pct: r.get::<_, i64>(2)?.clamp(0, 100) as u8,
                    spc_reports_25mi: r.get::<_, i64>(3).map(|v| v.max(0) as usize)?,
                    mean_pred_qpf_in: ((r.get::<_, f64>(4)? * 100.0).round()) / 100.0,
                    mean_actual_qpe_in: ((r.get::<_, f64>(5)? * 100.0).round()) / 100.0,
                    qpe_source: r.get(6)?,
                })
            }) {
                out.recent_days = rows.flatten().collect();
            }
        }

        out
    }

    pub fn count_recent_feedback_by_client(&self, client_key: &str, window_secs: i64) -> usize {
        let Ok(conn) = self.conn.lock() else {
            return 0;
        };
        let cutoff = Utc::now().timestamp() - window_secs;
        conn.query_row(
            "SELECT COUNT(*) FROM feedback_submissions WHERE client_key = ?1 AND created_ts >= ?2",
            params![client_key, cutoff],
            |r| r.get::<_, i64>(0).map(|v| v.max(0) as usize),
        )
        .unwrap_or(0)
    }

    pub fn insert_feedback(
        &self,
        category: &str,
        name: &str,
        contact: &str,
        location: &str,
        message: &str,
        client_key: &str,
        client_app: &str,
    ) -> Result<(i64, String)> {
        let now = Utc::now();
        let created_at = now.to_rfc3339();
        let created_ts = now.timestamp();
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow::anyhow!("cache mutex poisoned"))?;
        conn.execute(
            "INSERT INTO feedback_submissions (created_at, created_ts, category, name, contact, location, message, client_key, client_app)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                created_at,
                created_ts,
                category,
                name,
                contact,
                location,
                message,
                client_key,
                client_app
            ],
        )?;
        Ok((conn.last_insert_rowid(), created_at))
    }

    pub fn list_recent_feedback(&self, limit: usize) -> Vec<serde_json::Value> {
        let Ok(conn) = self.conn.lock() else {
            return Vec::new();
        };
        let Ok(mut stmt) = conn.prepare(
            "SELECT id, created_at, category, name, contact, location, message, client_app
             FROM feedback_submissions
             ORDER BY id DESC
             LIMIT ?1",
        ) else {
            return Vec::new();
        };
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                Ok(serde_json::json!({
                    "id": r.get::<_, i64>(0)?,
                    "created_at": r.get::<_, String>(1)?,
                    "category": r.get::<_, String>(2)?,
                    "name": r.get::<_, String>(3)?,
                    "contact": r.get::<_, String>(4)?,
                    "location": r.get::<_, String>(5)?,
                    "message": r.get::<_, String>(6)?,
                    "client_app": r.get::<_, String>(7)?
                }))
            })
            .ok();
        rows.map(|it| it.flatten().collect()).unwrap_or_default()
    }

    pub fn upsert_push_subscription(&self, sub: &PushSubscriptionRecord) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow::anyhow!("cache mutex poisoned"))?;
        conn.execute(
            "INSERT INTO push_subscriptions (endpoint, p256dh, auth, county, location_name, alert_scope, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)
             ON CONFLICT(endpoint) DO UPDATE SET
                p256dh = excluded.p256dh,
                auth = excluded.auth,
                county = excluded.county,
                location_name = excluded.location_name,
                alert_scope = excluded.alert_scope,
                updated_at = excluded.updated_at",
            params![
                sub.endpoint,
                sub.p256dh,
                sub.auth,
                sub.county,
                sub.location_name,
                sub.alert_scope,
                now
            ],
        )?;
        Ok(())
    }

    pub fn delete_push_subscription(&self, endpoint: &str) -> bool {
        let Ok(conn) = self.conn.lock() else {
            return false;
        };
        let _ = conn.execute("DELETE FROM push_sent_log WHERE endpoint = ?1", params![endpoint]);
        conn.execute("DELETE FROM push_subscriptions WHERE endpoint = ?1", params![endpoint])
            .map(|n| n > 0)
            .unwrap_or(false)
    }

    pub fn get_push_subscription(&self, endpoint: &str) -> Option<PushSubscriptionRecord> {
        let conn = self.conn.lock().ok()?;
        conn.query_row(
            "SELECT endpoint, p256dh, auth, county, location_name, alert_scope FROM push_subscriptions WHERE endpoint = ?1",
            params![endpoint],
            |r| {
                Ok(PushSubscriptionRecord {
                    endpoint: r.get(0)?,
                    p256dh: r.get(1)?,
                    auth: r.get(2)?,
                    county: r.get(3)?,
                    location_name: r.get(4)?,
                    alert_scope: r.get(5)?,
                })
            },
        )
        .ok()
    }

    pub fn list_push_subscriptions(&self) -> Vec<PushSubscriptionRecord> {
        let Ok(conn) = self.conn.lock() else {
            return Vec::new();
        };
        let Ok(mut stmt) = conn.prepare(
            "SELECT endpoint, p256dh, auth, county, location_name, alert_scope FROM push_subscriptions",
        ) else {
            return Vec::new();
        };
        let rows = stmt
            .query_map([], |r| {
                Ok(PushSubscriptionRecord {
                    endpoint: r.get(0)?,
                    p256dh: r.get(1)?,
                    auth: r.get(2)?,
                    county: r.get(3)?,
                    location_name: r.get(4)?,
                    alert_scope: r.get(5)?,
                })
            })
            .ok();
        rows.map(|it| it.flatten().collect()).unwrap_or_default()
    }

    pub fn push_subscription_count(&self) -> usize {
        let Ok(conn) = self.conn.lock() else {
            return 0;
        };
        conn.query_row("SELECT COUNT(*) FROM push_subscriptions", [], |r| r.get::<_, i64>(0).map(|v| v.max(0) as usize))
            .unwrap_or(0)
    }

    pub fn was_push_alert_sent(&self, alert_id: &str, endpoint: &str) -> bool {
        let Ok(conn) = self.conn.lock() else {
            return false;
        };
        conn.query_row(
            "SELECT 1 FROM push_sent_log WHERE alert_id = ?1 AND endpoint = ?2",
            params![alert_id, endpoint],
            |_| Ok(true),
        )
        .unwrap_or(false)
    }

    pub fn mark_push_alert_sent(&self, alert_id: &str, endpoint: &str) {
        if let Ok(conn) = self.conn.lock() {
            let now = Utc::now().timestamp();
            let _ = conn.execute(
                "INSERT OR IGNORE INTO push_sent_log (alert_id, endpoint, sent_ts) VALUES (?1, ?2, ?3)",
                params![alert_id, endpoint, now],
            );
        }
    }

    pub fn get_traffic_daily(&self, date: &str) -> Option<TrafficDailyRecord> {
        let conn = self.conn.lock().ok()?;
        let mut stmt = conn
            .prepare_cached(
                "SELECT date, unique_sessions, peak_active, peak_at, pings,
                        desktop_web, mobile_web, pwa, desktop_app
                 FROM traffic_daily WHERE date = ?1",
            )
            .ok()?;
        stmt.query_row(params![date], |r| {
            Ok(TrafficDailyRecord {
                date: r.get(0)?,
                unique_sessions: r.get::<_, i64>(1)?.max(0) as usize,
                peak_active: r.get::<_, i64>(2)?.max(0) as usize,
                peak_at: r.get(3)?,
                pings: r.get::<_, i64>(4)?.max(0) as u64,
                desktop_web: r.get::<_, i64>(5)?.max(0) as usize,
                mobile_web: r.get::<_, i64>(6)?.max(0) as usize,
                pwa: r.get::<_, i64>(7)?.max(0) as usize,
                desktop_app: r.get::<_, i64>(8)?.max(0) as usize,
            })
        })
        .ok()
    }

    pub fn upsert_traffic_daily(&self, rec: &TrafficDailyRecord) {
        if let Ok(conn) = self.conn.lock() {
            let _ = conn.execute(
                "INSERT INTO traffic_daily
                    (date, unique_sessions, peak_active, peak_at, pings, desktop_web, mobile_web, pwa, desktop_app)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(date) DO UPDATE SET
                    unique_sessions = excluded.unique_sessions,
                    peak_active = excluded.peak_active,
                    peak_at = excluded.peak_at,
                    pings = excluded.pings,
                    desktop_web = excluded.desktop_web,
                    mobile_web = excluded.mobile_web,
                    pwa = excluded.pwa,
                    desktop_app = excluded.desktop_app",
                params![
                    rec.date,
                    rec.unique_sessions as i64,
                    rec.peak_active as i64,
                    rec.peak_at,
                    rec.pings as i64,
                    rec.desktop_web as i64,
                    rec.mobile_web as i64,
                    rec.pwa as i64,
                    rec.desktop_app as i64,
                ],
            );
            // Keep last 30 days of anonymous daily totals only
            let _ = conn.execute(
                "DELETE FROM traffic_daily WHERE date NOT IN (
                    SELECT date FROM traffic_daily ORDER BY date DESC LIMIT 30
                )",
                [],
            );
        }
    }

    pub fn list_recent_traffic_days(&self, limit: usize) -> Vec<TrafficDailyRecord> {
        let Ok(conn) = self.conn.lock() else {
            return Vec::new();
        };
        let Ok(mut stmt) = conn.prepare_cached(
            "SELECT date, unique_sessions, peak_active, peak_at, pings,
                    desktop_web, mobile_web, pwa, desktop_app
             FROM traffic_daily
             ORDER BY date DESC
             LIMIT ?1",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params![limit.min(30) as i64], |r| {
            Ok(TrafficDailyRecord {
                date: r.get(0)?,
                unique_sessions: r.get::<_, i64>(1)?.max(0) as usize,
                peak_active: r.get::<_, i64>(2)?.max(0) as usize,
                peak_at: r.get(3)?,
                pings: r.get::<_, i64>(4)?.max(0) as u64,
                desktop_web: r.get::<_, i64>(5)?.max(0) as usize,
                mobile_web: r.get::<_, i64>(6)?.max(0) as usize,
                pwa: r.get::<_, i64>(7)?.max(0) as usize,
                desktop_app: r.get::<_, i64>(8)?.max(0) as usize,
            })
        }) else {
            return Vec::new();
        };
        rows.flatten().collect()
    }

    /// Returns the most recent verification timestamp persisted in SQLite (`verification_observations`
    /// or `verification_forecasts`) so `/api/verification` hydrates `last_verification_run` immediately
    /// after server restart instead of returning `null` for up to 6 hours.
    pub fn latest_verification_timestamp(&self) -> Option<String> {
        let conn = self.conn.lock().ok()?;
        let obs_ts: Option<String> = conn
            .query_row(
                "SELECT MAX(recorded_at) FROM verification_observations",
                [],
                |r| r.get(0),
            )
            .ok()
            .flatten();
        let fcst_ts: Option<String> = conn
            .query_row(
                "SELECT MAX(issued_at) FROM verification_forecasts",
                [],
                |r| r.get(0),
            )
            .ok()
            .flatten();
        match (obs_ts, fcst_ts) {
            (Some(a), Some(b)) => Some(if a >= b { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
}

/// Standard normal PDF & Abramowitz-Stegun (7.1.26) CDF (max error < 7.5e-8)
fn normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.3989422804014327;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

fn normal_cdf(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.5;
    }
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    0.5 * (1.0 + sign * y)
}

/// Strictly proper Continuous Ranked Probability Score (CRPS) for N(mu, sigma^2) or deterministic (sigma <= 0 -> MAE).
pub fn gaussian_or_det_crps(mu: f64, sigma: f64, obs: f64) -> f64 {
    if !mu.is_finite() || !obs.is_finite() {
        return 0.0;
    }
    if !sigma.is_finite() || sigma <= 1e-6 {
        return (mu - obs).abs();
    }
    const INV_SQRT_PI: f64 = 0.5641895835477563;
    let z = (obs - mu) / sigma;
    (sigma * (z * (2.0 * normal_cdf(z) - 1.0) + 2.0 * normal_pdf(z) - INV_SQRT_PI)).max(0.0)
}

/// Strictly proper Threshold-Weighted CRPS (Gneiting & Ranjan 2011; Allen, Ginsbourger & Ziegel 2023)
/// via monotone chaining function `v(x)` evaluated over a 19-point exact normal quantile ensemble.
/// For deterministic forecasts (`sigma <= 0`), reduces identically to `|v(mu) - v(obs)|` (zero Forecaster's Dilemma!).
fn twcrps_with_chaining<F: Fn(f64) -> f64>(mu: f64, sigma: f64, obs: f64, v: F) -> f64 {
    if !mu.is_finite() || !obs.is_finite() {
        return 0.0;
    }
    let vy = v(obs);
    if !sigma.is_finite() || sigma <= 1e-6 {
        return (v(mu) - vy).abs();
    }
    // 19 symmetric normal quantiles (p = 0.05..0.95 step 0.05) -> O(M) exact ensemble CRPS of transformed v(X)
    const Z19: [f64; 19] = [
        -1.6448536, -1.2815516, -1.0364334, -0.8416212, -0.6744898, -0.5244005, -0.3853205,
        -0.2533471, -0.1256613, 0.0, 0.1256613, 0.2533471, 0.3853205, 0.5244005, 0.6744898,
        0.8416212, 1.0364334, 1.2815516, 1.6448536,
    ];
    let mut xs = [0.0_f64; 19];
    let mut term1 = 0.0_f64;
    for (i, &z) in Z19.iter().enumerate() {
        let vx = v(mu + sigma * z);
        xs[i] = vx;
        term1 += (vx - vy).abs();
    }
    let m = 19.0_f64;
    // Since v is monotone and Z19 is sorted, xs is sorted: sum_{i<j} (xs[j]-xs[i]) = sum_i (2*i - m + 1) * xs[i]
    let mut spread = 0.0_f64;
    for (i, &vx) in xs.iter().enumerate() {
        spread += (2.0 * (i as f64) - m + 1.0) * vx;
    }
    let crps = (term1 / m) - (spread / (m * m));
    crps.max(0.0)
}

pub fn twcrps_upper_threshold(mu: f64, sigma: f64, obs: f64, thresh: f64) -> f64 {
    twcrps_with_chaining(mu, sigma, obs, |x| x.max(thresh))
}

pub fn twcrps_lower_threshold(mu: f64, sigma: f64, obs: f64, thresh: f64) -> f64 {
    twcrps_with_chaining(mu, sigma, obs, |x| x.min(thresh))
}

/// Two-sided Student-t tail probability via regularized incomplete beta `I_x(df/2, 1/2)`
/// (exact to ~1e-10 via Lentz continued fraction; prevents anti-conservative N(0,1) p-values on small n).
fn student_t_two_sided_p(abs_t: f64, df: f64) -> f64 {
    if !abs_t.is_finite() || !df.is_finite() || df <= 0.0 {
        return 1.0;
    }
    if abs_t <= 0.0 {
        return 1.0;
    }
    let x = df / (df + abs_t * abs_t);
    let a = 0.5 * df;
    let b = 0.5;
    fn ln_gamma(z: f64) -> f64 {
        const COEFFS: [f64; 9] = [
            0.99999999999980993,
            676.5203681218851,
            -1259.1392167224028,
            771.32342877765313,
            -176.61502916214059,
            12.507343278686905,
            -0.13857109526572012,
            9.9843695780195716e-6,
            1.5056327351493116e-7,
        ];
        let z = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
    }
    fn betacf(a: f64, b: f64, x: f64) -> f64 {
        const MAX_IT: usize = 200;
        const EPS: f64 = 3e-12;
        const FPMIN: f64 = 1e-30;
        let qab = a + b;
        let qap = a + 1.0;
        let qam = a - 1.0;
        let mut c = 1.0;
        let mut d = 1.0 - qab * x / qap;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        d = 1.0 / d;
        let mut h = d;
        for m in 1..=MAX_IT {
            let mf = m as f64;
            let m2 = 2.0 * mf;
            let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if d.abs() < FPMIN { d = FPMIN; }
            c = 1.0 + aa / c;
            if c.abs() < FPMIN { c = FPMIN; }
            d = 1.0 / d;
            h *= d * c;
            let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa2 * d;
            if d.abs() < FPMIN { d = FPMIN; }
            c = 1.0 + aa2 / c;
            if c.abs() < FPMIN { c = FPMIN; }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < EPS {
                break;
            }
        }
        h
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    let ibeta = if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    };
    ibeta.clamp(0.0, 1.0)
}

/// Spatially-aggregated Diebold-Mariano / Harvey-Leybourne-Newbold (1997) / Hering-Genton (2011)
/// two-sided Student-t_{n-1} p-value with consecutive-calendar-day Newey-West lag-2 HAC variance.
pub fn diebold_mariano_hac_dated_p_value(dated_diffs: &[(String, f64)]) -> Option<f64> {
    let n = dated_diffs.len();
    if n < 8 || dated_diffs.iter().any(|(_, d)| !d.is_finite()) {
        return None;
    }
    let nf = n as f64;
    let mean = dated_diffs.iter().map(|(_, d)| *d).sum::<f64>() / nf;
    // Unbiased small-sample variance (`n - 1`) + Bartlett lag-1 (2/3) & lag-2 (1/3) ONLY across consecutive dates!
    let gamma0 = dated_diffs.iter().map(|(_, d)| (d - mean).powi(2)).sum::<f64>() / (nf - 1.0);
    let parsed_days: Vec<Option<chrono::NaiveDate>> = dated_diffs
        .iter()
        .map(|(ds, _)| chrono::NaiveDate::parse_from_str(ds, "%Y-%m-%d").ok())
        .collect();
    let mut g1_sum = 0.0_f64;
    let mut g2_sum = 0.0_f64;
    for i in 0..n {
        if i + 1 < n {
            let consec1 = match (parsed_days[i], parsed_days[i + 1]) {
                (Some(a), Some(b)) => (b - a).num_days() == 1,
                _ => true,
            };
            if consec1 {
                g1_sum += (dated_diffs[i].1 - mean) * (dated_diffs[i + 1].1 - mean);
            }
        }
        if i + 2 < n {
            let consec2 = match (parsed_days[i], parsed_days[i + 2]) {
                (Some(a), Some(b)) => (b - a).num_days() == 2,
                _ => true,
            };
            if consec2 {
                g2_sum += (dated_diffs[i].1 - mean) * (dated_diffs[i + 2].1 - mean);
            }
        }
    }
    let gamma1 = g1_sum / nf;
    let gamma2 = g2_sum / nf;
    let var_hac = (gamma0 + 2.0 * (2.0 / 3.0) * gamma1 + 2.0 * (1.0 / 3.0) * gamma2).max(gamma0 * 0.25);
    if !var_hac.is_finite() || var_hac <= 1e-12 {
        return None;
    }
    // Harvey-Leybourne-Newbold (1997) finite-sample modification (pooled h = 2)
    let hln_scale = ((nf + 1.0 - 4.0 + 2.0 / nf) / nf).max(0.25).sqrt();
    let dm_stat = hln_scale * mean / (var_hac / nf).sqrt();
    if !dm_stat.is_finite() {
        return None;
    }
    Some(student_t_two_sided_p(dm_stat.abs(), nf - 1.0))
}

/// Spatially-aggregated Diebold-Mariano / HLN two-sided p-value for consecutive daily differentials.
pub fn diebold_mariano_hac_p_value(daily_diffs: &[f64]) -> Option<f64> {
    let base = chrono::NaiveDate::from_ymd_opt(2026, 1, 1)?;
    let dated: Vec<(String, f64)> = daily_diffs
        .iter()
        .enumerate()
        .map(|(i, &d)| ((base + ChronoDuration::days(i as i64)).format("%Y-%m-%d").to_string(), d))
        .collect();
    diebold_mariano_hac_dated_p_value(&dated)
}

/// CORP Isotonic PAV Brier Score Decomposition (Dimitriadis et al. 2021, PNAS):
/// returns `(BSS_vs_climo, MCB_miscalibration, DSC_discrimination)`.
pub fn corp_brier_decomposition(pairs: &[(f64, f64)]) -> (Option<f64>, f64, f64) {
    let n = pairs.len();
    if n == 0 {
        return (None, 0.0, 0.0);
    }
    let mut sorted: Vec<(f64, f64)> = pairs.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let nf = n as f64;
    let y_bar = sorted.iter().map(|(_, y)| *y).sum::<f64>() / nf;
    let bs_raw = sorted.iter().map(|(p, y)| (p - y).powi(2)).sum::<f64>() / nf;
    let unc = y_bar * (1.0 - y_bar);

    // Pool Adjacent Violators (PAV) for monotone non-decreasing calibrated probability p_cal(p).
    // CRITICAL (Dimitriadis et al. 2021): pre-pool identical forecast probabilities `p` into a single
    // initial block before running adjacent-violator merges so tied integer PoP forecasts never split
    // by arbitrary SQLite row order!
    struct Block {
        sum_y: f64,
        count: usize,
        start: usize,
        end: usize,
    }
    let mut blocks: Vec<Block> = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        let cur_p = sorted[i].0;
        let mut j = i + 1;
        let mut sum_y = sorted[i].1;
        while j < n && (sorted[j].0 - cur_p).abs() <= 1e-12 {
            sum_y += sorted[j].1;
            j += 1;
        }
        blocks.push(Block {
            sum_y,
            count: j - i,
            start: i,
            end: j,
        });
        while blocks.len() >= 2 {
            let len = blocks.len();
            let prev_mean = blocks[len - 2].sum_y / blocks[len - 2].count as f64;
            let last_mean = blocks[len - 1].sum_y / blocks[len - 1].count as f64;
            if prev_mean > last_mean {
                let last = blocks.pop().unwrap();
                let prev = blocks.last_mut().unwrap();
                prev.sum_y += last.sum_y;
                prev.count += last.count;
                prev.end = last.end;
            } else {
                break;
            }
        }
        i = j;
    }
    let mut bs_cal = 0.0_f64;
    for b in &blocks {
        let p_c = b.sum_y / b.count as f64;
        for &(_, y) in &sorted[b.start..b.end] {
            bs_cal += (p_c - y).powi(2);
        }
    }
    bs_cal /= nf;
    let mcb = (bs_raw - bs_cal).max(0.0);
    let dsc = (unc - bs_cal).max(0.0);
    let bss = if unc > 1e-6 {
        Some((1.0 - bs_raw / unc).clamp(-5.0, 1.0))
    } else {
        None
    };
    (bss, mcb, dsc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_storage_and_rate_limit_work() {
        let store = CacheStore::open(":memory:").unwrap();
        assert_eq!(store.count_recent_feedback_by_client("ip-test", 900), 0);
        let (id, ts) = store
            .insert_feedback(
                "suggestion",
                "Alex",
                "alex@example.com",
                "Beebe, AR",
                "Love the dual radar full-screen monitor!",
                "ip-test",
                "web",
            )
            .unwrap();
        assert!(id >= 1);
        assert!(!ts.is_empty());
        assert_eq!(store.count_recent_feedback_by_client("ip-test", 900), 1);
        let list = store.list_recent_feedback(10);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0]["category"], "suggestion");
    }

    #[test]
    fn verification_scorecard_and_adaptive_calibration_work() {
        let store = CacheStore::open(":memory:").unwrap();
        let today = Utc::now().format("%Y-%m-%d").to_string();
        let hard_day = (Utc::now() - ChronoDuration::days(1)).format("%Y-%m-%d").to_string();
        // Day A (today): Heeler 1.0°F error vs HRRR (2.0°F) and NWS (4.0°F)
        store.upsert_verification_observation("KLIT", &today, Some(60.0), Some(40.0), Some(0.25));
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &today, 1, "heeler_ai", 61.0, 41.0, 80.0, 0.2);
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &today, 1, "gfs_hrrr", 62.0, 42.0, 70.0, 0.2);
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &today, 1, "nws_official", 64.0, 44.0, 50.0, 0.1);
        // Hard freeze day (yesterday, BEFORE HRRR existed): Heeler has 4.0°F error (raw avg 2.5°F > HRRR raw 2.0°F)
        store.upsert_verification_observation("KLIT", &hard_day, Some(40.0), Some(20.0), Some(0.0));
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &hard_day, 1, "heeler_ai", 44.0, 24.0, 0.0, 0.0);

        let card = store.compute_verification_scorecard(30, 10, None);
        assert_eq!(card.observed_station_days, 2);
        let heeler = card.providers.iter().find(|p| p.provider_id == "heeler_ai").unwrap();
        let hrrr = card.providers.iter().find(|p| p.provider_id == "gfs_hrrr").unwrap();
        let nws = card.providers.iter().find(|p| p.provider_id == "nws_official").unwrap();
        assert_eq!(heeler.high_mae_f, Some(2.5));
        assert_eq!(hrrr.high_mae_f, Some(2.0));
        assert_eq!(nws.high_mae_f, Some(4.0));
        assert_eq!(hrrr.matched_heeler_mae_f, Some(1.0));
        assert_eq!(hrrr.matched_provider_mae_f, Some(2.0));
        assert_eq!(hrrr.matched_delta_f, Some(1.0)); // Heeler beat HRRR by 1.0°F on their matched day!
        assert_eq!(nws.matched_delta_f, Some(3.0));
        assert_eq!(nws.within_3f_pct, Some(0.0));
        // Matched-pair sorting prevents newly added models from gaming raw MAE by skipping harder weather days
        assert_eq!(card.providers[0].provider_id, "heeler_ai");
        assert_eq!(card.providers[1].provider_id, "gfs_hrrr");
        assert_eq!(card.providers[2].provider_id, "nws_official");

        // Verify exogenous statewide-pooled adaptive bias & sharper skill multipliers
        for day_off in 1..=6i64 {
            let d = (Utc::now() - ChronoDuration::days(day_off)).format("%Y-%m-%d").to_string();
            store.upsert_verification_observation("KSRC", &d, Some(55.0), Some(30.0), Some(0.0));
            // Core model runs 3.5°F cold on highs and 3.0°F warm on lows
            store.upsert_verification_forecast("KSRC", "beebe-ar", &d, 1, "ncep_nbm_conus", 51.5, 33.0, 0.0, 0.0);
            // Weak model runs 6.5°F off
            store.upsert_verification_forecast("KSRC", "beebe-ar", &d, 1, "ukmo_seamless", 48.5, 36.5, 0.0, 0.0);
        }
        // Even a station without its own history inherits the statewide Arkansas diurnal bias cleanly
        let cal = store.compute_adaptive_calibration("KHRO", 30);
        assert!(cal.high_bias_corr_f < -0.7, "expected cold-high correction, got {}", cal.high_bias_corr_f);
        assert!(cal.low_bias_corr_f > 0.6, "expected warm-low correction, got {}", cal.low_bias_corr_f);
        // Cloudy/wet fallback should be gentler (~35%) than clear/dry when no rainy days logged yet
        let (clr_hi, _) = cal.daily_bias_for_sky(1.0);
        let (cld_hi, _) = cal.daily_bias_for_sky(0.0);
        assert!(clr_hi.abs() > cld_hi.abs() * 2.0, "expected clear bias ({clr_hi}) > cloudy ({cld_hi})");
        let nbm_m = cal.high_mult("ncep_nbm_conus");
        let ukmo_m = cal.low_mult("ukmo_seamless");
        assert!(nbm_m > 1.20 && ukmo_m < 0.90, "expected NBM boost ({nbm_m}) > UKMO ({ukmo_m})");

        // Verify hourly temp + wind self-calibration across diurnal blocks
        let hr_date = Utc::now().format("%Y-%m-%d").to_string();
        for h in 0..12u32 {
            let key = format!("{hr_date}T{:02}:00", 12 + (h % 6));
            let stn = format!("KST{h}");
            store.upsert_hourly_verification_forecast(&stn, &key, 14, 52.0, Some(12.0));
            assert!(store.record_hourly_verification_obs(&stn, &key, 55.0, Some(8.0)));
        }
        let cal2 = store.compute_adaptive_calibration("KHRO", 30);
        assert!(cal2.hourly_temp_bias_by_block[2] < -0.5, "expected afternoon cold bias, got {:?}", cal2.hourly_temp_bias_by_block);
        assert!(cal2.hourly_wind_bias_mph > 0.5, "expected high wind bias, got {}", cal2.hourly_wind_bias_mph);

        // Verify Storm & MRMS QPE verification table & scorecard (#6)
        store.upsert_storm_verification_forecast(&today, "little-rock-ar", "KLIT", 30, 5, 25, 15, Some(1.20));
        assert!(store.record_storm_verification_obs(&today, "little-rock-ar", "KLIT", 2, 0, 2, 0, Some(1.05), "NOAA MRMS 1km"));
        let sc = store.compute_storm_verification_scorecard(60);
        assert_eq!(sc.verified_hub_days, 1);
        assert_eq!(sc.total_spc_reports_25mi, 2);
        assert_eq!(sc.severe_hit_rate_pct, Some(100.0));
        assert_eq!(sc.qpf_mae_in, Some(0.15));
        assert!(
            store.latest_verification_timestamp().is_some(),
            "latest_verification_timestamp must hydrate non-None timestamp after saving obs/forecasts"
        );
    }

    #[test]
    fn l1_ram_cache_serves_hot_reads_respects_ttl_and_enforces_entry_cap() {
        let store = CacheStore::open(":memory:").unwrap();
        store.set("hot:test:1", &serde_json::json!({"ok": true, "v": 42}), 300);
        let hit: serde_json::Value = store.get_fresh("hot:test:1").expect("L1 fresh hit");
        assert_eq!(hit["v"], 42);
        // Expired entry must miss get_fresh even when resident in L1, while remaining available to get_stale
        store.set("hot:test:exp", &"stale_val".to_string(), -5);
        assert!(store.get_fresh::<String>("hot:test:exp").is_none());
        assert_eq!(store.get_stale::<String>("hot:test:exp").as_deref(), Some("stale_val"));
        // Bounded entry cap prevents unbounded RAM growth
        for i in 0..(L1_KV_MAX_ENTRIES + 40) {
            store.set(&format!("cap:key:{i}"), &i, 300);
        }
        let l1_len = store.l1_kv.read().unwrap().map.len();
        assert!(l1_len <= L1_KV_MAX_ENTRIES, "L1 must stay <= {L1_KV_MAX_ENTRIES}, got {l1_len}");
    }

    #[test]
    fn verification_locks_morning_lead_and_fixes_forecasters_dilemma() {
        let store = CacheStore::open(":memory:").unwrap();
        let today = Utc::now().format("%Y-%m-%d").to_string();
        let d2 = (Utc::now() - ChronoDuration::days(1)).format("%Y-%m-%d").to_string();

        // D-02: First logged morning Day-1 forecast must NEVER be overwritten by a later evening run!
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &today, 1, "heeler_ai", 72.0, 48.0, 10.0, 0.0);
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &today, 1, "heeler_ai", 60.0, 40.0, 90.0, 1.5);
        store.upsert_verification_observation("KLIT", &today, Some(72.0), Some(48.0), Some(0.0));

        // D-01: Constant-100% heavy-rain "cheater" model must NOT beat a calibrated model via Forecaster's Dilemma!
        store.upsert_verification_observation("KLIT", &d2, Some(70.0), Some(50.0), Some(0.80));
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &d2, 1, "heeler_ai", 70.0, 50.0, 80.0, 0.70);
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &today, 1, "gfs_seamless", 72.0, 48.0, 100.0, 2.0);
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &d2, 1, "gfs_seamless", 70.0, 50.0, 100.0, 2.0);

        let card = store.compute_verification_scorecard(30, 10, None);
        let heeler = card.providers.iter().find(|p| p.provider_id == "heeler_ai").unwrap();
        let gfs = card.providers.iter().find(|p| p.provider_id == "gfs_seamless").unwrap();
        // Because morning 72/48 was locked immutably, Heeler MAE on today+d2 is 0.0°F (not mutated to 60/40!)
        assert_eq!(heeler.high_mae_f, Some(0.0));
        // Over ALL days (dry today + wet d2), always-100% GFS gets heavily penalized on heavy_precip_brier vs calibrated Heeler!
        assert!(
            gfs.heavy_precip_brier.unwrap() > heeler.heavy_precip_brier.unwrap() + 0.20,
            "Forecaster's Dilemma check failed: gfs={:?} heeler={:?}",
            gfs.heavy_precip_brier,
            heeler.heavy_precip_brier
        );
        // Proper CRPS / twCRPS / CORP / DM sanity checks
        assert!((gaussian_or_det_crps(70.0, 0.0, 73.0) - 3.0).abs() < 1e-6);
        assert!(gaussian_or_det_crps(70.0, 2.0, 70.0) < 1.2);
        assert!((twcrps_upper_threshold(80.0, 0.0, 85.0, 92.0)).abs() < 1e-6);
        assert!((twcrps_upper_threshold(90.0, 0.0, 96.0, 92.0) - 4.0).abs() < 1e-6);
        assert!((twcrps_lower_threshold(30.0, 0.0, 24.0, 28.0) - 4.0).abs() < 1e-6);
        let dm_p = diebold_mariano_hac_p_value(&[1.2, 1.4, 1.1, 1.3, 1.5, 1.2, 1.0, 1.3]).unwrap();
        assert!(dm_p < 0.01, "expected significant DM p-value, got {dm_p}");
        // Regression: NaN or undersized (<8) DM series must return None (never Some(1.0)!)
        assert!(diebold_mariano_hac_p_value(&[1.0, f64::NAN, 1.2, 1.1, 1.3, 1.0, 1.2, 1.1]).is_none());
        assert!(diebold_mariano_hac_p_value(&[1.0, 1.2, 1.1, 1.3, 1.0]).is_none());
        let (bss, mcb, dsc) = corp_brier_decomposition(&[
            (0.05, 0.0), (0.10, 0.0), (0.15, 0.0), (0.20, 0.0), (0.10, 0.0),
            (0.85, 1.0), (0.90, 1.0), (0.80, 1.0), (0.95, 1.0), (0.88, 1.0),
        ]);
        assert!(bss.unwrap() > 0.85 && mcb < 0.05 && dsc > 0.20);
        // Tied constant p=0.50 with 5 zeros followed by 5 ones MUST yield mcb=0 and dsc=0 (exact PAV tie pooling)
        let (_, mcb_tie, dsc_tie) = corp_brier_decomposition(&[
            (0.50, 0.0), (0.50, 0.0), (0.50, 0.0), (0.50, 0.0), (0.50, 0.0),
            (0.50, 1.0), (0.50, 1.0), (0.50, 1.0), (0.50, 1.0), (0.50, 1.0),
        ]);
        assert!(mcb_tie < 1e-9 && dsc_tie < 1e-9, "Tied PAV failed: mcb={mcb_tie} dsc={dsc_tie}");
    }

    #[test]
    fn verification_scorecard_enforces_probabilistic_only_crps_and_unseen_split() {
        let store = CacheStore::open(":memory:").unwrap();
        let today = Utc::now().format("%Y-%m-%d").to_string();

        // Log observations on an unseen spatial-holdout airport (KROG) and an in-training airport (KLIT)
        store.upsert_verification_observation("KROG", &today, Some(50.0), Some(30.0), Some(0.0));
        store.upsert_verification_observation("KLIT", &today, Some(55.0), Some(35.0), Some(0.0));

        // Heeler and Direct S3 NBM log genuine [p10, p90] probabilistic bounds; HRRR logs point-only deterministic forecast
        store.upsert_verification_forecast("KROG", "rogers-ar", &today, 1, "heeler_ai", 51.0, 31.0, 10.0, 0.0);
        store.record_verification_intervals_and_meta(
            "KROG", &today, 1, "heeler_ai",
            Some(48.0), Some(54.0), Some(28.0), Some(34.0),
            None, None, None, None,
        );
        store.upsert_verification_forecast("KROG", "rogers-ar", &today, 1, "ncep_nbm_conus", 52.0, 32.0, 10.0, 0.0);
        store.upsert_verification_forecast("KROG", "rogers-ar", &today, 1, "noaa_nbm_s3", 51.5, 31.5, 10.0, 0.0);
        store.record_verification_intervals_and_meta(
            "KROG", &today, 1, "noaa_nbm_s3",
            Some(48.5), Some(54.5), Some(28.5), Some(34.5),
            None, None, None, None,
        );
        store.upsert_verification_forecast("KROG", "rogers-ar", &today, 1, "gfs_hrrr", 52.5, 32.5, 10.0, 0.0);

        // Insert a legacy pre-Dec-30 `noaa_nbm_s3` row on KLIT and verify it is excluded cleanly
        {
            let conn = store.conn.lock().unwrap();
            conn.execute(
                "INSERT INTO verification_forecasts (
                    station_id, location_id, target_date, lead_days, provider,
                    high_f, low_f, precip_prob_pct, precip_in, issued_at
                 ) VALUES ('KLIT', 'little-rock-ar', ?1, 1, 'noaa_nbm_s3', 75.0, 55.0, 0.0, 0.0, '2026-12-28T00:00:00Z')",
                params![today],
            )
            .unwrap();
        }

        let card = store.compute_verification_scorecard(30, 32, None);
        let heeler = card.providers.iter().find(|p| p.provider_id == "heeler_ai").unwrap();
        let nbm_s3 = card.providers.iter().find(|p| p.provider_id == "noaa_nbm_s3").unwrap();
        let hrrr = card.providers.iter().find(|p| p.provider_id == "gfs_hrrr").unwrap();

        // Both probabilistic providers get genuine CRPS; deterministic-only HRRR MUST be None (never deterministic MAE!)
        assert!(heeler.temp_crps_f.is_some(), "probabilistic Heeler must have CRPS");
        assert!(nbm_s3.temp_crps_f.is_some(), "probabilistic Direct S3 NBM must have CRPS");
        assert_eq!(hrrr.temp_crps_f, None, "deterministic-only model must not display MAE in CRPS column");
        // Legacy pre-Dec-30 `noaa_nbm_s3` row on KLIT must be filtered out (samples == 1, not 2)
        assert_eq!(nbm_s3.samples, 1);

        // Spatially held-out 7-airport metrics must isolate KROG cleanly
        assert_eq!(card.unseen_stations_count, Some(7));
        assert_eq!(card.unseen_matched_samples, Some(1));
        assert_eq!(card.unseen_heeler_mae_f, Some(1.0));
        assert_eq!(card.unseen_nbm_mae_f, Some(2.0));
    }
}
