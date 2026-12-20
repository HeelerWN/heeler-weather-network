use crate::models::{VerificationProviderStat, VerificationScorecard};
use crate::services::webpush::PushSubscriptionRecord;
use anyhow::Result;
use chrono::{Duration as ChronoDuration, Utc};
use rusqlite::{params, Connection};
use serde::{de::DeserializeOwned, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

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
    /// Per-model rolling 30-day skill weight multiplier (centered around 1.0, clamped 0.70..=1.30)
    pub model_multipliers: HashMap<String, f64>,
    /// Damped diurnal high-temperature bias correction (°F to subtract from raw ensemble)
    pub high_bias_corr_f: f64,
    /// Damped diurnal low-temperature bias correction (°F to subtract from raw ensemble)
    pub low_bias_corr_f: f64,
    /// Number of verified station-day samples informing this calibration
    #[allow(dead_code)]
    pub sample_count: usize,
}

pub struct CacheStore {
    conn: Mutex<Connection>,
}

impl CacheStore {
    pub fn open(db_path: &str) -> Result<Self> {
        if let Some(parent) = Path::new(db_path).parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA busy_timeout = 5000;
            PRAGMA synchronous = NORMAL;
            PRAGMA temp_store = MEMORY;
            PRAGMA cache_size = -4000;
            PRAGMA wal_autocheckpoint = 250;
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
            ",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn get_fresh<T: DeserializeOwned>(&self, key: &str) -> Option<T> {
        let now = Utc::now().timestamp();
        let conn = self.conn.lock().ok()?;
        let mut stmt = conn
            .prepare_cached("SELECT payload, updated_at, ttl_secs FROM kv_cache WHERE key = ?1")
            .ok()?;
        let row: Option<(String, i64, i64)> = stmt
            .query_row(params![key], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .ok();
        if let Some((payload, updated_at, ttl_secs)) = row {
            if now - updated_at <= ttl_secs {
                return serde_json::from_str(&payload).ok();
            }
        }
        None
    }

    pub fn get_stale<T: DeserializeOwned>(&self, key: &str) -> Option<T> {
        let conn = self.conn.lock().ok()?;
        let mut stmt = conn
            .prepare_cached("SELECT payload FROM kv_cache WHERE key = ?1")
            .ok()?;
        let payload: Option<String> = stmt.query_row(params![key], |r| r.get(0)).ok();
        payload.and_then(|p| serde_json::from_str(&p).ok())
    }

    /// Returns `(value, age_secs)` for an existing cache entry regardless of TTL,
    /// enabling bounded Stale-While-Revalidate (SWR) on `/api/home`.
    pub fn get_stale_with_age<T: DeserializeOwned>(&self, key: &str) -> Option<(T, i64)> {
        let conn = self.conn.lock().ok()?;
        let mut stmt = conn
            .prepare_cached("SELECT payload, updated_at FROM kv_cache WHERE key = ?1")
            .ok()?;
        let row: Option<(String, i64)> = stmt
            .query_row(params![key], |r| Ok((r.get(0)?, r.get(1)?)))
            .ok();
        let (payload, updated_at) = row?;
        let parsed = serde_json::from_str(&payload).ok()?;
        let age = (Utc::now().timestamp() - updated_at).max(0);
        Some((parsed, age))
    }

    /// Returns the most recently updated entry matching `prefix%` (e.g. `home:pt-35.20--91.95:primary:`)
    /// so daypart transitions (evening -> night -> morning) can still serve SWR instantaneously.
    pub fn get_latest_by_prefix_with_age<T: DeserializeOwned>(
        &self,
        prefix: &str,
    ) -> Option<(T, i64)> {
        let conn = self.conn.lock().ok()?;
        let like_pat = format!("{}%", prefix);
        let mut stmt = conn
            .prepare_cached(
                "SELECT payload, updated_at FROM kv_cache WHERE key LIKE ?1 ORDER BY updated_at DESC LIMIT 1",
            )
            .ok()?;
        let row: Option<(String, i64)> = stmt
            .query_row(params![like_pat], |r| Ok((r.get(0)?, r.get(1)?)))
            .ok();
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
    }

    /// Prunes entries expired more than 24 hours ago (retaining 24h stale fallback data
    /// in case an upstream agency goes offline overnight) and truncates the SQLite WAL.
    pub fn maintain(&self) -> usize {
        let now = Utc::now().timestamp();
        let grace_secs = 24 * 3600;
        let Ok(conn) = self.conn.lock() else {
            return 0;
        };
        let deleted = conn
            .execute(
                "DELETE FROM kv_cache WHERE (updated_at + ttl_secs + ?1) < ?2",
                params![grace_secs, now],
            )
            .unwrap_or(0);
        // Prune old push_sent_log rows (> 7 days) so 24/7 operation stays lean
        let _ = conn.execute(
            "DELETE FROM push_sent_log WHERE sent_ts < ?1",
            params![now - 7 * 86400],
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
        if let Ok(conn) = self.conn.lock() {
            if let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO verification_forecasts
                 (station_id, location_id, target_date, lead_days, provider, high_f, low_f, precip_prob_pct, precip_in, issued_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(station_id, target_date, lead_days, provider) DO UPDATE SET
                   high_f = excluded.high_f,
                   low_f = excluded.low_f,
                   precip_prob_pct = excluded.precip_prob_pct,
                   precip_in = excluded.precip_in,
                   issued_at = excluded.issued_at",
            ) {
                let _ = stmt.execute(params![
                    station_id,
                    location_id,
                    target_date,
                    lead_days,
                    provider,
                    high_f,
                    low_f,
                    precip_prob_pct,
                    precip_in,
                    Utc::now().to_rfc3339()
                ]);
            }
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

        let provider_order: [(&str, &str); 10] = [
            ("heeler_ai", "Heeler Weather Network"),
            ("nws_official", "National Weather Service (NWS)"),
            ("ecmwf_aifs025_single", "ECMWF AIFS (Euro AI)"),
            ("ncep_aigfs025", "NOAA AI-GFS"),
            ("ncep_nbm_conus", "NOAA NBM 2.5km"),
            ("ecmwf_ifs025", "ECMWF IFS (Euro)"),
            ("gfs_seamless", "NOAA GFS+HRRR"),
            ("ukmo_seamless", "UK Met Office 10km"),
            ("icon_seamless", "DWD ICON"),
            ("gem_seamless", "CMC RDPS+GEM"),
        ];

        let Ok(conn) = self.conn.lock() else {
            return VerificationScorecard {
                window_days: window_days as u32,
                stations_tracked,
                pending_forecasts: 0,
                observed_station_days: 0,
                adaptive_calibration_active: false,
                last_verification_run: last_run,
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
        }
        let mut stats: HashMap<String, Acc> = HashMap::new();

        if let Ok(mut stmt) = conn.prepare(
            "SELECT vf.provider, vf.high_f, vf.low_f, vf.precip_prob_pct,
                    vo.actual_high_f, vo.actual_low_f, vo.actual_precip_in
             FROM verification_forecasts vf
             INNER JOIN verification_observations vo
               ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
             WHERE vf.target_date >= ?1 AND vf.lead_days BETWEEN 1 AND 3",
        ) {
            if let Ok(rows) = stmt.query_map(params![cutoff], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, f64>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, Option<f64>>(4)?,
                    r.get::<_, Option<f64>>(5)?,
                    r.get::<_, Option<f64>>(6)?,
                ))
            }) {
                for row in rows.flatten() {
                    let (prov, f_hi, f_lo, f_pop, a_hi, a_lo, a_pcp) = row;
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
                    });
                    if let Some(oh) = a_hi {
                        let err = f_hi - oh;
                        entry.n_hi += 1;
                        entry.abs_hi += err.abs();
                        entry.bias_hi += err;
                        if err.abs() <= 3.0 {
                            entry.within3_hi += 1;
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
                    }
                    if let Some(op) = a_pcp {
                        let p = (f_pop / 100.0).clamp(0.0, 1.0);
                        let y = if op >= 0.01 { 1.0 } else { 0.0 };
                        entry.n_pcp += 1;
                        entry.brier_sum += (p - y).powi(2);
                    }
                }
            }
        }

        let round2 = |v: f64| (v * 100.0).round() / 100.0;
        let round1 = |v: f64| (v * 10.0).round() / 10.0;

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
                });
            }
        }

        // Sort verified providers by combined MAE ascending when data exists; keep Heeler/NWS top when pending
        if providers.iter().any(|p| p.combined_mae_f.is_some()) {
            providers.sort_by(|a, b| {
                a.combined_mae_f
                    .unwrap_or(99.0)
                    .partial_cmp(&b.combined_mae_f.unwrap_or(99.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        VerificationScorecard {
            window_days: window_days as u32,
            stations_tracked,
            pending_forecasts,
            observed_station_days,
            adaptive_calibration_active: total_verified_heeler >= 10,
            last_verification_run: last_run,
            providers,
        }
    }

    /// Computes Bayesian-shrunk rolling 30-day adaptive skill weights & diurnal station bias corrections
    /// directly from verified Arkansas ASOS errors. Safe (no-op / neutral 1.0 weights) when sample count < 5.
    pub fn compute_adaptive_calibration(
        &self,
        station_id: &str,
        window_days: i64,
    ) -> AdaptiveCalibration {
        let cutoff = (Utc::now() - ChronoDuration::days(window_days))
            .format("%Y-%m-%d")
            .to_string();
        let Ok(conn) = self.conn.lock() else {
            return AdaptiveCalibration::default();
        };

        // 1. Statewide 30-day model MAE for adaptive skill multipliers
        let mut model_maes: HashMap<String, (f64, usize)> = HashMap::new();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT vf.provider,
                    AVG(ABS(vf.high_f - vo.actual_high_f) + ABS(vf.low_f - vo.actual_low_f)) * 0.5 AS mae,
                    COUNT(*) AS n
             FROM verification_forecasts vf
             INNER JOIN verification_observations vo
               ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
             WHERE vf.target_date >= ?1
               AND vf.provider NOT IN ('heeler_ai', 'nws_official')
               AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL
             GROUP BY vf.provider",
        ) {
            if let Ok(rows) = stmt.query_map(params![cutoff], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, usize>(2)?,
                ))
            }) {
                for (prov, mae, n) in rows.flatten() {
                    if n >= 5 {
                        model_maes.insert(prov, (mae.max(0.5), n));
                    }
                }
            }
        }

        let mut multipliers = HashMap::new();
        let mut total_samples = 0usize;
        if !model_maes.is_empty() {
            let avg_mae: f64 =
                model_maes.values().map(|(m, _)| *m).sum::<f64>() / model_maes.len() as f64;
            for (prov, (mae, n)) in &model_maes {
                total_samples = total_samples.max(*n);
                let shrink = (*n as f64) / (*n as f64 + 10.0);
                // Lower MAE than peer mean -> sharper multiplier boost; lagging models -> real downweight
                let raw_ratio = (avg_mae / mae).powf(1.4).clamp(0.40, 1.75);
                let damped = 1.0 + (raw_ratio - 1.0) * shrink;
                multipliers.insert(prov.clone(), damped.clamp(0.40, 1.75));
            }
        }

        // 2. Exogenous (feedback-loop-free) diurnal High & Low bias measured against the raw core
        // Arkansas NWP/AI models (NOT against `heeler_ai` itself, preventing correction oscillation).
        // Pools recent 14-day statewide synoptic-regime bias with 30-day station microclimate bias
        // via Empirical Bayes shrinkage so Arkansas forecasts adapt within days to dry/sunny vs cloudy regimes.
        let regime_cutoff = (Utc::now() - ChronoDuration::days(window_days.min(14)))
            .format("%Y-%m-%d")
            .to_string();

        let query_raw_bias = |since: &str, stn: Option<&str>| -> Option<(f64, f64, usize)> {
            let sql = if stn.is_some() {
                "SELECT AVG(vf.high_f - vo.actual_high_f),
                        AVG(vf.low_f - vo.actual_low_f),
                        COUNT(DISTINCT vf.station_id || '|' || vf.target_date || '|' || vf.lead_days)
                 FROM verification_forecasts vf
                 INNER JOIN verification_observations vo
                   ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
                 WHERE vf.target_date >= ?1
                   AND vf.station_id = ?2
                   AND vf.provider IN ('ncep_nbm_conus', 'ecmwf_ifs025', 'ecmwf_aifs025_single', 'icon_seamless')
                   AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL"
            } else {
                "SELECT AVG(vf.high_f - vo.actual_high_f),
                        AVG(vf.low_f - vo.actual_low_f),
                        COUNT(DISTINCT vf.station_id || '|' || vf.target_date || '|' || vf.lead_days)
                 FROM verification_forecasts vf
                 INNER JOIN verification_observations vo
                   ON vf.station_id = vo.station_id AND vf.target_date = vo.obs_date
                 WHERE vf.target_date >= ?1
                   AND vf.provider IN ('ncep_nbm_conus', 'ecmwf_ifs025', 'ecmwf_aifs025_single', 'icon_seamless')
                   AND vo.actual_high_f IS NOT NULL AND vo.actual_low_f IS NOT NULL"
            };
            let mut stmt = conn.prepare(sql).ok()?;
            let res = if let Some(s) = stn {
                stmt.query_row(params![since, s], |r| {
                    Ok((
                        r.get::<_, Option<f64>>(0)?,
                        r.get::<_, Option<f64>>(1)?,
                        r.get::<_, usize>(2)?,
                    ))
                })
            } else {
                stmt.query_row(params![since], |r| {
                    Ok((
                        r.get::<_, Option<f64>>(0)?,
                        r.get::<_, Option<f64>>(1)?,
                        r.get::<_, usize>(2)?,
                    ))
                })
            };
            match res {
                Ok((Some(hb), Some(lb), n)) if n > 0 => Some((hb, lb, n)),
                _ => None,
            }
        };

        let sw = query_raw_bias(&regime_cutoff, None);
        let st = query_raw_bias(&cutoff, Some(station_id));

        let mut high_bias_corr = 0.0;
        let mut low_bias_corr = 0.0;
        let (pooled_hb, pooled_lb, eff_n) = match (sw, st) {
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
            let shrink = (eff_n as f64) / (eff_n as f64 + 12.0);
            high_bias_corr = (pooled_hb * shrink * 0.75).clamp(-3.5, 3.5);
            low_bias_corr = (pooled_lb * shrink * 0.75).clamp(-3.5, 3.5);
            total_samples = total_samples.max(eff_n);
        }

        AdaptiveCalibration {
            model_multipliers: multipliers,
            high_bias_corr_f: high_bias_corr,
            low_bias_corr_f: low_bias_corr,
            sample_count: total_samples,
        }
    }

    pub fn count_recent_feedback_by_client(&self, client_key: &str, window_secs: i64) -> usize {
        let Ok(conn) = self.conn.lock() else {
            return 0;
        };
        let cutoff = Utc::now().timestamp() - window_secs;
        conn.query_row(
            "SELECT COUNT(*) FROM feedback_submissions WHERE client_key = ?1 AND created_ts >= ?2",
            params![client_key, cutoff],
            |r| r.get::<_, usize>(0),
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
        conn.query_row("SELECT COUNT(*) FROM push_subscriptions", [], |r| r.get::<_, usize>(0))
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
        store.upsert_verification_observation("KLIT", &today, Some(60.0), Some(40.0), Some(0.25));
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &today, 1, "heeler_ai", 61.0, 41.0, 80.0, 0.2);
        store.upsert_verification_forecast("KLIT", "little-rock-ar", &today, 1, "nws_official", 64.0, 44.0, 50.0, 0.1);

        let card = store.compute_verification_scorecard(30, 10, None);
        assert_eq!(card.observed_station_days, 1);
        let heeler = card.providers.iter().find(|p| p.provider_id == "heeler_ai").unwrap();
        let nws = card.providers.iter().find(|p| p.provider_id == "nws_official").unwrap();
        assert_eq!(heeler.high_mae_f, Some(1.0));
        assert_eq!(nws.high_mae_f, Some(4.0));
        assert_eq!(heeler.within_3f_pct, Some(100.0));
        assert_eq!(nws.within_3f_pct, Some(0.0));
        // Heeler should rank above NWS when lower MAE
        assert_eq!(card.providers[0].provider_id, "heeler_ai");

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
        let nbm_m = cal.model_multipliers.get("ncep_nbm_conus").copied().unwrap_or(1.0);
        let ukmo_m = cal.model_multipliers.get("ukmo_seamless").copied().unwrap_or(1.0);
        assert!(nbm_m > 1.20 && ukmo_m < 0.90, "expected NBM boost ({nbm_m}) > UKMO ({ukmo_m})");
    }
}
