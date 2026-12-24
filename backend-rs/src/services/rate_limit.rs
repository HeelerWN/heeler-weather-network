use crate::cache::CacheStore;
use anyhow::{anyhow, Result};
use chrono::{DateTime, Utc};
use reqwest::{Response, StatusCode};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use tracing::warn;

static STORE: OnceLock<Arc<CacheStore>> = OnceLock::new();
static MEM_COOLDOWNS: OnceLock<Mutex<HashMap<String, i64>>> = OnceLock::new();

pub fn init_store(cache: Arc<CacheStore>) {
    let _ = STORE.set(cache);
}

fn mem_map() -> &'static Mutex<HashMap<String, i64>> {
    MEM_COOLDOWNS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn cache_key_for(provider: &str) -> String {
    if provider == "open_meteo" {
        "om_rate_limit_cooldown:v1".to_string()
    } else {
        format!("rate_limit_cooldown:v1:{}", provider)
    }
}

/// Parses an HTTP `Retry-After` header value (either delta-seconds like `"11612"`
/// or an RFC 2822 HTTP-date like `"Mon, 14 Dec 2026 23:00:00 GMT"`), clamped cleanly.
pub fn parse_retry_after_value(raw: Option<&str>, default_secs: i64, max_secs: i64) -> i64 {
    let safe_max = max_secs.max(1);
    let min_secs = default_secs.min(60).max(30).min(safe_max);
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return default_secs.clamp(min_secs, safe_max);
    };

    if let Ok(secs) = s.parse::<i64>() {
        return secs.clamp(min_secs, safe_max);
    }

    if let Ok(dt) = DateTime::parse_from_rfc2822(s) {
        let delta = dt.with_timezone(&Utc).timestamp() - Utc::now().timestamp();
        return delta.clamp(min_secs, safe_max);
    }

    default_secs.clamp(min_secs, safe_max)
}

/// Returns remaining cooldown seconds if this upstream provider recently returned HTTP 429.
/// Caches non-cooled status (`0`) in memory after cold-start lookup so steady-state checks perform zero SQLite I/O.
pub fn remaining_cooldown_secs(provider: &str) -> Option<i64> {
    let now = Utc::now().timestamp();

    if let Ok(guard) = mem_map().lock() {
        if let Some(&exp) = guard.get(provider) {
            return if exp > now { Some(exp - now) } else { None };
        }
    }

    let mut resolved_exp = 0_i64;
    if let Some(cache) = STORE.get() {
        let key = cache_key_for(provider);
        if let Some(exp) = cache.get_fresh::<i64>(&key) {
            if exp > now {
                resolved_exp = exp;
            }
        } else if cache.get_fresh::<bool>(&key).unwrap_or(false) {
            // Backwards compatibility with legacy boolean `om_rate_limit_cooldown:v1` entries
            resolved_exp = now + 60;
        }
    }

    if let Ok(mut guard) = mem_map().lock() {
        // Use max() so a cold reader cannot clobber a concurrent trip_cooldown with 0!
        guard
            .entry(provider.to_string())
            .and_modify(|existing| *existing = (*existing).max(resolved_exp))
            .or_insert(resolved_exp);
        let eff_exp = guard.get(provider).copied().unwrap_or(resolved_exp);
        return if eff_exp > now { Some(eff_exp - now) } else { None };
    }
    if resolved_exp > now {
        Some(resolved_exp - now)
    } else {
        None
    }
}

pub fn is_cooling_down(provider: &str) -> bool {
    remaining_cooldown_secs(provider).is_some()
}

pub fn check_or_err(provider: &str) -> Result<()> {
    if let Some(rem) = remaining_cooldown_secs(provider) {
        let mins = ((rem + 59) / 60).max(1);
        return Err(anyhow!(
            "Upstream '{}' HTTP 429 cooldown active ({}m left)",
            provider,
            mins
        ));
    }
    Ok(())
}

pub fn trip_cooldown(provider: &str, secs: i64) -> i64 {
    let now = Utc::now().timestamp();
    let clamped = secs.clamp(60, 43200);
    let candidate_exp = now + clamped;
    // Check SQLite STORE on cold mem_map so a restart + short trip NEVER shortens a persisted cooldown!
    let mut persisted_exp = 0_i64;
    if let Some(cache) = STORE.get() {
        let key = cache_key_for(provider);
        if let Some(exp) = cache.get_fresh::<i64>(&key) {
            if exp > now {
                persisted_exp = exp;
            }
        }
    }
    let mut final_exp = candidate_exp.max(persisted_exp);
    if let Ok(mut guard) = mem_map().lock() {
        let existing_exp = guard.get(provider).copied().unwrap_or(0);
        final_exp = existing_exp.max(final_exp);
        guard.insert(provider.to_string(), final_exp);
    }
    let final_ttl = (final_exp - now).clamp(60, 43200);
    if let Some(cache) = STORE.get() {
        cache.set(&cache_key_for(provider), &final_exp, final_ttl);
    }
    final_ttl
}

pub fn trip_from_response(
    provider: &str,
    resp: &Response,
    default_secs: i64,
    max_secs: i64,
) -> i64 {
    let raw = resp
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok());
    let secs = parse_retry_after_value(raw, default_secs, max_secs);
    let effective_secs = trip_cooldown(provider, secs);
    warn!(
        "Upstream '{}' returned HTTP 429 Too Many Requests; active cooldown is {}m ({}s).",
        provider,
        (effective_secs + 59) / 60,
        effective_secs
    );
    effective_secs
}

/// Checks an upstream HTTP response: if `429 Too Many Requests`, records the exact `Retry-After`
/// circuit-breaker cooldown and returns an error so callers immediately fall back to cache/backup.
pub fn check_response(
    provider: &str,
    resp: Response,
    default_secs: i64,
    max_secs: i64,
) -> Result<Response> {
    if resp.status() == StatusCode::TOO_MANY_REQUESTS {
        let secs = trip_from_response(provider, &resp, default_secs, max_secs);
        return Err(anyhow!(
            "Upstream '{}' HTTP 429 (cooldown set for {}m)",
            provider,
            (secs + 59) / 60
        ));
    }
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_delta_seconds_and_clamps() {
        assert_eq!(parse_retry_after_value(Some("11612"), 900, 21600), 11612);
        assert_eq!(parse_retry_after_value(Some("25814"), 900, 43200), 25814);
        assert_eq!(parse_retry_after_value(Some("999999"), 900, 43200), 43200);
        assert_eq!(parse_retry_after_value(Some("5"), 900, 21600), 60);
        assert_eq!(parse_retry_after_value(None, 600, 7200), 600);
    }

    #[test]
    fn trip_cooldown_never_shortens_longer_existing_window() {
        let prov = "test_max_preserve_provider";
        trip_cooldown(prov, 7200);
        let rem1 = remaining_cooldown_secs(prov).unwrap_or(0);
        trip_cooldown(prov, 600);
        let rem2 = remaining_cooldown_secs(prov).unwrap_or(0);
        assert!(rem2 >= rem1 - 5 && rem2 >= 7000, "shorter cooldown must not overwrite longer window: {} -> {}", rem1, rem2);
    }

    #[test]
    fn parses_rfc2822_http_date() {
        let future = Utc::now() + chrono::Duration::seconds(1800);
        let hdr = future.to_rfc2822();
        let parsed = parse_retry_after_value(Some(&hdr), 300, 7200);
        assert!((1790..=1810).contains(&parsed));
    }

    #[test]
    fn trip_cooldown_returns_effective_max_ttl_and_never_clobbers_mem() {
        let prov = "test_effective_ttl_provider";
        let ttl1 = trip_cooldown(prov, 9000);
        assert!(ttl1 >= 8995 && ttl1 <= 9005, "expected ~9000s, got {ttl1}");
        // A subsequent shorter trip must return the longer preserved TTL, not 300s
        let ttl2 = trip_cooldown(prov, 300);
        assert!(ttl2 >= 8990, "expected preserved ~9000s TTL, got {ttl2}");
        // Concurrent remaining_cooldown_secs must never overwrite with 0
        let rem = remaining_cooldown_secs(prov).unwrap_or(0);
        assert!(rem >= 8990, "expected active cooldown >= 8990s, got {rem}");
    }
}
