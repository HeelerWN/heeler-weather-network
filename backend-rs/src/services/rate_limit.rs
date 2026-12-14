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
    let min_secs = default_secs.min(60).max(30);
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return default_secs.clamp(min_secs, max_secs);
    };

    if let Ok(secs) = s.parse::<i64>() {
        return secs.clamp(min_secs, max_secs);
    }

    if let Ok(dt) = DateTime::parse_from_rfc2822(s) {
        let delta = dt.with_timezone(&Utc).timestamp() - Utc::now().timestamp();
        return delta.clamp(min_secs, max_secs);
    }

    default_secs.clamp(min_secs, max_secs)
}

/// Returns remaining cooldown seconds if this upstream provider recently returned HTTP 429.
pub fn remaining_cooldown_secs(provider: &str) -> Option<i64> {
    let now = Utc::now().timestamp();

    if let Ok(guard) = mem_map().lock() {
        if let Some(&exp) = guard.get(provider) {
            if exp > now {
                return Some(exp - now);
            }
        }
    }

    if let Some(cache) = STORE.get() {
        let key = cache_key_for(provider);
        if let Some(exp) = cache.get_fresh::<i64>(&key) {
            if exp > now {
                if let Ok(mut guard) = mem_map().lock() {
                    guard.insert(provider.to_string(), exp);
                }
                return Some(exp - now);
            }
        } else if cache.get_fresh::<bool>(&key).unwrap_or(false) {
            // Backwards compatibility with legacy boolean `om_rate_limit_cooldown:v1` entries
            return Some(60);
        }
    }

    None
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

pub fn trip_cooldown(provider: &str, secs: i64) {
    let clamped = secs.clamp(60, 21600);
    let expires_at = Utc::now().timestamp() + clamped;
    if let Ok(mut guard) = mem_map().lock() {
        guard.insert(provider.to_string(), expires_at);
    }
    if let Some(cache) = STORE.get() {
        cache.set(&cache_key_for(provider), &expires_at, clamped);
    }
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
    trip_cooldown(provider, secs);
    warn!(
        "Upstream '{}' returned HTTP 429 Too Many Requests; honoring Retry-After cooldown for {}m ({}s).",
        provider,
        (secs + 59) / 60,
        secs
    );
    secs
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
        assert_eq!(parse_retry_after_value(Some("999999"), 900, 21600), 21600);
        assert_eq!(parse_retry_after_value(Some("5"), 900, 21600), 60);
        assert_eq!(parse_retry_after_value(None, 600, 7200), 600);
    }

    #[test]
    fn parses_rfc2822_http_date() {
        let future = Utc::now() + chrono::Duration::seconds(1800);
        let hdr = future.to_rfc2822();
        let parsed = parse_retry_after_value(Some(&hdr), 300, 7200);
        assert!((1790..=1810).contains(&parsed));
    }
}
