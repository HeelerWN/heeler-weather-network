mod cache;
mod config;
mod models;
mod services;

use axum::{
    body::Bytes,
    extract::{ConnectInfo, DefaultBodyLimit, Path, Query, State},
    http::{header, HeaderMap, HeaderValue, Request, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{any, get, post},
    Json, Router,
};
use cache::CacheStore;
use chrono::Utc;
use config::{domain_locations, find_location, point_in_extended_domain, AppConfig, LocationSpec};
use models::{
    AboutResponse, AiBriefing, FailoverMeta, HomeResponse, PrecipMapResponse, SevereMapResponse,
    SeverePoint,
};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tower_http::compression::CompressionLayer;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use tower_http::services::{ServeDir, ServeFile};
use tower_http::timeout::TimeoutLayer;
use tower_http::trace::TraceLayer;
use tracing::{info, warn};

struct TrafficSession {
    sid: String,
    last_seen: i64,
    tab: String,
    client: String,
    visible: bool,
    closed: bool,
}

struct TrafficState {
    sessions: std::collections::HashMap<String, TrafficSession>,
    today_date: String,
    today_unique_base: usize,
    today_unique: std::collections::HashSet<String>,
    today_peak_active: usize,
    today_peak_at: Option<String>,
    today_pings: u64,
    today_desktop_web: usize,
    today_mobile_web: usize,
    today_pwa: usize,
    today_desktop_app: usize,
    last_persisted_ts: i64,
}

fn central_date_and_clock(now_ts: i64) -> (String, String) {
    let utc = chrono::DateTime::<Utc>::from_timestamp(now_ts, 0).unwrap_or_else(Utc::now);
    let offset_h = services::solar::us_central_offset_hours_utc(utc);
    let local = utc + chrono::Duration::hours(offset_h as i64);
    let tz = if offset_h == -5 { "CDT" } else { "CST" };
    (
        local.format("%Y-%m-%d").to_string(),
        format!("{} {}", local.format("%-I:%M %p"), tz),
    )
}

impl TrafficState {
    fn new(now_ts: i64) -> Self {
        let (today_date, _) = central_date_and_clock(now_ts);
        Self {
            sessions: std::collections::HashMap::new(),
            today_date,
            today_unique_base: 0,
            today_unique: std::collections::HashSet::new(),
            today_peak_active: 0,
            today_peak_at: None,
            today_pings: 0,
            today_desktop_web: 0,
            today_mobile_web: 0,
            today_pwa: 0,
            today_desktop_app: 0,
            last_persisted_ts: 0,
        }
    }

    fn load_from_cache(cache: &CacheStore, now_ts: i64) -> Self {
        let mut st = Self::new(now_ts);
        let seen_key = format!("traffic:seen_sids:{}", st.today_date);
        if let Some(sids) = cache.get_fresh::<Vec<String>>(&seen_key) {
            for s in sids {
                if st.today_unique.len() < 100_000 {
                    st.today_unique.insert(s);
                }
            }
        }
        if let Some(rec) = cache.get_traffic_daily(&st.today_date) {
            // Preserve legacy pre-restart counts without double-counting reloaded today_unique sids
            st.today_unique_base = rec.unique_sessions.saturating_sub(st.today_unique.len());
            st.today_peak_active = rec.peak_active;
            st.today_peak_at = rec.peak_at;
            st.today_pings = rec.pings;
            st.today_desktop_web = rec.desktop_web;
            st.today_mobile_web = rec.mobile_web;
            st.today_pwa = rec.pwa;
            st.today_desktop_app = rec.desktop_app;
            st.last_persisted_ts = now_ts;
        }
        st
    }

    fn daily_record(&self) -> cache::TrafficDailyRecord {
        cache::TrafficDailyRecord {
            date: self.today_date.clone(),
            unique_sessions: self.today_unique_base + self.today_unique.len(),
            peak_active: self.today_peak_active,
            peak_at: self.today_peak_at.clone(),
            pings: self.today_pings,
            desktop_web: self.today_desktop_web,
            mobile_web: self.today_mobile_web,
            pwa: self.today_pwa,
            desktop_app: self.today_desktop_app,
        }
    }

    fn rollover_if_needed(&mut self, today: &str) {
        if self.today_date != today {
            self.today_date = today.to_string();
            self.today_unique_base = 0;
            self.today_unique.clear();
            self.today_peak_active = 0;
            self.today_peak_at = None;
            self.today_pings = 0;
            self.today_desktop_web = 0;
            self.today_mobile_web = 0;
            self.today_pwa = 0;
            self.today_desktop_app = 0;
            self.last_persisted_ts = 0;
        }
    }

    /// Active presence window: 150s (2.5m) safely covers browser background-tab 60s timer throttling.
    const ACTIVE_WINDOW_SECS: i64 = 150;

    fn record_ping(
        &mut self,
        sid: &str,
        tid: Option<&str>,
        tab: &str,
        client: &str,
        visible: bool,
        leaving: bool,
        now_ts: i64,
    ) -> Option<(cache::TrafficDailyRecord, Vec<String>)> {
        let (today, clock) = central_date_and_clock(now_ts);
        self.rollover_if_needed(&today);
        self.sessions
            .retain(|_, s| now_ts.saturating_sub(s.last_seen) <= 3600);

        let session_key = tid
            .map(str::trim)
            .filter(|t| {
                t.len() >= 6
                    && t.len() <= 48
                    && t.chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
            })
            .unwrap_or(sid);

        if leaving {
            if let Some(s) = self.sessions.get_mut(session_key) {
                s.closed = true;
                s.visible = false;
            }
            return None;
        }

        if self.sessions.len() >= 25_000 && !self.sessions.contains_key(session_key) {
            return None;
        }
        self.sessions.insert(
            session_key.to_string(),
            TrafficSession {
                sid: sid.to_string(),
                last_seen: now_ts,
                tab: tab.to_string(),
                client: client.to_string(),
                visible,
                closed: false,
            },
        );
        self.today_pings = self.today_pings.saturating_add(1);

        if self.today_unique.len() < 100_000 && self.today_unique.insert(sid.to_string()) {
            match client {
                "desktop_app" => self.today_desktop_app += 1,
                "pwa" => self.today_pwa += 1,
                "mobile_web" => self.today_mobile_web += 1,
                _ => self.today_desktop_web += 1,
            }
        }

        // Count unique active visitors (distinct sids) so multiple tabs on one device count as 1 person
        let active_now = self
            .sessions
            .values()
            .filter(|s| !s.closed && now_ts.saturating_sub(s.last_seen) <= Self::ACTIVE_WINDOW_SECS)
            .map(|s| s.sid.as_str())
            .collect::<std::collections::HashSet<_>>()
            .len();
        if active_now > self.today_peak_active {
            self.today_peak_active = active_now;
            self.today_peak_at = Some(clock);
        }

        // Always enforce 15s SQLite write throttle to prevent write-amplification DoS on random sids
        if now_ts.saturating_sub(self.last_persisted_ts) >= 15 {
            self.last_persisted_ts = now_ts;
            let seen_sids: Vec<String> = self.today_unique.iter().cloned().collect();
            Some((self.daily_record(), seen_sids))
        } else {
            None
        }
    }

    fn snapshot(&mut self, now_ts: i64, recent_days: Vec<cache::TrafficDailyRecord>) -> Value {
        let (today, _) = central_date_and_clock(now_ts);
        self.rollover_if_needed(&today);
        self.sessions
            .retain(|_, s| now_ts.saturating_sub(s.last_seen) <= 3600);

        // Collapse multiple tabs belonging to the same daily sid into one visitor entry
        struct Agg<'a> {
            newest_age: i64,
            active: bool,
            visible: bool,
            best_active_visible: bool,
            best_active_age: i64,
            client: &'a str,
            tab: &'a str,
        }
        let mut by_sid: std::collections::HashMap<&str, Agg<'_>> = std::collections::HashMap::new();
        for s in self.sessions.values() {
            let age = now_ts.saturating_sub(s.last_seen);
            let is_active = !s.closed && age <= Self::ACTIVE_WINDOW_SECS;
            let is_visible = is_active && s.visible;
            let entry = by_sid.entry(s.sid.as_str()).or_insert(Agg {
                newest_age: age,
                active: false,
                visible: false,
                best_active_visible: false,
                best_active_age: i64::MAX,
                client: s.client.as_str(),
                tab: s.tab.as_str(),
            });
            if age < entry.newest_age {
                entry.newest_age = age;
            }
            if is_active {
                entry.active = true;
                if is_visible {
                    entry.visible = true;
                }
                // Prefer visible active tab, then freshest active tab
                let better = (is_visible && !entry.best_active_visible)
                    || (is_visible == entry.best_active_visible && age < entry.best_active_age);
                if better {
                    entry.best_active_visible = is_visible;
                    entry.best_active_age = age;
                    entry.client = s.client.as_str();
                    entry.tab = s.tab.as_str();
                }
            }
        }

        let mut active_now = 0usize;
        let mut looking_now = 0usize;
        let mut active_15m = 0usize;
        let mut active_1h = 0usize;
        let mut desktop_web = 0usize;
        let mut mobile_web = 0usize;
        let mut pwa = 0usize;
        let mut desktop_app = 0usize;
        let mut tab_counts: std::collections::HashMap<&str, usize> =
            std::collections::HashMap::new();

        for a in by_sid.values() {
            if a.newest_age <= 3600 {
                active_1h += 1;
            }
            if a.newest_age <= 900 {
                active_15m += 1;
            }
            if a.active {
                active_now += 1;
                if a.visible {
                    looking_now += 1;
                }
                match a.client {
                    "desktop_app" => desktop_app += 1,
                    "pwa" => pwa += 1,
                    "mobile_web" => mobile_web += 1,
                    _ => desktop_web += 1,
                }
                *tab_counts.entry(a.tab).or_insert(0) += 1;
            }
        }

        let mut tabs_now: Vec<(&str, usize)> = tab_counts.into_iter().collect();
        tabs_now.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

        json!({
            "active_now": active_now,
            "looking_now": looking_now,
            "active_window_secs": Self::ACTIVE_WINDOW_SECS,
            "active_15m": active_15m,
            "active_1h": active_1h,
            "today_date": self.today_date,
            "today_unique": self.today_unique_base + self.today_unique.len(),
            "today_peak_active": self.today_peak_active,
            "today_peak_at": self.today_peak_at,
            "today_pings": self.today_pings,
            "clients_now": {
                "desktop_web": desktop_web,
                "mobile_web": mobile_web,
                "pwa": pwa,
                "desktop_app": desktop_app
            },
            "today_clients": {
                "desktop_web": self.today_desktop_web,
                "mobile_web": self.today_mobile_web,
                "pwa": self.today_pwa,
                "desktop_app": self.today_desktop_app
            },
            "tabs_now": tabs_now,
            "recent_days": recent_days
        })
    }
}

/// Ephemeral in-memory salted rate limiter (Zero-Tracker compliant: raw IPs are hashed with
/// Per-scope salted ephemeral rate limiter (zero raw IPs persisted to disk; IPv6 normalized to /64).
/// Isolating maps per scope ensures a `/api/ping` flood can NEVER lock out Web Push subscriptions.
struct EphemeralRateLimiter {
    salt: [u8; 32],
    state: std::sync::Mutex<
        std::collections::HashMap<&'static str, (std::collections::HashMap<[u8; 32], Vec<i64>>, i64)>,
    >,
}

impl EphemeralRateLimiter {
    const MAX_BUCKETS_PER_SCOPE: usize = 4_096;

    fn new() -> Self {
        let mut salt = [0u8; 32];
        use rand_core::{OsRng, RngCore};
        OsRng.fill_bytes(&mut salt);
        Self {
            salt,
            state: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    fn normalize_client_ip(
        headers: &HeaderMap,
        peer_ip: IpAddr,
        origin_secret_valid: bool,
    ) -> IpAddr {
        let candidate = if origin_secret_valid {
            headers
                .get("x-heeler-client-ip")
                .or_else(|| headers.get("cf-connecting-ip"))
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<IpAddr>().ok())
        } else if peer_ip.is_loopback() && headers.contains_key("cf-ray") {
            headers
                .get("cf-connecting-ip")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<IpAddr>().ok())
        } else {
            None
        };
        match candidate.unwrap_or(peer_ip) {
            IpAddr::V4(v4) => IpAddr::V4(v4),
            // Normalize IPv6 clients to their /64 prefix to prevent single-subnet rotation bypass
            IpAddr::V6(v6) => {
                let bits = u128::from(v6) & (!0u128 << 64);
                IpAddr::V6(std::net::Ipv6Addr::from(bits))
            }
        }
    }

    fn check_and_record(
        &self,
        headers: &HeaderMap,
        peer_ip: IpAddr,
        scope: &'static str,
        max_hits: usize,
        window_secs: i64,
    ) -> bool {
        self.check_and_record_with_trust(headers, peer_ip, false, scope, max_hits, window_secs)
    }

    fn check_and_record_with_trust(
        &self,
        headers: &HeaderMap,
        peer_ip: IpAddr,
        origin_secret_valid: bool,
        scope: &'static str,
        max_hits: usize,
        window_secs: i64,
    ) -> bool {
        use sha2::{Digest, Sha256};
        let norm_ip = Self::normalize_client_ip(headers, peer_ip, origin_secret_valid);
        let mut h = Sha256::new();
        h.update(&self.salt);
        h.update(scope.as_bytes());
        h.update(norm_ip.to_string().as_bytes());
        let key: [u8; 32] = h.finalize().into();

        let now = Utc::now().timestamp();
        let Ok(mut scopes) = self.state.lock() else {
            return false;
        };
        let (ref mut map, ref mut last_sweep) = scopes
            .entry(scope)
            .or_insert_with(|| (std::collections::HashMap::new(), 0));
        // Sweep expired buckets using this scope's actual window
        if map.len() > Self::MAX_BUCKETS_PER_SCOPE / 2 && now - *last_sweep >= 15 {
            map.retain(|_, v| {
                v.retain(|&t| now - t <= window_secs);
                !v.is_empty()
            });
            *last_sweep = now;
        }
        // Under capacity pressure, evict the oldest buckets rather than globally locking out new users
        if map.len() >= Self::MAX_BUCKETS_PER_SCOPE && !map.contains_key(&key) {
            let mut oldest: Vec<([u8; 32], i64)> = map
                .iter()
                .map(|(k, v)| (*k, v.last().copied().unwrap_or(0)))
                .collect();
            oldest.sort_by_key(|&(_, t)| t);
            for (evict_k, _) in oldest.into_iter().take(Self::MAX_BUCKETS_PER_SCOPE / 8) {
                map.remove(&evict_k);
            }
        }
        let hits = map.entry(key).or_default();
        hits.retain(|&t| now - t <= window_secs);
        if hits.len() >= max_hits {
            return false;
        }
        hits.push(now);
        true
    }
}

fn ct_eq_secret(a: &str, b: &str) -> bool {
    use sha2::{Digest, Sha256};
    use subtle::ConstantTimeEq;
    let da = Sha256::digest(a.as_bytes());
    let db = Sha256::digest(b.as_bytes());
    bool::from(da.ct_eq(&db))
}

fn is_proxied_request(headers: &HeaderMap) -> bool {
    const PROXY_HEADERS: [&str; 10] = [
        "cf-connecting-ip",
        "x-forwarded-for",
        "x-real-ip",
        "cf-ray",
        "forwarded",
        "via",
        "x-forwarded-host",
        "x-forwarded-proto",
        "true-client-ip",
        "cf-visitor",
    ];
    PROXY_HEADERS.iter().any(|h| headers.contains_key(*h))
}

fn is_valid_loopback_host(headers: &HeaderMap) -> bool {
    let Some(raw) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let host_lc = raw.trim().to_ascii_lowercase();
    let host_only = if let Some(rest) = host_lc.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host_lc.split(':').next().unwrap_or("")
    };
    matches!(host_only, "127.0.0.1" | "localhost" | "::1")
}

fn is_safe_fetch_site(headers: &HeaderMap) -> bool {
    match headers.get("sec-fetch-site").and_then(|v| v.to_str().ok()) {
        None => true,
        Some(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "" | "same-origin" | "none"),
    }
}

fn extract_admin_token_header(headers: &HeaderMap) -> Option<String> {
    if let Some(tok) = headers
        .get("x-heeler-admin-token")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(tok.to_string());
    }
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if let Some(bearer) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
            let t = bearer.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn has_valid_origin_secret(state: &AppState, headers: &HeaderMap) -> bool {
    let Some(ref expected) = state.origin_shared_secret else {
        return false;
    };
    headers
        .get("x-heeler-origin-secret")
        .and_then(|v| v.to_str().ok())
        .map(|got| ct_eq_secret(got.trim(), expected))
        .unwrap_or(false)
}

fn is_authorized_local_admin(state: &AppState, peer_ip: IpAddr, headers: &HeaderMap) -> bool {
    if !peer_ip.is_loopback()
        || is_proxied_request(headers)
        || headers.contains_key(header::ORIGIN)
        || !is_valid_loopback_host(headers)
        || !is_safe_fetch_site(headers)
    {
        return false;
    }
    match extract_admin_token_header(headers) {
        Some(got) => ct_eq_secret(&got, &state.admin_token),
        None => false,
    }
}

fn load_or_create_admin_token(data_dir: &str) -> String {
    if let Ok(env_tok) = std::env::var("HEELER_ADMIN_TOKEN") {
        let trimmed = env_tok.trim();
        if trimmed.len() >= 24 {
            return trimmed.to_string();
        }
    }
    let token_path = std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".config").join("heeler-weather").join("admin.token"))
        .unwrap_or_else(|_| PathBuf::from(data_dir).join(".admin_token"));
    if let Ok(existing) = std::fs::read_to_string(&token_path) {
        let trimmed = existing.trim();
        if trimmed.len() >= 32 {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&token_path, std::fs::Permissions::from_mode(0o600));
            }
            return trimmed.to_string();
        }
    }
    let mut raw = [0u8; 32];
    use rand_core::{OsRng, RngCore};
    OsRng.fill_bytes(&mut raw);
    let hex_tok: String = raw.iter().map(|b| format!("{:02x}", b)).collect();
    if let Some(parent) = token_path.parent() {
        let _ = std::fs::create_dir_all(parent);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&token_path)
        {
            let _ = writeln!(f, "{}", hex_tok);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = std::fs::write(&token_path, format!("{}\n", hex_tok));
    }
    hex_tok
}

/// Optional origin authentication guard: once `HEELER_ORIGIN_SHARED_SECRET` is configured,
/// every proxied request MUST present a matching `X-Heeler-Origin-Secret` header.
async fn origin_auth_middleware(
    State(state): State<Arc<AppState>>,
    req: Request<axum::body::Body>,
    next: Next,
) -> Response {
    if let Some(ref expected) = state.origin_shared_secret {
        let headers = req.headers();
        if is_proxied_request(headers) {
            let valid = headers
                .get("x-heeler-origin-secret")
                .and_then(|v| v.to_str().ok())
                .map(|got| ct_eq_secret(got.trim(), expected))
                .unwrap_or(false);
            if !valid {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({ "error": "Forbidden" })),
                )
                    .into_response();
            }
        }
    }
    next.run(req).await
}

/// RAII guard that guarantees background SWR inflight keys are always released even on panic.
struct InflightGuard {
    state: Arc<AppState>,
    key: String,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if let Ok(mut set) = self.state.home_inflight.lock() {
            set.remove(&self.key);
        }
    }
}

const ORIGIN_HTML_CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob: https://*.tile.openstreetmap.org https://tile.openstreetmap.org https://mesonet.agron.iastate.edu https://mapservices.weather.noaa.gov https://services.swpc.noaa.gov; connect-src 'self' https://heelerwn.com https://www.heelerwn.com http://127.0.0.1:8000 http://localhost:8000; font-src 'self' data:; worker-src 'self'; manifest-src 'self'; form-action 'self' https://www.paypal.com; object-src 'none'; base-uri 'self'; frame-ancestors 'none'";

/// Zero-allocation static security headers middleware applied to ALL responses (API + HTML + /sw.js + assets).
async fn security_headers_middleware(req: Request<axum::body::Body>, next: Next) -> Response {
    let is_https = req
        .headers()
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.eq_ignore_ascii_case("https"))
        .unwrap_or(false)
        || req
            .headers()
            .get("cf-visitor")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.contains("\"https\""))
            .unwrap_or(false);
    let mut resp = next.run(req).await;
    let is_html = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.to_ascii_lowercase().starts_with("text/html"))
        .unwrap_or(false);
    let headers = resp.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("strict-origin-when-cross-origin"),
    );
    headers.insert(
        header::HeaderName::from_static("permissions-policy"),
        HeaderValue::from_static("geolocation=(self), camera=(), microphone=(), payment=(), usb=()"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(if is_html {
            ORIGIN_HTML_CSP
        } else {
            "default-src 'none'; frame-ancestors 'none'"
        }),
    );
    if is_https {
        headers.insert(
            header::STRICT_TRANSPORT_SECURITY,
            HeaderValue::from_static("max-age=31536000; includeSubDomains; preload"),
        );
    }
    resp
}

struct AppState {
    cfg: AppConfig,
    http: Client,
    cache: Arc<CacheStore>,
    vapid: Arc<services::webpush::VapidKeys>,
    rag: Arc<services::rag::MeteorologyRag>,
    ml_mos: Arc<services::ml_mos::MlMosEngine>,
    last_auto_refresh: RwLock<Option<String>>,
    last_verification_run: RwLock<Option<String>>,
    traffic: RwLock<TrafficState>,
    rate_limiter: EphemeralRateLimiter,
    radar_sem: Arc<tokio::sync::Semaphore>,
    swr_sem: Arc<tokio::sync::Semaphore>,
    home_cold_sem: Arc<tokio::sync::Semaphore>,
    home_inflight: std::sync::Mutex<std::collections::HashSet<String>>,
    domain_geojson_bytes: Bytes,
    admin_token: String,
    origin_shared_secret: Option<String>,
    ollama_health_cache: RwLock<(i64, bool, Vec<String>)>,
}

#[derive(Debug, Deserialize)]
struct HomeQuery {
    location: Option<String>,
    lat: Option<f64>,
    lon: Option<f64>,
    label: Option<String>,
    county: Option<String>,
    #[serde(default)]
    simulate_ai_down: bool,
    #[serde(default)]
    force_refresh: bool,
}

fn sanitize_place_label(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    let clean: String = s
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '.' | '\'' | '/' | ','))
        .take(60)
        .collect();
    let trimmed = clean.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[derive(Debug, Deserialize)]
struct PrecipQuery {
    timeframe: Option<String>,   // 1d | 3d | 7d
    precip_type: Option<String>, // all | rain | snow | ice | sleet
    #[serde(default)]
    simulate_ai_down: bool,
}

#[derive(Debug, Deserialize)]
struct SevereQuery {
    #[serde(default)]
    simulate_ai_down: bool,
    day: Option<u8>,
}

#[derive(Debug, Deserialize)]
struct EroQuery {
    day: Option<u8>,
}

#[derive(Debug, Deserialize)]
struct WssiQuery {
    day: Option<u8>,
}

#[derive(Debug, Deserialize)]
struct FireWeatherQuery {
    day: Option<u8>,
}

#[derive(Debug, Deserialize)]
struct RadarScansQuery {
    site: Option<String>,
    frames: Option<u8>,
}

#[derive(Debug, Deserialize)]
struct RadarSweepQuery {
    site: Option<String>,
    product: Option<String>,
    tilt: Option<u8>,
    scan_key: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AqiQuery {
    lat: Option<f64>,
    lon: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct FeedbackSubmitPayload {
    category: Option<String>,
    name: Option<String>,
    contact: Option<String>,
    location: Option<String>,
    message: String,
    #[serde(default)]
    client_app: Option<String>,
    /// Invisible anti-bot honeypot field — humans leave this empty
    #[serde(default)]
    website: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PushSubscribeKeys {
    p256dh: String,
    auth: String,
}

#[derive(Debug, Deserialize)]
struct PushSubscribePayload {
    endpoint: String,
    keys: PushSubscribeKeys,
    county: Option<String>,
    state: Option<String>,
    location_name: Option<String>,
    alert_scope: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PushEndpointPayload {
    endpoint: String,
}

#[derive(Debug, Deserialize)]
struct TrafficPingPayload {
    sid: String,
    #[serde(default)]
    tid: Option<String>,
    tab: Option<String>,
    client: Option<String>,
    #[serde(default = "default_true")]
    visible: bool,
    #[serde(default)]
    leaving: bool,
}

fn default_true() -> bool {
    true
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Standalone one-shot Web Push sender CLI (`heeler-weather-backend --send-push`):
    // Allows the local host monitor to deliver RFC 8291/8292 encrypted critical alerts
    // directly using our persistent VAPID keys even if heeler-weather.service itself is down.
    if std::env::args().any(|a| a == "--send-push") {
        let mut raw = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut raw)?;
        let req: Value = serde_json::from_str(&raw)?;
        let data_dir = req
            .get("data_dir")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| AppConfig::from_env().data_dir);
        let vapid = services::webpush::VapidKeys::load_or_create(&data_dir)?;
        let sub = services::webpush::PushSubscriptionRecord {
            endpoint: req["endpoint"].as_str().unwrap_or_default().to_string(),
            p256dh: req["p256dh"].as_str().unwrap_or_default().to_string(),
            auth: req["auth"].as_str().unwrap_or_default().to_string(),
            county: "Monitor".into(),
            location_name: "Host Monitor".into(),
            alert_scope: "critical".into(),
        };
        let urgency = req
            .get("urgency")
            .and_then(|v| v.as_str())
            .unwrap_or("high");
        let http = Client::builder().timeout(Duration::from_secs(15)).build()?;
        let outcome =
            services::webpush::send_webpush(&http, &vapid, &sub, &req["payload"], urgency).await;
        let out_str = match outcome {
            services::webpush::PushSendOutcome::Delivered => "delivered",
            services::webpush::PushSendOutcome::Gone => "gone",
            services::webpush::PushSendOutcome::Failed => "failed",
        };
        println!("{}", json!({ "outcome": out_str }));
        return Ok(());
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "heeler_weather_backend=info,tower_http=info".into()),
        )
        .init();

    let cfg = AppConfig::from_env();
    let cache = Arc::new(CacheStore::open(&cfg.db_path)?);
    cache.maintain();
    services::rate_limit::init_store(cache.clone());
    let http = Client::builder()
        .timeout(Duration::from_secs(20))
        .pool_idle_timeout(Duration::from_secs(60))
        .build()?;

    // Pre-serialize static Arkansas + 50-mile + CONUS state GeoJSON once into Bytes (0 disk I/O or JSON serialization per visit)
    let domain_geojson_bytes = {
        let domain_path = format!("{}/ar_domain.geojson", cfg.data_dir);
        let counties_path = format!("{}/ar_counties.geojson", cfg.data_dir);
        let us_states_path = format!("{}/us_states.geojson", cfg.data_dir);
        let domain: Value = std::fs::read_to_string(&domain_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| json!({"type": "FeatureCollection", "features": []}));
        let counties: Value = std::fs::read_to_string(&counties_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| json!({"type": "FeatureCollection", "features": []}));
        let us_states: Value = std::fs::read_to_string(&us_states_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| json!({"type": "FeatureCollection", "features": []}));
        let bundle = json!({
            "domain": domain,
            "ar_counties": counties,
            "us_states": us_states
        });
        Bytes::from(serde_json::to_vec(&bundle).unwrap_or_else(|_| b"{}".to_vec()))
    };

    let vapid = Arc::new(services::webpush::VapidKeys::load_or_create(&cfg.data_dir)?);
    let rag = Arc::new(services::rag::MeteorologyRag::load(&cfg.data_dir));
    let ml_mos = Arc::new(services::ml_mos::MlMosEngine::load(&cfg.data_dir));
    // Initialize 1 km DEM grid BEFORE background station QC tasks run (prevents OnceLock poisoning!)
    services::topo::init_dem(&cfg.data_dir);
    services::microclimate::init(&cfg.data_dir);
    services::ar_rasters::init_raster_data_dir(&cfg.data_dir);
    services::severe_ml::init(&cfg.data_dir);
    // Initialize closed-loop online ACI multipliers immediately on startup from verified interval bounds
    let (init_aci_hi, init_aci_lo) = cache.compute_rolling_aci_coverage(21);
    services::ml_mos::update_online_aci_scales(init_aci_hi, init_aci_lo);

    let initial_traffic = TrafficState::load_from_cache(&cache, Utc::now().timestamp());
    let initial_verif_run = cache.latest_verification_timestamp();
    let admin_token = load_or_create_admin_token(&cfg.data_dir);
    let origin_shared_secret = std::env::var("HEELER_ORIGIN_SHARED_SECRET")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 24);
    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        http,
        cache,
        vapid,
        rag,
        ml_mos,
        last_auto_refresh: RwLock::new(None),
        last_verification_run: RwLock::new(initial_verif_run),
        traffic: RwLock::new(initial_traffic),
        rate_limiter: EphemeralRateLimiter::new(),
        radar_sem: Arc::new(tokio::sync::Semaphore::new(12)),
        swr_sem: Arc::new(tokio::sync::Semaphore::new(12)),
        home_cold_sem: Arc::new(tokio::sync::Semaphore::new(6)),
        home_inflight: std::sync::Mutex::new(std::collections::HashSet::new()),
        domain_geojson_bytes,
        admin_token,
        origin_shared_secret,
        ollama_health_cache: RwLock::new((0, false, Vec::new())),
    });

    // Spawn 100% autonomous background scheduler (zero manual tasks required)
    spawn_autonomous_scheduler(Arc::clone(&state));
    // Spawn dedicated 5-minute live ASOS/AWOS mesh & hub observation refresher (110+ AR & border stations)
    spawn_live_obs_refresher(Arc::clone(&state));
    // Spawn 90-second Web Push severe weather alert dispatcher (0 overhead when 0 subscribers)
    spawn_push_alert_dispatcher(Arc::clone(&state));

    let public_get_cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([axum::http::Method::GET, axum::http::Method::HEAD, axum::http::Method::OPTIONS])
        .allow_headers(Any);
    let allowed_post_origins = AllowOrigin::list([
        HeaderValue::from_static("https://heelerwn.com"),
        HeaderValue::from_static("https://www.heelerwn.com"),
        HeaderValue::from_static("tauri://localhost"),
        HeaderValue::from_static("http://tauri.localhost"),
        HeaderValue::from_static("https://tauri.localhost"),
        HeaderValue::from_static("http://127.0.0.1:8000"),
        HeaderValue::from_static("http://localhost:8000"),
        HeaderValue::from_static("http://localhost:5173"),
    ]);
    let restricted_post_cors = CorsLayer::new()
        .allow_origin(allowed_post_origins)
        .allow_methods([axum::http::Method::GET, axum::http::Method::POST, axum::http::Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE]);

    let post_routes = Router::new()
        .route("/api/feedback", post(feedback_submit_handler))
        .route("/api/ping", post(ping_handler))
        .route("/api/push/subscribe", post(push_subscribe_handler))
        .route("/api/push/unsubscribe", post(push_unsubscribe_handler))
        .route("/api/push/test", post(push_test_handler))
        .layer(restricted_post_cors);

    let mut app = Router::new()
        .route("/api/health", get(health_handler))
        .route("/api/geo-hint", get(geo_hint_handler))
        .route("/api/locations", get(locations_handler))
        .route("/api/alerts", get(alerts_handler))
        .route("/api/storm-reports", get(storm_reports_handler))
        .route("/api/rivers", get(rivers_handler))
        .route("/api/aqi", get(aqi_handler))
        .route("/api/domain-geojson", get(domain_geojson_handler))
        .route("/api/home", get(home_handler))
        .route("/api/precip", get(precip_handler))
        .route("/api/severe", get(severe_handler))
        .route("/api/severe/extended", get(severe_extended_handler))
        .route("/api/refs", get(refs_handler))
        .route("/api/long-range", get(long_range_handler))
        .route("/api/long-range/seasonal", get(long_range_seasonal_handler))
        .route("/api/ero", get(ero_handler))
        .route("/api/wssi", get(wssi_handler))
        .route("/api/fire-weather", get(fire_weather_handler))
        .route("/api/drought", get(drought_handler))
        .route("/api/wildfire", get(wildfire_handler))
        .route("/api/space-weather", get(space_weather_handler))
        .route("/api/radar/meta", get(radar_meta_handler))
        .route("/api/radar/nowcast", get(radar_nowcast_handler))
        .route("/api/goes", get(goes_handler))
        .route("/api/mrms-severe", get(mrms_severe_handler))
        .route("/api/probsevere", get(probsevere_handler))
        .route("/api/ground-reports", get(ground_reports_handler))
        .route("/api/mping", get(ground_reports_handler))
        .route("/api/ecmwf-upper-air", get(ecmwf_upper_air_handler))
        .route("/api/rrfs-3km", get(rrfs_3km_handler))
        .route("/api/ecmwf-aifs", get(ecmwf_aifs_handler))
        .route("/api/aifs-ens", get(ecmwf_aifs_ens_handler))
        .route("/api/aigfs", get(noaa_aigfs_handler))
        .route("/api/aigefs-ens", get(noaa_aigefs_ens_handler))
        .route("/api/nmme", get(noaa_nmme_handler))
        .route("/api/hrrr-subhourly", get(hrrr_subhourly_handler))
        .route("/api/radar/scans", get(radar_scans_handler))
        .route("/api/radar/sweep", get(radar_sweep_handler))
        .route("/api/radar/image/{filename}", get(radar_image_handler))
        .route("/api/verification", get(verification_handler))
        .route("/api/verification/storms", get(storm_verification_handler))
        .route("/api/about", get(about_handler))
        .route("/api/snapshot", get(snapshot_handler))
        .route("/api/push/vapid-key", get(push_vapid_key_handler))
        .layer(public_get_cors)
        .merge(post_routes)
        // Local-only admin routes sit OUTSIDE CORS so browser pages cannot read PII cross-origin
        .route("/api/admin/feedback", get(admin_feedback_list_handler))
        .route("/api/admin/traffic", get(admin_traffic_handler))
        // Ensure unmapped /api/* routes return JSON 404 instead of SPA index.html
        .route(
            "/api/{*rest}",
            any(|| async { (StatusCode::NOT_FOUND, Json(json!({ "error": "Not Found" }))) }),
        );

    // Serve built React frontend directly from Rust when frontend/dist exists (single autonomous server!)
    let frontend_dir = std::env::var("HEELER_FRONTEND_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../frontend/dist"));
    let index_file = frontend_dir.join("index.html");
    if index_file.exists() {
        info!("Serving production frontend static assets from {:?}", frontend_dir);
        let sw_path = frontend_dir.join("sw.js");
        let serve_dir = ServeDir::new(&frontend_dir).not_found_service(ServeFile::new(&index_file));
        app = app
            .route(
                "/sw.js",
                get(move || {
                    let sw_path = sw_path.clone();
                    async move {
                        match tokio::fs::read_to_string(&sw_path).await {
                            Ok(body) => (
                                StatusCode::OK,
                                [
                                    (header::CONTENT_TYPE, "application/javascript; charset=utf-8"),
                                    (header::CACHE_CONTROL, "no-cache, no-store, must-revalidate"),
                                ],
                                body,
                            )
                                .into_response(),
                            Err(_) => (StatusCode::SERVICE_UNAVAILABLE, "sw.js unavailable").into_response(),
                        }
                    }
                }),
            )
            .fallback_service(serve_dir);
    } else {
        info!("Frontend dist not found at {:?}; running API-only mode", frontend_dir);
    }

    // Apply body limit, timeout, origin auth, security headers, tracing, and gzip across BOTH /api/* and ALL static HTML/JS/CSS//sw.js routes!
    let app = app
        .layer(DefaultBodyLimit::max(16 * 1024))
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            Duration::from_secs(60),
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            origin_auth_middleware,
        ))
        .layer(middleware::from_fn(security_headers_middleware))
        .layer(
            TraceLayer::new_for_http().make_span_with(|req: &Request<axum::body::Body>| {
                // Zero-Tracker log hygiene: omit query strings (coordinates/towns) from HTTP trace spans
                tracing::info_span!(
                    "http_request",
                    method = %req.method(),
                    path = %req.uri().path()
                )
            }),
        )
        .layer(CompressionLayer::new())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&cfg.bind_addr).await?;
    info!(
        "Heeler Weather Network autonomous Rust server listening on http://{} (Ollama: {}, model: {})",
        cfg.bind_addr, cfg.ollama_url, cfg.primary_model
    );
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

/// Dedicated 5-minute background live-observation refresher (zero Open-Meteo or GPU quota):
/// - Fetches the full Arkansas + 6-border-state ASOS/AWOS mesh (~110+ active stations) from IEM
///   with strict 90-minute freshness QC so dead/stuck AWOS stations are never used.
/// - Pre-warms official api.weather.gov readings for core Arkansas hub stations so both city
///   readings and rural inverse-distance-weighted (IDW) blends stay fresh within 5 minutes 24/7.
fn spawn_live_obs_refresher(state: Arc<AppState>) {
    // Dedicated lightweight 10-min background refresher for AWS S3 1 km NSSL FLASH hydrology
    // (runs independently of the 5-min ASOS/NWS pre-warm loop so /api/rivers & /api/drought hydrate within ~10s of boot!)
    let flash_state = Arc::clone(&state);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(6)).await;
        loop {
            if let Err(e) = services::s3_nwp::fetch_flash_hydro_snapshot(&flash_state.cache, &flash_state.cfg.data_dir).await {
                warn!("Live NSSL FLASH 1km Hydrology S3 refresh failed: {}", e);
            }
            tokio::time::sleep(Duration::from_secs(600)).await;
        }
    });

    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(2)).await;
        let core_stations = [
            "KSRC", "KLIT", "KORK", "KFYV", "KJBR", "KCXW", "KCCA", "KHOT", "KFSM", "KTXK",
            "KELD", "KHRO",
        ];
        loop {
            let prev_mesh = state
                .cache
                .get_stale::<Vec<services::nws::DomainStationObs>>("domain_obs_mesh:v1");
            match services::nws::fetch_domain_station_mesh_with_prev(
                &state.http,
                prev_mesh.as_deref(),
            )
            .await
            {
                Ok(res) => {
                    let count = res.stations.len();
                    state.cache.set("domain_obs_mesh:v1", &res.stations, 600);
                    let hr_matched = services::verification::verify_hourly_against_live_mesh(
                        &state.cache,
                        &res.stations,
                    );
                    info!(
                        "Live 5-min ASOS/AWOS observation mesh refreshed: {} fresh AR + border stations ({} FAA, {}/{} ARDOT RWIS passed 6-gate QC, {} carried-forward, {} failed nets, {} hourly verifications matched).",
                        count,
                        res.faa_count,
                        res.rwis_passed,
                        res.rwis_passed + res.rwis_rejected,
                        res.carried_forward,
                        res.failed_networks,
                        hr_matched
                    );
                }
                Err(e) => {
                    warn!("Live 5-min ASOS/AWOS mesh refresh failed: {}", e);
                }
            }

            // Gently pre-warm core hub stations directly from api.weather.gov (5-min cache)
            for st in core_stations {
                if let Ok(obs) =
                    services::nws::fetch_latest_obs(&state.http, &state.cfg.nws_user_agent, st)
                        .await
                {
                    let key = format!("nws_obs:v1:{}", st);
                    state.cache.set(&key, &obs, 300);
                }
                tokio::time::sleep(Duration::from_millis(120)).await;
            }

            // Stagger the 4 five-minute Python workers cleanly (0s / 8s / 16s / 24s) so GOES, Nowcast,
            // RTMA, and MRMS never spike CPU/RAM simultaneously on 64 GB RAM!
            let goes_state = Arc::clone(&state);
            tokio::spawn(async move {
                if let Err(e) = services::goes::fetch_goes_snapshot(&goes_state.cache, &goes_state.cfg.data_dir).await {
                    warn!("Live 5-min GOES-19 satellite refresh failed: {}", e);
                }
            });

            let nc_state = Arc::clone(&state);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(8)).await;
                if let Err(e) = services::nowcast::fetch_radar_nowcast(&nc_state.cache, &nc_state.cfg.data_dir).await {
                    warn!("Live 5-min AI Radar Nowcast refresh failed: {}", e);
                }
            });

            let rtma_state = Arc::clone(&state);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(16)).await;
                if let Err(e) = services::s3_nwp::fetch_rtma_s3_snapshot(&rtma_state.cache, &rtma_state.cfg.data_dir).await {
                    warn!("Live RTMA 2.5km S3 refresh failed: {}", e);
                }
            });

            let mrms_state = Arc::clone(&state);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(24)).await;
                if let Err(e) = services::s3_nwp::fetch_mrms_severe_snapshot(&mrms_state.cache, &mrms_state.cfg.data_dir).await {
                    warn!("Live MRMS 1km Severe S3 refresh failed: {}", e);
                }
            });

            tokio::time::sleep(Duration::from_secs(300)).await; // 5-minute continuous live cadence
        }
    });
}

/// Autonomous 24/7 background scheduler:
/// - Keeps primary Arkansas hubs + alerts fresh every 15 minutes
/// - Refreshes spatial precipitation (1d/3d) & severe weather every 30 minutes
/// - Refreshes USDM drought & Arkansas Forestry wildfire/burn bans every 3 hours
fn spawn_autonomous_scheduler(state: Arc<AppState>) {
    tokio::spawn(async move {
        // 20s startup delay so HTTP binds cleanly & 5-min live obs/GOES/Nowcast refresher finishes first
        tokio::time::sleep(Duration::from_secs(20)).await;
        let mut tick_count: u64 = 0;

        loop {
            info!("Autonomous scheduler cycle #{} starting...", tick_count);

            // 0. Pre-warm Direct Zero-Quota Operational GRIB2 Feeds CONCURRENTLY across multi-core Ryzen workers:
            //    Wave A (4 independent origins in parallel): AWS NBM v4.3 (3h), AWS HRRR 3km (1h),
            //    NOMADS RRFS 3km (2h), ECMWF IFS Upper-Air (6h) — cuts wall time from ~105s to ~15–20s!
            //    Wave B (parallel follow-up): ECMWF AIFS 0.25° (6h, polite spacing after IFS) +
            //    15-Min HRRR Sub-Hourly Storm Arrival (30m storm-mode / 2h quiet).
            let (_, hrrr_res, _, _) = tokio::join!(
                services::s3_nwp::fetch_nbm_s3_snapshot(&state.cache, &state.cfg.data_dir),
                services::s3_nwp::fetch_hrrr_s3_snapshot(&state.cache, &state.cfg.data_dir),
                services::s3_nwp::fetch_rrfs_s3_snapshot(&state.cache, &state.cfg.data_dir),
                services::s3_nwp::fetch_ecmwf_s3_snapshot(&state.cache, &state.cfg.data_dir),
            );
            // Refresh live zero-quota NOAA USCRN Batesville 50cm soil & 5-min IR skin anchor (30m cache TTL)
            if let Some(uscrn) = services::road_weather::refresh_uscrn_batesville_obs(&state.http, &state.cache).await {
                let _ = services::verification::verify_uscrn_batesville_skin_now(&state.cache);
                info!(
                    "Live NOAA USCRN Batesville anchor active ({}): 50cm soil={:?}°F (anom={:+.2}°F), IR skin={:?}°F",
                    uscrn.valid_utc, uscrn.soil_50cm_f, uscrn.deep_soil_anomaly_f, uscrn.surface_skin_temp_f
                );
            }
            // Lock lead-archived 128x128 (16,384-pixel) Heeler + NBM daily forecast rasters before target days expire
            services::verification::archive_lead_locked_forecast_rasters(
                Some(&state.cache),
                &state.cfg.data_dir,
                Some(&state.ml_mos),
            );
            let active_convective = hrrr_res
                .as_ref()
                .map(|h| h.ar_peaks.mlcape_jkg >= 250 || h.ar_peaks.stp >= 0.3 || h.ar_peaks.uh25_max >= 20.0)
                .unwrap_or(false)
                || services::s3_nwp::get_cached_mrms_severe(&state.cache)
                    .map(|m| m.max_mesh_in >= 0.25 || m.max_azshear_0_2km_e3 >= 3.0)
                    .unwrap_or(false);
            if active_convective || tick_count % 4 == 0 {
                let _ = tokio::join!(
                    services::s3_nwp::fetch_ecmwf_aifs_snapshot(&state.cache, &state.cfg.data_dir),
                    services::s3_nwp::fetch_hrrr_subhf_snapshot(&state.cache, &state.cfg.data_dir),
                );
            } else {
                let _ = services::s3_nwp::fetch_ecmwf_aifs_snapshot(&state.cache, &state.cfg.data_dir).await;
            }
            // Hourly NOAA URMA 2.5km unconstrained reference analysis refresh (`s3://noaa-urma-pds`)
            if tick_count == 0 || tick_count % 4 == 2 {
                let _ = services::s3_nwp::fetch_urma_latest_snapshot(&state.cache, &state.cfg.data_dir).await;
            }
            if tick_count == 0 || tick_count % 8 == 2 {
                let _ = tokio::join!(
                    services::s3_nwp::fetch_ecmwf_aifs_ens_snapshot(&state.cache, &state.cfg.data_dir),
                    services::s3_nwp::fetch_noaa_aigfs_snapshot(&state.cache, &state.cfg.data_dir),
                    services::s3_nwp::fetch_noaa_aigefs_ens_snapshot(&state.cache, &state.cfg.data_dir),
                    services::s3_nwp::fetch_gefs_d48_snapshot(&state.cache, &state.cfg.data_dir),
                );
            }
            // Direct zero-quota DWD Open Data v1 (ICON 13km + 40m ICON-EPS 20km) & ECCC MSC Datamart
            // (RDPS 10km + GDPS 15km + 21m GEPS) — staggered politely across dedicated 3-hour ticks!
            if tick_count == 0 || tick_count % 12 == 5 {
                let _ = tokio::join!(
                    services::s3_nwp::fetch_dwd_icon_direct_snapshot(&state.cache, &state.cfg.data_dir),
                    services::s3_nwp::fetch_dwd_icon_eps_direct_snapshot(&state.cache, &state.cfg.data_dir),
                );
            }
            if tick_count == 0 || tick_count % 12 == 9 {
                let _ = tokio::join!(
                    services::s3_nwp::fetch_eccc_direct_snapshot(&state.cache, &state.cfg.data_dir),
                    services::s3_nwp::fetch_eccc_geps_direct_snapshot(&state.cache, &state.cfg.data_dir),
                );
            }
            if tick_count == 0 || tick_count % 32 == 1 {
                let _ = services::s3_nwp::fetch_noaa_nmme_snapshot(&state.cache, &state.cfg.data_dir).await;
            }

            // 1. Pre-warm ALL 43 Arkansas cities quota-safely into RAM-mapped SQLite:
            //    - Top 8 regional flagship hubs every 90 minutes (`tick % 6 == 0`)
            //    - Remaining 35 Arkansas cities in rotating batches of 6 per 15-min idle tick
            //      (keeps every Arkansas town instant `<15ms` while never bursting Open-Meteo!)
            {
                let (_, _, dp) = services::ai_analyst::arkansas_time_context();
                let (today_ct_iso, hour_ct) = {
                    let now_u = Utc::now();
                    let off = services::solar::us_central_offset_hours_utc(now_u);
                    let ct = now_u + chrono::Duration::hours(off as i64);
                    (ct.format("%Y-%m-%d").to_string(), chrono::Timelike::hour(&ct))
                };
                // Cover all 11 Facebook Morning Briefing regional hubs + Conway so fb-autoposter.py
                // hits warm cache cleanly every morning without cold-build timeouts.
                let flagship_hubs = [
                    "beebe-ar",
                    "little-rock-ar",
                    "fayetteville-ar",
                    "harrison-ar",
                    "fort-smith-ar",
                    "russellville-ar",
                    "jonesboro-ar",
                    "conway-ar",
                    "hot-springs-ar",
                    "pine-bluff-ar",
                    "texarkana-ar",
                    "el-dorado-ar",
                ];
                let om_cooling = services::ensemble::open_meteo_in_cooldown(&state.cache);
                if tick_count % 6 == 0 && !om_cooling {
                    for hub_id in flagship_hubs {
                        if services::ensemble::open_meteo_in_cooldown(&state.cache) {
                            break;
                        }
                        let key = format!("home:v4:{}:primary:{}", hub_id, dp);
                        if tick_count == 0
                            && state
                                .cache
                                .get_fresh::<HomeResponse>(&key)
                                .filter(|r| r.today.date == today_ct_iso)
                                .is_some()
                        {
                            continue;
                        }
                        let loc = find_location(Some(hub_id));
                        match build_home_forecast(&state, loc, false).await {
                            Ok(resp) => {
                                state.cache.set(&key, &resp, home_cache_ttl_secs(&resp, 5500));
                            }
                            Err(e) => warn!("Auto-refresh home({}) failed: {}", hub_id, e),
                        }
                        tokio::time::sleep(Duration::from_millis(350)).await;
                    }
                } else if (6..=21).contains(&hour_ct) && !om_cooling {
                    // Rotate remaining secondary Arkansas cities during daytime hours (6 AM–9 PM CT)
                    // in gentle batches of 4 with 6h home TTL so overnight hours burn zero Open-Meteo quota
                    // while all 12 flagship hubs stay warm 24/7 and secondary towns still build on-demand anytime.
                    let secondary_ar: Vec<LocationSpec> = domain_locations()
                        .into_iter()
                        .filter(|l| l.in_arkansas && !flagship_hubs.contains(&l.id.as_str()))
                        .collect();
                    if !secondary_ar.is_empty() {
                        const BATCH_SZ: usize = 4;
                        let non_flag_idx = tick_count.saturating_sub((tick_count / 6) + 1) as usize;
                        let start = (non_flag_idx * BATCH_SZ) % secondary_ar.len();
                        for offset in 0..BATCH_SZ.min(secondary_ar.len()) {
                            if services::ensemble::open_meteo_in_cooldown(&state.cache) {
                                break;
                            }
                            let loc = secondary_ar[(start + offset) % secondary_ar.len()].clone();
                            let key = format!("home:v4:{}:primary:{}", loc.id, dp);
                            if state
                                .cache
                                .get_fresh::<HomeResponse>(&key)
                                .filter(|r| r.today.date == today_ct_iso)
                                .is_some()
                            {
                                continue;
                            }
                            match build_home_forecast(&state, loc.clone(), false).await {
                                Ok(resp) => {
                                    state.cache.set(&key, &resp, home_cache_ttl_secs(&resp, 21_600));
                                }
                                Err(e) => warn!("Secondary pre-warm home({}) failed: {}", loc.id, e),
                            }
                            tokio::time::sleep(Duration::from_millis(350)).await;
                        }
                    }
                }
            }

            // 1.5 Pre-warm ALL 7 surrounding NEXRAD Level II radars concurrently across idle Ryzen CPU cores!
            //     KLZK (Central AR): 6 scans; KSRX/KNQA/KSHV/KSGF/KDGX/KPAH: 4 scans each.
            {
                let radar_plan: [(&str, u8); 7] = [
                    ("KLZK", 6),
                    ("KSRX", 4),
                    ("KNQA", 4),
                    ("KSHV", 4),
                    ("KSGF", 4),
                    ("KDGX", 4),
                    ("KPAH", 4),
                ];
                // Reuse shared `state.radar_sem` (12 slots on 32-thread Ryzen 9 5900XT)
                // During active convective storm mode, also pre-warm latest 2 Velocity & Specific Attenuation QPE
                // frames on primary AR storm domes (KLZK/KSRX/KNQA) so Dual-Pol clicks load in <15ms!
                let live_frz_km_opt = if active_convective {
                    let today_iso = (Utc::now() - chrono::Duration::hours(6))
                        .format("%Y-%m-%d")
                        .to_string();
                    extract_domain_freezing_level_ft(&state, 1, &today_iso)
                        .map(|ft| (ft as f64 * 0.0003048).clamp(0.0, 6.5))
                } else {
                    None
                };
                let mut radar_jobs = tokio::task::JoinSet::new();
                for (site_id, n_scans) in radar_plan {
                    let st_clone = Arc::clone(&state);
                    let storm_dualpol = active_convective && matches!(site_id, "KLZK" | "KSRX" | "KNQA");
                    radar_jobs.spawn(async move {
                        let Ok(list_val) = services::radar::list_level2_scans(&st_clone.http, site_id, n_scans).await else {
                            return;
                        };
                        st_clone.cache.set(&format!("radar_scans:{}:{}", site_id, n_scans), &list_val, 90);
                        // Also keep standard 6-frame key fresh for KLZK & other sites if queried with default 6
                        if n_scans == 6 {
                            st_clone.cache.set(&format!("radar_scans:{}:6", site_id), &list_val, 90);
                        }
                        if let Some(scans) = list_val.get("scans").and_then(|s| s.as_array()) {
                            let total_scans = scans.len();
                            for (s_idx, s) in scans.iter().enumerate() {
                                if let Some(sk) = s.get("scan_key").and_then(|k| k.as_str()) {
                                    let ckey = format!("radar:{}:reflectivity:1:{}", site_id, sk);
                                    if st_clone.cache.get_fresh::<Value>(&ckey).is_none() {
                                        let Ok(_p) = st_clone.radar_sem.acquire().await else {
                                            break;
                                        };
                                        if let Ok(r) = services::radar::render_level2_sweep(
                                            &st_clone.cfg.data_dir,
                                            site_id,
                                            "reflectivity",
                                            1,
                                            Some(sk),
                                            None,
                                            None,
                                        )
                                        .await
                                        {
                                            services::verification::log_qvp_scan_if_rapid_collapse(&st_clone.cache, site_id, &r);
                                            st_clone.cache.set(&ckey, &r, 7200);
                                        }
                                    }
                                    // Storm-mode Dual-Pol pre-warm on latest 2 scans of KLZK/KSRX/KNQA
                                    if storm_dualpol && s_idx + 2 >= total_scans {
                                        for (dp_prod, dp_frz) in [("velocity", None), ("qpe_ra", live_frz_km_opt)] {
                                            let fz_tag = dp_frz.map(|f| format!(":fz{:.1}", f)).unwrap_or_default();
                                            let dp_key = format!("radar:{}:{}:1{}:{}", site_id, dp_prod, fz_tag, sk);
                                            if st_clone.cache.get_fresh::<Value>(&dp_key).is_none() {
                                                let Ok(_p) = st_clone.radar_sem.acquire().await else {
                                                    break;
                                                };
                                                let dp_tw_m10 = dp_frz.map(|fz| (fz + 1.85).clamp(1.5, 9.5));
                                                if let Ok(r) = services::radar::render_level2_sweep(
                                                    &st_clone.cfg.data_dir,
                                                    site_id,
                                                    dp_prod,
                                                    1,
                                                    Some(sk),
                                                    dp_frz,
                                                    dp_tw_m10,
                                                )
                                                .await
                                                {
                                                    st_clone.cache.set(&dp_key, &r, 7200);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
                while radar_jobs.join_next().await.is_some() {}
            }

            // (AI 0–2 Hr NEXRAD Nowcast is already pre-warmed on a continuous 5-min cadence by spawn_live_obs_refresher)

            // Hourly SQLite expired-cache pruning & WAL truncation
            if tick_count % 4 == 0 {
                let pruned = state.cache.maintain();
                if pruned > 0 {
                    info!("Pruned {} expired kv_cache entries & checkpointed SQLite WAL.", pruned);
                }
            }

            // 2. Stagger heavy Open-Meteo & NOAA jobs across the 12-tick (3-hour) cycle
            //    so multi-model bursts never collide on tick % 12 == 0 and trigger Open-Meteo 429 cooldowns.
            //    Slot map (15-min ticks):
            //      tick % 6 == 0 (0, 6): Top 8 regional Arkansas hubs
            //      tick % 12 == 1 (or startup cold miss): Native 3 km REFS + Spatial Precip (1d/3d/7d)
            //      tick % 2 == 1 (every 30 min: 1, 3, 5, 7, 9, 11, or startup cold miss): Severe Day 1–3
            //        (zero extra Open-Meteo/NOMADS/IEM/UCAR calls — all sit behind 2–3h SQLite caches)
            //      tick % 12 == 3 (or startup cold miss): Extended Severe Days 4–8 (every 3h)
            //      tick % 12 == 5 (or startup cold miss): Long Range Days 6–14 + 12h Seasonal Outlook
            //      tick % 12 == 7 (or startup cold miss): Drought + Wildfire/Burn Bans
            //      tick % 6 == 4 (4, 10): Verification cycle (every 6h via verification_last_run:v1)
            let (_, _, dp) = services::ai_analyst::arkansas_time_context();

            if tick_count == 0 || tick_count % 12 == 1 {
                // Pre-warm native 3 km NOAA REFS (14-member storm-scale ensemble) before Precip & Severe;
                // because Severe Day 1–3 runs immediately below on every odd tick (`tick % 2 == 1`),
                // any newly arrived REFS cycle is automatically picked up on this exact tick.
                let _ = services::refs::fetch_refs_3km_snapshot(&state.cache, &state.cfg.data_dir)
                    .await;
                if !(tick_count == 0 && services::ensemble::open_meteo_in_cooldown(&state.cache)) {
                    for (tf, ptype) in [
                        ("1d", "all"),
                        ("3d", "all"),
                        ("7d", "all"),
                        ("3d", "snow"),
                        ("3d", "ice"),
                    ] {
                        let key = format!("precip:v2:{}:{}:false:{}", tf, ptype, dp);
                        if tick_count == 0
                            && (state.cache.get_fresh::<Value>(&key).is_some()
                                || state.cache.get_stale::<Value>(&key).is_some())
                        {
                            continue;
                        }
                        if let Ok(p) = build_precip_response(&state, tf, ptype, false).await {
                            state.cache.set(&key, &p, 10900);
                        }
                    }
                }
                // Pre-warm zero-quota Freezing Fog & Surface Visibility maps (`1d` & `3d`) outside the Open-Meteo
                // cooldown gate so users get instant cached responses backed by live HRRR/NBM/METAR/GOES data.
                for tf_fz in ["1d", "3d"] {
                    let key_fz = format!("precip:v2:{}:fzfg:false:{}", tf_fz, dp);
                    if let Ok(p_fz) = build_precip_response(&state, tf_fz, "fzfg", false).await {
                        let ttl_fz = if p_fz.meta.source_mode == "heeler_ai"
                            && p_fz.meta.models_used.iter().any(|m| m.contains("HRRR") || m.contains("NBM"))
                        {
                            600
                        } else {
                            180
                        };
                        state.cache.set(&key_fz, &p_fz, ttl_fz);
                    }
                }
                if tick_count == 0 {
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
            }

            // Refresh Severe Weather Day 1–3 every 30 minutes (`tick % 2 == 1`) so SPC upgrades,
            // hourly HRRR 3 km runs, 30-min sub-hourly arrival shifts, and REFS cycles propagate promptly.
            if (tick_count == 0 && !services::ensemble::open_meteo_in_cooldown(&state.cache))
                || tick_count % 2 == 1
            {
                let d1_iso = resolve_spc_day1_base_date(&state).await.format("%Y-%m-%d").to_string();
                for sev_day in [1u8, 2u8, 3u8] {
                    let sev_key = format!("severe:v5:day{}:false:{}:{}", sev_day, d1_iso, dp);
                    let has_cached = state.cache.get_fresh::<Value>(&sev_key).is_some()
                        || state.cache.get_stale::<Value>(&sev_key).is_some();
                    if !(tick_count == 0 && has_cached) {
                        if let Ok(s) = build_severe_response(&state, sev_day, false).await {
                            state.cache.set(&sev_key, &s, 1800);
                        }
                    }
                }
                if tick_count == 0 {
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
            }

            // Extended Severe Days 4–8 refreshes every 3 hours (`tick % 12 == 3`)
            if (tick_count == 0 && !services::ensemble::open_meteo_in_cooldown(&state.cache))
                || tick_count % 12 == 3
            {
                let d1_iso = resolve_spc_day1_base_date(&state).await.format("%Y-%m-%d").to_string();
                let ext_key = format!("severe_extended:v6:false:{}:{}", d1_iso, dp);
                let has_ext_cached = state.cache.get_fresh::<Value>(&ext_key).is_some()
                    || state.cache.get_stale::<Value>(&ext_key).is_some();
                if !(tick_count == 0 && has_ext_cached) {
                    if let Ok(ext) = build_severe_extended_response(&state, false).await {
                        state.cache.set(&ext_key, &ext, 10900);
                    }
                }
                if tick_count == 0 {
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
            }

            if (tick_count == 0 && !services::ensemble::open_meteo_in_cooldown(&state.cache))
                || tick_count % 12 == 5
            {
                // Pre-warm the 6-hour Long Range Pattern Outlook (Days 6–14) for top Arkansas hubs
                for lr_hub in ["beebe-ar", "little-rock-ar", "fayetteville-ar"] {
                    let lr_loc = find_location(Some(lr_hub));
                    let lr_stale_key = format!(
                        "long_range_latest:v7:{:.2}:{:.2}",
                        (lr_loc.lat / 0.15).round() * 0.15,
                        (lr_loc.lon / 0.15).round() * 0.15
                    );
                    if tick_count == 0
                        && (state.cache.get_fresh::<models::LongRangeResponse>(&lr_stale_key).is_some()
                            || state.cache.get_stale::<models::LongRangeResponse>(&lr_stale_key).is_some())
                    {
                        continue;
                    }
                    if let Ok(resp) = services::long_range::build_long_range_outlook(
                        &state.http,
                        &state.cfg,
                        &state.cache,
                        &state.rag,
                        &lr_loc,
                        false,
                    )
                    .await
                    {
                        state.cache.set(&lr_stale_key, &resp, 86_400);
                    }
                }
                // Pre-warm the 12-hour 1-Month (NMME+EC46+SEAS5) & 3-Month (NMME+SEAS5) Seasonal Outlook
                if state
                    .cache
                    .get_fresh::<models::SeasonalOutlookResponse>("seasonal_outlook:v5:sim0")
                    .map(|s| s.one_month.member_count == 0 || s.three_month.member_count == 0)
                    .unwrap_or(true)
                {
                    if let Ok(seas) = services::long_range::build_seasonal_outlook(
                        &state.http,
                        &state.cfg,
                        &state.cache,
                        &state.rag,
                        false,
                    )
                    .await
                    {
                        if seas.one_month.member_count > 0 || seas.three_month.member_count > 0 {
                            state.cache.set("seasonal_latest:v3", &seas, 172_800);
                        }
                    }
                }
            }

            // 3. Refresh Drought & Arkansas Forestry Wildfire/Burn Bans every 3 hours (dedicated slot)
            if tick_count == 0 || tick_count % 12 == 7 {
                if !(tick_count == 0 && state.cache.get_fresh::<Value>("drought").is_some()) {
                    if let Ok(dr) =
                        services::drought::fetch_drought_map(&state.http, &state.cfg.nws_user_agent)
                            .await
                    {
                        state.cache.set("drought", &dr, 3600 * 6);
                    }
                }
                if !(tick_count == 0 && state.cache.get_fresh::<Value>("wildfire").is_some()) {
                    if let Ok(wf) = services::wildfire::fetch_wildfire_and_burn_bans(
                        &state.http,
                        &state.cfg.nws_user_agent,
                        &state.cfg.data_dir,
                    )
                    .await
                    {
                        state.cache.set("wildfire", &wf, 3600 * 4);
                    }
                }
            }

            // 4. Head-to-head Arkansas ASOS verification & Day 1–3 forecast logging every 6 hours
            //    on dedicated off-peak slot (tick % 6 == 4: ticks 4, 10, 16, 22) so it never collides
            //    with Hubs, Precip, Severe, or Long-Range Open-Meteo fetches.
            if state.cache.get_fresh::<bool>("verification_last_run:v1").is_none()
                && (tick_count % 6 == 4)
            {
                let (obs_saved, fcsts_saved, spatial_px) = services::verification::run_verification_cycle(
                    &state.http,
                    &state.cache,
                    &state.cfg.nws_user_agent,
                    Some(&state.ml_mos),
                )
                .await;
                if fcsts_saved >= 100 {
                    state.cache.set("verification_last_run:v1", &true, 42000);
                } else {
                    // Partial run (e.g. Open-Meteo cooldown); retry automatically after cooldown clears
                    state.cache.set("verification_last_run:v1", &true, 1800);
                }
                info!(
                    "Verification cycle complete: {} AR_ASOS observations saved, {} Day 1–3 forecasts logged, {} 2.5km URMA/MRMS spatial pixels scored.",
                    obs_saved, fcsts_saved, spatial_px
                );
                if let Ok(mut guard) = state.last_verification_run.write() {
                    *guard = Some(Utc::now().to_rfc3339());
                }
            }

            if let Ok(mut guard) = state.last_auto_refresh.write() {
                *guard = Some(Utc::now().to_rfc3339());
            }
            info!("Autonomous scheduler cycle #{} complete.", tick_count);

            tick_count = tick_count.wrapping_add(1);
            tokio::time::sleep(Duration::from_secs(900)).await; // 15-minute autonomous cadence
        }
    });
}

async fn get_cached_ollama_health(state: &AppState) -> (bool, Vec<String>) {
    let now = Utc::now().timestamp();
    if let Ok(g) = state.ollama_health_cache.read() {
        if g.0 > 0 && now - g.0 <= 15 {
            return (g.1, g.2.clone());
        }
    }
    let (online, models) = services::ai_analyst::check_ollama_health(&state.http, &state.cfg).await;
    if let Ok(mut g) = state.ollama_health_cache.write() {
        *g = (now, online, models.clone());
    }
    (online, models)
}

async fn health_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let (ollama_online, models) = get_cached_ollama_health(&state).await;
    let last_refresh = state.last_auto_refresh.read().ok().and_then(|g| g.clone());
    Json(json!({
        "status": "ok",
        "service": "heeler-weather-backend-rs",
        "ollama_online": ollama_online,
        "ollama_models": models,
        "primary_parallel_slots": state.cfg.ollama_primary_slots,
        "surge_worker_configured": state.cfg.ollama_surge_url.is_some(),
        "surge_model": state.cfg.surge_model,
        "failover_mode": if ollama_online { "heeler_ai" } else { "nws_failover" },
        "autonomous_scheduler": true,
        "last_auto_refresh": last_refresh,
        "timestamp": Utc::now().to_rfc3339()
    }))
}

async fn alerts_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cache_key = "alerts:domain:v2";
    if let Some(cached) = state.cache.get_fresh::<Value>(cache_key) {
        return (StatusCode::OK, Json(cached));
    }
    let default_loc = find_location(Some("beebe-ar"));
    match services::nws::fetch_domain_alerts(&state.http, &state.cfg.nws_user_agent, &default_loc)
        .await
    {
        Ok(alerts) => {
            let polygon_count = alerts.iter().filter(|a| a.geometry.is_some()).count();
            let payload = json!({
                "alerts": alerts,
                "polygon_count": polygon_count,
                "fetched_at": Utc::now().to_rfc3339(),
            });
            state.cache.set(cache_key, &payload, 90);
            (StatusCode::OK, Json(payload))
        }
        Err(e) => {
            if let Some(stale) = state.cache.get_stale::<Value>(cache_key) {
                return (StatusCode::OK, Json(stale));
            }
            warn!("GET /api/alerts returning 502 Bad Gateway (no stale cache available): {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "NWS alerts are temporarily unavailable."})),
            )
        }
    }
}

async fn storm_reports_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cache_key = "spc_storm_reports:v1";
    if let Some(cached) = state.cache.get_fresh::<Value>(cache_key) {
        return (StatusCode::OK, Json(cached));
    }
    match services::extras::fetch_spc_storm_reports(&state.http, &state.cfg.nws_user_agent).await {
        Ok(resp) => {
            let val = json!(resp);
            state.cache.set(cache_key, &val, 180);
            (StatusCode::OK, Json(val))
        }
        Err(e) => {
            if let Some(stale) = state.cache.get_stale::<Value>(cache_key) {
                return (StatusCode::OK, Json(stale));
            }
            warn!("GET /api/storm-reports returning 502 Bad Gateway (no stale cache available): {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "SPC storm reports are temporarily unavailable."})),
            )
        }
    }
}

async fn rivers_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let cache_key = "nwps_rivers:v2";
    if let Some(mut cached) = state.cache.get_fresh::<models::RiversResponse>(cache_key) {
        cached.flash_hydro = services::s3_nwp::get_cached_flash_hydro(&state.cache);
        return (StatusCode::OK, Json(json!(cached)));
    }
    match services::extras::fetch_nwps_river_gauges(&state.http, &state.cfg.nws_user_agent).await {
        Ok(mut resp) => {
            state.cache.set(cache_key, &resp, 900);
            resp.flash_hydro = services::s3_nwp::get_cached_flash_hydro(&state.cache);
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            if let Some(mut stale) = state.cache.get_stale::<models::RiversResponse>(cache_key) {
                stale.flash_hydro = services::s3_nwp::get_cached_flash_hydro(&state.cache);
                return (StatusCode::OK, Json(json!(stale)));
            }
            warn!("GET /api/rivers returning 502 Bad Gateway (no stale cache available): {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "NOAA NWPS river gauges are temporarily unavailable."})),
            )
        }
    }
}

async fn aqi_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<AqiQuery>,
) -> impl IntoResponse {
    let lat = q.lat.filter(|v| v.is_finite()).unwrap_or(35.0864).clamp(32.0, 37.5);
    let lon = q.lon.filter(|v| v.is_finite()).unwrap_or(-91.9043).clamp(-96.0, -88.5);
    match services::extras::fetch_air_quality(&state.http, &state.cache, lat, lon).await {
        Ok(resp) => (StatusCode::OK, Json(json!(resp))),
        Err(e) => {
            warn!(
                "GET /api/aqi?lat={:.3}&lon={:.3} returning 502 Bad Gateway (EPA AirNow & Open-Meteo AQI unavailable): {}",
                lat, lon, e
            );
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "Air quality feed is temporarily unavailable."})),
            )
        }
    }
}

async fn locations_handler() -> impl IntoResponse {
    (
        [(header::CACHE_CONTROL, "public, max-age=86400")],
        Json(json!({
            "default_id": config::DEFAULT_LOCATION_ID,
            "domain_bbox": {
                "min_lat": config::BORDER_RING_MIN_LAT,
                "max_lat": config::BORDER_RING_MAX_LAT,
                "min_lon": config::BORDER_RING_MIN_LON,
                "max_lon": config::BORDER_RING_MAX_LON,
            },
            "locations": domain_locations()
        })),
    )
}

async fn geo_hint_handler() -> impl IntoResponse {
    // Production Cloudflare Edge Worker handles /api/geo-hint via request.cf;
    // local dev/direct loopback cleanly returns in_domain=false.
    (
        [(header::CACHE_CONTROL, "no-cache, no-store, must-revalidate")],
        Json(json!({ "in_domain": false })),
    )
}

async fn domain_geojson_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/json; charset=utf-8"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        state.domain_geojson_bytes.clone(),
    )
}

async fn home_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HomeQuery>,
) -> impl IntoResponse {
    // Only allow cache-bypass / failover simulation from authenticated local loopback admin calls
    let is_local_admin = is_authorized_local_admin(&state, peer.ip(), &headers);
    let allow_force_refresh = is_local_admin && q.force_refresh;
    let allow_simulate_down = is_local_admin && q.simulate_ai_down;

    // Resolve either arbitrary clicked/searched (lat, lon) or named hub ID.
    // Keep trusted NWS name/county during AI briefing & shared cache write (prevents prompt/cache poisoning),
    // and overlay caller-requested town label ONLY on the returned response.
    let (loc, req_name, req_county, req_lat, req_lon) = if let (Some(lat), Some(lon)) = (q.lat, q.lon) {
        if !lat.is_finite() || !lon.is_finite() || !point_in_extended_domain(lat, lon) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": "Selected coordinates are outside the Arkansas + 125-mile forecast domain."
                })),
            );
        }
        let mut resolved = services::nws::resolve_point_location(
            &state.http,
            &state.cache,
            &state.cfg.nws_user_agent,
            lat,
            lon,
        )
        .await;
        resolved.lat = lat;
        resolved.lon = lon;
        let overlay_name = sanitize_place_label(q.label.as_deref()).unwrap_or_else(|| resolved.name.clone());
        let overlay_county = sanitize_place_label(q.county.as_deref()).unwrap_or_else(|| resolved.county.clone());
        (resolved, overlay_name, overlay_county, lat, lon)
    } else {
        let l = find_location(q.location.as_deref());
        let rn = l.name.clone();
        let rc = l.county.clone();
        let rla = l.lat;
        let rlo = l.lon;
        (l, rn, rc, rla, rlo)
    };

    let mode_tag = if allow_simulate_down {
        "failover"
    } else {
        "primary"
    };
    let (_, _, dp) = services::ai_analyst::arkansas_time_context();
    let today_ct_iso = {
        let now_u = Utc::now();
        let off = services::solar::us_central_offset_hours_utc(now_u);
        (now_u + chrono::Duration::hours(off as i64))
            .format("%Y-%m-%d")
            .to_string()
    };
    let cache_key = format!("home:v4:{}:{}:{}", loc.id, mode_tag, dp);
    let prefix_key = format!("home:v4:{}:{}:", loc.id, mode_tag);

    if !allow_force_refresh {
        // Gate FRESH cache hits on `today.date == today_ct_iso` so `dp = "night"` (21:00–04:59 CT)
        // never serves yesterday's 7-day cards after midnight!
        if let Some(mut cached) = state
            .cache
            .get_fresh::<HomeResponse>(&cache_key)
            .filter(|r| r.today.date == today_ct_iso)
        {
            // Preserve the exact searched town name, county, and coordinates before live 5-min obs overlay
            cached.location.name = req_name;
            cached.location.county = req_county;
            cached.location.lat = req_lat;
            cached.location.lon = req_lon;
            refresh_live_current_conditions(&state, &mut cached).await;
            cached.nwp_nowcast_base = None;
            return (StatusCode::OK, Json(json!(cached)));
        }

        // Stale-While-Revalidate (SWR): if we have a cached forecast for this location (<12h old,
        // including the immediately preceding daypart across midnight/morning flips), serve it
        // instantaneously with fresh 5-min live temperatures & alerts while refreshing in a
        // detached background task that cannot be canceled if the client disconnects!
        if !allow_simulate_down {
            let swr_hit = state
                .cache
                .get_stale_with_age::<HomeResponse>(&cache_key)
                .or_else(|| state.cache.get_latest_by_prefix_with_age::<HomeResponse>(&prefix_key))
                .filter(|(resp, age)| *age <= 43_200 && resp.today.date == today_ct_iso);
            if let Some((mut stale, _)) = swr_hit {
                let should_spawn = state
                    .home_inflight
                    .lock()
                    .map(|mut set| set.insert(cache_key.clone()))
                    .unwrap_or(false);
                if should_spawn {
                    if let Ok(permit) = Arc::clone(&state.swr_sem).try_acquire_owned() {
                        let bg_state = Arc::clone(&state);
                        let bg_key = cache_key.clone();
                        let bg_loc = loc.clone();
                        tokio::spawn(async move {
                            let _permit = permit;
                            let _guard = InflightGuard {
                                state: Arc::clone(&bg_state),
                                key: bg_key.clone(),
                            };
                            match build_home_forecast(&bg_state, bg_loc, false).await {
                                Ok(resp) => {
                                    bg_state.cache.set(&bg_key, &resp, home_cache_ttl_secs(&resp, 3600));
                                }
                                Err(e) => {
                                    warn!("Background SWR refresh for {} failed: {}", bg_key, e);
                                }
                            }
                        });
                    } else if let Ok(mut set) = state.home_inflight.lock() {
                        set.remove(&cache_key);
                    }
                }
                stale.location.name = req_name;
                stale.location.county = req_county;
                stale.location.lat = req_lat;
                stale.location.lon = req_lon;
                refresh_live_current_conditions(&state, &mut stale).await;
                stale.nwp_nowcast_base = None;
                return (StatusCode::OK, Json(json!(stale)));
            }
        }
    }

    // Throttle & bound uncached arbitrary-coordinate cold builds (prevents grid-key DoS against NWS/Ollama/SQLite)
    if loc.id.starts_with("pt-")
        && !state.rate_limiter.check_and_record_with_trust(
            &headers,
            peer.ip(),
            has_valid_origin_secret(&state, &headers),
            "home_cold",
            30,
            60,
        )
    {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": "Too many custom-point forecast requests. Please wait a moment."})),
        );
    }
    let cold_permit = match Arc::clone(&state.home_cold_sem).try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            if let Some(mut stale) = state.cache.get_stale::<HomeResponse>(&cache_key) {
                stale.location.name = req_name;
                stale.location.county = req_county;
                stale.location.lat = req_lat;
                stale.location.lon = req_lon;
                refresh_live_current_conditions(&state, &mut stale).await;
                stale.nwp_nowcast_base = None;
                return (StatusCode::OK, Json(json!(stale)));
            }
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "Forecast engine is temporarily busy. Please retry in a few seconds."})),
            );
        }
    };

    // Run cold builds inside a detached task so even if a mobile user taps Refresh mid-load,
    // the forecast finishes writing to SQLite and the immediate retry returns in ~0.25s!
    let base_ttl = if allow_simulate_down { 300 } else { 3600 };
    let build_state = Arc::clone(&state);
    let build_key = cache_key.clone();
    let build_loc = loc.clone();
    let build_handle = tokio::spawn(async move {
        let _permit = cold_permit;
        let res = build_home_forecast(&build_state, build_loc, allow_simulate_down).await;
        if let Ok(ref resp) = res {
            let eff_ttl = if allow_simulate_down {
                300
            } else {
                home_cache_ttl_secs(resp, base_ttl)
            };
            build_state.cache.set(&build_key, resp, eff_ttl);
        }
        res
    });

    match build_handle.await {
        Ok(Ok(mut resp)) => {
            resp.location.name = req_name;
            resp.location.county = req_county;
            resp.location.lat = req_lat;
            resp.location.lon = req_lon;
            resp.nwp_nowcast_base = None;
            (StatusCode::OK, Json(json!(resp)))
        }
        Ok(Err(err)) => {
            if let Some(mut stale) = state.cache.get_stale::<HomeResponse>(&cache_key) {
                stale.location.name = req_name;
                stale.location.county = req_county;
                stale.location.lat = req_lat;
                stale.location.lon = req_lon;
                refresh_live_current_conditions(&state, &mut stale).await;
                stale.nwp_nowcast_base = None;
                return (StatusCode::OK, Json(json!(stale)));
            }
            warn!("GET /api/home forecast build failed: {}", err);
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "Forecast services are temporarily unavailable. Please try again in a moment."})),
            )
        }
        Err(join_err) => {
            warn!("GET /api/home background task join error: {}", join_err);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": "Forecast service encountered an internal error. Please retry."})),
            )
        }
    }
}

/// Recomputes live physical Liljegren et al. (2008) / Kong & Huber (2024) outdoor WBGT (°F)
/// against current observed temperature, dewpoint, wind, sky cover, pressure, and real-time solar elevation
/// so cached `/api/home` hits NEVER display a 6-hour-old morning or afternoon WBGT!
fn refresh_liljegren_wbgt(
    current: &mut models::CurrentConditions,
    loc: &LocationSpec,
    today_high_max_f: i32,
    ndfd_fallback: Option<f64>,
) {
    if current.temp_f < 72.0 && today_high_max_f < 78 {
        current.wbgt_f = None;
        current.wbgt_source = None;
        return;
    }
    let solar_elev = services::solar::solar_elevation_deg_utc(loc.lat, loc.lon, Utc::now());
    let cond_lc = current.condition.to_ascii_lowercase();
    // Check "partly" BEFORE "cloudy" so "Partly Cloudy" maps to 45% sky cover (not 75%!)
    let est_cloud_pct = if cond_lc.contains("overcast")
        || cond_lc.contains("rain")
        || cond_lc.contains("storm")
        || cond_lc.contains("fog")
        || cond_lc.contains("mist")
        || cond_lc.contains("drizzle")
        || cond_lc.contains("shower")
    {
        90.0
    } else if cond_lc.contains("partly") {
        45.0
    } else if cond_lc.contains("mostly cloudy") || cond_lc.contains("cloudy") {
        75.0
    } else if cond_lc.contains("haze") || cond_lc.contains("smoke") {
        40.0
    } else if cond_lc.contains("mostly clear") || cond_lc.contains("mostly sunny") {
        20.0
    } else {
        10.0
    };
    if let Some(lilj_f) = services::wbgt::compute_liljegren_wbgt_f(
        current.temp_f,
        current.dewpoint_f,
        current.wind_mph,
        solar_elev,
        est_cloud_pct,
        current.pressure_hpa.unwrap_or(1013.25),
        true,
    ) {
        current.wbgt_f = Some(lilj_f);
        current.wbgt_source = Some("Liljegren Physical Energy Balance".into());
    } else if let Some(fb) = ndfd_fallback {
        current.wbgt_f = Some(fb);
        current.wbgt_source = Some("NOAA NDFD Grid".into());
    }
}

/// Overlays a live ASOS/AWOS (or rural spatially interpolated) observation onto a HomeResponse
/// (zero Open-Meteo/AI quota) so current temp, feels-like, dewpoint, wind, station label, and
/// today's high/low stay fresh within ~5 minutes even while the 7-day forecast remains cached.
fn apply_live_obs_overlay(
    resp: &mut HomeResponse,
    obs: &services::nws::NwsObs,
    station_label: Option<&str>,
) {
    let Some(live_temp_f) = obs.temp_f else {
        return;
    };

    // Never overwrite a newer observation with an older cached observation unless switching to a rural blend.
    let label_changed = station_label
        .map(|lbl| !lbl.eq_ignore_ascii_case(&resp.current.observation_station))
        .unwrap_or(false);
    let existing_ts = resp
        .current
        .observed_at
        .as_deref()
        .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
        .map(|dt| dt.timestamp());
    let incoming_ts = obs
        .observed_at
        .as_deref()
        .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
        .map(|dt| dt.timestamp());
    if !label_changed {
        if let (Some(old_t), Some(new_t)) = (existing_ts, incoming_ts) {
            if new_t < old_t {
                return;
            }
        }
    }

    let rh = obs.humidity_pct.unwrap_or(resp.current.humidity_pct);
    let wind_mph = obs.wind_mph.unwrap_or(resp.current.wind_mph).max(0.0);
    let dew_f = obs
        .dewpoint_f
        .unwrap_or_else(|| services::ensemble::compute_dewpoint_f(live_temp_f, rh as f64))
        .min(live_temp_f);
    let feels_f = services::ensemble::compute_feels_like_f(live_temp_f, rh as f64, wind_mph);

    resp.current.temp_f = (live_temp_f * 10.0).round() / 10.0;
    resp.current.feels_like_f = (feels_f * 10.0).round() / 10.0;
    resp.current.humidity_pct = rh;
    resp.current.dewpoint_f = (dew_f * 10.0).round() / 10.0;
    resp.current.wind_mph = (wind_mph * 10.0).round() / 10.0;
    if let Some(ref wd) = obs.wind_dir {
        resp.current.wind_dir = wd.clone();
    }
    if let Some(ref desc) = obs.description {
        resp.current.condition = desc.clone();
    }
    if let Some(lbl) = station_label {
        resp.current.observation_station = lbl.to_string();
    }
    if obs.observed_at.is_some() {
        resp.current.observed_at = obs.observed_at.clone();
    }
    if let Some(p_inhg) = obs.pressure_inhg.filter(|v| (27.5..=31.5).contains(v)) {
        let r_inhg = (p_inhg * 100.0).round() / 100.0;
        resp.current.pressure_inhg = Some(r_inhg);
        resp.current.pressure_hpa = Some((r_inhg * 33.8638866667 * 10.0).round() / 10.0);
    }
    if let Some(vis) = obs.visibility_mi.filter(|v| v.is_finite() && (0.0..=20.0).contains(v)) {
        resp.current.visibility_mi = Some((vis * 100.0).round() / 100.0);
    }
    if obs.freezing_fog && live_temp_f <= 34.0 {
        resp.current.condition = "Freezing Fog".into();
        let live_pct = resp.current.freezing_fog_pct.unwrap_or(0).max(90);
        resp.current.freezing_fog_pct = Some(live_pct);
        resp.current.freezing_fog_label = Some("Freezing Fog Reported".into());
        let sync_day_fz = |day: &mut models::DailyForecast| {
            day.freezing_fog_pct = Some(day.freezing_fog_pct.unwrap_or(0).max(live_pct));
            day.freezing_fog_label = Some("Freezing Fog Reported".into());
            if let Some(v) = resp.current.visibility_mi {
                day.min_visibility_mi = Some(day.min_visibility_mi.map(|cur| cur.min(v)).unwrap_or(v));
            }
        };
        sync_day_fz(&mut resp.today);
        if let Some(first_day) = resp.weekly.first_mut() {
            if first_day.date == resp.today.date {
                sync_day_fz(first_day);
            }
        }
    } else if live_temp_f > 33.5 || obs.visibility_mi.map(|v| v >= 5.0).unwrap_or(false) {
        resp.current.freezing_fog_pct = None;
        resp.current.freezing_fog_label = None;
        if resp.current.condition.eq_ignore_ascii_case("Freezing Fog") {
            if live_temp_f > 33.5 && obs.visibility_mi.map(|v| v <= 1.0).unwrap_or(false) {
                resp.current.condition = "Fog".into();
            } else {
                resp.current.condition = resp
                    .hourly
                    .iter()
                    .find(|h| !h.condition.eq_ignore_ascii_case("Freezing Fog"))
                    .map(|h| h.condition.clone())
                    .unwrap_or_else(|| "Clear".into());
            }
        }
    } else if resp.current.freezing_fog_label.as_deref() == Some("Freezing Fog Reported") {
        let fallback_pct = resp
            .hourly
            .first()
            .and_then(|h| h.freezing_fog_pct)
            .filter(|&p| p >= 15);
        resp.current.freezing_fog_pct = fallback_pct;
        resp.current.freezing_fog_label = fallback_pct
            .and_then(|p| services::ensemble::freezing_fog_tier_label(p, false));
        if fallback_pct.unwrap_or(0) < 55 && resp.current.condition.eq_ignore_ascii_case("Freezing Fog") {
            resp.current.condition = resp
                .hourly
                .iter()
                .find(|h| !h.condition.eq_ignore_ascii_case("Freezing Fog"))
                .map(|h| h.condition.clone())
                .unwrap_or_else(|| "Mostly Cloudy".into());
        }
    }

    // Keep Today's High/Low anchored to live observed temperature so bounds never contradict outside reality.
    let ot_i = live_temp_f.round() as i32;
    let anchor_day = |day: &mut models::DailyForecast| {
        if day.high_max_f < ot_i {
            day.high_max_f = ot_i;
            day.high_min_f = day.high_min_f.min(day.high_max_f - 1);
        }
        if day.low_min_f > ot_i {
            day.low_min_f = ot_i;
            day.low_max_f = day.low_max_f.max(day.low_min_f + 1);
        }
    };
    anchor_day(&mut resp.today);
    if let Some(first_day) = resp.weekly.first_mut() {
        anchor_day(first_day);
    }
    refresh_liljegren_wbgt(&mut resp.current, &resp.location, resp.today.high_max_f, None);
}

/// Resolves the best live current observation for any city or rural point in Arkansas + 50-mile buffer:
/// - Uses the 5-minute 110+ station statewide FAA ASOS/AWOS mesh + live api.weather.gov verification.
/// - Within 4 mi of an active FAA ASOS/AWOS station -> direct airport ground-truth reading (with outlier guard).
/// - Beyond 4 mi -> graduated multi-station blend combining FAA ASOS/AWOS + NOAA NCEI USCRN Batesville
///   + strictly 6-gate QC-vetted Arkansas CWOP citizen stations (capped <= 45% vote, FAA-only wind)
///   + 2.5km NBM/HRRR terrain adjustment.
async fn resolve_live_obs_for_location(
    state: &Arc<AppState>,
    loc: &LocationSpec,
    model_local_temp_f: Option<f64>,
    model_local_wind_mph: Option<f64>,
) -> Option<(services::nws::NwsObs, String)> {
    let mesh = state
        .cache
        .get_fresh::<Vec<services::nws::DomainStationObs>>("domain_obs_mesh:v1")
        .or_else(|| {
            state
                .cache
                .get_stale::<Vec<services::nws::DomainStationObs>>("domain_obs_mesh:v1")
        });

    let rtma_temp_f = services::s3_nwp::get_cached_rtma_s3(&state.cache)
        .and_then(|r| r.sample_point(loc.lat, loc.lon))
        .map(|(t, _)| t);
    let effective_model_temp_f = match (rtma_temp_f, model_local_temp_f) {
        (Some(rt), Some(mt)) => Some(((rt * 0.65 + mt * 0.35) * 10.0).round() / 10.0),
        (Some(rt), None) => Some(rt),
        (None, mt) => mt,
    };

    if let Some(ref stations) = mesh {
        if !stations.is_empty() {
            // Find the geographically closest active official FAA ASOS/AWOS station (strictly excluding RWIS/CWOP!)
            let (d_faa, closest_id) = stations
                .iter()
                .filter(|s| s.kind == services::nws::StationKind::FaaAsos)
                .map(|s| (services::nws::haversine_miles(loc.lat, loc.lon, s.lat, s.lon), s))
                .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(d, s)| (d, s.station_id.clone()))
                .unwrap_or((f64::INFINITY, loc.asos_station.clone()));

            // Beyond 4 mi from an airport, also query QC-vetted nearby Arkansas CWOP citizen stations
            // (all 6 automated QC gates enforced) & NOAA USCRN Batesville (within 30 mi) in parallel.
            let need_cwop = d_faa > 4.0;
            let near_uscrn =
                services::nws::haversine_miles(loc.lat, loc.lon, 35.82, -91.78) <= 30.0;

            let (primary_obs, cwop_vetted, uscrn_obs) = tokio::join!(
                get_cached_obs(state, &closest_id),
                async {
                    if need_cwop {
                        services::nws::fetch_nearby_qc_citizen_obs(
                            &state.http,
                            &state.cache,
                            &state.cfg.nws_user_agent,
                            loc.lat,
                            loc.lon,
                            stations,
                            effective_model_temp_f,
                            state.cfg.local_station.as_ref(),
                        )
                        .await
                    } else {
                        Vec::new()
                    }
                },
                async {
                    if near_uscrn {
                        services::nws::fetch_uscrn_batesville_obs(&state.http, &state.cache).await
                    } else {
                        None
                    }
                }
            );

            let mut combined: Vec<services::nws::DomainStationObs> =
                Vec::with_capacity(stations.len() + cwop_vetted.len() + 1);
            let mut seen_ids: std::collections::HashSet<String> =
                std::collections::HashSet::with_capacity(stations.len() + cwop_vetted.len() + 2);
            for st in stations {
                if seen_ids.insert(st.station_id.clone()) {
                    combined.push(st.clone());
                }
            }
            if let Some(u) = uscrn_obs {
                if seen_ids.insert(u.station_id.clone()) {
                    combined.push(u);
                }
            }
            for c in cwop_vetted {
                if seen_ids.insert(c.station_id.clone()) {
                    combined.push(c);
                }
            }

            let target_topo =
                services::topo::lookup_point_topo(&state.cfg.data_dir, loc.lat, loc.lon);
            // Cache the ~110-station ASOS/AWOS DEM lookup + live topographic regime for 5 minutes
            // (eliminates 2× redundant 110-station DEM sweeps per cold /api/home!)
            static MESH_TOPO_CACHE: std::sync::OnceLock<
                std::sync::Mutex<(
                    i64,
                    usize,
                    std::collections::HashMap<String, services::topo::TopoProfile>,
                    Option<services::topo::LiveTopoRegime>,
                )>,
            > = std::sync::OnceLock::new();
            let now_ts = Utc::now().timestamp();
            let (mut station_topos, base_regime) = {
                let mtx = MESH_TOPO_CACHE.get_or_init(|| {
                    std::sync::Mutex::new((0, 0, std::collections::HashMap::new(), None))
                });
                let mut guard = mtx.lock().unwrap_or_else(|e| e.into_inner());
                if now_ts - guard.0 <= 290 && guard.1 == stations.len() && !guard.2.is_empty() {
                    (guard.2.clone(), guard.3.clone())
                } else {
                    let st_map = services::topo::lookup_station_topo_map(&state.cfg.data_dir, stations);
                    let reg = services::topo::compute_live_topo_regime(stations, &st_map);
                    *guard = (now_ts, stations.len(), st_map.clone(), reg.clone());
                    (st_map, reg)
                }
            };
            // Only look up any extra USCRN / vetted CWOP stations not already in the cached ASOS map
            let mut extra_stations: Vec<services::nws::DomainStationObs> = Vec::new();
            for st in &combined {
                if !station_topos.contains_key(&st.station_id) {
                    extra_stations.push(st.clone());
                }
            }
            if !extra_stations.is_empty() {
                for (k, v) in services::topo::lookup_station_topo_map(&state.cfg.data_dir, &extra_stations) {
                    station_topos.insert(k, v);
                }
            }
            let live_regime = if extra_stations.is_empty() {
                base_regime
            } else {
                services::topo::compute_live_topo_regime(&combined, &station_topos).or(base_regime)
            };
            let topo_ctx = match (&target_topo, &live_regime) {
                (Some(tt), Some(reg)) => Some(services::nws::TopoBlendContext {
                    target_topo: tt,
                    station_topos: &station_topos,
                    regime: reg,
                }),
                _ => None,
            };

            if let Some(res) = services::nws::synthesize_spatial_obs_with_topo(
                loc.lat,
                loc.lon,
                &combined,
                Some(&closest_id),
                primary_obs.as_ref(),
                effective_model_temp_f,
                model_local_wind_mph,
                topo_ctx.as_ref(),
            ) {
                return Some(res);
            }
        }
    }

    get_cached_obs(state, &loc.asos_station)
        .await
        .map(|o| (o, loc.asos_station.clone()))
}

/// Caps `/api/home` SQLite cache TTL to 300s (5 min) whenever a response was built from a degraded
/// Tier-2/Tier-3 failover or stale Open-Meteo fallback so transient outages self-heal quickly!
fn home_cache_ttl_secs(resp: &HomeResponse, default_ttl: i64) -> i64 {
    if resp.meta.source_mode != "heeler_ai" || resp.meta.fallback_reason.is_some() {
        300
    } else {
        default_ttl
    }
}

async fn refresh_live_current_conditions(state: &Arc<AppState>, resp: &mut HomeResponse) {
    // Prune already-elapsed past hourly slots so cached/SWR responses always start at the current CT hour
    let now_ct = {
        let now_u = Utc::now();
        let off = services::solar::us_central_offset_hours_utc(now_u);
        now_u + chrono::Duration::hours(off as i64)
    };
    let cur_hour_prefix = now_ct.format("%Y-%m-%dT%H:00").to_string();
    if let Some(first_future) = resp
        .hourly
        .iter()
        .position(|h| h.time_iso.as_str() >= cur_hour_prefix.as_str())
    {
        if first_future > 0 && resp.hourly.len() - first_future >= 6 {
            resp.hourly.drain(0..first_future);
            if let Some(ref mut rw) = resp.road_weather {
                let rem_len = resp.hourly.len();
                rw.first_bridge_freeze_idx = rw
                    .first_bridge_freeze_idx
                    .map(|idx| idx.saturating_sub(first_future))
                    .filter(|&idx| idx < rem_len);
                rw.first_road_freeze_idx = rw
                    .first_road_freeze_idx
                    .map(|idx| idx.saturating_sub(first_future))
                    .filter(|&idx| idx < rem_len);
                let mut min_b = f64::INFINITY;
                let mut min_r = f64::INFINITY;
                let mut max_bi = 0u8;
                let mut max_ri = 0u8;
                for h in &resp.hourly {
                    if let Some(bt) = h.bridge_temp_f.filter(|v| v.is_finite()) {
                        min_b = min_b.min(bt);
                    }
                    if let Some(rt) = h.road_temp_f.filter(|v| v.is_finite()) {
                        min_r = min_r.min(rt);
                    }
                    max_bi = max_bi.max(h.bridge_ice_risk_pct.unwrap_or(0));
                    max_ri = max_ri.max(h.road_ice_risk_pct.unwrap_or(0));
                }
                if min_b.is_finite() && min_r.is_finite() {
                    rw.min_bridge_temp_f = min_b;
                    rw.min_road_temp_f = min_r;
                    rw.max_bridge_ice_risk_pct = max_bi;
                    rw.max_road_ice_risk_pct = max_ri;
                }
            }
        }
    }
    let local_model_temp = resp
        .hourly
        .first()
        .map(|h| (h.temp_min_f + h.temp_max_f) as f64 / 2.0);
    let local_model_wind = resp.hourly.first().map(|h| h.wind_mph as f64);
    let (live_pair, live_alerts) = tokio::join!(
        resolve_live_obs_for_location(state, &resp.location, local_model_temp, local_model_wind),
        get_cached_domain_alerts(state, &resp.location),
    );
    if let Some((obs, station_label)) = live_pair {
        apply_live_obs_overlay(resp, &obs, Some(&station_label));
    }
    // Always refresh Liljegren physical WBGT against current solar elevation even if obs didn't update!
    refresh_liljegren_wbgt(&mut resp.current, &resp.location, resp.today.high_max_f, None);
    // Re-apply live 5-minute 0–2 hr AI radar nowcast seamless blending + reconciliation on cached /api/home hits!
    let mrms_conv_frac = mrms_convective_fraction(&state.cache);
    apply_nowcast_seamless_blend_with_regime(resp, mrms_conv_frac);
    reconcile_home_forecast(resp);
    resp.ai_briefing.headline = services::ai_analyst::sanitize_ai_prose(&resp.ai_briefing.headline);
    resp.ai_briefing.summary = services::ai_analyst::sanitize_ai_prose(&resp.ai_briefing.summary);
    resp.ai_briefing.confidence_note =
        services::ai_analyst::sanitize_ai_prose(&resp.ai_briefing.confidence_note);
    // Keep cached briefing synchronized when live radar/clock flips precipitation from future arrival to Ongoing now!
    if let Some(ref po) = resp.precip_outlook {
        if po.is_ongoing && po.peak_chance_pct >= 45 {
            let sum_lc = resp.ai_briefing.summary.to_ascii_lowercase();
            if sum_lc.contains("arrives around ") || sum_lc.contains("arriving around ") {
                let kind = po.intensity_type_label();
                let end_clause = po
                    .end_label
                    .as_deref()
                    .map(|e| format!(" and tapers off around {}", e))
                    .unwrap_or_default();
                let (tonight_lo_min, tonight_lo_max) = resp
                    .weekly
                    .get(1)
                    .map(|d| (d.low_min_f, d.low_max_f))
                    .unwrap_or((resp.today.low_min_f, resp.today.low_max_f));
                resp.ai_briefing.headline = format!("{} Ongoing Across {}", kind, resp.location.name);
                resp.ai_briefing.summary = format!(
                    "{} ({}% peak chance) is ongoing now{} across {}. Highs hold near {}–{}°F before cooling to {}–{}°F overnight.",
                    kind,
                    po.peak_chance_pct,
                    end_clause,
                    resp.location.name,
                    resp.today.high_min_f,
                    resp.today.high_max_f,
                    tonight_lo_min,
                    tonight_lo_max
                );
            }
        }
    }
    resp.alerts = live_alerts;

    // Keep cached AI briefing prose synchronized with newly issued live NWS Warnings/Watches & radar nowcast surges
    if let Some(top_alert) = resp.alerts.iter().find(|a| {
        a.local_match
            && (a.event.contains("Warning")
                || a.event.contains("Watch")
                || a.event.contains("Emergency"))
    }) {
        let ev_lc = top_alert.event.to_ascii_lowercase();
        let sum_lc = resp.ai_briefing.summary.to_ascii_lowercase();
        let head_lc = resp.ai_briefing.headline.to_ascii_lowercase();
        if !sum_lc.contains(&ev_lc) && !head_lc.contains(&ev_lc) {
            if top_alert.event.contains("Warning") || top_alert.event.contains("Emergency") {
                resp.ai_briefing.headline = format!(
                    "ACTIVE {}: {}",
                    top_alert.event.to_uppercase(),
                    resp.location.name
                );
            }
            if !resp.ai_briefing.summary.starts_with("LIVE NWS ALERT:") {
                resp.ai_briefing.summary = format!(
                    "LIVE NWS ALERT: Active {} in effect for {}. {}",
                    top_alert.event, resp.location.name, resp.ai_briefing.summary
                );
            }
            if !resp
                .ai_briefing
                .special_events
                .iter()
                .any(|e| e.eq_ignore_ascii_case(&top_alert.event))
            {
                resp.ai_briefing.special_events.insert(0, top_alert.event.clone());
            }
        }
    }
    let near_max_pop = resp
        .hourly
        .iter()
        .take(2)
        .map(|h| h.precip_chance_pct)
        .max()
        .unwrap_or(0);
    if near_max_pop >= 60 {
        let sum_lc = resp.ai_briefing.summary.to_ascii_lowercase();
        if sum_lc.contains("dry conditions")
            || sum_lc.contains("negligible rain")
            || sum_lc.contains("no rain")
        {
            let near_cond = resp
                .hourly
                .iter()
                .take(2)
                .max_by_key(|h| h.precip_chance_pct)
                .map(|h| h.condition.as_str())
                .unwrap_or("Rain Showers");
            resp.ai_briefing.summary = format!(
                "LIVE RADAR UPDATE: {} ({}% chance over the next 1–2 hours) detected on local radar near {}. Highs near {}–{}°F.",
                near_cond,
                near_max_pop,
                resp.location.name,
                resp.today.high_min_f,
                resp.today.high_max_f
            );
        }
    }
}

async fn get_cached_domain_alerts(state: &Arc<AppState>, loc: &LocationSpec) -> Vec<models::AlertItem> {
    let cache_key = "alerts:domain:v2";
    let mut alerts: Vec<models::AlertItem> = if let Some(val) = state.cache.get_fresh::<Value>(cache_key) {
        val.get("alerts")
            .and_then(|a| serde_json::from_value::<Vec<models::AlertItem>>(a.clone()).ok())
            .unwrap_or_default()
    } else {
        match services::nws::fetch_domain_alerts(&state.http, &state.cfg.nws_user_agent, loc).await {
            Ok(fresh) => {
                let polygon_count = fresh.iter().filter(|a| a.geometry.is_some()).count();
                let payload = json!({
                    "alerts": fresh,
                    "polygon_count": polygon_count,
                    "fetched_at": Utc::now().to_rfc3339(),
                });
                state.cache.set(cache_key, &payload, 90);
                fresh
            }
            Err(_) => state
                .cache
                .get_stale::<Value>(cache_key)
                .and_then(|v| v.get("alerts").cloned())
                .and_then(|a| serde_json::from_value::<Vec<models::AlertItem>>(a).ok())
                .unwrap_or_default(),
        }
    };
    for a in &mut alerts {
        a.local_match = services::nws::alert_matches_location(
            &a.area_desc,
            &a.sender_name,
            &a.ugc_codes,
            &loc.county,
            &loc.state,
            &loc.name,
            &loc.wfo,
        );
    }
    alerts
}

async fn get_cached_obs(state: &Arc<AppState>, station: &str) -> Option<services::nws::NwsObs> {
    let key = format!("nws_obs:v1:{}", station.to_uppercase());
    if let Some(cached) = state.cache.get_fresh::<services::nws::NwsObs>(&key) {
        return Some(cached);
    }
    match services::nws::fetch_latest_obs(&state.http, &state.cfg.nws_user_agent, station).await {
        Ok(obs) => {
            state.cache.set(&key, &obs, 300); // 5-min live ASOS/AWOS station cache
            Some(obs)
        }
        Err(_) => state.cache.get_stale::<services::nws::NwsObs>(&key),
    }
}

async fn get_cached_afd(state: &Arc<AppState>, wfo: &str) -> Option<String> {
    let key = format!("nws_afd:v1:{}", wfo.to_uppercase());
    if let Some(cached) = state.cache.get_fresh::<String>(&key) {
        return Some(cached);
    }
    match services::nws::fetch_latest_afd(&state.http, &state.cfg.nws_user_agent, wfo).await {
        Ok(afd) => {
            state.cache.set(&key, &afd, 1800); // 30-min WFO Forecast Discussion cache
            Some(afd)
        }
        Err(_) => state.cache.get_stale::<String>(&key),
    }
}

async fn get_cached_spc_day1(state: &Arc<AppState>) -> services::spc::SpcBundle {
    get_cached_spc_outlook(state, 1).await
}

async fn get_cached_spc_outlook(state: &Arc<AppState>, day: u8) -> services::spc::SpcBundle {
    let clamped = day.clamp(1, 3);
    let key = format!("spc:day{}:v1", clamped);
    if let Some(cached) = state.cache.get_fresh::<services::spc::SpcBundle>(&key) {
        return cached;
    }
    let stale_prev = state.cache.get_stale::<services::spc::SpcBundle>(&key);
    match services::spc::fetch_spc_outlook_day_with_stale(
        &state.http,
        &state.cfg.nws_user_agent,
        clamped,
        stale_prev.as_ref(),
    )
    .await
    {
        Ok((bundle, all_ok)) => {
            // Only cache full 20 min when all SPC layers succeeded; partial blends retry in 120s
            let ttl = if all_ok { 1200 } else { 120 };
            state.cache.set(&key, &bundle, ttl);
            bundle
        }
        Err(_) => stale_prev.unwrap_or_else(|| services::spc::SpcBundle {
            cat: json!({"type":"FeatureCollection","features":[]}),
            torn: json!({"type":"FeatureCollection","features":[]}),
            wind: json!({"type":"FeatureCollection","features":[]}),
            hail: json!({"type":"FeatureCollection","features":[]}),
        }),
    }
}

async fn get_cached_spc_mds(state: &Arc<AppState>) -> Vec<models::MesoscaleDiscussion> {
    let key = "spc:mds:v1";
    if let Some(cached) = state.cache.get_fresh::<Vec<models::MesoscaleDiscussion>>(key) {
        return cached;
    }
    match services::spc::fetch_spc_mesoscale_discussions(&state.http, &state.cfg.nws_user_agent).await {
        Ok(mds) => {
            state.cache.set(key, &mds, 600); // 10-min SPC Mesoscale Discussions cache
            mds
        }
        Err(_) => state
            .cache
            .get_stale::<Vec<models::MesoscaleDiscussion>>(key)
            .unwrap_or_default(),
    }
}

async fn ero_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<EroQuery>,
) -> impl IntoResponse {
    let day = q.day.unwrap_or(1).clamp(1, 3);
    let key = format!("wpc:ero:day{}:v1", day);
    if let Some(cached) = state.cache.get_fresh::<models::WpcEroResponse>(&key) {
        return (StatusCode::OK, Json(json!(cached)));
    }
    match services::spc::fetch_wpc_ero(&state.http, &state.cfg.nws_user_agent, day).await {
        Ok(resp) => {
            state.cache.set(&key, &resp, 3600); // 60-min WPC Excessive Rainfall Outlook cache
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            warn!("WPC ERO Day {} fetch failed: {}", day, e);
            if let Some(stale) = state.cache.get_stale::<models::WpcEroResponse>(&key) {
                return (StatusCode::OK, Json(json!(stale)));
            }
            let empty = models::WpcEroResponse {
                day,
                max_category: "NONE".into(),
                valid_time: None,
                geojson: json!({"type": "FeatureCollection", "features": []}),
            };
            (StatusCode::OK, Json(json!(empty)))
        }
    }
}

async fn wssi_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<WssiQuery>,
) -> impl IntoResponse {
    let day = q.day.unwrap_or(1).clamp(1, 3);
    let key = format!("wpc:wssi:day{}:v1", day);
    if let Some(cached) = state.cache.get_fresh::<models::WpcWssiResponse>(&key) {
        return (StatusCode::OK, Json(json!(cached)));
    }
    match services::spc::fetch_wpc_wssi(&state.http, &state.cfg.nws_user_agent, day).await {
        Ok(resp) => {
            state.cache.set(&key, &resp, 3600);
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            warn!("WPC WSSI Day {} fetch failed: {}", day, e);
            if let Some(stale) = state.cache.get_stale::<models::WpcWssiResponse>(&key) {
                return (StatusCode::OK, Json(json!(stale)));
            }
            let empty = models::WpcWssiResponse {
                day,
                max_impact: "NONE".into(),
                valid_time: None,
                geojson: json!({"type": "FeatureCollection", "features": []}),
            };
            (StatusCode::OK, Json(json!(empty)))
        }
    }
}

async fn fire_weather_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<FireWeatherQuery>,
) -> impl IntoResponse {
    let day = q.day.unwrap_or(1).clamp(1, 2);
    let key = format!("spc:firewx:day{}:v1", day);
    if let Some(cached) = state.cache.get_fresh::<models::SpcFireWeatherResponse>(&key) {
        return (StatusCode::OK, Json(json!(cached)));
    }
    match services::spc::fetch_spc_fire_weather(&state.http, &state.cfg.nws_user_agent, day).await {
        Ok(resp) => {
            state.cache.set(&key, &resp, 3600);
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            warn!("SPC Fire Weather Day {} fetch failed: {}", day, e);
            if let Some(stale) = state.cache.get_stale::<models::SpcFireWeatherResponse>(&key) {
                return (StatusCode::OK, Json(json!(stale)));
            }
            let empty = models::SpcFireWeatherResponse {
                day,
                max_category: "NONE".into(),
                valid_time: None,
                geojson: json!({"type": "FeatureCollection", "features": []}),
            };
            (StatusCode::OK, Json(json!(empty)))
        }
    }
}

/// Front-Aware Real-Time Hours 0–12 Kalman Bias Persistence Filter:
/// When live multi-network ground truth (FAA ASOS + ARDOT RWIS + USCRN + 6-Gate QC CWOP + RTMA 2.5km)
/// differs from the raw Hour-0 model midpoint by >= 1.2°F, applies an exponential Kalman decay
/// (`delta * exp(-h / 4.5)`, clamped ±7°F) across Hours 0–11 — AND automatically detects modeled
/// frontal passages (3-hour modeled temperature jump >= 8°F or sharp HRRR wind-direction flip >= 60°
/// / surface pressure jump >= 2.0 hPa) to attenuate persistence to 15% post-front so pre-frontal warmth
/// NEVER contaminates post-frontal temperatures!
fn apply_realtime_bias_nudging(
    resp: &mut HomeResponse,
    live_temp_f: f64,
    hrrr_snap: Option<&services::s3_nwp::HrrrS3Snapshot>,
) -> i32 {
    let Some(h0) = resp.hourly.first() else {
        return 0;
    };
    let h0_mid = (h0.temp_min_f + h0.temp_max_f) as f64 / 2.0;
    let delta = (live_temp_f - h0_mid).clamp(-7.0, 7.0);
    if delta.abs() < 1.2 {
        return 0;
    }

    // Detect frontal boundary hour within Hours 1..12 from modeled hourly temps + HRRR 3 km wind/pressure
    let raw_mids: Vec<f64> = resp
        .hourly
        .iter()
        .take(12)
        .map(|s| 0.5 * (s.temp_min_f as f64 + s.temp_max_f as f64))
        .collect();
    let hrrr_h0 = hrrr_snap.and_then(|s| {
        s.lookup_hourly(&resp.location.id, resp.location.lat, resp.location.lon, &h0.time_iso)
    });
    let mut front_passed = false;
    for (h, slot) in resp.hourly.iter_mut().take(12).enumerate() {
        if h >= 3 && !front_passed {
            let dt_3h = raw_mids[h] - raw_mids[h - 3];
            if dt_3h <= -8.0 || dt_3h >= 10.0 {
                front_passed = true;
            }
        }
        if h >= 1 && !front_passed {
            if let (Some(p0), Some(ph)) = (
                hrrr_h0.as_deref(),
                hrrr_snap.and_then(|s| {
                    s.lookup_hourly(
                        &resp.location.id,
                        resp.location.lat,
                        resp.location.lon,
                        &slot.time_iso,
                    )
                }),
            ) {
                let dtheta = ((ph.wind_dir_deg as f64 - p0.wind_dir_deg as f64 + 540.0) % 360.0 - 180.0).abs();
                let dpres = (ph.pres_hpa - p0.pres_hpa).abs();
                if (dtheta >= 60.0 && ph.wind_mph.unwrap_or(0.0) >= 7.0) || dpres >= 2.2 {
                    front_passed = true;
                }
            }
        }
        let front_mult = if front_passed { 0.15 } else { 1.0 };
        let decay = (-(h as f64) / 4.5).exp() * front_mult;
        let nudge = (delta * decay).round() as i32;
        if nudge == 0 {
            continue;
        }
        slot.temp_min_f += nudge;
        slot.temp_max_f += nudge;
    }

    // For Open-Meteo primary builds (which populate 4+ ensemble model_weights BEFORE models_used is built),
    // ensemble.rs ALREADY applied diurnal-aware live ASOS bias to Today/Tomorrow via combine_daily_temp_shift.
    // Only nudge Today/Tomorrow here for fallback tiers (NWS Grid / MET Norway / tests) or sharp >= 3.5°F divergences!
    let is_primary_om = resp.meta.fallback_reason.is_none()
        && (resp.model_weights.len() >= 4 || resp.meta.models_used.len() >= 4);
    if is_primary_om && delta.abs() < 3.5 {
        return 0;
    }

    // Gently nudge Today's High OR Low (never cross-diurnal!) by up to 35% of Hour-0 residual error (max ±2°F):
    // - Overnight/early morning (00:00–09:00 & 18:00–23:00 CT): shallow inversions/cooling inform Today's Low ONLY
    //   (never drag down the 3 PM sunny afternoon High from a 1 AM clear-sky cold pocket!).
    // - Midday/afternoon (11:00–17:00 CT): boundary-layer mixing informs Today's High ONLY
    //   (never warm up tonight's radiative Low from afternoon warmth!).
    let local_hr = resp
        .hourly
        .first()
        .and_then(|h| h.time_iso.get(11..13))
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or_else(|| {
            let now_u = Utc::now();
            let off = services::solar::us_central_offset_hours_utc(now_u);
            chrono::Timelike::hour(&(now_u + chrono::Duration::hours(off as i64)))
        });
    let today_nudge = (delta * 0.35).round().clamp(-2.0, 2.0) as i32;
    if today_nudge != 0 {
        let adjust_day = |day: &mut models::DailyForecast, dh: i32, dl: i32| {
            day.high_min_f += dh;
            day.high_max_f += dh;
            day.low_min_f += dl;
            day.low_max_f += dl;
            if day.low_min_f > day.high_min_f {
                day.low_min_f = day.high_min_f;
            }
            if day.low_max_f > day.high_max_f {
                day.low_max_f = day.high_max_f;
            }
        };
        if (10..=17).contains(&local_hr) {
            adjust_day(&mut resp.today, today_nudge, 0);
            if let Some(first_day) = resp.weekly.first_mut() {
                adjust_day(first_day, today_nudge, 0);
            }
            return today_nudge;
        } else if local_hr <= 9 {
            adjust_day(&mut resp.today, 0, today_nudge);
            if let Some(first_day) = resp.weekly.first_mut() {
                adjust_day(first_day, 0, today_nudge);
            }
            return 0;
        } else if local_hr >= 18 {
            // Evening persistence informs TONIGHT / TOMORROW MORNING'S low (`weekly[1]`),
            // NOT today's calendar morning low that already passed 12+ hours ago!
            if let Some(tmrw) = resp.weekly.get_mut(1) {
                adjust_day(tmrw, 0, today_nudge);
            }
            return 0;
        }
    }
    0
}

/// Hours 1–5 Live GOES-19 Daytime Cloud & Fog/Stratus Temperature Nudging:
/// When live 2 km GOES-19 Visible + Band 13/7 Fog/Stratus imagery reveals stubborn valley fog
/// or thick low stratus (or unexpected clear full sun) contradicting the model's daytime sky cover
/// during solar heating hours, nudges Hours 1–5 (never altering Hour-0 live obs) and Today's High
/// (bounded together with realtime obs nudging to [-3°F, +2°F], never below live temp).
fn apply_goes_daytime_cloud_nudging(
    resp: &mut HomeResponse,
    goes: &services::goes::GoesResponse,
    prior_high_nudge: i32,
) {
    if resp.hourly.len() < 2 {
        return;
    }
    let window_clouds: Vec<f64> = resp
        .hourly
        .iter()
        .take(4)
        .map(|h| services::goes::GoesResponse::infer_model_cloud_pct(&h.condition))
        .collect();
    let avg_hr_cloud = window_clouds.iter().sum::<f64>() / window_clouds.len().max(1) as f64;
    let today_cloud = services::goes::GoesResponse::infer_model_cloud_pct(&resp.today.condition);
    let model_cloud = 0.65 * avg_hr_cloud + 0.35 * today_cloud;
    let base_nudge = goes.daytime_cloud_temp_nudge_f(resp.location.lat, resp.location.lon, model_cloud);
    if base_nudge.abs() < 0.75 {
        return;
    }

    // Start at Hour 1 (skip Hour 0 which is anchored directly to live ground truth)
    // and ONLY nudge daytime pre-sunset hours (clouds cool during solar heating, NOT after dark!)
    let sunset_hr = resp
        .hourly
        .iter()
        .find(|h| h.is_sunset_hour)
        .and_then(|h| h.time_iso.get(11..13))
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(18);
    for (idx, slot) in resp.hourly.iter_mut().skip(1).take(5).enumerate() {
        let slot_hr = slot
            .time_iso
            .get(11..13)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(12);
        if slot_hr >= sunset_hr || slot_hr < 7 {
            continue;
        }
        let h = idx + 1;
        let decay = (1.0 - (h as f64) / 6.0).max(0.0);
        let nudge = (base_nudge * decay).round() as i32;
        if nudge == 0 {
            continue;
        }
        slot.temp_min_f += nudge;
        slot.temp_max_f += nudge;
    }

    // Stronger afternoon-high authority when sun is high, capped so combined realtime+GOES nudge stays within [-3, +2]°F
    let high_mult = if goes.sun_elevation_deg >= 18.0 { 1.05 } else { 0.65 };
    let desired_total = (base_nudge * high_mult).round().clamp(-3.0, 2.0) as i32;
    let high_nudge = if desired_total < 0 && prior_high_nudge < 0 {
        (desired_total - prior_high_nudge).min(0).clamp(-3, 0)
    } else if desired_total > 0 && prior_high_nudge > 0 {
        (desired_total - prior_high_nudge).max(0).clamp(0, 2)
    } else {
        desired_total
    };
    if high_nudge != 0 {
        let obs_floor = resp.current.temp_f.round() as i32;
        let low_floor = resp.today.low_max_f;
        resp.today.high_min_f += high_nudge;
        resp.today.high_max_f = (resp.today.high_max_f + high_nudge).max(obs_floor).max(low_floor);
        resp.today.high_min_f = resp.today.high_min_f.min(resp.today.high_max_f - 1).max(resp.today.low_min_f);
        if let Some(first_day) = resp.weekly.first_mut() {
            first_day.high_min_f = resp.today.high_min_f;
            first_day.high_max_f = resp.today.high_max_f;
        }
    }
}

/// UK Met Office IMPROVER / PySTEPS seamless 0–2 hr radar-to-NWP hourly cross-fade.
/// Blends live `nowcast_ar128.bin` 16 km neighborhood exceedance probability (`NEP`) & echo
/// intensity smoothly into the first 2–3 hourly forecast slots (`85%` radar at +0–30m decaying
/// via cosine taper to `50%` near +68m and `0%` by +125m) while preserving thermal precip types.
/// Strictly 100% IDEMPOTENT: snapshots immutable pre-nowcast NWP hourly slots once into
/// `resp.nwp_nowcast_base` and always restores each slot from baseline before blending!
fn mrms_convective_fraction(cache: &CacheStore) -> f64 {
    services::s3_nwp::get_cached_mrms_severe(cache)
        .and_then(|ms| {
            let conv = ms.precip_flag_pct.convective.max(0.0);
            let strat = ms.precip_flag_pct.stratiform.max(0.0);
            let total = conv + strat;
            if total >= 0.25 {
                Some((conv / total).clamp(0.0, 1.0))
            } else {
                None
            }
        })
        .unwrap_or(0.5)
}

#[cfg(test)]
fn apply_nowcast_seamless_blend(resp: &mut HomeResponse) {
    apply_nowcast_seamless_blend_with_regime(resp, 0.5);
}

fn apply_nowcast_seamless_blend_with_regime(resp: &mut HomeResponse, mrms_conv_frac: f64) {
    if resp.nwp_nowcast_base.is_none() {
        let slots = resp
            .hourly
            .iter()
            .take(6)
            .map(|h| models::HourlyNowcastBase {
                time_iso: h.time_iso.clone(),
                precip_chance_pct: h.precip_chance_pct,
                precip_severity: h.precip_severity.clone(),
                precip_type: h.precip_type.clone(),
                condition: h.condition.clone(),
                icon: h.icon.clone(),
            })
            .collect();
        resp.nwp_nowcast_base = Some(models::NowcastNwpBaseline {
            today_precip_chance_pct: resp.today.precip_chance_pct,
            slots,
        });
    }
    // Always restore the immutable pre-nowcast NWP baseline before applying live radar blending
    // so repeated cached /api/home hits never compound radar weight or stick old storm icons!
    if let Some(ref base) = resp.nwp_nowcast_base {
        resp.today.precip_chance_pct = base.today_precip_chance_pct;
        for h in resp.hourly.iter_mut().take(6) {
            if let Some(b) = base.slots.iter().find(|s| s.time_iso == h.time_iso) {
                h.precip_chance_pct = b.precip_chance_pct;
                h.precip_severity = b.precip_severity.clone();
                h.precip_type = b.precip_type.clone();
                h.condition = b.condition.clone();
                h.icon = b.icon.clone();
            }
        }
    }

    let lat = resp.location.lat;
    let lon = resp.location.lon;
    for h in resp.hourly.iter_mut().take(3) {
        let key = h.time_iso.get(0..16).unwrap_or(&h.time_iso);
        let Ok(naive_ct) = chrono::NaiveDateTime::parse_from_str(key, "%Y-%m-%dT%H:%M") else {
            continue;
        };
        let approx_utc = naive_ct.and_utc() + chrono::Duration::hours(6);
        let off_hr = services::solar::us_central_offset_hours_utc(approx_utc);
        let slot_utc = naive_ct.and_utc() - chrono::Duration::hours(off_hr as i64);

        let Some(nc) = services::nowcast::sample_nowcast_hourly_window(lat, lon, slot_utc) else {
            continue;
        };
        let w = services::nowcast::improver_nowcast_weight_for_regime(nc.lead_mid_min, mrms_conv_frac);
        if w <= 0.02 {
            continue;
        }
        let nwp_pop = h.precip_chance_pct as f64;
        let blended_pop = (w * nc.pop_pct + (1.0 - w) * nwp_pop)
            .round()
            .clamp(0.0, 100.0) as u8;
        h.precip_chance_pct = blended_pop;

        let is_winter = matches!(
            h.precip_type.as_str(),
            "Snow" | "Sleet" | "Freezing Rain" | "Wintry Mix"
        );
        if nc.peak_dbz >= 40.0
            && (nc.storm_nep >= 0.12 || nc.peak_dbz >= 48.0)
            && w >= 0.30
            && blended_pop >= 40
        {
            h.precip_severity = if nc.peak_dbz >= 52.0 {
                "Severe".into()
            } else {
                "Heavy".into()
            };
            if !is_winter {
                h.precip_type = "Rain / Storms".into();
                h.condition = if nc.peak_dbz >= 52.0 {
                    "Severe Thunderstorms".into()
                } else {
                    "Thunderstorms".into()
                };
                h.icon = "storm".into();
            }
        } else if nc.peak_dbz >= 25.0
            && w >= 0.35
            && blended_pop >= 45
            && h.precip_severity == "None"
        {
            h.precip_severity = if nc.qpf_in >= 0.20 || nc.peak_dbz >= 35.0 {
                "Moderate".into()
            } else {
                "Light".into()
            };
            if !is_winter
                && !h.condition.to_lowercase().contains("rain")
                && !h.condition.to_lowercase().contains("storm")
            {
                h.precip_type = "Rain".into();
                h.condition = "Rain Showers".into();
                h.icon = "rain".into();
            }
        } else if nc.peak_dbz < 12.0 && w >= 0.65 && blended_pop < 25 && !is_winter {
            // Live radar confirms clear local skies right now — clear phantom NWP rain icons
            h.precip_severity = "None".into();
            if h.icon == "rain" || h.icon == "storm" {
                h.precip_type = "None".into();
                h.condition = "Partly Cloudy".into();
                h.icon = "partly-cloudy".into();
            }
        }
    }
}

/// Single-pass mathematical reconciliation ensuring `current`, `today`, `hourly`, and `weekly[0]`
/// never contradict each other on screen or in the AI briefing prompt.
fn is_active_precip_text(s: &str) -> bool {
    let lc = s.to_ascii_lowercase();
    lc.contains("rain")
        || lc.contains("drizzle")
        || lc.contains("shower")
        || lc.contains("thunder")
        || lc.contains("storm")
        || lc.contains("snow")
        || lc.contains("sleet")
        || lc.contains("freezing")
        || lc.contains("wintry")
        || lc.contains("flurr")
        || lc.contains("hail")
}

fn severity_rank(s: &str) -> u8 {
    match s.trim() {
        "Severe" => 4,
        "Heavy" => 3,
        "Moderate" => 2,
        "Light" => 1,
        _ => 0,
    }
}

fn rank_to_severity(r: u8) -> &'static str {
    match r {
        4 => "Severe",
        3 => "Heavy",
        2 => "Moderate",
        _ => "Light",
    }
}

/// Computes deterministic precipitation arrival time, taper/end time, expected peak intensity,
/// and exact precipitation type (handling Rain, Thunderstorms, Drizzle, Snow, Freezing Rain,
/// Sleet, Wintry Mix, and Rain-to-Snow / Rain-to-Freezing-Rain changeovers) for ANY location.
fn compute_precip_outlook(
    hourly: &[models::HourlyForecast],
    today: &models::DailyForecast,
    current: &models::CurrentConditions,
) -> Option<models::PrecipOutlook> {
    if hourly.is_empty() {
        return None;
    }
    let current_has_precip = is_active_precip_text(&current.condition);
    // Eligible arrival window: all remaining hours of today + at least the next 18 hours (covers overnight & early morning)
    let eligible_len = hourly
        .iter()
        .enumerate()
        .take_while(|(idx, h)| *idx < 18 || h.time_iso.starts_with(&today.date))
        .count()
        .max(hourly.len().min(18));

    let near_max_pop = hourly[..eligible_len]
        .iter()
        .map(|h| h.precip_chance_pct)
        .max()
        .unwrap_or(0);

    if near_max_pop < 20 && today.precip_chance_pct < 20 && !current_has_precip {
        return None;
    }

    let onset_thresh: u8 = if near_max_pop >= 50 { 30 } else { 20 };
    let end_thresh: u8 = if near_max_pop >= 50 { 25 } else { 15 };
    let is_wet = |h: &models::HourlyForecast, thresh: u8| {
        h.precip_chance_pct >= thresh
            && (!h.precip_type.eq_ignore_ascii_case("None") || is_active_precip_text(&h.condition))
    };

    let start_idx = if current_has_precip || is_wet(&hourly[0], onset_thresh) {
        Some(0usize)
    } else {
        (0..eligible_len)
            .find(|&i| is_wet(&hourly[i], onset_thresh))
            .or_else(|| {
                if today.precip_chance_pct >= 20 {
                    (0..eligible_len).find(|&i| is_wet(&hourly[i], 15))
                } else {
                    None
                }
            })
    }?;

    // Walk contiguous wet window (tolerating a single 1-hour dip if the very next hour bounces back >= onset_thresh)
    let mut end_idx = start_idx;
    let mut i = start_idx + 1;
    while i < hourly.len() {
        if is_wet(&hourly[i], end_thresh) {
            end_idx = i;
            i += 1;
        } else if i + 1 < hourly.len() && is_wet(&hourly[i + 1], onset_thresh) {
            end_idx = i + 1;
            i += 2;
        } else {
            break;
        }
    }

    let window = &hourly[start_idx..=end_idx];
    let mut peak_pop = window
        .iter()
        .map(|h| h.precip_chance_pct)
        .max()
        .unwrap_or(today.precip_chance_pct);
    if peak_pop == 0 {
        peak_pop = today.precip_chance_pct;
    }

    // Classify dominant type & cold-front changeover across the active window
    let mut first_rain: Option<usize> = None;
    let mut first_frz: Option<usize> = None;
    let mut first_sleet: Option<usize> = None;
    let mut first_mix: Option<usize> = None;
    let mut first_snow: Option<usize> = None;
    let mut has_thunder = false;
    let mut any_non_drizzle_rain = false;
    let mut max_sev_rank: u8 = 0;

    for (offset, h) in window.iter().enumerate() {
        let pt_lc = h.precip_type.to_ascii_lowercase();
        let cond_lc = h.condition.to_ascii_lowercase();
        if pt_lc.contains("freezing") || cond_lc.contains("freezing") {
            first_frz.get_or_insert(offset);
        } else if pt_lc.contains("sleet") || cond_lc.contains("sleet") {
            first_sleet.get_or_insert(offset);
        } else if pt_lc.contains("mix") || cond_lc.contains("wintry") {
            first_mix.get_or_insert(offset);
        } else if pt_lc.contains("snow") || cond_lc.contains("snow") || cond_lc.contains("flurr") {
            first_snow.get_or_insert(offset);
        } else if pt_lc.contains("rain")
            || pt_lc.contains("storm")
            || cond_lc.contains("rain")
            || cond_lc.contains("shower")
            || cond_lc.contains("drizzle")
            || cond_lc.contains("thunder")
        {
            first_rain.get_or_insert(offset);
            if !cond_lc.contains("drizzle") {
                any_non_drizzle_rain = true;
            }
        }
        if cond_lc.contains("thunder") || h.icon == "storm" {
            has_thunder = true;
        }
        let mut r = severity_rank(&h.precip_severity);
        if cond_lc.contains("severe") {
            r = r.max(4);
        } else if cond_lc.contains("heavy") {
            r = r.max(3);
        } else if cond_lc.contains("moderate") || cond_lc.contains("rain showers") {
            r = r.max(2);
        }
        max_sev_rank = max_sev_rank.max(r);
    }

    // If live ASOS current conditions triggered start_idx == 0 on a dry-modeled hourly[0], inherit precip type from current.condition
    if current_has_precip
        && start_idx == 0
        && first_rain.is_none()
        && first_frz.is_none()
        && first_sleet.is_none()
        && first_mix.is_none()
        && first_snow.is_none()
    {
        let c_lc = current.condition.to_ascii_lowercase();
        if c_lc.contains("freezing") {
            first_frz = Some(0);
        } else if c_lc.contains("sleet") {
            first_sleet = Some(0);
        } else if c_lc.contains("wintry") || c_lc.contains("mix") {
            first_mix = Some(0);
        } else if c_lc.contains("snow") || c_lc.contains("flurr") {
            first_snow = Some(0);
        } else {
            first_rain = Some(0);
            if !c_lc.contains("drizzle") {
                any_non_drizzle_rain = true;
            }
        }
        if c_lc.contains("thunder") || c_lc.contains("storm") {
            has_thunder = true;
        }
    }

    // Never display "Severe" unless thunderstorms / severe convection are actually present
    if max_sev_rank >= 4 && !has_thunder {
        max_sev_rank = 3;
    }
    if max_sev_rank == 0 {
        max_sev_rank = if peak_pop >= 70 && any_non_drizzle_rain {
            2
        } else {
            1
        };
    }

    let precip_type = match (first_rain, first_frz, first_sleet, first_mix, first_snow) {
        (Some(r), Some(f), _, _, _) => {
            if r <= f {
                "Rain to Freezing Rain".to_string()
            } else {
                "Freezing Rain to Rain".to_string()
            }
        }
        (None, Some(_), _, _, _) => "Freezing Rain".to_string(),
        (Some(r), None, _, _, Some(s)) => {
            if r <= s {
                "Rain to Snow".to_string()
            } else {
                "Snow to Rain".to_string()
            }
        }
        (_, None, Some(_), None, None) if first_rain.is_none() => "Sleet".to_string(),
        (_, None, Some(_), _, _) | (_, None, _, Some(_), _) => "Wintry Mix".to_string(),
        (None, None, None, None, Some(_)) => "Snow".to_string(),
        _ if has_thunder => "Thunderstorms".to_string(),
        (Some(_), None, None, None, None) if !any_non_drizzle_rain && max_sev_rank <= 1 => {
            "Drizzle".to_string()
        }
        _ => {
            if !today.precip_type.eq_ignore_ascii_case("None") && !today.precip_type.is_empty() {
                today.precip_type.clone()
            } else {
                "Rain".to_string()
            }
        }
    };

    let intensity = rank_to_severity(max_sev_rank).to_string();
    let is_ongoing = start_idx == 0;
    let arrival_label = if is_ongoing {
        "Ongoing now".to_string()
    } else {
        let h = &hourly[start_idx];
        let hr_num = h
            .time_iso
            .get(11..13)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(12);
        if h.time_iso.starts_with(&today.date) || hr_num < 6 {
            format!("Around {}", h.hour_label)
        } else {
            format!("Around {} tomorrow", h.hour_label)
        }
    };
    let end_label = if end_idx + 1 < hourly.len() {
        Some(hourly[end_idx + 1].hour_label.clone())
    } else {
        None
    };

    let kind = models::PrecipOutlook::format_intensity_type(&intensity, &precip_type);
    let summary_line = if is_ongoing {
        match end_label.as_deref() {
            Some(end) => format!("{} · Ongoing now (ends ~{})", kind, end),
            None => format!("{} · Ongoing now", kind),
        }
    } else {
        let short_arr = arrival_label.replace("Around ", "~");
        match end_label.as_deref() {
            Some(end) => format!("{} · Arrives {} (ends ~{})", kind, short_arr, end),
            None => format!("{} · Arrives {}", kind, short_arr),
        }
    };

    Some(models::PrecipOutlook {
        precip_type,
        intensity,
        arrival_label,
        arrival_t10: None,
        arrival_t50: None,
        arrival_t90: None,
        end_label,
        is_ongoing,
        peak_chance_pct: peak_pop,
        summary_line,
    })
}

fn reconcile_home_forecast(resp: &mut HomeResponse) {
    let today_date = resp.today.date.clone();
    let mut today_hr_max = resp.current.temp_f.round() as i32;
    let mut today_hr_min = resp.current.temp_f.round() as i32;
    let mut today_hr_max_pop: u8 = 0;
    let mut best_wet_hr: Option<(u8, String, String, String)> = None;
    let mut saw_today_hr = false;
    for h in &resp.hourly {
        if h.time_iso.starts_with(&today_date) {
            saw_today_hr = true;
            today_hr_max = today_hr_max.max(h.temp_max_f);
            today_hr_min = today_hr_min.min(h.temp_min_f);
            today_hr_max_pop = today_hr_max_pop.max(h.precip_chance_pct);
            if h.precip_chance_pct >= 40
                && h.precip_type != "None"
                && best_wet_hr.as_ref().map(|b| h.precip_chance_pct > b.0).unwrap_or(true)
            {
                best_wet_hr = Some((
                    h.precip_chance_pct,
                    h.precip_type.clone(),
                    h.condition.clone(),
                    h.icon.clone(),
                ));
            }
        }
    }
    if saw_today_hr {
        if resp.today.high_max_f < today_hr_max {
            resp.today.high_max_f = today_hr_max;
            resp.today.high_min_f = resp.today.high_min_f.min(resp.today.high_max_f - 1);
        }
        if resp.today.low_min_f > today_hr_min {
            resp.today.low_min_f = today_hr_min;
            resp.today.low_max_f = resp.today.low_max_f.max(resp.today.low_min_f + 1);
        }
        if resp.today.precip_chance_pct < today_hr_max_pop {
            resp.today.precip_chance_pct = today_hr_max_pop;
        }
        if today_hr_max_pop >= 40
            && (resp.today.precip_type == "None"
                || matches!(resp.today.icon.as_str(), "clear" | "partly-cloudy" | "cloudy"))
        {
            if let Some((_, ptype, cond, ic)) = best_wet_hr {
                resp.today.precip_type = ptype;
                resp.today.condition = cond;
                resp.today.icon = ic;
            }
        }
    }
    if resp.today.high_min_f > resp.today.high_max_f {
        resp.today.high_min_f = resp.today.high_max_f - 1;
    }
    if resp.today.low_min_f > resp.today.low_max_f {
        resp.today.low_max_f = resp.today.low_min_f + 1;
    }
    if resp.today.low_max_f > resp.today.high_max_f {
        resp.today.low_max_f = resp.today.high_max_f;
        resp.today.low_min_f = resp.today.low_min_f.min(resp.today.low_max_f);
    }

    // Compute live precipitation arrival time, end time, and expected intensity for ALL precipitation types
    resp.precip_outlook = compute_precip_outlook(&resp.hourly, &resp.today, &resp.current);
    if let Some(ref mut po) = resp.precip_outlook {
        if po.is_ongoing {
            po.arrival_t10 = Some("Now".into());
            po.arrival_t50 = Some("Ongoing".into());
            po.arrival_t90 = Some("Ongoing".into());
        } else if let Some(ref pwin) = resp
            .arrival_timings
            .as_ref()
            .and_then(|a| a.precip_onset.as_ref())
            .filter(|w| !w.is_ongoing)
        {
            po.arrival_t10 = Some(pwin.t10_label.clone());
            po.arrival_t50 = Some(pwin.t50_label.clone());
            po.arrival_t90 = Some(pwin.t90_label.clone());
        }
    }
    if let Some(ref po) = resp.precip_outlook {
        resp.today.precip_intensity = Some(po.intensity.clone());
        resp.today.precip_arrival = Some(po.arrival_label.clone());
    } else if resp.today.precip_chance_pct < 20 {
        resp.today.precip_intensity = None;
        resp.today.precip_arrival = None;
    }

    // Keep weekly[0] synchronized with today
    if let Some(first_day) = resp.weekly.first_mut() {
        if first_day.date == resp.today.date {
            first_day.high_min_f = resp.today.high_min_f;
            first_day.high_max_f = resp.today.high_max_f;
            first_day.low_min_f = resp.today.low_min_f;
            first_day.low_max_f = resp.today.low_max_f;
            first_day.precip_chance_pct = resp.today.precip_chance_pct;
            first_day.precip_type = resp.today.precip_type.clone();
            first_day.condition = resp.today.condition.clone();
            first_day.icon = resp.today.icon.clone();
            first_day.precip_intensity = resp.today.precip_intensity.clone();
            first_day.precip_arrival = resp.today.precip_arrival.clone();
            first_day.freezing_fog_pct = resp.today.freezing_fog_pct;
            first_day.freezing_fog_label = resp.today.freezing_fog_label.clone();
            first_day.min_visibility_mi = resp.today.min_visibility_mi;
            first_day.csgd_rainfall = resp.today.csgd_rainfall;
            first_day.min_bridge_temp_f = resp.today.min_bridge_temp_f;
            first_day.min_road_temp_f = resp.today.min_road_temp_f;
            first_day.bridge_ice_risk_pct = resp.today.bridge_ice_risk_pct;
        }
    }
    // Populate tomorrow's (weekly[1]) arrival time & intensity from hourly if covered
    if let Some(day1) = resp.weekly.get_mut(1) {
        let d1_hrs: Vec<&models::HourlyForecast> = resp
            .hourly
            .iter()
            .filter(|h| h.time_iso.starts_with(&day1.date))
            .collect();
        if !d1_hrs.is_empty() {
            let max_p = d1_hrs.iter().map(|h| h.precip_chance_pct).max().unwrap_or(0);
            let thresh = if max_p >= 50 { 30 } else { 20 };
            if let Some(first_wet) = d1_hrs.iter().find(|h| {
                h.precip_chance_pct >= thresh
                    && (!h.precip_type.eq_ignore_ascii_case("None")
                        || is_active_precip_text(&h.condition))
            }) {
                let d1_has_thunder = d1_hrs
                    .iter()
                    .any(|h| h.condition.to_ascii_lowercase().contains("thunder") || h.icon == "storm");
                let mut r = d1_hrs
                    .iter()
                    .filter(|h| h.precip_chance_pct >= 20)
                    .map(|h| severity_rank(&h.precip_severity))
                    .max()
                    .unwrap_or(1);
                if r >= 4 && !d1_has_thunder {
                    r = 3;
                }
                if r == 0 {
                    r = 1;
                }
                day1.precip_intensity = Some(rank_to_severity(r).to_string());
                day1.precip_arrival = Some(format!("~{}", first_wet.hour_label));
            }
        }
    }
}

async fn build_home_forecast(
    state: &Arc<AppState>,
    loc: LocationSpec,
    simulate_ai_down: bool,
) -> anyhow::Result<HomeResponse> {
    let raob_site = services::raob::sounding_site_for_wfo(&loc.wfo);
    let today_central_date = {
        let now_u = Utc::now();
        let off = services::solar::us_central_offset_hours_utc(now_u);
        (now_u + chrono::Duration::hours(off as i64))
            .format("%Y-%m-%d")
            .to_string()
    };
    let (alerts, obs_pair, afd, spc, raob, prewarmed_history, _) = tokio::join!(
        get_cached_domain_alerts(state, &loc),
        resolve_live_obs_for_location(state, &loc, None, None),
        get_cached_afd(state, &loc.wfo),
        get_cached_spc_day1(state),
        services::raob::fetch_latest_raob(&state.http, &state.cache, raob_site),
        services::history::fetch_on_this_day(
            &state.http,
            &state.cache,
            &state.cfg.nws_user_agent,
            &today_central_date,
        ),
        async {
            if !simulate_ai_down && !state.cfg.force_nws_failover {
                services::ensemble::prewarm_point_open_meteo(
                    &state.http,
                    &state.cache,
                    loc.lat,
                    loc.lon,
                )
                .await;
            }
        }
    );
    let obs = obs_pair.as_ref().map(|(o, _)| o.clone());
    let obs_station_label = obs_pair.as_ref().map(|(_, s)| s.clone());

    let mut effective_cfg = state.cfg.clone();
    if simulate_ai_down {
        effective_cfg.force_nws_failover = true;
    }

    if !effective_cfg.force_nws_failover {
        // 3-tier weather model source chain:
        // Tier 1: Open-Meteo 6-model Physics + AI Hybrid + 133-member Ensembles
        // Tier 2: Direct Zero-Quota NOAA/NWS Gridpoints (api.weather.gov)
        // Tier 3: Independent MET Norway Global ECMWF (api.met.no)
        let (ens_opt, data_tier) = match services::ensemble::fetch_point_ensemble(
            &state.http,
            &state.cache,
            &loc,
            obs.as_ref(),
            Some(&state.ml_mos),
        )
        .await
        {
            Ok(ens) => (Some(ens), "open_meteo"),
            Err(e) => {
                warn!(
                    "Open-Meteo multi-model ensemble unavailable ({}); switching to Tier-2 direct NOAA/NWS grid backup for local AI.",
                    e
                );
                match services::nws::fetch_nws_grid_as_ensemble(
                    &state.http,
                    &state.cache,
                    &state.cfg.nws_user_agent,
                    &loc,
                    obs.as_ref(),
                )
                .await
                {
                    Ok(nws_ens) => (Some(nws_ens), "nws_grid"),
                    Err(e2) => {
                        warn!(
                            "Direct NWS grid backup failed ({}); switching to Tier-3 independent MET Norway ECMWF backup.",
                            e2
                        );
                        match services::ensemble::fetch_met_no_backup_ensemble(
                            &state.http,
                            &state.cache,
                            &state.cfg.nws_user_agent,
                            &loc,
                            obs.as_ref(),
                        )
                        .await
                        {
                            Ok(met_ens) => (Some(met_ens), "met_no"),
                            Err(e3) => {
                                warn!("Tier-3 MET Norway backup also failed: {}", e3);
                                (None, "none")
                            }
                        }
                    }
                }
            }
        };

        if let Some(ens) = ens_opt {
            // Unify HomePage Day 1 Severe Summary with our live Day 1 Severe ML v4 + 3 km REFS + ProbSevere engine
            // whenever a fresh Day 1 /api/severe snapshot is cached (falling back to build_severe_summary on cold miss).
            let mut severe_summary = services::ensemble::build_severe_summary(
                &spc,
                &loc,
                ens.peak_cape,
                ens.peak_gust_mph,
                ens.peak_precip_in,
                ens.min_freezing_level_ft,
                ens.storm_arrival.clone(),
                ens.storm_end.clone(),
            );
            let d1_iso = resolve_spc_day1_base_date(&state).await.format("%Y-%m-%d").to_string();
            let sev_d1_prefix = format!("severe:v5:day1:false:{}:", d1_iso);
            if let Some((mut sev_d1, sev_age)) = state
                .cache
                .get_latest_by_prefix_with_age::<SevereMapResponse>(&sev_d1_prefix)
            {
                if sev_age < 14_400 {
                    apply_live_day1_storm_overlay(&state, &mut sev_d1);
                    if let Some(pt) = sev_d1
                        .points
                        .iter()
                        .find(|p| p.id == loc.id)
                        .or_else(|| {
                            sev_d1.points.iter().min_by(|a, b| {
                                let da = services::nws::haversine_miles(loc.lat, loc.lon, a.lat, a.lon);
                                let db = services::nws::haversine_miles(loc.lat, loc.lon, b.lat, b.lon);
                                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                            })
                        })
                    {
                        if services::nws::haversine_miles(loc.lat, loc.lon, pt.lat, pt.lon) <= 35.0 {
                            severe_summary.tornado_prob_pct = pt.tornado_prob_pct;
                            severe_summary.wind_prob_pct = pt.wind_prob_pct;
                            severe_summary.hail_prob_pct = pt.hail_prob_pct;
                            severe_summary.tornado_intensity = pt.tornado_intensity;
                            severe_summary.wind_intensity = pt.wind_intensity;
                            severe_summary.hail_intensity = pt.hail_intensity;
                            severe_summary.tornado_sig = pt.tornado_sig;
                            severe_summary.wind_sig = pt.wind_sig;
                            severe_summary.hail_sig = pt.hail_sig;
                            let unified_max_i = severe_summary
                                .tornado_intensity
                                .max(severe_summary.wind_intensity)
                                .max(severe_summary.hail_intensity);
                            severe_summary.headline = services::ensemble::severe_summary_headline(unified_max_i);
                            if ens.storm_arrival.is_none() || pt.arrival_time.as_deref() == Some("Now") {
                                severe_summary.arrival_window = pt.arrival_time.clone();
                                severe_summary.end_window = pt.end_time.clone();
                                severe_summary.arrival_t10 = pt.arrival_t10.clone();
                                severe_summary.arrival_t50 = pt.arrival_t50.clone();
                                severe_summary.arrival_t90 = pt.arrival_t90.clone();
                            }
                        }
                    }
                }
            }

            let cached_refs = services::refs::get_cached_refs(&state.cache);
            let cached_goes = services::goes::get_cached_goes(&state.cache);

            // Build preliminary HomeResponse & apply live obs + GOES nudging + reconciliation FIRST
            // so the AI meteorologist reads the EXACT final numbers displayed on screen!
            let mut current = ens.current;
            if let Some(ref lbl) = obs_station_label {
                current.observation_station = lbl.clone();
            }
            if current.temp_f >= 72.0 || ens.today.high_max_f >= 78 {
                let mut ndfd_wbgt_fallback: Option<f64> = None;
                if let Some(bundle) = services::nws::fetch_nws_heat_wbgt(
                    &state.http,
                    &state.cache,
                    &state.cfg.nws_user_agent,
                    &loc,
                )
                .await
                {
                    current.heat_risk_level = bundle.heat_risk_level;
                    current.heat_risk_label = bundle.heat_risk_label;
                    ndfd_wbgt_fallback = bundle.ndfd_wbgt_f;
                    if !bundle.heat_risk_7d.is_empty() {
                        current.heat_risk_7d = Some(bundle.heat_risk_7d);
                    }
                }
                refresh_liljegren_wbgt(&mut current, &loc, ens.today.high_max_f, ndfd_wbgt_fallback);
                // BoM Excess Heat Factor (EHF, Nairn & Fawcett 2015) for early-season unacclimatized Arkansas heat waves
                if ens.weekly.len() >= 3 {
                    let dmt_3d = ens
                        .weekly
                        .iter()
                        .take(3)
                        .map(|d| {
                            let hi = (d.high_min_f + d.high_max_f) as f64 * 0.5;
                            let lo = (d.low_min_f + d.low_max_f) as f64 * 0.5;
                            (hi + lo) * 0.5
                        })
                        .sum::<f64>()
                        / 3.0;
                    let month_idx = (chrono::Datelike::month(&Utc::now()) as usize).saturating_sub(1).min(11);
                    // Arkansas 30-day rolling climatological DMT baseline (lags current month by ~15 days)
                    const AR_PREV30_DMT_F: [f64; 12] = [41.5, 42.0, 48.0, 56.5, 65.5, 73.5, 79.0, 81.0, 77.5, 68.5, 57.5, 47.0];
                    let lat_adj = (34.75 - loc.lat) * 1.4;
                    let dmt_30d = AR_PREV30_DMT_F[month_idx] + lat_adj;
                    if let Some(ehf) = services::wbgt::compute_excess_heat_factor(loc.lat, dmt_3d, dmt_30d) {
                        if ehf.ehf_c2 > 0.0 {
                            current.ehf_c2 = Some(ehf.ehf_c2);
                            current.ehf_label = Some(ehf.label);
                        }
                    }
                }
            }

            let used_stale_om = ens.used_stale_open_meteo;
            let tier_fallback_reason = match data_tier {
                "nws_grid" => Some(
                    "Primary multi-model API rate-limited or temporarily unavailable — serving NOAA NDFD/NBM Direct Grid (Tier-2 Backup) with live observations & AI briefing."
                        .to_string(),
                ),
                "met_no" => Some(
                    "Primary multi-model & NWS Grid APIs temporarily unavailable — serving MET Norway ECMWF Global (Tier-3 Backup) with live observations & AI briefing."
                        .to_string(),
                ),
                "open_meteo" if used_stale_om => Some(
                    "Serving cached multi-model ensemble run with live 5-min Arkansas station & radar updates while upstream Open-Meteo refreshes."
                        .to_string(),
                ),
                _ => None,
            };
            let mut home_resp = HomeResponse {
                location: loc.clone(),
                meta: FailoverMeta {
                    source_mode: "heeler_ai".into(),
                    ai_active: true,
                    ai_model: None,
                    fallback_reason: tier_fallback_reason,
                    generated_at: Utc::now().to_rfc3339(),
                    models_used: Vec::new(),
                },
                alerts: alerts.clone(),
                current,
                today: ens.today,
                hourly: ens.hourly,
                weekly: ens.weekly,
                severe_summary: severe_summary.clone(),
                ai_briefing: AiBriefing {
                    headline: String::new(),
                    summary: String::new(),
                    model_reasoning: String::new(),
                    special_events: Vec::new(),
                    confidence_note: String::new(),
                },
                model_weights: ens.model_weights.clone(),
                on_this_day: prewarmed_history,
                precip_outlook: None,
                road_weather: ens.road_weather,
                arrival_timings: ens.arrival_timings,
                nwp_nowcast_base: None,
            };

            let local_model_temp = home_resp
                .hourly
                .first()
                .map(|h| (h.temp_min_f + h.temp_max_f) as f64 / 2.0);
            let local_model_wind = home_resp.hourly.first().map(|h| h.wind_mph as f64);
            if let Some((refined_obs, refined_lbl)) = resolve_live_obs_for_location(
                state,
                &home_resp.location,
                local_model_temp,
                local_model_wind,
            )
            .await
            {
                let cached_hrrr_s3 = services::s3_nwp::get_cached_hrrr_s3(&state.cache);
                let already_nudged_same_obs = data_tier == "open_meteo"
                    && obs
                        .as_ref()
                        .and_then(|o| o.temp_f)
                        .zip(refined_obs.temp_f)
                        .map(|(t0, t1)| (t1 - t0).abs() < 0.8)
                        .unwrap_or(false);
                let prior_high_nudge = if already_nudged_same_obs {
                    0
                } else if let Some(live_t) = refined_obs.temp_f {
                    apply_realtime_bias_nudging(&mut home_resp, live_t, cached_hrrr_s3.as_ref())
                } else {
                    0
                };
                apply_live_obs_overlay(&mut home_resp, &refined_obs, Some(&refined_lbl));
                if let Some(ref goes_snap) = cached_goes {
                    apply_goes_daytime_cloud_nudging(
                        &mut home_resp,
                        goes_snap,
                        prior_high_nudge,
                    );
                }
            }
            let mrms_conv_frac = mrms_convective_fraction(&state.cache);
            apply_nowcast_seamless_blend_with_regime(&mut home_resp, mrms_conv_frac);
            reconcile_home_forecast(&mut home_resp);

            // Derive Tonight's Upcoming Low strictly aligned with tomorrow morning's calibrated
            // ML-MOS daily low (`weekly[1]`) so the AI briefing ALWAYS matches the 7-day forecast card
            // and never confuses today's already-passed morning low with tonight's temperature!
            let now_ct_hr = {
                let now_u = Utc::now();
                let off = services::solar::us_central_offset_hours_utc(now_u);
                chrono::Timelike::hour(&(now_u + chrono::Duration::hours(off as i64)))
            };
            let tonight_low = if now_ct_hr < 6 {
                // Between midnight and 5:59 AM CT, the upcoming dawn low is still `today`'s low!
                Some((home_resp.today.low_min_f, home_resp.today.low_max_f))
            } else {
                home_resp
                    .weekly
                    .get(1)
                    .map(|d| (d.low_min_f, d.low_max_f))
                    .or_else(|| {
                        let mut lo_min = i32::MAX;
                        let mut lo_max = i32::MAX;
                        for h in &home_resp.hourly {
                            let hr = h.time_iso.get(11..13).and_then(|s| s.parse::<u32>().ok()).unwrap_or(12);
                            if hr >= 18 || hr <= 8 {
                                lo_min = lo_min.min(h.temp_min_f);
                                lo_max = lo_max.min(h.temp_max_f);
                            }
                        }
                        if lo_min < i32::MAX {
                            Some((lo_min, lo_max.max(lo_min + 1)))
                        } else {
                            None
                        }
                    })
            };
            let effective_upcoming_low = if now_ct_hr >= 11 {
                tonight_low.map(|(l, _)| l).unwrap_or(home_resp.today.low_min_f)
            } else {
                home_resp.today.low_min_f
            };
            let tomorrow_high = home_resp.weekly.get(1).map(|d| (d.high_min_f, d.high_max_f));
            let local_alert_labels: Vec<String> = home_resp
                .alerts
                .iter()
                .filter(|a| a.local_match)
                .take(4)
                .map(|a| {
                    if a.headline.is_empty() {
                        a.event.clone()
                    } else {
                        format!("{} ({})", a.event, a.headline)
                    }
                })
                .collect();

            let (_, _, dp_tag) = services::ai_analyst::arkansas_time_context();
            let rag_chunks = state.rag.retrieve_for_forecast_with_low(
                &loc,
                &home_resp.today,
                &severe_summary,
                dp_tag,
                effective_upcoming_low,
                3,
            );
            let mut rag_context = state.rag.format_prompt_context(&rag_chunks);
            if let Some(ref sounding) = raob {
                let raob_line = format!(
                    "LIVE OBSERVED UPPER-AIR BALLOON SOUNDING (REAL MEASURED ATMOSPHERE): {}\n",
                    sounding.summary
                );
                rag_context = format!("{}{}", raob_line, rag_context);
            }

            if let Some(ref snap) = cached_refs {
                if let Some(storm_note) = snap.ai_home_storm_note_at(&loc.id, loc.lat, loc.lon) {
                    rag_context = format!(
                        "ACTIVE 3 KM STORM-SCALE ENSEMBLE SIGNAL (NOAA REFS): {}\n{}",
                        storm_note, rag_context
                    );
                }
            }

            // Inject strictly point-scoped (25-mile radius) 0–2 hr AI radar nowcast so distant
            // storms across Arkansas never bleed into a dry city's local briefing!
            if let Some(nowcast_snap) = services::nowcast::get_cached_nowcast(&state.cache) {
                if let Some(nowcast_note) =
                    nowcast_snap.ai_nowcast_note_for_point(loc.lat, loc.lon, &loc.name)
                {
                    rag_context = format!(
                        "LIVE 0-2 HR LOCAL AI RADAR NOWCAST (HEELER NEXRAD, 25-MI RADIUS): {}\n{}",
                        nowcast_note, rag_context
                    );
                }
            }

            if let Some(ref goes_snap) = cached_goes {
                if let Some(goes_note) = goes_snap.ai_local_satellite_note(loc.lat, loc.lon) {
                    rag_context = format!(
                        "LIVE LOCAL GOES-19 SATELLITE & GLM LIGHTNING: {}\n{}",
                        goes_note, rag_context
                    );
                }
            }

            if let Some(hrrr_snap) = services::s3_nwp::get_cached_hrrr_s3(&state.cache) {
                if let Some(hrrr_note) = hrrr_snap.ai_home_note(&loc.id, loc.lat, loc.lon) {
                    rag_context = format!(
                        "DIRECT 3 KM NOAA HRRR LOCAL SIGNAL: {}\n{}",
                        hrrr_note, rag_context
                    );
                }
            }
            if let Some(ec_snap) = services::s3_nwp::get_cached_ecmwf_s3(&state.cache) {
                if let Some(ec_note) = ec_snap.ai_upper_air_note() {
                    rag_context = format!(
                        "DIRECT ECMWF IFS 0.25° UPPER-AIR/PWAT: {}\n{}",
                        ec_note, rag_context
                    );
                }
            }
            if let Some(subhf_snap) = services::s3_nwp::get_cached_hrrr_subhf(&state.cache) {
                if let Some(t_note) = subhf_snap.ai_city_timing_note(&loc.id, loc.lat, loc.lon) {
                    rag_context = format!(
                        "15-MINUTE HRRR CONVECTIVE TIMING: {}\n{}",
                        t_note, rag_context
                    );
                }
            }

            let home_ai_ctx = services::ai_analyst::HomeAiContext {
                current: &home_resp.current,
                tonight_low,
                tomorrow_high,
                local_alerts: &local_alert_labels,
                local_hour_ct: now_ct_hr,
                precip_outlook: home_resp.precip_outlook.as_ref(),
                city_name: &loc.name,
                road_weather: home_resp.road_weather.as_ref(),
                arrival_timings: home_resp.arrival_timings.as_ref(),
                csgd_today: home_resp.today.csgd_rainfall,
            };

            match services::ai_analyst::synthesize_daily_briefing(
                &state.http,
                &effective_cfg,
                &loc,
                &home_resp.today,
                &severe_summary,
                &home_resp.model_weights,
                afd.as_deref(),
                if rag_context.is_empty() {
                    None
                } else {
                    Some(rag_context.as_str())
                },
                Some(&home_ai_ctx),
            )
            .await
            {
                Ok((mut ai_briefing, ai_model_used)) => {
                    // After 11 AM, strip already-passed morning freeze tags when tonight's upcoming low is >= 34°F
                    // while preserving active elevated-bridge icing warnings when bridge decks drop <= 32°F!
                    let keep_bridge_ev = home_resp.today.bridge_ice_risk_pct.unwrap_or(0) >= 25
                        || home_resp
                            .road_weather
                            .as_ref()
                            .map(|r| r.min_bridge_temp_f <= 32.0 && r.max_bridge_ice_risk_pct >= 25)
                            .unwrap_or(false);
                    if now_ct_hr >= 11 && effective_upcoming_low >= 34 {
                        home_resp.today.special_events.retain(|ev| {
                            let e = ev.to_ascii_lowercase();
                            if keep_bridge_ev && (e.contains("bridge") || e.contains("overpass")) {
                                return true;
                            }
                            !e.contains("sub-freezing") && !e.contains("hard freeze") && !e.contains("freeze")
                        });
                    }
                    for ev in &ai_briefing.special_events {
                        if !home_resp.today.special_events.contains(ev) {
                            home_resp.today.special_events.push(ev.clone());
                        }
                    }
                    if ai_briefing.special_events.is_empty() {
                        ai_briefing.special_events = home_resp.today.special_events.clone();
                    }

                    if !loc.id.starts_with("pt-") {
                        state.cache.archive_forecast(
                            &loc.id,
                            &home_resp.today.date,
                            "heeler_ai",
                            home_resp.today.high_min_f,
                            home_resp.today.high_max_f,
                            home_resp.today.low_min_f,
                            home_resp.today.low_max_f,
                            home_resp.today.precip_chance_pct,
                        );
                    }
                    // Interval bounds & sky predictors for closed-loop ACI are logged strictly in verification.rs
                    // alongside the fair 6-hourly p50 forecast so point + [p10, p90] bounds never desync!

                    let mut models_used = match data_tier {
                        "nws_grid" => vec!["NOAA NDFD/NBM Direct Grid (Tier-2 Backup)".into()],
                        "met_no" => vec!["MET Norway ECMWF (Euro) Global (Tier-3 Backup)".into()],
                        _ => vec![
                            "NOAA NBM 2.5km".into(),
                            "NOAA HRRR 3km".into(),
                            "NOAA RRFS 3km".into(),
                            "ECMWF IFS 9km (Euro)".into(),
                            "ECMWF AIFS (Euro AI)".into(),
                            "NOAA GFS".into(),
                            "DWD ICON".into(),
                            "CMC RDPS+GEM".into(),
                            "UK Met Office (PoP/Precip)".into(),
                            "NOAA AI-GFS (Days 4–7)".into(),
                        ],
                    };
                    if ens.ensemble_member_count > 1 {
                        let has_dwd_eps = services::s3_nwp::get_cached_dwd_icon_eps_direct(&state.cache).is_some();
                        let has_eccc_geps = services::s3_nwp::get_cached_eccc_geps_direct(&state.cache).is_some();
                        let badge = if ens.ensemble_member_count <= 65 && (has_dwd_eps || has_eccc_geps) {
                            let centers_f = (has_dwd_eps as u8) + (has_eccc_geps as u8);
                            format!(
                                "{}-Member {}-Center Direct Ensemble (DWD ICON-EPS + ECCC GEPS)",
                                ens.ensemble_member_count,
                                centers_f.max(1)
                            )
                        } else {
                            let centers_n = if has_dwd_eps && ens.ensemble_member_count > 182 { 5 } else { 4 };
                            let mut parts = vec!["ECMWF IFS/AIFS", "NOAA GEFS/AI-GEFS"];
                            if has_dwd_eps && ens.ensemble_member_count > 182 {
                                parts.push("DWD ICON-EPS");
                            }
                            parts.push(if has_eccc_geps { "ECCC GEPS" } else { "Canadian CMC" });
                            parts.push("UKMO");
                            format!(
                                "{}-Member {}-Center Dual-AI Grand Ensemble ({})",
                                ens.ensemble_member_count,
                                centers_n,
                                parts.join(" + ")
                            )
                        };
                        models_used.push(badge);
                    }
                    if let Some(ref sounding) = raob {
                        models_used.push(format!("Live {} Balloon Sounding (RAOB)", sounding.station_id));
                    }
                    if let Some(ref snap) = cached_refs {
                        models_used.push(format!(
                            "NOAA REFS 3km ({}-Member Storm-Scale Ensemble)",
                            snap.members
                        ));
                    }
                    if services::s3_nwp::get_cached_rtma_s3(&state.cache).is_some() {
                        models_used.push("NOAA RTMA 2.5km Terrain Analysis".into());
                    }
                    if services::s3_nwp::get_cached_urma_latest(&state.cache).is_some() {
                        models_used.push("NOAA URMA 2.5km Reference Analysis".into());
                    }
                    // Only list Direct S3 forecast models that actually fused into this data_tier!
                    if data_tier == "open_meteo" {
                        if services::s3_nwp::get_cached_nbm_s3(&state.cache).is_some() {
                            models_used.push("NOAA NBM v5.1 2.5km Direct S3 (12h TMAX/TMIN)".into());
                        }
                        if services::s3_nwp::get_cached_hrrr_s3(&state.cache).is_some() {
                            models_used.push("NOAA HRRR 3km Direct S3 (STP/Smoke/P-Type)".into());
                        }
                        if services::s3_nwp::get_cached_ecmwf_s3(&state.cache).is_some() {
                            models_used.push("ECMWF IFS 0.1°/0.25° Direct Open-Data (Upper-Air/Warm-Nose/PWAT)".into());
                        }
                        if services::s3_nwp::get_cached_rrfs_s3(&state.cache).is_some() {
                            models_used.push("NOAA RRFS v1 3km Direct CONUS S3 (Hourly/Soil/Snow)".into());
                        }
                        if services::s3_nwp::get_cached_ecmwf_aifs(&state.cache).is_some() {
                            models_used.push("ECMWF AIFS v2 Direct Open-Data (Days 2–7 AI)".into());
                        }
                        if services::s3_nwp::get_cached_noaa_aigfs(&state.cache).is_some() {
                            models_used.push("NOAA AIGFS v1.1 Direct S3 (Days 4–16 AI)".into());
                        }
                        if services::s3_nwp::get_cached_dwd_icon_direct(&state.cache).is_some() {
                            models_used.push("DWD ICON 13km + 40-Member ICON-EPS Direct Open-Data".into());
                        }
                        if services::s3_nwp::get_cached_eccc_direct(&state.cache).is_some() {
                            models_used.push("ECCC RDPS 10km / GDPS 15km + 21-Member GEPS Direct MSC Datamart".into());
                        }
                        if services::s3_nwp::get_cached_hrrr_subhf(&state.cache)
                            .map(|s| s.ar_summary.active_storms)
                            .unwrap_or(false)
                        {
                            models_used.push("NOAA HRRR 15-Min Sub-Hourly Storm Tracker".into());
                        }
                        models_used.push("METRo 1D Implicit Bridge-Deck & Roadbed Solver".into());
                        if state.ml_mos.is_active() {
                            models_used.push(state.ml_mos.model_badge());
                        }
                    }
                    if services::microclimate::is_active() {
                        models_used.push("Arkansas Neural Kriging 3D Microclimate".into());
                    }
                    models_used.push(format!("Local AI ({})", ai_model_used));

                    home_resp.meta.ai_model = Some(ai_model_used);
                    home_resp.meta.models_used = models_used;
                    home_resp.ai_briefing = ai_briefing;

                    if !simulate_ai_down {
                        services::verification::log_home_hourly_predictions(
                            &state.cache,
                            &home_resp.location.id,
                            &home_resp.location.asos_station,
                            &home_resp.hourly,
                        );
                        services::verification::log_home_hazard_and_pavement_predictions(
                            &state.cache,
                            &home_resp.location.id,
                            &home_resp.location.asos_station,
                            &home_resp.hourly,
                            &home_resp.weekly,
                            home_resp.arrival_timings.as_ref(),
                        );
                        state.cache.flush_ocv_telemetry();
                    }
                    return Ok(home_resp);
                }
                Err(ai_err) => {
                    warn!(
                        "Ollama AI unavailable ({}), failing over to live NWS data",
                        ai_err
                    );
                }
            }
        }
    }

    // Tier-2/3 Redundant Failover: Live National Weather Service (api.weather.gov),
    // or independent MET Norway ECMWF if api.weather.gov is also offline.
    let (current, today, hourly, weekly, detailed_summary, failover_label) = match
        services::nws::fetch_nws_failover_forecast(&state.http, &state.cfg.nws_user_agent, &loc)
            .await
    {
        Ok((c, t, h, w, s)) => (c, t, h, w, s, "National Weather Service"),
        Err(nws_err) => {
            warn!(
                "NWS failover forecast also unreachable ({}); falling back to independent MET Norway ECMWF.",
                nws_err
            );
            let met = services::ensemble::fetch_met_no_backup_ensemble(
                &state.http,
                &state.cache,
                &state.cfg.nws_user_agent,
                &loc,
                obs.as_ref(),
            )
            .await?;
            let summary = format!(
                "MET Norway ECMWF global backup forecast for {}, {}: {} with highs around {}–{}°F and lows {}–{}°F.",
                loc.name, loc.state, met.today.condition, met.today.high_min_f, met.today.high_max_f, met.today.low_min_f, met.today.low_max_f
            );
            (met.current, met.today, met.hourly, met.weekly, summary, "MET Norway ECMWF Global Backup")
        }
    };
    let severe_summary =
        services::ensemble::build_severe_summary(&spc, &loc, 0, 15, 0.0, 18_000.0, None, None);
    let reason = if simulate_ai_down {
        format!("Simulated AI outage — showing automatic {} failover", failover_label)
    } else {
        format!("Local AI engine unavailable — automatically failed over to live {} data", failover_label)
    };

    let on_this_day = services::history::fetch_on_this_day(
        &state.http,
        &state.cache,
        &state.cfg.nws_user_agent,
        &today.date,
    )
    .await;

    let mut failover_resp = HomeResponse {
        location: loc,
        meta: FailoverMeta {
            source_mode: "nws_failover".into(),
            ai_active: false,
            ai_model: None,
            fallback_reason: Some(reason.clone()),
            generated_at: Utc::now().to_rfc3339(),
            models_used: vec!["National Weather Service (api.weather.gov)".into()],
        },
        alerts,
        current,
        today,
        hourly,
        weekly,
        severe_summary,
        ai_briefing: AiBriefing {
            headline: "NWS Failover Mode Active".into(),
            summary: detailed_summary,
            model_reasoning: reason,
            special_events: vec![],
            confidence_note:
                "Serving live official National Weather Service point guidance while Heeler AI is offline."
                    .into(),
        },
        model_weights: vec![],
        on_this_day,
        precip_outlook: None,
        road_weather: None,
        arrival_timings: None,
        nwp_nowcast_base: None,
    };
    reconcile_home_forecast(&mut failover_resp);
    Ok(failover_resp)
}

async fn precip_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<PrecipQuery>,
) -> impl IntoResponse {
    let allow_simulate_down =
        is_authorized_local_admin(&state, peer.ip(), &headers) && q.simulate_ai_down;
    let tf = match q.timeframe.as_deref() {
        Some("3d") => "3d",
        Some("7d") => "7d",
        _ => "1d",
    };
    let pt = match q.precip_type.as_deref() {
        Some("rain") => "rain",
        Some("snow") => "snow",
        Some("ice") => "ice",
        Some("sleet") => "sleet",
        Some("fzfg") => "fzfg",
        _ => "all",
    };

    let (_, _, dp) = services::ai_analyst::arkansas_time_context();
    let cache_key = format!("precip:v2:{}:{}:{}:{}", tf, pt, allow_simulate_down, dp);
    let prefix = format!("precip:v2:{}:{}:{}:", tf, pt, allow_simulate_down);
    if let Some(cached) = state.cache.get_fresh::<PrecipMapResponse>(&cache_key) {
        return (StatusCode::OK, Json(json!(cached)));
    }

    // Stale-While-Revalidate: 30-min cap on live METAR-backed `fzfg`, 12h cap on synoptic QPF maps
    let swr_cap_secs: i64 = if pt == "fzfg" { 1_800 } else { 43_200 };
    if !allow_simulate_down {
        if let Some((stale, age_s)) = state
            .cache
            .get_stale_with_age::<PrecipMapResponse>(&cache_key)
            .or_else(|| state.cache.get_latest_by_prefix_with_age::<PrecipMapResponse>(&prefix))
        {
            if age_s < swr_cap_secs {
                let should_spawn = state
                    .home_inflight
                    .lock()
                    .map(|mut s| s.insert(cache_key.clone()))
                    .unwrap_or(false);
                if should_spawn {
                    if let Ok(permit) = Arc::clone(&state.swr_sem).try_acquire_owned() {
                        let bg_state = Arc::clone(&state);
                        let bg_key = cache_key.clone();
                        let tf_s = tf.to_string();
                        let pt_s = pt.to_string();
                        tokio::spawn(async move {
                            let _permit = permit;
                            let _guard = InflightGuard {
                                state: Arc::clone(&bg_state),
                                key: bg_key.clone(),
                            };
                            if let Ok(resp) = build_precip_response(&bg_state, &tf_s, &pt_s, false).await {
                                let ttl_s = if pt_s == "fzfg" {
                                    if resp.meta.source_mode == "heeler_ai" && resp.meta.models_used.iter().any(|m| m.contains("HRRR") || m.contains("NBM")) {
                                        600
                                    } else {
                                        180
                                    }
                                } else {
                                    3600
                                };
                                bg_state.cache.set(&bg_key, &resp, ttl_s);
                            }
                        });
                    } else if let Ok(mut s) = state.home_inflight.lock() {
                        s.remove(&cache_key);
                    }
                }
                return (StatusCode::OK, Json(json!(stale)));
            }
        }
    }

    match build_precip_response(&state, tf, pt, allow_simulate_down).await {
        Ok(resp) => {
            let ttl_s = if pt == "fzfg" {
                if resp.meta.source_mode == "heeler_ai"
                    && resp.meta.models_used.iter().any(|m| m.contains("HRRR") || m.contains("NBM"))
                {
                    600
                } else {
                    180
                }
            } else {
                3600
            };
            state.cache.set(&cache_key, &resp, ttl_s);
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            warn!("GET /api/precip failed: {}", e);
            if let Some(stale) = state.cache.get_stale::<PrecipMapResponse>(&cache_key) {
                return (StatusCode::OK, Json(json!(stale)));
            }
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "Precipitation map is temporarily unavailable. Please try again in a moment."})),
            )
        }
    }
}

async fn build_precip_response(
    state: &Arc<AppState>,
    tf: &str,
    pt: &str,
    simulate_ai_down: bool,
) -> anyhow::Result<PrecipMapResponse> {
    if pt == "fzfg" {
        let (points, max_fzfg_pct, min_vis_ar) = services::ensemble::compute_domain_spatial_freezing_fog(
            &state.cache,
            &state.cfg.data_dir,
            tf,
        );
        let mut effective_cfg = state.cfg.clone();
        if simulate_ai_down {
            effective_cfg.force_nws_failover = true;
        }
        let mut ar_pts: Vec<&models::PrecipPoint> = points.iter().filter(|p| p.in_arkansas).collect();
        ar_pts.sort_by(|a, b| {
            b.freezing_fog_pct
                .unwrap_or(0)
                .cmp(&a.freezing_fog_pct.unwrap_or(0))
                .then_with(|| {
                    a.min_visibility_mi
                        .unwrap_or(15.0)
                        .partial_cmp(&b.min_visibility_mi.unwrap_or(15.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });
        let mut picked: Vec<&models::PrecipPoint> = ar_pts.into_iter().take(6).collect();
        for anchor in ["fayetteville-ar", "little-rock-ar", "jonesboro-ar", "texarkana-ar", "fort-smith-ar"] {
            if picked.len() >= 10 {
                break;
            }
            if let Some(p) = points.iter().find(|p| p.id == anchor) {
                if !picked.iter().any(|x| x.id == p.id) {
                    picked.push(p);
                }
            }
        }
        let ar_region_tag = |lat: f64, lon: f64| -> &'static str {
            let ns = if lat >= 35.65 {
                "North"
            } else if lat <= 34.05 {
                "South"
            } else {
                ""
            };
            let ew = if lon <= -93.15 {
                "West"
            } else if lon >= -91.35 {
                "East"
            } else {
                ""
            };
            match (ns, ew) {
                ("North", "West") => "NW AR",
                ("North", "East") => "NE AR",
                ("North", "") => "North-Central AR",
                ("South", "West") => "SW AR",
                ("South", "East") => "SE AR",
                ("South", "") => "South-Central AR",
                ("", "West") => "West-Central AR",
                ("", "East") => "East-Central AR",
                _ => "Central AR",
            }
        };
        let top_pts: String = picked
            .into_iter()
            .map(|p| {
                let win = p
                    .freezing_fog_window
                    .as_deref()
                    .map(|w| format!(", window {}", w))
                    .unwrap_or_default();
                let live = if p.live_fzfg_active.unwrap_or(false) {
                    " [LIVE METAR FZFG]"
                } else {
                    ""
                };
                let loc_tag = if p.in_arkansas {
                    ar_region_tag(p.lat, p.lon).to_string()
                } else {
                    p.state.clone()
                };
                format!(
                    "{} ({}): {}% risk, min vis {}{}{}",
                    p.name,
                    loc_tag,
                    p.freezing_fog_pct.unwrap_or(0),
                    p.worst_case_label,
                    win,
                    live
                )
            })
            .collect::<Vec<_>>()
            .join(" | ");
        let goes_note = services::goes::get_cached_goes(&state.cache)
            .and_then(|g| g.ai_satellite_note(34.80, -92.20))
            .map(|n| format!(" Live GOES-19 satellite: {}", n))
            .unwrap_or_default();
        let tf_plain = match tf {
            "3d" => "72 hours (3 days)",
            "7d" => "72 hours (high-resolution visibility window)",
            _ => "24 hours",
        };
        let min_vis_txt = min_vis_ar
            .map(|v| if v >= 10.0 { "10+ miles".to_string() } else { format!("{:.2} miles", v) })
            .unwrap_or_else(|| "10+ miles".to_string());
        let fzfg_fallback = if max_fzfg_pct >= 20 {
            format!(
                "Across Arkansas over the next {}, freezing fog risk peaks near {}% with lowest modeled surface visibility near {}. Watch elevated bridges, overpasses, and river valleys for localized slick rime frost.",
                tf_plain, max_fzfg_pct, min_vis_txt
            )
        } else {
            format!(
                "Across Arkansas over the next {}, freezing fog risk remains low (peak {}%, lowest visibility near {}), with no widespread rime-frost travel hazards indicated.",
                tf_plain, max_fzfg_pct, min_vis_txt
            )
        };
        let (ai_summary, ai_active, ai_model_used, source_mode, reason) =
            match services::ai_analyst::synthesize_short_discussion(
                &state.http,
                &effective_cfg,
                &format!("next {} freezing fog and surface visibility outlook", tf_plain),
                &format!(
                    "Window=next {}, Peak Arkansas Freezing Fog Risk={}%, Lowest Arkansas Surface Visibility={}. (Do NOT quote rain or snow inches; discuss ONLY freezing fog risk %, visibility in miles, timing, and bridge/valley slick spots.) Sample cities: {}{}",
                    tf_plain, max_fzfg_pct, min_vis_txt, top_pts, goes_note
                ),
            )
            .await
            {
                Ok((txt, used_model)) => {
                    if services::ai_analyst::verify_grounded_fzfg_prose(&txt, max_fzfg_pct, min_vis_ar) {
                        (txt, true, Some(used_model), "heeler_ai".to_string(), None)
                    } else {
                        (
                            fzfg_fallback,
                            false,
                            None,
                            "nws_failover".to_string(),
                            Some("AI freezing fog summary failed grounding check; showing verified visibility guidance.".to_string()),
                        )
                    }
                }
                Err(e) => (
                    fzfg_fallback,
                    false,
                    None,
                    "nws_failover".to_string(),
                    Some(format!("AI summary unavailable ({}); showing deterministic visibility guidance.", e)),
                ),
            };
        return Ok(PrecipMapResponse {
            timeframe: tf.into(),
            precip_type: pt.into(),
            meta: FailoverMeta {
                source_mode,
                ai_active,
                ai_model: ai_model_used,
                fallback_reason: reason,
                generated_at: Utc::now().to_rfc3339(),
                models_used: {
                    let mut m = Vec::new();
                    if services::s3_nwp::get_cached_hrrr_s3(&state.cache).is_some() {
                        m.push("NOAA HRRR 3km VIS:surface".into());
                    }
                    if services::s3_nwp::get_cached_nbm_s3(&state.cache).is_some() {
                        m.push("NOAA NBM v5.1 2.5km VIS & P(<1mi)".into());
                    }
                    if state
                        .cache
                        .get_fresh::<Vec<services::nws::DomainStationObs>>("domain_obs_mesh:v1")
                        .or_else(|| {
                            state
                                .cache
                                .get_stale::<Vec<services::nws::DomainStationObs>>("domain_obs_mesh:v1")
                        })
                        .is_some()
                    {
                        m.push("IEM/NWS Live Airport Visibility Mesh".into());
                    }
                    if services::goes::get_cached_goes(&state.cache).is_some() {
                        m.push("GOES-19 2km Fog/Stratus".into());
                    }
                    m.push("USGS 1km Valley Drainage DEM".into());
                    m.push("METRo 1D Bridge-Deck & Roadbed Solver".into());
                    m
                },
            },
            ai_summary,
            points,
            max_most_likely_in: 0.0,
            max_worst_case_in: 0.0,
            refs_3km: None,
            max_freezing_fog_pct: Some(max_fzfg_pct),
            min_visibility_mi: min_vis_ar,
        });
    }

    let ((mut points, max_likely, max_worst), used_nws_qpf) = match services::ensemble::fetch_domain_spatial_precip(
        &state.http,
        &state.cache,
        tf,
        pt,
    )
    .await
    {
        Ok(res) => (res, false),
        Err(e) => {
            warn!(
                "Spatial precip multi-model unavailable ({}); switching to zero-quota direct NOAA/NWS QPF grid backup.",
                e
            );
            let res = services::nws::fetch_nws_spatial_precip_backup(
                &state.http,
                &state.cache,
                &state.cfg.nws_user_agent,
                tf,
                pt,
            )
            .await?;
            (res, true)
        }
    };
    // Only attach 24-hour Day-1 REFS storm-scale QPF/FFRI on the `1d` timeframe
    // (never inject Day-1 REFS rain totals into 3d/7d/ice/sleet AI discussions!)
    let refs_snap = if tf == "1d" {
        services::refs::fetch_refs_3km_snapshot(&state.cache, &state.cfg.data_dir)
            .await
            .ok()
    } else {
        None
    };
    if let Some(ref snap) = refs_snap {
        for p in &mut points {
            if let Some(cm) = snap.cities.get(&p.id) {
                p.refs_lpmm_qpf_in = Some(cm.lpmm_qpf_d1_in);
                p.refs_ffri_pct = Some(cm.ffri_d1);
                p.refs_apcp2_pct = Some(cm.apcp2_d1);
                p.refs_asnow1_pct = Some(cm.asnow1_d1);
                p.refs_asnow3_pct = Some(cm.asnow3_d1);
            }
        }
    }
    let refs_precip_summary = refs_snap.as_ref().map(|s| s.precip_summary());
    let refs_precip_note = if tf == "1d" && (pt == "all" || pt == "rain") {
        refs_snap
            .as_ref()
            .map(|s| format!(" {}", s.ai_precip_facts()))
            .unwrap_or_default()
    } else {
        String::new()
    };
    let nowcast_precip_note = if tf == "1d" {
        let mut s = services::nowcast::get_cached_nowcast(&state.cache)
            .and_then(|n| n.ai_nowcast_note())
            .map(|note| format!(" Live 0-2 hr AI radar nowcast: {}", note))
            .unwrap_or_default();
        if let Some(g_note) = services::goes::get_cached_goes(&state.cache)
            .and_then(|g| g.ai_satellite_note(34.80, -92.20))
        {
            s.push_str(&format!(" Live GOES-19 satellite: {}", g_note));
        }
        if let Some(ec_note) = services::s3_nwp::get_cached_ecmwf_s3(&state.cache)
            .and_then(|e| e.ai_upper_air_note())
        {
            s.push_str(&format!(" {}", ec_note));
        }
        s
    } else if let Some(ec_note) = services::s3_nwp::get_cached_ecmwf_s3(&state.cache)
        .and_then(|e| e.ai_upper_air_note())
    {
        format!(" {}", ec_note)
    } else {
        String::new()
    };
    // 1. Apply MRMS 1 km QPE verification calibration strictly to NWP totals FIRST (never distort live calibrated radar QPF!)
    let mut max_likely = max_likely;
    let mut max_worst = max_worst;
    if tf == "1d" && pt == "all" {
        let sc = state.cache.compute_storm_verification_scorecard(60);
        if sc.calibration_active && (sc.qpf_scale - 1.0).abs() > 0.01 {
            let qs = sc.qpf_scale.clamp(0.85, 1.15);
            max_likely = 0.0;
            max_worst = 0.0;
            for p in &mut points {
                p.most_likely_min_in = ((p.most_likely_min_in * qs) * 100.0).round() / 100.0;
                p.most_likely_max_in = (((p.most_likely_max_in * qs) * 100.0).round() / 100.0).max(p.most_likely_min_in);
                p.worst_case_min_in = ((p.worst_case_min_in * qs) * 100.0).round() / 100.0;
                p.worst_case_max_in = (((p.worst_case_max_in * qs) * 100.0).round() / 100.0)
                    .max(p.worst_case_min_in)
                    .max(p.most_likely_max_in);
                if p.most_likely_max_in >= 0.01 {
                    p.most_likely_label = format!("{:.2}–{:.2}\"", p.most_likely_min_in, p.most_likely_max_in);
                }
                if p.worst_case_max_in >= 0.01 {
                    p.worst_case_label = format!("{:.2}–{:.2}\"", p.worst_case_min_in, p.worst_case_max_in);
                }
                if p.in_arkansas {
                    if p.most_likely_max_in > max_likely {
                        max_likely = p.most_likely_max_in;
                    }
                    if p.worst_case_max_in > max_worst {
                        max_worst = p.worst_case_max_in;
                    }
                }
            }
        }
    }
    // 2. Fuse live 0–2 hr Dual-Pol MRMS/AI Nowcast QPF seamlessly into `1d` rain/all totals while enforcing
    //    strict invariants: `most_likely_min <= most_likely_max <= worst_case_max`, `worst_case_min <= worst_case_max`,
    //    and upgrading `"Dry"` -> `"Rain"` whenever active radar rain is fused!
    if tf == "1d" && matches!(pt, "all" | "rain") {
        let mut updated_any = false;
        for p in &mut points {
            if let Some((nc_pt, nc_nbr)) = services::nowcast::sample_nowcast_2h_qpf_point(p.lat, p.lon) {
                if nc_pt >= 0.05 || nc_nbr >= 0.15 {
                    let pt_r = (nc_pt * 100.0).round() / 100.0;
                    let pt_hi_r = ((nc_pt * 1.15) * 100.0).round() / 100.0;
                    let nbr_r = (nc_nbr * 100.0).round() / 100.0;
                    if nc_pt >= 0.05 {
                        if pt_r > p.most_likely_min_in {
                            p.most_likely_min_in = pt_r;
                            updated_any = true;
                        }
                        if pt_hi_r > p.most_likely_max_in {
                            p.most_likely_max_in = pt_hi_r;
                            updated_any = true;
                        }
                        p.most_likely_max_in = p.most_likely_max_in.max(p.most_likely_min_in);
                        if p.prob_pct < 75 {
                            p.prob_pct = 75;
                        }
                    } else if nc_nbr >= 0.15 && p.prob_pct < 35 {
                        p.prob_pct = 35;
                    }
                    let req_wc_max = nbr_r.max(p.most_likely_max_in);
                    if req_wc_max > p.worst_case_max_in {
                        p.worst_case_max_in = req_wc_max;
                        updated_any = true;
                    }
                    p.worst_case_min_in = p.worst_case_min_in.max(pt_r).min(p.worst_case_max_in);
                    if p.dominant_type == "Dry" {
                        p.dominant_type = "Rain".into();
                    }
                    if p.most_likely_max_in >= 0.01 {
                        p.most_likely_label = format!("{:.2}–{:.2}\"", p.most_likely_min_in, p.most_likely_max_in);
                    }
                    if p.worst_case_max_in >= 0.01 {
                        p.worst_case_label = format!("{:.2}–{:.2}\"", p.worst_case_min_in, p.worst_case_max_in);
                    }
                }
            }
        }
        if updated_any {
            max_likely = points.iter().filter(|p| p.in_arkansas).map(|p| p.most_likely_max_in).fold(0.0_f64, f64::max);
            max_worst = points.iter().filter(|p| p.in_arkansas).map(|p| p.worst_case_max_in).fold(0.0_f64, f64::max);
        }
    }
    // 3. Attach Scheuerer & Hamill (2015) CSGD sub-grid point rainfall exceedance odds AFTER MRMS scaling & live 0–2h radar nowcast fusion!
    if tf == "1d" && matches!(pt, "all" | "rain") && state.ml_mos.is_active() {
        let now_u = Utc::now();
        let off = services::solar::us_central_offset_hours_utc(now_u);
        let doy = chrono::Datelike::ordinal(&(now_u + chrono::Duration::hours(off as i64)));
        let nbm_snap_opt = services::s3_nwp::get_cached_nbm_s3(&state.cache);
        let today_iso = (now_u + chrono::Duration::hours(off as i64)).format("%Y-%m-%d").to_string();
        for p in &mut points {
            let (ens_hi, ens_lo) = nbm_snap_opt
                .as_ref()
                .and_then(|s| s.lookup_day(&p.id, p.lat, p.lon, &today_iso))
                .and_then(|d| Some((d.tmax_f?, d.tmin_f?)))
                .unwrap_or((64.0, 46.0));
            let qpf_est = (0.5 * (p.most_likely_min_in + p.most_likely_max_in)).max(0.0);
            let rh_est = if p.prob_pct >= 60 { 82.0 } else if p.prob_pct >= 30 { 68.0 } else { 52.0 };
            let dew_est = (0.5 * (ens_hi + ens_lo)) - (100.0 - rh_est) * 0.32;
            let adj = state.ml_mos.predict_daily_adjustments(&services::ml_mos::MlMosInput {
                ens_high_f: ens_hi,
                ens_low_f: ens_lo,
                model_hi_spread_f: 2.5,
                model_lo_spread_f: 2.5,
                nbm_minus_gfs_hi_f: 0.0,
                nbm_minus_gfs_lo_f: 0.0,
                dewpoint_mean_f: dew_est,
                rh_mean_pct: rh_est,
                wind_mean_mph: 8.0,
                cloud_cover_pct: (p.prob_pct as f64).clamp(20.0, 95.0),
                ens_precip_in: qpf_est,
                det_pop_pct: p.prob_pct as f64,
                day_of_year: doy,
                lat: p.lat,
                lon: p.lon,
                lead_day: 0,
                ..Default::default()
            });
            if let Some(c) = adj.csgd {
                p.csgd_rainfall = Some(models::CsgdRainfallOdds {
                    p_01_pct: c.p_01_pct,
                    p_10_pct: c.p_10_pct,
                    p_25_pct: c.p_25_pct,
                    p_50_pct: c.p_50_pct,
                    p_100_pct: c.p_100_pct,
                    p_200_pct: c.p_200_pct,
                    q50_in: c.q50_in,
                    q90_in: c.q90_in,
                });
            }
        }
    }
    let mut effective_cfg = state.cfg.clone();
    if simulate_ai_down {
        effective_cfg.force_nws_failover = true;
    }

    // Select top wettest Arkansas towns + statewide regional diversity (Ozarks, Central, Delta, South AR)
    let mut ar_pts: Vec<&models::PrecipPoint> = points.iter().filter(|p| p.in_arkansas).collect();
    ar_pts.sort_by(|a, b| {
        b.most_likely_max_in
            .partial_cmp(&a.most_likely_max_in)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut picked: Vec<&models::PrecipPoint> = ar_pts.into_iter().take(6).collect();
    for anchor in ["fayetteville-ar", "little-rock-ar", "jonesboro-ar", "texarkana-ar", "fort-smith-ar"] {
        if picked.len() >= 10 {
            break;
        }
        if let Some(p) = points.iter().find(|p| p.id == anchor) {
            if !picked.iter().any(|x| x.id == p.id) {
                picked.push(p);
            }
        }
    }
    let top_pts: String = picked
        .into_iter()
        .map(|p| {
            format!(
                "{}, {}: likely {}, worst-case {}, type {}",
                p.name, p.state, p.most_likely_label, p.worst_case_label, p.dominant_type
            )
        })
        .collect::<Vec<_>>()
        .join(" | ");

    let tf_plain = match tf {
        "1d" => "24 hours",
        "3d" => "3 days",
        "7d" => "7 days",
        _ => tf,
    };
    let pt_plain = match pt {
        "all" => "all precipitation",
        "rain" => "rainfall",
        "snow" => "snowfall",
        "ice" => "freezing rain / ice",
        "sleet" => "sleet",
        _ => pt,
    };
    let precip_clean_fallback = format!(
        "Across Arkansas over the next {}, ensemble most-likely totals peak near {:.2}\" with a high-end ceiling near {:.2}\".",
        tf_plain, max_likely, max_worst
    );
    let (ai_summary, ai_active, ai_model_used, source_mode, reason) =
        match services::ai_analyst::synthesize_short_discussion(
            &state.http,
            &effective_cfg,
            &format!("next {} ({}) precipitation", tf_plain, pt_plain),
            &format!(
                "Window=next {}, Max Most-Likely={:.2}\", Max Worst-Case={:.2}\". Sample cities: {}{}{}",
                tf_plain, max_likely, max_worst, top_pts, refs_precip_note, nowcast_precip_note
            ),
        )
        .await
        {
            Ok((txt, used_model)) => {
                if services::ai_analyst::verify_grounded_precip_prose(&txt, max_likely, max_worst) {
                    (txt, true, Some(used_model), "heeler_ai".to_string(), None)
                } else {
                    (
                        precip_clean_fallback,
                        false,
                        None,
                        "nws_failover".to_string(),
                        Some("AI precip summary failed numeric grounding check; showing verified ensemble envelope.".to_string()),
                    )
                }
            }
            Err(e) => (
                precip_clean_fallback,
                false,
                None,
                "nws_failover".to_string(),
                Some(format!(
                    "AI summary unavailable ({}); showing deterministic ensemble envelope.",
                    e
                )),
            ),
        };

    if tf == "1d" && pt == "all" && !simulate_ai_down {
        services::verification::log_day1_precip_predictions(&state.cache, &points);
    }

    Ok(PrecipMapResponse {
        timeframe: tf.into(),
        precip_type: pt.into(),
        meta: FailoverMeta {
            source_mode,
            ai_active,
            ai_model: ai_model_used,
            fallback_reason: reason,
            generated_at: Utc::now().to_rfc3339(),
            models_used: {
                let mut m = if used_nws_qpf {
                    vec!["NOAA NDFD/WPC Direct QPF Grid (Zero-Quota Backup)".into()]
                } else {
                    vec![
                        "NOAA GFS+HRRR".into(),
                        "NOAA NBM 2.5km".into(),
                        "ECMWF IFS (Euro)".into(),
                        "DWD ICON".into(),
                        "CMC RDPS+GEM".into(),
                    ]
                };
                if let Some(ref snap) = refs_snap {
                    m.push(format!("NOAA REFS 3km ({}-Member LPMM/FFRI)", snap.members));
                }
                m
            },
        },
        ai_summary,
        points,
        max_most_likely_in: max_likely,
        max_worst_case_in: max_worst,
        refs_3km: refs_precip_summary,
        max_freezing_fog_pct: None,
        min_visibility_mi: None,
    })
}

async fn severe_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<SevereQuery>,
) -> impl IntoResponse {
    let allow_simulate_down =
        is_authorized_local_admin(&state, peer.ip(), &headers) && q.simulate_ai_down;
    let day = q.day.unwrap_or(1).clamp(1, 3);
    let (_, _, dp) = services::ai_analyst::arkansas_time_context();
    let d1_base = resolve_spc_day1_base_date(&state).await;
    let d1_iso = d1_base.format("%Y-%m-%d").to_string();
    let target_iso = (d1_base + chrono::Duration::days((day as i64) - 1))
        .format("%Y-%m-%d")
        .to_string();
    let cache_key = format!("severe:v5:day{}:{}:{}:{}", day, allow_simulate_down, d1_iso, dp);
    let prefix = format!("severe:v5:day{}:{}:{}:", day, allow_simulate_down, d1_iso);
    let latest_refs_cycle = if day <= 2 {
        state
            .cache
            .get_stale::<services::refs::Refs3kmSnapshot>("noaa_refs_3km:v1")
            .filter(|r| r.has_severe_for_date(&target_iso, day))
            .map(|r| r.cycle_label)
    } else {
        None
    };
    let refs_is_current = |resp: &SevereMapResponse| -> bool {
        match (&latest_refs_cycle, resp.refs_3km.as_ref().map(|r| r.cycle_label.as_str())) {
            (Some(latest), Some(cur)) => latest == cur,
            (Some(_), None) => false,
            _ => true,
        }
    };
    if let Some(mut cached) = state.cache.get_fresh::<SevereMapResponse>(&cache_key) {
        if refs_is_current(&cached) {
            if day == 1 {
                // Keep active SPC Mesoscale Discussions (10-min TTL) & 2-min live ProbSevere/MRMS/GOES fresh without re-running Ollama
                cached.mesoscale_discussions = get_cached_spc_mds(&state).await;
                apply_live_day1_storm_overlay(&state, &mut cached);
            }
            return (StatusCode::OK, Json(json!(cached)));
        }
    }

    // Stale-While-Revalidate (<12h): instant response + single-flight background refresh
    if !allow_simulate_down {
        if let Some((mut stale, age_s)) = state
            .cache
            .get_stale_with_age::<SevereMapResponse>(&cache_key)
            .or_else(|| state.cache.get_latest_by_prefix_with_age::<SevereMapResponse>(&prefix))
        {
            if age_s < 43_200 {
                if day == 1 {
                    stale.mesoscale_discussions = get_cached_spc_mds(&state).await;
                    apply_live_day1_storm_overlay(&state, &mut stale);
                }
                let should_spawn = state
                    .home_inflight
                    .lock()
                    .map(|mut s| s.insert(cache_key.clone()))
                    .unwrap_or(false);
                if should_spawn {
                    if let Ok(permit) = Arc::clone(&state.swr_sem).try_acquire_owned() {
                        let bg_state = Arc::clone(&state);
                        let bg_key = cache_key.clone();
                        tokio::spawn(async move {
                            let _permit = permit;
                            let _guard = InflightGuard {
                                state: Arc::clone(&bg_state),
                                key: bg_key.clone(),
                            };
                            if let Ok(resp) = build_severe_response(&bg_state, day, false).await {
                                bg_state.cache.set(&bg_key, &resp, 1800);
                            }
                        });
                    } else if let Ok(mut s) = state.home_inflight.lock() {
                        s.remove(&cache_key);
                    }
                }
                return (StatusCode::OK, Json(json!(stale)));
            }
        }
    }

    match build_severe_response(&state, day, allow_simulate_down).await {
        Ok(mut resp) => {
            state.cache.set(&cache_key, &resp, 1800);
            if day == 1 {
                apply_live_day1_storm_overlay(&state, &mut resp);
            }
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            warn!("GET /api/severe failed: {}", e);
            if let Some(mut stale) = state.cache.get_stale::<SevereMapResponse>(&cache_key) {
                if day == 1 {
                    apply_live_day1_storm_overlay(&state, &mut stale);
                }
                return (StatusCode::OK, Json(json!(stale)));
            }
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "Severe weather outlook is temporarily unavailable. Please try again in a moment."})),
            )
        }
    }
}

async fn severe_extended_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<SevereQuery>,
) -> impl IntoResponse {
    let allow_simulate_down =
        is_authorized_local_admin(&state, peer.ip(), &headers) && q.simulate_ai_down;
    let (_, _, dp) = services::ai_analyst::arkansas_time_context();
    let d1_iso = resolve_spc_day1_base_date(&state)
        .await
        .format("%Y-%m-%d")
        .to_string();
    let cache_key = format!("severe_extended:v6:{}:{}:{}", allow_simulate_down, d1_iso, dp);
    let prefix = format!("severe_extended:v6:{}:{}:", allow_simulate_down, d1_iso);
    if let Some(cached) = state.cache.get_fresh::<models::SevereExtendedResponse>(&cache_key) {
        return (StatusCode::OK, Json(json!(cached)));
    }

    // Stale-While-Revalidate (<12h): instant response + single-flight background refresh
    if !allow_simulate_down {
        if let Some((stale, age_s)) = state
            .cache
            .get_stale_with_age::<models::SevereExtendedResponse>(&cache_key)
            .or_else(|| state.cache.get_latest_by_prefix_with_age::<models::SevereExtendedResponse>(&prefix))
        {
            if age_s < 43_200 {
                let should_spawn = state
                    .home_inflight
                    .lock()
                    .map(|mut s| s.insert(cache_key.clone()))
                    .unwrap_or(false);
                if should_spawn {
                    if let Ok(permit) = Arc::clone(&state.swr_sem).try_acquire_owned() {
                        let bg_state = Arc::clone(&state);
                        let bg_key = cache_key.clone();
                        tokio::spawn(async move {
                            let _permit = permit;
                            let _guard = InflightGuard {
                                state: Arc::clone(&bg_state),
                                key: bg_key.clone(),
                            };
                            if let Ok(resp) = build_severe_extended_response(&bg_state, false).await {
                                bg_state.cache.set(&bg_key, &resp, 10_800);
                            }
                        });
                    } else if let Ok(mut s) = state.home_inflight.lock() {
                        s.remove(&cache_key);
                    }
                }
                return (StatusCode::OK, Json(json!(stale)));
            }
        }
    }

    match build_severe_extended_response(&state, allow_simulate_down).await {
        Ok(resp) => {
            state.cache.set(&cache_key, &resp, 10_800); // 3-hour cache
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            warn!("GET /api/severe/extended failed: {}", e);
            if let Some(stale) = state.cache.get_stale::<models::SevereExtendedResponse>(&cache_key) {
                return (StatusCode::OK, Json(json!(stale)));
            }
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "Extended Day 4-8 severe outlook is temporarily unavailable. Please try again in a moment."})),
            )
        }
    }
}

/// Computes 0-6 km bulk wind shear (kt) from 500 hPa wind and 10m surface wind (both in mph & deg-from).
fn compute_bulk_shear_kt(spd10_mph: f64, dir10_deg: f64, spd500_mph: f64, dir500_deg: f64) -> f64 {
    const MPH_TO_KT: f64 = 0.868_976;
    let s10 = spd10_mph.max(0.0) * MPH_TO_KT;
    let s500 = spd500_mph.max(0.0) * MPH_TO_KT;
    let r10 = dir10_deg.to_radians();
    let r500 = dir500_deg.to_radians();
    let u10 = -s10 * r10.sin();
    let v10 = -s10 * r10.cos();
    let u500 = -s500 * r500.sin();
    let v500 = -s500 * r500.cos();
    ((u500 - u10).powi(2) + (v500 - v10).powi(2)).sqrt()
}

/// Evaluates simultaneous hourly severe ingredients (instability + CIN cap + 0-6 km shear + moisture) -> 0..100 score.
/// Uses smooth continuous ramps (no binary 0.05" precip or 120 CAPE cliffs) and requires real nonzero buoyancy
/// (>= 35 J/kg) for HSLC so 0-CAPE afternoon stratiform rain can NEVER hijack a 600–900 J/kg warm-sector storm window!
fn evaluate_extended_hour_ingredients_with_cin(
    cape_jkg: f64,
    cin_jkg: f64,
    shear_kt: f64,
    dewpoint_f: f64,
    precip_in: f64,
) -> f64 {
    if dewpoint_f < 50.0 || shear_kt < 25.0 {
        return 0.0;
    }
    let cape_instab = ((cape_jkg - 50.0) / 1750.0).clamp(0.0, 1.0);
    // HSLC requires genuine low-level buoyancy (smooth ramp 35..80 J/kg) — NEVER fires on 0–35 CAPE stratiform rain!
    let hslc_cape_f = ((cape_jkg - 35.0) / 45.0).clamp(0.0, 1.0);
    let hslc_instab = if dewpoint_f >= 55.0 && shear_kt >= 38.0 && precip_in >= 0.04 && hslc_cape_f > 0.0 {
        0.24 * hslc_cape_f
            * ((shear_kt - 36.0) / 12.0).clamp(0.0, 1.0)
            * ((dewpoint_f - 54.0) / 5.0).clamp(0.0, 1.0)
            * (precip_in / 0.08).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let instab = cape_instab.max(hslc_instab);
    if instab <= 0.02 {
        return 0.0;
    }
    let shear_f = ((shear_kt - 20.0) / 38.0).clamp(0.20, 1.0);
    let moist_f = ((dewpoint_f - 48.0) / 20.0).clamp(0.20, 1.0);
    // Buoyancy-weighted precip forcing boost (max +10.0) so stable 40-CAPE rain showers NEVER outscore 700+ CAPE supercells!
    let pcp_buoy = ((cape_jkg - 25.0) / 150.0).clamp(0.15, 1.0);
    let pcp_boost = (precip_in / 0.10).clamp(0.0, 1.0) * 10.0 * pcp_buoy;
    let mut score = (instab * shear_f * moist_f * 85.0 + pcp_boost).clamp(0.0, 100.0);
    // Convective Inhibition (CIN, negative J/kg): strongly damp capped, non-precipitating setups!
    let cin_mag = if cin_jkg < 0.0 { -cin_jkg } else { 0.0 };
    if cin_mag >= 250.0 && precip_in < 0.05 {
        score *= 0.20;
    } else if cin_mag >= 150.0 && precip_in < 0.05 {
        score *= 0.45;
    } else if cin_mag >= 100.0 && precip_in < 0.02 {
        score *= 0.72;
    }
    score.clamp(0.0, 100.0)
}

/// Exact 1-to-1 replica of `training/scripts/train_severe_ml_arkansas.py::eval_physics_hour` (lines 215-236)
/// so `SevereMlInput.physics_score` matches the exact feature distribution seen by LightGBM during training!
fn eval_ml_training_physics_hour(
    cape_jkg: f64,
    cin_jkg: f64,
    shear_kt: f64,
    dewpoint_f: f64,
    precip_in: f64,
) -> f64 {
    if dewpoint_f < 52.0 || shear_kt < 25.0 {
        return 0.0;
    }
    let instab = if cape_jkg >= 200.0 {
        ((cape_jkg - 100.0) / 1700.0).clamp(0.18, 1.0)
    } else if dewpoint_f >= 57.0 && shear_kt >= 42.0 && precip_in >= 0.08 {
        0.36
    } else {
        return 0.0;
    };
    let shear_f = ((shear_kt - 20.0) / 38.0).clamp(0.20, 1.0);
    let moist_f = ((dewpoint_f - 48.0) / 20.0).clamp(0.20, 1.0);
    let pcp_boost = if precip_in >= 0.05 { 15.0 } else { 0.0 };
    let mut score = (instab * shear_f * moist_f * 85.0 + pcp_boost).clamp(0.0, 100.0);
    let cin_mag = if cin_jkg < 0.0 { -cin_jkg } else { 0.0 };
    if cin_mag >= 250.0 && precip_in < 0.05 {
        score *= 0.20;
    } else if cin_mag >= 150.0 && precip_in < 0.05 {
        score *= 0.45;
    } else if cin_mag >= 100.0 && precip_in < 0.02 {
        score *= 0.72;
    }
    score.clamp(0.0, 100.0)
}

#[allow(dead_code)]
fn evaluate_extended_hour_ingredients(
    cape_jkg: f64,
    shear_kt: f64,
    dewpoint_f: f64,
    precip_in: f64,
) -> f64 {
    evaluate_extended_hour_ingredients_with_cin(cape_jkg, 0.0, shear_kt, dewpoint_f, precip_in)
}

fn format_ct_hour_window(peak_ct_hr: usize) -> String {
    let ct = peak_ct_hr % 24;
    let start = (ct + 22) % 24;
    let end = (ct + 2) % 24;
    let fmt_h = |h: usize| -> String {
        let h12 = match h % 12 {
            0 => 12,
            x => x,
        };
        let ampm = if h < 12 { "AM" } else { "PM" };
        format!("{} {}", h12, ampm)
    };
    format!("{} – {} CT", fmt_h(start), fmt_h(end))
}

fn score_to_extended_prob_pct(score: f64) -> u8 {
    if score >= 83.0 {
        35
    } else if score >= 65.0 {
        25
    } else if score >= 45.0 {
        15
    } else if score >= 25.0 {
        10
    } else if score >= 10.0 {
        5
    } else {
        0
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct ModelDayPointEval {
    score: f64,
    prob_pct: u8,
    max_cape: f64,
    max_shear: f64,
    max_dew: f64,
    max_gust: f64,
    sum_precip: f64,
    best_hr: Option<usize>,
    start_ct_hr: usize,
    // Full 25-feature Arkansas Severe ML diagnostics (coincident peak-hour + 24h peaks)
    coinc_cin: f64,
    has_cin: bool,
    max_cape_24h: f64,
    max_shear_24h: f64,
    coinc_llj850: f64,
    coinc_shear01: f64,
    coinc_veer_srh: f64,
    max_dew_24h: f64,
    max_gust_24h: f64,
    coinc_precip: f64,
    proxy_best_hr: usize,
    ml_raw_score: f64,
    hourly_scores: [f64; 24],
}

/// Evaluates one global model's 24-hour severe ingredients at a single point, carrying forward
/// 3-hourly CAPE, CIN, 850 hPa & 500 hPa winds up to ±2 hours and tracking COINCIDENT peak-hour
/// ingredients (never mixing 3 PM CAPE with 3 AM dry-front shear!).
/// Returns `None` if the model publishes fewer than 4 non-null CAPE hours in the window (e.g., GEM Days 5–8),
/// preventing null-CAPE models from diluting the 3-center consensus or tripping false outlier damping!
fn evaluate_model_day_point(
    hourly: &serde_json::Map<String, Value>,
    hr_start: usize,
    hr_end: usize,
    start_ct_hr: usize,
) -> Option<ModelDayPointEval> {
    let get_opt = |k: &str, i: usize| -> Option<f64> {
        hourly
            .get(k)
            .and_then(|v| v.as_array())
            .and_then(|a| a.get(i))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
    };
    let get_f = |k: &str, i: usize| -> f64 { get_opt(k, i).unwrap_or(0.0) };
    let get_carried = |k: &str, i: usize| -> Option<f64> {
        if let Some(v) = get_opt(k, i) {
            return Some(v);
        }
        // Carry nearest 3-hourly value within ±2h (handles 3-hourly GEM/ECMWF CAPE, CIN & upper winds cleanly)
        for off in [1usize, 2usize] {
            if let Some(v) = get_opt(k, i.saturating_sub(off)) {
                return Some(v);
            }
            if let Some(v) = get_opt(k, i + off) {
                return Some(v);
            }
        }
        None
    };

    const MPH_TO_KT: f64 = 0.868_976;
    let mut out = ModelDayPointEval {
        max_dew: -99.0,
        max_dew_24h: -99.0,
        start_ct_hr,
        ..Default::default()
    };
    let mut best_coincident: Option<(f64, f64, bool, f64, f64, f64, f64, f64, f64, f64)> = None;
    let mut best_proxy = -1.0_f64;
    let mut proxy_coinc: Option<(usize, f64, f64, bool, f64, f64, f64, f64, f64, f64, f64)> = None;
    let mut valid_cape_hrs = 0usize;

    for h_idx in hr_start..hr_end {
        let cape_opt = get_carried("cape", h_idx);
        if cape_opt.is_some() {
            valid_cape_hrs += 1;
        }
        let cape = cape_opt.unwrap_or(0.0).max(0.0);
        // Open-Meteo reports CIN as positive magnitude (0..+300 J/kg), whereas HRRR GRIB2 & ML v4 use negative J/kg!
        let cin_opt = get_carried("convective_inhibition", h_idx);
        let has_cin_hr = cin_opt.is_some();
        let cin = -cin_opt.unwrap_or(0.0).abs();
        let dew_opt = get_opt("dew_point_2m", h_idx);
        let dew = dew_opt.unwrap_or(-99.0);
        let gust = get_f("wind_gusts_10m", h_idx).max(0.0);
        let s10 = get_f("wind_speed_10m", h_idx);
        let d10 = get_f("wind_direction_10m", h_idx);
        let s850 = get_carried("wind_speed_850hPa", h_idx).unwrap_or(0.0).max(0.0);
        let d850 = get_carried("wind_direction_850hPa", h_idx).unwrap_or(d10);
        let s500 = get_carried("wind_speed_500hPa", h_idx).unwrap_or(0.0);
        let d500 = get_carried("wind_direction_500hPa", h_idx).unwrap_or(d10);
        let pcp = get_f("precipitation", h_idx).max(0.0);
        // ±1h timing-tolerant precip window for global NWP peak-hour scoring (parameterized convection often
        // outputs QPF 1h after consuming pre-storm CAPE); exact `pcp` is preserved for ML `coinc_precip`.
        let pcp_prev = if h_idx > hr_start { get_f("precipitation", h_idx - 1).max(0.0) } else { 0.0 };
        let pcp_next = if h_idx + 1 < hr_end { get_f("precipitation", h_idx + 1).max(0.0) } else { 0.0 };
        let pcp_win = pcp.max(0.65 * pcp_prev.max(pcp_next));
        let shear = compute_bulk_shear_kt(s10, d10, s500, d500);

        let s10_kt = s10.max(0.0) * MPH_TO_KT;
        let r10 = d10.to_radians();
        let (u10, v10) = (-s10_kt * r10.sin(), -s10_kt * r10.cos());
        let s850_kt = s850 * MPH_TO_KT;
        let r850 = d850.to_radians();
        let (u850, v850) = (-s850_kt * r850.sin(), -s850_kt * r850.cos());
        let sh01 = ((u850 - u10).powi(2) + (v850 - v10).powi(2)).sqrt();
        let veer_srh = (v10 * u850 - u10 * v850).max(0.0);

        if cape > out.max_cape_24h { out.max_cape_24h = cape; }
        if shear > out.max_shear_24h { out.max_shear_24h = shear; }
        if let Some(dv) = dew_opt {
            if dv > out.max_dew_24h { out.max_dew_24h = dv; }
        }
        if gust > out.max_gust_24h { out.max_gust_24h = gust; }
        out.sum_precip += pcp;

        let sc = evaluate_extended_hour_ingredients_with_cin(cape, cin, shear, dew, pcp_win);
        let ml_sc = eval_ml_training_physics_hour(cape, cin, shear, dew, pcp);
        if ml_sc > out.ml_raw_score {
            out.ml_raw_score = ml_sc;
        }
        let rel_hr = h_idx - hr_start;
        if rel_hr < 24 {
            out.hourly_scores[rel_hr] = sc;
        }
        let proxy = (cape / 1000.0) * (shear / 25.0)
            + 0.02 * sh01
            + 0.015 * (dew - 45.0).max(0.0)
            + 0.35 * pcp_win;
        if sc > out.score {
            out.score = sc;
            out.best_hr = Some(h_idx - hr_start);
            best_coincident = Some((cape, cin, has_cin_hr, shear, s850_kt, sh01, veer_srh, dew, gust, pcp));
        }
        if proxy > best_proxy {
            best_proxy = proxy;
            proxy_coinc = Some((h_idx - hr_start, cape, cin, has_cin_hr, shear, s850_kt, sh01, veer_srh, dew, gust, pcp));
        }
    }
    if valid_cape_hrs < 4 {
        return None;
    }
    // Always populate coinc_* from true coincident peak hour (matches train_severe_ml_arkansas.py:440-444 1-to-1!)
    if let Some((c_cape, c_cin, c_has_cin, c_shear, c_llj, c_sh01, c_veer, c_dew, c_gust, c_pcp)) = best_coincident {
        out.max_cape = c_cape;
        out.max_shear = c_shear;
        out.max_dew = c_dew;
        out.max_gust = c_gust;
        out.coinc_cin = c_cin;
        out.has_cin = c_has_cin;
        out.coinc_llj850 = c_llj;
        out.coinc_shear01 = c_sh01;
        out.coinc_veer_srh = c_veer;
        out.coinc_precip = c_pcp;
        out.proxy_best_hr = out.best_hr.unwrap_or(0);
    } else if let Some((p_hr, c_cape, c_cin, c_has_cin, c_shear, c_llj, c_sh01, c_veer, c_dew, c_gust, c_pcp)) = proxy_coinc {
        out.max_cape = c_cape;
        out.max_shear = c_shear;
        out.max_dew = c_dew;
        out.max_gust = c_gust;
        out.coinc_cin = c_cin;
        out.has_cin = c_has_cin;
        out.coinc_llj850 = c_llj;
        out.coinc_shear01 = c_sh01;
        out.coinc_veer_srh = c_veer;
        out.coinc_precip = c_pcp;
        out.proxy_best_hr = p_hr;
    } else {
        out.max_cape = out.max_cape_24h;
        out.max_shear = out.max_shear_24h;
        out.max_dew = out.max_dew_24h;
        out.max_gust = out.max_gust_24h;
    }
    out.prob_pct = score_to_extended_prob_pct(out.score);
    Some(out)
}

/// Outlier-resistant weighted precipitation average: prevents single-grid-point GFS/GEM convective
/// feedback bombs (e.g., 4.69" vs Euro 0.52" / GEM 0.69") from hijacking severe/sig ML features.
fn robust_precip_wavg(pairs: &[(f64, f64)], base_pad: f64) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    let w_sum: f64 = pairs.iter().map(|(w, _)| *w).sum();
    if w_sum <= 0.0 {
        return 0.0;
    }
    if pairs.len() >= 3 {
        let mut vals: Vec<f64> = pairs.iter().map(|(_, v)| v.max(0.0)).collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = vals[vals.len() / 2];
        let cap = (med * 2.0 + base_pad).max(base_pad);
        return pairs.iter().map(|(w, v)| w * v.max(0.0).min(cap)).sum::<f64>() / w_sum;
    }
    pairs.iter().map(|(w, v)| w * v.max(0.0)).sum::<f64>() / w_sum
}

/// Blends up to 3 global models' 24-hour convective-day ingredient curves (Euro 45% + GFS 35% + GEM 20%)
/// into one continuous 24-hour consensus score curve `[0..24]` + convective-day `start_ct_hr` (6 CST / 7 CDT).
fn blend_three_center_hourly_curve(
    euro: Option<ModelDayPointEval>,
    gfs: Option<ModelDayPointEval>,
    gem: Option<ModelDayPointEval>,
) -> ([f64; 24], usize) {
    let entries: Vec<(f64, ModelDayPointEval)> = [
        euro.map(|m| (0.45, m)),
        gfs.map(|m| (0.35, m)),
        gem.map(|m| (0.20, m)),
    ]
    .into_iter()
    .flatten()
    .collect();
    let mut curve = [0.0_f64; 24];
    if entries.is_empty() {
        return (curve, 6);
    }
    let start_ct = entries[0].1.start_ct_hr;
    let w_sum: f64 = entries.iter().map(|(w, _)| *w).sum();
    if w_sum <= 0.0 {
        return (curve, start_ct);
    }
    for h in 0..24 {
        let mut s = 0.0_f64;
        for (w, m) in &entries {
            s += w * m.hourly_scores[h];
        }
        curve[h] = s / w_sum;
    }
    (curve, start_ct)
}

/// Identifies the dominant contiguous convective wave `(peak_rel_hr, onset_rel_hr, end_rel_hr)` from a
/// 24-hour score curve:
/// 1) Applies `[0.25, 0.50, 0.25]` temporal smoothing.
/// 2) On Day 1 (`min_rel_hr`), focuses on active/upcoming hours whenever upcoming signal exists.
/// 3) Segments contiguous active waves (`sm[h] >= max(0.30 * active_max, 1.2)`, bridging 1-hour lulls) and
///    selects the wave with maximum integrated convective energy `sum(sm[h]^2)` — NEVER averaging bimodal
///    morning + evening storm waves into the dry afternoon lull!
/// 4) Returns `(centroid_peak_rel_hr, wave_onset_rel_hr, wave_end_rel_hr)`.
fn pick_convective_wave_window(
    raw_curve: &[f64; 24],
    min_rel_hr: Option<usize>,
) -> Option<(usize, usize, usize)> {
    let mut sm = [0.0_f64; 24];
    for h in 0..24 {
        let prev = if h > 0 { raw_curve[h - 1] } else { raw_curve[h] };
        let next = if h + 1 < 24 { raw_curve[h + 1] } else { raw_curve[h] };
        sm[h] = 0.25 * prev + 0.50 * raw_curve[h] + 0.25 * next;
    }
    let full_max = sm.iter().copied().fold(0.0_f64, f64::max);
    if full_max <= 0.5 {
        return None;
    }
    let start_h = match min_rel_hr {
        Some(mr) if mr < 24 => {
            let up_max = sm[mr..24].iter().copied().fold(0.0_f64, f64::max);
            if up_max >= (full_max * 0.30).max(3.0) {
                mr
            } else {
                0
            }
        }
        _ => 0,
    };
    let active_max = sm[start_h..24].iter().copied().fold(0.0_f64, f64::max);
    if active_max <= 0.5 {
        return None;
    }
    let wave_thresh = (active_max * 0.30).max(1.2);
    let mut active_mask = [false; 24];
    for h in start_h..24 {
        active_mask[h] = sm[h] >= wave_thresh;
    }
    for h in (start_h + 1)..23 {
        if !active_mask[h] && active_mask[h - 1] && active_mask[h + 1] && sm[h] >= wave_thresh * 0.55 {
            active_mask[h] = true;
        }
    }
    let mut best_wave: Option<(usize, usize, f64)> = None;
    let mut h = start_h;
    while h < 24 {
        if !active_mask[h] {
            h += 1;
            continue;
        }
        let w_s = h;
        let mut energy = 0.0_f64;
        while h < 24 && active_mask[h] {
            energy += sm[h] * sm[h];
            h += 1;
        }
        let w_e = h - 1;
        if best_wave.map(|b| energy > b.2).unwrap_or(true) {
            best_wave = Some((w_s, w_e, energy));
        }
    }
    let (w_s, w_e, _) = best_wave?;
    let wave_max = sm[w_s..=w_e].iter().copied().fold(0.0_f64, f64::max);
    let floor = wave_max * 0.35;
    let mut w_sum = 0.0_f64;
    let mut h_sum = 0.0_f64;
    for hr in w_s..=w_e {
        let excess = (sm[hr] - floor).max(0.0);
        if excess > 0.0 {
            let w = excess * excess;
            w_sum += w;
            h_sum += w * (hr as f64);
        }
    }
    let peak_rel = if w_sum > 0.0 {
        (h_sum / w_sum).round().clamp(w_s as f64, w_e as f64) as usize
    } else {
        w_s + sm[w_s..=w_e]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(off, _)| off)
            .unwrap_or(0)
    };
    let onset_rel = w_s.min(peak_rel.saturating_sub(2)).max(start_h);
    let end_rel = (w_e + 1).max(peak_rel + 2).min(onset_rel + 8);
    Some((peak_rel, onset_rel, end_rel))
}

fn pick_smooth_peak_rel_hour(raw_curve: &[f64; 24], min_rel_hr: Option<usize>) -> Option<usize> {
    pick_convective_wave_window(raw_curve, min_rel_hr).map(|(pk, _, _)| pk)
}

/// Spatio-temporal mesoscale arrival-window smoother across all 61 domain stations:
/// blends each hub's 24-hour 3-center consensus curve across a `60 km` Gaussian neighborhood (`150 km` cutoff)
/// BEFORE picking each town's dominant convective wave `(peak_ct_hr, onset_ct_hr, end_ct_hr)`!
fn smooth_mesoscale_arrival_windows(
    coords: &[(f64, f64)],
    curves: &[[f64; 24]],
    start_ct_hrs: &[usize],
    min_rel_hr: Option<usize>,
) -> Vec<Option<(usize, usize, usize)>> {
    const SIGMA_KM: f64 = 60.0;
    const MAX_DIST_KM: f64 = 150.0;
    const TWO_SIGMA2: f64 = 2.0 * SIGMA_KM * SIGMA_KM;
    const KM_PER_DEG_LAT: f64 = 111.132;
    const COS_AR_LAT: f64 = 0.821_15;

    let n = coords.len().min(curves.len()).min(start_ct_hrs.len());
    let mut out = vec![None; n];
    for i in 0..n {
        let (lat_i, lon_i) = coords[i];
        let mut sp_curve = [0.0_f64; 24];
        let mut w_sum = 0.0_f64;
        for j in 0..n {
            let (lat_j, lon_j) = coords[j];
            let dy_km = (lat_i - lat_j) * KM_PER_DEG_LAT;
            let dx_km = (lon_i - lon_j) * KM_PER_DEG_LAT * COS_AR_LAT;
            let d2 = dx_km * dx_km + dy_km * dy_km;
            if d2 > MAX_DIST_KM * MAX_DIST_KM {
                continue;
            }
            let w = (-d2 / TWO_SIGMA2).exp();
            w_sum += w;
            for h in 0..24 {
                sp_curve[h] += w * curves[j][h];
            }
        }
        if w_sum > 0.0 {
            for v in &mut sp_curve {
                *v /= w_sum;
            }
        }
        out[i] = pick_convective_wave_window(&sp_curve, min_rel_hr).map(|(pk, ons, end)| {
            let s = start_ct_hrs[i];
            ((s + pk) % 24, (s + ons) % 24, (s + end) % 24)
        });
    }
    out
}

#[allow(dead_code)]
fn smooth_mesoscale_arrival_hours(
    coords: &[(f64, f64)],
    curves: &[[f64; 24]],
    start_ct_hrs: &[usize],
    min_rel_hr: Option<usize>,
) -> Vec<Option<usize>> {
    smooth_mesoscale_arrival_windows(coords, curves, start_ct_hrs, min_rel_hr)
        .into_iter()
        .map(|opt| opt.map(|(pk, _, _)| pk))
        .collect()
}

/// Blends up to 3 global models (ECMWF IFS 45% + NOAA GFS 35% + Canadian GEM 20%) with
/// anti-false-alarm outlier dampening when only 1 of 3 models fires while the other 2 are quiet.
fn blend_three_center_scores(
    euro: Option<ModelDayPointEval>,
    gfs: Option<ModelDayPointEval>,
    gem: Option<ModelDayPointEval>,
) -> (f64, f64, f64, f64, f64, f64, Option<usize>) {
    let entries: Vec<(f64, ModelDayPointEval)> = [
        euro.map(|m| (0.45, m)),
        gfs.map(|m| (0.35, m)),
        gem.map(|m| (0.20, m)),
    ]
    .into_iter()
    .flatten()
    .collect();

    if entries.is_empty() {
        return (0.0, 0.0, 0.0, -99.0, 0.0, 0.0, None);
    }

    let w_sum: f64 = entries.iter().map(|(w, _)| *w).sum();
    let mut score = entries.iter().map(|(w, m)| w * m.score).sum::<f64>() / w_sum;
    let cape = entries.iter().map(|(w, m)| w * m.max_cape).sum::<f64>() / w_sum;
    let shear = entries.iter().map(|(w, m)| w * m.max_shear).sum::<f64>() / w_sum;
    let gust = entries.iter().map(|(w, m)| w * m.max_gust).sum::<f64>() / w_sum;
    let precip_pairs: Vec<(f64, f64)> = entries.iter().map(|(w, m)| (*w, m.sum_precip)).collect();
    let precip = robust_precip_wavg(&precip_pairs, 0.50);
    let dew_entries: Vec<(f64, f64)> = entries
        .iter()
        .filter(|(_, m)| m.max_dew > -90.0)
        .map(|(w, m)| (*w, m.max_dew))
        .collect();
    let dew = if dew_entries.is_empty() {
        -99.0
    } else {
        let dw: f64 = dew_entries.iter().map(|(w, _)| *w).sum();
        dew_entries.iter().map(|(w, d)| w * d).sum::<f64>() / dw
    };

    // Single-model outlier dampening: if 3 models are available and only 1 shows >=10% while the other 2 are 0%,
    // dampen the blended score by 0.70x to curb classic single-run GFS/GEM phantom Day 6-8 severe troughs.
    if entries.len() >= 3 {
        let active_n = entries.iter().filter(|(_, m)| m.prob_pct >= 10).count();
        let zero_n = entries.iter().filter(|(_, m)| m.prob_pct == 0).count();
        if active_n == 1 && zero_n == 2 {
            score *= 0.70;
        }
    }

    // Peak Central Time hour from the true 3-center consensus hourly curve (eliminates winner-take-all model flips!)
    let (ens_curve, start_ct) = blend_three_center_hourly_curve(euro, gfs, gem);
    let best_ct_hr = pick_smooth_peak_rel_hour(&ens_curve, None)
        .map(|rel| (start_ct + rel) % 24)
        .or_else(|| {
            entries
                .iter()
                .fold(None::<&ModelDayPointEval>, |best, (_, m)| match best {
                    None => Some(m),
                    Some(b) if m.score > b.score => Some(m),
                    _ => best,
                })
                .and_then(|m| m.best_hr.map(|rel| (m.start_ct_hr + rel) % 24))
        });

    (score, cape, shear, dew, gust, precip, best_ct_hr)
}

/// Classifies 3-center global model agreement across Arkansas for a given Day 4-8 window.
fn classify_extended_model_agreement(
    euro_max: Option<u8>,
    gfs_max: Option<u8>,
    gem_max: Option<u8>,
) -> (String, String) {
    let present: Vec<(&str, u8)> = [
        euro_max.map(|v| ("Euro IFS", v)),
        gfs_max.map(|v| ("NOAA GFS", v)),
        gem_max.map(|v| ("Canadian GEM", v)),
    ]
    .into_iter()
    .flatten()
    .collect();

    if present.is_empty() {
        return ("Low".into(), "Global model profiles unavailable — relying on SPC outlook only.".into());
    }
    if present.len() == 1 {
        return (
            "Low".into(),
            format!("Single-model guidance only ({} {}%) — treat with extra caution.", present[0].0, present[0].1),
        );
    }

    let max_p = present.iter().map(|(_, v)| *v).max().unwrap_or(0);
    let min_p = present.iter().map(|(_, v)| *v).min().unwrap_or(0);
    let spread = max_p.saturating_sub(min_p);
    let active: Vec<&(&str, u8)> = present.iter().filter(|(_, v)| *v >= 10).collect();

    if max_p <= 5 {
        let names = present.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ");
        (
            "High".into(),
            format!("All {} centers ({}) agree on quiet severe conditions.", present.len(), names),
        )
    } else if active.len() >= 2 && spread <= 10 {
        let names = active.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(" & ");
        (
            "High".into(),
            format!("{} agree on a watchable severe setup across Arkansas.", names),
        )
    } else if active.len() >= 2 {
        let parts = present.iter().map(|(n, v)| format!("{} {}%", n, v)).collect::<Vec<_>>().join(" · ");
        (
            "Moderate".into(),
            format!("Multi-model signal present ({}), though strength and timing spread remain.", parts),
        )
    } else if let Some(leader) = active.first() {
        let others = present
            .iter()
            .filter(|(n, _)| *n != leader.0)
            .map(|(n, v)| format!("{} {}%", n, v))
            .collect::<Vec<_>>()
            .join(" & ");
        (
            "Low".into(),
            format!(
                "{} outlier ({}%) while {} remain quieter — watch for convergence before relying on it.",
                leader.0, leader.1, others
            ),
        )
    } else {
        let parts = present.iter().map(|(n, v)| format!("{} {}%", n, v)).collect::<Vec<_>>().join(" · ");
        (
            "Moderate".into(),
            format!("Marginal severe signal across global models ({}) — low overall probability.", parts),
        )
    }
}

async fn fetch_open_meteo_9d_severe(
    state: &Arc<AppState>,
    endpoint: &str,
    cache_key: &str,
    lats: &str,
    lons: &str,
) -> Option<Value> {
    if let Some(cached) = state.cache.get_fresh::<Value>(cache_key) {
        return Some(cached);
    }
    if services::rate_limit::is_cooling_down("open_meteo") {
        return state.cache.get_stale::<Value>(cache_key);
    }
    let url = format!(
        "https://api.open-meteo.com/v1/{}?latitude={}&longitude={}&hourly=cape,convective_inhibition,dew_point_2m,wind_gusts_10m,wind_speed_10m,wind_direction_10m,wind_speed_850hPa,wind_direction_850hPa,wind_speed_500hPa,wind_direction_500hPa,precipitation&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=9",
        endpoint, lats, lons
    );
    match state.http.get(&url).timeout(Duration::from_secs(10)).send().await {
        Ok(resp) => match services::rate_limit::check_response("open_meteo", resp, 600, 43_200) {
            Ok(ok_r) => match ok_r.error_for_status() {
                Ok(v) => match v.json::<Value>().await {
                    Ok(j) => {
                        state.cache.set(cache_key, &j, 28_800);
                        Some(j)
                    }
                    Err(_) => state.cache.get_stale::<Value>(cache_key),
                },
                Err(_) => state.cache.get_stale::<Value>(cache_key),
            },
            Err(_) => state.cache.get_stale::<Value>(cache_key),
        },
        Err(_) => state.cache.get_stale::<Value>(cache_key),
    }
}

/// Parses SPC GeoJSON `VALID`/`valid` (`YYYYMMDDHHMM` UTC) or `VALID_ISO`/`valid_iso` (RFC3339) into its exact
/// `12Z–12Z` convective-day start date (`YYYY-MM-DD`). Handles `0100Z`/`0600Z` Day 1 issuances (`HH < 12` -> prior UTC date!).
fn extract_spc_valid_date_iso(geojson: &Value) -> Option<String> {
    let feats = geojson.get("features")?.as_array()?;
    for f in feats {
        let props = f.get("properties")?;
        if let Some(raw) = props
            .get("valid")
            .or_else(|| props.get("VALID"))
            .and_then(|v| v.as_str())
            .map(str::trim)
        {
            if raw.len() >= 8 && raw.as_bytes()[..8].iter().all(|b| b.is_ascii_digit()) {
                let y: i32 = raw[0..4].parse().ok()?;
                let m: u32 = raw[4..6].parse().ok()?;
                let d: u32 = raw[6..8].parse().ok()?;
                let mut date = chrono::NaiveDate::from_ymd_opt(y, m, d)?;
                if raw.len() >= 10 && raw.as_bytes()[8..10].iter().all(|b| b.is_ascii_digit()) {
                    let hh: u32 = raw[8..10].parse().unwrap_or(12);
                    if hh < 12 {
                        date -= chrono::Duration::days(1);
                    }
                }
                return Some(date.format("%Y-%m-%d").to_string());
            }
        }
        if let Some(iso) = props
            .get("VALID_ISO")
            .or_else(|| props.get("valid_iso"))
            .and_then(|v| v.as_str())
            .map(str::trim)
        {
            if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(iso) {
                let u = dt.with_timezone(&chrono::Utc);
                let mut date = u.date_naive();
                if chrono::Timelike::hour(&u) < 12 {
                    date -= chrono::Duration::days(1);
                }
                return Some(date.format("%Y-%m-%d").to_string());
            }
        }
    }
    None
}

/// Anchors the active SPC Day 1 convective date cleanly across the 06Z (midnight CST) rollover:
/// reads SPC Day 1 valid date when populated, falling back to `(Utc::now() - 6h).date_naive()`.
async fn resolve_spc_day1_base_date(state: &Arc<AppState>) -> chrono::NaiveDate {
    let spc1 = get_cached_spc_outlook(state, 1).await;
    if let Some(d) = extract_spc_valid_date_iso(&spc1.cat)
        .or_else(|| extract_spc_valid_date_iso(&spc1.wind))
        .or_else(|| extract_spc_valid_date_iso(&spc1.torn))
        .and_then(|s| chrono::NaiveDate::parse_from_str(&s, "%Y-%m-%d").ok())
    {
        return d;
    }
    (chrono::Utc::now() - chrono::Duration::hours(6)).date_naive()
}

/// Finds the exact 24-hour convective-day index window (`date_iso 06:00 CT` -> `next_day 06:00 CT`,
/// matching official NOAA SPC 12Z-to-12Z convective days) inside an Open-Meteo `hourly.time` array.
/// Returns `(start_idx, end_idx, start_ct_hour)` for the exact 12Z–12Z SPC convective day
/// (`06:00` in CST winter, `07:00` in CDT summer!).
fn find_convective_day_window(
    hourly: &serde_json::Map<String, Value>,
    date_iso: &str,
    fallback_start: usize,
) -> (usize, usize, usize) {
    let start_ct_hr: usize = chrono::NaiveDate::parse_from_str(date_iso, "%Y-%m-%d")
        .ok()
        .and_then(|d| d.and_hms_opt(12, 0, 0))
        .map(|ndt| {
            let utc_12z = chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(ndt, chrono::Utc);
            let off = services::solar::us_central_offset_hours_utc(utc_12z);
            (12 + off).clamp(5, 8) as usize
        })
        .unwrap_or(6);
    let Some(times) = hourly.get("time").and_then(|v| v.as_array()) else {
        return (fallback_start, fallback_start + 24, start_ct_hr);
    };
    let start_marker = format!("{}T{:02}:00", date_iso, start_ct_hr);
    if let Some(pos) = times.iter().position(|v| v.as_str() == Some(start_marker.as_str())) {
        return (pos, (pos + 24).min(times.len()), start_ct_hr);
    }
    let midnight_marker = format!("{}T00:00", date_iso);
    if let Some(pos) = times.iter().position(|v| v.as_str() == Some(midnight_marker.as_str())) {
        return (pos, (pos + 24).min(times.len()), 0);
    }
    (fallback_start.min(times.len()), (fallback_start + 24).min(times.len()), start_ct_hr)
}

async fn build_severe_extended_response(
    state: &Arc<AppState>,
    simulate_ai_down: bool,
) -> anyhow::Result<models::SevereExtendedResponse> {
    let locs = domain_locations();
    let lats: String = locs
        .iter()
        .map(|l| format!("{:.2}", l.lat))
        .collect::<Vec<_>>()
        .join(",");
    let lons: String = locs
        .iter()
        .map(|l| format!("{:.2}", l.lon))
        .collect::<Vec<_>>()
        .join(",");

    let (spc_days, euro_opt, gfs_opt, gem_opt) = tokio::join!(
        services::spc::fetch_spc_day4_8_outlooks(&state.http, &state.cfg.nws_user_agent),
        fetch_open_meteo_9d_severe(state, "ecmwf", "severe_ext_ecmwf:v4", &lats, &lons),
        fetch_open_meteo_9d_severe(state, "gfs", "severe_ext_gfs:v4", &lats, &lons),
        fetch_open_meteo_9d_severe(state, "gem", "severe_ext_gem:v4", &lats, &lons),
    );

    let euro_arr = euro_opt.as_ref().and_then(|v| v.as_array()).filter(|a| a.len() >= locs.len());
    let gfs_arr = gfs_opt.as_ref().and_then(|v| v.as_array()).filter(|a| a.len() >= locs.len());
    let gem_arr = gem_opt.as_ref().and_then(|v| v.as_array()).filter(|a| a.len() >= locs.len());

    let mut models_available = Vec::new();
    if euro_arr.is_some() { models_available.push("ECMWF IFS".to_string()); }
    if gfs_arr.is_some() { models_available.push("NOAA GFS".to_string()); }
    if gem_arr.is_some() { models_available.push("Canadian GEM".to_string()); }

    // Anchor on the exact live SPC Day 1 convective date (rolls at 06Z so Day 4 NEVER collides with Day 3!)
    let base_day_ct = resolve_spc_day1_base_date(state).await;

    // Index any SPC Day 4–8 GeoJSON layers that carry an explicit `valid` date by exact YYYY-MM-DD
    let mut spc_by_date: std::collections::HashMap<String, &services::spc::SpcExtendedDayRaw> =
        std::collections::HashMap::new();
    for sd in &spc_days {
        if let Some(vdate) = extract_spc_valid_date_iso(&sd.geojson) {
            spc_by_date.insert(vdate, sd);
        }
    }

    let mut days: Vec<models::SevereExtendedDay> = Vec::with_capacity(5);

    // Hoist Operational GEFS Days 4–8 snapshot ONCE outside the 5×49 loop (instead of 245 SQLite deserializations!)
    let gefs_d48_snap = services::s3_nwp::get_cached_gefs_d48(&state.cache);
    let mut used_operational_gefs = false;

    for (slot, day_offset) in (4u8..=8u8).enumerate() {
        let target_date = base_day_ct + chrono::Duration::days((day_offset as i64) - 1);
        let date_iso = target_date.format("%Y-%m-%d").to_string();
        let day_label = target_date.format("%a, %b %-d").to_string();

        // Match SPC layer by exact valid date when present; never mismatch a dated polygon onto the wrong day!
        let spc_day = spc_by_date.get(&date_iso).copied().or_else(|| {
            let slot_d = spc_days.get(slot)?;
            match extract_spc_valid_date_iso(&slot_d.geojson) {
                Some(vd) if vd != date_iso => None,
                _ => Some(slot_d),
            }
        });
        let spc_geojson = spc_day
            .map(|s| s.geojson.clone())
            .unwrap_or_else(|| json!({"type": "FeatureCollection", "features": []}));
        let spc_raw_status = spc_day
            .map(|s| s.status.clone())
            .unwrap_or_else(|| "Potential Too Low".into());

        let fallback_hr_start = ((day_offset as usize) - 1) * 24;

        struct RawExtPoint {
            loc: config::LocationSpec,
            spc_prob: u8,
            heeler_raw: f64,
            euro_raw: f64,
            gfs_raw: f64,
            gem_raw: f64,
            has_euro: bool,
            has_gfs: bool,
            has_gem: bool,
            cape_i: i32,
            shear_i: i32,
            dew_i: i32,
            gust_i: i32,
            precip_in: f64,
            peak_ct_hr: Option<usize>,
        }

        let mut raw_ext: Vec<RawExtPoint> = Vec::with_capacity(locs.len());
        let mut ar_spc_max: u8 = 0;
        let mut ar_heeler_max: u8 = 0;
        let mut ar_euro_max: u8 = 0;
        let mut ar_gfs_max: u8 = 0;
        let mut ar_gem_max: u8 = 0;
        let mut ar_peak_cape: i32 = 0;
        let mut ar_peak_shear: i32 = 0;
        let mut ar_peak_dew: i32 = 0;
        let mut ar_peak_gust: i32 = 0;
        let mut ar_nocturnal = false;

        let mut ar_euro_valid = false;
        let mut ar_gfs_valid = false;
        let mut ar_gem_valid = false;

        for (loc_idx, loc) in locs.iter().enumerate() {
            let spc_prob = services::spc::evaluate_extended_point(&spc_geojson, loc.lat, loc.lon);

            let eval_at = |arr: Option<&Vec<Value>>| -> Option<ModelDayPointEval> {
                let h = arr?.get(loc_idx)?.get("hourly")?.as_object()?;
                let (hr_s, hr_e, s_ct) = find_convective_day_window(h, &date_iso, fallback_hr_start);
                evaluate_model_day_point(h, hr_s, hr_e, s_ct)
            };
            let ev_euro = eval_at(euro_arr);
            let ev_gfs = eval_at(gfs_arr);
            let ev_gem = eval_at(gem_arr);
            if ev_euro.is_some() { ar_euro_valid = true; }
            if ev_gfs.is_some() { ar_gfs_valid = true; }
            if ev_gem.is_some() { ar_gem_valid = true; }

            let (best_score, max_cape, max_shear, max_dew, max_gust, sum_precip, peak_ct_hr) =
                blend_three_center_scores(ev_euro, ev_gfs, ev_gem);

            let phys_ing_prob = score_to_extended_prob_pct(best_score) as f64;
            // Days 4–8 Severe ML:
            // Primary: True Operational GEFS v12 `geavg` + `gespr` + ~180 km neighborhood model
            //          (Hill et al. 2023 WAF; Clark et al. 2025 WAF — ZERO train-serve domain shift!).
            // Decoupled from Day 1-3 `sev_ml.is_active()` via `has_gefs_d48()`.
            // Fallback: Synoptic `day48_combined` head when GEFS S3 snapshot hasn't refreshed yet.
            let heeler_raw = if let Some(sev_ml) = services::severe_ml::global() {
                let op_gefs_prob = if sev_ml.has_gefs_d48() {
                    gefs_d48_snap
                        .as_ref()
                        .and_then(|g| g.lookup_features(&loc.id, loc.lat, loc.lon, &date_iso))
                        .and_then(|fv| sev_ml.predict_gefs_day48(fv))
                } else {
                    None
                };
                if let Some(g_ml) = op_gefs_prob {
                    used_operational_gefs = true;
                    let w_ml = match day_offset {
                        4 => 0.65,
                        5 => 0.60,
                        6 => 0.55,
                        _ => 0.50,
                    };
                    (w_ml * g_ml + (1.0 - w_ml) * phys_ing_prob).clamp(0.0, 45.0)
                } else if sev_ml.is_active() {
                    let entries: Vec<(f64, ModelDayPointEval)> = [
                        ev_euro.map(|m| (0.45, m)),
                        ev_gfs.map(|m| (0.35, m)),
                        ev_gem.map(|m| (0.20, m)),
                    ]
                    .into_iter()
                    .flatten()
                    .collect();
                    if !entries.is_empty() {
                        let w_sum: f64 = entries.iter().map(|(w, _)| *w).sum();
                        let wavg = |f: fn(&ModelDayPointEval) -> f64| -> f64 {
                            entries.iter().map(|(w, m)| w * f(m)).sum::<f64>() / w_sum
                        };
                        let cin_entries: Vec<(f64, f64)> = entries
                            .iter()
                            .filter(|(_, m)| m.has_cin)
                            .map(|(w, m)| (*w, m.coinc_cin))
                            .collect();
                        let coinc_cin_avg = if cin_entries.is_empty() {
                            0.0
                        } else {
                            let cw: f64 = cin_entries.iter().map(|(w, _)| *w).sum();
                            cin_entries.iter().map(|(w, c)| w * c).sum::<f64>() / cw
                        };
                        let coinc_pcp_pairs: Vec<(f64, f64)> = entries.iter().map(|(w, m)| (*w, m.coinc_precip)).collect();
                        let coinc_pcp_robust = robust_precip_wavg(&coinc_pcp_pairs, 0.25);
                        let doy = chrono::Datelike::ordinal(&target_date);
                        let est_frz_ft = (12_000.0 + (max_dew - 58.0) * 160.0).clamp(6_500.0, 15_500.0);
                        let ml_inp = services::severe_ml::SevereMlInput {
                            physics_score: best_score,
                            coinc_cape: max_cape,
                            max_cape: wavg(|m| m.max_cape_24h),
                            coinc_cin: coinc_cin_avg,
                            coinc_shear06_kt: max_shear,
                            max_shear06_kt: wavg(|m| m.max_shear_24h),
                            coinc_dew_f: max_dew,
                            max_dew_f: wavg(|m| m.max_dew_24h),
                            coinc_gust_mph: max_gust,
                            max_gust_mph: wavg(|m| m.max_gust_24h),
                            coinc_precip_in: coinc_pcp_robust,
                            sum_precip_in: sum_precip,
                            min_frz_ft: est_frz_ft,
                            day_of_year: doy,
                            lat: loc.lat,
                            lon: loc.lon,
                            ..Default::default()
                        };
                        if let Some(d48_ml) = sev_ml.predict(&ml_inp).day48_combined_pct {
                            let (w_ml, decay) = match day_offset {
                                4 => (0.50, 0.92),
                                5 => (0.45, 0.85),
                                6 => (0.35, 0.78),
                                _ => (0.25, 0.70),
                            };
                            (w_ml * (d48_ml * decay) + (1.0 - w_ml) * phys_ing_prob).clamp(0.0, 45.0)
                        } else {
                            phys_ing_prob
                        }
                    } else {
                        phys_ing_prob
                    }
                } else {
                    phys_ing_prob
                }
            } else {
                phys_ing_prob
            };

            raw_ext.push(RawExtPoint {
                loc: loc.clone(),
                spc_prob,
                heeler_raw,
                euro_raw: ev_euro.map(|m| m.prob_pct as f64).unwrap_or(0.0),
                gfs_raw: ev_gfs.map(|m| m.prob_pct as f64).unwrap_or(0.0),
                gem_raw: ev_gem.map(|m| m.prob_pct as f64).unwrap_or(0.0),
                has_euro: ev_euro.is_some(),
                has_gfs: ev_gfs.is_some(),
                has_gem: ev_gem.is_some(),
                cape_i: max_cape.round() as i32,
                shear_i: max_shear.round() as i32,
                dew_i: if max_dew > -90.0 { max_dew.round() as i32 } else { 0 },
                gust_i: max_gust.round() as i32,
                precip_in: (sum_precip * 100.0).round() / 100.0,
                peak_ct_hr,
            });
        }

        // Apply the same 25-mile (38 km) Gaussian mesoscale neighborhood smoothing across Days 4–8
        // raw probabilities BEFORE quantization so extended severe maps never fracture into isolated single-town dots!
        let ext_coords: Vec<(f64, f64)> = raw_ext.iter().map(|r| (r.loc.lat, r.loc.lon)).collect();
        let h_sm = smooth_mesoscale_25mi(&ext_coords, &raw_ext.iter().map(|r| r.heeler_raw).collect::<Vec<_>>());
        let eu_sm = smooth_mesoscale_25mi(&ext_coords, &raw_ext.iter().map(|r| r.euro_raw).collect::<Vec<_>>());
        let gf_sm = smooth_mesoscale_25mi(&ext_coords, &raw_ext.iter().map(|r| r.gfs_raw).collect::<Vec<_>>());
        let gm_sm = smooth_mesoscale_25mi(&ext_coords, &raw_ext.iter().map(|r| r.gem_raw).collect::<Vec<_>>());

        let mut points: Vec<models::SevereExtendedPoint> = Vec::with_capacity(raw_ext.len());
        for (i, rp) in raw_ext.into_iter().enumerate() {
            let spc_prob = rp.spc_prob;
            let heeler_ing_prob = services::ensemble::quantize_5pct(h_sm[i]).min(45);
            let euro_p = if rp.has_euro { services::ensemble::quantize_5pct(eu_sm[i]).min(45) } else { 0 };
            let gfs_p = if rp.has_gfs { services::ensemble::quantize_5pct(gf_sm[i]).min(45) } else { 0 };
            let gem_p = if rp.has_gem { services::ensemble::quantize_5pct(gm_sm[i]).min(45) } else { 0 };

            let mut combined = spc_prob.max(heeler_ing_prob);
            if spc_prob >= 15 && heeler_ing_prob >= 15 {
                combined = (combined + 5).min(45);
            }
            combined = ((combined + 2) / 5) * 5;
            combined = combined.min(45);

            // Keep ingredients_level strictly coherent with calibrated combined probability!
            let ingredients_level = if combined >= 30 {
                "Significant"
            } else if combined >= 15 {
                "Elevated"
            } else if combined >= 5 {
                "Low"
            } else {
                "None"
            };

            // `peak_ct_hr` is already an exact CT hour (0..23) computed from the winning valid model's `start_ct_hr`
            let nocturnal_risk = combined >= 10
                && rp.peak_ct_hr.map(|h| h >= 20 || h <= 5).unwrap_or(false);
            let peak_window = if combined >= 5 {
                rp.peak_ct_hr.map(format_ct_hour_window)
            } else {
                None
            };

            if rp.loc.in_arkansas {
                ar_spc_max = ar_spc_max.max(spc_prob);
                ar_heeler_max = ar_heeler_max.max(heeler_ing_prob);
                if rp.has_euro { ar_euro_max = ar_euro_max.max(euro_p); }
                if rp.has_gfs { ar_gfs_max = ar_gfs_max.max(gfs_p); }
                if rp.has_gem { ar_gem_max = ar_gem_max.max(gem_p); }
                ar_peak_cape = ar_peak_cape.max(rp.cape_i);
                ar_peak_shear = ar_peak_shear.max(rp.shear_i);
                ar_peak_dew = ar_peak_dew.max(rp.dew_i);
                ar_peak_gust = ar_peak_gust.max(rp.gust_i);
                if nocturnal_risk {
                    ar_nocturnal = true;
                }
            }

            points.push(models::SevereExtendedPoint {
                id: rp.loc.id,
                name: rp.loc.name,
                state: rp.loc.state,
                lat: rp.loc.lat,
                lon: rp.loc.lon,
                in_arkansas: rp.loc.in_arkansas,
                spc_prob_pct: spc_prob,
                combined_prob_pct: combined,
                model_consensus_prob_pct: heeler_ing_prob,
                euro_prob_pct: euro_p,
                gfs_prob_pct: gfs_p,
                gem_prob_pct: gem_p,
                ingredients_level: ingredients_level.into(),
                peak_cape_jkg: rp.cape_i,
                peak_shear_kt: rp.shear_i,
                peak_dewpoint_f: rp.dew_i,
                peak_gust_mph: rp.gust_i,
                precip_in: rp.precip_in,
                nocturnal_risk,
                peak_window,
            });
        }

        let (model_agreement, model_agreement_note) = classify_extended_model_agreement(
            ar_euro_valid.then_some(ar_euro_max),
            ar_gfs_valid.then_some(ar_gfs_max),
            ar_gem_valid.then_some(ar_gem_max),
        );

        // Arkansas-specific SPC status (avoid alarming AR users if a Day 4-8 polygon only covers another region)
        let spc_status = if ar_spc_max >= 30 {
            "30% Severe".to_string()
        } else if ar_spc_max >= 15 {
            "15% Severe".to_string()
        } else if spc_raw_status == "Predictability Too Low" {
            "Predictability Too Low".to_string()
        } else {
            "Potential Too Low".to_string()
        };

        let ingredients_tier = if ar_heeler_max >= 30 {
            "Significant"
        } else if ar_heeler_max >= 15 {
            "Elevated"
        } else if ar_heeler_max >= 5 {
            "Low / Watchable"
        } else {
            "Quiet"
        };

        let uncertainty_level = if day_offset <= 5 { "High" } else { "Very High" };

        let agreement_clean = model_agreement_note.trim().trim_end_matches('.');
        let ar_peak_shear_mph = (ar_peak_shear as f64 * 1.15078).round() as i32;
        let energy_desc = match ar_peak_cape {
            0..=299 => "low storm energy",
            300..=999 => "modest storm energy",
            1000..=1999 => "moderate storm energy",
            _ => "strong storm energy",
        };
        let summary = if ar_spc_max >= 15 {
            format!(
                "Official NOAA SPC highlights a {}% severe probability area intersecting Arkansas on Day {} ({}), backed by our 3-center global consensus ({}; {} with upper-level wind shear near {} mph and dewpoints around {}°F). Forecast uncertainty remains {} at this lead time — storm timing, track, and hazard type can shift considerably before Days 1–3.",
                ar_spc_max, day_offset, day_label, agreement_clean, energy_desc, ar_peak_shear_mph, ar_peak_dew, uncertainty_level.to_lowercase()
            )
        } else if ar_heeler_max >= 15 {
            format!(
                "SPC currently lists '{}' for Arkansas on Day {} ({}), while our 3-center consensus (Euro IFS {}% · GFS {}% · GEM {}%) flags a watchable severe setup up to {}% combined potential ({}, wind shear near {} mph, dewpoints around {}°F). Model agreement is {} and forecast uncertainty is {} — monitor closely as it nears Days 1–3.",
                spc_status, day_offset, day_label, ar_euro_max, ar_gfs_max, ar_gem_max, ar_heeler_max, energy_desc, ar_peak_shear_mph, ar_peak_dew, model_agreement.to_lowercase(), uncertainty_level.to_lowercase()
            )
        } else if ar_heeler_max >= 5 {
            format!(
                "Low/conditional severe ingredients signal ({}% max) on Day {} ({}) across Euro IFS ({}%), GFS ({}%), and GEM ({}%) with {}, wind shear near {} mph, and {}°F dewpoints. {} Forecast uncertainty is {}.",
                ar_heeler_max, day_offset, day_label, ar_euro_max, ar_gfs_max, ar_gem_max, energy_desc, ar_peak_shear_mph, ar_peak_dew, model_agreement_note, uncertainty_level.to_lowercase()
            )
        } else {
            format!(
                "Quiet severe signal across Arkansas on Day {} ({}) — SPC '{}' with limited overlapping instability and moisture ({}, dewpoints {}°F, wind shear near {} mph). {}",
                day_offset, day_label, spc_status, energy_desc, ar_peak_dew, ar_peak_shear_mph, model_agreement_note
            )
        };

        days.push(models::SevereExtendedDay {
            day_offset,
            date: date_iso,
            day_label,
            spc_status,
            spc_max_prob_pct: ar_spc_max,
            heeler_max_prob_pct: ar_heeler_max,
            ingredients_tier: ingredients_tier.into(),
            uncertainty_level: uncertainty_level.into(),
            peak_cape_jkg: ar_peak_cape,
            peak_shear_kt: ar_peak_shear,
            peak_dewpoint_f: ar_peak_dew,
            peak_gust_mph: ar_peak_gust,
            nocturnal_risk: ar_nocturnal,
            model_agreement,
            model_agreement_note,
            euro_max_prob_pct: ar_euro_max,
            gfs_max_prob_pct: ar_gfs_max,
            gem_max_prob_pct: ar_gem_max,
            models_available: models_available.clone(),
            summary,
            spc_geojson,
            points,
        });
    }

    let window_label = format!(
        "{} – {}",
        days.first().map(|d| d.day_label.as_str()).unwrap_or("Day 4"),
        days.last().map(|d| d.day_label.as_str()).unwrap_or("Day 8")
    );

    let uncertainty_notice = "Greater Forecast Uncertainty Past Days 1–3: Outlooks at Days 4–8 blend 3 global weather centers (ECMWF IFS, NOAA GFS, and Canadian GEM) with official NOAA SPC Day 4–8 outlooks to track broad severe-weather ingredients rather than pinpoint storm tracks or individual tornado/wind/hail percentages. Exact timing, storm mode, and severe coverage frequently shift significantly between runs — use Days 4–8 for early awareness and check back once any potential system enters the Day 1–3 window.".to_string();

    let active_days: Vec<String> = days
        .iter()
        .filter(|d| d.spc_max_prob_pct >= 15 || d.heeler_max_prob_pct >= 5)
        .map(|d| {
            format!(
                "Day {} ({}): SPC {}, 3-center combined {}% ({}, agreement={}, Euro {}% / GFS {}% / GEM {}%), consensus CAPE {} J/kg, 0-6 km shear {} kt, dewpoint {}°F, gusts {} mph{}",
                d.day_offset,
                d.day_label,
                d.spc_status,
                d.heeler_max_prob_pct,
                d.ingredients_tier,
                d.model_agreement,
                d.euro_max_prob_pct,
                d.gfs_max_prob_pct,
                d.gem_max_prob_pct,
                d.peak_cape_jkg,
                d.peak_shear_kt,
                d.peak_dewpoint_f,
                d.peak_gust_mph,
                if d.nocturnal_risk { " (overnight window possible)" } else { "" }
            )
        })
        .collect();
    let quiet_days: Vec<String> = days
        .iter()
        .filter(|d| d.spc_max_prob_pct < 15 && d.heeler_max_prob_pct < 5)
        .map(|d| format!("Day {} ({})", d.day_offset, d.day_label))
        .collect();

    // Retrieve Arkansas Severe / HSLC / Nocturnal meteorology RAG context for heeler-met:14b-v3
    let has_hslc_hint = days
        .iter()
        .any(|d| d.heeler_max_prob_pct >= 5 && d.peak_cape_jkg < 500 && d.peak_shear_kt >= 40);
    let rag_query = if has_hslc_hint {
        "Arkansas severe thunderstorm HSLC high shear low CAPE cool season wind shear nocturnal tornado"
    } else {
        "Arkansas severe thunderstorm supercell CAPE wind shear Gulf moisture nocturnal tornado"
    };
    let rag_ctx = state.rag.retrieve_by_keywords(rag_query, 2);
    let rag_snippet = if rag_ctx.trim().is_empty() {
        String::new()
    } else {
        let short: String = rag_ctx.chars().take(420).collect();
        format!(" Arkansas meteorology reference: {}", short.replace('\n', " "))
    };

    let facts = if active_days.is_empty() {
        format!(
            "Arkansas Days 4-8 3-center extended severe window ({}): All 5 days currently show 0% severe potential across Euro IFS, NOAA GFS, and Canadian GEM with no SPC Day 4-8 severe areas. Forecast uncertainty is High to Very High past Days 1-3.",
            window_label
        )
    } else {
        format!(
            "Arkansas Days 4-8 3-center extended severe window ({}). Active or watchable days: {}. Quiet 0% days: {}. Forecast uncertainty is High (Days 4-5) to Very High (Days 6-8) past Days 1-3; exact storm timing, track, and mode remain fluid.{}",
            window_label,
            active_days.join("; "),
            if quiet_days.is_empty() { "None".to_string() } else { quiet_days.join(", ") },
            rag_snippet
        )
    };

    let mut effective_cfg = state.cfg.clone();
    if simulate_ai_down {
        effective_cfg.force_nws_failover = true;
    }

    let peak_day = days
        .iter()
        .max_by_key(|d| (d.spc_max_prob_pct, d.heeler_max_prob_pct, d.peak_cape_jkg))
        .cloned();
    let fallback_discussion = match peak_day {
        Some(ref pd) if pd.heeler_max_prob_pct >= 15 || pd.spc_max_prob_pct >= 15 => format!(
            "Across Days 4–8 ({}), the strongest Arkansas severe signal focuses around Day {} ({}, SPC: {}, 3-Center Combined Potential up to {}% with {} model agreement — Euro {}% / GFS {}% / GEM {}%; consensus CAPE {} J/kg, 0–6 km shear {} kt, dewpoints {}°F). Remember that forecast uncertainty is significantly greater past Days 1–3 — exact timing, moisture return, and storm mode remain subject to major shifts before entering the Day 1–3 window.",
            window_label, pd.day_offset, pd.day_label, pd.spc_status, pd.heeler_max_prob_pct, pd.model_agreement.to_lowercase(), pd.euro_max_prob_pct, pd.gfs_max_prob_pct, pd.gem_max_prob_pct, pd.peak_cape_jkg, pd.peak_shear_kt, pd.peak_dewpoint_f
        ),
        _ => format!(
            "Across Days 4–8 ({}), severe thunderstorm potential currently appears low across Arkansas across all three global centers (ECMWF IFS, NOAA GFS, and Canadian GEM) with no active SPC Day 4–8 severe areas. Because forecast uncertainty is significantly greater past Days 1–3, continue checking daily updates in case a stronger mid-level trough or moisture surge develops.",
            window_label
        ),
    };

    let (ai_discussion, ai_active, ai_model_used, source_mode, reason) =
        match services::ai_analyst::synthesize_short_discussion(
            &state.http,
            &effective_cfg,
            "Days 4-8 extended severe weather potential from our 3-center Euro/GFS/GEM consensus in plain English (clearly state model agreement and greater forecast uncertainty past Days 1-3)",
            &facts,
        )
        .await
        {
            Ok((txt, used_model)) => {
                let clean = txt.trim();
                let ext_peak_any = days
                    .iter()
                    .map(|d| d.heeler_max_prob_pct.max(d.spc_max_prob_pct))
                    .max()
                    .unwrap_or(0);
                let ext_spc_max = days.iter().map(|d| d.spc_max_prob_pct).max().unwrap_or(0);
                let ext_spc_cat = if ext_spc_max >= 30 {
                    "ENH"
                } else if ext_spc_max >= 15 {
                    "SLGT"
                } else {
                    "NONE"
                };
                let looks_echoed = clean.starts_with("Arkansas Days 4-8")
                    || clean.contains("Active or watchable days:")
                    || clean.len() < 40;
                if looks_echoed
                    || !services::ai_analyst::verify_grounded_severe_prose(
                        clean,
                        ext_peak_any,
                        ext_spc_cat,
                        active_days.is_empty(),
                        Some(&facts),
                    )
                {
                    (
                        fallback_discussion.clone(),
                        false,
                        None,
                        "nws_failover".to_string(),
                        Some("AI extended severe output failed grounding check; displaying deterministic 3-center consensus.".to_string()),
                    )
                } else {
                    (clean.to_string(), true, Some(used_model), "heeler_ai".to_string(), None)
                }
            }
            Err(e) => (
                fallback_discussion,
                false,
                None,
                "nws_failover".to_string(),
                Some(format!(
                    "AI extended severe discussion unavailable ({}); displaying calibrated NOAA SPC Day 4–8 & 3-center global ingredients.",
                    e
                )),
            ),
        };

    let mut models_used = vec!["NOAA SPC Day 4–8 Probabilistic Outlooks".to_string()];
    if used_operational_gefs {
        models_used.push("Operational NOAA GEFS v12 Days 4–8 Severe ML (geavg + gespr)".to_string());
    }
    if euro_arr.is_some() {
        models_used.push("ECMWF IFS (Euro) 9-Day Severe Ingredients (45% wt)".to_string());
    }
    if gfs_arr.is_some() {
        models_used.push("NOAA GFS 0.25° 9-Day Severe Ingredients (35% wt)".to_string());
    }
    if gem_arr.is_some() {
        models_used.push("Canadian GEM 9-Day Severe Ingredients (20% wt)".to_string());
    }

    Ok(models::SevereExtendedResponse {
        meta: FailoverMeta {
            source_mode,
            ai_active,
            ai_model: ai_model_used,
            fallback_reason: reason,
            generated_at: chrono::Utc::now().to_rfc3339(),
            models_used,
        },
        window_label,
        uncertainty_notice,
        ai_discussion,
        days,
    })
}

async fn long_range_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HomeQuery>,
) -> impl IntoResponse {
    let allow_simulate_down =
        is_authorized_local_admin(&state, peer.ip(), &headers) && q.simulate_ai_down;
    // Keep trusted NWS-resolved name/county during AI briefing & shared cache write (prevents prompt/cache poisoning),
    // and overlay caller-requested sanitized town label ONLY on the returned response.
    let (loc, req_name, req_county, req_lat, req_lon) = if let (Some(lat), Some(lon)) = (q.lat, q.lon) {
        if lat.is_finite() && lon.is_finite() && point_in_extended_domain(lat, lon) {
            let mut resolved = services::nws::resolve_point_location(
                &state.http,
                &state.cache,
                &state.cfg.nws_user_agent,
                lat,
                lon,
            )
            .await;
            resolved.lat = lat;
            resolved.lon = lon;
            let overlay_name = sanitize_place_label(q.label.as_deref()).unwrap_or_else(|| resolved.name.clone());
            let overlay_county = sanitize_place_label(q.county.as_deref()).unwrap_or_else(|| resolved.county.clone());
            (resolved, overlay_name, overlay_county, lat, lon)
        } else {
            let l = find_location(q.location.as_deref());
            let (rn, rc, rla, rlo) = (l.name.clone(), l.county.clone(), l.lat, l.lon);
            (l, rn, rc, rla, rlo)
        }
    } else {
        let l = find_location(q.location.as_deref());
        let (rn, rc, rla, rlo) = (l.name.clone(), l.county.clone(), l.lat, l.lon);
        (l, rn, rc, rla, rlo)
    };

    let stale_fallback_key = format!(
        "long_range_latest:v7:{:.2}:{:.2}",
        (loc.lat / 0.15).round() * 0.15,
        (loc.lon / 0.15).round() * 0.15
    );

    // Helper: deduplicated background Long-Range refresh (1 inflight job per 0.15° grid cell)
    let spawn_lr_bg_refresh = |state: &Arc<AppState>, bg_loc: LocationSpec, bg_stale_key: String| {
        let inflight_key = format!("lr_bg:{}", bg_stale_key);
        let should_spawn = state
            .home_inflight
            .lock()
            .map(|mut s| s.insert(inflight_key.clone()))
            .unwrap_or(false);
        if should_spawn {
            if let Ok(permit) = Arc::clone(&state.swr_sem).try_acquire_owned() {
                let bg_state = Arc::clone(state);
                tokio::spawn(async move {
                    let _permit = permit;
                    let _guard = InflightGuard {
                        state: Arc::clone(&bg_state),
                        key: inflight_key,
                    };
                    if let Ok(resp) = services::long_range::build_long_range_outlook(
                        &bg_state.http,
                        &bg_state.cfg,
                        &bg_state.cache,
                        &bg_state.rag,
                        &bg_loc,
                        false,
                    )
                    .await
                    {
                        let prev_gen = bg_state
                            .cache
                            .get_stale::<models::LongRangeResponse>(&bg_stale_key)
                            .map(|r| r.generated_at);
                        if prev_gen.as_deref() != Some(resp.generated_at.as_str()) {
                            bg_state.cache.set(&bg_stale_key, &resp, 172_800);
                        }
                    }
                });
            } else if let Ok(mut s) = state.home_inflight.lock() {
                s.remove(&inflight_key);
            }
        }
    };

    // Helper: find nearest recent (<72h) pre-warmed regional hub so brand-new/cold towns NEVER hit
    // Cloudflare Edge's 22s origin timeout while their exact 0.15° cell warms in the background.
    let nearest_prewarmed_lr = |state: &Arc<AppState>, target_lat: f64, target_lon: f64| -> Option<models::LongRangeResponse> {
        let mut best: Option<(f64, models::LongRangeResponse)> = None;
        for hub_id in ["beebe-ar", "little-rock-ar", "fayetteville-ar"] {
            let hub = find_location(Some(hub_id));
            let hub_key = format!(
                "long_range_latest:v7:{:.2}:{:.2}",
                (hub.lat / 0.15).round() * 0.15,
                (hub.lon / 0.15).round() * 0.15
            );
            if let Some((resp, age_s)) = state
                .cache
                .get_stale_with_age::<models::LongRangeResponse>(&hub_key)
            {
                if age_s < 259_200 {
                    let dist2 = (hub.lat - target_lat).powi(2) + (hub.lon - target_lon).powi(2);
                    if best.as_ref().map(|(d, _)| dist2 < *d).unwrap_or(true) {
                        best = Some((dist2, resp));
                    }
                }
            }
        }
        best.map(|(_, r)| r)
    };

    // Stale-While-Revalidate (<72h) + Instant Nearest-Hub Cold Fallback:
    // Days 6–14 patterns are statewide/synoptic; always answer in <50ms and refresh in the background!
    if !allow_simulate_down {
        if let Some((mut cached, age_s)) = state
            .cache
            .get_stale_with_age::<models::LongRangeResponse>(&stale_fallback_key)
        {
            if age_s < 259_200 {
                services::long_range::refresh_long_range_cpc_urls(&mut cached);
                cached.location = loc.clone();
                cached.location.name = req_name;
                cached.location.county = req_county;
                cached.location.lat = req_lat;
                cached.location.lon = req_lon;
                if age_s >= 21_600 {
                    spawn_lr_bg_refresh(&state, loc.clone(), stale_fallback_key.clone());
                }
                return (StatusCode::OK, Json(json!(cached)));
            }
        }

        // Brand-new or >72h uncached town: serve nearest pre-warmed regional hub immediately
        // while preserving the requested location's exact state/WFO/region metadata.
        if let Some(mut hub_resp) = nearest_prewarmed_lr(&state, req_lat, req_lon) {
            services::long_range::refresh_long_range_cpc_urls(&mut hub_resp);
            hub_resp.location = loc.clone();
            hub_resp.location.name = req_name;
            hub_resp.location.county = req_county;
            hub_resp.location.lat = req_lat;
            hub_resp.location.lon = req_lon;
            let allow_bg = !loc.id.starts_with("pt-")
                || state.rate_limiter.check_and_record_with_trust(
                    &headers,
                    peer.ip(),
                    has_valid_origin_secret(&state, &headers),
                    "lr_cold",
                    15,
                    60,
                );
            if allow_bg {
                spawn_lr_bg_refresh(&state, loc.clone(), stale_fallback_key.clone());
            }
            return (StatusCode::OK, Json(json!(hub_resp)));
        }
    }

    if loc.id.starts_with("pt-")
        && !state.rate_limiter.check_and_record_with_trust(
            &headers,
            peer.ip(),
            has_valid_origin_secret(&state, &headers),
            "lr_cold",
            15,
            60,
        )
    {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": "Too many custom-point long-range requests. Please wait a moment."})),
        );
    }

    match services::long_range::build_long_range_outlook(
        &state.http,
        &state.cfg,
        &state.cache,
        &state.rag,
        &loc,
        allow_simulate_down,
    )
    .await
    {
        Ok(mut resp) => {
            if !allow_simulate_down {
                state.cache.set(&stale_fallback_key, &resp, 172_800);
            }
            resp.location = loc.clone();
            resp.location.name = req_name;
            resp.location.county = req_county;
            resp.location.lat = req_lat;
            resp.location.lon = req_lon;
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            if let Some(mut stale) = state
                .cache
                .get_stale::<models::LongRangeResponse>(&stale_fallback_key)
                .or_else(|| nearest_prewarmed_lr(&state, req_lat, req_lon))
            {
                warn!("GET /api/long-range upstream hiccup ({}); serving cached outlook.", e);
                services::long_range::refresh_long_range_cpc_urls(&mut stale);
                stale.location = loc.clone();
                stale.location.name = req_name;
                stale.location.county = req_county;
                stale.location.lat = req_lat;
                stale.location.lon = req_lon;
                return (StatusCode::OK, Json(json!(stale)));
            }
            warn!("GET /api/long-range returning 502 Bad Gateway: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "Long Range outlook is temporarily unavailable. Please try again shortly."})),
            )
        }
    }
}

async fn long_range_seasonal_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HomeQuery>,
) -> impl IntoResponse {
    let allow_simulate_down =
        is_authorized_local_admin(&state, peer.ip(), &headers) && q.simulate_ai_down;
    let stale_key = "seasonal_latest:v3";

    // Stale-While-Revalidate (<36h): return instant cached 1-Month & 3-Month outlook (only if real ensemble members are present),
    // and deduplicate 1 background refresh once it ages past 12 hours!
    if !allow_simulate_down {
        if let Some((mut cached, age_s)) = state
            .cache
            .get_stale_with_age::<models::SeasonalOutlookResponse>(stale_key)
        {
            if age_s < 129_600 && (cached.one_month.member_count > 0 || cached.three_month.member_count > 0) {
                services::long_range::refresh_seasonal_cpc_urls(&mut cached);
                if age_s >= 43_200 {
                    let inflight_key = "seasonal_bg:v1".to_string();
                    let should_spawn = state
                        .home_inflight
                        .lock()
                        .map(|mut s| s.insert(inflight_key.clone()))
                        .unwrap_or(false);
                    if should_spawn {
                        if let Ok(permit) = Arc::clone(&state.swr_sem).try_acquire_owned() {
                            let bg_state = Arc::clone(&state);
                            tokio::spawn(async move {
                                let _permit = permit;
                                let _guard = InflightGuard {
                                    state: Arc::clone(&bg_state),
                                    key: inflight_key,
                                };
                                if let Ok(resp) = services::long_range::build_seasonal_outlook(
                                    &bg_state.http,
                                    &bg_state.cfg,
                                    &bg_state.cache,
                                    &bg_state.rag,
                                    false,
                                )
                                .await
                                {
                                    if resp.one_month.member_count > 0 || resp.three_month.member_count > 0 {
                                        bg_state.cache.set(stale_key, &resp, 172_800);
                                    }
                                }
                            });
                        } else if let Ok(mut s) = state.home_inflight.lock() {
                            s.remove(&inflight_key);
                        }
                    }
                }
                return (StatusCode::OK, Json(json!(cached)));
            }
        }
    }

    match services::long_range::build_seasonal_outlook(
        &state.http,
        &state.cfg,
        &state.cache,
        &state.rag,
        allow_simulate_down,
    )
    .await
    {
        Ok(resp) => {
            if !allow_simulate_down && (resp.one_month.member_count > 0 || resp.three_month.member_count > 0) {
                state.cache.set(stale_key, &resp, 172_800);
            }
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            if let Some(mut stale) = state
                .cache
                .get_stale::<models::SeasonalOutlookResponse>(stale_key)
            {
                warn!(
                    "GET /api/long-range/seasonal upstream hiccup ({}); serving stale seasonal outlook.",
                    e
                );
                services::long_range::refresh_seasonal_cpc_urls(&mut stale);
                return (StatusCode::OK, Json(json!(stale)));
            }
            warn!("GET /api/long-range/seasonal returning 502 Bad Gateway: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "Seasonal outlook is temporarily unavailable. Please try again shortly."})),
            )
        }
    }
}

fn extract_domain_freezing_level_ft(state: &Arc<AppState>, day: u8, date_iso: &str) -> Option<i32> {
    let fallback_start = match day {
        1 => 0usize,
        2 => 24usize,
        3 => 48usize,
        _ => return None,
    };
    const MAX_FRZ_STALE_SECS: i64 = 24 * 3600;
    // Read from canonical live deterministic hub caches (`om_det:v6:*` via shared helper) FIRST,
    // strictly bounding stale age <= 24h so weeks-old `om_spatial_severe:v5` can NEVER outvote fresh hubs!
    let mut entries: Vec<Value> = Vec::new();
    let hub_keys = [
        services::ensemble::om_det_cache_key(34.7465, -92.2896), // Little Rock
        services::ensemble::om_det_cache_key(35.0715, -91.8857), // Beebe / Central
        services::ensemble::om_det_cache_key(36.0626, -94.1574), // Fayetteville / NW
    ];
    for key in &hub_keys {
        if let Some((raw, age)) = state.cache.get_stale_with_age::<Value>(key) {
            if age <= MAX_FRZ_STALE_SECS {
                if let Some(arr) = raw.as_array() {
                    entries.extend(arr.iter().cloned());
                } else if raw.is_object() {
                    entries.push(raw);
                }
            }
        }
    }
    // Only consult `om_spatial_severe:v5` or prefix fallback if fresh hub entries are empty
    if entries.is_empty() {
        if let Some((raw, age)) = state.cache.get_stale_with_age::<Value>("om_spatial_severe:v5") {
            if age <= MAX_FRZ_STALE_SECS {
                if let Some(arr) = raw.as_array() {
                    entries.extend(arr.iter().cloned());
                } else if raw.is_object() {
                    entries.push(raw);
                }
            }
        }
    }
    if entries.is_empty() {
        if let Some((raw, age)) = state
            .cache
            .get_latest_by_prefix_with_age::<Value>(services::ensemble::OM_DET_CACHE_PREFIX)
        {
            if age <= MAX_FRZ_STALE_SECS {
                if let Some(arr) = raw.as_array() {
                    entries.extend(arr.iter().cloned());
                } else if raw.is_object() {
                    entries.push(raw);
                }
            }
        }
    }
    // Compute per-station convective-window MINIMUM 0°C freezing level (matching `min_frz_ft` in
    // `train_severe_ml_arkansas.py`), strictly requiring `date_iso` to exist in `hourly.time`!
    let mut station_mins: Vec<f64> = Vec::with_capacity(entries.len());
    for entry in &entries {
        let Some(h) = entry.get("hourly").and_then(|v| v.as_object()) else {
            continue;
        };
        let has_target_date = h
            .get("time")
            .and_then(|v| v.as_array())
            .map(|times| {
                times
                    .iter()
                    .any(|t| t.as_str().is_some_and(|s| s.starts_with(date_iso)))
            })
            .unwrap_or(false);
        if !has_target_date {
            continue;
        }
        let (start_hr, end_hr, _) = find_convective_day_window(h, date_iso, fallback_start);
        let units = entry.get("hourly_units").and_then(|v| v.as_object());
        let mut st_min = f64::INFINITY;
        for (k, v) in h {
            if !k.starts_with("freezing_level_height") {
                continue;
            }
            let unit_is_m = units
                .and_then(|u| u.get(k))
                .and_then(|u| u.as_str())
                .map(|s| s.eq_ignore_ascii_case("m"))
                .unwrap_or(false);
            if let Some(arr) = v.as_array() {
                let hi = end_hr.min(arr.len());
                for item in arr.iter().take(hi).skip(start_hr.min(hi)) {
                    if let Some(raw_v) = item.as_f64().filter(|x| x.is_finite()) {
                        let ft = if unit_is_m { raw_v * 3.28084 } else { raw_v };
                        if (0.0..=24_000.0).contains(&ft) && ft < st_min {
                            st_min = ft;
                        }
                    }
                }
            }
        }
        if st_min.is_finite() {
            station_mins.push(st_min);
        }
    }
    if station_mins.is_empty() {
        // Fallback to live 12Z/00Z ECMWF IFS S3 upper-air 850 hPa T + 700-500 lapse rate matched strictly by date_iso
        if let Some(ec) = services::s3_nwp::get_cached_ecmwf_s3(&state.cache) {
            let mut ec_sum = 0.0_f64;
            let mut ec_n = 0usize;
            for loc in domain_locations().into_iter().filter(|l| l.in_arkansas) {
                if let Some(d) = ec.lookup_day(&loc.id, loc.lat, loc.lon, date_iso) {
                    let t850 = d.t850_c;
                    let lr = d.lapse_700_500_c_km.clamp(4.5, 9.5);
                    let t700 = t850 - lr * 1.55;
                    let ft = if t850 <= 0.0 {
                        (4_800.0 + t850 * 450.0).clamp(500.0, 5_000.0)
                    } else if t700 <= 0.0 {
                        let frac = (t850 / (t850 - t700).max(0.5)).clamp(0.0, 1.0);
                        (4_900.0 + frac * 5_000.0).clamp(4_900.0, 10_200.0)
                    } else {
                        (9_900.0 + t700 * (3280.84 / lr)).clamp(9_900.0, 17_500.0)
                    };
                    ec_sum += ft;
                    ec_n += 1;
                }
            }
            if ec_n > 0 {
                return Some((((ec_sum / ec_n as f64) / 100.0).round() * 100.0) as i32);
            }
        }
        return None;
    }
    station_mins.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q25_ft = station_mins[station_mins.len() / 4];
    Some(((q25_ft / 100.0).round() * 100.0) as i32)
}

/// Extracts the **current-hour** 0°C freezing-level altitude (km MSL) near a NEXRAD radar site
/// (median across fresh <=12h models within ±2h of now, falling back to live KLZK RAOB sounding),
/// avoiding the severe-ML 24h-minimum helper that would suppress warm-sector TDS during cold-front days!
fn extract_current_radar_freezing_level_km(
    state: &Arc<AppState>,
    site_lat: f64,
    site_lon: f64,
) -> Option<f64> {
    const MAX_LIVE_FRZ_AGE_SECS: i64 = 12 * 3600;
    let now_utc = Utc::now();
    let ct_off_h = services::solar::us_central_offset_hours_utc(now_utc) as i64;
    let now_ct = now_utc + chrono::Duration::hours(ct_off_h);
    let now_hour_markers: Vec<String> = (-2..=2i64)
        .map(|dh| (now_ct + chrono::Duration::hours(dh)).format("%Y-%m-%dT%H:00").to_string())
        .collect();

    let candidate_keys = [
        services::ensemble::om_det_cache_key(site_lat, site_lon),
        services::ensemble::om_det_cache_key(34.7465, -92.2896),
        services::ensemble::om_det_cache_key(35.0715, -91.8857),
        services::ensemble::om_det_cache_key(36.0626, -94.1574),
    ];
    let mut vals_km: Vec<f64> = Vec::new();
    for key in &candidate_keys {
        let Some((raw, age)) = state.cache.get_stale_with_age::<Value>(key) else {
            continue;
        };
        if age > MAX_LIVE_FRZ_AGE_SECS {
            continue;
        }
        let Some(h) = raw.get("hourly").and_then(|v| v.as_object()) else {
            continue;
        };
        let Some(times) = h.get("time").and_then(|v| v.as_array()) else {
            continue;
        };
        let matching_indices: Vec<usize> = times
            .iter()
            .enumerate()
            .filter_map(|(idx, t)| {
                let ts = t.as_str()?;
                if now_hour_markers.iter().any(|m| m == ts) {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        if matching_indices.is_empty() {
            continue;
        }
        let units = raw.get("hourly_units").and_then(|v| v.as_object());
        for (k, v) in h {
            if !k.starts_with("freezing_level_height") {
                continue;
            }
            let unit_is_m = units
                .and_then(|u| u.get(k))
                .and_then(|u| u.as_str())
                .map(|s| s.eq_ignore_ascii_case("m"))
                .unwrap_or(false);
            if let Some(arr) = v.as_array() {
                for &idx in &matching_indices {
                    if let Some(raw_v) = arr.get(idx).and_then(|x| x.as_f64()).filter(|x| x.is_finite()) {
                        let km = if unit_is_m { raw_v / 1000.0 } else { raw_v * 0.0003048 };
                        if (0.0..=7.5).contains(&km) {
                            vals_km.push(km);
                        }
                    }
                }
            }
        }
        if !vals_km.is_empty() {
            break; // Site-local or nearest fresh hub succeeded
        }
    }
    if !vals_km.is_empty() {
        vals_km.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = vals_km[vals_km.len() / 2];
        return Some(med.clamp(0.0, 6.5));
    }
    // Fallback 1: live KLZK upper-air sounding freezing level (<= 14h old; add KLZK 565 ft station elevation for MSL!)
    for rk in ["raob_sounding:v2:72340", "raob_sounding:v1:72340"] {
        if let Some((raob, age)) = state.cache.get_stale_with_age::<services::raob::RaobSounding>(rk) {
            if age <= 14 * 3600 {
                if let Some(ft_agl) = raob.freezing_level_agl_ft {
                    return Some(((ft_agl as f64 + 565.0) * 0.0003048).clamp(0.0, 6.5));
                }
            }
        }
    }
    // Fallback 2: bounded-age domain freezing level for today CT
    let today_iso = now_ct.format("%Y-%m-%d").to_string();
    extract_domain_freezing_level_ft(state, 1, &today_iso)
        .map(|ft| (ft as f64 * 0.0003048).clamp(0.0, 6.5))
}

fn format_ct_hour_single(hr: usize) -> String {
    let h = hr % 24;
    let h12 = match h % 12 {
        0 => 12,
        x => x,
    };
    let ampm = if h < 12 { "AM" } else { "PM" };
    format!("{} {} CT", h12, ampm)
}

fn score_independent_day13_hazards(
    day: u8,
    score: f64,
    cape: f64,
    shear: f64,
    dew: f64,
    gust: f64,
    precip: f64,
    frz_ft: f64,
    refs_uh25: u8,
    refs_uh75: u8,
    refs_maxref50: u8,
    refs_hlcy200: u8,
    obs_srh_0_1km: Option<i32>,
) -> (u8, u8, u8, u8, u8, u8, u8, u8, u8) {
    let q5 = services::ensemble::quantize_5pct;

    if day == 3 {
        // Day 3 Combined Severe Probability (100% independent Heeler 3-center model signal)
        let mut raw: f64 = if score >= 88.0 {
            45.0
        } else if score >= 75.0 {
            30.0
        } else if score >= 60.0 {
            20.0
        } else if score >= 45.0 {
            15.0
        } else if score >= 25.0 {
            10.0
        } else if score >= 10.0 {
            5.0
        } else {
            0.0
        };
        if gust >= 55.0 && cape >= 500.0 && precip >= 0.05 {
            raw = raw.max(25.0);
        } else if gust >= 45.0 && cape >= 300.0 && precip >= 0.05 {
            raw = raw.max(10.0);
        }
        let comb_p = q5(raw);
        let comb_sig = if comb_p >= 15 && cape >= 1500.0 && shear >= 45.0 && dew >= 62.0 { 1 } else { 0 };
        let comb_i = services::ensemble::severe_risk_level_5(comb_p, comb_sig, false);
        return (0, 0, 0, comb_p, comb_i, comb_sig, 0, 0, 0);
    }

    // Days 1–2: Independent Heeler Tornado, Damaging Wind, and Hail probabilities
    let conv_active = (cape >= 220.0 || (cape >= 60.0 && dew >= 54.0 && shear >= 40.0)) && precip >= 0.04;

    // 1. Tornado (CAPE/HSLC + deep-layer shear + moisture + 3 km REFS supercell rotation + live RAP/RAOB 0-1 km SRH)
    let mut torn_raw = 0.0_f64;
    if score >= 78.0 && shear >= 42.0 && dew >= 62.0 {
        torn_raw = 20.0;
    } else if score >= 58.0 && shear >= 36.0 && dew >= 59.0 {
        torn_raw = 10.0;
    } else if score >= 32.0 && shear >= 32.0 && dew >= 55.0 {
        torn_raw = 5.0;
    }
    // Live Day 1 HSLC low-level helicity boost when RAP/KLZK sounding confirms strong 0-1 km SRH with active convection
    if day == 1 && conv_active {
        let srh1 = obs_srh_0_1km.unwrap_or(0);
        if srh1 >= 250 && cape >= 250.0 && dew >= 56.0 {
            torn_raw = torn_raw.max(10.0);
        } else if srh1 >= 180 && cape >= 150.0 && dew >= 54.0 {
            torn_raw = torn_raw.max(5.0);
        }
    }
    if conv_active && cape >= 300.0 && dew >= 54.0 {
        if refs_uh75 >= 25 && refs_hlcy200 >= 35 {
            torn_raw = torn_raw.max(15.0);
        } else if refs_uh75 >= 15 && refs_hlcy200 >= 25 {
            torn_raw = torn_raw.max(10.0);
        } else if refs_uh25 >= 25 && refs_hlcy200 >= 25 {
            torn_raw = torn_raw.max(5.0);
        }
    }
    let torn_p = services::ensemble::quantize_tornado_pct(torn_raw);
    let torn_sig = if torn_p >= 5 && conv_active && cape >= 500.0 && refs_uh75 >= 25 && refs_hlcy200 >= 35 {
        1
    } else {
        0
    };
    let torn_i = services::ensemble::severe_risk_level_5(torn_p, torn_sig, true);

    // 2. Damaging Wind (gusts + convective score + 3 km REFS intense cores) — strictly gated on conv_active!
    let mut wind_raw: f64 = if score >= 82.0 {
        40.0
    } else if score >= 62.0 {
        25.0
    } else if score >= 42.0 {
        15.0
    } else if score >= 24.0 {
        10.0
    } else if score >= 12.0 {
        5.0
    } else {
        0.0
    };
    if gust >= 58.0 && conv_active {
        wind_raw = wind_raw.max(45.0);
    } else if gust >= 48.0 && conv_active {
        wind_raw = wind_raw.max(25.0);
    } else if gust >= 40.0 && conv_active {
        wind_raw = wind_raw.max(10.0);
    }
    if refs_maxref50 >= 50 && conv_active {
        wind_raw = wind_raw.max(25.0);
    } else if refs_maxref50 >= 30 && conv_active {
        wind_raw = wind_raw.max(15.0);
    } else if refs_maxref50 >= 15 && conv_active {
        wind_raw = wind_raw.max(5.0);
    }
    let wind_p = q5(wind_raw);
    let wind_sig = if wind_p >= 5 && conv_active && (gust >= 58.0 || (shear >= 48.0 && cape >= 1000.0 && refs_maxref50 >= 30)) { 1 } else { 0 };
    let wind_i = services::ensemble::severe_risk_level_5(wind_p, wind_sig, false);

    // 3. Hail (CAPE + shear + favorable freezing level + 3 km REFS updrafts)
    let favorable_frz = frz_ft <= 12_500.0;
    let mut hail_raw = 0.0_f64;
    if conv_active && cape >= 2000.0 && shear >= 32.0 && favorable_frz {
        hail_raw = 30.0;
    } else if conv_active && cape >= 1200.0 && shear >= 28.0 && favorable_frz {
        hail_raw = 15.0;
    } else if conv_active && cape >= 750.0 && shear >= 25.0 {
        hail_raw = 10.0;
    } else if conv_active && cape >= 450.0 && (favorable_frz || shear >= 30.0) {
        hail_raw = 5.0;
    }
    if refs_uh25 >= 25 && refs_maxref50 >= 30 && cape >= 500.0 {
        hail_raw = hail_raw.max(15.0);
    } else if refs_uh25 >= 15 && cape >= 400.0 {
        hail_raw = hail_raw.max(5.0);
    }
    let hail_p = q5(hail_raw);
    let hail_sig = if hail_p >= 5 && conv_active && cape >= 2000.0 && shear >= 35.0 && favorable_frz { 1 } else { 0 };
    let hail_i = services::ensemble::severe_risk_level_5(hail_p, hail_sig, false);

    (torn_p, torn_i, torn_sig, wind_p, wind_i, wind_sig, hail_p, hail_i, hail_sig)
}

/// Standard unbiased isotropic Gaussian mesoscale neighborhood smoother (Brooks et al. 1998 /
/// Sobash et al. 2011 SPC neighborhood probability definition): σ = 46 km, truncated at 125 km
/// with unbiased 1.0 self-weight so rural East/SE Arkansas hubs (55–99 km apart like Monticello
/// and Helena-West Helena) smooth cleanly without cutout holes or 1-town noise spikes!
fn smooth_mesoscale_25mi(coords: &[(f64, f64)], vals: &[f64]) -> Vec<f64> {
    const SIGMA_KM: f64 = 46.0;
    const MAX_DIST_KM: f64 = 125.0;
    const TWO_SIGMA2: f64 = 2.0 * SIGMA_KM * SIGMA_KM;
    const KM_PER_DEG_LAT: f64 = 111.132;
    const COS_AR_LAT: f64 = 0.821_15; // cos(34.8°)

    let n = coords.len().min(vals.len());
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let (lat_i, lon_i) = coords[i];
        let mut w_sum = 0.0_f64;
        let mut v_sum = 0.0_f64;
        for j in 0..n {
            let (lat_j, lon_j) = coords[j];
            let dy_km = (lat_i - lat_j) * KM_PER_DEG_LAT;
            let dx_km = (lon_i - lon_j) * KM_PER_DEG_LAT * COS_AR_LAT;
            let d2 = dx_km * dx_km + dy_km * dy_km;
            if d2 > MAX_DIST_KM * MAX_DIST_KM {
                continue;
            }
            let w = (-d2 / TWO_SIGMA2).exp();
            let vj = if vals[j].is_finite() { vals[j].max(0.0) } else { 0.0 };
            w_sum += w;
            v_sum += w * vj;
        }
        out[i] = if w_sum > 0.0 { v_sum / w_sum } else { 0.0 };
    }
    out
}

/// Smooth continuous raw `Heeler Sig` tornado intensity score in `[0.0, 2.0]` (fed into `smooth_mesoscale_sig`):
/// combines Severe ML v5 `sig_tornado`, geometric-mean `STP × 0–1 km SRH` (55% HRRR / 45% multi-model `stp_live`),
/// low-level shear / LLJ moisture support, and 3 km REFS rotating updraft support without binary step cliffs
/// (such as the old hard `srh1 >= 260` jump that caused hatched zones to shift abruptly between hourly HRRR runs).
#[allow(clippy::too_many_arguments)]
fn compute_continuous_tornado_sig_raw(
    day: u8,
    t_raw: f64,
    sig_t_ml: f64,
    stp_live: f64,
    srh1: i32,
    coinc_shear01_kt: f64,
    eff_llj: f64,
    max_cape: f64,
    max_dew: f64,
    conv_f: f64,
    uh75: u8,
    uh150: u8,
    hlcy200: u8,
) -> f64 {
    if t_raw < 2.6 {
        return 0.0;
    }
    // Tier 2 (Heeler High Sig): reserved strictly for high-end violent EF3+ tornado environments
    if t_raw >= 18.0
        && max_cape >= 1000.0
        && ((sig_t_ml >= 5.5 && stp_live >= 2.5)
            || (uh150 >= 25 && hlcy200 >= 40)
            || (stp_live >= 4.0 && coinc_shear01_kt >= 32.0 && max_dew >= 65.0))
    {
        return 2.0;
    }

    let t_gate = ((t_raw - 2.6) / 1.4).clamp(0.0, 1.0);
    let conv_gate = ((conv_f - 0.15) / 0.35).clamp(0.0, 1.0);
    let dew_s = ((max_dew - 56.0) / 4.0).clamp(0.0, 1.0);
    let cape_s = ((max_cape - 220.0) / 280.0).clamp(0.0, 1.0);
    let stp_s = ((stp_live - 0.35) / 0.65).clamp(0.0, 1.35);
    let srh_s = if day == 1 && srh1 > 0 {
        ((srh1 as f64 - 140.0) / 120.0).clamp(0.0, 1.30)
    } else {
        0.0
    };
    let sh01_s = ((coinc_shear01_kt - 16.0) / 10.0).clamp(0.0, 1.25);
    let llj_s = ((eff_llj - 36.0) / 14.0).clamp(0.0, 1.20);

    // 1. Severe ML v5 `sig_tornado` probability ramp (boosted smoothly by CAPE or 3 km REFS UH75)
    let ml_boost = (0.25 * ((max_cape - 400.0) / 500.0).clamp(0.0, 1.0))
        .max(0.25 * (uh75 as f64 / 20.0).clamp(0.0, 1.0));
    let ml_sig = ((sig_t_ml - 1.4) / (1.8 - ml_boost * 2.0).max(0.9)).clamp(0.0, 1.25);

    // 2. Smooth combined Day 1 STP × 0-1 km SRH corridor (zero binary cliff at SRH=260!)
    //    Calibrated to hit ~1.0 at proven active supercell environments (blended stp_live ~0.95-1.0, SRH ~250-260,
    //    CAPE >= 500, Td >= 60°F) while tapering smoothly to 0 in stabilized zones (STP <= 0.35 or SRH <= 140).
    let stp_srh_sig = if day == 1 && stp_s > 0.0 && srh_s > 0.0 {
        (stp_s * srh_s).sqrt() * cape_s * dew_s * conv_gate * 1.05
    } else {
        0.0
    };

    // 3. Smooth multi-model STP × 0-1 km shear and LLJ × 0-1 km shear pathways (Days 1–2)
    let stp_sh_sig = if stp_s > 0.0 && sh01_s > 0.0 {
        (((stp_live - 0.70) / 0.80).clamp(0.0, 1.30) * sh01_s).sqrt() * cape_s * dew_s * conv_gate
    } else {
        0.0
    };
    let llj_sig = if llj_s > 0.0 && sh01_s > 0.0 {
        (llj_s * sh01_s).sqrt() * cape_s * dew_s * conv_gate
    } else {
        0.0
    };

    // 4. Smooth 3 km REFS rotating supercell corridor (modulated by warm-sector STP support)
    let refs_stp_mod = 0.55 + 0.45 * ((stp_live - 0.30) / 1.00).clamp(0.0, 1.0);
    let refs_sig = (uh75 as f64 / 25.0).clamp(0.0, 1.35)
        * ((hlcy200 as f64 - 15.0) / 25.0).clamp(0.0, 1.0)
        * cape_s
        * conv_gate
        * refs_stp_mod;

    let sig1 = ml_sig
        .max(stp_srh_sig)
        .max(stp_sh_sig)
        .max(llj_sig)
        .max(refs_sig)
        .clamp(0.0, 1.30);
    sig1 * t_gate
}

/// Mesoscale neighborhood smoother for `Heeler Sig` (0..2) with strict spatial-coherence gating:
/// requires at least one nearby hub within 125 km to also signal (`sig >= 0.5`) before emitting a
/// regional `Heeler Sig` zone (unless the local signal is an extreme `>= 1.5` High-Sig outlier),
/// eliminating isolated 1-city rural phantom dots like Helena-West Helena while preserving real corridors!
fn smooth_mesoscale_sig(coords: &[(f64, f64)], vals: &[f64]) -> Vec<f64> {
    const SIGMA_KM: f64 = 46.0;
    const MAX_DIST_KM: f64 = 125.0;
    const TWO_SIGMA2: f64 = 2.0 * SIGMA_KM * SIGMA_KM;
    const KM_PER_DEG_LAT: f64 = 111.132;
    const COS_AR_LAT: f64 = 0.821_15;

    let n = coords.len().min(vals.len());
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let (lat_i, lon_i) = coords[i];
        let mut w_sum = 0.0_f64;
        let mut v_sum = 0.0_f64;
        let mut nbr_sig_support = false;
        let self_v = if vals[i].is_finite() { vals[i].max(0.0) } else { 0.0 };
        for j in 0..n {
            let (lat_j, lon_j) = coords[j];
            let dy_km = (lat_i - lat_j) * KM_PER_DEG_LAT;
            let dx_km = (lon_i - lon_j) * KM_PER_DEG_LAT * COS_AR_LAT;
            let d2 = dx_km * dx_km + dy_km * dy_km;
            if d2 > MAX_DIST_KM * MAX_DIST_KM {
                continue;
            }
            let base_w = (-d2 / TWO_SIGMA2).exp();
            let w = if i == j { base_w * 0.75 } else { base_w };
            let vj = if vals[j].is_finite() { vals[j].max(0.0) } else { 0.0 };
            if i != j && vj >= 0.5 {
                nbr_sig_support = true;
            }
            w_sum += w;
            v_sum += w * vj;
        }
        let sm = if w_sum > 0.0 { v_sum / w_sum } else { 0.0 };
        out[i] = if nbr_sig_support || self_v >= 1.5 { sm } else { sm.min(0.40) };
    }
    out
}

async fn build_independent_day13_severe_points(
    state: &Arc<AppState>,
    day: u8,
    date_iso: &str,
    spc: &services::spc::SpcBundle,
    refs_snap: Option<&services::refs::Refs3kmSnapshot>,
    hrrr_snap: Option<&services::s3_nwp::HrrrS3Snapshot>,
    frz_ft_opt: Option<i32>,
    obs_srh_0_1km: Option<i32>,
) -> Option<(Vec<SeverePoint>, Vec<String>)> {
    let locs = domain_locations();
    let lats: String = locs
        .iter()
        .map(|l| format!("{:.2}", l.lat))
        .collect::<Vec<_>>()
        .join(",");
    let lons: String = locs
        .iter()
        .map(|l| format!("{:.2}", l.lon))
        .collect::<Vec<_>>()
        .join(",");

    let (euro_opt, gfs_opt, gem_opt) = tokio::join!(
        fetch_open_meteo_9d_severe(state, "ecmwf", "severe_ext_ecmwf:v4", &lats, &lons),
        fetch_open_meteo_9d_severe(state, "gfs", "severe_ext_gfs:v4", &lats, &lons),
        fetch_open_meteo_9d_severe(state, "gem", "severe_ext_gem:v4", &lats, &lons),
    );

    let euro_arr = euro_opt.as_ref().and_then(|v| v.as_array()).filter(|a| a.len() >= locs.len());
    let gfs_arr = gfs_opt.as_ref().and_then(|v| v.as_array()).filter(|a| a.len() >= locs.len());
    let gem_arr = gem_opt.as_ref().and_then(|v| v.as_array()).filter(|a| a.len() >= locs.len());

    let mut used = Vec::new();
    if euro_arr.is_some() { used.push("ECMWF IFS (Euro)".to_string()); }
    if gfs_arr.is_some() { used.push("NOAA GFS".to_string()); }
    if gem_arr.is_some() { used.push("Canadian GEM".to_string()); }
    if used.is_empty() {
        return None;
    }

    let fallback_hr_start = ((day as usize).saturating_sub(1)) * 24;
    let frz_ft = frz_ft_opt.unwrap_or(12_000) as f64;
    let ecmwf_ua_snap = services::s3_nwp::get_cached_ecmwf_s3(&state.cache);

    // Raw pre-smoothing per-city severe state so we can apply standard 25-mile (38 km)
    // Gaussian mesoscale neighborhood smoothing BEFORE quantization — eliminating 4-mile cliffs
    // (Fort Smith vs Van Buren), single-town islands (Russellville), and cutout holes (Monticello/Stuttgart)!
    struct RawSeverePoint {
        loc: config::LocationSpec,
        spc_cat: String,
        max_cape: f64,
        max_gust: f64,
        best_ct_hr: Option<usize>,
        ens_hourly_scores: [f64; 24],
        start_ct_hr: usize,
        t_raw: f64,
        w_raw: f64,
        h_raw: f64,
        t_sig_raw: f64,
        w_sig_raw: f64,
        h_sig_raw: f64,
        thunder_raw: f64,
    }

    let mut raw_pts: Vec<RawSeverePoint> = Vec::with_capacity(locs.len());
    for (loc_idx, loc) in locs.iter().enumerate() {
        let spc_pt = services::spc::evaluate_point(spc, loc.lat, loc.lon);

        let eval_at = |arr: Option<&Vec<Value>>| -> Option<ModelDayPointEval> {
            let h = arr?.get(loc_idx)?.get("hourly")?.as_object()?;
            let (hr_s, hr_e, s_ct) = find_convective_day_window(h, date_iso, fallback_hr_start);
            let ev_main = evaluate_model_day_point(h, hr_s, hr_e, s_ct);
            // P0-1 Nocturnal 06Z–12Z (Midnight–6 AM CT) Day-1 protection:
            // When SPC rolls Day 1 at 06Z to `date_iso 12Z–12Z`, `hr_s` starts at 06:00/07:00 CT,
            // which would otherwise skip active Midnight–6 AM CT squall lines happening RIGHT NOW!
            if day == 1 {
                let now_u = Utc::now();
                let ct_off = services::solar::us_central_offset_hours_utc(now_u);
                let now_ct = now_u + chrono::Duration::hours(ct_off as i64);
                let now_marker = now_ct.format("%Y-%m-%dT%H:00").to_string();
                let now_ct_hr = chrono::Timelike::hour(&now_ct) as usize;
                if let Some(times) = h.get("time").and_then(|v| v.as_array()) {
                    if let Some(pos_now) = times.iter().position(|v| v.as_str() == Some(now_marker.as_str())) {
                        if pos_now < hr_s && hr_s - pos_now <= 8 {
                            let ev_noc = evaluate_model_day_point(
                                h,
                                pos_now,
                                (pos_now + 24).min(hr_e).min(times.len()),
                                now_ct_hr,
                            );
                            return match (ev_main, ev_noc) {
                                (Some(m), Some(n)) if n.score > m.score + 0.5 => Some(n),
                                (Some(m), _) => Some(m),
                                (None, n) => n,
                            };
                        }
                    }
                }
            }
            ev_main
        };
        let ev_euro = eval_at(euro_arr);
        let ev_gfs = eval_at(gfs_arr);
        let ev_gem = eval_at(gem_arr);
        let (score, max_cape, max_shear, max_dew, max_gust, sum_precip, best_ct_hr) =
            blend_three_center_scores(ev_euro, ev_gfs, ev_gem);
        let (ens_hourly_scores, start_ct_hr) = blend_three_center_hourly_curve(ev_euro, ev_gfs, ev_gem);

        let (uh25, uh75, uh150, maxref50, hlcy200) = refs_snap
            .and_then(|s| s.city_severe_for_date(&loc.id, date_iso, day))
            .map(|c| (c.uh25, c.uh75, c.uh150, c.maxref50, c.hlcy200))
            .unwrap_or((0, 0, 0, 0, 0));
        let refs_ltng = if day == 1 {
            refs_snap
                .and_then(|s| s.cities.get(&loc.id))
                .map(|c| c.ltng_d1)
                .unwrap_or(0)
        } else {
            0
        };
        let ecmwf_day = ecmwf_ua_snap
            .as_ref()
            .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, date_iso));
        let lr75 = ecmwf_day
            .map(|d| d.lapse_700_500_c_km)
            .or_else(|| ecmwf_ua_snap.as_ref().map(|s| s.ar_summary.lapse_700_500_max_c_km))
            .unwrap_or(6.2);
        let ecmwf_llj = ecmwf_day.map(|d| d.llj_850_kt as f64).unwrap_or(0.0);
        let ecmwf_lllr = ecmwf_day
            .and_then(|d| d.lapse_0_3km_c_km)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(5.4);
        let ecmwf_shear03_kt = ecmwf_day
            .and_then(|d| d.shear_0_3km_kt)
            .filter(|&v| v > 0)
            .map(|v| v as f64);
        let ecmwf_omega_700 = ecmwf_day.and_then(|d| d.omega_700_pa_s).filter(|v| v.is_finite());
        let hrrr_city = if day == 1 {
            hrrr_snap.and_then(|h| h.cities.get(&loc.id))
        } else {
            None
        };
        let hrrr_shear03_kt = hrrr_city.map(|c| c.shear_0_3km_kt as f64).filter(|&v| v > 1.0);
        let hrrr_sherbs3 = hrrr_city.map(|c| c.sherbs3).filter(|v| v.is_finite() && *v > 0.0);
        // Exact SHERBS3 (Sherburn & Parker 2014, WAF) using true 700 hPa - 10 m 0-3 km bulk vector shear:
        // Day 1 prefers 3 km HRRR direct SHERBS3 / 0-3 km shear; Days 2-5 use ECMWF IFS exact u700/v700 - 10u/10v.
        // Only falls back to 0.68 * S06 if BOTH S3 upper-air workers are unavailable!
        let exact_shear03_kt = hrrr_shear03_kt.or(ecmwf_shear03_kt);
        let shear03_ms = exact_shear03_kt.unwrap_or(max_shear * 0.68) * 0.514444;
        let calc_sherbs3 = ((shear03_ms / 27.0) * (ecmwf_lllr / 5.2) * (lr75 / 5.6)).max(0.0);
        let hrrr_full_day = hrrr_snap.map(|h| h.max_forecast_hour >= 24).unwrap_or(false);
        let sherbs3 = match hrrr_city {
            Some(c) if hrrr_full_day && c.sherbs3.is_finite() => c.sherbs3,
            _ => match hrrr_sherbs3 {
                Some(hs) => hs.max(calc_sherbs3),
                None => calc_sherbs3,
            },
        };

        // Strictly LOCAL + COINCIDENT 0-1 km SRH:
        // When 3 km HRRR covers a city, require genuine coincident warm-sector instability (`stp >= 0.25`
        // or `mlcape >= 200`) so marginal/cold-side SRH NEVER blankets stable areas in false 5% tornado zones!
        // Only fall back to regional obs_srh_0_1km if HRRR snapshot itself is unavailable.
        let local_srh01 = if day == 1 {
            match hrrr_city {
                Some(c) if c.srh_0_1km > 0 && (c.stp >= 0.25 || c.mlcape_jkg >= 200) => Some(c.srh_0_1km),
                Some(_) => None,
                None if hrrr_snap.is_none() => obs_srh_0_1km,
                None => None,
            }
        } else {
            None
        };
        // Per-city 0°C freezing level estimate from ECMWF 850 hPa temp & 700-500 lapse rate when available (fixes scalar statewide mean!)
        let city_frz_ft = ecmwf_day
            .map(|d| {
                let t850 = d.t850_c;
                let lr = d.lapse_700_500_c_km.clamp(4.5, 9.5);
                let t700 = t850 - lr * 1.55;
                if t850 <= 0.0 {
                    (4_800.0 + t850 * 450.0).clamp(500.0, 5_000.0)
                } else if t700 <= 0.0 {
                    let frac = (t850 / (t850 - t700).max(0.5)).clamp(0.0, 1.0);
                    (4_900.0 + frac * 5_000.0).clamp(4_900.0, 10_200.0)
                } else {
                    (9_900.0 + t700 * (3280.84 / lr)).clamp(9_900.0, 17_500.0)
                }
            })
            .unwrap_or(frz_ft);
        // Sherburn et al. (2016, WAF) MOSH-inspired ascent/forcing gate to suppress unforced HSLC false alarms:
        let hslc_forcing_ok = ecmwf_omega_700.map(|w| w <= -0.15).unwrap_or(false)
            || sum_precip >= 0.08
            || local_srh01.unwrap_or(0) >= 150
            || ecmwf_llj >= 35.0;
        let (phys_t, _phys_ti, phys_tsig, phys_w, _phys_wi, phys_wsig, phys_h, _phys_hi, phys_hsig) =
            score_independent_day13_hazards(
                day, score, max_cape, max_shear, max_dew, max_gust, sum_precip, city_frz_ft, uh25, uh75, maxref50, hlcy200, local_srh01,
            );
        let mut t_raw = phys_t as f64;
        let mut w_raw = phys_w as f64;
        let mut h_raw = phys_h as f64;
        let mut t_sig_raw = phys_tsig as f64;
        let mut w_sig_raw = phys_wsig as f64;
        let mut h_sig_raw = phys_hsig as f64;

        // Apply holdout-gated Arkansas Severe Storm Probability ML v4 (LightGBM trained on 2022–2025 SPC WCM + MRMS radar targets)
        // fused with smooth, continuous 3 km REFS, SHERBS3, & upper-air EML diagnostics (zero binary step-cliffs!)
        if let Some(sev_ml) = services::severe_ml::global().filter(|m| m.is_active()) {
            let entries: Vec<(f64, ModelDayPointEval)> = [
                ev_euro.map(|m| (0.45, m)),
                ev_gfs.map(|m| (0.35, m)),
                ev_gem.map(|m| (0.20, m)),
            ]
            .into_iter()
            .flatten()
            .collect();
            if !entries.is_empty() {
                let w_sum: f64 = entries.iter().map(|(w, _)| *w).sum();
                let wavg = |f: fn(&ModelDayPointEval) -> f64| -> f64 {
                    entries.iter().map(|(w, m)| w * f(m)).sum::<f64>() / w_sum
                };
                // Average CIN strictly across models providing non-null CIN (never dilute with 0.0 from Euro/GEM!)
                let cin_entries: Vec<(f64, f64)> = entries
                    .iter()
                    .filter(|(_, m)| m.has_cin)
                    .map(|(w, m)| (*w, m.coinc_cin))
                    .collect();
                let coinc_cin_avg = if cin_entries.is_empty() {
                    hrrr_city.map(|c| (c.mlcin_jkg as f64).min(0.0)).unwrap_or(-55.0)
                } else {
                    let cw: f64 = cin_entries.iter().map(|(w, _)| *w).sum();
                    cin_entries.iter().map(|(w, c)| w * c).sum::<f64>() / cw
                };
                let coinc_pcp_pairs: Vec<(f64, f64)> = entries.iter().map(|(w, m)| (*w, m.coinc_precip)).collect();
                let coinc_pcp_robust = robust_precip_wavg(&coinc_pcp_pairs, 0.25);
                let doy = chrono::NaiveDate::parse_from_str(date_iso, "%Y-%m-%d")
                    .map(|d| chrono::Datelike::ordinal(&d))
                    .unwrap_or(180);
                // Blend Day-1 3 km HRRR CAM storm-core peaks (50% weight when stronger) so 3 km HRRR-trained
                // LightGBM trees receive CAM-scale CAPE, shear, and gusts instead of smoothed 25 km averages!
                let (ml_coinc_cape, ml_max_cape, ml_coinc_sh06, ml_max_sh06, ml_sh01, ml_coinc_gust, ml_max_gust) =
                    if let Some(hc) = hrrr_city {
                        let hc_cape = hc.mlcape_jkg.max(0) as f64;
                        let hc_sh06 = hc.shear_0_6km_kt.max(0) as f64;
                        let hc_sh01 = hc.shear_0_1km_kt.max(0) as f64;
                        let hc_gust = hc.gust_mph.max(0) as f64;
                        let g_max_cape = wavg(|m| m.max_cape_24h);
                        let g_max_sh06 = wavg(|m| m.max_shear_24h);
                        let g_sh01 = wavg(|m| m.coinc_shear01);
                        let g_max_gust = wavg(|m| m.max_gust_24h);
                        (
                            max_cape.max(0.5 * max_cape + 0.5 * hc_cape),
                            g_max_cape.max(0.5 * g_max_cape + 0.5 * hc_cape),
                            max_shear.max(0.5 * max_shear + 0.5 * hc_sh06),
                            g_max_sh06.max(0.5 * g_max_sh06 + 0.5 * hc_sh06),
                            g_sh01.max(0.5 * g_sh01 + 0.5 * hc_sh01),
                            max_gust.max(0.5 * max_gust + 0.5 * hc_gust),
                            g_max_gust.max(0.5 * g_max_gust + 0.5 * hc_gust),
                        )
                    } else {
                        (
                            max_cape,
                            wavg(|m| m.max_cape_24h),
                            max_shear,
                            wavg(|m| m.max_shear_24h),
                            wavg(|m| m.coinc_shear01),
                            max_gust,
                            wavg(|m| m.max_gust_24h),
                        )
                    };
                let ml_inp = services::severe_ml::SevereMlInput {
                    physics_score: wavg(|m| m.ml_raw_score).max(score),
                    coinc_cape: ml_coinc_cape,
                    max_cape: ml_max_cape,
                    coinc_cin: coinc_cin_avg,
                    coinc_shear06_kt: ml_coinc_sh06,
                    max_shear06_kt: ml_max_sh06,
                    coinc_llj850_kt: wavg(|m| m.coinc_llj850).max(0.5 * wavg(|m| m.coinc_llj850) + 0.5 * ecmwf_llj),
                    coinc_shear01_kt: ml_sh01,
                    coinc_veer_srh_proxy: wavg(|m| m.coinc_veer_srh),
                    coinc_dew_f: max_dew,
                    max_dew_f: wavg(|m| m.max_dew_24h),
                    coinc_gust_mph: ml_coinc_gust,
                    max_gust_mph: ml_max_gust,
                    coinc_precip_in: coinc_pcp_robust,
                    sum_precip_in: sum_precip,
                    min_frz_ft: city_frz_ft,
                    peak_ct_hour: best_ct_hr.unwrap_or_else(|| {
                        entries
                            .iter()
                            .fold(None::<&ModelDayPointEval>, |best, (_, m)| match best {
                                None => Some(m),
                                Some(b) if m.score > b.score => Some(m),
                                _ => best,
                            })
                            .map(|m| (m.start_ct_hr + m.proxy_best_hr) % 24)
                            .unwrap_or(18)
                    }),
                    day_of_year: doy,
                    lat: loc.lat,
                    lon: loc.lon,
                    tapered_precip_in: None,
                };
                let pred = sev_ml.predict(&ml_inp);
                let cin_f = if ml_inp.coinc_cin <= -200.0 {
                    0.0
                } else if ml_inp.coinc_cin >= -50.0 {
                    1.0
                } else {
                    (200.0 + ml_inp.coinc_cin) / 150.0
                };
                let eff_llj = ml_inp.coinc_llj850_kt.max(ecmwf_llj);
                let stp_calc = ((max_cape / 1500.0)
                    * (max_shear.min(60.0) / 38.0)
                    * (ml_inp.coinc_shear01_kt.min(45.0) / 20.0)
                    * cin_f)
                    .max(0.0);
                // Blend direct 3 km HRRR STP on Day 1 ONLY when HRRR actually sees nonzero storm STP (avoiding
                // 18h HRRR cycles that end at 5 PM cutting evening warm-sector `stp_live` in half with 0.55 * 0.0!)
                let stp_live = hrrr_city
                    .map(|c| c.stp)
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .map(|hs| 0.55 * hs + 0.45 * stp_calc)
                    .unwrap_or(stp_calc);
                // Enforce strict probability coherence: P(sig hazard) <= 0.75 * P(any hazard)!
                let sig_t_ml = pred
                    .sig_tornado_pct
                    .unwrap_or(0.0)
                    .min(pred.tornado_pct.unwrap_or(100.0) * 0.75);
                let sig_w_ml = pred
                    .sig_wind_pct
                    .unwrap_or(0.0)
                    .min(pred.wind_pct.unwrap_or(100.0) * 0.75);
                let sig_h_ml = pred
                    .sig_hail_pct
                    .unwrap_or(0.0)
                    .min(pred.hail_pct.unwrap_or(100.0) * 0.75);
                // Smooth convective activity factor (replaces binary cliffs on CAPE, Td, precip!)
                let pcp_f = (sum_precip / 0.06).clamp(0.0, 1.0);
                let cape_c = ((max_cape - 120.0) / 280.0).clamp(0.0, 1.0);
                let hslc_c = ((max_dew - 55.0) / 4.0).clamp(0.0, 1.0)
                    * ((max_shear - 36.0) / 12.0).clamp(0.0, 1.0);
                let conv_f = cape_c.max(hslc_c) * pcp_f;
                let conv_active = conv_f >= 0.45;

                if day == 3 {
                    if let Some(c_ml) = pred.combined_pct {
                        t_raw = 0.0;
                        h_raw = 0.0;
                        w_raw = c_ml;
                        w_sig_raw = if w_raw >= 27.5
                            && (sig_t_ml >= 5.5 || sig_w_ml >= 16.0 || (stp_live >= 3.0 && max_dew >= 64.0))
                        {
                            2.0
                        } else if w_raw >= 12.5
                            && (sig_t_ml >= 2.4
                                || sig_w_ml >= 7.0
                                || (conv_active && max_cape >= 1500.0 && max_shear >= 45.0 && max_dew >= 62.0))
                        {
                            1.0
                        } else {
                            0.0
                        };
                        t_sig_raw = 0.0;
                        h_sig_raw = 0.0;
                    }
                } else {
                    if let Some(t_ml) = pred.tornado_pct {
                        let mut tv = t_ml;
                        // Season-aware dewpoint ramp (cool season Nov–Mar: 50°F floor so 55–57°F Dec/Jan AR supercells
                        // aren't suppressed; warm season Apr–Oct: 54°F floor) + smooth HSLC, mesocyclone & 3 km REFS blend!
                        let is_cool_season = !(95..=295).contains(&doy);
                        let dew_floor = if is_cool_season { 50.0 } else { 54.0 };
                        let dew_t = ((max_dew - dew_floor) / 7.0).clamp(0.0, 1.0);
                        let cape_t = ((max_cape - 80.0) / 320.0).clamp(0.0, 1.0);
                        let forcing_t = if hslc_forcing_ok { 1.0 } else { 0.55 };
                        // Coincident 3 km HRRR STP support (when full-day 24–36h HRRR covers SPC Day 1 12Z–12Z):
                        // Uses smooth regional STP (not single-3km-pixel reflectivity, since a discrete supercell
                        // 10 miles away from an airport pixel still puts that city inside a 25-mile tornado corridor!).
                        // Prevents marginal/capped zones (STP < 0.5) from firing false 5% contours while preserving
                        // full 5% + Sig in STP 0.9–1.5 corridors and full 10–30% in major STP 2.0–4.0+ outbreaks!
                        let hrrr_stp_f = if day == 1 && hrrr_city.is_some() && hrrr_full_day {
                            ((stp_live - 0.25) / 1.35).clamp(0.0, 1.0)
                        } else if day == 1 && hrrr_city.is_some() {
                            ((stp_live - 0.15) / 1.15).clamp(0.35, 1.0)
                        } else {
                            1.0
                        };
                        let srh_tor = if day == 1 {
                            ((local_srh01.unwrap_or(0) as f64 - 140.0) / 160.0).clamp(0.0, 1.0)
                                * 9.5 * dew_t * cape_t * pcp_f * hrrr_stp_f
                        } else {
                            0.0
                        };
                        let sherbs_tor = ((sherbs3 - 0.85) / 0.45).clamp(0.0, 1.0)
                            * 7.5 * dew_t * cape_t * pcp_f * forcing_t
                            * (0.35 + 0.65 * hrrr_stp_f);
                        let meso_tor = ((pred.mesocyclone_pct.unwrap_or(0.0) - 8.0) / 16.0).clamp(0.0, 1.0)
                            * 5.0 * dew_t * cape_t * pcp_f;
                        // Smooth warm-sector synoptic low-level + deep shear + helicity support (captures real
                        // ArkLaTex/Mid-South warm-sector supercell/QLCS corridors without cold-side rain bias!)
                        let hlcy_f = ((hlcy200 as f64 - 15.0) / 45.0).clamp(0.0, 1.0);
                        let llj_f = ((eff_llj - 24.0) / 24.0).clamp(0.0, 1.0);
                        let rot_env_f = (0.55 * hlcy_f + 0.45 * llj_f).max(llj_f);
                        let warm_sector_tor = ((ml_inp.coinc_shear01_kt - 16.0) / 18.0).clamp(0.0, 1.0)
                            * ((max_shear - 30.0) / 26.0).clamp(0.0, 1.0)
                            * rot_env_f
                            * ((max_dew - (dew_floor + 1.0)) / 6.0).clamp(0.0, 1.0)
                            * ((max_cape - 220.0) / 450.0).clamp(0.0, 1.0)
                            * pcp_f * forcing_t * 7.5;
                        let env_tor = srh_tor.max(sherbs_tor).max(meso_tor).max(warm_sector_tor);
                        if env_tor > tv {
                            tv = 0.45 * tv + 0.55 * env_tor;
                        }
                        // Gallo et al. (2018, WAF) STP-calibrated 3 km ensemble UH75 -> Tornado probability:
                        // Moderate UH75 (~20-30%) in marginal STP (~0.5) calibrates to 5% Slight Risk rather than
                        // false 10% Enhanced, while strong STP (1.5-3.0+) scales cleanly up to 15-30% outbreaks!
                        let stp_refs_f = 0.45 + 0.55 * ((stp_live - 0.35) / 1.40).clamp(0.0, 1.0);
                        let refs_tor = (uh75 as f64 * 0.50).max(uh25 as f64 * 0.13).min(24.0)
                            * hlcy_f * dew_t * cape_t * pcp_f * stp_refs_f;
                        if refs_tor > tv {
                            let cap_t = if max_cape >= 1000.0 { 30.0 } else { 12.0 };
                            tv = (0.50 * tv + 0.50 * refs_tor).min(cap_t);
                        }
                        t_raw = tv;
                        let srh1 = local_srh01.unwrap_or(0);
                        t_sig_raw = compute_continuous_tornado_sig_raw(
                            day,
                            t_raw,
                            sig_t_ml,
                            stp_live,
                            srh1,
                            ml_inp.coinc_shear01_kt,
                            eff_llj,
                            max_cape,
                            max_dew,
                            conv_f,
                            uh75,
                            uh150,
                            hlcy200,
                        );
                    }
                    if let Some(w_ml) = pred.wind_pct {
                        let mut wv = w_ml;
                        // Smooth continuous REFS intense-core & squall-line momentum transfer wind curve
                        // (eliminates binary maxref50>=50 -> flat 25% wall and 28% -> 0% Monticello/Stuttgart holes!)
                        let instab_w = ((max_cape - 120.0) / 880.0).clamp(0.15, 1.0);
                        let shear_w = ((max_shear - 22.0) / 36.0).clamp(0.35, 1.0);
                        // Prevent zero-CAPE, light-wind stratiform showers (e.g. CAPE=0, gust=10 mph) from printing bogus 5% severe wind dots
                        let wind_env_gate = if max_cape >= 100.0 || max_gust >= 40.0 {
                            1.0
                        } else {
                            (max_cape / 100.0)
                                .max((max_gust - 25.0) / 15.0)
                                .clamp(0.0, 1.0)
                        };
                        let refs_wind = ((maxref50 as f64 - 12.0).max(0.0) * 0.34).min(28.0)
                            * (0.55 + 0.45 * instab_w) * shear_w * pcp_f * wind_env_gate;
                        let sq_wind = ((eff_llj - 28.0) / 26.0).clamp(0.0, 1.0)
                            * shear_w * ((max_cape - 150.0) / 750.0).clamp(0.25, 1.0) * pcp_f * 13.0;
                        let w_env = refs_wind.max(sq_wind);
                        if w_env > wv {
                            wv = 0.45 * wv + 0.55 * w_env;
                        }
                        w_raw = wv;
                        w_sig_raw = if w_raw < 3.5 {
                            0.0
                        } else if w_raw >= 24.0
                            && (sig_w_ml >= 16.0 || (conv_active && max_gust >= 72.0 && max_shear >= 55.0))
                        {
                            2.0
                        } else if sig_w_ml >= 6.5
                            || (conv_active && max_gust >= 58.0)
                            || (conv_active && max_shear >= 48.0 && max_cape >= 1000.0 && maxref50 >= 30)
                        {
                            1.0
                        } else {
                            0.0
                        };
                    }
                    if let Some(h_ml) = pred.hail_pct {
                        let mut hv = h_ml;
                        // Smooth continuous REFS updraft + CAPE + EML lapse rate + freezing height hail curve
                        // (eliminates 4-mile CAPE>=500 -> 0%/15% Fort Smith vs Van Buren cliff!)
                        let cape_h = ((max_cape - 220.0) / 880.0).clamp(0.0, 1.0);
                        let frz_h = ((14_500.0 - city_frz_ft) / 4_500.0).clamp(0.35, 1.25);
                        let lr_h = ((lr75 - 5.8) / 1.8).clamp(0.45, 1.25);
                        let refs_hail_core = ((uh25 as f64 / 45.0).clamp(0.0, 1.25)
                            * (maxref50 as f64 / 50.0).clamp(0.0, 1.25))
                        .sqrt();
                        let refs_hail = (18.0 * refs_hail_core * cape_h * frz_h * lr_h * pcp_f).min(25.0);
                        let syn_hail = (12.5 * cape_h * lr_h * frz_h
                            * ((max_shear - 25.0) / 30.0).clamp(0.0, 1.0) * pcp_f)
                        .min(15.0);
                        let h_env = refs_hail.max(syn_hail);
                        if h_env > hv {
                            hv = 0.45 * hv + 0.55 * h_env;
                        }
                        h_raw = hv;
                        h_sig_raw = if h_raw < 3.5 {
                            0.0
                        } else if h_raw >= 24.0
                            && (sig_h_ml >= 6.5
                                || (conv_active
                                    && max_cape >= 2400.0
                                    && max_shear >= 42.0
                                    && city_frz_ft <= 11800.0
                                    && (lr75 >= 7.4 || uh150 >= 15)))
                        {
                            2.0
                        } else if sig_h_ml >= 2.5
                            || (conv_active
                                && max_cape >= 1400.0
                                && max_shear >= 35.0
                                && city_frz_ft <= 12500.0
                                && (lr75 >= 6.8 || max_cape >= 2000.0))
                            || (uh75 >= 15 && max_cape >= 1000.0 && city_frz_ft <= 12000.0)
                        {
                            1.0
                        } else {
                            0.0
                        };
                    }
                }
            }
        }

        let hrrr_mlcape = hrrr_city
            .map(|c| c.mlcape_jkg as f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        let thunder_raw = compute_independent_thunder_raw(
            max_cape.max(hrrr_mlcape),
            sum_precip,
            refs_ltng,
            maxref50,
            day,
        );

        raw_pts.push(RawSeverePoint {
            loc: loc.clone(),
            spc_cat: spc_pt.category,
            max_cape,
            max_gust,
            best_ct_hr,
            ens_hourly_scores,
            start_ct_hr,
            t_raw,
            w_raw,
            h_raw,
            t_sig_raw,
            w_sig_raw,
            h_sig_raw,
            thunder_raw,
        });
    }

    // Pass 2: Standard 25-mile (38 km) Gaussian mesoscale neighborhood smoothing on raw continuous probabilities
    // & sig indicators BEFORE quantization (Brooks et al. 1998 / Sobash et al. 2011 SPC neighborhood definition).
    let raw_coords: Vec<(f64, f64)> = raw_pts.iter().map(|r| (r.loc.lat, r.loc.lon)).collect();
    let t_sm = smooth_mesoscale_25mi(&raw_coords, &raw_pts.iter().map(|r| r.t_raw).collect::<Vec<_>>());
    let w_sm = smooth_mesoscale_25mi(&raw_coords, &raw_pts.iter().map(|r| r.w_raw).collect::<Vec<_>>());
    let h_sm = smooth_mesoscale_25mi(&raw_coords, &raw_pts.iter().map(|r| r.h_raw).collect::<Vec<_>>());
    let th_sm = smooth_mesoscale_25mi(&raw_coords, &raw_pts.iter().map(|r| r.thunder_raw).collect::<Vec<_>>());
    let ts_sm = smooth_mesoscale_sig(&raw_coords, &raw_pts.iter().map(|r| r.t_sig_raw).collect::<Vec<_>>());
    let ws_sm = smooth_mesoscale_sig(&raw_coords, &raw_pts.iter().map(|r| r.w_sig_raw).collect::<Vec<_>>());
    let hs_sm = smooth_mesoscale_sig(&raw_coords, &raw_pts.iter().map(|r| r.h_sig_raw).collect::<Vec<_>>());

    // Spatio-temporal 3-center arrival timing: eliminates winner-take-all Euro/GFS model flips (e.g., Beebe 10 PM vs
    // Searcy 3 AM) and already-passed afternoon shower windows on Day 1 while preserving West->East storm motion!
    let day1_min_rel_hr: Option<usize> = if day == 1 {
        let now_utc = Utc::now();
        let ct_off = services::solar::us_central_offset_hours_utc(now_utc);
        let now_ct = (now_utc + chrono::Duration::hours(ct_off as i64)).naive_utc();
        let ref_start_ct = raw_pts.first().map(|r| r.start_ct_hr).unwrap_or(6) as u32;
        chrono::NaiveDate::parse_from_str(date_iso, "%Y-%m-%d")
            .ok()
            .and_then(|d| d.and_hms_opt(ref_start_ct, 0, 0))
            .and_then(|win_start| {
                let elapsed_hrs = (now_ct - win_start).num_hours();
                if (1..=23).contains(&elapsed_hrs) {
                    Some((elapsed_hrs as usize).saturating_sub(1))
                } else {
                    None
                }
            })
    } else {
        None
    };
    let raw_curves: Vec<[f64; 24]> = raw_pts.iter().map(|r| r.ens_hourly_scores).collect();
    let raw_starts: Vec<usize> = raw_pts.iter().map(|r| r.start_ct_hr).collect();
    let smooth_ct_wins = smooth_mesoscale_arrival_windows(&raw_coords, &raw_curves, &raw_starts, day1_min_rel_hr);

    let mut out = Vec::with_capacity(raw_pts.len());
    for (i, rp) in raw_pts.into_iter().enumerate() {
        let (torn_p, torn_sig, torn_i, wind_p, wind_sig, wind_i, hail_p, hail_sig, hail_i) = if day == 3 {
            let wp = services::ensemble::quantize_5pct(w_sm[i]);
            let ws = if wp < 15 {
                0
            } else if ws_sm[i] >= 1.45 && wp >= 30 {
                2
            } else if ws_sm[i] >= 0.55 {
                1
            } else {
                0
            };
            let wi = services::ensemble::severe_risk_level_5(wp, ws, false);
            (0, 0, 0, wp, ws, wi, 0, 0, 0)
        } else {
            let tp = services::ensemble::quantize_tornado_pct(t_sm[i]);
            let ts = if tp < 5 {
                0
            } else if ts_sm[i] >= 1.45 && tp >= 20 {
                2
            } else if ts_sm[i] >= 0.55 {
                1
            } else {
                0
            };
            let ti = services::ensemble::severe_risk_level_5(tp, ts, true);

            let wp = services::ensemble::quantize_5pct(w_sm[i]);
            let ws = if wp < 5 {
                0
            } else if ws_sm[i] >= 1.45 && wp >= 25 {
                2
            } else if ws_sm[i] >= 0.55 {
                1
            } else {
                0
            };
            let wi = services::ensemble::severe_risk_level_5(wp, ws, false);

            let hp = services::ensemble::quantize_5pct(h_sm[i]).min(60);
            let hs = if hp < 5 {
                0
            } else if hs_sm[i] >= 1.45 && hp >= 25 {
                2
            } else if hs_sm[i] >= 0.55 {
                1
            } else {
                0
            };
            let hi = services::ensemble::severe_risk_level_5(hp, hs, false);
            (tp, ts, ti, wp, ws, wi, hp, hs, hi)
        };

        let max_sev_i = torn_i.max(wind_i).max(hail_i);
        let mut thunder_p = services::ensemble::quantize_thunder_pct(th_sm[i]);
        if max_sev_i >= 2 {
            thunder_p = thunder_p.max(60);
        } else if max_sev_i >= 1 {
            thunder_p = thunder_p.max(35);
        }
        let thunder_tier = services::ensemble::thunder_tier_label(thunder_p).to_string();

        // Note: Ephemeral 2-min ProbSevere v3, 10-min MRMS 1 km MESH/AzShear, and 5-min GOES-19
        // rapid cooling/GLM fusion is applied dynamically at request time via `apply_live_day1_storm_overlay`
        // so live storm tracks are NEVER frozen for 1–3 hours in the severe cache!
        let has_signal = torn_p >= 2 || wind_p >= 5 || hail_p >= 5 || thunder_p >= 15;
        let cur_ct_hr_d1 = if day == 1 {
            let nu = Utc::now();
            let off = services::solar::us_central_offset_hours_utc(nu);
            Some(chrono::Timelike::hour(&(nu + chrono::Duration::hours(off as i64))) as usize)
        } else {
            None
        };
        let format_t10_safe = |ons_h: usize| -> String {
            if let Some(cur_h) = cur_ct_hr_d1 {
                if ons_h == cur_h {
                    return "Now".to_string();
                }
                let prev_h = (ons_h + 23) % 24;
                if prev_h == cur_h {
                    return format_ct_hour_single(cur_h);
                }
            }
            format_ct_hour_single((ons_h + 23) % 24)
        };
        let (arrival_time, arr_t10, arr_t50, arr_t90, end_time) = if has_signal {
            if let Some((pk_ct, ons_ct, end_ct)) = smooth_ct_wins[i] {
                (
                    Some(format_ct_hour_single(ons_ct)),
                    Some(format_t10_safe(ons_ct)),
                    Some(format_ct_hour_single(ons_ct)),
                    Some(format_ct_hour_single(pk_ct)),
                    Some(format_ct_hour_single(end_ct)),
                )
            } else if let Some(ct_hr) = rp.best_ct_hr {
                let ons = if let Some(cur_h) = cur_ct_hr_d1 {
                    if ct_hr >= cur_h && ct_hr < cur_h + 2 {
                        cur_h
                    } else {
                        (ct_hr + 22) % 24
                    }
                } else {
                    (ct_hr + 22) % 24
                };
                (
                    Some(format_ct_hour_single(ons)),
                    Some(format_t10_safe(ons)),
                    Some(format_ct_hour_single(ons)),
                    Some(format_ct_hour_single(ct_hr)),
                    Some(format_ct_hour_single((ct_hr + 2) % 24)),
                )
            } else {
                (None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None)
        };

        out.push(SeverePoint {
            id: rp.loc.id,
            name: rp.loc.name,
            state: rp.loc.state,
            lat: rp.loc.lat,
            lon: rp.loc.lon,
            in_arkansas: rp.loc.in_arkansas,
            tornado_prob_pct: torn_p,
            tornado_intensity: torn_i,
            tornado_sig: torn_sig,
            wind_prob_pct: wind_p,
            wind_intensity: wind_i,
            wind_sig: wind_sig,
            hail_prob_pct: hail_p,
            hail_intensity: hail_i,
            hail_sig: hail_sig,
            thunder_prob_pct: thunder_p,
            thunder_tier,
            arrival_time,
            arrival_t10: arr_t10,
            arrival_t50: arr_t50,
            arrival_t90: arr_t90,
            end_time,
            spc_category: rp.spc_cat,
            peak_cape_jkg: rp.max_cape.round() as i32,
            peak_gust_mph: rp.max_gust.round() as i32,
            refs_uh25_pct: None,
            refs_uh75_pct: None,
            refs_uh150_pct: None,
            refs_maxref50_pct: None,
            refs_cape1000_pct: None,
            refs_hlcy200_pct: None,
        });
    }

    let points_out = out;
    // Note: Day 1 live ProbSevere/MRMS/GOES overlay is applied dynamically on serve in severe_handler!
    Some((points_out, used))
}

/// Independent Heeler General Thunderstorm & Lightning probability (0..=95% within 25 miles)
/// combining 3-Center CAPE & convective precipitation with 3 km NOAA REFS lightning & 50 dBZ cores.
/// Strictly independent of Official NWS SPC polygons so users can compare NWS General Thunder vs. Heeler Thunder!
fn compute_independent_thunder_raw(
    eff_cape_jkg: f64,
    sum_precip_in: f64,
    refs_ltng_pct: u8,
    refs_maxref50_pct: u8,
    day: u8,
) -> f64 {
    let pcp_f = (sum_precip_in / 0.05).clamp(0.0, 1.0);
    let syn_tstm = if eff_cape_jkg >= 60.0 && pcp_f >= 0.10 {
        let cape_f = ((eff_cape_jkg - 50.0) / 550.0).clamp(0.0, 1.0);
        (16.0 + 58.0 * cape_f.powf(0.70)) * pcp_f.powf(0.65)
    } else {
        0.0
    };
    let mut raw = syn_tstm;
    if day == 1 && (refs_ltng_pct > 0 || refs_maxref50_pct >= 15) {
        let ref_core = (refs_ltng_pct as f64).max(if eff_cape_jkg >= 50.0 {
            refs_maxref50_pct as f64 * 0.72
        } else {
            refs_maxref50_pct as f64 * 0.40
        });
        if refs_ltng_pct >= 10 {
            raw = (0.45 * syn_tstm + 0.55 * ref_core).max(syn_tstm * 0.85);
        } else if ref_core > syn_tstm {
            raw = 0.55 * syn_tstm + 0.45 * ref_core;
        }
    } else if day == 2 && refs_maxref50_pct >= 20 && eff_cape_jkg >= 60.0 && pcp_f >= 0.15 {
        let ref_d2 = (refs_maxref50_pct as f64 * 0.65).min(75.0) * pcp_f.sqrt();
        if ref_d2 > raw {
            raw = 0.55 * raw + 0.45 * ref_d2;
        }
    }
    raw.clamp(0.0, 95.0)
}

/// Calibrated live single-cell radar-to-Day-1 probability floors.
/// Converts instantaneous single-cell ProbSevere v3 / MRMS 1 km measurements onto the
/// 24-hour SPC 25-mile outlook scale WITHOUT allowing low-CAPE / low-ProbTor showers
/// to jump straight to Level 3/5 Enhanced (15% Tornado) or sub-severe 0.75" hail to 15% Hail.
/// Returns `(tor_pct, tor_sig, wnd_pct, wnd_sig, hail_pct, hail_sig)`.
fn compute_live_radar_overlay_floors(
    peak_cape_jkg: i32,
    ps_cell: Option<(u8, u8, u8, f64, f64)>, // (p_tor, p_wnd, p_hail, ps_mesh, ps_llaz)
    mrms_cell: Option<(f64, f64)>,           // (mesh_in, az_e3)
) -> (u8, u8, u8, u8, u8, u8) {
    let has_instab = peak_cape_jkg >= 150;
    let strong_instab = peak_cape_jkg >= 400;
    let mut tor_p = 0u8;
    let mut tor_s = 0u8;
    let mut wnd_p = 0u8;
    let mut wnd_s = 0u8;
    let mut hail_p = 0u8;
    let mut hail_s = 0u8;

    if let Some((p_tor, p_wnd, p_hail, ps_mesh, ps_llaz)) = ps_cell {
        // Tornado: require real ProbTor confirmation before escalating above Level 1/5 Marginal (2%)!
        if p_tor >= 75 && ps_llaz >= 11.0 && strong_instab {
            tor_p = tor_p.max(15);
            tor_s = tor_s.max(1);
        } else if p_tor >= 65 && ps_llaz >= 9.0 && has_instab {
            tor_p = tor_p.max(10);
        } else if has_instab && (p_tor >= 45 || (p_tor >= 35 && ps_llaz >= 7.5)) {
            tor_p = tor_p.max(5);
        } else if has_instab
            && (p_tor >= 20 || (p_tor >= 12 && ps_mesh >= 0.75 && ps_llaz >= 8.0))
        {
            tor_p = tor_p.max(2);
        }

        // Wind: map single-cell ProbWind cleanly to 5% (MRGL) / 15% (SLGT) / 30% (ENH)
        if p_wnd >= 75 {
            wnd_p = wnd_p.max(30);
            if p_wnd >= 85 {
                wnd_s = wnd_s.max(1);
            }
        } else if p_wnd >= 50 {
            wnd_p = wnd_p.max(15);
        } else if p_wnd >= 30 {
            wnd_p = wnd_p.max(5);
        }

        // Hail: true NWS severe hail starts at 1.00" (quarter-size); 0.75" is Marginal (5%), not Slight (15%)
        if p_hail >= 70 || ps_mesh >= 1.50 {
            hail_p = hail_p.max(30);
            if ps_mesh >= 1.75 {
                hail_s = hail_s.max(1);
            }
        } else if p_hail >= 50 || ps_mesh >= 1.00 {
            hail_p = hail_p.max(15);
        } else if p_hail >= 30 || ps_mesh >= 0.75 {
            hail_p = hail_p.max(5);
        }
    }

    if let Some((mesh_in, az_e3)) = mrms_cell {
        // MRMS-only rotation (without high ProbTor): require true severe hail core (>=1.00") for 5%,
        // and NEVER jump MRMS-only AzShear straight to 15% Level 3/5 Enhanced!
        if has_instab && mesh_in >= 1.00 && az_e3 >= 12.0 {
            tor_p = tor_p.max(5);
            if tor_p >= 10 && az_e3 >= 16.0 && mesh_in >= 1.25 && strong_instab {
                tor_s = tor_s.max(1);
            }
        } else if has_instab && mesh_in >= 0.75 && az_e3 >= 8.0 {
            tor_p = tor_p.max(2);
        }

        if mesh_in >= 1.50 {
            hail_p = hail_p.max(30);
            if mesh_in >= 1.75 {
                hail_s = hail_s.max(1);
            }
        } else if mesh_in >= 1.00 {
            hail_p = hail_p.max(15);
        } else if mesh_in >= 0.75 {
            hail_p = hail_p.max(5);
        }
    }

    (tor_p, tor_s, wnd_p, wnd_s, hail_p.min(60), hail_s)
}

fn parse_leading_number(raw: Option<&str>) -> f64 {
    let s = match raw {
        Some(v) => v,
        None => return 0.0,
    };
    let mut buf = String::new();
    let mut started = false;
    let mut seen_dot = false;
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            buf.push(ch);
            started = true;
        } else if ch == '.' && started && !seen_dot {
            buf.push(ch);
            seen_dot = true;
        } else if started {
            break;
        }
    }
    buf.parse::<f64>().unwrap_or(0.0)
}

/// Maps an active NWS Tornado Warning or Severe Thunderstorm Warning (and its live hazard tags)
/// to calibrated Day 1 25-mile probability floors so Day 1 numbers NEVER show `Tornado 0%` or `Hail 0%`
/// right above an active NWS warning citing `Tornado Possible` or `1.00"` hail!
/// Returns `(tor_pct, tor_sig, wnd_pct, wnd_sig, hail_pct, hail_sig)`.
fn compute_live_nws_warning_floors(alert: &models::AlertItem) -> (u8, u8, u8, u8, u8, u8) {
    let ev_lc = alert.event.to_ascii_lowercase();
    let tor_tag = alert
        .tornado_detection
        .as_deref()
        .unwrap_or("")
        .to_ascii_uppercase();
    let dmg_tag = alert
        .damage_threat
        .as_deref()
        .unwrap_or("")
        .to_ascii_uppercase();
    let wind_mph = parse_leading_number(alert.max_wind_gust.as_deref());
    let hail_in = parse_leading_number(alert.max_hail_size.as_deref());

    let mut tor_p = 0u8;
    let mut tor_s = 0u8;
    let mut wnd_p = 0u8;
    let mut wnd_s = 0u8;
    let mut hail_p = 0u8;
    let mut hail_s = 0u8;

    if ev_lc == "tornado warning" {
        if alert.is_emergency || alert.is_pds || dmg_tag.contains("CATASTROPHIC") {
            tor_p = 10;
            tor_s = 1;
        } else if dmg_tag.contains("CONSIDERABLE") || tor_tag.contains("OBSERVED") {
            tor_p = 10;
        } else {
            tor_p = 5;
        }
    } else if ev_lc == "severe thunderstorm warning" {
        if dmg_tag.contains("DESTRUCTIVE") || wind_mph >= 80.0 {
            wnd_p = 30;
            wnd_s = 1;
        } else if dmg_tag.contains("CONSIDERABLE") || wind_mph >= 70.0 {
            wnd_p = 15;
        } else {
            wnd_p = 5;
        }

        if hail_in >= 2.0 {
            hail_p = 30;
            hail_s = 1;
        } else if hail_in >= 1.5 {
            hail_p = 15;
        } else if hail_in >= 0.88 {
            hail_p = 5;
        }

        if tor_tag.contains("POSSIBLE") || tor_tag.contains("RADAR") || tor_tag.contains("OBSERVED") {
            tor_p = 2;
        }
    }

    (tor_p, tor_s, wnd_p, wnd_s, hail_p, hail_s)
}

fn point_in_geojson_ring(lat: f64, lon: f64, ring: &[(f64, f64)]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (xi, yi) = ring[i]; // (lon, lat)
        let (xj, yj) = ring[j];
        let intersect = ((yi > lat) != (yj > lat))
            && (lon < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-12) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_near_alert_polygon(lat: f64, lon: f64, geom: &Value, radius_miles: f64) -> bool {
    let gtype = geom.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let coords = match geom.get("coordinates") {
        Some(c) => c,
        None => return false,
    };
    let check_ring = |ring_val: &Value| -> bool {
        let Some(arr) = ring_val.as_array() else {
            return false;
        };
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(arr.len());
        let mut sum_lat = 0.0;
        let mut sum_lon = 0.0;
        for pt in arr {
            if let Some(pair) = pt.as_array() {
                if pair.len() >= 2 {
                    if let (Some(plon), Some(plat)) = (pair[0].as_f64(), pair[1].as_f64()) {
                        if services::nws::haversine_miles(lat, lon, plat, plon) <= radius_miles {
                            return true;
                        }
                        pts.push((plon, plat));
                        sum_lat += plat;
                        sum_lon += plon;
                    }
                }
            }
        }
        if pts.is_empty() {
            return false;
        }
        let n = pts.len() as f64;
        if services::nws::haversine_miles(lat, lon, sum_lat / n, sum_lon / n) <= radius_miles {
            return true;
        }
        point_in_geojson_ring(lat, lon, &pts)
    };
    match gtype {
        "Polygon" => coords
            .as_array()
            .and_then(|rings| rings.first())
            .map(check_ring)
            .unwrap_or(false),
        "MultiPolygon" => coords
            .as_array()
            .map(|polys| {
                polys.iter().any(|poly| {
                    poly.as_array()
                        .and_then(|rings| rings.first())
                        .map(check_ring)
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false),
        _ => false,
    }
}

/// Lightweight request-time Day 1 live storm-object overlay (hoisted ONCE per request, never 49×!)
/// Fuses fresh 2-min ProbSevere v3, 10-min MRMS 1 km MESH/AzShear, 5-min GOES-19 GLM/cooling,
/// and active non-expired NWS Tornado / Severe Thunderstorm Warning polygons so Day 1 numbers stay
/// 100% consistent with active NWS warnings (e.g., never `Tornado 0%` alongside `Tornado Possible`)
/// while clear-air clutter NEVER triggers false alarms and ephemeral storm hotspots are NEVER frozen in cache!
fn apply_live_day1_storm_overlay(state: &Arc<AppState>, resp: &mut SevereMapResponse) {
    let ps_snap = services::probsevere::get_cached_probsevere(&state.cache);
    let mrms_snap = services::s3_nwp::get_cached_mrms_severe(&state.cache);
    let goes_snap = services::goes::get_cached_goes(&state.cache);
    let now_utc = Utc::now();
    let alerts_payload = state.cache.get_fresh::<Value>("alerts:domain:v2").or_else(|| {
        state.cache.get_stale::<Value>("alerts:domain:v2").filter(|v| {
            v.get("fetched_at")
                .and_then(|f| f.as_str())
                .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| (now_utc - dt.with_timezone(&Utc)).num_seconds() <= 600)
                .unwrap_or(false)
        })
    });
    let active_warnings: Vec<models::AlertItem> = alerts_payload
        .and_then(|v| v.get("alerts").cloned())
        .and_then(|a| serde_json::from_value::<Vec<models::AlertItem>>(a).ok())
        .unwrap_or_default()
        .into_iter()
        .filter(|a| {
            let ev = a.event.to_ascii_lowercase();
            if ev != "tornado warning" && ev != "severe thunderstorm warning" {
                return false;
            }
            if a.geometry.is_none() {
                return false;
            }
            // Reject any warning already past its exact NWS expiration timestamp
            if let Some(ref exp) = a.expires {
                if let Ok(exp_dt) = chrono::DateTime::parse_from_rfc3339(exp) {
                    if exp_dt.with_timezone(&Utc) <= now_utc {
                        return false;
                    }
                }
            }
            true
        })
        .collect();
    if ps_snap.is_none() && mrms_snap.is_none() && goes_snap.is_none() && active_warnings.is_empty() {
        return;
    }
    let pre_ar_max_i = resp
        .points
        .iter()
        .filter(|p| p.in_arkansas)
        .map(|p| p.tornado_intensity.max(p.wind_intensity).max(p.hail_intensity))
        .max()
        .unwrap_or(0);
    let mut escalated_ar_towns: Vec<String> = Vec::new();
    let mut live_tor_escalated = false;
    let mut live_sig_hazards: Vec<&'static str> = Vec::new();

    for pt in &mut resp.points {
        let mut changed = false;
        let pre_i = pt.tornado_intensity.max(pt.wind_intensity).max(pt.hail_intensity);
        let pre_tor = pt.tornado_prob_pct;
        let pre_tsig = pt.tornado_sig;
        let pre_wsig = pt.wind_sig;
        let pre_hsig = pt.hail_sig;
        let ps_raw = ps_snap
            .as_ref()
            .and_then(|ps| ps.sample_nearby_max(pt.lat, pt.lon, 25.0));
        let ps_cell = ps_raw.map(|(_p_sev, p_tor, p_wnd, p_hail, ps_mesh, ps_llaz)| {
            (p_tor, p_wnd, p_hail, ps_mesh, ps_llaz)
        });
        let mrms_raw = mrms_snap
            .as_ref()
            .and_then(|mrms| mrms.sample_point(pt.lat, pt.lon));
        let mrms_cell = mrms_raw.map(|(mesh_in, az_e3, _pflag)| (mesh_in, az_e3));

        let (mut tor_f, mut tor_sf, mut wnd_f, mut wnd_sf, mut hail_f, mut hail_sf) =
            compute_live_radar_overlay_floors(pt.peak_cape_jkg, ps_cell, mrms_cell);
        let mut thunder_f: u8 = 0;

        if let Some((p_sev, p_tor, p_wnd, p_hail, ps_mesh, _)) = ps_raw {
            if p_sev >= 20 || p_tor >= 10 || p_wnd >= 20 || p_hail >= 20 || ps_mesh >= 0.40 {
                thunder_f = thunder_f.max(p_sev.clamp(45, 85));
            }
        }
        if let Some((mesh_in, _az_e3, pflag)) = mrms_raw {
            if mesh_in >= 0.40 || (pflag == 6 && pt.peak_cape_jkg >= 80) {
                thunder_f = thunder_f.max(if mesh_in >= 0.75 { 65 } else { 45 });
            }
        }

        for warn in &active_warnings {
            if let Some(ref geom) = warn.geometry {
                if point_near_alert_polygon(pt.lat, pt.lon, geom, 25.0) {
                    let (wt, wts, ww, wws, wh, whs) = compute_live_nws_warning_floors(warn);
                    tor_f = tor_f.max(wt);
                    tor_sf = tor_sf.max(wts);
                    wnd_f = wnd_f.max(ww);
                    wnd_sf = wnd_sf.max(wws);
                    hail_f = hail_f.max(wh);
                    hail_sf = hail_sf.max(whs);
                    thunder_f = thunder_f.max(if warn.event.eq_ignore_ascii_case("tornado warning") {
                        90
                    } else {
                        75
                    });
                }
            }
        }
        if tor_f > pt.tornado_prob_pct {
            pt.tornado_prob_pct = tor_f;
            changed = true;
        }
        if tor_sf > pt.tornado_sig && pt.tornado_prob_pct >= 10 {
            pt.tornado_sig = tor_sf;
            changed = true;
        }
        if wnd_f > pt.wind_prob_pct {
            pt.wind_prob_pct = wnd_f;
            changed = true;
        }
        if wnd_sf > pt.wind_sig && pt.wind_prob_pct >= 15 {
            pt.wind_sig = wnd_sf;
            changed = true;
        }
        if hail_f > pt.hail_prob_pct {
            pt.hail_prob_pct = hail_f;
            changed = true;
        }
        if hail_sf > pt.hail_sig && pt.hail_prob_pct >= 15 {
            pt.hail_sig = hail_sf;
            changed = true;
        }
        if let Some(ref goes) = goes_snap {
            if let Some(gp) = goes.sample_point(pt.lat, pt.lon) {
                // Live GOES-19 GLM lightning boosts Day 1 General Thunder / Lightning probability cleanly!
                if gp.nearby_glm_flashes >= 15 {
                    thunder_f = thunder_f.max(75);
                } else if gp.nearby_glm_flashes >= 5 {
                    thunder_f = thunder_f.max(55);
                } else if gp.nearby_glm_flashes >= 1 {
                    thunder_f = thunder_f.max(35);
                }
                // `max_15m_cooling_c` is strictly >= 0.0 (positive = cooling, matching goes_worker.py:621 & goes.rs:295!)
                if goes.summary.lightning_jump
                    && gp.nearby_glm_flashes >= 15
                    && goes.summary.max_15m_cooling_c >= 10.0
                    && pt.peak_gust_mph >= 38
                {
                    pt.wind_prob_pct = pt.wind_prob_pct.max(15);
                    changed = true;
                }
            }
        }
        let thunder_f_q = services::ensemble::quantize_thunder_pct(thunder_f as f64);
        let live_severe_now = tor_f > 0 || wnd_f > 0 || hail_f > 0;
        if thunder_f_q > pt.thunder_prob_pct {
            pt.thunder_prob_pct = thunder_f_q;
            pt.thunder_tier = services::ensemble::thunder_tier_label(pt.thunder_prob_pct).to_string();
            if pt.arrival_time.is_none() || live_severe_now {
                pt.arrival_time = Some("Now".into());
                pt.arrival_t10 = Some("Now".into());
                pt.arrival_t50 = Some("Ongoing".into());
                if pt.arrival_t90.is_none() {
                    pt.arrival_t90 = Some("+2 hrs".into());
                }
                if pt.end_time.is_none() {
                    pt.end_time = Some("+2 hrs".into());
                }
            }
        }
        if changed {
            if pt.arrival_time.is_none() || live_severe_now {
                pt.arrival_time = Some("Now".into());
                pt.arrival_t10 = Some("Now".into());
                pt.arrival_t50 = Some("Ongoing".into());
                if pt.arrival_t90.is_none() {
                    pt.arrival_t90 = Some("+2 hrs".into());
                }
                if pt.end_time.is_none() {
                    pt.end_time = Some("+2 hrs".into());
                }
            }
            pt.tornado_intensity =
                services::ensemble::severe_risk_level_5(pt.tornado_prob_pct, pt.tornado_sig, true);
            pt.wind_intensity =
                services::ensemble::severe_risk_level_5(pt.wind_prob_pct, pt.wind_sig, false);
            pt.hail_intensity =
                services::ensemble::severe_risk_level_5(pt.hail_prob_pct, pt.hail_sig, false);
            let post_i = pt.tornado_intensity.max(pt.wind_intensity).max(pt.hail_intensity);
            if post_i >= 2 && pt.thunder_prob_pct < 60 {
                pt.thunder_prob_pct = 60;
                pt.thunder_tier = services::ensemble::thunder_tier_label(pt.thunder_prob_pct).to_string();
            } else if post_i >= 1 && pt.thunder_prob_pct < 35 {
                pt.thunder_prob_pct = 35;
                pt.thunder_tier = services::ensemble::thunder_tier_label(pt.thunder_prob_pct).to_string();
            }
            if pt.in_arkansas {
                if pt.tornado_sig > pre_tsig && !live_sig_hazards.contains(&"Live Rotating Storm Core") {
                    live_sig_hazards.push("Live Rotating Storm Core");
                }
                if pt.wind_sig > pre_wsig && !live_sig_hazards.contains(&"Live Severe Wind Core") {
                    live_sig_hazards.push("Live Severe Wind Core");
                }
                if pt.hail_sig > pre_hsig && !live_sig_hazards.contains(&"Live Large Hail Core") {
                    live_sig_hazards.push("Live Large Hail Core");
                }
                let tor_escalated_pt = pt.tornado_prob_pct > pre_tor || pt.tornado_sig > pre_tsig;
                if post_i > pre_i
                    || tor_escalated_pt
                    || pt.wind_sig > pre_wsig
                    || pt.hail_sig > pre_hsig
                {
                    if escalated_ar_towns.len() < 4 && !escalated_ar_towns.contains(&pt.name) {
                        escalated_ar_towns.push(pt.name.clone());
                    }
                    if tor_escalated_pt {
                        live_tor_escalated = true;
                    }
                }
            }
        }
    }

    let post_ar_max_i = resp
        .points
        .iter()
        .filter(|p| p.in_arkansas)
        .map(|p| p.tornado_intensity.max(p.wind_intensity).max(p.hail_intensity))
        .max()
        .unwrap_or(0);

    // Keep storm_environment & ai_discussion aligned when live radar escalates Day 1 (in plain Arkansas English!)
    if !escalated_ar_towns.is_empty() {
        let now_u = Utc::now();
        let ct_hr = chrono::Timelike::hour(
            &(now_u + chrono::Duration::hours(services::solar::us_central_offset_hours_utc(now_u) as i64)),
        );
        if let Some(ref mut env) = resp.storm_environment {
            if live_tor_escalated && (ct_hr >= 20 || ct_hr <= 5) {
                env.nocturnal_tornado_risk = true;
            }
            if !live_sig_hazards.is_empty() {
                env.significant_severe = true;
                for hz in &live_sig_hazards {
                    if !env.significant_hazards.iter().any(|h| h == hz) {
                        env.significant_hazards.push((*hz).to_string());
                    }
                }
            }
        }
        if (post_ar_max_i > pre_ar_max_i || live_tor_escalated || !live_sig_hazards.is_empty())
            && !resp.ai_discussion.starts_with("Live radar update:")
            && !resp.ai_discussion.starts_with("LIVE STORM UPDATE:")
        {
            let note = format!(
                "Live radar update: Active strong thunderstorms are currently tracked near {} — stay alert for localized gusty winds, hail{}, and follow official NWS warnings. ",
                escalated_ar_towns.join(", "),
                if live_tor_escalated { ", and isolated brief spin-up potential" } else { "" }
            );
            resp.ai_discussion = format!("{}{}", note, resp.ai_discussion);
        }
    }
}

async fn build_severe_response(
    state: &Arc<AppState>,
    day: u8,
    simulate_ai_down: bool,
) -> anyhow::Result<SevereMapResponse> {
    let day = day.clamp(1, 3);
    let base_d1 = resolve_spc_day1_base_date(state).await;
    let target_date = base_d1 + chrono::Duration::days((day as i64) - 1);
    let date_iso = target_date.format("%Y-%m-%d").to_string();
    let target_day_label = target_date.format("%A, %b %-d").to_string();

    let raw_spc = get_cached_spc_outlook(state, day).await;
    // Guard against 06Z–0830Z SPC staggered rollover (e.g., Day 3 still valid for Day 2's date):
    // ignore stale SPC polygons whose valid date mismatches our exact `day1_date + (day - 1)`!
    let spc_date_mismatch = day >= 2
        && extract_spc_valid_date_iso(&raw_spc.cat)
            .or_else(|| extract_spc_valid_date_iso(&raw_spc.wind))
            .map(|vd| vd != date_iso)
            .unwrap_or(false);
    let spc = if spc_date_mismatch {
        services::spc::SpcBundle::default()
    } else {
        raw_spc
    };
    let mesoscale_discussions = if day == 1 {
        get_cached_spc_mds(state).await
    } else {
        Vec::new()
    };
    let refs_snap = if day <= 2 {
        services::refs::fetch_refs_3km_snapshot(&state.cache, &state.cfg.data_dir)
            .await
            .ok()
    } else {
        None
    };

    let synthesize_from_spc = |spc_bundle: &services::spc::SpcBundle| -> Vec<SeverePoint> {
        domain_locations()
            .into_iter()
            .map(|loc| {
                let s = services::ensemble::build_severe_summary(spc_bundle, &loc, 0, 15, 0.0, 18_000.0, None, None);
                let max_sev_i = s.tornado_intensity.max(s.wind_intensity).max(s.hail_intensity);
                let thunder_p = services::ensemble::compute_fallback_thunder_prob_pct(0.0, 0.0, max_sev_i, &s.spc_category);
                SeverePoint {
                    id: loc.id,
                    name: loc.name,
                    state: loc.state,
                    lat: loc.lat,
                    lon: loc.lon,
                    in_arkansas: loc.in_arkansas,
                    tornado_prob_pct: s.tornado_prob_pct,
                    tornado_intensity: s.tornado_intensity,
                    tornado_sig: s.tornado_sig,
                    wind_prob_pct: s.wind_prob_pct,
                    wind_intensity: s.wind_intensity,
                    wind_sig: s.wind_sig,
                    hail_prob_pct: s.hail_prob_pct,
                    hail_intensity: s.hail_intensity,
                    hail_sig: s.hail_sig,
                    thunder_prob_pct: thunder_p,
                    thunder_tier: services::ensemble::thunder_tier_label(thunder_p).to_string(),
                    arrival_time: s.arrival_window,
                    arrival_t10: s.arrival_t10,
                    arrival_t50: s.arrival_t50,
                    arrival_t90: s.arrival_t90,
                    end_time: s.end_window,
                    spc_category: s.spc_category,
                    peak_cape_jkg: 0,
                    peak_gust_mph: 0,
                    refs_uh25_pct: None,
                    refs_uh75_pct: None,
                    refs_uh150_pct: None,
                    refs_maxref50_pct: None,
                    refs_cape1000_pct: None,
                    refs_hlcy200_pct: None,
                }
            })
            .collect()
    };

    // Fetch Day 1 KLZK balloon sounding & Live 2-Min NOAA ProbSevere v3 BEFORE severe scoring!
    // SRH now comes directly from zero-quota AWS S3 HRRR 3km + RRFS 3km + GFS 0.25° (UCAR THREDDS retired!).
    let (klzk_raob, probsevere_snap) = if day == 1 {
        let (raob, ps) = tokio::join!(
            services::raob::fetch_latest_raob(&state.http, &state.cache, "KLZK"),
            services::probsevere::fetch_probsevere_snapshot(&state.http, &state.cache, &state.cfg.nws_user_agent),
        );
        (raob, ps.ok())
    } else {
        (None, None)
    };
    let hrrr_snap = if day <= 2 {
        services::s3_nwp::get_cached_hrrr_s3(&state.cache)
    } else {
        None
    };
    let rrfs_snap = if day <= 2 {
        services::s3_nwp::get_cached_rrfs_s3(&state.cache)
    } else {
        None
    };
    let gfs_s3_sev = if day == 1 {
        services::s3_nwp::get_cached_gfs_s3_severe(&state.cache)
    } else {
        None
    };
    let srh_pair: Option<(i32, i32)> = if day == 1 {
        let rrfs_s1 = rrfs_snap.as_ref().map(|r| r.ar_peaks.srh_0_1km).unwrap_or(0);
        let gfs_s1 = gfs_s3_sev.as_ref().map(|g| g.ar_peak_srh_0_1km).unwrap_or(0);
        let gfs_s3 = gfs_s3_sev.as_ref().map(|g| g.ar_peak_srh_0_3km).unwrap_or(0);
        let best_s1 = rrfs_s1.max(gfs_s1);
        if best_s1 > 0 || gfs_s3 > 0 {
            Some((best_s1, gfs_s3))
        } else {
            None
        }
    } else {
        None
    };
    let mrms_snap = if day == 1 {
        services::s3_nwp::get_cached_mrms_severe(&state.cache)
    } else {
        None
    };
    let hrrr_srh01 = hrrr_snap
        .as_ref()
        .map(|h| h.ar_peaks.srh_0_1km)
        .filter(|&v| v > 0);
    let hrrr_srh03 = hrrr_snap
        .as_ref()
        .map(|h| h.ar_peaks.srh_0_3km)
        .filter(|&v| v > 0);
    let srh_0_1km = match (srh_pair.map(|(s1, _)| s1).filter(|&v| v > 0), hrrr_srh01) {
        (Some(r), Some(h)) => Some(r.max(h)),
        (Some(r), None) => Some(r),
        (None, Some(h)) if day == 1 => Some(h),
        _ => None,
    };
    let srh_0_3km = match (srh_pair.map(|(_, s3)| s3).filter(|&v| v > 0), hrrr_srh03) {
        (Some(r), Some(h)) => Some(r.max(h)),
        (Some(r), None) => Some(r),
        (None, Some(h)) if day == 1 => Some(h),
        _ => None,
    };
    // Pass RAP 5-anchor regional SRH only as fallback when a city lacks direct 3 km HRRR SRH
    // (never leak statewide HRRR peak `ar_peaks.srh_0_1km` into quiet corners 200 mi away!)
    let rap_srh_0_1km = srh_pair.map(|(s1, _)| s1).filter(|&v| v > 0);
    let pre_frz_ft = extract_domain_freezing_level_ft(state, day, &date_iso)
        .or_else(|| klzk_raob.as_ref().and_then(|r| r.freezing_level_agl_ft));

    // Primary for ALL Days 1–3: True independent Heeler 3-Center Ensemble (ECMWF IFS + NOAA GFS + Canadian GEM)
    // + 3 km NOAA REFS & direct 3 km HRRR on Days 1–2 — NEVER echoes Official NWS SPC polygons into Heeler's model layer!
    let (mut points, ucar_frz_ft, severe_source, three_center_models) =
        if let Some((pts, used_models)) = build_independent_day13_severe_points(
            state,
            day,
            &date_iso,
            &spc,
            refs_snap.as_ref(),
            hrrr_snap.as_ref(),
            pre_frz_ft,
            rap_srh_0_1km,
        )
        .await
        {
            (pts, None, "three_center", used_models)
        } else if day == 1 {
            // Tier-2 fallback on Day 1: Direct zero-quota AWS S3 NOAA GFS 0.25° (UCAR THREDDS retired!)
            match services::ensemble::fetch_gfs_s3_domain_severe(&state.cache, &state.cfg.data_dir, &spc).await {
                Ok((pts, frz)) => (pts, frz, "gfs_s3", Vec::new()),
                Err(e_gfs) => {
                    warn!(
                        "AWS S3 NOAA GFS 0.25° severe unavailable ({}); falling back to Open-Meteo spatial severe.",
                        e_gfs
                    );
                    match services::ensemble::fetch_domain_spatial_severe(&state.http, &state.cache, &spc).await {
                        Ok(pts) => (pts, None, "open_meteo", Vec::new()),
                        Err(e_om) => {
                            warn!(
                                "All NWP severe models unavailable ({}); falling back to live NOAA SPC Day 1 polygons.",
                                e_om
                            );
                            (synthesize_from_spc(&spc), None, "spc_only", Vec::new())
                        }
                    }
                }
            }
        } else {
            (synthesize_from_spc(&spc), None, "spc_outlook", Vec::new())
        };

    // Close the SPC LSR + MRMS MESH/AzShear verification feedback loop BEFORE storm_environment & AI synthesis
    // so calibrated probabilities, sig invariants, storm_environment flags, and AI prose match 1-to-1!
    if day == 1 {
        let sc = state.cache.compute_storm_verification_scorecard(60);
        if sc.calibration_active && (sc.severe_prob_scale - 1.0).abs() > 0.01 {
            let ss = sc.severe_prob_scale.clamp(0.85, 1.15);
            for p in &mut points {
                if p.tornado_prob_pct > 0 {
                    p.tornado_prob_pct =
                        services::ensemble::quantize_tornado_pct((p.tornado_prob_pct as f64 * ss).clamp(0.0, 60.0));
                    if p.tornado_prob_pct < 5 {
                        p.tornado_sig = 0;
                    }
                    p.tornado_intensity =
                        services::ensemble::severe_risk_level_5(p.tornado_prob_pct, p.tornado_sig, true);
                }
                if p.wind_prob_pct > 0 {
                    p.wind_prob_pct =
                        services::ensemble::quantize_5pct((p.wind_prob_pct as f64 * ss).clamp(0.0, 90.0));
                    if p.wind_prob_pct < 5 {
                        p.wind_sig = 0;
                    }
                    p.wind_intensity =
                        services::ensemble::severe_risk_level_5(p.wind_prob_pct, p.wind_sig, false);
                }
                if p.hail_prob_pct > 0 {
                    p.hail_prob_pct =
                        services::ensemble::quantize_5pct((p.hail_prob_pct as f64 * ss).clamp(0.0, 60.0));
                    if p.hail_prob_pct < 5 {
                        p.hail_sig = 0;
                    }
                    p.hail_intensity =
                        services::ensemble::severe_risk_level_5(p.hail_prob_pct, p.hail_sig, false);
                }
            }
        }
    }

    // Detect official March 3, 2026 NOAA SPC Conditional Intensity Groups (CIG1 / CIG2 / CIG3) strictly inside Arkansas!
    let mut max_cig_torn = 0u8;
    let mut max_cig_wind = 0u8;
    let mut max_cig_hail = 0u8;
    for loc in domain_locations().into_iter().filter(|l| l.in_arkansas) {
        let pt_risk = services::spc::evaluate_point(&spc, loc.lat, loc.lon);
        max_cig_torn = max_cig_torn.max(pt_risk.torn_sig);
        max_cig_wind = max_cig_wind.max(pt_risk.wind_sig);
        max_cig_hail = max_cig_hail.max(pt_risk.hail_sig);
    }
    let cig_tier_text = |tier: u8, hazard: &str| -> String {
        match tier {
            3 => format!("Extreme {} Intensity Zone (Tier 3/3)", hazard),
            2 => format!("High-End {} Intensity Zone (Tier 2/3)", hazard),
            _ => format!("Stronger {} Potential (Tier 1/3)", hazard),
        }
    };
    let mut significant_hazards = Vec::new();
    if max_cig_torn >= 1 {
        significant_hazards.push(cig_tier_text(max_cig_torn, "Tornado (EF2+)"));
    }
    if max_cig_wind >= 1 {
        if day == 3 {
            significant_hazards.push(cig_tier_text(max_cig_wind, "Severe Storm"));
        } else {
            significant_hazards.push(cig_tier_text(max_cig_wind, "Damaging Wind (75+ mph)"));
        }
    }
    if max_cig_hail >= 1 {
        significant_hazards.push(cig_tier_text(max_cig_hail, "Large Hail (2\"+)"));
    }
    let significant_severe = !significant_hazards.is_empty();

    let mut effective_cfg = state.cfg.clone();
    if simulate_ai_down {
        effective_cfg.force_nws_failover = true;
    }

    // Compute storm_environment maxima strictly across Arkansas points (never let 50-mi border cities claim "across Arkansas"!)
    let max_t = points.iter().filter(|p| p.in_arkansas).map(|p| p.tornado_prob_pct).max().unwrap_or(0);
    let max_cape = points.iter().filter(|p| p.in_arkansas).map(|p| p.peak_cape_jkg).max().unwrap_or(0);
    let max_gust = points.iter().filter(|p| p.in_arkansas).map(|p| p.peak_gust_mph).max().unwrap_or(0);

    let cape_label = if day > 1 && max_cape == 0 {
        format!("Day {} SPC Outlook", day)
    } else {
        match max_cape {
            0..=99 => "Stable",
            100..=499 => "Weak Instability",
            500..=999 => "Marginal Instability",
            1000..=1999 => "Moderate Instability",
            2000..=2999 => "Strong Instability",
            _ => "Extreme Instability",
        }
        .to_string()
    };

    let freezing_level_ft = ucar_frz_ft.or(pre_frz_ft);
    // High-Shear, Low-CAPE (HSLC) Arkansas/Mid-South cool-season tornado signature across Days 1 & 2 (strictly for `date_iso`!)
    let refs_hlcy200_max = refs_snap
        .as_ref()
        .and_then(|s| s.severe_summary_for_date(&date_iso, day))
        .map(|rs| rs.hlcy200_peak_pct)
        .unwrap_or(0);
    let ecmwf_llj_max = services::s3_nwp::get_cached_ecmwf_s3(&state.cache)
        .map(|e| {
            domain_locations()
                .into_iter()
                .filter(|l| l.in_arkansas)
                .filter_map(|l| e.lookup_day(&l.id, l.lat, l.lon, &date_iso).map(|d| d.llj_850_kt))
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0);
    let hslc_risk = day <= 2
        && max_cape >= 150
        && max_cape < 1000
        && (max_t >= 2 || max_cig_torn >= 1)
        && ((day == 1 && srh_0_1km.unwrap_or(0) >= 200)
            || refs_hlcy200_max >= 50
            || ecmwf_llj_max >= 35);

    // Detect Nocturnal / After-Dark Tornado Threat across Days 1 & 2 (Arkansas/Mid-South peak hazard)
    let (_, _, dp_slug) = services::ai_analyst::arkansas_time_context();
    let is_currently_dark = dp_slug == "evening" || dp_slug == "night";
    let any_night_window = points.iter().any(|p| {
        p.in_arkansas
            && (p.tornado_prob_pct >= 2 || (max_cig_torn >= 1 && (p.wind_prob_pct >= 5 || p.hail_prob_pct >= 5)))
            && [p.arrival_time.as_deref(), p.end_time.as_deref()]
                .into_iter()
                .flatten()
                .any(|t| {
                    let u = t.to_uppercase();
                    u.contains("PM") && (u.starts_with("7 ") || u.starts_with("8 ") || u.starts_with("9 ") || u.starts_with("10 ") || u.starts_with("11 "))
                        || (u.contains("AM") && (u.starts_with("12 ") || u.starts_with("1 ") || u.starts_with("2 ") || u.starts_with("3 ") || u.starts_with("4 ") || u.starts_with("5 ") || u.starts_with("6 ")))
                })
    });
    let nocturnal_tornado_risk = (day == 1 && max_t >= 5 && (is_currently_dark || any_night_window))
        || (day == 2 && (max_t >= 5 || (max_t >= 2 && max_cig_torn >= 1)) && any_night_window);

    let environment_note = if significant_severe {
        format!(
            "Official NWS stronger-storm intensity zone active ({}). Monitor NWS warnings and live radar closely.",
            significant_hazards.join(", ")
        )
    } else if hslc_risk {
        "Fast-moving, high-shear storm setup detected: even with modest thunderstorm energy, strong low-level wind spin could support isolated brief spin-up tornadoes.".to_string()
    } else if day > 1 && severe_source == "spc_outlook" {
        let frz_str = freezing_level_ft
            .map(|f| format!(" Mid-level freezing height near {} ft above ground.", f))
            .unwrap_or_default();
        format!(
            "Official NOAA SPC Day {} Severe Weather Outlook across Arkansas.{}",
            day, frz_str
        )
    } else if day > 1 {
        let frz_str = freezing_level_ft
            .map(|f| format!(" Freezing height near {} ft above ground.", f))
            .unwrap_or_default();
        format!(
            "Heeler 3-Center Ensemble (Euro IFS · GFS · GEM) Day {} diagnostics: {} with peak storm wind gusts up to {} mph.{} Official NOAA SPC Day {} outlook is shown alongside for comparison.",
            day, cape_label.to_lowercase(), max_gust, frz_str, day
        )
    } else if max_cape >= 1000 {
        let frz_str = freezing_level_ft
            .map(|f| {
                if f <= 11500 {
                    format!(" Lower freezing height (~{} ft above ground) supports larger hail survival.", f)
                } else {
                    format!(" Freezing height near {} ft above ground.", f)
                }
            })
            .unwrap_or_default();
        let spin_str = match srh_0_1km {
            Some(s) if s >= 250 => " Strong low-level wind spin favors rotating storms.",
            Some(s) if s >= 150 => " Moderate low-level wind spin is present.",
            _ => "",
        };
        format!(
            "Atmosphere shows {} across Arkansas with peak wind gusts up to {} mph.{}{}",
            cape_label.to_lowercase(),
            max_gust,
            frz_str,
            spin_str
        )
    } else {
        let frz_str = freezing_level_ft
            .map(|f| format!(" Freezing height near {} ft above ground.", f))
            .unwrap_or_default();
        let spin_str = match srh_0_1km {
            Some(s) if s >= 200 && max_cape >= 150 => " Elevated low-level wind spin is noted.",
            _ => "",
        };
        format!(
            "Atmosphere remains {} across Arkansas with peak wind gusts near {} mph.{}{}",
            cape_label.to_lowercase(),
            max_gust,
            frz_str,
            spin_str
        )
    };

    let storm_environment = Some(models::StormEnvironment {
        peak_cape_jkg: max_cape,
        cape_label,
        peak_gust_mph: max_gust,
        freezing_level_ft,
        srh_0_1km,
        srh_0_3km,
        hslc_risk,
        nocturnal_tornado_risk,
        significant_severe,
        significant_hazards: significant_hazards.clone(),
        environment_note,
    });

    if let Some(ref snap) = refs_snap {
        if day <= 2 && snap.has_severe_for_date(&date_iso, day) {
            for p in &mut points {
                if let Some(cm) = snap.city_severe_for_date(&p.id, &date_iso, day) {
                    p.refs_uh25_pct = Some(cm.uh25);
                    p.refs_uh75_pct = Some(cm.uh75);
                    p.refs_uh150_pct = Some(cm.uh150);
                    p.refs_maxref50_pct = Some(cm.maxref50);
                    p.refs_cape1000_pct = Some(cm.cape1000);
                    p.refs_hlcy200_pct = Some(cm.hlcy200);
                }
            }
        }
    }
    let refs_severe_summary = refs_snap
        .as_ref()
        .and_then(|s| s.severe_summary_for_date(&date_iso, day));
    let refs_severe_note = refs_snap
        .as_ref()
        .and_then(|s| s.ai_severe_facts_for_date(&date_iso, day))
        .map(|f| format!(" {}", f))
        .unwrap_or_default();

    // Compute Arkansas-specific maxima separately from border-buffer cities so AI wording
    // never describes a 50-mile border-state signal as "across Arkansas", and include Official SPC
    // category, Hatched Significant Severe, HSLC/SRH, freezing level, and nocturnal risk!
    let spc_rank = |cat: &str| -> u8 {
        match cat {
            "HIGH" => 6,
            "MDT" => 5,
            "ENH" => 4,
            "SLGT" => 3,
            "MRGL" => 2,
            "TSTM" => 1,
            _ => 0,
        }
    };

    let ar_pts: Vec<&SeverePoint> = points.iter().filter(|p| p.in_arkansas).collect();
    let ar_max_t = ar_pts.iter().map(|p| p.tornado_prob_pct).max().unwrap_or(0);
    let ar_max_w = ar_pts.iter().map(|p| p.wind_prob_pct).max().unwrap_or(0);
    let ar_max_h = ar_pts.iter().map(|p| p.hail_prob_pct).max().unwrap_or(0);
    let ar_spc_cat = ar_pts
        .iter()
        .max_by_key(|p| spc_rank(&p.spc_category))
        .map(|p| p.spc_category.as_str())
        .unwrap_or("NONE");
    let is_quiet_severe = ar_max_t == 0 && ar_max_w == 0 && ar_max_h == 0 && spc_rank(ar_spc_cat) <= 1;
    let ar_sig_t = ar_pts.iter().filter(|p| p.tornado_sig >= 1).count();
    let ar_sig_w = ar_pts.iter().filter(|p| p.wind_sig >= 1).count();
    let ar_sig_h = ar_pts.iter().filter(|p| p.hail_sig >= 1).count();
    let mut heeler_sig_hazards: Vec<&str> = Vec::new();
    if day == 3 {
        if ar_sig_w > 0 { heeler_sig_hazards.push("Significant Severe"); }
    } else {
        if ar_sig_t > 0 { heeler_sig_hazards.push("EF2+ Strong Tornado"); }
        if ar_sig_w > 0 { heeler_sig_hazards.push("75+ mph Wind"); }
        if ar_sig_h > 0 { heeler_sig_hazards.push("2\"+ Hail"); }
    }
    let heeler_sig_str = if !heeler_sig_hazards.is_empty() {
        format!(" Heeler Sig Stronger-Storm Zone (ML + REFS/Physics): {}.", heeler_sig_hazards.join(", "))
    } else if significant_severe {
        " Heeler Sig Stronger-Storm Zone: NONE active in Arkansas (attribute the stronger-storm / EF2+ zone strictly to Official NOAA SPC, NOT to Heeler).".to_string()
    } else {
        String::new()
    };
    let sig_str = format!(
        "{}{}",
        if significant_severe {
            format!(" Official NOAA SPC Stronger-Storm Zone (CIG/Hatched): {}.", significant_hazards.join(", "))
        } else {
            String::new()
        },
        heeler_sig_str
    );
    let diag_str = format!(
        "{}{}{}{}",
        freezing_level_ft
            .map(|f| format!(" Freezing level ~{} ft.", f))
            .unwrap_or_default(),
        if !is_quiet_severe || max_cape >= 150 {
            srh_0_1km
                .map(|s| format!(" 0-1 km SRH {} m²/s².", s))
                .unwrap_or_default()
        } else {
            String::new()
        },
        if hslc_risk { " High-Shear Low-CAPE (HSLC) tornado potential active." } else { "" },
        if nocturnal_tornado_risk { " Nocturnal/after-dark tornado window present." } else { "" },
    );

    // Sort affected Arkansas cities by HIGHEST SPC + Heeler risk first so the AI always cites
    // cities actually inside the peak SPC tier (e.g. SLGT+) rather than the first 6 MRGL cities in array order!
    let mut ranked_ar: Vec<&SeverePoint> = ar_pts
        .iter()
        .copied()
        .filter(|p| {
            p.tornado_prob_pct > 0
                || p.wind_prob_pct > 0
                || p.hail_prob_pct > 0
                || spc_rank(&p.spc_category) >= 2
        })
        .collect();
    ranked_ar.sort_by(|a, b| {
        let sa = spc_rank(&a.spc_category);
        let sb = spc_rank(&b.spc_category);
        let ia = a.tornado_intensity.max(a.wind_intensity).max(a.hail_intensity);
        let ib = b.tornado_intensity.max(b.wind_intensity).max(b.hail_intensity);
        let pa = a.tornado_prob_pct.max(a.wind_prob_pct).max(a.hail_prob_pct);
        let pb = b.tornado_prob_pct.max(b.wind_prob_pct).max(b.hail_prob_pct);
        let siga = a.tornado_sig.max(a.wind_sig).max(a.hail_sig);
        let sigb = b.tornado_sig.max(b.wind_sig).max(b.hail_sig);
        sb.cmp(&sa)
            .then_with(|| sigb.cmp(&siga))
            .then_with(|| ib.cmp(&ia))
            .then_with(|| pb.cmp(&pa))
    });
    let affected_ar_cities: Vec<String> = ranked_ar
        .into_iter()
        .take(6)
        .map(|p| p.name.clone())
        .collect();
    let cities_str = if affected_ar_cities.is_empty() {
        String::new()
    } else {
        format!(" Highest-risk Arkansas cities: {}.", affected_ar_cities.join(", "))
    };

    let include_refs_prose = ar_max_t >= 2 || ar_max_w >= 15 || ar_max_h >= 15 || spc_rank(ar_spc_cat) >= 2;
    let refs_prose_note = if include_refs_prose {
        refs_severe_note.as_str()
    } else {
        ""
    };
    let facts = if day == 1 {
        let raob_note = klzk_raob
            .as_ref()
            .map(|r| format!(" Live observed KLZK balloon sounding: {}.", r.summary))
            .unwrap_or_default();
        let mut nowcast_note = services::nowcast::get_cached_nowcast(&state.cache)
            .and_then(|n| n.ai_nowcast_note())
            .map(|note| format!(" Live 0-2 hr AI radar nowcast: {}", note))
            .unwrap_or_default();
        if let Some(g_note) = services::goes::get_cached_goes(&state.cache)
            .and_then(|g| g.ai_satellite_note(34.80, -92.20))
        {
            nowcast_note.push_str(&format!(" Live GOES-19 satellite & GLM lightning: {}", g_note));
        }
        if let Some(h_note) = hrrr_snap.as_ref().and_then(|h| h.ai_severe_facts()) {
            nowcast_note.push_str(&format!(" {}", h_note));
        }
        if let Some(m_note) = mrms_snap.as_ref().and_then(|m| m.ai_severe_note()) {
            nowcast_note.push_str(&format!(" {}", m_note));
        }
        if let Some(fl_note) = services::s3_nwp::get_cached_flash_hydro(&state.cache)
            .and_then(|f| f.ai_hydro_note())
        {
            nowcast_note.push_str(&format!(" {}", fl_note));
        }
        if let Some(ps_note) = probsevere_snap.as_ref().and_then(|p| p.ai_severe_note()) {
            nowcast_note.push_str(&format!("\n[PROBSEVERE] {}", ps_note));
        }
        if let Some(ec_note) = services::s3_nwp::get_cached_ecmwf_s3(&state.cache)
            .and_then(|e| e.ai_upper_air_note())
        {
            nowcast_note.push_str(&format!("\n[DIAG] {}", ec_note));
        }
        if let Some(sub_note) = services::s3_nwp::get_cached_hrrr_subhf(&state.cache)
            .and_then(|s| s.ai_domain_timing_note())
        {
            nowcast_note.push_str(&format!("\n[DIAG] {}", sub_note));
        }
        let raob_line = if raob_note.trim().is_empty() {
            String::new()
        } else {
            format!("\n[DIAG] {}", raob_note.trim())
        };
        let refs_line = if refs_prose_note.trim().is_empty() {
            String::new()
        } else {
            format!("\n[DIAG] {}", refs_prose_note.trim())
        };
        let nowcast_line = if nowcast_note.trim().is_empty() {
            String::new()
        } else if nowcast_note.trim_start().starts_with("[PROBSEVERE]") || nowcast_note.trim_start().starts_with("[DIAG]") {
            format!("\n{}", nowcast_note.trim())
        } else {
            format!("\n[DIAG] {}", nowcast_note.trim())
        };
        format!(
            "Day 1 ({}) Severe Outlook across Arkansas: Official NOAA SPC max category {}.{} Independent Heeler Arkansas peak probabilities Tornado {}%, Wind {}%, Hail {}%. Peak multi-model CAPE {} J/kg, peak gusts {} mph.{}{} Active SPC Mesoscale Discussions: {}. STRICT GROUNDING RULE: Cite ONLY the official NOAA SPC category and Heeler Tornado/Wind/Hail probabilities above in plain English — NEVER quote raw reflectivity (50 dBZ) or updraft simulation percentages as tornado, hail, or wind risk.{}{}{}",
            target_day_label, ar_spc_cat, sig_str, ar_max_t, ar_max_w, ar_max_h, max_cape, max_gust, diag_str, cities_str, mesoscale_discussions.len(), raob_line, refs_line, nowcast_line
        )
    } else if day == 3 {
        format!(
            "Day 3 ({}) Severe Outlook across Arkansas (valid {}): Official NOAA SPC Day 3 max category {}.{} Independent Heeler 3-Center Ensemble peak combined severe probability in Arkansas {}% (peak CAPE {} J/kg, peak gusts {} mph).{}{}",
            target_day_label, target_day_label, ar_spc_cat, sig_str, ar_max_w, max_cape, max_gust, diag_str, cities_str
        )
    } else {
        let refs_line = if refs_prose_note.trim().is_empty() {
            String::new()
        } else {
            format!("\n[DIAG] {}", refs_prose_note.trim())
        };
        format!(
            "Day 2 ({}) Severe Outlook across Arkansas (valid {}): Official NOAA SPC Day 2 max category {}.{} Independent Heeler 3-Center Ensemble Arkansas peak Tornado {}%, Wind {}%, Hail {}% (peak CAPE {} J/kg, peak gusts {} mph).{}{}{}",
            target_day_label, target_day_label, ar_spc_cat, sig_str, ar_max_t, ar_max_w, ar_max_h, max_cape, max_gust, diag_str, cities_str, refs_line
        )
    };

    let spc_plain = match ar_spc_cat {
        "HIGH" => "a Level 5/5 High Risk",
        "MDT" => "a Level 4/5 Moderate Risk",
        "ENH" => "a Level 3/5 Enhanced Risk",
        "SLGT" => "a Level 2/5 Slight Risk",
        "MRGL" => "a Level 1/5 Marginal Risk",
        "TSTM" => "general thunderstorms (Level 0/5)",
        _ => "no organized severe risk (Level 0/5)",
    };
    let energy_plain = if max_cape >= 2500 {
        "high storm energy"
    } else if max_cape >= 1200 {
        "strong storm energy"
    } else if max_cape >= 500 {
        "moderate storm energy"
    } else if max_cape >= 150 {
        "modest storm energy"
    } else {
        "limited storm energy"
    };
    let sig_plain = format!(
        "{}{}",
        if significant_severe {
            format!(" Official NOAA SPC Stronger-Storm Zone: {}.", significant_hazards.join(", "))
        } else {
            String::new()
        },
        if !heeler_sig_hazards.is_empty() {
            format!(" Heeler Sig Stronger-Storm Zone: {}.", heeler_sig_hazards.join(", "))
        } else {
            String::new()
        }
    );
    let clean_fallback = if is_quiet_severe {
        format!(
            "For Day {} ({}), conditions across Arkansas look quiet with no organized severe thunderstorm threat (Official NWS SPC: {}; Heeler Model: 0%).",
            day, target_day_label, spc_plain
        )
    } else if day == 3 {
        format!(
            "For Day 3 ({}), Official NOAA SPC outlines {} across Arkansas while Heeler's independent model peaks at {}% combined severe potential ({}, gusts up to {} mph).{}",
            target_day_label, spc_plain, ar_max_w, energy_plain, max_gust, sig_plain
        )
    } else {
        format!(
            "For Day {} ({}), Official NOAA SPC outlines {} across Arkansas while Heeler's independent model peaks at Tornado {}%, Wind {}%, Hail {}% ({}, gusts up to {} mph).{}",
            day, target_day_label, spc_plain, ar_max_t, ar_max_w, ar_max_h, energy_plain, max_gust, sig_plain
        )
    };

    let (ai_discussion, ai_active, ai_model_used, source_mode, reason) =
        match services::ai_analyst::synthesize_short_discussion(
            &state.http,
            &effective_cfg,
            &format!("Day {} ({}) severe thunderstorm outlook", day, target_day_label),
            &facts,
        )
        .await
        {
            Ok((txt, used_model)) => {
                // Day 3 is a combined severe outlook with no per-hazard tornado breakdown (`ar_max_t` is always 0);
                // only enforce the per-hazard 0%-tornado blocker on Days 1–2.
                let grounded = if day <= 2 {
                    services::ai_analyst::verify_grounded_severe_prose_hazards(
                        &txt,
                        ar_max_t,
                        ar_max_w,
                        ar_max_h,
                        ar_spc_cat,
                        is_quiet_severe,
                        Some(&facts),
                    )
                } else {
                    services::ai_analyst::verify_grounded_severe_prose(
                        &txt,
                        ar_max_w,
                        ar_spc_cat,
                        is_quiet_severe,
                        Some(&facts),
                    )
                };
                if !grounded {
                    (
                        clean_fallback,
                        false,
                        None,
                        "nws_failover".to_string(),
                        Some("AI severe discussion failed active numeric/tier grounding check; displaying verified SPC + NWP summary.".to_string()),
                    )
                } else {
                    (txt, true, Some(used_model), "heeler_ai".to_string(), None)
                }
            }
            Err(e) => (
                clean_fallback,
                false,
                None,
                "nws_failover".to_string(),
                Some(format!(
                    "AI severe discussion unavailable ({}); displaying calibrated SPC + NWP diagnostics.",
                    e
                )),
            ),
        };

    let mut models_used = vec![format!("SPC Day {} Outlooks (Reference)", day)];
    match severe_source {
        "three_center" => {
            for m in three_center_models {
                models_used.push(m);
            }
        }
        "gfs_s3" => {
            models_used.push("NOAA GFS 0.25° (AWS S3)".into());
        }
        "open_meteo" => {
            models_used.push("NOAA GFS+HRRR".into());
            models_used.push("ECMWF IFS (Euro)".into());
            models_used.push("DWD ICON".into());
        }
        _ => {}
    }
    if day == 1 {
        models_used.push("SPC Mesoscale Discussions".into());
        if probsevere_snap.is_some() {
            models_used.push("NOAA ProbSevere v3 (Live 2-Min Storm Cells)".into());
        }
        if let Some(ref sounding) = klzk_raob {
            models_used.push(format!("Live {} Balloon Sounding (RAOB)", sounding.station_id));
        }
    }
    if let Some(ref snap) = refs_snap {
        if day <= 2 && snap.has_severe_for_date(&date_iso, day) {
            models_used.push(format!(
                "NOAA REFS 3km ({}-Member Storm-Scale Ensemble)",
                snap.members
            ));
        }
    }

    if day == 1 && !simulate_ai_down {
        services::verification::log_day1_severe_predictions(&state.cache, Some(&date_iso), &points);
    }

    Ok(SevereMapResponse {
        meta: FailoverMeta {
            source_mode,
            ai_active,
            ai_model: ai_model_used,
            fallback_reason: reason,
            generated_at: Utc::now().to_rfc3339(),
            models_used,
        },
        ai_discussion,
        points,
        spc_overlays: json!({
            "categorical": spc.cat,
            "tornado": spc.torn,
            "wind": spc.wind,
            "hail": spc.hail
        }),
        outlook_day: day,
        mesoscale_discussions,
        storm_environment,
        refs_3km: refs_severe_summary,
    })
}

async fn probsevere_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::probsevere::fetch_probsevere_snapshot(
        &state.http,
        &state.cache,
        &state.cfg.nws_user_agent,
    )
    .await
    {
        Ok(snap) => (StatusCode::OK, Json(json!(snap))),
        Err(_e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "NOAA ProbSevere v3 is temporarily unavailable."})),
        ),
    }
}

async fn ground_reports_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let res = services::storm_reports::fetch_arkansas_storm_reports(
        &state.http,
        &state.cache,
        &state.cfg.nws_user_agent,
    )
    .await;
    (StatusCode::OK, Json(json!(res)))
}

async fn refs_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::refs::fetch_refs_3km_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(snap) => (StatusCode::OK, Json(json!(snap))),
        Err(_e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "NOAA REFS 3km is temporarily unavailable."})),
        ),
    }
}

async fn drought_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let enrich_flash_drought = |resp: &mut models::DroughtResponse| {
        let hrrr = services::s3_nwp::get_cached_hrrr_s3(&state.cache);
        let flash = services::s3_nwp::get_cached_flash_hydro(&state.cache);
        let mesh = state
            .cache
            .get_fresh::<Vec<services::nws::DomainStationObs>>("domain_obs_mesh:v1")
            .or_else(|| {
                state
                    .cache
                    .get_stale::<Vec<services::nws::DomainStationObs>>("domain_obs_mesh:v1")
            });
        // Strictly filter to Arkansas ASOS stations (within AR + 20-mi buffer) and rank by maximum VPD
        // rather than raw temperature so dry Ozark stations outrank humid Delta stations and OK/TX can't contaminate!
        let (peak_t, assoc_td) = mesh
            .as_ref()
            .and_then(|ms| {
                ms.iter()
                    .filter(|s| {
                        s.kind == services::nws::StationKind::FaaAsos
                            && services::nws::point_in_ar_20mi_warning_buffer(s.lat, s.lon)
                    })
                    .filter_map(|s| {
                        let t = s.obs.temp_f?;
                        let td = s.obs.dewpoint_f?;
                        if !t.is_finite() || !td.is_finite() {
                            return None;
                        }
                        let tc = ((t - 32.0) * 5.0 / 9.0).clamp(-50.0, 60.0);
                        let tdc = ((td.min(t) - 32.0) * 5.0 / 9.0).clamp(-60.0, 60.0);
                        let es = 6.1094 * ((17.625 * tc) / (tc + 243.04)).exp();
                        let ea = 6.1094 * ((17.625 * tdc) / (tdc + 243.04)).exp();
                        let vpd = (es - ea).max(0.0);
                        if vpd.is_finite() { Some((vpd, t, td)) } else { None }
                    })
                    .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
            })
            .map(|(_vpd, t, td)| (Some(t), Some(td)))
            .unwrap_or((None, None));
        resp.flash_drought = services::drought::compute_flash_drought_signal(
            hrrr.as_ref(),
            flash.as_ref(),
            peak_t,
            assoc_td,
        );
    };

    if let Some(mut cached) = state.cache.get_fresh::<models::DroughtResponse>("drought") {
        enrich_flash_drought(&mut cached);
        return (StatusCode::OK, Json(json!(cached)));
    }
    match services::drought::fetch_drought_map(&state.http, &state.cfg.nws_user_agent).await {
        Ok(mut resp) => {
            state.cache.set("drought", &resp, 3600 * 6);
            enrich_flash_drought(&mut resp);
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(_e) => {
            if let Some(mut stale) = state.cache.get_stale::<models::DroughtResponse>("drought") {
                enrich_flash_drought(&mut stale);
                return (StatusCode::OK, Json(json!(stale)));
            }
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "USDM drought feed is temporarily unavailable."})),
            )
        }
    }
}

async fn wildfire_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let enrich_hdw = |resp: &mut models::WildfireResponse| {
        let hrrr = services::s3_nwp::get_cached_hrrr_s3(&state.cache);
        let flash = services::s3_nwp::get_cached_flash_hydro(&state.cache);
        let goes = services::goes::get_cached_goes(&state.cache);
        let mesh = state
            .cache
            .get_fresh::<Vec<services::nws::DomainStationObs>>("domain_obs_mesh:v1")
            .or_else(|| {
                state
                    .cache
                    .get_stale::<Vec<services::nws::DomainStationObs>>("domain_obs_mesh:v1")
            });
        resp.hdw_index = services::wildfire::compute_hdw_wildfire_signal(
            mesh.as_deref(),
            hrrr.as_ref(),
            flash.as_ref(),
            goes.as_ref(),
        );
    };

    if let Some(mut cached) = state.cache.get_fresh::<models::WildfireResponse>("wildfire") {
        enrich_hdw(&mut cached);
        return (StatusCode::OK, Json(json!(cached)));
    }
    match services::wildfire::fetch_wildfire_and_burn_bans(
        &state.http,
        &state.cfg.nws_user_agent,
        &state.cfg.data_dir,
    )
    .await
    {
        Ok(mut resp) => {
            state.cache.set("wildfire", &resp, 3600);
            enrich_hdw(&mut resp);
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(_e) => {
            if let Some(mut stale) = state.cache.get_stale::<models::WildfireResponse>("wildfire") {
                enrich_hdw(&mut stale);
                return (StatusCode::OK, Json(json!(stale)));
            }
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "Arkansas Forestry feed is temporarily unavailable."})),
            )
        }
    }
}

#[derive(Deserialize)]
struct SpaceWeatherQuery {
    #[serde(default)]
    simulate_ai_down: bool,
    #[serde(default)]
    force_refresh: bool,
}

async fn space_weather_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<SpaceWeatherQuery>,
) -> impl IntoResponse {
    let is_local_admin = is_authorized_local_admin(&state, peer.ip(), &headers);
    let allow_simulate_down = is_local_admin && q.simulate_ai_down;
    let allow_force_refresh = is_local_admin && q.force_refresh;
    let cache_key = if allow_simulate_down {
        "space_weather:v2:noai"
    } else {
        "space_weather:v2"
    };
    if !allow_force_refresh {
        if let Some(cached) = state.cache.get_fresh::<models::SpaceWeatherResponse>(cache_key) {
            return (StatusCode::OK, Json(json!(cached)));
        }
    }
    match services::space_weather::fetch_space_weather(&state.http, &state.cfg, &state.rag, allow_simulate_down).await {
        Ok(resp) => {
            state.cache.set(cache_key, &resp, 900); // 15-min cache
            (StatusCode::OK, Json(json!(resp)))
        }
        Err(e) => {
            warn!("GET /api/space-weather failed: {}", e);
            if let Some(stale) = state.cache.get_stale::<models::SpaceWeatherResponse>(cache_key) {
                return (StatusCode::OK, Json(json!(stale)));
            }
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "NOAA SWPC space weather feed is temporarily unavailable."})),
            )
        }
    }
}

async fn radar_meta_handler() -> impl IntoResponse {
    Json(json!({
        "sites": services::radar::radar_sites(),
        "products": services::radar::radar_products(),
        "mosaic_frames": services::radar::mosaic_frames(16),
        "mosaic_tile_template": "https://mesonet.agron.iastate.edu/cache/tile.py/1.0.0/{layer}/{z}/{x}/{y}.png"
    }))
}

async fn radar_nowcast_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::nowcast::fetch_radar_nowcast(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/radar/nowcast failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "AI Radar Nowcast is temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn goes_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::goes::fetch_goes_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/goes failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "GOES-19 satellite feed is temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn mrms_severe_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::s3_nwp::fetch_mrms_severe_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/mrms-severe failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "MRMS 1km severe radar feed temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn ecmwf_upper_air_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::s3_nwp::fetch_ecmwf_s3_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/ecmwf-upper-air failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "ECMWF IFS 0.25° upper-air feed temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn rrfs_3km_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::s3_nwp::fetch_rrfs_s3_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/rrfs-3km failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "NOAA RRFS 3km direct feed temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn ecmwf_aifs_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::s3_nwp::fetch_ecmwf_aifs_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/ecmwf-aifs failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "ECMWF AIFS 0.25° direct feed temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn ecmwf_aifs_ens_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::s3_nwp::fetch_ecmwf_aifs_ens_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/aifs-ens failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "ECMWF AIFS-ENS 0.25° direct feed temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn noaa_aigfs_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::s3_nwp::fetch_noaa_aigfs_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/aigfs failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "NOAA AIGFS 0.25° direct feed temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn noaa_aigefs_ens_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::s3_nwp::fetch_noaa_aigefs_ens_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/aigefs-ens failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "NOAA EAGLE AIGEFS 0.25° ensemble temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn noaa_nmme_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::s3_nwp::fetch_noaa_nmme_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/nmme failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "Official NOAA NMME seasonal guidance temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn hrrr_subhourly_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match services::s3_nwp::fetch_hrrr_subhf_snapshot(&state.cache, &state.cfg.data_dir).await {
        Ok(res) => (StatusCode::OK, Json(json!(res))).into_response(),
        Err(e) => {
            warn!("GET /api/hrrr-subhourly failed: {}", e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": "HRRR 15-min sub-hourly feed temporarily unavailable." })),
            )
                .into_response()
        }
    }
}

async fn radar_scans_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<RadarScansQuery>,
) -> impl IntoResponse {
    let raw_site = q.site.unwrap_or_else(|| "KLZK".into());
    let site = match services::radar::validate_site(&raw_site) {
        Ok(s) => s,
        Err(e) => {
            warn!("GET /api/radar/scans rejected invalid query (400): {}", e);
            return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()})));
        }
    };
    let frames = q.frames.unwrap_or(6).clamp(3, 16);
    let cache_key = format!("radar_scans:{}:{}", site, frames);

    if let Some(cached) = state.cache.get_fresh::<Value>(&cache_key) {
        return (StatusCode::OK, Json(cached));
    }

    match services::radar::list_level2_scans(&state.http, &site, frames).await {
        Ok(val) => {
            state.cache.set(&cache_key, &val, 90);
            (StatusCode::OK, Json(val))
        }
        Err(e) => {
            if let Some(stale) = state.cache.get_stale::<Value>(&cache_key) {
                warn!("GET /api/radar/scans?site={} upstream hiccup ({}); serving stale scan list.", site, e);
                return (StatusCode::OK, Json(stale));
            }
            warn!("GET /api/radar/scans?site={} returning 502 Bad Gateway: {}", site, e);
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "Live NEXRAD scan list is temporarily unavailable."})),
            )
        }
    }
}

async fn radar_sweep_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<RadarSweepQuery>,
) -> impl IntoResponse {
    let raw_site = q.site.unwrap_or_else(|| "KLZK".into());
    let site = match services::radar::validate_site(&raw_site) {
        Ok(s) => s,
        Err(e) => {
            warn!("GET /api/radar/sweep rejected invalid site (400): {}", e);
            return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()})));
        }
    };
    let raw_product = q.product.unwrap_or_else(|| "reflectivity".into());
    let product = match services::radar::validate_product(&raw_product) {
        Ok(p) => p,
        Err(e) => {
            warn!("GET /api/radar/sweep rejected invalid product (400): {}", e);
            return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()})));
        }
    };
    let tilt = q.tilt.unwrap_or(1).clamp(1, 14);
    let scan_key_owned = match q.scan_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(k) => match services::radar::validate_scan_key(&site, k) {
            Ok(valid) => Some(valid),
            Err(e) => {
                warn!("GET /api/radar/sweep rejected invalid/mismatched scan_key (400): {}", e);
                return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()})));
            }
        },
        None => None,
    };
    let scan_key = scan_key_owned.as_deref();

    // Pass live **current-hour** 0°C freezing-level altitude (km MSL) near the requested radar dome.
    // Needed by ZDR Column, QPE R(A), and Tornado Debris Signature (TDS) melting-layer gating.
    let frz_km_opt = if matches!(
        product.as_str(),
        "zdr_col" | "qpe_ra" | "cc" | "reflectivity" | "srv"
    ) {
        let (slat, slon) = services::radar::radar_sites()
            .into_iter()
            .find(|s| s.id.eq_ignore_ascii_case(&site))
            .map(|s| (s.lat, s.lon))
            .unwrap_or((34.8366, -92.2622));
        extract_current_radar_freezing_level_km(&state, slat, slon).map(|km| {
            // Quantize cc/reflectivity/srv to 0.5 km steps (PNG pixels are frz-invariant; only TDS gating uses frz_km)
            // to prevent unnecessary PNG disk/RAM cache thrashing while keeping zdr_col/qpe_ra at 0.1 km precision!
            if matches!(product.as_str(), "zdr_col" | "qpe_ra") {
                (km * 10.0).round() / 10.0
            } else {
                (km * 2.0).round() / 2.0
            }
        })
    } else {
        None
    };
    let tw_m10_km_opt = if matches!(product.as_str(), "zdr_col" | "reflectivity" | "srv") {
        let (raob_site, raob_elev_km) = match site.as_str() {
            "KSRX" | "KSGF" => ("KSGF", 0.39),
            "KSHV" | "KDGX" => ("KSHV", 0.08),
            _ => ("KLZK", 0.17),
        };
        let raob_m10 = state
            .cache
            .get_fresh::<services::raob::RaobSounding>(&format!("raob:v2:{}", raob_site))
            .or_else(|| {
                state
                    .cache
                    .get_stale_with_age::<services::raob::RaobSounding>(&format!("raob:v2:{}", raob_site))
                    .filter(|(_, age)| *age <= 43_200)
                    .map(|(v, _)| v)
            })
            .and_then(|r| r.wet_bulb_minus10_agl_ft)
            .map(|ft| ((ft as f64 * 0.0003048 + raob_elev_km) * 10.0).round() / 10.0);
        raob_m10.or_else(|| frz_km_opt.map(|fz| ((fz + 1.85).clamp(1.5, 9.5) * 10.0).round() / 10.0))
    } else {
        None
    };
    let mut frz_tag = frz_km_opt.map(|f| format!(":fz{:.1}", f)).unwrap_or_default();
    if product == "zdr_col" {
        if let Some(m10) = tw_m10_km_opt {
            frz_tag.push_str(&format!(":m{:.1}", m10));
        }
    }

    let cache_key = match scan_key {
        Some(k) => format!("radar:{}:{}:{}{}:{}", site, product, tilt, frz_tag, k),
        None => format!("radar:{}:{}:{}{}", site, product, tilt, frz_tag),
    };

    if let Some(cached) = state.cache.get_fresh::<Value>(&cache_key) {
        return (StatusCode::OK, Json(cached));
    }

    if !state.rate_limiter.check_and_record_with_trust(
        &headers,
        peer.ip(),
        has_valid_origin_secret(&state, &headers),
        "radar_sweep",
        20,
        60,
    ) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": "Too many radar render requests. Please wait a moment."})),
        );
    }

    let _permit = state.radar_sem.acquire().await;
    // Re-check cache after acquiring semaphore in case an identical concurrent request just completed
    if let Some(cached) = state.cache.get_fresh::<Value>(&cache_key) {
        return (StatusCode::OK, Json(cached));
    }

    match services::radar::render_level2_sweep(
        &state.cfg.data_dir,
        &site,
        &product,
        tilt,
        scan_key,
        frz_km_opt,
        tw_m10_km_opt,
    )
    .await
    {
        Ok(val) => {
            let ttl = if scan_key.is_some() { 7200 } else { 240 };
            state.cache.set(&cache_key, &val, ttl);
            (StatusCode::OK, Json(val))
        }
        Err(e) => {
            warn!(
                "GET /api/radar/sweep?site={}&product={}&tilt={} returning 502 Bad Gateway: {}",
                site, product, tilt, e
            );
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "Live NEXRAD sweep render failed. Please retry shortly."})),
            )
        }
    }
}

async fn read_safe_png_in_dir(root: &std::path::Path, filename: &str) -> std::io::Result<Vec<u8>> {
    let dir_meta = tokio::fs::symlink_metadata(root).await?;
    if !dir_meta.is_dir() || dir_meta.file_type().is_symlink() {
        return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "unsafe cache dir"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // Require non-group/world-writable dir to block /dev/shm symlink/drop-in attacks
        if dir_meta.mode() & 0o022 != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "insecure dir mode"));
        }
    }
    let candidate = root.join(filename);
    let f_meta = tokio::fs::symlink_metadata(&candidate).await?;
    if f_meta.file_type().is_symlink() || !f_meta.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "refusing symlink"));
    }
    let canon_root = tokio::fs::canonicalize(root).await?;
    let canon_file = tokio::fs::canonicalize(&candidate).await?;
    if !canon_file.starts_with(&canon_root) {
        return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "path escaped root"));
    }
    tokio::fs::read(&canon_file).await
}

async fn radar_image_handler(
    State(state): State<Arc<AppState>>,
    Path(filename): Path<String>,
) -> impl IntoResponse {
    if !services::radar::is_safe_png_filename(&filename) {
        return (StatusCode::BAD_REQUEST, "Invalid radar image name").into_response();
    }
    // Check user-private $XDG_RUNTIME_DIR tmpfs FIRST, then mode-verified /dev/shm fallback,
    // then persistent <data_dir>/radar_cache/images (refusing symlinks & path escapes everywhere).
    let mut read_res: std::io::Result<Vec<u8>> = Err(std::io::Error::new(std::io::ErrorKind::NotFound, "not found"));
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        let xdg_dir = PathBuf::from(xdg).join("heeler-radar-cache").join("images");
        if let Ok(b) = read_safe_png_in_dir(&xdg_dir, &filename).await {
            read_res = Ok(b);
        }
    }
    if read_res.is_err() {
        let shm_dir = PathBuf::from("/dev/shm/heeler-radar-cache/images");
        if let Ok(b) = read_safe_png_in_dir(&shm_dir, &filename).await {
            read_res = Ok(b);
        }
    }
    if read_res.is_err() {
        let disk_dir = PathBuf::from(&state.cfg.data_dir).join("radar_cache").join("images");
        read_res = read_safe_png_in_dir(&disk_dir, &filename).await;
    }
    match read_res {
        Ok(bytes) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "image/png"),
                (header::CACHE_CONTROL, "public, max-age=3600, immutable"),
            ],
            bytes,
        )
            .into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "Radar sweep image not found").into_response(),
    }
}

async fn get_cached_scorecard(state: &AppState) -> models::VerificationScorecard {
    const KEY: &str = "verification_scorecard_api:v1";
    if let Some(cached) = state.cache.get_fresh::<models::VerificationScorecard>(KEY) {
        return cached;
    }
    let last_ver_run = state
        .last_verification_run
        .read()
        .ok()
        .and_then(|g| g.clone());
    let scorecard = state.cache.compute_verification_scorecard(
        30,
        services::verification::VERIFICATION_HUB_IDS.len(),
        last_ver_run,
    );
    state.cache.set(KEY, &scorecard, 300);
    scorecard
}

async fn verification_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(get_cached_scorecard(&state).await)
}

async fn storm_verification_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    const KEY: &str = "storm_verification_api:v1";
    if let Some(cached) = state.cache.get_fresh::<Value>(KEY) {
        return Json(cached);
    }
    let val = json!(state.cache.compute_storm_verification_scorecard(60));
    state.cache.set(KEY, &val, 300);
    Json(val)
}

async fn about_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let (ollama_online, active_models) = get_cached_ollama_health(&state).await;
    let scorecard = get_cached_scorecard(&state).await;
    Json(AboutResponse {
        project_name: "Heeler Weather Network".into(),
        domain_description: "Independent AI-calibrated probabilistic forecasting for Arkansas plus a 20-mile active border warning buffer, backed by a 100–125 mile 360° forecast model anchor ring (MO, TN, MS, LA, TX, OK).".into(),
        ollama_online,
        active_models,
        failover_ready: true,
        archived_forecasts: state.cache.archived_count(),
        donation_url: state.cfg.donation_url.clone(),
        disclaimer: "Heeler Weather Network provides independent Arkansas weather guidance combining official NOAA/NWS data, 10 global and storm-scale weather models, live Arkansas weather stations, and custom AI calibration. For life-safety decisions during tornadoes, flash floods, or severe weather, always follow official National Weather Service warnings and local emergency management.".into(),
        data_sources: vec![
            "NOAA / National Weather Service (api.weather.gov — 6 bordering WFOs: LZK, TSA, MEG, SHV, JAN, SGF + IBW Emergency/PDS alerts, WPC HeatRisk, physics-based Liljegren WBGT & zero-quota gridpoint/QPF backup)".into(),
            "Direct Zero-Quota Operational Open-Data Feeds (AWS S3 / NOMADS / DWD Open Data v1 / ECCC MSC Datamart / CPC NMME / ECMWF Open Data): NOAA NBM v5.1 2.5 km (true 12-hour continuous TMAX/TMIN, p10/p90 spread, PoP12, probabilistic FICEAC ice/PTYPE/SNOWLR & hourly 2.5 km curves), NOAA HRRR 3 km (hourly surface + MLCAPE/MLCIN, SRH, exact 0–3 km & 0–1 km shear, SHERBS3, 0–6 km shear, STP/SCP, winter p-type, HRRR-Smoke, 3 km snowpack SNOD & topsoil moisture MSTAV), NOAA HRRR 15-Minute Sub-Hourly wrfsubhf, Operational NOAA RRFS v1 3 km CONUS (84h via AWS s3://noaa-rrfs-ops-pds), ECMWF IFS 0.1° (~9 km) Open Data (925/850/700/500 hPa Birk wet-bulb warm-nose profiles, exact 0–3 km shear, 700 hPa omega ascent, 850 hPa LLJ, 700–500 hPa EML lapse rates & PWAT), ECMWF AIFS v2 & AIFS-ENS v2 Open Data, Operational NOAA AIGFS v1.1 & 31-Member EAGLE AIGEFS / 62-Member HGEFS, Direct DWD Open Data v1 (ICON 13 km + 40-Member ICON-EPS 20 km), Direct ECCC MSC Datamart (RDPS 10 km + GDPS 15 km + 21-Member GEPS), Operational NOAA GEFS v12 Days 4–8 Ensemble Features, Hindcast-Debiased NOAA NMME Seasonal Multi-Model Ensemble, NOAA RTMA 2.5 km & Unconstrained NOAA URMA 2.5 km Reference Analysis (16,384-pixel statewide spatial verification), live 2-minute NSSL MRMS 1 km Severe + Dual-Pol PrecipRate + 24h Gauge-Corrected QPE Pass2 + 1 km NSSL FLASH, and live 2-minute NOAA/CIMSS ProbSevere v3".into(),
            "Native 3 km NOAA REFS v1.0 (14-Member Time-Lagged CONUS Storm-Scale Ensemble: 1 RRFS det + 5 fresh RRFS ens + 6 6h-lagged RRFS + 2 HRRR, 60-hour horizon via AWS s3://noaa-rrfs-ops-pds + NOMADS fallback, replacing HREF/SREF): 2–5 km Updraft Helicity supercell rotation swaths (MXUPHL >25/>75/>150 m²/s²), Official Flash Flood & Intense Rainfall Index (FFRI/PPFFG), Localized Probability-Matched Mean (LPMM) QPF, 3 km storm cores (>50 dBZ), CAPE/Helicity & heavy rain/snow bands".into(),
            "10-Model Physics + Dual-AI Hybrid (NOAA NBM v5.1 2.5km, standalone NOAA HRRR 3km, NOAA RRFS v1 3km CONUS, ECMWF IFS 9km, ECMWF AIFS v2, NOAA GFS, Direct DWD ICON 13km, Direct ECCC RDPS 10km + GDPS 15km, UK Met Office PoP/Precip & NOAA AIGFS v1.1/AIGEFS) anchored by deduplicated Direct AWS S3 NBM v5.1 12h TMAX/TMIN, Low-specific Arkansas nocturnal inversion priors, Modeled 1D METRo Implicit Crank–Nicolson Bridge-Deck ([0.14 m steel-girder, 0.18 m reference slab, 0.24 m concrete-girder] envelope) & Highway Asphalt Roadbed (0.56 m 3-layer column anchored to live NOAA USCRN Batesville 50 cm subsurface thermistors & verified against NIST IR skin temperatures) Pavement Solver, Phase 1 Custom Arkansas Hybrid Multi-Horizon ML-MOS v9 + Ranjan & Gneiting (2010) Log-Odds Extremized PoP + CORP PAV + Scheuerer & Hamill (2015) CSGD Sub-Grid Probabilistic Rainfall (31-feature Sub-Daily Pre-Dawn Radiative-Decoupling & Evening-Fropa Daily Low Head + 7 permanently quarantined spatial-holdout airports + 4-Season Mondrian Scaled CQR-r + online Conformal PID / AgACI + calibrated point probabilities >=0.01\"..>=2.00\") + Explicit Multi-Model [t10, t50, t90] Hazard Arrival-Time Quantiles + Front-Aware Hours 0–12 Kalman Bias Persistence, Full 243-Member Sampled 5-Center Dual-AI Grand Ensembles with Exact CDF-Space Mixture Pooling & Ashman's D Bimodal Frontal-Split Detection (51 ECMWF IFS-ENS + 51 ECMWF AIFS-ENS + 31 NOAA GEFS + 31 NOAA AI-GEFS + 18 UKMO + 40/40 DWD ICON-EPS + 21/21 ECCC GEPS on Days 0–5/7; 203-member 4-center pool on Days 8–14), 3-Model Dual-AI 500mb/850mb Upper-Air Steering Blend, Hindcast-Debiased NOAA NMME + ECMWF EC46/SEAS5 1-Month & 3-Month Seasonal Ensembles + Open-Meteo, NWS & MET Norway Global ECMWF multi-tier backups (zero backup sources removed)".into(),
            "Phase 2 Custom Arkansas Neural-Kernel 3D Terrain Kriging v5 Microclimate Model (PyTorch GPU -> <25 µs Pure Rust; trained on 487,433 3-year hourly observations across 40 Arkansas ASOS/AWOS stations + 1 km USGS 3DEP DEM; adapts 3D Matérn-3/2 along/cross-wind, elevation, ridge-barrier & cold-drainage covariance to live weather regimes — reducing unseen holdout MAE vs. raw IDW and IDW+Topo on 8 completely unseen Arkansas stations including nocturnal radiative inversions)".into(),
            "Phase 3 v4 Custom Heeler AI 0–2 Hour 90-Day Multi-Season 3-Model Ensemble Multi-Sensor Storm Nowcaster + LINDA-P Flow-Aligned Anisotropic Stochastic Exceedance + Calibrated 18-Feature GOES-19 Boundary-Layer Pre-Radar Convective Initiation v2 + Dual-Pol MRMS PrecipRate QPF (semi-Lagrangian optical-flow warp + GOES-19 IR/GLM multi-scale residual fusion ensemble + Pulkkinen et al. 2019/2021 LINDA-P P(Z>=35/45 dBZ) exceedance swaths + Mecikalski & Bedka 2006 / Banacos & Schultz 2005 pre-radar storm-initiation detector coupling RTMA/HRRR moisture flux convergence, |∇θe|, dewpoint depression & std(Tb13) across 13.7M Arkansas cumulus tiles; unseen test metrics: Composite CSI 0.3850, CSI≥20 0.6506, CSI≥35 0.3251, LINDA-P BSS +32.0% / AUC 0.9552, Pre-Radar CI v2 ROC-AUC 0.8015 / PR-AUC 0.1678)".into(),
            "NOAA Storm Prediction Center (SPC Day 1–3 Convective Outlooks incl. March 2026 CIG1–3 & 75%/90% Wind Tiers + Day 3 cigprob, Live Mesoscale Discussions, Day 4–8 Extended Severe Outlooks paired with population-debiased Arkansas Severe ML v6 [5-year HRRR v4 era 2021–2025 + nocturnal 06Z/09Z HRRR + DCAPE/QLCS Rear-Inflow-Jet/SHERBS3 HSLC predictors + MRMS MESH & convective-gated RotationTrack + 14-member 3 km REFS fusion; unseen 2025 holdout AUC 0.919 Wind / 0.925 Hail / 0.924 Combined / 0.988 Sig-Tornado] + 26-Year Frozen-Physics GEFS v12 Days 4–8 Severe ML v2 [2000–2025 reforecast+operational; unseen 2025 AUC 0.862 / LSR 0.880 / BSS +0.149], Day 1–2 Fire Weather Outlooks & Local Storm Reports)".into(),
            "NOAA Weather Prediction Center (WPC Day 1–3 Excessive Rainfall Flash Flood Outlooks, 7-Day HeatRisk v2 & Winter Storm Severity Index WSSI), NOAA Climate Prediction Center (CPC Live 14-Day AO/NAO/PNA Teleconnections, 6–10 Day, 8–14 Day, Week 3–4, 1-Month & 3-Month Seasonal Outlooks & Live Pacific ENSO ONI), U.S. Public-Domain NOAA PSL Convective ROMI MJO Index (Kiladis et al. 2014), and 30-Year 1991–2020 ERA5-Standardized 10/100/150 hPa Stratospheric Polar Vortex SSW Coupling".into(),
            "NOAA Space Weather Prediction Center (SWPC — Live G/R/S Geomagnetic, Radio Blackout & Solar Radiation Scales, 1-min & 3-day Kp Index, Operational NOAA SOLAR-1 (SWFO-L1) / DSCOVR / ACE L1 Solar Wind & Propagated 1-Hr Earth-Arrival Telemetry, GOES-19 X-Ray Flare Flux, OVATION Aurora Oval & GOES-19 SUVI Solar Imagery powering the Arkansas Space Weather, Aurora, Interactive Star Dome, 7-Day Moon Phase Calendar & 13-Shower Meteor Forecast)".into(),
            "NOAA GOES-19 (GOES-East) Geostationary Satellite (AWS Open Data — 5-minute 2 km Band 13 Clean IR cloud tops, Calibrated 18-Feature Boundary-Layer Pre-Radar Convective Initiation v2 (15–60 min storm formation before 20 dBZ radar echo, ROC-AUC 0.8015), Band 7/13 Fog & Low-Stratus BTD, 0.5 km Daytime Visible, 20-second GLM Total Lightning & Schultz 2-sigma storm-object Lightning-Jump detector, and persistence-gated ABI-L2-FDCC Active Wildfire Hotspots)".into(),
            "NOAA NEXRAD Level II Super-Resolution Radar (AWS Open Data s3://unidata-nexrad-level2 — KLZK, KSRX, KNQA, KSHV, KSGF, KPAH, KDGX with live 4/3-Earth beam height HUD, Ryzhkov et al. 2016 360° Azimuthal Quasi-Vertical Profile QVP Melting-Layer Bright-Band Height & Descent-Rate Collapse Tracker, 0°C/-10°C Wet-Bulb Isotherm-Anchored 3D ZDR Column Depth, split-cut velocity dealiasing, Hybrid R(A)/R(KDP) QPE & automated TDS diagnostics)".into(),
            "NOAA National Water Prediction Service (NWPS v1 — Live Arkansas & border river flood stage gauges) & NOAA NSSL FLASH 1 km Flash-Flood Guidance".into(),
            "U.S. EPA AirNow / Arkansas DEQ (Primary official ground-monitor US AQI, Open-Meteo CAMS backup) & U.S. EPA Envirofacts Hourly UV Index".into(),
            "Iowa Environmental Mesonet (IEM), NOAA MRMS 1 km Multi-Sensor QPE & Multi-Network Arkansas Ground Truth — 5-Minute Live 110+ Station ASOS/AWOS Mesh, 37 Official ARDOT RWIS Highway Weather Stations, NOAA NCEI USCRN Batesville Research Station, Twice-Daily Live KLZK/KSGF/KSHV Weather Balloon Soundings (RAOB) & Audited Arkansas CWOP Citizen Stations (strict 6-gate automated spatial/dewpoint/model QC, RTMA 2.5km terrain prior, graduated 4–15 mi terrain blending & FAA-only wind protection), Immutable Rolling 30-Day Daily, Hourly, CRPS/twCRPS, CORP PAV, Matched Diebold-Mariano & Severe Storm/MRMS Rainfall Verification Archive & Backup Storm-Based Warnings Mirror".into(),
            "U.S. Drought Monitor (NDMC / drought.gov), 3-Tier Flash Drought Early Warning (HRRR 3 km Topsoil + NSSL FLASH 1 km CREST Soil Saturation + Live ASOS VPD) & Arkansas Department of Agriculture — Forestry Division (Wildfire Danger, Fuel-Gated HDW & County Burn Bans)".into(),
            "OpenStreetMap (ODbL 1.0) Basemaps, U.S. Census TIGER/Line Boundaries & 100% FOSS RFC 8291/8292 Web Push Alerts (zero ad/tracking SDKs)".into(),
            "Local FOSS Meteorologist LLMs (Ollama MIT on Fedora 45: custom QLoRA fine-tuned heeler-met:14b-v6 Q8_0 primary across 6× parallel GPU slots + dedicated heeler-met-surge:7b-v4 Q6_K across 4× storm-surge overflow slots — 10 concurrent GPU AI slots total with strict JSON Schema enforcement, active-warning life-safety false-reassurance guardrails, all 7 bordering Arkansas WFO AFDs, SPC MDs, 50 curated playbooks & KLZK/KSGF/KSHV RAOB soundings, verified at 97.2% closed-book / 98.6% RAG on 14B and 95.8% on 7B across our 72-case Arkansas meteorological eval suite with 0 CJK leaks & 0 JSON errors, plus gemma4:26b, qwen3.6:35b & qwen3.5:4b automatic failover) — 100% Autonomous 24/7 Scheduler".into(),
        ],
        verification: Some(scorecard),
    })
}

async fn snapshot_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let (ollama_online, _) = get_cached_ollama_health(&state).await;
    let last_refresh = state.last_auto_refresh.read().ok().and_then(|g| g.clone());
    Json(json!({
        "generated_at": Utc::now().to_rfc3339(),
        "ollama_online": ollama_online,
        "last_auto_refresh": last_refresh,
        "archived_forecasts": state.cache.archived_count(),
        "default_location": config::DEFAULT_LOCATION_ID
    }))
}

fn sanitize_field(raw: Option<String>, max_chars: usize) -> String {
    raw.unwrap_or_default()
        .trim()
        .chars()
        .take(max_chars)
        .collect()
}

async fn feedback_submit_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(payload): Json<FeedbackSubmitPayload>,
) -> impl IntoResponse {
    // Silently drop automated bot submissions that filled the hidden honeypot field
    if let Some(hp) = payload.website.as_deref() {
        if !hp.trim().is_empty() {
            return (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "id": 0,
                    "received_at": Utc::now().to_rfc3339()
                })),
            );
        }
    }

    let message: String = payload.message.trim().chars().take(2500).collect();
    if message.chars().count() < 5 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Please enter at least 5 characters for your suggestion or feedback."
            })),
        );
    }

    let raw_cat = payload
        .category
        .unwrap_or_else(|| "suggestion".into())
        .trim()
        .to_ascii_lowercase();
    let category = match raw_cat.as_str() {
        "suggestion" | "bug" | "forecast_accuracy" | "radar_map" | "general" => raw_cat,
        _ => "general".to_string(),
    };

    // Zero-Tracker compliant rate limit: max 5 feedback submissions per 15 min via salted in-memory hash
    if !state.rate_limiter.check_and_record_with_trust(
        &headers,
        peer.ip(),
        has_valid_origin_secret(&state, &headers),
        "feedback",
        5,
        900,
    ) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({
                "ok": false,
                "error": "You have sent several feedback messages recently. Please wait a few minutes or email admin@heelerwn.com."
            })),
        );
    }

    let name = sanitize_field(payload.name, 80);
    let contact = sanitize_field(payload.contact, 120);
    let location = sanitize_field(payload.location, 80);
    let client_app = sanitize_field(payload.client_app, 32);
    let client_app = if client_app.is_empty() {
        "web".to_string()
    } else {
        client_app
    };

    match state.cache.insert_feedback(
        &category,
        &name,
        &contact,
        &location,
        &message,
        "", // Zero-Tracker policy: never persist raw client IPs to SQLite
        &client_app,
    ) {
        Ok((id, received_at)) => {
            info!(
                "New user feedback #{} received (category={}, location={}, client={})",
                id, category, location, client_app
            );
            (
                StatusCode::CREATED,
                Json(json!({
                    "ok": true,
                    "id": id,
                    "received_at": received_at
                })),
            )
        }
        Err(e) => {
            warn!("Failed to store feedback submission: {}", e);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "ok": false,
                    "error": "Could not save feedback right now. Please try again or email admin@heelerwn.com."
                })),
            )
        }
    }
}

async fn admin_feedback_list_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> impl IntoResponse {
    // Strict authenticated local-only guard: loopback peer, non-proxied, loopback Host, safe Sec-Fetch-Site, AND constant-time admin token
    if !is_authorized_local_admin(&state, peer.ip(), &headers) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "Localhost admin token required" })),
        );
    }
    let items = state.cache.list_recent_feedback(100);
    (
        StatusCode::OK,
        Json(json!({
            "count": items.len(),
            "submissions": items
        })),
    )
}

async fn ping_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> impl IntoResponse {
    // Rate-limit anonymous pings (120/min per salted IP) to prevent synthetic traffic floods
    if !state.rate_limiter.check_and_record_with_trust(
        &headers,
        peer.ip(),
        has_valid_origin_secret(&state, &headers),
        "ping",
        120,
        60,
    ) {
        return StatusCode::NO_CONTENT;
    }
    // Accept both application/json (fetch) and text/plain (navigator.sendBeacon on tab close)
    if body.len() > 2048 {
        return StatusCode::NO_CONTENT;
    }
    let Ok(payload) = serde_json::from_slice::<TrafficPingPayload>(&body) else {
        return StatusCode::NO_CONTENT;
    };
    let sid = payload.sid.trim();
    if sid.len() < 6 || sid.len() > 48 || !sid.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        return StatusCode::NO_CONTENT;
    }
    let tab = match payload.tab.as_deref().unwrap_or("home") {
        "home" | "precip" | "severe" | "longrange" | "drought" | "wildfire" | "spaceweather" | "about" | "learn" | "feedback" | "santa" => {
            payload.tab.as_deref().unwrap_or("home")
        }
        _ => "home",
    };
    let client = match payload.client.as_deref().unwrap_or("desktop_web") {
        "desktop_web" | "mobile_web" | "pwa" | "desktop_app" => {
            payload.client.as_deref().unwrap_or("desktop_web")
        }
        _ => "desktop_web",
    };
    let to_persist = if let Ok(mut tr) = state.traffic.write() {
        tr.record_ping(
            sid,
            payload.tid.as_deref(),
            tab,
            client,
            payload.visible,
            payload.leaving,
            Utc::now().timestamp(),
        )
    } else {
        None
    };
    if let Some((rec, seen_sids)) = to_persist {
        state.cache.upsert_traffic_daily(&rec);
        let seen_key = format!("traffic:seen_sids:{}", rec.date);
        state.cache.set(&seen_key, &seen_sids, 93_600);
    }
    StatusCode::NO_CONTENT
}

async fn admin_traffic_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> impl IntoResponse {
    // Strict authenticated local-only guard: loopback peer, non-proxied, loopback Host, safe Sec-Fetch-Site, AND constant-time admin token
    if !is_authorized_local_admin(&state, peer.ip(), &headers) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "Localhost admin token required" })),
        );
    }
    let recent_days = state.cache.list_recent_traffic_days(7);
    let snap = state
        .traffic
        .write()
        .map(|mut tr| tr.snapshot(Utc::now().timestamp(), recent_days))
        .unwrap_or_else(|_| json!({ "active_now": 0, "looking_now": 0, "active_15m": 0, "active_1h": 0, "today_unique": 0 }));
    (StatusCode::OK, Json(snap))
}

async fn push_vapid_key_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        StatusCode::OK,
        Json(json!({
            "public_key": state.vapid.public_key_b64,
            "subscribers": state.cache.push_subscription_count()
        })),
    )
}

async fn push_subscribe_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(payload): Json<PushSubscribePayload>,
) -> impl IntoResponse {
    if !state.rate_limiter.check_and_record_with_trust(
        &headers,
        peer.ip(),
        has_valid_origin_secret(&state, &headers),
        "push_sub",
        15,
        900,
    ) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({ "ok": false, "error": "Too many subscription updates. Please wait a few minutes." })),
        );
    }
    let endpoint = payload.endpoint.trim().to_string();
    let p256dh = payload.keys.p256dh.trim().to_string();
    let auth = payload.keys.auth.trim().to_string();
    if let Err(e) = services::webpush::validate_push_subscription(&endpoint, &p256dh, &auth) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": format!("Invalid push subscription: {}", e) })),
        );
    }
    if state.cache.get_push_subscription(&endpoint).is_none()
        && state.cache.push_subscription_count() >= 5000
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "ok": false, "error": "Push subscription capacity reached." })),
        );
    }

    let raw_county = sanitize_place_label(payload.county.as_deref()).unwrap_or_default();
    let county_lc = raw_county.to_ascii_lowercase();
    let county = if county_lc.ends_with(" county") {
        raw_county[..raw_county.len() - " county".len()].trim().to_string()
    } else if county_lc.ends_with(" parish") {
        raw_county[..raw_county.len() - " parish".len()].trim().to_string()
    } else {
        raw_county
    };
    let explicit_state = payload
        .state
        .as_deref()
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| s.len() == 2 && s.chars().all(|c| c.is_ascii_alphabetic()));
    let mut location_name = sanitize_place_label(payload.location_name.as_deref()).unwrap_or_default();
    if location_name.is_empty() {
        let st = explicit_state.as_deref().unwrap_or("AR");
        location_name = format!("{}, {}", if county.is_empty() { "Beebe" } else { &county }, st);
    } else if let Some(ref st) = explicit_state {
        if !location_name.contains(',') {
            // Strip any accidental trailing " ST" before appending ", ST" (prevents "Beebe AR, AR")
            let suffix = format!(" {}", st);
            if location_name.to_ascii_uppercase().ends_with(&suffix) && location_name.len() > suffix.len() {
                location_name.truncate(location_name.len() - suffix.len());
                location_name = location_name.trim().to_string();
            }
            location_name = format!("{}, {}", location_name, st);
        }
    }
    let raw_scope = payload
        .alert_scope
        .unwrap_or_else(|| "county_only".into())
        .trim()
        .to_ascii_lowercase();
    let alert_scope = if raw_scope == "statewide_severe" {
        "statewide_severe".to_string()
    } else {
        "county_only".to_string()
    };

    let sub = services::webpush::PushSubscriptionRecord {
        endpoint,
        p256dh,
        auth,
        county: if county.is_empty() { "White".into() } else { county },
        location_name: if location_name.is_empty() {
            "Beebe, AR".into()
        } else {
            location_name
        },
        alert_scope,
    };

    match state.cache.upsert_push_subscription(&sub) {
        Ok(()) => {
            info!(
                "Web Push subscriber saved (county={}, scope={}, total={})",
                sub.county,
                sub.alert_scope,
                state.cache.push_subscription_count()
            );
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "county": sub.county,
                    "alert_scope": sub.alert_scope
                })),
            )
        }
        Err(e) => {
            warn!("Failed to store push subscription: {}", e);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": "Could not save push subscription." })),
            )
        }
    }
}

async fn push_unsubscribe_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(payload): Json<PushEndpointPayload>,
) -> impl IntoResponse {
    if !state.rate_limiter.check_and_record_with_trust(
        &headers,
        peer.ip(),
        has_valid_origin_secret(&state, &headers),
        "push_unsub",
        20,
        900,
    ) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({ "ok": false, "error": "Too many unsubscribe requests. Please wait a moment." })),
        );
    }
    let removed = state.cache.delete_push_subscription(payload.endpoint.trim());
    (StatusCode::OK, Json(json!({ "ok": true, "removed": removed })))
}

async fn push_test_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(payload): Json<PushEndpointPayload>,
) -> impl IntoResponse {
    if !state.rate_limiter.check_and_record_with_trust(
        &headers,
        peer.ip(),
        has_valid_origin_secret(&state, &headers),
        "push_test",
        5,
        900,
    ) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({ "ok": false, "error": "Please wait a few minutes before sending another test alert." })),
        );
    }
    let Some(sub) = state.cache.get_push_subscription(payload.endpoint.trim()) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "Push subscription not found. Enable alerts first." })),
        );
    };

    let sub_state = extract_push_sub_state(&sub.location_name);
    let unit_short = if sub_state == "LA" { "Parish" } else { "Co." };
    let unit_long = if sub_state == "LA" { "Parish" } else { "County" };
    let scope_note = if sub.alert_scope == "statewide_severe" {
        format!("All Arkansas Severe Warnings + {} {}, {}", sub.county, unit_short, sub_state)
    } else {
        format!("{} {}, {} Warnings & Watches", sub.county, unit_long, sub_state)
    };
    let msg = json!({
        "title": "Heeler Weather — Test Alert Active",
        "body": format!("Lock-screen severe weather alerts are active for {} ({}).", sub.location_name, scope_note),
        "tag": "heeler-test-alert",
        "url": "/",
        "urgent": false
    });

    match services::webpush::send_webpush(&state.http, &state.vapid, &sub, &msg, "high").await {
        services::webpush::PushSendOutcome::Delivered => {
            (StatusCode::OK, Json(json!({ "ok": true, "status": "delivered" })))
        }
        services::webpush::PushSendOutcome::Gone => {
            state.cache.delete_push_subscription(&sub.endpoint);
            (
                StatusCode::GONE,
                Json(json!({ "ok": false, "error": "Subscription expired on browser push service. Please re-enable alerts." })),
            )
        }
        services::webpush::PushSendOutcome::Failed => {
            warn!("POST /api/push/test returning 502 Bad Gateway: push endpoint rejected test notification");
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "ok": false, "error": "Push service temporarily rejected delivery. Try again in a moment." })),
            )
        }
    }
}

/// Extracts 2-letter US state code from a Web Push subscriber's `location_name` (e.g. `"Shreveport, LA"` -> `"LA"`).
fn extract_push_sub_state(location_name: &str) -> String {
    if let Some((_, tail)) = location_name.rsplit_once(',') {
        let st = tail.trim().to_ascii_uppercase();
        if st.len() == 2 && st.chars().all(|c| c.is_ascii_alphabetic()) {
            return st;
        }
    }
    "AR".to_string()
}

/// Resolves exact NWS WFO (`LZK`/`TSA`/`MEG`/`SHV`/`JAN`/`SGF`/`PAH`) for a subscriber's county + state.
fn resolve_push_sub_wfo(county: &str, state: &str) -> &'static str {
    let target_c = services::nws::normalize_county_token(county);
    for loc in domain_locations() {
        if loc.state.eq_ignore_ascii_case(state)
            && services::nws::normalize_county_token(&loc.county) == target_c
        {
            return match loc.wfo.as_str() {
                "TSA" => "TSA",
                "MEG" => "MEG",
                "SHV" => "SHV",
                "JAN" => "JAN",
                "SGF" => "SGF",
                "PAH" => "PAH",
                _ => "LZK",
            };
        }
    }
    match state {
        "LA" | "TX" => "SHV",
        "OK" => "TSA",
        "TN" | "MS" => "MEG",
        "MO" => "SGF",
        _ => "LZK",
    }
}

/// Word-boundary county matcher so "White" matches "White, AR" / "White County"
/// without false-matching unrelated substrings like "Whitehall".
#[cfg(test)]
fn area_matches_county(area_desc: &str, county: &str) -> bool {
    let needle = county
        .trim()
        .to_ascii_lowercase()
        .trim_end_matches(" county")
        .trim()
        .to_string();
    if needle.is_empty() {
        return false;
    }
    let hay = area_desc.to_lowercase();
    let mut start = 0;
    while let Some(pos) = hay[start..].find(&needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let left_ok = hay[..abs].chars().next_back().map(|c| !c.is_alphanumeric()).unwrap_or(true);
        let right_ok = hay[end..].chars().next().map(|c| !c.is_alphanumeric()).unwrap_or(true);
        if left_ok && right_ok {
            return true;
        }
        // Advance safely by full UTF-8 character width to prevent multi-byte char-boundary panics
        let step = hay[abs..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        start = abs + step;
    }
    false
}

/// Autonomous 90-second Web Push dispatcher for Arkansas severe weather warnings.
/// Reuses the shared 90s SQLite alerts cache (zero extra NWS calls) and consumes zero
/// network/CPU when there are no active subscribers.
fn spawn_push_alert_dispatcher(state: Arc<AppState>) {
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(15)).await;
        let default_loc = find_location(Some("beebe-ar"));

        loop {
            let subs = state.cache.list_push_subscriptions();
            if !subs.is_empty() {
                let alerts = get_cached_domain_alerts(&state, &default_loc).await;
                let sem = Arc::new(tokio::sync::Semaphore::new(16));
                let mut tasks = tokio::task::JoinSet::new();

                for alert in &alerts {
                    let is_severe =
                        services::webpush::is_high_priority_push_event(&alert.event, &alert.severity);
                    let ev_lc = alert.event.to_ascii_lowercase();
                    let is_watch_or_warn = ev_lc.contains("warning") || ev_lc.contains("watch");
                    let is_iem_backup_tornado = alert.id.starts_with("iem-sbw-")
                        && ev_lc.contains("tornado warning");

                    for sub in &subs {
                        let sub_state = extract_push_sub_state(&sub.location_name);
                        let sub_wfo = resolve_push_sub_wfo(&sub.county, &sub_state);
                        let matches_county = services::nws::alert_matches_location(
                            &alert.area_desc,
                            &alert.sender_name,
                            &alert.ugc_codes,
                            &sub.county,
                            &sub_state,
                            "",
                            sub_wfo,
                        );

                        let should_send = if sub.alert_scope == "statewide_severe" {
                            is_severe || is_iem_backup_tornado || (matches_county && is_watch_or_warn)
                        } else {
                            matches_county && (is_severe || is_watch_or_warn || is_iem_backup_tornado)
                        };

                        if !should_send {
                            continue;
                        }
                        if state.cache.was_push_alert_sent(&alert.id, &sub.endpoint) {
                            continue;
                        }

                        let unit_short = if sub_state == "LA" { "Parish" } else { "Co." };
                        let is_ar_alert = alert.ugc_codes.iter().any(|u| u.starts_with("AR"))
                            || alert.area_desc.contains(", AR")
                            || alert.area_desc.ends_with(" AR")
                            || alert.sender_name.contains("Little Rock");
                        let title = if matches_county {
                            format!("⚠ {} — {} {}, {}", alert.event, sub.county, unit_short, sub_state)
                        } else if is_ar_alert {
                            format!("⚠ {} (Arkansas)", alert.event)
                        } else {
                            format!("⚠ {} (AR Border Region)", alert.event)
                        };
                        let area_short: String = if alert.area_desc.chars().count() > 140 {
                            format!("{}…", alert.area_desc.chars().take(140).collect::<String>())
                        } else {
                            alert.area_desc.clone()
                        };
                        let body = if !alert.headline.is_empty() {
                            format!("{} · Areas: {}", alert.headline, area_short)
                        } else {
                            format!("Affected areas: {}", area_short)
                        };

                        let payload = json!({
                            "title": title,
                            "body": body,
                            "tag": alert.id,
                            "url": "/?tab=home",
                            "urgent": is_severe
                        });

                        let st = Arc::clone(&state);
                        let permit_sem = Arc::clone(&sem);
                        let sub_owned = sub.clone();
                        let alert_id = alert.id.clone();
                        let urgency = if is_severe { "high" } else { "normal" };
                        tasks.spawn(async move {
                            let Ok(_permit) = permit_sem.acquire_owned().await else {
                                return;
                            };
                            match services::webpush::send_webpush(
                                &st.http,
                                &st.vapid,
                                &sub_owned,
                                &payload,
                                urgency,
                            )
                            .await
                            {
                                services::webpush::PushSendOutcome::Delivered => {
                                    st.cache.mark_push_alert_sent(&alert_id, &sub_owned.endpoint);
                                }
                                services::webpush::PushSendOutcome::Gone => {
                                    st.cache.delete_push_subscription(&sub_owned.endpoint);
                                }
                                services::webpush::PushSendOutcome::Failed => {}
                            }
                        });
                    }
                }
                while tasks.join_next().await.is_some() {}
            }
            tokio::time::sleep(Duration::from_secs(90)).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn county_word_boundary_matching_works() {
        assert!(area_matches_county("White, AR; Lonoke, AR", "White"));
        assert!(area_matches_county("White, AR; Lonoke, AR", "White County"));
        assert!(!area_matches_county("Whitehall, AR; Jefferson, AR", "White"));
        assert!(area_matches_county("Pulaski County", "Pulaski"));
        assert!(!area_matches_county("Pulaski County", ""));
        // Regression test: multi-byte UTF-8 input must never trigger char-boundary panic
        assert!(!area_matches_county("ééhall, AR", "é"));
        assert!(area_matches_county("ééhall; White, AR", "White"));
    }

    #[test]
    fn extended_model_agreement_handles_marginal_probabilities_without_panic() {
        let (conf, summary) = classify_extended_model_agreement(Some(7), Some(6), Some(0));
        assert_eq!(conf, "Moderate");
        assert!(summary.contains("Euro IFS 7%"));
    }

    #[test]
    fn live_obs_overlay_refreshes_stale_temp_and_feels_like_without_regressing() {
        let mut home = HomeResponse {
            meta: FailoverMeta {
                source_mode: "heeler_ai".into(),
                ai_active: true,
                ai_model: Some("gemma4:26b".into()),
                fallback_reason: None,
                generated_at: "2026-12-15T03:10:00Z".into(),
                models_used: vec![],
            },
            location: find_location(Some("beebe-ar")),
            current: models::CurrentConditions {
                temp_f: 35.6,
                feels_like_f: 30.7,
                humidity_pct: 80,
                dewpoint_f: 30.0,
                wind_mph: 5.0,
                wind_dir: "N".into(),
                condition: "Clear".into(),
                uv_index: 0.0,
                observation_station: "KSRC".into(),
                observed_at: Some("2026-12-15T02:45:00Z".into()),
                heat_risk_level: None,
                heat_risk_label: None,
                wbgt_f: None,
                wbgt_source: None,
                ehf_c2: None,
                ehf_label: None,
                heat_risk_7d: None,
                pressure_inhg: Some(30.12),
                pressure_hpa: Some(1020.0),
                pressure_trend: Some("Steady".into()),
                visibility_mi: None,
                freezing_fog_pct: None,
                freezing_fog_label: None,
            },
            today: models::DailyForecast {
                date: "2026-12-14".into(),
                day_label: "Today".into(),
                high_min_f: 41,
                high_max_f: 44,
                low_min_f: 34,
                low_max_f: 36,
                condition: "Clear".into(),
                icon: "clear".into(),
                precip_chance_pct: 0,
                precip_type: "none".into(),
                humidity_min_pct: 55,
                humidity_max_pct: 90,
                uv_index_max: Some(3.0),
                sunrise: None,
                sunset: None,
                special_events: vec![],
                confidence_pct: 85,
                pressure_inhg: Some(30.10),
                pressure_min_inhg: Some(30.04),
                pressure_max_inhg: Some(30.16),
                pressure_trend: Some("Steady".into()),
                precip_intensity: None,
                precip_arrival: None,
                freezing_fog_pct: None,
                freezing_fog_label: None,
                min_visibility_mi: None,
                csgd_rainfall: None,
                min_bridge_temp_f: None,
                min_road_temp_f: None,
                bridge_ice_risk_pct: None,
            },
            severe_summary: models::SevereSummaryCard {
                tornado_prob_pct: 0,
                tornado_intensity: 0,
                tornado_sig: 0,
                wind_prob_pct: 0,
                wind_intensity: 0,
                wind_sig: 0,
                hail_prob_pct: 0,
                hail_intensity: 0,
                hail_sig: 0,
                headline: "Quiet".into(),
                arrival_window: None,
                arrival_t10: None,
                arrival_t50: None,
                arrival_t90: None,
                end_window: None,
                spc_category: "NONE".into(),
            },
            ai_briefing: AiBriefing {
                headline: "Calm night".into(),
                summary: "Clear".into(),
                model_reasoning: "Blended".into(),
                special_events: vec![],
                confidence_note: "High".into(),
            },
            alerts: vec![],
            hourly: vec![],
            weekly: vec![],
            model_weights: vec![],
            on_this_day: None,
            precip_outlook: None,
            road_weather: None,
            arrival_timings: None,
            nwp_nowcast_base: None,
        };

        // Newer live ASOS obs drops to 32.0°F with 8 mph wind -> wind chill ~24.8°F and low anchored to 32
        let newer = services::nws::NwsObs {
            temp_f: Some(32.0),
            dewpoint_f: Some(29.5),
            humidity_pct: Some(90),
            wind_mph: Some(8.0),
            wind_dir: Some("NW".into()),
            description: Some("Clear".into()),
            observed_at: Some("2026-12-15T04:15:00Z".into()),
            pressure_inhg: Some(29.62),
            ..Default::default()
        };
        apply_live_obs_overlay(&mut home, &newer, None);
        assert_eq!(home.current.temp_f, 32.0);
        assert!(home.current.feels_like_f < 26.0);
        assert_eq!(home.current.wind_dir, "NW");
        assert_eq!(home.today.low_min_f, 32);
        assert_eq!(home.current.pressure_inhg, Some(29.62));
        assert_eq!(home.current.pressure_hpa, Some(1003.0));

        // Older obs must NOT overwrite newer reading
        let older = services::nws::NwsObs {
            temp_f: Some(37.4),
            dewpoint_f: Some(30.0),
            humidity_pct: Some(75),
            wind_mph: Some(2.0),
            wind_dir: Some("S".into()),
            description: Some("Clear".into()),
            observed_at: Some("2026-12-15T03:00:00Z".into()),
            pressure_inhg: Some(30.05),
            ..Default::default()
        };
        apply_live_obs_overlay(&mut home, &older, None);
        assert_eq!(home.current.temp_f, 32.0);
        assert_eq!(home.current.pressure_inhg, Some(29.62));
    }

    #[test]
    fn rural_spatial_interpolation_and_stale_station_qc_work() {
        let now_ts = chrono::DateTime::parse_from_rfc3339("2026-12-15T04:30:00Z")
            .unwrap()
            .timestamp();
        let sample_mesh = json!({
            "data": [
                { "station": "42A", "lat": 36.071, "lon": -91.829, "tmpf": 41.0, "utc_valid": "2026-12-09T14:40:00Z" },
                { "station": "CCA", "lat": 35.598, "lon": -92.452, "tmpf": 28.4, "dwpf": 26.0, "relh": 90.0, "sknt": 0.0, "drct": 0.0, "skyc1": "CLR", "utc_valid": "2026-12-15T04:15:00Z" },
                { "station": "SRC", "lat": 35.210, "lon": -91.740, "tmpf": 34.0, "dwpf": 31.0, "relh": 88.0, "sknt": 0.0, "drct": 0.0, "skyc1": "CLR", "utc_valid": "2026-12-15T04:10:00Z" },
                { "station": "BVX", "lat": 35.726, "lon": -91.647, "tmpf": 32.0, "dwpf": 30.0, "relh": 92.0, "sknt": 3.0, "drct": 350.0, "skyc1": "CLR", "utc_valid": "2026-12-15T04:05:00Z" }
            ]
        });
        let mesh = services::nws::parse_iem_network_mesh(&sample_mesh, now_ts, 5400);
        // Dead 5-day-old station K42A must be rejected, leaving 3 fresh stations
        assert_eq!(mesh.len(), 3);
        assert!(mesh.iter().all(|s| s.station_id != "K42A"));

        // 1. Searcy airport corridor (0.7 mi from KSRC, <= 4 mi): direct KSRC anchor (34.0°F),
        // and since peers are calm (<3 mph), wind stays 0.0 mph (never fabricates wind on a calm night)
        let (searcy_obs, searcy_lbl) = services::nws::synthesize_spatial_obs(
            35.220,
            -91.740,
            &mesh,
            None,
            None,
            Some(36.0),
            Some(6.0),
        )
        .expect("searcy direct airport obs");
        assert_eq!(searcy_lbl, "KSRC");
        assert_eq!(searcy_obs.temp_f, Some(34.0));
        assert_eq!(searcy_obs.wind_mph, Some(0.0));

        // 1b. FAA 3-knot calm-sensor stall recovery: KSRC stalled at 0.0 mph while BOTH surrounding FAA stations
        // (KLRF 4.6 mph, K4M3 10.4 mph) AND local HRRR/NBM model (6.0 mph) confirm wind -> recovers ~5.1 mph (~28.7°F chill)
        let windy_peers_mesh = json!({
            "data": [
                { "station": "SRC", "lat": 35.210, "lon": -91.740, "tmpf": 33.8, "dwpf": 30.6, "relh": 88.0, "sknt": 0.0, "drct": 0.0, "skyc1": "CLR", "utc_valid": "2026-12-15T04:10:00Z" },
                { "station": "LRF", "lat": 34.917, "lon": -92.147, "tmpf": 35.8, "dwpf": 30.0, "relh": 80.0, "sknt": 4.0, "drct": 350.0, "skyc1": "CLR", "utc_valid": "2026-12-15T04:10:00Z" },
                { "station": "4M3", "lat": 34.808, "lon": -91.712, "tmpf": 35.6, "dwpf": 30.0, "relh": 80.0, "sknt": 9.0, "drct": 340.0, "skyc1": "CLR", "utc_valid": "2026-12-15T04:15:00Z" }
            ]
        });
        let wmesh = services::nws::parse_iem_network_mesh(&windy_peers_mesh, now_ts, 5400);
        let (beebe_windy, _) = services::nws::synthesize_spatial_obs(
            35.086,
            -91.904,
            &wmesh,
            None,
            None,
            Some(34.0),
            Some(6.0),
        )
        .expect("beebe calm-stall recovery");
        let rec_w = beebe_windy.wind_mph.unwrap();
        assert!((4.5..=5.8).contains(&rec_w), "expected recovered wind ~5.1 mph, got {}", rec_w);
        let rec_chill = services::ensemble::compute_feels_like_f(33.8, 88.0, rec_w);
        assert!((28.0..=29.5).contains(&rec_chill), "expected wind chill ~28.7F, got {}", rec_chill);

        // 2. Heber Springs (~25 mi from KCCA, KSRC, KBVX): rural IDW blend + terrain model adjustment
        let (hs_obs, hs_lbl) = services::nws::synthesize_spatial_obs(
            35.4915,
            -92.0327,
            &mesh,
            None,
            None,
            Some(30.5),
            Some(5.0),
        )
        .expect("heber springs rural obs");
        assert!(hs_lbl.contains("KCCA") && hs_lbl.contains("KSRC") && hs_lbl.contains("KBVX"));
        let t = hs_obs.temp_f.unwrap();
        assert!(t > 30.0 && t < 33.0, "expected blended rural temp ~31.3F, got {}", t);
    }

    #[test]
    fn partial_iem_mesh_drop_carries_forward_fresh_faa_anchors_for_gate3() {
        use services::nws::{
            merge_domain_station_mesh_with_carryover, qc_validate_citizen_obs_reason,
            DomainStationObs, NwsObs, StationKind,
        };

        // 2026-12-23 22:15:00Z (4:15 PM CST)
        let now_ts = chrono::DateTime::parse_from_rfc3339("2026-12-23T22:15:00Z")
            .unwrap()
            .timestamp();
        let mk_obs = |t: f64, d: f64, iso: &str| NwsObs {
            temp_f: Some(t),
            dewpoint_f: Some(d),
            humidity_pct: Some(62),
            wind_mph: Some(8.0),
            wind_dir: Some("NW".into()),
            description: Some("Clear".into()),
            observed_at: Some(iso.into()),
            pressure_inhg: Some(30.05),
            ..Default::default()
        };

        // Previous healthy mesh had fresh AR airports (10 min old) + 1 stale 90-min-old station
        let prev_mesh = vec![
            DomainStationObs {
                station_id: "KSRC".into(),
                lat: 35.210,
                lon: -91.740,
                obs: mk_obs(45.0, 33.0, "2026-12-23T22:05:00Z"),
                kind: StationKind::FaaAsos,
            },
            DomainStationObs {
                station_id: "KLIT".into(),
                lat: 34.727,
                lon: -92.224,
                obs: mk_obs(46.0, 34.0, "2026-12-23T22:05:00Z"),
                kind: StationKind::FaaAsos,
            },
            DomainStationObs {
                station_id: "KOLD".into(),
                lat: 35.000,
                lon: -92.000,
                obs: mk_obs(44.0, 32.0, "2026-12-23T20:40:00Z"), // 95 min stale -> MUST NOT carry forward!
                kind: StationKind::FaaAsos,
            },
        ];

        // Simulate AR_ASOS dropping on IEM: fresh_asos only has 1 distant TX airport (> 200 mi away)
        let fresh_asos = vec![DomainStationObs {
            station_id: "KTYR".into(),
            lat: 32.354,
            lon: -95.402,
            obs: mk_obs(50.0, 36.0, "2026-12-23T22:10:00Z"),
            kind: StationKind::FaaAsos,
        }];
        let fresh_rwis = vec![
            DomainStationObs {
                station_id: "ARD05".into(),
                lat: 35.090,
                lon: -91.900,
                obs: mk_obs(45.5, 33.5, "2026-12-23T22:10:00Z"),
                kind: StationKind::CitizenCwop,
            },
            DomainStationObs {
                station_id: "ARD99".into(),
                lat: 35.095,
                lon: -91.905,
                obs: mk_obs(61.0, 33.5, "2026-12-23T22:10:00Z"), // +15.5F broken hot sensor -> MUST fail Gate 3!
                kind: StationKind::CitizenCwop,
            },
        ];

        let (merged, faa_cnt, rwis_pass, rwis_rej, carried) =
            merge_domain_station_mesh_with_carryover(fresh_asos, fresh_rwis, Some(&prev_mesh), now_ts);
        assert_eq!(carried, 2, "Only fresh KSRC & KLIT should carry forward (not stale KOLD)");
        assert_eq!(faa_cnt, 3, "Expected KTYR + carried KSRC & KLIT");
        assert!(!merged.iter().any(|s| s.station_id == "KOLD"), "Stale station must never carry forward");
        assert_eq!(rwis_pass, 1, "Healthy ARD05 should pass all 6 gates using carried FAA anchors");
        assert_eq!(rwis_rej, 1, "Hot broken ARD99 must still be rejected by Gate 3");

        // Healthy Beebe CWOP station must now pass Gate 3 instead of failing "No FAA anchor"!
        let cwop_beebe = DomainStationObs {
            station_id: "G2926".into(),
            lat: 35.070,
            lon: -91.890,
            obs: mk_obs(45.2, 33.8, "2026-12-23T22:12:00Z"),
            kind: StationKind::CitizenCwop,
        };
        assert_eq!(
            qc_validate_citizen_obs_reason(&cwop_beebe, &merged, Some(45.0), now_ts),
            Ok(())
        );
    }

    #[test]
    fn cwop_six_gate_qc_rejects_sunbaked_stale_and_indoor_sensors() {
        use services::nws::{
            parse_uscrn_subhourly_tail, qc_validate_citizen_obs, DomainStationObs, NwsObs,
            StationKind,
        };

        // Daytime check: 2026-07-15 20:00:00Z = 3:00 PM CDT (peak afternoon sun!)
        let day_ts = chrono::DateTime::parse_from_rfc3339("2026-07-15T20:00:00Z")
            .unwrap()
            .timestamp();
        let faa_day = vec![
            DomainStationObs {
                station_id: "KSRC".into(),
                lat: 35.210,
                lon: -91.740,
                obs: NwsObs {
                    temp_f: Some(88.0),
                    dewpoint_f: Some(72.0),
                    humidity_pct: Some(59),
                    wind_mph: Some(7.0),
                    wind_dir: Some("SW".into()),
                    description: Some("Partly Cloudy".into()),
                    observed_at: Some("2026-07-15T19:53:00Z".into()),
                    pressure_inhg: Some(29.92),
                    ..Default::default()
                },
                kind: StationKind::FaaAsos,
            },
            DomainStationObs {
                station_id: "KLRF".into(),
                lat: 34.917,
                lon: -92.147,
                obs: NwsObs {
                    temp_f: Some(89.0),
                    dewpoint_f: Some(71.0),
                    humidity_pct: Some(56),
                    wind_mph: Some(8.0),
                    wind_dir: Some("SW".into()),
                    description: Some("Partly Cloudy".into()),
                    observed_at: Some("2026-07-15T19:55:00Z".into()),
                    pressure_inhg: Some(29.94),
                    ..Default::default()
                },
                kind: StationKind::FaaAsos,
            },
        ];

        let mk_cwop = |id: &str, temp: f64, dewp: Option<f64>, ts: &str| DomainStationObs {
            station_id: id.into(),
            lat: 35.075,
            lon: -91.890,
            obs: NwsObs {
                temp_f: Some(temp),
                dewpoint_f: dewp,
                humidity_pct: Some(58),
                wind_mph: Some(0.0),
                wind_dir: None,
                description: None,
                observed_at: Some(ts.into()),
                pressure_inhg: None,
                ..Default::default()
            },
            kind: StationKind::CitizenCwop,
        };

        // Healthy Beebe CWOP passes all 6 gates
        let healthy = mk_cwop("G2926", 89.5, Some(72.5), "2026-07-15T19:45:00Z");
        assert!(qc_validate_citizen_obs(&healthy, &faa_day, Some(89.0), day_ts));

        // Gate 1: Stale (> 60 min old) rejected
        let stale = mk_cwop("LNKA4", 89.0, Some(72.0), "2026-07-15T18:30:00Z");
        assert!(!qc_validate_citizen_obs(&stale, &faa_day, Some(89.0), day_ts));

        // Gate 2: Missing dewpoint (bare single thermistor like UP366) rejected
        let no_dewp = mk_cwop("UP366", 89.0, None, "2026-07-15T19:50:00Z");
        assert!(!qc_validate_citizen_obs(&no_dewp, &faa_day, Some(89.0), day_ts));

        // Gate 3 (Daytime): Unshielded sun-baked sensor (+7.5°F over FAA consensus > +6.0°F cap) rejected
        let sunbaked = mk_cwop("BADSUN", 96.0, Some(72.0), "2026-07-15T19:50:00Z");
        assert!(!qc_validate_citizen_obs(&sunbaked, &faa_day, Some(89.0), day_ts));

        // Gate 4: Broken/indoor hygrometer (dewpoint off by 15°F) rejected
        let bad_hygro = mk_cwop("BADRH", 89.0, Some(55.0), "2026-07-15T19:50:00Z");
        assert!(!qc_validate_citizen_obs(&bad_hygro, &faa_day, Some(89.0), day_ts));

        // Gate 3 (Nighttime): Real evening town warmth (+6°F over cold runway) passes if model agrees,
        // while an indoor/garage sensor (+14°F) is strictly rejected!
        let night_ts = chrono::DateTime::parse_from_rfc3339("2026-12-16T02:00:00Z")
            .unwrap()
            .timestamp(); // 8:00 PM CST
        let faa_night = vec![
            DomainStationObs {
                station_id: "KSRC".into(),
                lat: 35.210,
                lon: -91.740,
                obs: NwsObs {
                    temp_f: Some(29.0),
                    dewpoint_f: Some(27.0),
                    humidity_pct: Some(92),
                    wind_mph: Some(0.0),
                    wind_dir: None,
                    description: Some("Clear".into()),
                    observed_at: Some("2026-12-16T01:53:00Z".into()),
                    pressure_inhg: Some(30.15),
                    ..Default::default()
                },
                kind: StationKind::FaaAsos,
            },
            DomainStationObs {
                station_id: "KLRF".into(),
                lat: 34.917,
                lon: -92.147,
                obs: NwsObs {
                    temp_f: Some(35.0),
                    dewpoint_f: Some(29.0),
                    humidity_pct: Some(78),
                    wind_mph: Some(4.0),
                    wind_dir: Some("N".into()),
                    description: Some("Clear".into()),
                    observed_at: Some("2026-12-16T01:55:00Z".into()),
                    pressure_inhg: Some(30.17),
                    ..Default::default()
                },
                kind: StationKind::FaaAsos,
            },
        ];
        let good_night = mk_cwop("G2926", 34.0, Some(28.5), "2026-12-16T01:48:00Z");
        assert!(qc_validate_citizen_obs(&good_night, &faa_night, Some(33.9), night_ts));

        let garage_sensor = mk_cwop("GARAGE", 46.0, Some(30.0), "2026-12-16T01:48:00Z");
        assert!(!qc_validate_citizen_obs(&garage_sensor, &faa_night, Some(33.9), night_ts));

        // Gate 5: Cross-model double-lock rejects sensor disagreeing with BOTH FAA (>5.5F) AND model (>6.5F)
        let double_lock_bad = mk_cwop("WARM8", 39.5, Some(28.0), "2026-12-16T01:48:00Z");
        assert!(!qc_validate_citizen_obs(&double_lock_bad, &faa_night, Some(32.0), night_ts));

        // USCRN Batesville 5-min tail parser check
        let uscrn_sample = "23904 20261216 0100 20261215 1900  2.622  -91.78   35.82    -3.4     0.0      0 0    -3.9 C 0    81 0 -99.000 -9999.0   963 0   1.18 0\n";
        let uscrn = parse_uscrn_subhourly_tail(uscrn_sample, "USCRN-BVX", night_ts, 5400)
            .expect("parsed USCRN");
        assert_eq!(uscrn.kind, StationKind::GovResearch);
        assert!((uscrn.obs.temp_f.unwrap() - 25.88).abs() < 0.1);
        assert_eq!(uscrn.obs.humidity_pct, Some(81));
        assert!(uscrn.obs.wind_mph.is_none()); // 1.5m wind never overrides 10m FAA wind

        // Audited statewide station filter: accepts ARDOT RWIS, CWOP C-G, and verified Ozark RAWS;
        // strictly drops USGS *A4 river gauges, UP* dewpoint-less sensors, and 404 COOP/APRS/A#### IDs
        assert!(services::nws::is_verified_ar_weather_station_id("ARD25"));
        assert!(services::nws::is_verified_ar_weather_station_id("G5900"));
        assert!(services::nws::is_verified_ar_weather_station_id("F3233"));
        assert!(services::nws::is_verified_ar_weather_station_id("AV703"));
        assert!(services::nws::is_verified_ar_weather_station_id("TT530"));
        assert!(!services::nws::is_verified_ar_weather_station_id("FYAA4"));
        assert!(!services::nws::is_verified_ar_weather_station_id("GRRA4"));
        assert!(!services::nws::is_verified_ar_weather_station_id("UP366"));
        assert!(!services::nws::is_verified_ar_weather_station_id("A3886"));
        assert!(!services::nws::is_verified_ar_weather_station_id("APRS_GW8295"));
        assert!(!services::nws::is_verified_ar_weather_station_id("KLIT"));
    }

    #[test]
    fn graduated_blend_uses_healthy_cwop_without_letting_it_hijack_wind() {
        use services::nws::{synthesize_spatial_obs, DomainStationObs, NwsObs, StationKind};

        // Beebe real-world evening inversion: KSRC airport hollow drops to 29°F (0 mph),
        // while KLRF (35°F, 7 mph) + QC-passed CWOP G2926 (33°F, 0 mph backyard) + G5900 (34°F) + 2.5km model (33.9°F)
        // prove Beebe is ~33°F — NOT 29°F! And CWOP 0.0 mph wind must NEVER drag down FAA wind!
        let mesh = vec![
            DomainStationObs {
                station_id: "KSRC".into(),
                lat: 35.210,
                lon: -91.740,
                obs: NwsObs {
                    temp_f: Some(29.0),
                    dewpoint_f: Some(27.0),
                    humidity_pct: Some(92),
                    wind_mph: Some(8.0),
                    wind_dir: Some("N".into()),
                    description: Some("Clear".into()),
                    observed_at: Some("2026-12-16T01:53:00Z".into()),
                    pressure_inhg: Some(30.10),
                    ..Default::default()
                },
                kind: StationKind::FaaAsos,
            },
            DomainStationObs {
                station_id: "KLRF".into(),
                lat: 34.917,
                lon: -92.147,
                obs: NwsObs {
                    temp_f: Some(35.0),
                    dewpoint_f: Some(29.0),
                    humidity_pct: Some(78),
                    wind_mph: Some(8.0),
                    wind_dir: Some("N".into()),
                    description: Some("Clear".into()),
                    observed_at: Some("2026-12-16T01:55:00Z".into()),
                    pressure_inhg: Some(30.14),
                    ..Default::default()
                },
                kind: StationKind::FaaAsos,
            },
            DomainStationObs {
                station_id: "G2926".into(),
                lat: 35.075,
                lon: -91.890,
                obs: NwsObs {
                    temp_f: Some(33.0),
                    dewpoint_f: Some(28.4),
                    humidity_pct: Some(83),
                    wind_mph: Some(0.0), // Tree-blocked backyard anemometer
                    wind_dir: None,
                    description: None,
                    observed_at: Some("2026-12-16T01:48:00Z".into()),
                    pressure_inhg: Some(28.10), // Uncalibrated backyard barometer must NOT contaminate FAA pressure!
                    ..Default::default()
                },
                kind: StationKind::CitizenCwop,
            },
            DomainStationObs {
                station_id: "G5900".into(),
                lat: 34.970,
                lon: -92.020,
                obs: NwsObs {
                    temp_f: Some(34.0),
                    dewpoint_f: Some(31.6),
                    humidity_pct: Some(91),
                    wind_mph: Some(0.0),
                    wind_dir: None,
                    description: None,
                    observed_at: Some("2026-12-16T01:45:00Z".into()),
                    pressure_inhg: None,
                    ..Default::default()
                },
                kind: StationKind::CitizenCwop,
            },
        ];

        let (obs, lbl) = synthesize_spatial_obs(
            35.086,
            -91.904,
            &mesh,
            None,
            None,
            Some(33.9),
            Some(7.0),
        )
        .expect("beebe graduated blend");

        let t = obs.temp_f.unwrap();
        assert!(
            (31.8..=33.8).contains(&t),
            "expected graduated Beebe blend ~32.5-33.2F (escaping 29F KSRC hollow), got {}",
            t
        );
        // Gate 6: FAA wind (8.0 mph) is completely unaffected by 0.0 mph CWOP sensors!
        assert_eq!(obs.wind_mph, Some(8.0));
        // FAA barometers (30.10 / 30.14) are completely unaffected by uncalibrated 28.10 CWOP sensor!
        assert!(obs.pressure_inhg.map(|p| (30.08..=30.16).contains(&p)).unwrap_or(false));
        assert!(lbl.contains("KSRC") && lbl.contains("G2926") && lbl.contains("(QC)"));
    }

    #[test]
    fn realtime_bias_nudging_decays_cleanly_over_10_hours() {
        let mut resp = HomeResponse {
            location: find_location(Some("beebe-ar")),
            meta: FailoverMeta {
                source_mode: "heeler_ai".into(),
                ai_active: true,
                ai_model: Some("heeler-met:14b-v2".into()),
                fallback_reason: None,
                generated_at: "2026-12-16T04:00:00Z".into(),
                models_used: vec![],
            },
            alerts: vec![],
            current: models::CurrentConditions {
                temp_f: 36.0,
                feels_like_f: 36.0,
                dewpoint_f: 28.0,
                humidity_pct: 72,
                wind_mph: 0.0,
                wind_dir: "N".into(),
                condition: "Clear".into(),
                uv_index: 0.0,
                observation_station: "KSRC".into(),
                observed_at: Some("2026-12-16T04:00:00Z".into()),
                heat_risk_level: None,
                heat_risk_label: None,
                wbgt_f: None,
                wbgt_source: None,
                ehf_c2: None,
                ehf_label: None,
                heat_risk_7d: None,
                pressure_inhg: None,
                pressure_hpa: None,
                pressure_trend: None,
                visibility_mi: None,
                freezing_fog_pct: None,
                freezing_fog_label: None,
            },
            today: models::DailyForecast {
                date: "2026-12-16".into(),
                day_label: "Today".into(),
                high_min_f: 48,
                high_max_f: 52,
                low_min_f: 26,
                low_max_f: 30,
                precip_chance_pct: 0,
                precip_type: "None".into(),
                humidity_min_pct: 50,
                humidity_max_pct: 85,
                condition: "Clear".into(),
                icon: "clear".into(),
                special_events: vec![],
                uv_index_max: None,
                sunrise: None,
                sunset: None,
                confidence_pct: 85,
                pressure_inhg: None,
                pressure_min_inhg: None,
                pressure_max_inhg: None,
                pressure_trend: None,
                precip_intensity: None,
                precip_arrival: None,
                freezing_fog_pct: None,
                freezing_fog_label: None,
                min_visibility_mi: None,
                csgd_rainfall: None,
                min_bridge_temp_f: None,
                min_road_temp_f: None,
                bridge_ice_risk_pct: None,
            },
            hourly: (0..12)
                .map(|h| models::HourlyForecast {
                    time_iso: format!("2026-12-16T{:02}:00", h),
                    hour_label: format!("{}:00", h),
                    temp_min_f: 29,
                    temp_max_f: 31, // midpoint 30°F
                    precip_chance_pct: 0,
                    precip_severity: "None".into(),
                    precip_type: "None".into(),
                    humidity_min_pct: 70,
                    humidity_max_pct: 80,
                    wind_mph: 2,
                    condition: "Clear".into(),
                    icon: "clear".into(),
                    uv_index: 0.0,
                    is_sunrise_hour: false,
                    is_sunset_hour: false,
                    sunrise_time: None,
                    sunset_time: None,
                    pressure_inhg: None,
                    visibility_mi: None,
                    freezing_fog_pct: None,
                    bridge_temp_f: None,
                    road_temp_f: None,
                    bridge_ice_risk_pct: None,
                    road_ice_risk_pct: None,
                    pavement_state: None,
                })
                .collect(),
            weekly: vec![],
            severe_summary: models::SevereSummaryCard {
                tornado_prob_pct: 0,
                tornado_intensity: 0,
                tornado_sig: 0,
                wind_prob_pct: 0,
                wind_intensity: 0,
                wind_sig: 0,
                hail_prob_pct: 0,
                hail_intensity: 0,
                hail_sig: 0,
                headline: "Quiet".into(),
                arrival_window: None,
                arrival_t10: None,
                arrival_t50: None,
                arrival_t90: None,
                end_window: None,
                spc_category: "NONE".into(),
            },
            ai_briefing: AiBriefing {
                headline: "Quiet".into(),
                summary: "Clear".into(),
                model_reasoning: "Blended".into(),
                special_events: vec![],
                confidence_note: "Good agreement".into(),
            },
            model_weights: vec![],
            on_this_day: None,
            precip_outlook: None,
            road_weather: None,
            arrival_timings: None,
            nwp_nowcast_base: None,
        };

        // Live ground truth at midnight (00:00 CT) is +6°F warmer than raw Hour-0 model midpoint (30°F -> 36°F)
        let hi_nudge = apply_realtime_bias_nudging(&mut resp, 36.0, None);
        // Hour 0 gets full +6°F nudge, Hour 4 decays to ~+2°F, Hour 11 gets minimal tail (+1°F or less)
        assert_eq!(resp.hourly[0].temp_min_f, 35);
        assert_eq!(resp.hourly[4].temp_min_f, 31);
        assert!(resp.hourly[11].temp_min_f <= 30);
        // Midnight nudges Today's Low (+2°F) ONLY — never distorts Today's 3 PM afternoon High!
        assert_eq!(hi_nudge, 0);
        assert_eq!(resp.today.high_max_f, 52);
        assert_eq!(resp.today.low_min_f, 28);

        // Afternoon (14:00 CT) nudges Today's High ONLY — never distorts tonight's Low!
        resp.hourly[0].time_iso = "2026-12-16T14:00".into();
        resp.hourly[0].temp_min_f = 49;
        resp.hourly[0].temp_max_f = 51;
        let pm_hi_nudge = apply_realtime_bias_nudging(&mut resp, 56.0, None);
        assert_eq!(pm_hi_nudge, 2);
        assert_eq!(resp.today.high_max_f, 54);
        assert_eq!(resp.today.low_min_f, 28);

        // Front-aware Kalman reset test: 10°F modeled cold-front drop between Hour 1 and Hour 4 cuts persistence to 15%
        for i in 0..12 {
            let base = if i < 4 { 60 } else { 48 };
            resp.hourly[i].temp_min_f = base - 1;
            resp.hourly[i].temp_max_f = base + 1;
        }
        let _ = apply_realtime_bias_nudging(&mut resp, 66.0, None);
        // Pre-front Hour 0 gets +6°F (65), post-front Hour 5 gets attenuated to <= +1°F (48) instead of +2°F
        assert_eq!(resp.hourly[0].temp_min_f, 65);
        assert!(resp.hourly[5].temp_min_f <= 48, "post-front temp should not carry pre-frontal warm bias, got {}", resp.hourly[5].temp_min_f);
    }

    #[test]
    fn iem_current_obs_json_parses_cleanly() {
        let sample = json!({
            "data": [{
                "station": "SRC",
                "utc_valid": "2026-12-15T03:56:00Z",
                "tmpf": 34.0,
                "dwpf": 31.0,
                "relh": 88.6,
                "sknt": 10.0,
                "drct": 315.0,
                "skyc1": "CLR"
            }]
        });
        let obs = services::nws::parse_iem_current_obs(&sample).expect("parsed IEM obs");
        assert_eq!(obs.temp_f, Some(34.0));
        assert_eq!(obs.humidity_pct, Some(89));
        assert!((obs.wind_mph.unwrap() - 11.5078).abs() < 0.01);
        assert_eq!(obs.wind_dir.as_deref(), Some("NW"));
        assert_eq!(obs.description.as_deref(), Some("Clear"));
    }

    #[test]
    fn traffic_tracker_counts_active_peak_and_resets_daily() {
        // 2026-12-15 18:00:00 UTC = 12:00 PM CST
        let t0 = chrono::DateTime::parse_from_rfc3339("2026-12-15T18:00:00Z")
            .unwrap()
            .timestamp();
        let store = CacheStore::open(":memory:").unwrap();
        let mut tr = TrafficState::load_from_cache(&store, t0);
        let persist = |res: Option<(cache::TrafficDailyRecord, Vec<String>)>| {
            if let Some((rec, sids)) = res {
                let seen_key = format!("traffic:seen_sids:{}", rec.date);
                store.upsert_traffic_daily(&rec);
                store.set(&seen_key, &sids, 93_600);
            }
        };
        persist(tr.record_ping("sess-alpha-01", Some("tab-alpha-1"), "home", "desktop_web", true, false, t0));
        // Second tab on same daily visitor MUST NOT inflate unique_sessions or active_now!
        persist(tr.record_ping("sess-alpha-01", Some("tab-alpha-2"), "severe", "desktop_web", false, false, t0 + 5));
        persist(tr.record_ping("sess-bravo-02", None, "severe", "mobile_web", false, false, t0 + 10));
        persist(tr.record_ping("sess-charlie-03", None, "home", "desktop_app", true, false, t0 + 20));

        let snap = tr.snapshot(t0 + 30, store.list_recent_traffic_days(7));
        assert_eq!(snap["active_now"], 3);
        assert_eq!(snap["looking_now"], 2);
        assert_eq!(snap["active_15m"], 3);
        assert_eq!(snap["today_unique"], 3);
        assert_eq!(snap["today_peak_active"], 3);
        assert_eq!(snap["today_date"], "2026-12-15");
        assert_eq!(snap["clients_now"]["desktop_web"], 1);
        assert_eq!(snap["clients_now"]["mobile_web"], 1);
        assert_eq!(snap["clients_now"]["desktop_app"], 1);
        assert_eq!(snap["today_clients"]["desktop_web"], 1);
        assert_eq!(snap["today_clients"]["mobile_web"], 1);
        assert_eq!(snap["today_clients"]["desktop_app"], 1);
        assert_eq!(snap["tabs_now"][0][0], "home");
        assert_eq!(snap["tabs_now"][0][1], 2);

        // Simulated backend restart: daily aggregate totals + seen sids survive from SQLite with ZERO double-counting!
        let mut restarted = TrafficState::load_from_cache(&store, t0 + 40);
        // Existing visitor refreshes/reopens after backend restart -> today_unique MUST stay 3!
        persist(restarted.record_ping("sess-alpha-01", Some("tab-alpha-3"), "home", "desktop_web", true, false, t0 + 42));
        let r_snap = restarted.snapshot(t0 + 43, store.list_recent_traffic_days(7));
        assert_eq!(r_snap["today_unique"], 3);
        assert_eq!(r_snap["today_clients"]["desktop_web"], 1);
        assert_eq!(r_snap["today_peak_active"], 3);
        assert_eq!(r_snap["today_clients"]["desktop_app"], 1);
        assert_eq!(r_snap["recent_days"].as_array().unwrap().len(), 1);

        // Closing one tab on multi-tab visitor keeps them active on their remaining open tab!
        tr.record_ping("sess-alpha-01", Some("tab-alpha-1"), "home", "desktop_web", false, true, t0 + 44);
        let after_one_tab_close = tr.snapshot(t0 + 45, vec![]);
        assert_eq!(after_one_tab_close["active_now"], 3);
        // Closing their second (last) tab removes them from active_now while preserving 15m/today
        tr.record_ping("sess-alpha-01", Some("tab-alpha-2"), "severe", "desktop_web", false, true, t0 + 46);
        let after_leave = tr.snapshot(t0 + 50, vec![]);
        assert_eq!(after_leave["active_now"], 2);
        assert_eq!(after_leave["looking_now"], 1);
        assert_eq!(after_leave["active_15m"], 3);

        // After 180s (> 150s active window), none are active_now, but all 3 remain in active_15m and peak stays 3
        let snap2 = tr.snapshot(t0 + 205, vec![]);
        assert_eq!(snap2["active_now"], 0);
        assert_eq!(snap2["looking_now"], 0);
        assert_eq!(snap2["active_15m"], 3);
        assert_eq!(snap2["today_peak_active"], 3);

        // Next Central day (2026-12-16 07:00:00 UTC = 1:00 AM CST) resets daily counters
        let t_next_day = chrono::DateTime::parse_from_rfc3339("2026-12-16T07:00:00Z")
            .unwrap()
            .timestamp();
        let snap3 = tr.snapshot(t_next_day, store.list_recent_traffic_days(7));
        assert_eq!(snap3["today_date"], "2026-12-16");
        assert_eq!(snap3["today_unique"], 0);
        assert_eq!(snap3["today_peak_active"], 0);
        assert_eq!(snap3["today_pings"], 0);
    }

    #[test]
    fn extended_severe_ingredients_require_overlapping_moisture_shear_and_instability() {
        // Directional veering: 15 mph S (180 deg) at 10m vs 60 mph WSW (250 deg) at 500mb -> ~49 kt shear
        let shear = compute_bulk_shear_kt(15.0, 180.0, 60.0, 250.0);
        assert!(shear > 45.0 && shear < 60.0, "expected ~50 kt shear, got {}", shear);

        // Cold dry windy day (huge shear, zero moisture) -> 0
        assert_eq!(evaluate_extended_hour_ingredients(0.0, 65.0, 35.0, 0.2), 0.0);
        // Warm humid calm summer day (high CAPE, weak shear) -> 0
        assert_eq!(evaluate_extended_hour_ingredients(2200.0, 12.0, 72.0, 0.3), 0.0);
        // Classic Arkansas spring/winter setup (1500 CAPE + 50 kt shear + 64°F dew + precip) -> elevated/significant!
        let strong = evaluate_extended_hour_ingredients(1500.0, 50.0, 64.0, 0.2);
        assert!(strong >= 45.0, "expected strong ingredients score, got {}", strong);
        // Cool-season Arkansas HSLC (80 CAPE + 50 kt shear + 60°F dew + rain) -> watchable signal,
        // while 0-CAPE / 30-CAPE stratiform rain scores 0 and NEVER hijacks an 850 CAPE warm-sector hour!
        let hslc = evaluate_extended_hour_ingredients(80.0, 50.0, 60.0, 0.15);
        assert!(hslc >= 10.0, "expected HSLC signal, got {}", hslc);
        let stratiform_rain = evaluate_extended_hour_ingredients(30.0, 55.0, 61.0, 0.27);
        assert_eq!(stratiform_rain, 0.0, "0-30 CAPE stratiform rain must score 0.0, got {}", stratiform_rain);
        let warm_sector_dry_hr = evaluate_extended_hour_ingredients(850.0, 50.0, 62.0, 0.0);
        let low_cape_rain = evaluate_extended_hour_ingredients(40.0, 55.0, 61.0, 0.27);
        assert!(
            warm_sector_dry_hr > low_cape_rain,
            "850 CAPE warm sector ({:.1}) must strictly beat 40 CAPE rain shower ({:.1})",
            warm_sector_dry_hr,
            low_cape_rain
        );

        // 3-Center outlier dampening: single GFS outlier (score=60) while Euro=0 & GEM=0 -> dampened cleanly
        let quiet = ModelDayPointEval { score: 0.0, prob_pct: 0, max_dew: 50.0, ..Default::default() };
        let gfs_spike = ModelDayPointEval { score: 60.0, prob_pct: 15, max_cape: 1200.0, max_shear: 45.0, max_dew: 62.0, ..Default::default() };
        let (dampened, _, _, _, _, _, _) = blend_three_center_scores(Some(quiet), Some(gfs_spike), Some(quiet));
        assert!(dampened < 16.0, "single-model GFS outlier should be heavily dampened, got {}", dampened);

        // Model agreement classifier checks
        let (ag_quiet, _) = classify_extended_model_agreement(Some(0), Some(0), Some(0));
        assert_eq!(ag_quiet, "High");
        let (ag_out, note_out) = classify_extended_model_agreement(Some(0), Some(15), Some(0));
        assert_eq!(ag_out, "Low");
        assert!(note_out.contains("NOAA GFS outlier"));
        let (ag_both, _) = classify_extended_model_agreement(Some(15), Some(15), Some(10));
        assert_eq!(ag_both, "High");
    }

    fn build_synthetic_home(n_models: usize) -> HomeResponse {
        let loc = find_location(Some("beebe-ar"));
        let model_weights = (0..n_models)
            .map(|i| models::ModelBiasEntry {
                model: format!("Model {i}"),
                current_temp_f: Some(60.0),
                observed_temp_f: Some(62.5),
                bias_f: Some(-2.5),
                weight_pct: (100 / n_models.max(1)) as u8,
            })
            .collect();
        let today = models::DailyForecast {
            date: "2026-12-21".into(),
            day_label: "Mon Dec 21".into(),
            high_min_f: 62,
            high_max_f: 66,
            low_min_f: 40,
            low_max_f: 44,
            condition: "Partly Cloudy".into(),
            icon: "partly-cloudy".into(),
            precip_chance_pct: 15,
            precip_type: "None".into(),
            humidity_min_pct: 45,
            humidity_max_pct: 75,
            uv_index_max: Some(4.0),
            sunrise: Some("7:12 AM".into()),
            sunset: Some("5:02 PM".into()),
            special_events: vec![],
            confidence_pct: 85,
            pressure_inhg: None,
            pressure_min_inhg: None,
            pressure_max_inhg: None,
            pressure_trend: None,
            precip_intensity: None,
            precip_arrival: None,
            freezing_fog_pct: None,
            freezing_fog_label: None,
            min_visibility_mi: None,
            csgd_rainfall: None,
            min_bridge_temp_f: None,
            min_road_temp_f: None,
            bridge_ice_risk_pct: None,
        };
        let hourly = (0..6)
            .map(|h| models::HourlyForecast {
                time_iso: format!("2026-12-21T{:02}:00", 12 + h),
                hour_label: format!("{} PM", if h == 0 { 12 } else { h }),
                temp_min_f: 58 + h as i32,
                temp_max_f: 62 + h as i32,
                precip_chance_pct: 15,
                precip_severity: "None".into(),
                precip_type: "None".into(),
                humidity_min_pct: 50,
                humidity_max_pct: 60,
                condition: "Partly Cloudy".into(),
                icon: "partly-cloudy".into(),
                uv_index: 3.0,
                wind_mph: 8,
                is_sunrise_hour: false,
                is_sunset_hour: false,
                sunrise_time: None,
                sunset_time: None,
                pressure_inhg: None,
                visibility_mi: None,
                freezing_fog_pct: None,
                bridge_temp_f: None,
                road_temp_f: None,
                bridge_ice_risk_pct: None,
                road_ice_risk_pct: None,
                pavement_state: None,
            })
            .collect();
        HomeResponse {
            location: loc,
            meta: models::FailoverMeta {
                source_mode: "heeler_ai".into(),
                ai_active: true,
                ai_model: Some("heeler-met:14b-v6".into()),
                fallback_reason: None,
                generated_at: "2026-12-21T18:00:00Z".into(),
                models_used: (0..n_models).map(|i| format!("M{i}")).collect(),
            },
            alerts: vec![],
            current: models::CurrentConditions {
                temp_f: 62.5,
                feels_like_f: 62.5,
                humidity_pct: 55,
                dewpoint_f: 46.0,
                wind_mph: 8.0,
                wind_dir: "SW".into(),
                condition: "Partly Cloudy".into(),
                uv_index: 3.0,
                observation_station: "KSRC".into(),
                observed_at: Some("2026-12-21T17:55:00Z".into()),
                heat_risk_level: None,
                heat_risk_label: None,
                wbgt_f: None,
                wbgt_source: None,
                ehf_c2: None,
                ehf_label: None,
                heat_risk_7d: None,
                pressure_inhg: None,
                pressure_hpa: None,
                pressure_trend: None,
                visibility_mi: None,
                freezing_fog_pct: None,
                freezing_fog_label: None,
            },
            today: today.clone(),
            hourly,
            weekly: vec![today],
            severe_summary: models::SevereSummaryCard {
                tornado_prob_pct: 0,
                tornado_intensity: 0,
                tornado_sig: 0,
                wind_prob_pct: 0,
                wind_intensity: 0,
                wind_sig: 0,
                hail_prob_pct: 0,
                hail_intensity: 0,
                hail_sig: 0,
                headline: "No significant severe weather expected".into(),
                arrival_window: None,
                arrival_t10: None,
                arrival_t50: None,
                arrival_t90: None,
                end_window: None,
                spc_category: "NONE".into(),
            },
            ai_briefing: models::AiBriefing {
                headline: "Mild Afternoon".into(),
                summary: "Mild afternoon across central Arkansas.".into(),
                model_reasoning: "Consensus agrees.".into(),
                special_events: vec![],
                confidence_note: "High confidence.".into(),
            },
            model_weights,
            on_this_day: None,
            precip_outlook: None,
            road_weather: None,
            arrival_timings: None,
            nwp_nowcast_base: None,
        }
    }

    #[test]
    fn precip_outlook_handles_arrival_intensity_ongoing_and_winter_changeover() {
        let mut resp = build_synthetic_home(4);
        resp.today.date = "2026-12-26".into();
        resp.today.precip_chance_pct = 87;
        resp.today.precip_type = "Rain".into();
        resp.current.condition = "Overcast / Cloudy".into();
        let make_hr = |iso: &str, lbl: &str, pop: u8, sev: &str, pt: &str, cond: &str| models::HourlyForecast {
            time_iso: iso.into(),
            hour_label: lbl.into(),
            temp_min_f: 45,
            temp_max_f: 48,
            precip_chance_pct: pop,
            precip_severity: sev.into(),
            precip_type: pt.into(),
            humidity_min_pct: 70,
            humidity_max_pct: 85,
            condition: cond.into(),
            icon: "rain".into(),
            uv_index: 0.0,
            wind_mph: 10,
            is_sunrise_hour: false,
            is_sunset_hour: false,
            sunrise_time: None,
            sunset_time: None,
            pressure_inhg: None,
            visibility_mi: None,
            freezing_fog_pct: None,
            bridge_temp_f: None,
            road_temp_f: None,
            bridge_ice_risk_pct: None,
            road_ice_risk_pct: None,
            pavement_state: None,
        };
        // 1. Evening rain arrival with taper overnight (and non-thunder "Severe" clamped to "Heavy")
        resp.hourly = vec![
            make_hr("2026-12-26T16:00", "4 PM", 1, "None", "None", "Overcast / Cloudy"),
            make_hr("2026-12-26T17:00", "5 PM", 10, "Light", "Rain", "Light Drizzle"),
            make_hr("2026-12-26T18:00", "6 PM", 22, "Light", "Rain", "Light Drizzle"),
            make_hr("2026-12-26T19:00", "7 PM", 55, "Light", "Rain", "Light Rain"),
            make_hr("2026-12-26T20:00", "8 PM", 83, "Moderate", "Rain", "Rain Showers"),
            make_hr("2026-12-26T21:00", "9 PM", 87, "Heavy", "Rain", "Heavy Rain"),
            make_hr("2026-12-27T00:00", "12 AM", 45, "Light", "Rain", "Light Rain"),
            make_hr("2026-12-27T01:00", "1 AM", 15, "None", "None", "Overcast / Cloudy"),
        ];
        let po = compute_precip_outlook(&resp.hourly, &resp.today, &resp.current).expect("should detect rain");
        assert!(!po.is_ongoing);
        assert_eq!(po.precip_type, "Rain");
        assert_eq!(po.intensity, "Heavy");
        assert_eq!(po.arrival_label, "Around 7 PM");
        assert_eq!(po.end_label.as_deref(), Some("1 AM"));
        assert_eq!(po.peak_chance_pct, 87);

        // 2. Winter changeover (Rain -> Freezing Rain)
        resp.hourly = vec![
            make_hr("2026-12-26T18:00", "6 PM", 10, "None", "None", "Cloudy"),
            make_hr("2026-12-26T19:00", "7 PM", 60, "Light", "Rain", "Light Rain"),
            make_hr("2026-12-26T20:00", "8 PM", 80, "Moderate", "Freezing Rain", "Freezing Rain"),
            make_hr("2026-12-26T21:00", "9 PM", 15, "None", "None", "Cloudy"),
        ];
        let ice = compute_precip_outlook(&resp.hourly, &resp.today, &resp.current).expect("should detect changeover");
        assert_eq!(ice.precip_type, "Rain to Freezing Rain");
        assert_eq!(ice.intensity, "Moderate");
        assert_eq!(ice.arrival_label, "Around 7 PM");
        assert_eq!(ice.end_label.as_deref(), Some("9 PM"));

        // 3. Dry day returns None
        resp.today.precip_chance_pct = 5;
        resp.today.precip_type = "None".into();
        resp.hourly = vec![
            make_hr("2026-12-26T16:00", "4 PM", 5, "None", "None", "Partly Cloudy"),
            make_hr("2026-12-26T17:00", "5 PM", 10, "None", "None", "Partly Cloudy"),
        ];
        assert!(compute_precip_outlook(&resp.hourly, &resp.today, &resp.current).is_none());
    }

    #[test]
    fn nowcast_seamless_blend_is_idempotent_and_restores_nwp_baseline() {
        let mut resp = build_synthetic_home(10);
        // First call snapshots the immutable pre-nowcast NWP baseline
        apply_nowcast_seamless_blend(&mut resp);
        reconcile_home_forecast(&mut resp);
        assert!(resp.nwp_nowcast_base.is_some());
        let first_pop = resp.hourly[0].precip_chance_pct;
        let first_cond = resp.hourly[0].condition.clone();
        let first_today_pop = resp.today.precip_chance_pct;

        // Simulate stale storm contamination on cached slot before a second blend call
        resp.hourly[0].precip_chance_pct = 95;
        resp.hourly[0].condition = "Heavy Storm".into();
        resp.hourly[0].icon = "storm".into();
        resp.today.precip_chance_pct = 95;

        // Second call MUST restore from `nwp_nowcast_base` and produce identical output (100% idempotent!)
        apply_nowcast_seamless_blend(&mut resp);
        reconcile_home_forecast(&mut resp);
        assert_eq!(resp.hourly[0].precip_chance_pct, first_pop);
        assert_eq!(resp.hourly[0].condition, first_cond);
        assert_eq!(resp.today.precip_chance_pct, first_today_pop);
    }

    #[test]
    fn realtime_bias_nudging_protects_primary_ensemble_daily_high_low() {
        // Primary 10-model Open-Meteo + ML-MOS response with +2.5°F live obs delta:
        // hourly[0] should nudge toward live obs, while today.high_min_f / low_min_f MUST stay untouched!
        let mut resp = build_synthetic_home(10);
        let orig_hi_min = resp.today.high_min_f;
        let orig_hi_max = resp.today.high_max_f;
        let orig_lo_min = resp.today.low_min_f;
        let orig_lo_max = resp.today.low_max_f;
        let orig_h0_min = resp.hourly[0].temp_min_f;

        // Live temp is +2.5°F warmer than h0 mid (60.0°F -> 62.5°F):
        // hourly[0] nudges +3°F, while returned daily high nudge MUST be 0 for primary 10-model OM!
        let daily_applied = apply_realtime_bias_nudging(&mut resp, 62.5, None);
        assert_eq!(daily_applied, 0, "primary 10-model daily high nudge must be 0, got {daily_applied}");
        assert!(resp.hourly[0].temp_min_f >= orig_h0_min + 2, "hourly[0] must nudge toward live obs");
        assert_eq!(resp.today.high_min_f, orig_hi_min, "primary 10-model daily high must NOT be double-nudged");
        assert_eq!(resp.today.high_max_f, orig_hi_max);
        assert_eq!(resp.today.low_min_f, orig_lo_min, "primary 10-model daily low must NOT be double-nudged");
        assert_eq!(resp.today.low_max_f, orig_lo_max);

        // Tier-2 NWS fallback (only 1 model) with +3.0°F delta SHOULD nudge daily high!
        let mut tier2 = build_synthetic_home(1);
        let t2_orig_hi = tier2.today.high_min_f;
        let t2_daily = apply_realtime_bias_nudging(&mut tier2, 63.0, None);
        assert!(t2_daily >= 1 && tier2.today.high_min_f > t2_orig_hi, "Tier-2 NWS fallback should still nudge daily high");
    }

    #[test]
    fn mesoscale_25mi_smoothing_and_robust_precip_eliminate_grid_spikes_and_holes() {
        // 1. Single-model GFS convective bomb (4.69" vs Euro 0.52" / GEM 0.69") must be robustly capped
        let robust = robust_precip_wavg(&[(0.45, 0.52), (0.35, 4.69), (0.20, 0.69)], 0.50);
        assert!(robust < 1.25, "GFS 4.69\" outlier should be capped cleanly, got {robust}");
        // Genuine 3-model heavy rain consensus (2.2", 2.5", 2.8") stays untouched
        let consensus_heavy = robust_precip_wavg(&[(0.45, 2.2), (0.35, 2.5), (0.20, 2.8)], 0.50);
        assert!((consensus_heavy - 2.425).abs() < 0.01, "true heavy consensus must remain intact, got {consensus_heavy}");

        // 2. 4-mile adjacent cities (Fort Smith vs Van Buren) converge smoothly without a 0%->15% cliff
        let coords = vec![
            (35.3859, -94.3985), // Fort Smith
            (35.4368, -94.3483), // Van Buren (~6 km away)
            (33.6290, -91.7910), // Monticello (hole center)
            (34.2284, -92.0032), // Pine Bluff (~69 km N)
            (33.2076, -92.6663), // El Dorado (~94 km WSW)
            (33.1287, -91.9646), // Crossett (~58 km S)
            (33.4101, -91.0618), // Greenville (~72 km ESE)
        ];
        let smoothed = smooth_mesoscale_25mi(&coords, &[0.0, 15.0, 0.0, 10.0, 15.0, 15.0, 15.0]);
        assert!(
            (smoothed[1] - smoothed[0]).abs() < 3.0,
            "4-mile neighbors must not cliff-diverge: FS={:.1}, VB={:.1}",
            smoothed[0],
            smoothed[1]
        );
        assert!(
            smoothed[2] >= 4.0,
            "Monticello 0% hole surrounded by 10-15% corridor should fill smoothly, got {:.1}",
            smoothed[2]
        );

        // 3. Isolated single-point Heeler Sig outlier (1.0 surrounded by 0.0) MUST damp strictly < 0.55
        //    even in sparse rural SE/E Arkansas (Monticello/Helena/Greenville), while a real multi-city corridor preserves >= 0.70!
        let sig_isolated = smooth_mesoscale_sig(&coords, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert!(sig_isolated[6] < 0.55, "isolated rural 1-city sig spike must damp <0.55, got {:.2}", sig_isolated[6]);
        // Tight cluster: single-point spike with 3 nearby 0.0 hubs (<50 km) damps below 0.55
        let tight = vec![
            (34.75, -92.29),
            (34.97, -92.02),
            (34.87, -92.11),
            (35.09, -91.90),
        ];
        let tight_spike = smooth_mesoscale_sig(&tight, &[0.0, 1.0, 0.0, 0.0]);
        assert!(tight_spike[1] < 0.55, "isolated 1-city sig spike should damp <0.55, got {:.2}", tight_spike[1]);
        let tight_corridor = smooth_mesoscale_sig(&tight, &[1.0, 1.0, 1.0, 1.0]);
        assert!(tight_corridor[1] >= 0.99, "multi-city sig corridor must preserve 1.0, got {:.2}", tight_corridor[1]);

        // 4. Quiet day (all 0.0) stays strictly 0.0
        let quiet = smooth_mesoscale_25mi(&coords, &[0.0; 7]);
        assert!(quiet.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn continuous_tornado_sig_eliminates_srh_cliff_and_preserves_tiers() {
        // 1. Smooth continuity across the old hard SRH=260 binary cliff (zero sudden jump!)
        let s259 = compute_continuous_tornado_sig_raw(1, 5.5, 1.2, 1.45, 259, 22.0, 40.0, 840.0, 62.0, 1.0, 15, 0, 25);
        let s261 = compute_continuous_tornado_sig_raw(1, 5.5, 1.2, 1.45, 261, 22.0, 40.0, 840.0, 62.0, 1.0, 15, 0, 25);
        assert!(
            (s261 - s259).abs() < 0.03,
            "SRH 259->261 must transition smoothly with no cliff: s259={:.3}, s261={:.3}",
            s259,
            s261
        );

        // 2. Blended live STP (1.00) + SRH 251 + CAPE 665 + Td 60 (Dec 22 De Queen live case) retains strong Sig (>=0.90),
        //    whereas stabilized STP 0.41 + SRH 155 (Dec 22 Little Rock 21Z) drops cleanly below 0.20!
        let de_queen = compute_continuous_tornado_sig_raw(1, 5.5, 1.0, 1.00, 251, 20.0, 38.0, 665.0, 60.0, 1.0, 10, 0, 20);
        let stabilized = compute_continuous_tornado_sig_raw(1, 5.0, 0.8, 0.41, 155, 16.0, 32.0, 410.0, 60.0, 1.0, 5, 0, 15);
        assert!(de_queen >= 0.90, "blended STP=1.00 + SRH=251 should stay >=0.90, got {:.3}", de_queen);
        assert!(stabilized < 0.20, "stabilized STP=0.41 + SRH=155 should drop <0.20, got {:.3}", stabilized);

        // 3. Quiet/marginal setup stays strictly 0.0; violent outbreak returns 2.0 (High Sig)
        let marginal = compute_continuous_tornado_sig_raw(1, 2.0, 0.3, 0.30, 120, 14.0, 25.0, 250.0, 55.0, 0.4, 0, 0, 10);
        assert_eq!(marginal, 0.0);
        let violent = compute_continuous_tornado_sig_raw(1, 22.0, 6.2, 4.20, 380, 35.0, 58.0, 2100.0, 67.0, 1.0, 45, 30, 65);
        assert_eq!(violent, 2.0);
    }

    #[test]
    fn smooth_arrival_timing_prevents_nearby_jumps_and_past_windows() {
        // 1. Bimodal Euro (12 AM = rel 18) vs GFS (5 AM = rel 23) near-tie across Beebe & Searcy (15 mi apart):
        //    must NEVER jump 5 hours between adjacent towns!
        let mut beebe_c = [0.0_f64; 24];
        let mut searcy_c = [0.0_f64; 24];
        beebe_c[17] = 20.0; beebe_c[18] = 28.0; beebe_c[19] = 22.0; beebe_c[23] = 24.0;
        searcy_c[17] = 19.0; searcy_c[18] = 26.0; searcy_c[19] = 21.0; searcy_c[23] = 26.5;
        let mut heber_c = [0.0_f64; 24];
        // Stale past afternoon shower at 4 PM (rel 10) + real midnight squall line (rel 18)
        heber_c[10] = 29.0; heber_c[18] = 24.0; heber_c[19] = 20.0;

        let coords = vec![
            (35.09, -91.90), // Beebe
            (35.25, -91.74), // Searcy
            (35.49, -92.03), // Heber Springs
        ];
        // At 6:30 PM CT (rel ~12 -> min_rel_hr = 11), Heber's 4 PM (rel 10) shower has ended!
        let hrs = smooth_mesoscale_arrival_hours(&coords, &[beebe_c, searcy_c, heber_c], &[6, 6, 6], Some(11));
        let h_beebe = hrs[0].expect("beebe");
        let h_searcy = hrs[1].expect("searcy");
        let h_heber = hrs[2].expect("heber");
        let circ_diff = |a: usize, b: usize| {
            let d = a.abs_diff(b);
            d.min(24 - d)
        };
        assert!(
            circ_diff(h_beebe, h_searcy) <= 1,
            "Beebe ({}h) and Searcy ({}h) must agree within 1h!",
            h_beebe,
            h_searcy
        );
        assert!(
            circ_diff(h_beebe, h_heber) <= 1,
            "Heber Springs ({}h) must track active overnight squall line with Beebe ({}h), not past 4 PM!",
            h_heber,
            h_beebe
        );

        // 2. True West -> East frontal progression across Arkansas (Fort Smith -> Little Rock -> Forrest City) stays intact!
        let mut fs_c = [0.0_f64; 24]; fs_c[14] = 35.0; fs_c[15] = 40.0; // 8-9 PM
        let mut lr_c = [0.0_f64; 24]; lr_c[18] = 38.0; lr_c[19] = 35.0; // 12-1 AM
        let mut fc_c = [0.0_f64; 24]; fc_c[21] = 35.0; fc_c[22] = 38.0; // 3-4 AM
        let w2e_coords = vec![(35.39, -94.40), (34.75, -92.29), (35.01, -90.79)];
        let w2e = smooth_mesoscale_arrival_hours(&w2e_coords, &[fs_c, lr_c, fc_c], &[6, 6, 6], None);
        assert!(matches!(w2e[0], Some(20) | Some(21))); // Fort Smith ~8-9 PM
        assert!(matches!(w2e[1], Some(0) | Some(1))); // Little Rock ~12-1 AM
        assert!(matches!(w2e[2], Some(3) | Some(4))); // Forrest City ~3-4 AM
    }

    #[test]
    fn security_helpers_block_proxy_headers_rebinding_and_cross_scope_dos() {
        // 1. Constant-time secret equality
        assert!(ct_eq_secret("super-secret-token-123456", "super-secret-token-123456"));
        assert!(!ct_eq_secret("super-secret-token-123456", "super-secret-token-123457"));
        assert!(!ct_eq_secret("short", "longer-secret"));

        // 2. Expanded proxy detection catches RFC 7239 Forwarded, Via, X-Forwarded-Host, CF-Visitor
        for hdr in [
            "cf-connecting-ip",
            "x-forwarded-for",
            "x-real-ip",
            "cf-ray",
            "forwarded",
            "via",
            "x-forwarded-host",
            "x-forwarded-proto",
            "true-client-ip",
            "cf-visitor",
        ] {
            let mut h = HeaderMap::new();
            h.insert(
                axum::http::header::HeaderName::from_static(hdr),
                HeaderValue::from_static("1.2.3.4"),
            );
            assert!(is_proxied_request(&h), "Expected {} to trigger is_proxied_request", hdr);
        }

        // 3. Loopback Host validation rejects DNS-rebinding hostnames
        let mut ok_host = HeaderMap::new();
        ok_host.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        assert!(is_valid_loopback_host(&ok_host));
        let mut bad_host = HeaderMap::new();
        bad_host.insert(header::HOST, HeaderValue::from_static("evil.example:8000"));
        assert!(!is_valid_loopback_host(&bad_host));

        // 4. Per-scope rate limiter isolation: exhausting "ping" does NOT block "push_sub"
        let rl = EphemeralRateLimiter::new();
        let peer: IpAddr = "203.0.113.10".parse().unwrap();
        let empty = HeaderMap::new();
        assert!(rl.check_and_record(&empty, peer, "ping", 2, 60));
        assert!(rl.check_and_record(&empty, peer, "ping", 2, 60));
        assert!(!rl.check_and_record(&empty, peer, "ping", 2, 60));
        assert!(rl.check_and_record(&empty, peer, "push_sub", 2, 900));

        // 5. Spoofed cf-connecting-ip from non-loopback peer without valid origin secret is ignored
        let mut spoof = HeaderMap::new();
        spoof.insert("cf-ray", HeaderValue::from_static("fake-ray"));
        spoof.insert("cf-connecting-ip", HeaderValue::from_static("198.51.100.77"));
        let resolved = EphemeralRateLimiter::normalize_client_ip(&spoof, peer, false);
        assert_eq!(resolved, peer);

        // 6. Strict radar scan_key rejects old dates and malformed basenames
        let today_str = Utc::now().format("%Y/%m/%d").to_string();
        let valid_key = format!("unidata-nexrad-level2/{}/KLZK/KLZK20261224_000000_V06", today_str);
        assert!(services::radar::validate_scan_key("KLZK", &valid_key).is_ok());
        assert!(services::radar::validate_scan_key(
            "KLZK",
            "unidata-nexrad-level2/2020/01/01/KLZK/KLZK20200101_000000_V06"
        )
        .is_err());
        assert!(services::radar::validate_scan_key(
            "KLZK",
            &format!("unidata-nexrad-level2/{}/KLZK/NOTSITE_123", today_str)
        )
        .is_err());
    }

    #[test]
    fn live_radar_overlay_prevents_single_cell_overescalation_to_enhanced() {
        // 1. Exact Dec 26, 2026 Texarkana low-CAPE cell (ProbTor=17%, ProbWind=37%, MESH=0.88", MAXLLAZ=17.0, CAPE=169):
        //    Must stay Level 1/5 Marginal (tor=2%, wnd=5%, hail=5%), NEVER jump to Level 3/5 Enhanced (15% Tornado)!
        let (tor, ts, wnd, ws, hail, hs) = compute_live_radar_overlay_floors(
            169,
            Some((17, 37, 25, 0.88, 17.0)),
            Some((0.88, 12.0)),
        );
        assert_eq!(tor, 2, "Low-ProbTor/low-CAPE cell must cap at 2% Marginal tornado, not 15% Enhanced");
        assert_eq!(ts, 0);
        assert_eq!(wnd, 5);
        assert_eq!(ws, 0);
        assert_eq!(hail, 5, "Sub-severe 0.88\" MESH must cap at 5% Marginal hail, not 15% Slight");
        assert_eq!(hs, 0);

        // 2. Clear-air terrain clutter (CAPE=0, AzShear=21.0 near Van Buren): zero escalation!
        let (tor0, _, wnd0, _, hail0, _) = compute_live_radar_overlay_floors(
            0,
            None,
            Some((0.0, 21.0)),
        );
        assert_eq!((tor0, wnd0, hail0), (0, 0, 0));

        // 3. Genuine strong tornadic supercell (ProbTor=70%, MAXLLAZ=10.5, MESH=1.25", CAPE=1200) DOES escalate cleanly:
        let (tor_hi, ts_hi, _, _, hail_hi, _) = compute_live_radar_overlay_floors(
            1200,
            Some((70, 55, 60, 1.25, 10.5)),
            Some((1.25, 13.0)),
        );
        assert_eq!(tor_hi, 10);
        assert_eq!(ts_hi, 0);
        assert_eq!(hail_hi, 15);

        // 4. Violent tornado emergency cell (ProbTor=80%, MAXLLAZ=13.0, CAPE=1800) escalates to 15% Sig:
        let (tor_sig, ts_sig, _, _, _, _) = compute_live_radar_overlay_floors(
            1800,
            Some((80, 75, 70, 1.80, 13.0)),
            None,
        );
        assert_eq!(tor_sig, 15);
        assert_eq!(ts_sig, 1);

        // 5. Active NWS Severe Thunderstorm Warning (Tornado Possible, 60 MPH, 1.00" hail) floors Day 1 cleanly:
        let lafayette_poly = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[-93.98, 33.05], [-94.03, 33.13], [-93.78, 33.29], [-93.67, 33.07], [-93.98, 33.05]]]
        });
        let svr_tor_pos = models::AlertItem {
            id: "test-svr".into(),
            event: "Severe Thunderstorm Warning".into(),
            severity: "Severe".into(),
            urgency: "Immediate".into(),
            certainty: "Observed".into(),
            category: "warning".into(),
            headline: "Severe Thunderstorm Warning".into(),
            area_desc: "Lafayette, AR; Miller, AR".into(),
            description: String::new(),
            instruction: None,
            effective: None,
            expires: None,
            sender_name: "NWS Shreveport LA".into(),
            local_match: false,
            geometry: Some(lafayette_poly.clone()),
            tornado_detection: Some("POSSIBLE".into()),
            max_wind_gust: Some("60 MPH".into()),
            max_hail_size: Some("1.00\"".into()),
            storm_motion: None,
            damage_threat: None,
            is_pds: false,
            is_emergency: false,
            ugc_codes: vec!["ARC073".into(), "ARC091".into()],
        };
        assert_eq!(
            compute_live_nws_warning_floors(&svr_tor_pos),
            (2, 0, 5, 0, 5, 0),
            "SVR with Tornado Possible + 60 MPH + 1.00\" hail must set 2% Tor / 5% Wind / 5% Hail (Level 1/5)"
        );
        assert!(point_near_alert_polygon(33.4418, -94.0477, &lafayette_poly, 25.0), "Texarkana is within 25 mi");
        assert!(!point_near_alert_polygon(34.7465, -92.2896, &lafayette_poly, 25.0), "Little Rock is >120 mi away");

        // 6. Active Tornado Warning floors: Radar Indicated -> 5%, PDS/Emergency -> 10% Sig
        let mut tor_warn = svr_tor_pos.clone();
        tor_warn.event = "Tornado Warning".into();
        tor_warn.tornado_detection = Some("RADAR INDICATED".into());
        assert_eq!(compute_live_nws_warning_floors(&tor_warn), (5, 0, 0, 0, 0, 0));
        tor_warn.is_pds = true;
        assert_eq!(compute_live_nws_warning_floors(&tor_warn), (10, 1, 0, 0, 0, 0));

        // 7. Independent Heeler General Thunderstorm scale:
        //    Clear/cold stratiform rain -> 0% (None); elevated cool-season shower -> Scattered; warm-season storm -> Widespread
        assert_eq!(services::ensemble::quantize_thunder_pct(compute_independent_thunder_raw(0.0, 0.50, 0, 0, 1)), 0);
        let cool_th = services::ensemble::quantize_thunder_pct(compute_independent_thunder_raw(190.0, 0.25, 40, 50, 1));
        assert!(cool_th >= 35 && cool_th < 60, "Expected Scattered (35-55%), got {}%", cool_th);
        assert_eq!(services::ensemble::thunder_tier_label(cool_th), "Scattered");
        let warm_th = services::ensemble::quantize_thunder_pct(compute_independent_thunder_raw(900.0, 0.30, 75, 70, 1));
        assert!(warm_th >= 60, "Expected Widespread (60%+), got {}%", warm_th);
        assert_eq!(services::ensemble::thunder_tier_label(warm_th), "Widespread");
    }
}
