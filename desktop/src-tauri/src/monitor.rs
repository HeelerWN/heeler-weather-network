use crate::config::{is_allowed_server_url, AlertScope, DesktopConfig};
use reqwest::Client;
use serde_json::Value;
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tauri::{AppHandle, Emitter};
use tauri_plugin_notification::NotificationExt;
use tokio::sync::Notify;

const NWS_DOMAIN_ALERTS_URL: &str = "https://api.weather.gov/alerts/active?area=AR,MO,TN,MS,LA,TX,OK";
const USER_AGENT: &str = concat!("HeelerWeatherNetwork-Desktop/", env!("CARGO_PKG_VERSION"), " (https://heelerwn.com)");
const POLL_INTERVAL_SECS: u64 = 90;
const MAX_SEEN_IDS: usize = 400;

#[derive(Debug, Clone)]
pub struct WarningAlert {
    pub id: String,
    pub event: String,
    pub severity: String,
    pub headline: String,
    pub area_desc: String,
    pub sender_name: String,
    pub ugc_codes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CheckSummary {
    pub total_active: usize,
    pub high_priority_active: usize,
    pub source_label: String,
    pub fetch_ok: bool,
}

/// Shared runtime handle so tray menu actions can trigger an immediate check or inspect state.
pub struct MonitorRuntime {
    pub config: Arc<RwLock<DesktopConfig>>,
    pub config_dir: std::path::PathBuf,
    pub wake_now: Arc<Notify>,
    pub manual_check_requested: Arc<AtomicBool>,
    pub status_menu_item: tauri::menu::MenuItem<tauri::Wry>,
}

/// Spawn the background severe weather warning monitor.
/// Continues running smoothly even when the main window is hidden in the system tray.
pub fn spawn_background_monitor(app: AppHandle, runtime: Arc<MonitorRuntime>) {
    tauri::async_runtime::spawn(async move {
        let http = Client::builder()
            .timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(USER_AGENT)
            .build()
            .unwrap_or_else(|_| Client::new());

        let mut seen_set: HashSet<String> = HashSet::new();
        let mut seen_order: VecDeque<String> = VecDeque::new();
        if let Ok(cfg) = runtime.config.read() {
            for id in &cfg.seen_alert_ids {
                if seen_set.insert(id.clone()) {
                    seen_order.push_back(id.clone());
                }
            }
        }

        // Short startup delay so the tray icon and main window finish initializing first
        tokio::time::sleep(Duration::from_secs(4)).await;

        let mut manual_trigger = false;
        loop {
            let cfg = runtime
                .config
                .read()
                .map(|g| g.clone())
                .unwrap_or_default();

            let (summary, seen_changed) =
                run_alert_check(&app, &http, &cfg, &mut seen_set, &mut seen_order, manual_trigger).await;
            if seen_changed {
                if let Ok(mut w) = runtime.config.write() {
                    w.seen_alert_ids = seen_order.iter().cloned().collect();
                    w.save(&runtime.config_dir);
                }
            }
            update_tray_status(&app, &runtime.status_menu_item, &cfg, &summary);

            manual_trigger = tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(POLL_INTERVAL_SECS)) => false,
                _ = runtime.wake_now.notified() => runtime.manual_check_requested.swap(false, Ordering::SeqCst),
            };
        }
    });
}

fn alert_priority_rank(alert: &WarningAlert, matches_county: bool) -> i32 {
    let ev = alert.event.to_ascii_lowercase();
    let local_bonus = if matches_county { 1000 } else { 0 };
    let event_rank = if ev.contains("tornado emergency") {
        500
    } else if ev.contains("tornado warning") {
        450
    } else if ev.contains("flash flood emergency") {
        420
    } else if ev.contains("extreme wind warning") {
        380
    } else if ev.contains("severe thunderstorm warning") || ev.contains("flash flood warning") {
        300
    } else if ev.contains("ice storm warning") || ev.contains("blizzard warning") || ev.contains("winter storm warning") {
        260
    } else if ev.contains("dust storm warning") || ev.contains("snow squall warning") {
        240
    } else if ev.contains("warning") {
        180
    } else if ev.contains("tornado watch") {
        150
    } else if ev.contains("watch") {
        100
    } else {
        40
    };
    local_bonus + event_rank
}

async fn run_alert_check(
    app: &AppHandle,
    http: &Client,
    cfg: &DesktopConfig,
    seen_set: &mut HashSet<String>,
    seen_order: &mut VecDeque<String>,
    manual_trigger: bool,
) -> (CheckSummary, bool) {
    let (mut alerts, source_label, fetch_ok) = fetch_alerts_with_failover(http, &cfg.server_url).await;

    // Sort highest-priority & local county alerts FIRST so a local Tornado Warning can never be dropped by the 6-toast cap
    alerts.sort_by(|a, b| {
        let ma = matches_monitored_area(a, &cfg.monitored_county, &cfg.monitored_name, &cfg.monitored_state);
        let mb = matches_monitored_area(b, &cfg.monitored_county, &cfg.monitored_name, &cfg.monitored_state);
        alert_priority_rank(b, mb).cmp(&alert_priority_rank(a, ma))
    });

    let active_ids: HashSet<&str> = alerts.iter().map(|a| a.id.as_str()).collect();
    let mut high_priority_active = 0usize;
    let mut new_notifications_sent = 0usize;
    let mut seen_changed = false;
    let unit_short = if cfg.monitored_state.eq_ignore_ascii_case("LA") { "Parish" } else { "Co." };

    for alert in &alerts {
        let in_ar = alert_affects_arkansas(alert);
        let matches_county =
            matches_monitored_area(alert, &cfg.monitored_county, &cfg.monitored_name, &cfg.monitored_state);
        let is_severe = is_life_safety_severe(&alert.event, &alert.severity);
        let is_actionable = is_severe || is_county_watch_or_warning(&alert.event);

        if is_severe && (in_ar || matches_county) {
            high_priority_active += 1;
        }

        let should_notify = match cfg.alert_scope {
            AlertScope::StatewideSevere => (is_severe && in_ar) || (matches_county && is_actionable),
            AlertScope::CountyOnly => matches_county && is_actionable,
        };

        if !should_notify {
            continue;
        }

        if seen_set.contains(&alert.id) {
            continue;
        }

        // Remember ID so we never spam duplicate desktop notifications; protect still-active alerts from eviction
        seen_set.insert(alert.id.clone());
        seen_order.push_back(alert.id.clone());
        seen_changed = true;
        let mut scanned = 0usize;
        while seen_order.len() > MAX_SEEN_IDS && scanned < seen_order.len() {
            if let Some(oldest) = seen_order.pop_front() {
                if active_ids.contains(oldest.as_str()) {
                    seen_order.push_back(oldest);
                } else {
                    seen_set.remove(&oldest);
                }
            }
            scanned += 1;
        }

        let title = if matches_county {
            format!(
                "⚠ {} — {} {}, {}",
                alert.event,
                cfg.monitored_county,
                unit_short,
                cfg.monitored_state.to_ascii_uppercase()
            )
        } else {
            format!("⚠ {} (Arkansas)", alert.event)
        };

        // Cap OS notification popups to 6 per 90s cycle to prevent desktop toast storms during major outbreaks
        if new_notifications_sent < 6 {
            let body = sanitize_notification_text(&build_notification_body(alert));
            let safe_title = sanitize_notification_text(&title);
            let _ = app
                .notification()
                .builder()
                .title(&safe_title)
                .body(&body)
                .show();
        }
        new_notifications_sent += 1;
    }

    if new_notifications_sent > 0 {
        let _ = app.emit("heeler://refresh-alerts", ());
    } else if manual_trigger {
        let safe_mon_name = sanitize_notification_text(&cfg.monitored_name);
        let status_body = if !fetch_ok {
            format!(
                "Unable to reach Heeler Weather or NWS alert feeds ({}). Check your internet connection.",
                safe_mon_name
            )
        } else if alerts.is_empty() {
            format!(
                "No active Arkansas-domain NWS warnings ({} · {}).",
                safe_mon_name, source_label
            )
        } else {
            format!(
                "{} active domain alert(s) ({} high-priority severe) via {}. No new unseen warnings.",
                alerts.len(),
                high_priority_active,
                source_label
            )
        };
        let _ = app
            .notification()
            .builder()
            .title("Heeler Weather — Warning Check Complete")
            .body(&status_body)
            .show();
    }

    (
        CheckSummary {
            total_active: alerts.len(),
            high_priority_active,
            source_label,
            fetch_ok,
        },
        seen_changed,
    )
}

fn update_tray_status(
    app: &AppHandle,
    status_item: &tauri::menu::MenuItem<tauri::Wry>,
    cfg: &DesktopConfig,
    summary: &CheckSummary,
) {
    let label = if !summary.fetch_ok {
        format!(
            "Offline · Unable to reach alert feeds ({})",
            cfg.monitored_name
        )
    } else if summary.high_priority_active > 0 {
        format!(
            "⚠ {} Severe Warning(s) Active · {} ({})",
            summary.high_priority_active, cfg.monitored_name, summary.source_label
        )
    } else if summary.total_active > 0 {
        format!(
            "{} Active Domain Alert(s) · {} ({})",
            summary.total_active, cfg.monitored_name, summary.source_label
        )
    } else {
        format!(
            "All Clear · Monitoring {} ({})",
            cfg.monitored_name, summary.source_label
        )
    };

    let _ = status_item.set_text(&label);

    if let Some(tray) = app.tray_by_id("main-tray") {
        let tooltip = format!("Heeler Weather Network — {}", label);
        let _ = tray.set_tooltip(Some(&tooltip));
    }
}

async fn read_json_bounded(mut resp: reqwest::Response, max_bytes: usize) -> Option<Value> {
    let mut buf = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return None;
        }
        buf.extend_from_slice(&chunk);
    }
    serde_json::from_slice::<Value>(&buf).ok()
}

async fn fetch_alerts_with_failover(http: &Client, server_url: &str) -> (Vec<WarningAlert>, String, bool) {
    let base = server_url.trim().trim_end_matches('/');
    if !base.is_empty() && is_allowed_server_url(base) {
        let url = format!("{}/api/alerts", base);
        if let Ok(resp) = http.get(&url).send().await {
            if resp.status().is_success() {
                if let Some(val) = read_json_bounded(resp, 4 * 1024 * 1024).await {
                    let parsed = parse_heeler_alerts(&val);
                    let host = base
                        .trim_start_matches("https://")
                        .trim_start_matches("http://")
                        .to_string();
                    return (parsed, host, true);
                }
            }
        }
    }

    // Automatic direct NWS public-domain failover across AR + all 6 border states
    if let Ok(resp) = http
        .get(NWS_DOMAIN_ALERTS_URL)
        .header("Accept", "application/geo+json")
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Some(val) = read_json_bounded(resp, 4 * 1024 * 1024).await {
                return (parse_nws_geojson_alerts(&val), "NWS Direct".to_string(), true);
            }
        }
    }

    (Vec::new(), "Offline".to_string(), false)
}

fn normalize_alert_id(raw: Option<&str>, event: &str, area_desc: &str, headline: &str) -> String {
    raw.map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.strip_prefix("https://api.weather.gov/alerts/").unwrap_or(s).to_string())
        .unwrap_or_else(|| format!("{}|{}|{}", event, area_desc, headline))
}

pub fn parse_heeler_alerts(val: &Value) -> Vec<WarningAlert> {
    let Some(arr) = val.get("alerts").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let event = item.get("event")?.as_str()?.trim().to_string();
            let area_desc = item
                .get("area_desc")
                .and_then(|v| v.as_str())
                .unwrap_or("Arkansas")
                .trim()
                .to_string();
            let headline = item
                .get("headline")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let severity = item
                .get("severity")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown")
                .trim()
                .to_string();
            let sender_name = item
                .get("sender_name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let id = normalize_alert_id(
                item.get("id").and_then(|v| v.as_str()),
                &event,
                &area_desc,
                &headline,
            );
            let ugc_codes = item
                .get("ugc_codes")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(|s| s.trim().to_ascii_uppercase()))
                        .collect()
                })
                .unwrap_or_default();
            Some(WarningAlert {
                id,
                event,
                severity,
                headline,
                area_desc,
                sender_name,
                ugc_codes,
            })
        })
        .collect()
}

pub fn parse_nws_geojson_alerts(val: &Value) -> Vec<WarningAlert> {
    const DOMAIN_WFO_TOKENS: &[&str] = &[
        "little rock", "nws lzk", "tulsa", "nws tsa", "memphis", "nws meg",
        "shreveport", "nws shv", "springfield", "nws sgf", "jackson", "nws jan",
        "paducah", "nws pah",
    ];
    let Some(features) = val.get("features").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    features
        .iter()
        .filter_map(|feat| {
            let props = feat.get("properties")?;
            let event = props.get("event")?.as_str()?.trim().to_string();
            let area_desc = props
                .get("areaDesc")
                .and_then(|v| v.as_str())
                .unwrap_or("Arkansas")
                .trim()
                .to_string();
            let headline = props
                .get("headline")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let severity = props
                .get("severity")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown")
                .trim()
                .to_string();
            let sender_name = props
                .get("senderName")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let ugc_codes: Vec<String> = props
                .get("geocode")
                .and_then(|g| g.get("UGC"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(|s| s.trim().to_ascii_uppercase()))
                        .collect()
                })
                .unwrap_or_default();
            // Filter 7-state NWS direct failover strictly to AR + bordering domain WFOs
            // so alerts in El Paso / New Orleans / St. Louis never inflate tray counts!
            let sender_lc = sender_name.to_ascii_lowercase();
            let in_domain = ugc_codes.iter().any(|u| u.starts_with("AR"))
                || area_desc.contains(", AR")
                || DOMAIN_WFO_TOKENS.iter().any(|w| sender_lc.contains(w));
            if !in_domain && !sender_lc.is_empty() {
                return None;
            }
            let id = normalize_alert_id(
                props
                    .get("id")
                    .and_then(|v| v.as_str())
                    .or_else(|| feat.get("id").and_then(|v| v.as_str())),
                &event,
                &area_desc,
                &headline,
            );
            Some(WarningAlert {
                id,
                event,
                severity,
                headline,
                area_desc,
                sender_name,
                ugc_codes,
            })
        })
        .collect()
}

pub fn is_life_safety_severe(event: &str, severity: &str) -> bool {
    let ev = event.to_ascii_lowercase();
    let sev = severity.to_ascii_lowercase();
    ev.contains("tornado warning")
        || ev.contains("tornado emergency")
        || ev.contains("severe thunderstorm warning")
        || ev.contains("flash flood warning")
        || ev.contains("flash flood emergency")
        || ev.contains("extreme wind warning")
        || ev.contains("dust storm warning")
        || ev.contains("snow squall warning")
        || ev.contains("blizzard warning")
        || ev.contains("ice storm warning")
        || ev.contains("winter storm warning")
        || ev.contains("tornado watch")
        || ev.contains("red flag warning")
        || sev == "extreme"
}

pub fn is_county_watch_or_warning(event: &str) -> bool {
    let ev = event.to_ascii_lowercase();
    ev.contains("warning") || ev.contains("watch") || ev.contains("advisory")
}

fn state_code_from_token(tok: &str) -> Option<&'static str> {
    match tok.trim().to_ascii_uppercase().as_str() {
        "AR" | "ARKANSAS" => Some("AR"),
        "MO" | "MISSOURI" => Some("MO"),
        "TN" | "TENNESSEE" => Some("TN"),
        "MS" | "MISSISSIPPI" => Some("MS"),
        "LA" | "LOUISIANA" => Some("LA"),
        "TX" | "TEXAS" => Some("TX"),
        "OK" | "OKLAHOMA" => Some("OK"),
        "IL" | "ILLINOIS" => Some("IL"),
        "KY" | "KENTUCKY" => Some("KY"),
        "KS" | "KANSAS" => Some("KS"),
        "IN" | "INDIANA" => Some("IN"),
        _ => None,
    }
}

fn normalize_place_token(s: &str) -> String {
    let mut cleaned = s
        .trim()
        .to_ascii_lowercase()
        .replace('.', "")
        .replace("saint ", "st ");
    for suffix in [" county", " parish"] {
        if let Some(stripped) = cleaned.strip_suffix(suffix) {
            cleaned = stripped.trim().to_string();
        }
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn has_word_boundary_match(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let h_bytes = haystack.as_bytes();
    let n_bytes = needle.as_bytes();
    if n_bytes.len() > h_bytes.len() {
        return false;
    }
    let mut i = 0;
    while i + n_bytes.len() <= h_bytes.len() {
        if &h_bytes[i..i + n_bytes.len()] == n_bytes {
            let before_ok = i == 0 || !h_bytes[i - 1].is_ascii_alphanumeric();
            let after_idx = i + n_bytes.len();
            let after_ok = after_idx == h_bytes.len() || !h_bytes[after_idx].is_ascii_alphanumeric();
            if before_ok && after_ok {
                let tail = &haystack[after_idx..];
                let first_next = tail
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric());
                if matches!(
                    first_next,
                    "river" | "mountain" | "mountains" | "lake" | "creek" | "valley" | "reservoir" | "bayou" | "basin" | "dam" | "national"
                ) {
                    i += 1;
                    continue;
                }
                return true;
            }
        }
        i += 1;
    }
    false
}

pub fn alert_affects_arkansas(alert: &WarningAlert) -> bool {
    if !alert.ugc_codes.is_empty() && alert.ugc_codes.iter().any(|u| u.starts_with("AR")) {
        return true;
    }
    let sender = alert.sender_name.to_ascii_lowercase();
    if sender.contains("little rock") || sender.contains("nws lzk") {
        return true;
    }
    let parts: Vec<&str> = alert.area_desc.split(';').map(str::trim).filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return false;
    }
    let mut saw_explicit_state = false;
    for p in &parts {
        if let Some((_, tail)) = p.rsplit_once(',') {
            if let Some(st) = state_code_from_token(tail) {
                saw_explicit_state = true;
                if st == "AR" {
                    return true;
                }
            }
        }
    }
    if saw_explicit_state {
        return false;
    }
    !alert.ugc_codes.iter().any(|u| !u.starts_with("AR"))
}

pub fn matches_monitored_area(alert: &WarningAlert, county: &str, town_name: &str, state_code: &str) -> bool {
    let target_state = state_code_from_token(state_code).unwrap_or("AR");
    if !alert.ugc_codes.is_empty() && !alert.ugc_codes.iter().any(|u| u.starts_with(target_state)) {
        return false;
    }
    let c = normalize_place_token(county);
    let t = normalize_place_token(town_name);
    let target = if !c.is_empty() { &c } else { &t };
    if target.is_empty() {
        return false;
    }

    for raw_part in alert.area_desc.split(';') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        let area_body = if let Some((head, tail)) = part.rsplit_once(',') {
            if let Some(st) = state_code_from_token(tail) {
                if st != target_state {
                    continue;
                }
                head.trim()
            } else {
                part
            }
        } else {
            part
        };

        let norm = normalize_place_token(area_body);
        if norm == *target || has_word_boundary_match(&norm, target) {
            return true;
        }
    }
    false
}

pub fn sanitize_notification_text(raw: &str) -> String {
    // Strip control chars and neutralize Pango markup chars (`&`, `<`, `>`) used by Linux notification daemons
    raw.chars()
        .filter(|c| !c.is_control() || *c == '\n')
        .map(|c| match c {
            '<' => '(',
            '>' => ')',
            '&' => '+',
            other => other,
        })
        .collect()
}

fn build_notification_body(alert: &WarningAlert) -> String {
    let area_short: String = if alert.area_desc.chars().count() > 140 {
        format!("{}…", alert.area_desc.chars().take(140).collect::<String>())
    } else {
        alert.area_desc.clone()
    };
    if !alert.headline.is_empty() {
        format!("{}\nAreas: {}", alert.headline, area_short)
    } else {
        format!("Affected areas: {}", area_short)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_heeler_and_nws_alerts() {
        let heeler = json!({
            "alerts": [
                {
                    "id": "urn:oid:test-1",
                    "event": "Tornado Warning",
                    "severity": "Extreme",
                    "headline": "Tornado Warning issued for White County",
                    "area_desc": "White; Lonoke"
                }
            ]
        });
        let list = parse_heeler_alerts(&heeler);
        assert_eq!(list.len(), 1);
        assert!(is_life_safety_severe(&list[0].event, &list[0].severity));
        assert!(matches_monitored_area(&list[0], "White", "Beebe", "AR"));

        let nws = json!({
            "features": [
                {
                    "id": "https://api.weather.gov/alerts/123",
                    "properties": {
                        "event": "Severe Thunderstorm Warning",
                        "severity": "Severe",
                        "headline": "Severe Thunderstorm Warning for Pulaski County",
                        "areaDesc": "Pulaski; Faulkner"
                    }
                }
            ]
        });
        let nws_list = parse_nws_geojson_alerts(&nws);
        assert_eq!(nws_list.len(), 1);
        assert!(is_life_safety_severe(&nws_list[0].event, &nws_list[0].severity));
        assert!(!matches_monitored_area(&nws_list[0], "White", "Beebe", "AR"));
        assert!(matches_monitored_area(&nws_list[0], "Pulaski", "Little Rock", "AR"));
        assert_eq!(nws_list[0].id, "123");

        // Cross-state county name collisions must NEVER trigger Arkansas alerts
        let tn_white = WarningAlert {
            id: "urn:oid:tn-1".to_string(),
            event: "Tornado Warning".to_string(),
            severity: "Extreme".to_string(),
            headline: "Tornado Warning for White County, TN".to_string(),
            area_desc: "White, TN; Putnam, TN".to_string(),
            sender_name: "NWS Nashville TN".to_string(),
            ugc_codes: vec!["TNC185".to_string()],
        };
        assert!(!alert_affects_arkansas(&tn_white));
        assert!(!matches_monitored_area(&tn_white, "White", "Beebe", "AR"));

        let white_river = WarningAlert {
            id: "urn:oid:ar-river".to_string(),
            event: "Flood Warning".to_string(),
            severity: "Moderate".to_string(),
            headline: "Flood Warning for White River".to_string(),
            area_desc: "White River near Augusta, AR".to_string(),
            sender_name: "NWS Little Rock AR".to_string(),
            ugc_codes: vec!["ARC147".to_string()],
        };
        assert!(!matches_monitored_area(&white_river, "White", "Beebe", "AR"));

        let caddo_la = WarningAlert {
            id: "urn:oid:la-1".to_string(),
            event: "Tornado Warning".to_string(),
            severity: "Extreme".to_string(),
            headline: "Tornado Warning for Caddo Parish, LA".to_string(),
            area_desc: "Caddo Parish, LA".to_string(),
            sender_name: "NWS Shreveport LA".to_string(),
            ugc_codes: vec!["LAC017".to_string()],
        };
        assert!(matches_monitored_area(&caddo_la, "Caddo", "Shreveport", "LA"));
        assert!(!matches_monitored_area(&caddo_la, "Caddo", "Shreveport", "AR"));
    }
}
