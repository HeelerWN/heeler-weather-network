use crate::config::{is_allowed_server_url, AlertScope, DesktopConfig};
use reqwest::Client;
use serde_json::Value;
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tauri::{AppHandle, Emitter};
use tauri_plugin_notification::NotificationExt;
use tokio::sync::Notify;

const NWS_AR_ALERTS_URL: &str = "https://api.weather.gov/alerts/active?area=AR";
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
}

#[derive(Debug, Clone)]
pub struct CheckSummary {
    pub total_active: usize,
    pub high_priority_active: usize,
    pub source_label: String,
}

/// Shared runtime handle so tray menu actions can trigger an immediate check or inspect state.
pub struct MonitorRuntime {
    pub config: Arc<RwLock<DesktopConfig>>,
    pub wake_now: Arc<Notify>,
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

        // Short startup delay so the tray icon and main window finish initializing first
        tokio::time::sleep(Duration::from_secs(4)).await;

        let mut manual_trigger = false;
        loop {
            let cfg = runtime
                .config
                .read()
                .map(|g| g.clone())
                .unwrap_or_default();

            let summary = run_alert_check(&app, &http, &cfg, &mut seen_set, &mut seen_order, manual_trigger).await;
            update_tray_status(&app, &runtime.status_menu_item, &cfg, &summary);

            manual_trigger = tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(POLL_INTERVAL_SECS)) => false,
                _ = runtime.wake_now.notified() => true,
            };
        }
    });
}

async fn run_alert_check(
    app: &AppHandle,
    http: &Client,
    cfg: &DesktopConfig,
    seen_set: &mut HashSet<String>,
    seen_order: &mut VecDeque<String>,
    manual_trigger: bool,
) -> CheckSummary {
    let (alerts, source_label) = fetch_alerts_with_failover(http, &cfg.server_url).await;

    let active_ids: HashSet<&str> = alerts.iter().map(|a| a.id.as_str()).collect();
    let mut high_priority_active = 0usize;
    let mut new_notifications_sent = 0usize;

    for alert in &alerts {
        let in_ar = alert_affects_arkansas(alert);
        let matches_county = matches_monitored_area(alert, &cfg.monitored_county, &cfg.monitored_name);
        let is_severe = is_life_safety_severe(&alert.event, &alert.severity);

        if is_severe && in_ar {
            high_priority_active += 1;
        }

        let should_notify = match cfg.alert_scope {
            AlertScope::StatewideSevere => (is_severe && in_ar) || matches_county,
            AlertScope::CountyOnly => matches_county && (is_severe || is_county_watch_or_warning(&alert.event)),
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
            if in_ar {
                format!("⚠ {} — {} Co., AR", alert.event, cfg.monitored_county)
            } else {
                format!("⚠ {} — {} Co.", alert.event, cfg.monitored_county)
            }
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
        let status_body = if alerts.is_empty() {
            format!(
                "No active Arkansas NWS warnings ({} · {}).",
                cfg.monitored_name, source_label
            )
        } else {
            format!(
                "{} active Arkansas alert(s) ({} high-priority severe) via {}. No new unseen warnings.",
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

    CheckSummary {
        total_active: alerts.len(),
        high_priority_active,
        source_label,
    }
}

fn update_tray_status(
    app: &AppHandle,
    status_item: &tauri::menu::MenuItem<tauri::Wry>,
    cfg: &DesktopConfig,
    summary: &CheckSummary,
) {
    let label = if summary.high_priority_active > 0 {
        format!(
            "⚠ {} Severe Warning(s) Active · {} ({})",
            summary.high_priority_active, cfg.monitored_name, summary.source_label
        )
    } else if summary.total_active > 0 {
        format!(
            "{} Active AR Alert(s) · {} ({})",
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

async fn fetch_alerts_with_failover(http: &Client, server_url: &str) -> (Vec<WarningAlert>, String) {
    let base = server_url.trim().trim_end_matches('/');
    if !base.is_empty() && is_allowed_server_url(base) {
        let url = format!("{}/api/alerts", base);
        if let Ok(resp) = http.get(&url).send().await {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<Value>().await {
                    let parsed = parse_heeler_alerts(&val);
                    let host = base
                        .trim_start_matches("https://")
                        .trim_start_matches("http://")
                        .to_string();
                    return (parsed, host);
                }
            }
        }
    }

    // Automatic direct NWS public-domain failover (works even if heelerwn.com is unreachable)
    if let Ok(resp) = http
        .get(NWS_AR_ALERTS_URL)
        .header("Accept", "application/geo+json")
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<Value>().await {
                return (parse_nws_geojson_alerts(&val), "NWS Direct".to_string());
            }
        }
    }

    (Vec::new(), "Offline".to_string())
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
            Some(WarningAlert {
                id,
                event,
                severity,
                headline,
                area_desc,
                sender_name,
            })
        })
        .collect()
}

pub fn parse_nws_geojson_alerts(val: &Value) -> Vec<WarningAlert> {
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
        || ev.contains("extreme wind warning")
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

pub fn alert_affects_arkansas(alert: &WarningAlert) -> bool {
    let sender = alert.sender_name.to_ascii_lowercase();
    if sender.contains("little rock ar") {
        return true;
    }
    let parts: Vec<&str> = alert.area_desc.split(';').map(str::trim).filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return false;
    }
    let has_any_state_suffix = parts.iter().any(|p| p.contains(", "));
    if has_any_state_suffix {
        return parts.iter().any(|p| {
            p.ends_with(", AR") || p.to_ascii_lowercase().ends_with(", arkansas")
        });
    }
    // NWS Direct ?area=AR omits state suffixes; treat unqualified tokens as AR unless non-AR WFO explicitly says otherwise
    true
}

pub fn matches_monitored_area(alert: &WarningAlert, county: &str, town_name: &str) -> bool {
    let c = county.trim().to_ascii_lowercase();
    let t = town_name.trim().to_ascii_lowercase();
    for raw_part in alert.area_desc.split(';') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        // Reject explicit out-of-state counties (e.g. "White, TN", "Pulaski, MO", "Union, LA")
        if let Some((area_name, st)) = part.rsplit_once(',') {
            let st_up = st.trim().to_ascii_uppercase();
            if st_up != "AR" && st_up != "ARKANSAS" {
                continue;
            }
            let norm = area_name
                .trim()
                .to_ascii_lowercase()
                .trim_end_matches(" county")
                .trim()
                .to_string();
            if !c.is_empty() && norm == c {
                return true;
            }
            if !t.is_empty() && norm == t {
                return true;
            }
        } else {
            let norm = part
                .to_ascii_lowercase()
                .trim_end_matches(" county")
                .trim()
                .to_string();
            if !c.is_empty() && norm == c {
                return true;
            }
            if !t.is_empty() && norm == t {
                return true;
            }
        }
    }
    false
}

fn sanitize_notification_text(raw: &str) -> String {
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
        assert!(matches_monitored_area(&list[0], "White", "Beebe"));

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
        assert!(!matches_monitored_area(&nws_list[0], "White", "Beebe"));
        assert!(matches_monitored_area(&nws_list[0], "Pulaski", "Little Rock"));
        assert_eq!(nws_list[0].id, "123");

        // Cross-state county name collisions must NEVER trigger Arkansas alerts
        let tn_white = WarningAlert {
            id: "urn:oid:tn-1".to_string(),
            event: "Tornado Warning".to_string(),
            severity: "Extreme".to_string(),
            headline: "Tornado Warning for White County, TN".to_string(),
            area_desc: "White, TN; Putnam, TN".to_string(),
            sender_name: "NWS Nashville TN".to_string(),
        };
        assert!(!alert_affects_arkansas(&tn_white));
        assert!(!matches_monitored_area(&tn_white, "White", "Beebe"));
    }
}
