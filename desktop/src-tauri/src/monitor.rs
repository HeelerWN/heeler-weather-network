use crate::config::{AlertScope, DesktopConfig};
use reqwest::Client;
use serde_json::Value;
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tauri::{AppHandle, Emitter};
use tauri_plugin_notification::NotificationExt;
use tokio::sync::Notify;

const NWS_AR_ALERTS_URL: &str = "https://api.weather.gov/alerts/active?area=AR";
const USER_AGENT: &str = "HeelerWeatherNetwork-Desktop/1.0 (https://heelerwn.com)";
const POLL_INTERVAL_SECS: u64 = 90;
const MAX_SEEN_IDS: usize = 400;

#[derive(Debug, Clone)]
pub struct WarningAlert {
    pub id: String,
    pub event: String,
    pub severity: String,
    pub headline: String,
    pub area_desc: String,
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
            .user_agent(USER_AGENT)
            .build()
            .unwrap_or_else(|_| Client::new());

        let mut seen_set: HashSet<String> = HashSet::new();
        let mut seen_order: VecDeque<String> = VecDeque::new();

        // Short startup delay so the tray icon and main window finish initializing first
        tokio::time::sleep(Duration::from_secs(4)).await;

        loop {
            let cfg = runtime
                .config
                .read()
                .map(|g| g.clone())
                .unwrap_or_default();

            let summary = run_alert_check(&app, &http, &cfg, &mut seen_set, &mut seen_order, false).await;
            update_tray_status(&app, &runtime.status_menu_item, &cfg, &summary);

            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(POLL_INTERVAL_SECS)) => {}
                _ = runtime.wake_now.notified() => {
                    let fresh_cfg = runtime
                        .config
                        .read()
                        .map(|g| g.clone())
                        .unwrap_or_default();
                    let manual_summary = run_alert_check(&app, &http, &fresh_cfg, &mut seen_set, &mut seen_order, true).await;
                    update_tray_status(&app, &runtime.status_menu_item, &fresh_cfg, &manual_summary);
                }
            }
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

    let mut high_priority_active = 0usize;
    let mut new_notifications_sent = 0usize;

    for alert in &alerts {
        let matches_county = matches_monitored_area(alert, &cfg.monitored_county, &cfg.monitored_name);
        let is_severe = is_life_safety_severe(&alert.event, &alert.severity);

        if is_severe {
            high_priority_active += 1;
        }

        let should_notify = match cfg.alert_scope {
            AlertScope::StatewideSevere => is_severe || matches_county,
            AlertScope::CountyOnly => matches_county && (is_severe || is_county_watch_or_warning(&alert.event)),
        };

        if !should_notify {
            continue;
        }

        if seen_set.contains(&alert.id) {
            continue;
        }

        // Remember ID so we never spam duplicate desktop notifications
        seen_set.insert(alert.id.clone());
        seen_order.push_back(alert.id.clone());
        while seen_order.len() > MAX_SEEN_IDS {
            if let Some(oldest) = seen_order.pop_front() {
                seen_set.remove(&oldest);
            }
        }

        let title = if matches_county {
            format!("⚠ {} — {} Co., AR", alert.event, cfg.monitored_county)
        } else {
            format!("⚠ {} (Arkansas)", alert.event)
        };

        let body = build_notification_body(alert);
        let _ = app.notification().builder().title(&title).body(&body).show();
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
    if !base.is_empty() {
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
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{}|{}|{}", event, area_desc, headline));
            Some(WarningAlert {
                id,
                event,
                severity,
                headline,
                area_desc,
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
            let id = feat
                .get("id")
                .and_then(|v| v.as_str())
                .or_else(|| props.get("id").and_then(|v| v.as_str()))
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{}|{}|{}", event, area_desc, headline));
            Some(WarningAlert {
                id,
                event,
                severity,
                headline,
                area_desc,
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

pub fn matches_monitored_area(alert: &WarningAlert, county: &str, town_name: &str) -> bool {
    let area = alert.area_desc.to_ascii_lowercase();
    let c = county.trim().to_ascii_lowercase();
    let t = town_name.trim().to_ascii_lowercase();
    if !c.is_empty() && area.contains(&c) {
        return true;
    }
    if !t.is_empty() && area.contains(&t) {
        return true;
    }
    false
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
    }
}
