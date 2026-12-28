//! Live Arkansas Ground-Truth Storm & Winter Precipitation Reports Service.
//!
//! Fetches official 100% open, zero-key NOAA/NWS Local Storm Reports (LSR) across all 7 WFOs
//! covering Arkansas (`LZK`, `TSA`, `SHV`, `MEG`, `SGF`, `JAN`, `PAH`) via `api.weather.gov`
//! (aggregating CoCoRaHS, Co-Op, Trained Spotter, Law Enforcement, Public, and mPING-relayed
//! reports for Snow, Sleet, Freezing Rain, Hail, Tornado, Wind Damage, and Flash Flooding),
//! plus optional authorized NOAA NSSL mPING API v2 ingestion when `HEELER_MPING_TOKEN` is set.

use crate::cache::CacheStore;
use chrono::{Duration as ChronoDuration, Utc};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::time::Duration;

const REPORTS_CACHE_KEY: &str = "ar_ground_storm_reports:v1";
const REPORTS_TTL_SECS: i64 = 600; // 10 minutes
const AR_WFOS: [&str; 7] = ["LZK", "TSA", "SHV", "MEG", "SGF", "JAN", "PAH"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundStormReport {
    pub id: String,
    pub event: String,
    pub category: String, // "winter" | "severe" | "flood" | "other"
    pub magnitude: String,
    pub location: String,
    pub county: String,
    pub state: String,
    pub lat: f64,
    pub lon: f64,
    pub time_label: String,
    pub date_label: String,
    pub source: String,
    pub wfo: String,
    pub remarks: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundStormReportsResponse {
    pub source: String,
    pub window_hours: u32,
    pub fetched_utc: String,
    pub count: usize,
    pub winter_count: usize,
    pub severe_count: usize,
    pub flood_count: usize,
    pub reports: Vec<GroundStormReport>,
}

fn classify_event_category(event: &str) -> &'static str {
    let lc = event.to_ascii_lowercase();
    if lc.contains("snow")
        || lc.contains("sleet")
        || lc.contains("freezing")
        || lc.contains("ice")
        || lc.contains("wintry")
        || lc.contains("graupel")
    {
        "winter"
    } else if lc.contains("tornado")
        || lc.contains("funnel")
        || lc.contains("hail")
        || lc.contains("wind")
        || lc.contains("wnd")
        || lc.contains("tstm")
    {
        "severe"
    } else if lc.contains("flood") || lc.contains("rain") {
        "flood"
    } else {
        "other"
    }
}

fn parse_lat_lon_tail(line: &str) -> Option<(f64, f64, usize)> {
    // Matches "... 36.05N 92.84W" at the end of an NWS LSR header line
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 4 {
        return None;
    }
    let lon_tok = tokens[tokens.len() - 1];
    let lat_tok = tokens[tokens.len() - 2];
    if !lat_tok.ends_with('N') || !lon_tok.ends_with('W') {
        return None;
    }
    let lat = lat_tok.trim_end_matches('N').parse::<f64>().ok()?;
    let lon = -lon_tok.trim_end_matches('W').parse::<f64>().ok()?;
    if !(24.0..=50.0).contains(&lat) || !(-126.0..=-65.0).contains(&lon) {
        return None;
    }
    let lat_pos = line.rfind(lat_tok)?;
    Some((lat, lon, lat_pos))
}

/// Parses an official NWS Preliminary Local Storm Report (`LSR`) product text into structured
/// Arkansas-domain ground-truth reports.
pub fn parse_nws_lsr_text(wfo: &str, text: &str) -> Vec<GroundStormReport> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i + 1 < lines.len() {
        let l1 = lines[i];
        let trimmed1 = l1.trim();
        // LSR entry line 1 starts with "HHMM AM/PM" and ends with "XX.XXN YY.YYW" (UTF-8 char-boundary safe)
        let starts_time = trimmed1
            .get(..4)
            .map(|p| p.bytes().all(|b| b.is_ascii_digit()))
            .unwrap_or(false)
            && trimmed1
                .get(4..)
                .map(|r| r.starts_with(" AM") || r.starts_with(" PM"))
                .unwrap_or(false);
        if !starts_time {
            i += 1;
            continue;
        }
        let Some((lat, lon, lat_pos)) = parse_lat_lon_tail(l1) else {
            i += 1;
            continue;
        };

        let time_label = trimmed1.get(..7).unwrap_or(trimmed1).trim().to_string();
        let mid1 = l1.get(12..lat_pos).unwrap_or("").trim();
        // Split event (cols 12..29) and city location (cols 29..lat_pos) safely on UTF-8 boundaries
        let (event, location) = if let (Some(ev_s), Some(loc_s)) = (l1.get(12..29), l1.get(29..lat_pos)) {
            (ev_s.trim().to_string(), loc_s.trim().to_string())
        } else {
            let parts: Vec<&str> = mid1.split("  ").filter(|s| !s.trim().is_empty()).collect();
            (
                parts.first().copied().unwrap_or(mid1).trim().to_string(),
                parts.get(1).copied().unwrap_or("").trim().to_string(),
            )
        };

        // Line 2 has DATE, MAG, COUNTY, ST, SOURCE
        let l2 = lines[i + 1];
        let date_label = l2.get(0..12).unwrap_or("").trim().to_string();
        let magnitude = l2.get(12..29).unwrap_or("").trim().to_string();
        let county = l2.get(29..47).unwrap_or("").trim().to_string();
        let state = l2.get(47..52).unwrap_or("").trim().to_uppercase();
        let source = l2.get(52..).unwrap_or("").trim().to_string();

        // Collect optional indented remarks lines
        let mut remarks_parts = Vec::new();
        let mut j = i + 2;
        while j < lines.len() {
            let rline = lines[j];
            let rt = rline.trim();
            if rt.is_empty() {
                if !remarks_parts.is_empty() {
                    break;
                }
                j += 1;
                continue;
            }
            if rt.starts_with("&&") || rt.starts_with("$$") {
                break;
            }
            if rt
                .get(..4)
                .map(|p| p.bytes().all(|b| b.is_ascii_digit()))
                .unwrap_or(false)
                && rt
                    .get(4..)
                    .map(|r| r.starts_with(" AM") || r.starts_with(" PM"))
                    .unwrap_or(false)
            {
                break;
            }
            if rline.starts_with("            ") || rline.starts_with("        ") {
                remarks_parts.push(rt.to_string());
                j += 1;
            } else {
                break;
            }
        }
        i = j;

        // Filter strictly to Arkansas: reject non-AR states (e.g. Shelby TN / Bossier LA) even inside AR bbox
        let in_ar_box = (32.85..=36.60).contains(&lat) && (-94.75..=-89.55).contains(&lon);
        if (!state.is_empty() && state != "AR") || (state.is_empty() && !in_ar_box) {
            continue;
        }
        if event.is_empty() {
            continue;
        }

        let category = classify_event_category(&event).to_string();
        let id = format!(
            "{}_{}_{}_{:.2}_{:.2}",
            wfo,
            date_label.replace('/', ""),
            time_label.replace(' ', ""),
            lat,
            lon
        );
        out.push(GroundStormReport {
            id,
            event,
            category,
            magnitude,
            location,
            county,
            state: if state.is_empty() { "AR".into() } else { state },
            lat: (lat * 100.0).round() / 100.0,
            lon: (lon * 100.0).round() / 100.0,
            time_label,
            date_label,
            source: if source.is_empty() { "NWS LSR".into() } else { source },
            wfo: wfo.to_string(),
            remarks: remarks_parts.join(" "),
        });
    }

    out
}

/// Fetches live verified Arkansas ground-truth storm & winter weather reports across all 7 NWS WFOs
/// covering Arkansas (last 48 hours), cached for 10 minutes.
pub async fn fetch_arkansas_storm_reports(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
) -> GroundStormReportsResponse {
    if let Some(cached) = cache.get_fresh::<GroundStormReportsResponse>(REPORTS_CACHE_KEY) {
        return cached;
    }

    let cutoff = Utc::now() - ChronoDuration::hours(48);
    let mut reports: Vec<GroundStormReport> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut wfo_ok_count = 0usize;

    for wfo in AR_WFOS {
        if crate::services::rate_limit::check_or_err("nws").is_err() {
            break;
        }
        let list_url = format!("https://api.weather.gov/products/types/LSR/locations/{}", wfo);
        let Ok(resp) = client
            .get(&list_url)
            .header("User-Agent", user_agent)
            .header("Accept", "application/ld+json")
            .timeout(Duration::from_secs(8))
            .send()
            .await
        else {
            continue;
        };
        let Ok(resp) = crate::services::rate_limit::check_response("nws", resp, 300, 3600) else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        let Ok(val) = resp.json::<Value>().await else {
            continue;
        };
        wfo_ok_count += 1;
        let Some(graph) = val.get("@graph").and_then(|v| v.as_array()) else {
            continue;
        };

        // Fetch up to 3 most recent LSR bulletins per WFO issued within the past 48 hours
        let mut fetched_for_wfo = 0usize;
        let mut attempted_for_wfo = 0usize;
        for item in graph.iter().take(6) {
            if fetched_for_wfo >= 3 {
                break;
            }
            let Some(iss_str) = item.get("issuanceTime").and_then(|v| v.as_str()) else {
                continue;
            };
            let Ok(iss_dt) = chrono::DateTime::parse_from_rfc3339(iss_str) else {
                continue;
            };
            if iss_dt.with_timezone(&Utc) < cutoff {
                break;
            }
            let Some(prod_url) = item
                .get("@id")
                .and_then(|v| v.as_str())
                .filter(|u| crate::services::nws::is_safe_nws_api_url(u))
            else {
                continue;
            };
            if crate::services::rate_limit::check_or_err("nws").is_err() {
                break;
            }
            attempted_for_wfo += 1;
            if let Ok(pr) = client
                .get(prod_url)
                .header("User-Agent", user_agent)
                .header("Accept", "application/ld+json")
                .timeout(Duration::from_secs(8))
                .send()
                .await
            {
                let Ok(pr) = crate::services::rate_limit::check_response("nws", pr, 300, 3600) else {
                    continue;
                };
                if pr.status().is_success() {
                    if let Ok(pv) = pr.json::<Value>().await {
                        if let Some(txt) = pv.get("productText").and_then(|v| v.as_str()) {
                            fetched_for_wfo += 1;
                            for rep in parse_nws_lsr_text(wfo, txt) {
                                let dedup = format!(
                                    "{}|{}|{:.2}|{:.2}|{}",
                                    rep.event.to_ascii_lowercase(),
                                    rep.date_label,
                                    rep.lat,
                                    rep.lon,
                                    rep.magnitude.to_ascii_lowercase()
                                );
                                if seen.insert(dedup) {
                                    reports.push(rep);
                                }
                            }
                        }
                    }
                }
            }
        }
        if attempted_for_wfo > 0 && fetched_for_wfo == 0 {
            wfo_ok_count = wfo_ok_count.saturating_sub(1);
        }
    }

    // Optional authorized NOAA NSSL mPING API v2 merge when user supplies HEELER_MPING_TOKEN or MPING_API_KEY
    let mping_token = std::env::var("HEELER_MPING_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("MPING_API_KEY").ok().filter(|s| !s.trim().is_empty()));
    if let Some(token) = mping_token {
        let tok = token.trim();
        if !tok.is_empty() {
            let start_iso = (Utc::now() - ChronoDuration::hours(6))
                .format("%Y-%m-%d%%20%H:%M:%S")
                .to_string();
            let url = format!("https://mping.ou.edu/mping/api/v2/reports?obtime_gte={}", start_iso);
            if let Ok(resp) = client
                .get(&url)
                .header("Authorization", format!("Token {}", tok))
                .header("User-Agent", user_agent)
                .timeout(Duration::from_secs(8))
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(v) = resp.json::<Value>().await {
                        if let Some(arr) = v.get("results").and_then(|r| r.as_array()) {
                            for item in arr {
                                let coords = item
                                    .pointer("/geom/coordinates")
                                    .and_then(|c| c.as_array());
                                let (Some(lon), Some(lat)) = (
                                    coords.and_then(|c| c.first()).and_then(|x| x.as_f64()),
                                    coords.and_then(|c| c.get(1)).and_then(|x| x.as_f64()),
                                ) else {
                                    continue;
                                };
                                if !(32.9..=36.6).contains(&lat) || !(-94.7..=-89.6).contains(&lon) {
                                    continue;
                                }
                                let desc = item
                                    .get("description")
                                    .and_then(|x| x.as_str())
                                    .unwrap_or("mPING Report")
                                    .to_string();
                                let obtime = item
                                    .get("obtime")
                                    .and_then(|x| x.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let category = classify_event_category(&desc).to_string();
                                let id = format!("mping_{}_{:.2}_{:.2}", obtime, lat, lon);
                                if seen.insert(id.clone()) {
                                    let (mp_loc, mp_county, mp_state) = if let Some(cty) =
                                        crate::services::nws::resolve_ar_county_pip(lat, lon)
                                    {
                                        ("Arkansas".to_string(), cty, "AR".to_string())
                                    } else {
                                        let near = crate::config::nearest_location(lat, lon);
                                        (
                                            format!("Near {}, {}", near.name, near.state),
                                            near.county.clone(),
                                            near.state.clone(),
                                        )
                                    };
                                    reports.push(GroundStormReport {
                                        id,
                                        event: desc,
                                        category,
                                        magnitude: String::new(),
                                        location: mp_loc,
                                        county: mp_county,
                                        state: mp_state,
                                        lat: (lat * 100.0).round() / 100.0,
                                        lon: (lon * 100.0).round() / 100.0,
                                        time_label: obtime.get(11..16).unwrap_or("").to_string(),
                                        date_label: obtime.get(0..10).unwrap_or("").to_string(),
                                        source: "NOAA NSSL mPING".into(),
                                        wfo: "MPING".into(),
                                        remarks: String::new(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let winter_count = reports.iter().filter(|r| r.category == "winter").count();
    let severe_count = reports.iter().filter(|r| r.category == "severe").count();
    let flood_count = reports.iter().filter(|r| r.category == "flood").count();

    let out = GroundStormReportsResponse {
        source: "Official NOAA/NWS Local Storm Reports (LZK/TSA/SHV/MEG/SGF/JAN/PAH · CoCoRaHS/Spotter/mPING)".into(),
        window_hours: 48,
        fetched_utc: Utc::now().to_rfc3339(),
        count: reports.len(),
        winter_count,
        severe_count,
        flood_count,
        reports,
    };
    if wfo_ok_count == 0 {
        if let Some(stale) = cache.get_stale::<GroundStormReportsResponse>(REPORTS_CACHE_KEY) {
            return stale;
        }
    } else {
        cache.set(REPORTS_CACHE_KEY, &out, REPORTS_TTL_SECS);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_klzk_lsr_winter_and_severe_entries() {
        let sample = r#"
000
NWUS54 KLZK 172208
LSRLZK

..TIME...   ...EVENT...      ...CITY LOCATION...     ...LAT.LON...
..DATE...   ....MAG....      ..COUNTY LOCATION..ST.. ...SOURCE....
            ..REMARKS..

0700 AM     Snow             1 E Pindall             36.05N 92.84W
12/15/2026  M5.5 inch        Searcy             AR   CoCoRaHS

            Observation Site ID: AR-SR-8

0415 PM     Hail             2 N Little Rock         34.77N 92.28W
04/12/2026  E1.75 inch       Pulaski            AR   Trained Spotter

            Golf ball sized hail reported on I-40.

0500 PM     Tornado          3 W Memphis             35.15N 90.05W
04/12/2026                   Shelby             TN   Law Enforcement
"#;
        let reps = parse_nws_lsr_text("LZK", sample);
        // Should include both AR reports (Snow in Searcy, Hail in Pulaski) and exclude Memphis TN outside AR box
        assert_eq!(reps.len(), 2);
        assert_eq!(reps[0].event, "Snow");
        assert_eq!(reps[0].category, "winter");
        assert_eq!(reps[0].magnitude, "M5.5 inch");
        assert_eq!(reps[0].county, "Searcy");
        assert!((reps[0].lat - 36.05).abs() < 0.01);
        assert!((reps[0].lon - (-92.84)).abs() < 0.01);
        assert_eq!(reps[1].event, "Hail");
        assert_eq!(reps[1].category, "severe");
        assert!(reps[1].remarks.contains("Golf ball"));
    }
}
