use crate::models::{CountyWildfireStatus, FailoverMeta, HdwWildfireSignal, WildfireResponse};
use crate::services::goes::GoesResponse;
use crate::services::nws::DomainStationObs;
use crate::services::s3_nwp::{FlashHydroSnapshot, HrrrS3Snapshot};
use anyhow::Result;
use chrono::{Datelike, Utc};
use regex::Regex;
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

#[inline]
fn es_hpa_f(temp_f: f64) -> f64 {
    let tc = (temp_f - 32.0) * 5.0 / 9.0;
    6.1094 * ((17.625 * tc) / (tc + 243.04)).exp()
}

/// Computes the fuel-gated **Hot-Dry-Windy (`HDW`, Srock et al. 2018)** wildfire weather index
/// (`VPD_hPa * wind_ms`) across live Arkansas ASOS observations, gated on dry topsoil moisture
/// or dormant fine-fuel season (Nov–Apr) and paired with GOES-19 persistent ABI-L2-FDCC hotspots.
pub fn compute_hdw_wildfire_signal(
    mesh: Option<&[DomainStationObs]>,
    hrrr: Option<&HrrrS3Snapshot>,
    flash: Option<&FlashHydroSnapshot>,
    goes: Option<&GoesResponse>,
) -> Option<HdwWildfireSignal> {
    let month = Utc::now().month();
    let dormant_fuel_season = matches!(month, 11 | 12 | 1 | 2 | 3 | 4);
    let ok_pct = |v: f64| v.is_finite() && (1.0..=100.0).contains(&v);
    let topsoil_pct = hrrr
        .and_then(|h| {
            let mut ar_vals: Vec<f64> = h
                .cities
                .iter()
                .filter(|(slug, _)| slug.ends_with("-ar"))
                .filter_map(|(_, m)| m.soil_moisture_pct.filter(|&x| ok_pct(x)))
                .collect();
            if ar_vals.is_empty() {
                h.ar_peaks.min_soil_moisture_pct.filter(|&x| ok_pct(x))
            } else {
                ar_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                Some(ar_vals[(ar_vals.len() / 4).min(ar_vals.len() - 1)])
            }
        })
        .or_else(|| flash.and_then(|f| f.p05_soil_sat_pct.filter(|&x| ok_pct(x))))
        .or_else(|| flash.and_then(|f| f.mean_soil_sat_pct.filter(|&x| ok_pct(x))));

    let mut peak_hdw = 0.0_f64;
    let mut peak_vpd = 0.0_f64;
    let mut peak_wind_mph = 0.0_f64;
    let mut sample_cnt = 0usize;

    if let Some(stations) = mesh {
        for st in stations {
            if st.kind != crate::services::nws::StationKind::FaaAsos {
                continue;
            }
            // Strictly scope wildfire HDW to Arkansas (+ tight border buffer) so Oklahoma/Texas drylines
            // never trigger false Critical Arkansas wildfire warnings!
            if !crate::services::nws::point_in_ar_20mi_warning_buffer(st.lat, st.lon) {
                continue;
            }
            let (Some(t), Some(td)) = (st.obs.temp_f, st.obs.dewpoint_f) else {
                continue;
            };
            if !t.is_finite() || !td.is_finite() {
                continue;
            }
            let w_mph = st
                .obs
                .wind_mph
                .filter(|w| w.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 80.0);
            let vpd = (es_hpa_f(t) - es_hpa_f(td.min(t))).max(0.0);
            let w_ms = w_mph * 0.44704;
            let hdw = vpd * w_ms;
            if !hdw.is_finite() {
                continue;
            }
            if sample_cnt == 0 || hdw > peak_hdw || (hdw == peak_hdw && vpd > peak_vpd) {
                peak_hdw = hdw;
                peak_vpd = vpd;
                peak_wind_mph = w_mph;
            }
            sample_cnt += 1;
        }
    }

    if sample_cnt == 0 {
        return None;
    }

    // Count strictly verified persistent (>=2 consecutive GOES scans) hotspots inside Arkansas (+ tight buffer)
    // so single-frame false alarms or Louisiana/Oklahoma fires never unlock wet summer Arkansas fuels!
    let goes_hotspots = goes
        .map(|g| {
            g.fire_hotspots
                .iter()
                .filter(|h| {
                    h.persistent_frames >= 2
                        && crate::services::nws::point_in_ar_20mi_warning_buffer(h.lat, h.lon)
                })
                .count()
        })
        .unwrap_or(0);
    // Fuel readiness gate: green moist summer fuels suppress wildfire spread unless topsoil dries <= 28%
    let fuel_ready = dormant_fuel_season
        || topsoil_pct.map(|sm| sm <= 28.0).unwrap_or(true)
        || goes_hotspots >= 2;

    let eff_hdw = if fuel_ready { peak_hdw } else { peak_hdw * 0.55 };
    let fuel_clause = if fuel_ready {
        "across receptive Arkansas fuels"
    } else {
        "though green/moist summer vegetation dampens spread potential"
    };
    let (tier, summary) = if eff_hdw >= 260.0 {
        (
            "Critical",
            format!(
                "Critical Hot-Dry-Windy fire weather (HDW {:.0}; VPD {:.1} hPa, winds {:.0} mph) {} — rapid grass/brush fire spread possible.",
                peak_hdw, peak_vpd, peak_wind_mph, fuel_clause
            ),
        )
    } else if eff_hdw >= 140.0 {
        (
            "High",
            format!(
                "High Hot-Dry-Windy fire spread potential (HDW {:.0}; VPD {:.1} hPa, winds {:.0} mph) {}.",
                peak_hdw, peak_vpd, peak_wind_mph, fuel_clause
            ),
        )
    } else if eff_hdw >= 70.0 {
        (
            "Elevated",
            format!(
                "Elevated drying and breeze (HDW {:.0}; VPD {:.1} hPa, winds {:.0} mph); exercise caution with any outdoor burning.",
                peak_hdw, peak_vpd, peak_wind_mph
            ),
        )
    } else {
        (
            "Low",
            format!(
                "Low atmospheric fire-spread forcing (HDW {:.0}; VPD {:.1} hPa, winds {:.0} mph).",
                peak_hdw, peak_vpd, peak_wind_mph
            ),
        )
    };

    Some(HdwWildfireSignal {
        peak_hdw: (peak_hdw * 10.0).round() / 10.0,
        tier: tier.to_string(),
        vpd_hpa: (peak_vpd * 10.0).round() / 10.0,
        wind_mph: (peak_wind_mph * 10.0).round() / 10.0,
        fuel_ready,
        topsoil_moisture_pct: topsoil_pct.map(|v| (v * 10.0).round() / 10.0),
        goes_persistent_hotspots: goes_hotspots,
        summary,
    })
}

pub async fn fetch_wildfire_and_burn_bans(
    client: &Client,
    user_agent: &str,
    data_dir: &str,
) -> Result<WildfireResponse> {
    crate::services::rate_limit::check_or_err("wildfire")?;
    let url = "https://mip.agri.arkansas.gov/agtools/Forestry/Fire_Info";
    let raw_resp = client
        .get(url)
        .header("User-Agent", user_agent)
        .send()
        .await?;
    let html = crate::services::rate_limit::check_response("wildfire", raw_resp, 600, 7200)?
        .error_for_status()?
        .text()
        .await?;

    let (as_of, risk_map, burn_ban_set) = parse_fire_info_html(&html);
    if risk_map.len() < 40 {
        return Err(anyhow::anyhow!(
            "Arkansas Forestry HTML returned only {} counties; refusing to fabricate Moderate danger",
            risk_map.len()
        ));
    }

    // Load bundled Arkansas 75-county GeoJSON and join risk_level + burn_ban onto every county feature
    let geo_path = format!("{}/ar_counties.geojson", data_dir);
    let raw_geo = std::fs::read_to_string(&geo_path)?;
    let mut geojson: Value = serde_json::from_str(&raw_geo)?;

    let mut counties = Vec::new();
    let mut low = 0usize;
    let mut moderate = 0usize;
    let mut high = 0usize;
    let mut extreme = 0usize;

    if let Some(feats) = geojson.get_mut("features").and_then(|v| v.as_array_mut()) {
        for f in feats.iter_mut() {
            let fips = f.get("id").and_then(|v| v.as_str()).map(|s| s.to_string());
            let name = f
                .pointer("/properties/NAME")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown")
                .to_string();
            let key = normalize_county(&name);
            let risk = risk_map
                .get(&key)
                .cloned()
                .unwrap_or_else(|| "Moderate".to_string());
            let burn_ban = burn_ban_set.contains(&key);

            match risk.as_str() {
                "Low" => low += 1,
                "Moderate" => moderate += 1,
                "High" => high += 1,
                "Extreme" => extreme += 1,
                _ => moderate += 1,
            }

            if let Some(props) = f.get_mut("properties").and_then(|v| v.as_object_mut()) {
                props.insert("risk_level".into(), json!(risk));
                props.insert("burn_ban".into(), json!(burn_ban));
            }

            counties.push(CountyWildfireStatus {
                county: name,
                fips,
                risk_level: risk,
                burn_ban,
            });
        }
    }

    counties.sort_by(|a, b| a.county.cmp(&b.county));
    let mut burn_ban_counties: Vec<String> = counties
        .iter()
        .filter(|c| c.burn_ban)
        .map(|c| c.county.clone())
        .collect();
    burn_ban_counties.sort();

    Ok(WildfireResponse {
        meta: FailoverMeta {
            source_mode: "official_gis".into(),
            ai_active: false,
            ai_model: None,
            fallback_reason: None,
            generated_at: Utc::now().to_rfc3339(),
            models_used: vec!["Arkansas Dept. of Agriculture — Forestry Division".into()],
        },
        as_of,
        source_url: url.into(),
        burn_ban_count: burn_ban_counties.len(),
        burn_ban_counties,
        risk_counts: json!({
            "Low": low,
            "Moderate": moderate,
            "High": high,
            "Extreme": extreme
        }),
        counties,
        geojson,
        risk_definitions: vec![
            (
                "Low".into(),
                "Fuels do not ignite easily. Weather conditions lead to slow spread and relatively easy control.".into(),
            ),
            (
                "Moderate".into(),
                "Fire can start from accidental causes. May not become serious, but caution should be taken.".into(),
            ),
            (
                "High".into(),
                "Fires ignite easily and spread quickly. Unattended brush fires and campfires are likely to escape.".into(),
            ),
            (
                "Extreme".into(),
                "Fires start quickly, spread furiously, and burn intensely. Expect extreme, erratic fire behavior.".into(),
            ),
        ],
        hdw_index: None,
    })
}

pub fn parse_fire_info_html(html: &str) -> (String, HashMap<String, String>, HashSet<String>) {
    static AS_OF_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static RISK_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static BAN_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static STRIP_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();

    let as_of_re = AS_OF_RE.get_or_init(|| Regex::new(r"as of\s+([0-9/]+ [0-9:]+ [AP]M)").unwrap());
    let as_of = as_of_re
        .captures(html)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
        .unwrap_or_else(|| Utc::now().format("%m/%d/%Y %I:%M %p UTC").to_string());

    let mut risk_map: HashMap<String, String> = HashMap::new();
    let risk_re = RISK_RE.get_or_init(|| {
        Regex::new(
            r"(?is)(Low|Moderate|High|Extreme)\s+Risk\s+Counties\s*\(\d+\)\s*</h\d>\s*(?:<[^>]+>\s*)*([^<]+)<",
        )
        .unwrap()
    });
    for cap in risk_re.captures_iter(html) {
        let level = cap[1].trim();
        let canonical = match level.to_lowercase().as_str() {
            "low" => "Low",
            "moderate" => "Moderate",
            "high" => "High",
            "extreme" => "Extreme",
            _ => "Moderate",
        };
        for raw_county in cap[2].split(',') {
            let norm = normalize_county(raw_county);
            if !norm.is_empty() {
                risk_map.insert(norm, canonical.to_string());
            }
        }
    }

    let mut burn_ban_set: HashSet<String> = HashSet::new();
    let ban_re = BAN_RE.get_or_init(|| {
        Regex::new(r"(?is)<h\d[^>]*>\s*(?:Active\s+)?Burn Bans?:?\s*</h\d>\s*(.*?)(?:</div|</section|<h\d|$)")
            .unwrap()
    });
    if let Some(cap) = ban_re.captures(html) {
        let strip_re = STRIP_RE.get_or_init(|| Regex::new(r"<[^>]+>").unwrap());
        let txt = strip_re.replace_all(&cap[1], ",").to_string();
        if !txt.to_lowercase().contains("no burn ban") {
            for raw_county in txt.split([',', ';', '\n']) {
                let norm = normalize_county(raw_county);
                if !norm.is_empty() {
                    burn_ban_set.insert(norm);
                }
            }
        }
    }

    (as_of, risk_map, burn_ban_set)
}

fn normalize_county(raw: &str) -> String {
    raw.trim()
        .to_lowercase()
        .replace('.', "")
        .replace("county", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ar_forestry_html_sections() {
        let sample = r#"
            <h1>Wildfire Danger & Burn Bans</h1> as of 12/13/2026 7:28 AM</p>
            <h2>Burn Bans:</h2><span>No Burn Bans in Effect</span>
            <h2>Low Risk Counties (3)</h2>
            Pulaski, White, St. Francis </div>
            <h2>Moderate Risk Counties (2)</h2>
            Garland, Union </div>
        "#;
        let (as_of, map, bans) = parse_fire_info_html(sample);
        assert_eq!(as_of, "12/13/2026 7:28 AM");
        assert!(bans.is_empty());
        assert_eq!(map.get("pulaski").map(String::as_str), Some("Low"));
        assert_eq!(map.get("st francis").map(String::as_str), Some("Low"));
        assert_eq!(map.get("union").map(String::as_str), Some("Moderate"));
    }
}
