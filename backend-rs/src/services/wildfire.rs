use crate::models::{CountyWildfireStatus, FailoverMeta, WildfireResponse};
use anyhow::Result;
use chrono::Utc;
use regex::Regex;
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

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
    })
}

pub fn parse_fire_info_html(html: &str) -> (String, HashMap<String, String>, HashSet<String>) {
    let as_of_re = Regex::new(r"as of\s+([0-9/]+ [0-9:]+ [AP]M)").unwrap();
    let as_of = as_of_re
        .captures(html)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
        .unwrap_or_else(|| Utc::now().format("%m/%d/%Y %I:%M %p UTC").to_string());

    let mut risk_map: HashMap<String, String> = HashMap::new();
    let risk_re = Regex::new(
        r"(?is)(Low|Moderate|High|Extreme)\s+Risk\s+Counties\s*\(\d+\)\s*</h\d>\s*(?:<[^>]+>\s*)*([^<]+)<",
    )
    .unwrap();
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
    let ban_re =
        Regex::new(r"(?is)<h\d[^>]*>\s*(?:Active\s+)?Burn Bans?:?\s*</h\d>\s*(.*?)(?:</div|</section|<h\d|$)")
            .unwrap();
    if let Some(cap) = ban_re.captures(html) {
        let strip_re = Regex::new(r"<[^>]+>").unwrap();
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
