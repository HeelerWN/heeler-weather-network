//! Live 2-Minute Operational NOAA/CIMSS ProbSevere v3 Storm-Object Feed.
//!
//! Directly ingests official NOAA/NCEP MRMS ProbSevere v3 GeoJSON objects
//! (`https://mrms.ncep.noaa.gov/ProbSevere/PROBSEVERE/MRMS_PROBSEVERE_*.json`)
//! — 100% FOSS & open-data, zero API key, 2-minute real-time cadence.
//! Validated in Cintineo et al. (2024, WAF) & Loken et al. (2025, AIES) for fusing
//! satellite/lightning/radar/NWP storm-object probabilities (`ProbTor`, `ProbWind`, `ProbHail`).

use crate::cache::CacheStore;
use crate::config::{
    BORDER_RING_MAX_LAT as DOMAIN_MAX_LAT,
    BORDER_RING_MAX_LON as DOMAIN_MAX_LON,
    BORDER_RING_MIN_LAT as DOMAIN_MIN_LAT,
    BORDER_RING_MIN_LON as DOMAIN_MIN_LON,
};
use crate::services::{nws, rate_limit};
use anyhow::{anyhow, Result};
use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::OnceLock;
use tokio::sync::Semaphore;

pub const PROBSEVERE_CACHE_KEY: &str = "noaa_probsevere_v3:v1";
const PROBSEVERE_TTL_SECS: i64 = 120; // 2 minutes (matches NCEP operational cadence)
const PROBSEVERE_MAX_STALE_SECS: i64 = 1200; // 20-minute cap on stale fallback
const PROBSEVERE_INDEX_URL: &str = "https://mrms.ncep.noaa.gov/ProbSevere/PROBSEVERE/";
const PROBSEVERE_S3_BASE: &str = "https://noaa-mrms-pds.s3.amazonaws.com";

static PROBSEVERE_SEM: OnceLock<Semaphore> = OnceLock::new();

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbSevereCell {
    pub id: String,
    pub lat: f64,
    pub lon: f64,
    pub prob_severe: u8,
    pub prob_tor: u8,
    pub prob_hail: u8,
    pub prob_wind: u8,
    pub mesh_in: f64,
    /// Low-level 0-2 km azimuthal shear in 10^-3 s^-1
    pub max_llaz_e3: f64,
    /// Mid-level 3-6 km azimuthal shear in 10^-3 s^-1 (ProbSevere v3)
    #[serde(default)]
    pub max_mlaz_e3: f64,
    #[serde(default)]
    pub mucape_jkg: i32,
    #[serde(default)]
    pub ebshear_kt: f64,
    #[serde(default)]
    pub srh01_m2s2: i32,
    pub comp_ref_dbz: f64,
    pub flash_rate: f64,
    pub lightning_jump: bool,
    pub motion_east_ms: f64,
    pub motion_south_ms: f64,
    pub geometry: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbSevereResponse {
    pub product: String,
    pub valid_time: String,
    pub fetched_at: String,
    pub total_conus_cells: usize,
    pub domain_cells: Vec<ProbSevereCell>,
    pub max_prob_severe: u8,
    pub max_prob_tor: u8,
    pub max_prob_hail: u8,
    pub max_prob_wind: u8,
}

impl ProbSevereResponse {
    /// Returns the peak live storm-object metrics within `radius_mi` of `(lat, lon)`:
    /// `(prob_severe, prob_tor, prob_wind, prob_hail, mesh_in, max_llaz_e3)`.
    pub fn sample_nearby_max(
        &self,
        lat: f64,
        lon: f64,
        radius_mi: f64,
    ) -> Option<(u8, u8, u8, u8, f64, f64)> {
        let mut hit = false;
        let mut ps = 0u8;
        let mut pt = 0u8;
        let mut pw = 0u8;
        let mut ph = 0u8;
        let mut mesh = 0.0_f64;
        let mut llaz = 0.0_f64;
        for c in &self.domain_cells {
            if nws::haversine_miles(lat, lon, c.lat, c.lon) <= radius_mi {
                hit = true;
                ps = ps.max(c.prob_severe);
                pt = pt.max(c.prob_tor);
                pw = pw.max(c.prob_wind);
                ph = ph.max(c.prob_hail);
                mesh = mesh.max(c.mesh_in);
                llaz = llaz.max(c.max_llaz_e3);
            }
        }
        hit.then_some((ps, pt, pw, ph, mesh, llaz))
    }

    pub fn ai_severe_note(&self) -> Option<String> {
        // Restrict AI severe facts to storm cells inside Arkansas + 20-mile warning buffer
        // so cells 100+ miles away (Tulsa OK, Jackson MS) don't distort Arkansas severe prose.
        let ar_cells: Vec<&ProbSevereCell> = self
            .domain_cells
            .iter()
            .filter(|c| nws::point_in_ar_20mi_warning_buffer(c.lat, c.lon))
            .collect();
        let max_ps = ar_cells.iter().map(|c| c.prob_severe).max().unwrap_or(0);
        let max_tor = ar_cells.iter().map(|c| c.prob_tor).max().unwrap_or(0);
        let max_hail = ar_cells.iter().map(|c| c.prob_hail).max().unwrap_or(0);
        let max_wind = ar_cells.iter().map(|c| c.prob_wind).max().unwrap_or(0);
        if ar_cells.is_empty() || (max_ps < 30 && max_tor < 10 && max_hail < 25 && max_wind < 25) {
            return None;
        }
        let active_cnt = ar_cells
            .iter()
            .filter(|c| c.prob_severe >= 30 || c.prob_tor >= 10 || c.prob_hail >= 25 || c.prob_wind >= 25)
            .count();
        Some(format!(
            "Live 2-minute NOAA ProbSevere v3 tracks {} active severe storm cell{} in the Arkansas region (peak cell severity {}%, tornado {}%, damaging wind {}%, large hail {}%).",
            active_cnt,
            if active_cnt == 1 { "" } else { "s" },
            max_ps,
            max_tor,
            max_wind,
            max_hail
        ))
    }
}

fn parse_num(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(0.0),
        _ => 0.0,
    }
}

fn parse_pct(v: Option<&Value>) -> u8 {
    parse_num(v).round().clamp(0.0, 100.0) as u8
}

/// Compute exact polygon centroid from GeoJSON Polygon/MultiPolygon coordinates,
/// fixing NOAA ProbSevere's occasionally coarse/integer `MLAT`/`MLON` properties.
fn polygon_centroid(geom: Option<&Value>) -> Option<(f64, f64)> {
    let g = geom?;
    let coords = g.get("coordinates")?.as_array()?;
    let ring = match g.get("type").and_then(|v| v.as_str()).unwrap_or("") {
        "Polygon" => coords.first()?.as_array()?,
        "MultiPolygon" => coords.first()?.as_array()?.first()?.as_array()?,
        _ => return None,
    };
    // Exclude duplicate closing vertex if ring closes onto first point
    let n_eff = if ring.len() > 2 && ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    if n_eff == 0 {
        return None;
    }
    let mut sum_lat = 0.0_f64;
    let mut sum_lon = 0.0_f64;
    let mut cnt = 0usize;
    for pt in ring.iter().take(n_eff) {
        if let Some(pair) = pt.as_array() {
            if let (Some(lo), Some(la)) = (pair.first().and_then(|v| v.as_f64()), pair.get(1).and_then(|v| v.as_f64())) {
                if la.is_finite() && lo.is_finite() {
                    sum_lat += la;
                    sum_lon += lo;
                    cnt += 1;
                }
            }
        }
    }
    (cnt > 0).then(|| (sum_lat / cnt as f64, sum_lon / cnt as f64))
}

/// Parses an operational NOAA/NCEP `MRMS_PROBSEVERE_*.json` FeatureCollection, filtering
/// strictly to storm objects inside Arkansas + 50-mile buffer.
pub fn parse_probsevere_geojson(val: &Value) -> ProbSevereResponse {
    let product = val
        .get("product")
        .and_then(|v| v.as_str())
        .unwrap_or("ProbSevere 3.0")
        .to_string();
    let valid_time = val
        .get("validTime")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let feats = val
        .get("features")
        .and_then(|v| v.as_array())
        .map(|v| v.as_slice())
        .unwrap_or(&[]);

    let mut domain_cells = Vec::new();
    let mut max_ps = 0u8;
    let mut max_pt = 0u8;
    let mut max_ph = 0u8;
    let mut max_pw = 0u8;

    for f in feats {
        let Some(props) = f.get("properties") else {
            continue;
        };
        let (lat, lon) = polygon_centroid(f.get("geometry")).unwrap_or_else(|| {
            (parse_num(props.get("MLAT")), parse_num(props.get("MLON")))
        });
        if !lat.is_finite()
            || !lon.is_finite()
            || !(DOMAIN_MIN_LAT..=DOMAIN_MAX_LAT).contains(&lat)
            || !(DOMAIN_MIN_LON..=DOMAIN_MAX_LON).contains(&lon)
        {
            continue;
        }
        let ps = parse_pct(props.get("ProbSevere").or_else(|| f.pointer("/models/probsevere/PROB")));
        let pt = parse_pct(props.get("ProbTor").or_else(|| f.pointer("/models/probtor/PROB")));
        let ph = parse_pct(props.get("ProbHail").or_else(|| f.pointer("/models/probhail/PROB")));
        let pw = parse_pct(props.get("ProbWind").or_else(|| f.pointer("/models/probwind/PROB")));
        let mesh_in = (parse_num(props.get("MESH")).max(0.0) * 100.0).round() / 100.0;
        let raw_llaz = parse_num(props.get("MAXLLAZ")).max(0.0);
        // Convert s^-1 (e.g. 0.006) into 10^-3 s^-1 (6.0)
        let max_llaz_e3 = if raw_llaz < 0.25 {
            (raw_llaz * 1000.0 * 10.0).round() / 10.0
        } else {
            (raw_llaz * 10.0).round() / 10.0
        };
        let raw_mlaz = parse_num(props.get("P98MLAZ").or_else(|| props.get("MAXMLAZ"))).max(0.0);
        let max_mlaz_e3 = if raw_mlaz < 0.25 {
            (raw_mlaz * 1000.0 * 10.0).round() / 10.0
        } else {
            (raw_mlaz * 10.0).round() / 10.0
        };
        let mucape_jkg = parse_num(props.get("MUCAPE")).max(0.0).round() as i32;
        let ebshear_kt = (parse_num(props.get("EBSHEAR")).max(0.0) * 10.0).round() / 10.0;
        let srh01_m2s2 = parse_num(props.get("SRH01KM")).round() as i32;
        let comp_ref_dbz = (parse_num(props.get("COMPREF")) * 10.0).round() / 10.0;
        let flash_rate = (parse_num(props.get("FLASH_RATE")).max(0.0) * 10.0).round() / 10.0;
        let lja_str = props
            .get("LJA")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let lightning_jump = parse_num(props.get("LJA")) >= 2.0
            || lja_str.to_ascii_lowercase().contains("yes")
            || lja_str.to_ascii_lowercase().contains("sigma");
        let motion_east_ms = parse_num(props.get("MOTION_EAST"));
        let motion_south_ms = parse_num(props.get("MOTION_SOUTH"));
        let id = props
            .get("ID")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| props.get("ID").and_then(|v| v.as_u64()).map(|n| n.to_string()))
            .unwrap_or_else(|| format!("{:.2}_{:.2}", lat, lon));
        let geometry = f.get("geometry").cloned().unwrap_or(Value::Null);

        max_ps = max_ps.max(ps);
        max_pt = max_pt.max(pt);
        max_ph = max_ph.max(ph);
        max_pw = max_pw.max(pw);

        domain_cells.push(ProbSevereCell {
            id,
            lat,
            lon,
            prob_severe: ps,
            prob_tor: pt,
            prob_hail: ph,
            prob_wind: pw,
            mesh_in,
            max_llaz_e3,
            max_mlaz_e3,
            mucape_jkg,
            ebshear_kt,
            srh01_m2s2,
            comp_ref_dbz,
            flash_rate,
            lightning_jump,
            motion_east_ms,
            motion_south_ms,
            geometry,
        });
    }

    domain_cells.sort_by(|a, b| {
        b.prob_severe
            .cmp(&a.prob_severe)
            .then_with(|| b.prob_tor.cmp(&a.prob_tor))
    });

    ProbSevereResponse {
        product,
        valid_time,
        fetched_at: Utc::now().to_rfc3339(),
        total_conus_cells: feats.len(),
        domain_cells,
        max_prob_severe: max_ps,
        max_prob_tor: max_pt,
        max_prob_hail: max_ph,
        max_prob_wind: max_pw,
    }
}

pub fn get_cached_probsevere(cache: &CacheStore) -> Option<ProbSevereResponse> {
    if let Some(f) = cache.get_fresh::<ProbSevereResponse>(PROBSEVERE_CACHE_KEY) {
        return Some(f);
    }
    cache
        .get_stale_with_age::<ProbSevereResponse>(PROBSEVERE_CACHE_KEY)
        .filter(|(_, age)| *age <= PROBSEVERE_MAX_STALE_SECS)
        .map(|(v, _)| v)
}

fn is_valid_probsevere_filename(candidate: &str) -> bool {
    candidate.len() == 36
        && candidate.starts_with("MRMS_PROBSEVERE_")
        && candidate.ends_with(".json")
        && candidate
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
}

fn is_probsevere_filename_fresh(fname: &str, now: chrono::DateTime<Utc>) -> bool {
    let Some(ts_part) = fname
        .strip_prefix("MRMS_PROBSEVERE_")
        .and_then(|s| s.strip_suffix(".json"))
    else {
        return false;
    };
    let Ok(naive) = chrono::NaiveDateTime::parse_from_str(ts_part, "%Y%m%d_%H%M%S") else {
        return false;
    };
    let age_secs = (now - naive.and_utc()).num_seconds();
    age_secs <= PROBSEVERE_MAX_STALE_SECS && age_secs >= -300
}

fn extract_latest_probsevere_filename(html: &str) -> Option<String> {
    let mut latest: Option<&str> = None;
    let mut rest = html;
    while let Some(pos) = rest.find("MRMS_PROBSEVERE_") {
        let sub = &rest[pos..];
        if let Some(end) = sub.find(".json") {
            let candidate = &sub[..end + 5];
            if is_valid_probsevere_filename(candidate) {
                if latest.map(|prev| candidate > prev).unwrap_or(true) {
                    latest = Some(candidate);
                }
                rest = &sub[end + 5..];
            } else {
                // Do not skip past `.json` when an earlier malformed occurrence lacks `.json`
                rest = &sub["MRMS_PROBSEVERE_".len()..];
            }
        } else {
            break;
        }
    }
    latest.map(|s| s.to_string())
}

/// Parses S3 ListObjectsV2 XML strictly inside `<Key>...</Key>` tags so echoed `<StartAfter>` / `<Prefix>`
/// elements during `00:00–00:20 UTC` rollover NEVER poison the latest-object filename!
fn extract_latest_s3_probsevere_filename(xml: &str) -> Option<String> {
    let mut latest: Option<&str> = None;
    let mut rest = xml;
    while let Some(k_start) = rest.find("<Key>") {
        let after_open = &rest[k_start + 5..];
        let Some(k_end) = after_open.find("</Key>") else {
            break;
        };
        let key_body = after_open[..k_end].trim();
        let fname = key_body.rsplit('/').next().unwrap_or(key_body);
        if is_valid_probsevere_filename(fname) && latest.map(|prev| fname > prev).unwrap_or(true) {
            latest = Some(fname);
        }
        rest = &after_open[k_end + 6..];
    }
    latest.map(|s| s.to_string())
}

/// Zero-quota AWS S3 fallback (`s3://noaa-mrms-pds/ProbSevere/YYYYMMDD/`) when `mrms.ncep.noaa.gov`
/// is rate-limited or degraded during major CONUS severe outbreaks!
async fn fetch_probsevere_s3_fallback(client: &Client, user_agent: &str) -> Result<ProbSevereResponse> {
    use chrono::Timelike;
    let now = Utc::now();
    // Only check yesterday's S3 prefix during 00:00-01:59 UTC rollover (never return day-old cells!).
    let day_offsets: &[i64] = if now.hour() < 2 { &[0, 1] } else { &[0] };
    for &d_off in day_offsets {
        let day = now - chrono::Duration::days(d_off);
        let ymd = day.format("%Y%m%d").to_string();
        let start_hr = if d_off == 0 {
            format!("{:02}", now.hour().saturating_sub(2))
        } else {
            "22".to_string()
        };
        let list_url = format!(
            "{}/?list-type=2&prefix=ProbSevere/{}/&start-after=ProbSevere/{}/MRMS_PROBSEVERE_{}_{}0000.json&max-keys=1000",
            PROBSEVERE_S3_BASE, ymd, ymd, ymd, start_hr
        );
        let Ok(resp) = client
            .get(&list_url)
            .header("User-Agent", user_agent)
            .timeout(std::time::Duration::from_secs(8))
            .send()
            .await
        else {
            continue;
        };
        let Ok(xml) = resp.error_for_status().map(|r| r.text()) else {
            continue;
        };
        let Ok(xml_txt) = xml.await else {
            continue;
        };
        if let Some(fname) = extract_latest_s3_probsevere_filename(&xml_txt) {
            // Strict freshness guard: reject any object older than PROBSEVERE_MAX_STALE_SECS (20 min)!
            if !is_probsevere_filename_fresh(&fname, now) {
                continue;
            }
            let file_url = format!("{}/ProbSevere/{}/{}", PROBSEVERE_S3_BASE, ymd, fname);
            let Ok(data_resp) = client
                .get(&file_url)
                .header("User-Agent", user_agent)
                .timeout(std::time::Duration::from_secs(10))
                .send()
                .await
            else {
                continue;
            };
            let Ok(ok_resp) = data_resp.error_for_status() else {
                continue;
            };
            let Ok(val) = ok_resp.json::<Value>().await else {
                continue;
            };
            return Ok(parse_probsevere_geojson(&val));
        }
    }
    Err(anyhow!("No fresh MRMS_PROBSEVERE_*.json found on AWS S3 noaa-mrms-pds"))
}

pub async fn fetch_probsevere_snapshot(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
) -> Result<ProbSevereResponse> {
    if let Some(f) = cache.get_fresh::<ProbSevereResponse>(PROBSEVERE_CACHE_KEY) {
        return Ok(f);
    }
    let _permit = PROBSEVERE_SEM
        .get_or_init(|| Semaphore::new(1))
        .acquire()
        .await
        .map_err(|e| anyhow!("ProbSevere semaphore closed: {}", e))?;
    if let Some(f) = cache.get_fresh::<ProbSevereResponse>(PROBSEVERE_CACHE_KEY) {
        return Ok(f);
    }

    let ncep_fetched: Result<ProbSevereResponse> = if rate_limit::is_cooling_down("probsevere") {
        Err(anyhow!("NCEP ProbSevere cooldown active; trying AWS S3 mirror"))
    } else {
        async {
            let idx_resp = client
                .get(PROBSEVERE_INDEX_URL)
                .header("User-Agent", user_agent)
                .timeout(std::time::Duration::from_secs(8))
                .send()
                .await?;
            let idx_html = rate_limit::check_response("probsevere", idx_resp, 120, 900)?
                .error_for_status()?
                .text()
                .await?;
            let fname = extract_latest_probsevere_filename(&idx_html)
                .ok_or_else(|| anyhow!("No MRMS_PROBSEVERE_*.json entry found in NCEP directory"))?;
            if !is_probsevere_filename_fresh(&fname, Utc::now()) {
                return Err(anyhow!("Latest NCEP ProbSevere file {} is stale (>20m); failing over to S3", fname));
            }
            let file_url = format!("{}{}", PROBSEVERE_INDEX_URL, fname);
            let data_resp = client
                .get(&file_url)
                .header("User-Agent", user_agent)
                .timeout(std::time::Duration::from_secs(10))
                .send()
                .await?;
            let val: Value = rate_limit::check_response("probsevere", data_resp, 120, 900)?
                .error_for_status()?
                .json()
                .await?;
            Ok(parse_probsevere_geojson(&val))
        }
        .await
    };

    let fetched = match ncep_fetched {
        Ok(snap) => Ok(snap),
        Err(_) => fetch_probsevere_s3_fallback(client, user_agent).await,
    };

    match fetched {
        Ok(snap) => {
            cache.set(PROBSEVERE_CACHE_KEY, &snap, PROBSEVERE_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            if let Some(stale) = get_cached_probsevere(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_live_noaa_probsevere_v3_and_filters_to_arkansas_domain() {
        let sample = json!({
            "product": "ProbSevere 3.0",
            "validTime": "20261221_154239 UTC",
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": { "type": "Polygon", "coordinates": [[[-92.3, 34.7], [-92.2, 34.7], [-92.2, 34.8], [-92.3, 34.7]]] },
                    "properties": {
                        "ID": "4421",
                        "MLAT": "34.75",
                        "MLON": "-92.25",
                        "ProbSevere": "72",
                        "ProbTor": "28",
                        "ProbHail": "65",
                        "ProbWind": "54",
                        "MESH": "1.35",
                        "MAXLLAZ": "0.007",
                        "P98MLAZ": "0.003",
                        "MUCAPE": "2450",
                        "EBSHEAR": "48.2",
                        "SRH01KM": "215",
                        "COMPREF": "63.5",
                        "FLASH_RATE": "24",
                        "LJA": "3.2",
                        "MOTION_EAST": "14.2",
                        "MOTION_SOUTH": "-5.1"
                    }
                },
                {
                    "type": "Feature",
                    "geometry": { "type": "Polygon", "coordinates": [[[-96.0, 26.4], [-95.9, 26.4], [-95.9, 26.5], [-96.0, 26.4]]] },
                    "properties": { "ID": "9999", "MLAT": "26.40", "MLON": "-95.95", "ProbSevere": "90" }
                }
            ]
        });

        let parsed = parse_probsevere_geojson(&sample);
        assert_eq!(parsed.total_conus_cells, 2);
        assert_eq!(parsed.domain_cells.len(), 1);
        assert_eq!(parsed.max_prob_severe, 72);
        assert_eq!(parsed.max_prob_tor, 28);
        assert_eq!(parsed.domain_cells[0].max_llaz_e3, 7.0);
        assert_eq!(parsed.domain_cells[0].max_mlaz_e3, 3.0);
        assert_eq!(parsed.domain_cells[0].mucape_jkg, 2450);
        assert!((parsed.domain_cells[0].ebshear_kt - 48.2).abs() < 0.01);
        assert_eq!(parsed.domain_cells[0].srh01_m2s2, 215);
        assert!(parsed.domain_cells[0].lightning_jump);
        let near = parsed.sample_nearby_max(34.74, -92.28, 25.0).expect("nearby cell");
        assert_eq!(near.0, 72);
        assert_eq!(near.1, 28);
        assert!(parsed.ai_severe_note().unwrap().contains("ProbSevere v3"));
        assert_eq!(
            extract_latest_probsevere_filename(
                r#"<a href="MRMS_PROBSEVERE_20261221_154040.json">a</a><a href="MRMS_PROBSEVERE_20261221_154239.json">b</a>"#
            ).as_deref(),
            Some("MRMS_PROBSEVERE_20261221_154239.json")
        );
        // CRITICAL regression: S3 <StartAfter> echo during 00:00–00:20 UTC rollover must NEVER be picked as a key!
        let s3_empty_xml = r#"<ListBucketResult><KeyCount>0</KeyCount><StartAfter>ProbSevere/20261230/MRMS_PROBSEVERE_20261230_000000.json</StartAfter></ListBucketResult>"#;
        assert_eq!(extract_latest_s3_probsevere_filename(s3_empty_xml), None);
        let s3_valid_xml = r#"<ListBucketResult><StartAfter>ProbSevere/20261230/MRMS_PROBSEVERE_20261230_235959.json</StartAfter><Contents><Key>ProbSevere/20261230/MRMS_PROBSEVERE_20261230_141000.json</Key></Contents><Contents><Key>ProbSevere/20261230/MRMS_PROBSEVERE_20261230_141200.json</Key></Contents></ListBucketResult>"#;
        assert_eq!(
            extract_latest_s3_probsevere_filename(s3_valid_xml).as_deref(),
            Some("MRMS_PROBSEVERE_20261230_141200.json")
        );
    }
}
