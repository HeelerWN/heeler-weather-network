use crate::cache::CacheStore;
use crate::config::{domain_locations, nearest_location, point_in_domain_bbox, LocationSpec};
use crate::models::{
    AlertItem, CurrentConditions, DailyForecast, HourlyForecast, ModelBiasEntry, PrecipPoint,
};
use crate::services::ensemble::{
    compute_dewpoint_f, compute_feels_like_f, format_precip_range, PointEnsembleResult,
};
use crate::services::rate_limit;
use crate::services::solar;
use anyhow::Result;
use chrono::{DateTime, Duration as ChronoDuration, FixedOffset, Timelike, Utc};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::OnceLock;

const AR_COUNTIES_GEOJSON: &str = include_str!("../../data/ar_counties.geojson");
const AR_DOMAIN_GEOJSON: &str = include_str!("../../data/ar_domain.geojson");

static AR_20MI_BUFFER_RING: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
static AR_STATE_RING: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
static STATION_WIND_DEG: OnceLock<std::sync::RwLock<std::collections::HashMap<String, f64>>> =
    OnceLock::new();

fn record_station_wind_deg(station_id: &str, deg_opt: Option<f64>) {
    let lock = STATION_WIND_DEG.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    if let Ok(mut map) = lock.write() {
        if let Some(d) = deg_opt.filter(|v| v.is_finite() && *v > 0.0) {
            map.insert(station_id.to_string(), d.rem_euclid(360.0));
        } else {
            map.remove(station_id);
        }
    }
}

fn lookup_station_wind_deg(station_id: &str) -> Option<f64> {
    STATION_WIND_DEG
        .get()
        .and_then(|l| l.read().ok())
        .and_then(|m| m.get(station_id).copied())
}

fn parse_domain_ring(feature_id: &str) -> Vec<(f64, f64)> {
    let Ok(val) = serde_json::from_str::<Value>(AR_DOMAIN_GEOJSON) else {
        return Vec::new();
    };
    let Some(feats) = val.get("features").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    for f in feats {
        if f.pointer("/properties/id").and_then(|v| v.as_str()) == Some(feature_id) {
            if let Some(ext) = f
                .pointer("/geometry/coordinates/0")
                .and_then(|v| v.as_array())
            {
                return ext
                    .iter()
                    .filter_map(|pt| {
                        let a = pt.as_array()?;
                        Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
                    })
                    .collect();
            }
        }
    }
    Vec::new()
}

fn ar_20mi_buffer_ring() -> &'static [(f64, f64)] {
    AR_20MI_BUFFER_RING.get_or_init(|| parse_domain_ring("ar_20mi_buffer"))
}

fn ar_state_ring() -> &'static [(f64, f64)] {
    AR_STATE_RING.get_or_init(|| parse_domain_ring("ar_state"))
}

/// Exact geometric test: returns true iff `(lat, lon)` lies inside Arkansas or within
/// 20.0 miles of the actual Arkansas state border polygon (`ar_20mi_buffer`).
pub fn point_in_ar_20mi_warning_buffer(lat: f64, lon: f64) -> bool {
    if !point_in_domain_bbox(lat, lon) {
        return false;
    }
    let ring = ar_20mi_buffer_ring();
    if ring.len() >= 3 {
        point_in_ring(lon, lat, ring)
    } else {
        true
    }
}

/// Immediately adjacent out-of-state counties physically touching the Arkansas state border (0 mi),
/// used strictly for non-polygon (`geometry: null`) county/zone Watches & Advisories so border
/// warnings that may carry into Arkansas appear without pulling distant counties 40–150 mi away.
const BORDER_TOUCHING_UGCS: &[&str] = &[
    // Louisiana parishes touching AR
    "LAC015", "LAC017", "LAC027", "LAC035", "LAC067", "LAC111", "LAC119", "LAC123",
    // Missouri counties touching AR
    "MOC009", "MOC023", "MOC069", "MOC091", "MOC119", "MOC149", "MOC153", "MOC155", "MOC181", "MOC209", "MOC213",
    // Mississippi counties touching AR
    "MSC011", "MSC027", "MSC033", "MSC055", "MSC143", "MSC151",
    // Oklahoma counties touching AR
    "OKC001", "OKC041", "OKC079", "OKC089", "OKC135",
    // Tennessee counties touching AR
    "TNC045", "TNC097", "TNC157", "TNC167",
    // Texas counties touching AR
    "TXC037", "TXC067",
];

const BORDER_TOUCHING_NAMES: &[(&str, &str)] = &[
    ("Bossier", "LA"), ("Caddo", "LA"), ("Claiborne", "LA"), ("East Carroll", "LA"),
    ("Morehouse", "LA"), ("Union", "LA"), ("Webster", "LA"), ("West Carroll", "LA"),
    ("Barry", "MO"), ("Butler", "MO"), ("Dunklin", "MO"), ("Howell", "MO"),
    ("McDonald", "MO"), ("Oregon", "MO"), ("Ozark", "MO"), ("Pemiscot", "MO"),
    ("Ripley", "MO"), ("Stone", "MO"), ("Taney", "MO"),
    ("Bolivar", "MS"), ("Coahoma", "MS"), ("DeSoto", "MS"), ("Issaquena", "MS"),
    ("Tunica", "MS"), ("Washington", "MS"),
    ("Adair", "OK"), ("Delaware", "OK"), ("Le Flore", "OK"), ("McCurtain", "OK"), ("Sequoyah", "OK"),
    ("Dyer", "TN"), ("Lauderdale", "TN"), ("Shelby", "TN"), ("Tipton", "TN"),
    ("Bowie", "TX"), ("Cass", "TX"),
];

fn matches_border_touching_county(area_desc: &str, ugc_codes: &[String]) -> bool {
    if ugc_codes
        .iter()
        .any(|u| BORDER_TOUCHING_UGCS.iter().any(|b| u.eq_ignore_ascii_case(b)))
    {
        return true;
    }
    let area_lc = area_desc.to_lowercase();
    BORDER_TOUCHING_NAMES.iter().any(|(name, st)| {
        let n_lc = name.to_lowercase();
        let st_lc = st.to_lowercase();
        area_lc.contains(&format!("{}, {}", n_lc, st_lc))
            || area_lc.contains(&format!("{} county, {}", n_lc, st_lc))
            || area_lc.contains(&format!("{} parish, {}", n_lc, st_lc))
    })
}

struct CountyPolygon {
    name: String,
    fips_county: String,
    min_lat: f64,
    max_lat: f64,
    min_lon: f64,
    max_lon: f64,
    rings: Vec<Vec<(f64, f64)>>, // exterior rings as (lon, lat)
}

static AR_COUNTY_POLYGONS: OnceLock<Vec<CountyPolygon>> = OnceLock::new();

fn ar_county_polygons() -> &'static [CountyPolygon] {
    AR_COUNTY_POLYGONS.get_or_init(|| {
        let Ok(val) = serde_json::from_str::<Value>(AR_COUNTIES_GEOJSON) else {
            return Vec::new();
        };
        let Some(feats) = val.get("features").and_then(|v| v.as_array()) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(feats.len());
        for f in feats {
            let Some(name) = f.pointer("/properties/NAME").and_then(|v| v.as_str()) else {
                continue;
            };
            let fips_county = f
                .pointer("/properties/COUNTY")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let Some(geom) = f.get("geometry") else {
                continue;
            };
            let gtype = geom.get("type").and_then(|v| v.as_str()).unwrap_or("");
            let Some(coords) = geom.get("coordinates").and_then(|v| v.as_array()) else {
                continue;
            };
            let mut rings: Vec<Vec<(f64, f64)>> = Vec::new();
            let parse_ring = |arr: &Vec<Value>| -> Vec<(f64, f64)> {
                arr.iter()
                    .filter_map(|pt| {
                        let a = pt.as_array()?;
                        Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
                    })
                    .collect()
            };
            if gtype == "Polygon" {
                if let Some(ext) = coords.first().and_then(|v| v.as_array()) {
                    let r = parse_ring(ext);
                    if r.len() >= 3 {
                        rings.push(r);
                    }
                }
            } else if gtype == "MultiPolygon" {
                for poly in coords {
                    if let Some(ext) = poly.as_array().and_then(|p| p.first()).and_then(|v| v.as_array()) {
                        let r = parse_ring(ext);
                        if r.len() >= 3 {
                            rings.push(r);
                        }
                    }
                }
            }
            if rings.is_empty() {
                continue;
            }
            let mut min_lat = f64::INFINITY;
            let mut max_lat = f64::NEG_INFINITY;
            let mut min_lon = f64::INFINITY;
            let mut max_lon = f64::NEG_INFINITY;
            for r in &rings {
                for &(lon, lat) in r {
                    if lat < min_lat { min_lat = lat; }
                    if lat > max_lat { max_lat = lat; }
                    if lon < min_lon { min_lon = lon; }
                    if lon > max_lon { max_lon = lon; }
                }
            }
            out.push(CountyPolygon {
                name: name.to_string(),
                fips_county,
                min_lat,
                max_lat,
                min_lon,
                max_lon,
                rings,
            });
        }
        out
    })
}

fn point_in_ring(lon: f64, lat: f64, ring: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = ring[i];
        let (xj, yj) = ring[j];
        let intersects = ((yi > lat) != (yj > lat))
            && (lon < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-12) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Exact 0ms in-memory point-in-polygon lookup against all 75 Arkansas counties.
pub fn resolve_ar_county_pip(lat: f64, lon: f64) -> Option<String> {
    for c in ar_county_polygons() {
        if lat < c.min_lat || lat > c.max_lat || lon < c.min_lon || lon > c.max_lon {
            continue;
        }
        if c.rings.iter().any(|r| point_in_ring(lon, lat, r)) {
            return Some(c.name.clone());
        }
    }
    None
}

/// Exact 6-char NWS county UGC FIPS code (`ARC###`) for any of the 75 Arkansas counties.
pub fn ar_county_ugc_code(county: &str) -> Option<String> {
    let target = normalize_county_token(county);
    if target.is_empty() {
        return None;
    }
    for c in ar_county_polygons() {
        if !c.fips_county.is_empty() && normalize_county_token(&c.name) == target {
            return Some(format!("ARC{:0>3}", c.fips_county));
        }
    }
    None
}

/// Normalizes county/parish tokens cleanly (`"St. Francis County"` -> `"saint francis"`).
pub fn normalize_county_token(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    for suffix in [" county", " parish", " co.", " co"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim().to_string();
        }
    }
    if let Some(rest) = s.strip_prefix("st. ") {
        s = format!("saint {}", rest.trim());
    } else if let Some(rest) = s.strip_prefix("st ") {
        s = format!("saint {}", rest.trim());
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_us_state_code(s: &str) -> bool {
    matches!(
        s,
        "AL" | "AK" | "AZ" | "AR" | "CA" | "CO" | "CT" | "DE" | "FL" | "GA"
            | "HI" | "ID" | "IL" | "IN" | "IA" | "KS" | "KY" | "LA" | "ME" | "MD"
            | "MA" | "MI" | "MN" | "MS" | "MO" | "MT" | "NE" | "NV" | "NH" | "NJ"
            | "NM" | "NY" | "NC" | "ND" | "OH" | "OK" | "OR" | "PA" | "RI" | "SC"
            | "SD" | "TN" | "TX" | "UT" | "VT" | "VA" | "WA" | "WV" | "WI" | "WY"
            | "DC"
    )
}

fn state_name_to_code(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ar" | "arkansas" => Some("AR"),
        "mo" | "missouri" => Some("MO"),
        "tn" | "tennessee" => Some("TN"),
        "ms" | "mississippi" => Some("MS"),
        "la" | "louisiana" => Some("LA"),
        "tx" | "texas" => Some("TX"),
        "ok" | "oklahoma" => Some("OK"),
        "ky" | "kentucky" => Some("KY"),
        "ks" | "kansas" => Some("KS"),
        "al" | "alabama" => Some("AL"),
        _ => None,
    }
}

/// Splits a trailing `, ST` state suffix ONLY when the segment after the last comma is
/// actually a valid US state code/name (preserving Oxford commas in NWS forecast zones like
/// `"Eastern, Central, and Southern Searcy County Higher Elevations"`).
fn split_trailing_state(part: &str) -> (&str, Option<String>) {
    let trimmed = part.trim();
    if let Some((head, tail)) = trimmed.rsplit_once(',') {
        let t = tail.trim();
        let up = t.to_ascii_uppercase();
        if t.len() == 2 && is_us_state_code(&up) {
            return (head.trim(), Some(up));
        }
        if let Some(code) = state_name_to_code(t) {
            return (head.trim(), Some(code.to_string()));
        }
    }
    (trimmed, None)
}

fn word_boundary_county_match(hay: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    // Reject river/mountain/creek/lake/bayou geographic features that share county names
    // (e.g. "White River at Newport" must NOT trigger White County; "Arkansas River at Van Buren"
    // must NOT trigger Arkansas County; "Ouachita Mountains" must NOT trigger Ouachita County).
    const EXCLUDED_FOLLOWERS: [&str; 10] = [
        "river",
        "mountains",
        "mountain",
        "creek",
        "lake",
        "bayou",
        "basin",
        "valley",
        "national forest",
        "dam",
    ];
    let mut start = 0usize;
    while let Some(pos) = hay[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let left_ok = hay[..abs]
            .chars()
            .next_back()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        let right_ok = hay[end..]
            .chars()
            .next()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        if left_ok && right_ok {
            let after = hay[end..].trim_start();
            let is_feature = EXCLUDED_FOLLOWERS.iter().any(|f| {
                after.starts_with(f)
                    && after[f.len()..]
                        .chars()
                        .next()
                        .map(|c| !c.is_alphanumeric())
                        .unwrap_or(true)
            });
            if !is_feature {
                return true;
            }
        }
        let step = hay[abs..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        start = abs + step;
    }
    false
}

/// Authoritative life-safety alert matcher shared across `/api/alerts`, `/api/home`, and Web Push:
/// 1. Preserves IEM Backup Mirror WFO-level alerts when `api.weather.gov` is down.
/// 2. Matches county/parish ONLY when `county` is non-empty (prevents city-vs-county collisions like
///    Benton/Saline Co -> Benton Co, Searcy/White Co -> Searcy Co, Conway/Faulkner Co -> Conway Co).
/// 3. Validates explicit `, ST` state suffixes AND NWS `geocode.UGC` state prefixes (prevents
///    cross-state collisions like Union Parish LA -> Union Co AR or Washington Co OK -> Washington Co AR).
/// 4. Handles directional/elevation NWS forecast zones (`"Northern White"`, `"Eastern, Central, and
///    Southern Searcy County Higher Elevations"`) while excluding river/mountain false matches.
pub fn alert_matches_location(
    area_desc: &str,
    sender_name: &str,
    ugc_codes: &[String],
    county: &str,
    state: &str,
    town_name: &str,
    wfo: &str,
) -> bool {
    let area_lc = area_desc.to_ascii_lowercase();
    let sender_lc = sender_name.to_ascii_lowercase();

    // 1. Preserve IEM Backup Mirror WFO-level warnings when api.weather.gov is unreachable
    if area_lc.contains("iem backup") || sender_lc.contains("iem backup") {
        let wfo_up = wfo.trim().to_ascii_uppercase();
        if !wfo_up.is_empty()
            && (area_desc.to_ascii_uppercase().contains(&format!("NWS {}", wfo_up))
                || sender_name.to_ascii_uppercase().contains(&format!("NWS {}", wfo_up)))
        {
            return true;
        }
        return false;
    }

    let county_norm = normalize_county_token(county);
    let target = if !county_norm.is_empty() {
        county_norm
    } else {
        normalize_county_token(town_name)
    };
    if target.is_empty() {
        return false;
    }

    let target_state = state_name_to_code(state)
        .map(|s| s.to_string())
        .unwrap_or_else(|| state.trim().to_ascii_uppercase());

    // Authoritative UGC state prefixes (e.g. "ARC145", "ARZ033", "OKC147", "LAC111")
    let ugc_states: Vec<String> = ugc_codes
        .iter()
        .filter_map(|code| {
            let c = code.trim();
            if c.len() >= 2 && c.as_bytes()[0].is_ascii_alphabetic() && c.as_bytes()[1].is_ascii_alphabetic() {
                let st = c[0..2].to_ascii_uppercase();
                if is_us_state_code(&st) {
                    return Some(st);
                }
            }
            None
        })
        .collect();

    // If NWS supplied authoritative UGC codes and NONE are in the user's state, reject immediately!
    if !target_state.is_empty() && !ugc_states.is_empty() && !ugc_states.iter().any(|s| s == &target_state) {
        return false;
    }

    // Authoritative 6-char county UGC FIPS primary matching for all 75 Arkansas counties (`ARC###`):
    // Eliminates multi-state WFO collisions (e.g. SHV "Miller; Union" with ARC091 + LAC111 matching Union Co AR)
    // and generic "Arkansas" word collisions whenever county-level UGC codes are present.
    if target_state == "AR" {
        if let Some(expected_ugc) = ar_county_ugc_code(&target) {
            let has_county_ugcs = ugc_codes.iter().any(|code| {
                let b = code.trim().as_bytes();
                b.len() == 6
                    && b[0].is_ascii_alphabetic()
                    && b[1].is_ascii_alphabetic()
                    && b[2].eq_ignore_ascii_case(&b'C')
                    && b[3..6].iter().all(|d| d.is_ascii_digit())
            });
            if has_county_ugcs {
                return ugc_codes
                    .iter()
                    .any(|c| c.trim().eq_ignore_ascii_case(&expected_ugc));
            }
        }
    }

    // Fallback WFO state when neither `, ST` nor UGC is present
    let sender_single_state: Option<&'static str> = if sender_lc.contains("little rock") {
        Some("AR")
    } else {
        None
    };

    area_desc.split(';').any(|raw_part| {
        let part = raw_part.trim();
        if part.is_empty() {
            return false;
        }
        let (area_head, explicit_state) = split_trailing_state(part);
        if !target_state.is_empty() {
            if let Some(ref st) = explicit_state {
                if st != &target_state {
                    return false;
                }
            } else if ugc_states.is_empty() {
                // No explicit `, ST` and no UGC: check single-state WFO if known
                if let Some(wfo_st) = sender_single_state {
                    if wfo_st != target_state {
                        return false;
                    }
                }
            }
        }
        let norm_head = normalize_county_token(area_head);
        if norm_head == target {
            return true;
        }
        // Normalize both "st." and "st " -> "saint " inside multi-word forecast zones too
        let mut hay = area_head
            .to_ascii_lowercase()
            .replace("st. ", "saint ");
        if let Some(rest) = hay.strip_prefix("st ") {
            hay = format!("saint {}", rest);
        }
        hay = hay
            .replace(" st ", " saint ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        word_boundary_county_match(&hay, &target)
    })
}

/// Resolves any clicked (lat, lon) inside the Arkansas + 50-mile domain to its exact
/// city/town, state, county, WFO, and nearest ASOS station using official NWS /points metadata.
/// Snaps arbitrary map clicks to a 0.05° (~3.5 mile) grid and caches results for 7 days
/// so repeated clicks across the same town never hammer api.weather.gov.
pub fn is_safe_nws_api_url(raw: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(raw.trim()) else {
        return false;
    };
    parsed.scheme() == "https"
        && parsed.host_str() == Some("api.weather.gov")
        && parsed.port().is_none()
        && parsed.username().is_empty()
        && parsed.password().is_none()
}

pub async fn resolve_point_location(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    lat: f64,
    lon: f64,
) -> LocationSpec {
    let nearest = nearest_location(lat, lon);
    // Snap to 0.02° (~1.4 mile) grid so Ozark/Ouachita ridges & adjacent valleys never collide
    // on the same cache key while nearby clicks inside the same neighborhood share forecasts.
    let snapped_lat = (lat * 50.0).round() / 50.0;
    let snapped_lon = (lon * 50.0).round() / 50.0;
    let id = format!("pt-{:.3}-{:.3}", snapped_lat, snapped_lon);
    let cache_key = format!("nws_pt_loc:v3:{}", id);
    if let Some(cached) = cache.get_fresh::<LocationSpec>(&cache_key) {
        return cached;
    }

    if rate_limit::is_cooling_down("nws") {
        if let Some(stale) = cache.get_stale::<LocationSpec>(&cache_key) {
            return stale;
        }
    } else {
        let url = format!(
            "https://api.weather.gov/points/{:.4},{:.4}",
            snapped_lat, snapped_lon
        );
        if let Ok(resp) = client
            .get(&url)
            .header("User-Agent", user_agent)
            .header("Accept", "application/geo+json")
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
        {
            if let Ok(resp) = rate_limit::check_response("nws", resp, 300, 3600) {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        if let Some(props) = val.get("properties").filter(|v| v.is_object()).cloned() {
                            let city = props
                                .pointer("/relativeLocation/properties/city")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| format!("Near {}", nearest.name));
                            let state = props
                                .pointer("/relativeLocation/properties/state")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| nearest.state.clone());
                            let wfo = props
                                .get("gridId")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| nearest.wfo.clone());
                            let in_ar = state.eq_ignore_ascii_case("AR");

                            // Resolve the exact closest official NWS/FAA ASOS/AWOS station (covers all ~110+ AR & border stations,
                            // including smaller AWOS airfields like KCCA Clinton, KM19 Newport, KBDQ Morrilton, KMWT Mt Ida).
                            let mut exact_station = nearest.asos_station.clone();
                            if let Some(stations_url) = props
                                .get("observationStations")
                                .and_then(|v| v.as_str())
                                .filter(|s| is_safe_nws_api_url(s))
                            {
                                if let Ok(st_resp) = client
                                    .get(stations_url)
                                    .header("User-Agent", user_agent)
                                    .header("Accept", "application/geo+json")
                                    .timeout(std::time::Duration::from_secs(6))
                                    .send()
                                    .await
                                {
                                    if let Ok(st_resp) = rate_limit::check_response("nws", st_resp, 300, 3600) {
                                        if st_resp.status().is_success() {
                                            if let Ok(st_val) = st_resp.json::<Value>().await {
                                                if let Some(first_id) = st_val
                                                    .pointer("/features/0/properties/stationIdentifier")
                                                    .and_then(|v| v.as_str())
                                                    .filter(|s| s.len() >= 3 && s.len() <= 5)
                                                {
                                                    exact_station = first_id.to_uppercase();
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            let resolved_county = if in_ar {
                                resolve_ar_county_pip(snapped_lat, snapped_lon)
                                    .unwrap_or_else(|| nearest.county.clone())
                            } else {
                                nearest.county.clone()
                            };
                            let resolved = LocationSpec {
                                id,
                                name: city,
                                state: state.clone(),
                                county: resolved_county,
                                lat: snapped_lat,
                                lon: snapped_lon,
                                wfo,
                                asos_station: exact_station,
                                in_arkansas: in_ar,
                                region: if in_ar {
                                    format!("Point Forecast ({:.2}°N, {:.2}°W)", snapped_lat, snapped_lon.abs())
                                } else {
                                    format!("Border ({})", state)
                                },
                            };
                            cache.set(&cache_key, &resolved, 604_800); // 7-day static GIS cache
                            return resolved;
                        }
                    }
                }
            }
        }
    }

    let fallback_county = resolve_ar_county_pip(snapped_lat, snapped_lon)
        .unwrap_or_else(|| nearest.county.clone());
    LocationSpec {
        id,
        name: format!("Near {}", nearest.name),
        state: nearest.state,
        county: fallback_county,
        lat: snapped_lat,
        lon: snapped_lon,
        wfo: nearest.wfo,
        asos_station: nearest.asos_station,
        in_arkansas: nearest.in_arkansas,
        region: format!("Point Forecast ({:.2}°N, {:.2}°W)", snapped_lat, snapped_lon.abs()),
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NwsObs {
    pub temp_f: Option<f64>,
    pub dewpoint_f: Option<f64>,
    pub humidity_pct: Option<u8>,
    pub wind_mph: Option<f64>,
    pub wind_dir: Option<String>,
    pub description: Option<String>,
    pub observed_at: Option<String>,
    #[serde(default)]
    pub pressure_inhg: Option<f64>,
    #[serde(default)]
    pub visibility_mi: Option<f64>,
    #[serde(default)]
    pub freezing_fog: bool,
    #[serde(default)]
    pub has_precip_or_obstruction: bool,
}

/// Extracts surface visibility (statute miles), live METAR Freezing Fog (`FZFG`) status, and
/// active precipitation/non-fog obstruction status from an Iowa Mesonet (IEM) row while strictly
/// excluding vicinity (`VC*`), shallow ground fog (`MIFG`), and active winter/liquid precipitation.
fn parse_iem_vis_and_fzfg(row: &Value, temp_f: Option<f64>) -> (Option<f64>, bool, bool, Option<String>) {
    let visibility_mi = row
        .get("vsby")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && (0.0..=20.0).contains(v))
        .map(|v| (v * 100.0).round() / 100.0);

    let mut tokens: Vec<String> = Vec::new();
    if let Some(arr) = row.get("wxcodes").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                for tok in s.split_whitespace() {
                    tokens.push(tok.to_ascii_uppercase());
                }
            }
        }
    } else if let Some(s) = row.get("wxcodes").and_then(|v| v.as_str()) {
        for tok in s.split_whitespace() {
            tokens.push(tok.to_ascii_uppercase());
        }
    }

    let has_active_precip = tokens.iter().any(|t| {
        !t.starts_with("VC")
            && (t.contains("RA")
                || t.contains("SN")
                || t.contains("PL")
                || t.contains("DZ")
                || t.contains("GR")
                || t.contains("GS")
                || t.contains("SG")
                || t.contains("IC")
                || t.contains("UP")
                || t.contains("TS"))
    });
    let has_non_fog_obstruction = tokens.iter().any(|t| {
        t.contains("FU")
            || t.contains("HZ")
            || t.contains("DU")
            || t.contains("SA")
            || t.contains("VA")
            || t.contains("PY")
            || t.contains("BLSN")
            || t.contains("BLDU")
            || t == "BR"
    });
    let has_precip_or_obstruction = has_active_precip || has_non_fog_obstruction;
    let has_explicit_fzfg = tokens.iter().any(|t| !t.starts_with("VC") && t.contains("FZFG"));
    let has_fg = tokens
        .iter()
        .any(|t| !t.starts_with("VC") && t != "MIFG" && (t == "FG" || t == "BCFG" || t == "PRFG" || t == "FZFG"));
    let subfreezing = temp_f.map(|t| t <= 32.5).unwrap_or(false);
    let temp_fzfg_sane = temp_f.map(|t| t <= 34.0).unwrap_or(true);
    let freezing_fog = (has_explicit_fzfg && temp_fzfg_sane && !has_active_precip)
        || (has_fg
            && !has_active_precip
            && subfreezing
            && visibility_mi.map(|v| v <= 1.0).unwrap_or(false));
    let wx_desc = if has_active_precip {
        None
    } else if freezing_fog {
        Some("Freezing Fog".to_string())
    } else if has_fg && visibility_mi.map(|v| v <= 1.0).unwrap_or(false) {
        Some("Fog".to_string())
    } else {
        None
    };
    (visibility_mi, freezing_fog, has_precip_or_obstruction, wx_desc)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum StationKind {
    #[default]
    FaaAsos,
    GovResearch,
    CitizenCwop,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainStationObs {
    pub station_id: String,
    pub lat: f64,
    pub lon: f64,
    pub obs: NwsObs,
    #[serde(default)]
    pub kind: StationKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitizenStationMeta {
    pub id: String,
    pub name: String,
    pub lat: f64,
    pub lon: f64,
}

pub fn haversine_miles(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 3958.7613_f64;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let a = (dlat / 2.0).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dlon / 2.0).sin().powi(2);
    2.0 * r * a.sqrt().min(1.0).asin()
}

pub async fn fetch_domain_alerts(
    client: &Client,
    user_agent: &str,
    loc: &LocationSpec,
) -> Result<Vec<AlertItem>> {
    // Primary: official NOAA/NWS alerts API across Arkansas + 6 border states
    let url = "https://api.weather.gov/alerts/active?area=AR,MO,TN,MS,LA,TX,OK";
    let primary = async {
        rate_limit::check_or_err("nws")?;
        let raw_resp = client
            .get(url)
            .header("User-Agent", user_agent)
            .header("Accept", "application/geo+json")
            .timeout(std::time::Duration::from_secs(12))
            .send()
            .await?;
        let val: Value = rate_limit::check_response("nws", raw_resp, 300, 3600)?
            .error_for_status()?
            .json()
            .await?;
        Ok::<Value, anyhow::Error>(val)
    }
    .await;

    let val = match primary {
        Ok(v) => v,
        Err(primary_err) => {
            tracing::warn!(
                "Primary NOAA/NWS alerts API failed ({}); failing over to Iowa Mesonet (IEM) live Storm-Based Warnings mirror.",
                primary_err
            );
            return fetch_iem_sbw_backup_alerts(client, loc).await;
        }
    };

    let features = val
        .get("features")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let domain_wfos = [
        "NWS Little Rock AR",
        "NWS Tulsa OK",
        "NWS Memphis TN",
        "NWS Shreveport LA",
        "NWS Jackson MS",
        "NWS Springfield MO",
        "NWS Paducah KY",
    ];

    let mut alerts = Vec::new();
    for feat in features {
        let Some(props) = feat.get("properties") else {
            continue;
        };
        let sender = props
            .get("senderName")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let area_desc = props
            .get("areaDesc")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let ugc_codes: Vec<String> = props
            .pointer("/geocode/UGC")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.trim().to_ascii_uppercase()))
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        // Include if alert explicitly covers Arkansas, OR:
        // - For polygon alerts (Tornado/Severe T-Storm/Flash Flood Warnings & SPS): polygon intersects
        //   the exact Arkansas + 20-mile state-line border (`ar_20mi_buffer`) so border warnings that may
        //   carry over into Arkansas appear without flooding the state with distant 40–150 mi warnings!
        // - For non-polygon county/zone alerts (`geometry: null`): matches an immediately touching border county.
        let geom_opt = feat
            .get("geometry")
            .filter(|g| !g.is_null() && g.get("coordinates").is_some());
        let geom_in_domain = geom_opt
            .map(geometry_intersects_domain)
            .unwrap_or(false);
        let ar_mentioned = area_desc.contains(", AR")
            || area_desc.ends_with(" AR")
            || sender.contains("Little Rock")
            || ugc_codes.iter().any(|u| u.starts_with("AR"));
        let border_county_match = geom_opt.is_none()
            && domain_wfos.iter().any(|w| sender.contains(w))
            && matches_border_touching_county(area_desc, &ugc_codes);

        if !(ar_mentioned || geom_in_domain || border_county_match) {
            continue;
        }

        let event = props
            .get("event")
            .and_then(|v| v.as_str())
            .unwrap_or("Weather Alert")
            .to_string();
        let event_lc = event.to_lowercase();
        let category = if event_lc.contains("warning") || event_lc.contains("emergency") {
            "warning"
        } else if event_lc.contains("watch") {
            "watch"
        } else if event_lc.contains("advisory") {
            "advisory"
        } else {
            "statement"
        }
        .to_string();

        let local_match = alert_matches_location(
            area_desc,
            sender,
            &ugc_codes,
            &loc.county,
            &loc.state,
            &loc.name,
            &loc.wfo,
        );

        let geometry = feat
            .get("geometry")
            .filter(|g| !g.is_null() && g.get("coordinates").is_some())
            .cloned();

        let param_first = |key: &str| -> Option<String> {
            props
                .pointer(&format!("/parameters/{}", key))
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };

        let tornado_detection = param_first("tornadoDetection");
        let max_wind_gust = param_first("maxWindGust");
        let max_hail_size = param_first("maxHailSize").map(|s| {
            if s.to_lowercase().contains("in") {
                s
            } else {
                format!("{}\"", s)
            }
        });
        let storm_motion = param_first("eventMotionDescription").and_then(|raw| parse_storm_motion(&raw));
        let damage_threat = param_first("tornadoDamageThreat")
            .or_else(|| param_first("thunderstormDamageThreat"))
            .or_else(|| param_first("flashFloodDamageThreat"))
            .map(|s| s.to_uppercase());
        let headline_raw = props
            .get("headline")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let desc_raw = props
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let combined_lc = format!("{} {} {}", event_lc, headline_raw.to_lowercase(), desc_raw.to_lowercase());
        let is_pds = combined_lc.contains("particularly dangerous situation")
            || param_first("NWSheadline")
                .map(|s| s.to_lowercase().contains("particularly dangerous situation"))
                .unwrap_or(false);
        let is_emergency = combined_lc.contains("tornado emergency")
            || combined_lc.contains("flash flood emergency")
            || damage_threat.as_deref() == Some("CATASTROPHIC");

        alerts.push(AlertItem {
            id: props
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            event,
            severity: props
                .get("severity")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown")
                .to_string(),
            urgency: props
                .get("urgency")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown")
                .to_string(),
            certainty: props
                .get("certainty")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown")
                .to_string(),
            category,
            headline: headline_raw.to_string(),
            area_desc: area_desc.to_string(),
            description: desc_raw.to_string(),
            instruction: props
                .get("instruction")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            effective: props
                .get("effective")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            expires: props
                .get("expires")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            sender_name: sender.to_string(),
            local_match,
            geometry,
            tornado_detection,
            max_wind_gust,
            max_hail_size,
            storm_motion,
            damage_threat,
            is_pds,
            is_emergency,
            ugc_codes,
        });
    }

    // Sort: Emergencies & PDS/Destructive first, then local matches, then warnings > watches > advisories > statements
    alerts.sort_by_key(|a| {
        let emer_rank: u8 = if a.is_emergency {
            0
        } else if a.damage_threat.as_deref() == Some("DESTRUCTIVE") || a.is_pds {
            1
        } else if a.tornado_detection.as_deref().map(|s| s.eq_ignore_ascii_case("OBSERVED")).unwrap_or(false) {
            2
        } else {
            3
        };
        let cat_rank = match a.category.as_str() {
            "warning" => 0,
            "watch" => 1,
            "advisory" => 2,
            _ => 3,
        };
        (emer_rank, !a.local_match, cat_rank)
    });

    Ok(alerts)
}

/// Independent FOSS backup alert mirror via Iowa Environmental Mesonet (IEM) live NWS Storm-Based Warnings.
/// Used automatically whenever api.weather.gov experiences an outage so Tornado/Severe/Flash Flood alerts keep firing.
async fn fetch_iem_sbw_backup_alerts(
    client: &Client,
    loc: &LocationSpec,
) -> Result<Vec<AlertItem>> {
    rate_limit::check_or_err("iem")?;
    let url = "https://mesonet.agron.iastate.edu/geojson/sbw.geojson";
    let raw_resp = client
        .get(url)
        .timeout(std::time::Duration::from_secs(12))
        .send()
        .await?;
    let val: Value = rate_limit::check_response("iem", raw_resp, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let features = val
        .get("features")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let _domain_wfo_codes = ["LZK", "TSA", "MEG", "SHV", "JAN", "SGF", "PAH"];
    let mut alerts = Vec::new();

    for feat in features {
        let Some(props) = feat.get("properties") else {
            continue;
        };
        let wfo = props
            .get("wfo")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_uppercase();
        let geom = feat
            .get("geometry")
            .filter(|g| !g.is_null() && g.get("coordinates").is_some())
            .cloned();
        let geom_in_domain = geom
            .as_ref()
            .map(geometry_intersects_domain)
            .unwrap_or(false);

        if !(geom_in_domain || wfo == "LZK") {
            continue;
        }

        let event = props
            .get("ps")
            .and_then(|v| v.as_str())
            .unwrap_or("Severe Weather Warning")
            .to_string();
        let event_lc = event.to_lowercase();
        let category = if event_lc.contains("warning") || event_lc.contains("emergency") {
            "warning"
        } else if event_lc.contains("watch") {
            "watch"
        } else if event_lc.contains("advisory") {
            "advisory"
        } else {
            "statement"
        }
        .to_string();

        let severity = if event_lc.contains("tornado") {
            "Extreme"
        } else if event_lc.contains("warning") {
            "Severe"
        } else {
            "Moderate"
        }
        .to_string();

        let id = props
            .get("product_id")
            .and_then(|v| v.as_str())
            .map(|s| format!("iem-sbw-{}", s))
            .unwrap_or_else(|| {
                format!(
                    "iem-sbw-{}-{}",
                    wfo,
                    props.get("eventid").and_then(|v| v.as_i64()).unwrap_or(0)
                )
            });

        let area_desc = format!("NWS {} Forecast Area (via IEM Backup Mirror)", wfo);
        let local_match = wfo == loc.wfo.to_uppercase();
        let expires = props
            .get("expire_utc")
            .or_else(|| props.get("expire"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let effective = props
            .get("issue")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        alerts.push(AlertItem {
            id,
            event: event.clone(),
            severity,
            urgency: "Immediate".into(),
            certainty: "Observed".into(),
            category,
            headline: format!("{} issued by NWS {} (IEM Backup Feed)", event, wfo),
            area_desc,
            description: format!(
                "Active {} reported via Iowa Environmental Mesonet backup mirror while NOAA api.weather.gov is temporarily unreachable. Monitor local radar and official NWS {} guidance.",
                event, wfo
            ),
            instruction: Some("Take standard weather safety precautions for this warning area.".into()),
            effective,
            expires,
            sender_name: format!("NWS {} (IEM Backup)", wfo),
            local_match,
            geometry: geom,
            tornado_detection: None,
            max_wind_gust: None,
            max_hail_size: None,
            storm_motion: None,
            damage_threat: None,
            is_pds: false,
            is_emergency: false,
            ugc_codes: Vec::new(),
        });
    }

    Ok(alerts)
}

fn geometry_intersects_domain(geom: &Value) -> bool {
    let Some(coords) = geom.get("coordinates") else {
        return false;
    };
    fn ring_hits_ar_20mi(ring: &[Value]) -> bool {
        let pts: Vec<(f64, f64)> = ring
            .iter()
            .filter_map(|p| {
                let a = p.as_array()?;
                Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
            })
            .collect();
        if pts.is_empty() {
            return false;
        }
        // 1. Check every polygon vertex and segment midpoint against the exact 20-mile Arkansas polygon
        for &(lon, lat) in &pts {
            if point_in_ar_20mi_warning_buffer(lat, lon) {
                return true;
            }
        }
        for w in pts.windows(2) {
            let mid_lon = 0.5 * (w[0].0 + w[1].0);
            let mid_lat = 0.5 * (w[0].1 + w[1].1);
            if point_in_ar_20mi_warning_buffer(mid_lat, mid_lon) {
                return true;
            }
        }
        // 2. Also handle large watch/warning polygons whose corners sit outside 20mi while enclosing Arkansas
        if pts.len() >= 3 {
            if point_in_ring(-92.2896, 34.7465, &pts) {
                return true;
            }
            for &(lon, lat) in ar_state_ring().iter().step_by(4) {
                if point_in_ring(lon, lat, &pts) {
                    return true;
                }
            }
        }
        false
    }
    fn walk(v: &Value) -> bool {
        if let Some(arr) = v.as_array() {
            if arr.len() >= 2 && arr[0].is_number() && arr[1].is_number() {
                let lon = arr[0].as_f64().unwrap_or(0.0);
                let lat = arr[1].as_f64().unwrap_or(0.0);
                return point_in_ar_20mi_warning_buffer(lat, lon);
            }
            // Check if this array is a coordinate ring [[lon, lat], ...]
            if arr
                .first()
                .and_then(|p| p.as_array())
                .map(|p| p.len() >= 2 && p[0].is_number() && p[1].is_number())
                .unwrap_or(false)
            {
                return ring_hits_ar_20mi(arr);
            }
            return arr.iter().any(walk);
        }
        false
    }
    walk(coords)
}

fn obs_timestamp_epoch(obs: &NwsObs) -> Option<i64> {
    obs.observed_at
        .as_deref()
        .and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
        .map(|dt| dt.timestamp())
}

pub fn parse_iem_current_obs(val: &Value) -> Option<NwsObs> {
    let row = val.get("data")?.as_array()?.first()?;
    let temp_f = row.get("tmpf").and_then(|v| v.as_f64());
    let dewpoint_f = match (temp_f, row.get("dwpf").and_then(|v| v.as_f64())) {
        (Some(t), Some(d)) => Some(d.min(t)),
        (_, d) => d,
    };
    let humidity_pct = row
        .get("relh")
        .and_then(|v| v.as_f64())
        .map(|v| v.round().clamp(0.0, 100.0) as u8);
    let wind_mph = row
        .get("sknt")
        .and_then(|v| v.as_f64())
        .map(|kt| kt.max(0.0) * 1.15078);
    let wind_dir = row
        .get("drct")
        .and_then(|v| v.as_f64())
        .filter(|_| wind_mph.unwrap_or(0.0) >= 0.5)
        .map(degrees_to_cardinal);
    let sky = row
        .get("skyc1")
        .and_then(|v| v.as_str())
        .and_then(|code| match code {
            "CLR" | "SKC" => Some("Clear".to_string()),
            "FEW" => Some("Mostly Clear".to_string()),
            "SCT" => Some("Partly Cloudy".to_string()),
            "BKN" => Some("Mostly Cloudy".to_string()),
            "OVC" | "VV" => Some("Overcast".to_string()),
            _ => None,
        });
    let observed_at = row
        .get("utc_valid")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let pressure_inhg = row
        .get("alti")
        .and_then(|v| v.as_f64())
        .filter(|v| (27.5..=31.5).contains(v))
        .or_else(|| {
            row.get("mslp")
                .and_then(|v| v.as_f64())
                .filter(|v| (930.0..=1067.0).contains(v))
                .map(|hpa| hpa * 0.029529983)
        })
        .map(|v| (v * 100.0).round() / 100.0);

    if temp_f.is_none() && observed_at.is_none() {
        return None;
    }

    let (visibility_mi, freezing_fog, has_precip_or_obstruction, wx_desc) = parse_iem_vis_and_fzfg(row, temp_f);

    Some(NwsObs {
        temp_f,
        dewpoint_f,
        humidity_pct,
        wind_mph,
        wind_dir,
        description: wx_desc.or(sky),
        observed_at,
        pressure_inhg,
        visibility_mi,
        freezing_fog,
        has_precip_or_obstruction,
    })
}

async fn fetch_iem_latest_obs(client: &Client, station: &str) -> Result<NwsObs> {
    rate_limit::check_or_err("iem")?;
    let st_upper = station.trim().to_uppercase();
    let iem_id = if st_upper.len() == 4 && st_upper.starts_with('K') {
        &st_upper[1..]
    } else {
        st_upper.as_str()
    };
    let url = format!(
        "https://mesonet.agron.iastate.edu/api/1/currents.json?station={}",
        iem_id
    );
    let raw_resp = client
        .get(&url)
        .timeout(std::time::Duration::from_secs(8))
        .send()
        .await?;
    let val: Value = rate_limit::check_response("iem", raw_resp, 180, 1800)?
        .error_for_status()?
        .json()
        .await?;
    parse_iem_current_obs(&val)
        .ok_or_else(|| anyhow::anyhow!("IEM current observation missing for {}", station))
}

fn parse_nws_obs_properties(props: &Value) -> NwsObs {
    let temp_c = props.pointer("/temperature/value").and_then(|v| v.as_f64());
    let dew_c = props.pointer("/dewpoint/value").and_then(|v| v.as_f64());
    let rh = props
        .pointer("/relativeHumidity/value")
        .and_then(|v| v.as_f64())
        .map(|v| v.round().clamp(0.0, 100.0) as u8);
    let wind_raw = props.pointer("/windSpeed/value").and_then(|v| v.as_f64());
    let wind_unit = props
        .pointer("/windSpeed/unitCode")
        .and_then(|v| v.as_str())
        .unwrap_or("wmoUnit:km_h-1");
    let wind_mph = wind_raw.map(|w| {
        if wind_unit.contains("m_s") {
            w * 2.23694
        } else {
            w * 0.621371
        }
    });
    let wind_deg = props
        .pointer("/windDirection/value")
        .and_then(|v| v.as_f64());

    let pressure_inhg = props
        .pointer("/barometricPressure/value")
        .and_then(|v| v.as_f64())
        .or_else(|| props.pointer("/seaLevelPressure/value").and_then(|v| v.as_f64()))
        .map(|pa| pa / 3386.3886666667)
        .filter(|v| (27.5..=31.5).contains(v))
        .map(|v| (v * 100.0).round() / 100.0);

    let tf = temp_c.map(|c| c * 9.0 / 5.0 + 32.0);
    let df = match (tf, dew_c.map(|c| c * 9.0 / 5.0 + 32.0)) {
        (Some(t), Some(d)) => Some(d.min(t)),
        (_, d) => d,
    };
    let visibility_mi = props
        .pointer("/visibility/value")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|m| ((m / 1609.344).clamp(0.0, 20.0) * 100.0).round() / 100.0);
    let raw_desc = props
        .get("textDescription")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    let desc_lc = raw_desc.as_deref().unwrap_or("").to_ascii_lowercase();
    let pw_arr = props.get("presentWeather").and_then(|v| v.as_array());
    let has_pw_precip = desc_lc.contains("snow")
        || desc_lc.contains("rain")
        || desc_lc.contains("sleet")
        || desc_lc.contains("drizzle")
        || desc_lc.contains("thunder")
        || desc_lc.contains("ice pellet")
        || pw_arr
            .map(|arr| {
                arr.iter().any(|w| {
                    let wx = w.get("weather").and_then(|x| x.as_str()).unwrap_or("").to_ascii_lowercase();
                    let raw_s = w.get("rawString").and_then(|x| x.as_str()).unwrap_or("").to_ascii_uppercase();
                    !raw_s.starts_with("VC")
                        && (wx.contains("rain")
                            || wx.contains("snow")
                            || wx.contains("sleet")
                            || wx.contains("drizzle")
                            || wx.contains("hail")
                            || wx.contains("ice_pellets")
                            || wx.contains("thunder"))
                })
            })
            .unwrap_or(false);
    let has_pw_obstruction = desc_lc.contains("smoke")
        || desc_lc.contains("haze")
        || desc_lc.contains("dust")
        || desc_lc.contains("mist")
        || pw_arr
            .map(|arr| {
                arr.iter().any(|w| {
                    let wx = w.get("weather").and_then(|x| x.as_str()).unwrap_or("").to_ascii_lowercase();
                    wx.contains("smoke") || wx.contains("haze") || wx.contains("dust") || wx.contains("mist")
                })
            })
            .unwrap_or(false);
    let pw_fzfg = pw_arr
        .map(|arr| {
            arr.iter().any(|w| {
                let raw_s = w.get("rawString").and_then(|x| x.as_str()).unwrap_or("").to_ascii_uppercase();
                let wx = w.get("weather").and_then(|x| x.as_str()).unwrap_or("").to_ascii_lowercase();
                let md = w.get("modifier").and_then(|x| x.as_str()).unwrap_or("").to_ascii_lowercase();
                let prox = w.get("proximity").and_then(|x| x.as_str()).unwrap_or("").to_ascii_lowercase();
                !raw_s.starts_with("VC")
                    && !prox.contains("vicinity")
                    && (raw_s.contains("FZFG") || (wx == "fog" && md == "freezing"))
            })
        })
        .unwrap_or(false);
    let in_vicinity = desc_lc.contains("vicinity");
    let temp_fzfg_sane = tf.map(|t| t <= 34.0).unwrap_or(true);
    let freezing_fog = !has_pw_precip
        && temp_fzfg_sane
        && (pw_fzfg
            || (!in_vicinity && desc_lc.contains("freezing fog"))
            || (!in_vicinity
                && desc_lc.contains("fog")
                && !desc_lc.contains("shallow")
                && tf.map(|t| t <= 32.5).unwrap_or(false)
                && visibility_mi.map(|v| v <= 1.0).unwrap_or(false)));
    let description = if freezing_fog {
        Some("Freezing Fog".to_string())
    } else {
        raw_desc
    };
    NwsObs {
        temp_f: tf,
        dewpoint_f: df,
        humidity_pct: rh,
        wind_mph,
        wind_dir: wind_deg.map(degrees_to_cardinal),
        description,
        observed_at: props
            .get("timestamp")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        pressure_inhg,
        visibility_mi,
        freezing_fog,
        has_precip_or_obstruction: has_pw_precip || has_pw_obstruction,
    }
}

/// Fetches the most recent observation with a non-null temperature (+ preferably dewpoint)
/// from `/stations/{station}/observations?limit=5`, avoiding false null dropouts when a CWOP
/// or ARDOT RWIS station uploads an intermediate rain/pressure-only packet.
async fn fetch_nws_station_recent_valid_obs(
    client: &Client,
    user_agent: &str,
    station: &str,
    timeout_secs: u64,
) -> Result<NwsObs> {
    rate_limit::check_or_err("nws")?;
    let url = format!(
        "https://api.weather.gov/stations/{}/observations?limit=5",
        station
    );
    let raw_resp = client
        .get(&url)
        .header("User-Agent", user_agent)
        .header("Accept", "application/geo+json")
        .timeout(std::time::Duration::from_secs(timeout_secs))
        .send()
        .await?;
    let val: Value = rate_limit::check_response("nws", raw_resp, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let mut temp_only_fallback: Option<NwsObs> = None;
    let mut best_complete: Option<NwsObs> = None;
    let mut recent_temps: Vec<(i64, f64)> = Vec::with_capacity(5);
    if let Some(features) = val.get("features").and_then(|v| v.as_array()) {
        for feat in features {
            let props = feat.get("properties").unwrap_or(&Value::Null);
            let obs = parse_nws_obs_properties(props);
            if let (Some(tf), Some(ts)) = (obs.temp_f, obs_timestamp_epoch(&obs)) {
                recent_temps.push((ts, tf));
            }
            if best_complete.is_none() && obs.temp_f.is_some() && obs.dewpoint_f.is_some() {
                best_complete = Some(obs);
            } else if obs.temp_f.is_some() && temp_only_fallback.is_none() {
                temp_only_fallback = Some(obs);
            }
        }
    }
    // MET Norway titanlib / CrowdQC Stuck-Sensor Persistence Gate:
    // If >=4 consecutive observations span >=3 hours with <0.05°F total variation, reject frozen probe!
    if recent_temps.len() >= 4 {
        let t_min_ts = recent_temps.iter().map(|(ts, _)| *ts).min().unwrap_or(0);
        let t_max_ts = recent_temps.iter().map(|(ts, _)| *ts).max().unwrap_or(0);
        let min_tf = recent_temps.iter().map(|(_, t)| *t).fold(f64::INFINITY, f64::min);
        let max_tf = recent_temps.iter().map(|(_, t)| *t).fold(f64::NEG_INFINITY, f64::max);
        if (t_max_ts - t_min_ts) >= 10_800 && (max_tf - min_tf) < 0.05 {
            anyhow::bail!("Stuck-sensor zero-variance rejection for {} ({:.1}°F flat over {}s)", station, min_tf, t_max_ts - t_min_ts);
        }
    }
    best_complete
        .or(temp_only_fallback)
        .ok_or_else(|| anyhow::anyhow!("No valid temperature in last 5 obs for {}", station))
}

async fn fetch_nws_station_obs_with_timeout(
    client: &Client,
    user_agent: &str,
    station: &str,
    timeout_secs: u64,
) -> Result<NwsObs> {
    rate_limit::check_or_err("nws")?;
    let url = format!(
        "https://api.weather.gov/stations/{}/observations/latest",
        station
    );
    let raw_resp = client
        .get(&url)
        .header("User-Agent", user_agent)
        .header("Accept", "application/geo+json")
        .timeout(std::time::Duration::from_secs(timeout_secs))
        .send()
        .await?;
    let val: Value = rate_limit::check_response("nws", raw_resp, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let props = val.get("properties").cloned().unwrap_or(Value::Null);
    Ok(parse_nws_obs_properties(&props))
}

async fn fetch_nws_station_obs_raw(
    client: &Client,
    user_agent: &str,
    station: &str,
) -> Result<NwsObs> {
    fetch_nws_station_obs_with_timeout(client, user_agent, station, 10).await
}

pub async fn fetch_latest_obs(
    client: &Client,
    user_agent: &str,
    station: &str,
) -> Result<NwsObs> {
    // Known state-maintained Arkansas AWOS stations (KDRP Forrest City, KBDQ Morrilton) publish live
    // METARs to Iowa Mesonet (IEM) `AR_ASOS` but return permanent HTTP 404 on `api.weather.gov/stations/*`.
    // Route them directly to IEM first to eliminate avoidable 404 timeouts every verification/refresh cycle.
    if matches!(
        station.trim().to_ascii_uppercase().as_str(),
        "KDRP" | "KBDQ"
    ) {
        if let Ok(iem_obs) = fetch_iem_latest_obs(client, station).await {
            if iem_obs.temp_f.is_some() {
                return Ok(iem_obs);
            }
        }
    }
    let nws_res = fetch_nws_station_obs_raw(client, user_agent, station).await;
    let now_ts = chrono::Utc::now().timestamp();

    match nws_res {
        Ok(nws_obs) => {
            let nws_age_secs = obs_timestamp_epoch(&nws_obs)
                .map(|ts| (now_ts - ts).max(0))
                .unwrap_or(i64::MAX);
            // If NWS has a valid temperature reported within the last 45 minutes, use it directly.
            if nws_obs.temp_f.is_some() && nws_age_secs <= 2700 {
                return Ok(nws_obs);
            }
            // Otherwise check Iowa Mesonet (IEM) live ASOS/AWOS feed for a fresher valid observation.
            if let Ok(iem_obs) = fetch_iem_latest_obs(client, station).await {
                if iem_obs.temp_f.is_some() {
                    let iem_ts = obs_timestamp_epoch(&iem_obs).unwrap_or(0);
                    let nws_ts = obs_timestamp_epoch(&nws_obs).unwrap_or(0);
                    if nws_obs.temp_f.is_none() || iem_ts > nws_ts {
                        return Ok(iem_obs);
                    }
                }
            }
            Ok(nws_obs)
        }
        Err(nws_err) => {
            if let Ok(iem_obs) = fetch_iem_latest_obs(client, station).await {
                if iem_obs.temp_f.is_some() {
                    tracing::warn!(
                        "Primary NWS station obs failed for {} ({}); using live IEM ASOS/AWOS backup.",
                        station,
                        nws_err
                    );
                    return Ok(iem_obs);
                }
            }
            Err(nws_err)
        }
    }
}

/// Parses an IEM `/api/1/currents.json?network=...` payload into fresh DomainStationObs entries
/// inside the Arkansas + 50-mile buffer bounding box, rejecting any station older than `max_age_secs`.
pub fn parse_iem_network_mesh(val: &Value, now_ts: i64, max_age_secs: i64) -> Vec<DomainStationObs> {
    let Some(rows) = val.get("data").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for row in rows {
        let Some(lat) = row.get("lat").and_then(|v| v.as_f64()) else {
            continue;
        };
        let Some(lon) = row.get("lon").and_then(|v| v.as_f64()) else {
            continue;
        };
        if !(31.8..=37.8).contains(&lat) || !(-96.4..=-88.2).contains(&lon) {
            continue;
        }
        let Some(raw_st) = row.get("station").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(temp_f) = row.get("tmpf").and_then(|v| v.as_f64()) else {
            continue;
        };
        if !(-40.0..=130.0).contains(&temp_f) {
            continue;
        }
        let observed_at = row
            .get("utc_valid")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let Some(obs_ts) = observed_at
            .as_deref()
            .and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
            .map(|dt| dt.timestamp())
        else {
            continue;
        };
        // Reject dead/stuck stations (e.g., offline AWOS reporting days-old timestamps)
        if now_ts - obs_ts > max_age_secs || obs_ts - now_ts > 1800 {
            continue;
        }

        let st_upper = raw_st.trim().to_uppercase();
        let station_id = if st_upper.len() == 3 {
            format!("K{}", st_upper)
        } else {
            st_upper
        };

        let dewpoint_f = row.get("dwpf").and_then(|v| v.as_f64()).map(|d| d.min(temp_f));
        let humidity_pct = row
            .get("relh")
            .and_then(|v| v.as_f64())
            .map(|v| v.round().clamp(0.0, 100.0) as u8);
        let wind_mph = row
            .get("sknt")
            .and_then(|v| v.as_f64())
            .map(|kt| kt.max(0.0) * 1.15078);
        let raw_drct = row
            .get("drct")
            .and_then(|v| v.as_f64())
            .filter(|&d| d.is_finite() && d > 0.0 && wind_mph.unwrap_or(0.0) >= 0.5);
        record_station_wind_deg(&station_id, raw_drct);
        let wind_dir = raw_drct.map(degrees_to_cardinal);
        let description = row
            .get("skyc1")
            .and_then(|v| v.as_str())
            .and_then(|code| match code {
                "CLR" | "SKC" => Some("Clear".to_string()),
                "FEW" => Some("Mostly Clear".to_string()),
                "SCT" => Some("Partly Cloudy".to_string()),
                "BKN" => Some("Mostly Cloudy".to_string()),
                "OVC" | "VV" => Some("Overcast".to_string()),
                _ => None,
            });

        let net_str = row.get("network").and_then(|v| v.as_str()).unwrap_or("");
        // ARDOT RWIS (`ARD##`) sit beside interstate asphalt -> classify strictly as CitizenCwop
        // (subject to full 6-gate QC & capped non-official trust, never uncapped 0.90 GovResearch!).
        let kind = if net_str.ends_with("_RWIS") || station_id.starts_with("ARD") {
            StationKind::CitizenCwop
        } else {
            StationKind::FaaAsos
        };

        let pressure_inhg = row
            .get("alti")
            .and_then(|v| v.as_f64())
            .filter(|v| (27.5..=31.5).contains(v))
            .or_else(|| {
                row.get("mslp")
                    .and_then(|v| v.as_f64())
                    .filter(|v| (930.0..=1067.0).contains(v))
                    .map(|hpa| hpa * 0.029529983)
            })
            .map(|v| (v * 100.0).round() / 100.0);

        let (visibility_mi, freezing_fog, has_precip_or_obstruction, wx_desc) = parse_iem_vis_and_fzfg(row, Some(temp_f));

        out.push(DomainStationObs {
            station_id,
            lat,
            lon,
            obs: NwsObs {
                temp_f: Some(temp_f),
                dewpoint_f,
                humidity_pct,
                wind_mph,
                wind_dir,
                description: wx_desc.or(description),
                observed_at,
                pressure_inhg,
                visibility_mi,
                freezing_fog,
                has_precip_or_obstruction,
            },
            kind,
        });
    }
    out
}

/// Summary returned by `fetch_domain_station_mesh_with_prev`, preserving full 6-gate QC visibility.
#[derive(Debug, Clone)]
pub struct DomainMeshRefreshResult {
    pub stations: Vec<DomainStationObs>,
    pub faa_count: usize,
    pub rwis_passed: usize,
    pub rwis_rejected: usize,
    pub carried_forward: usize,
    pub failed_networks: usize,
}

/// Pure merge + 6-gate QC step for the statewide ASOS/AWOS + ARDOT RWIS mesh:
/// - Carries forward any missing FAA ASOS/AWOS or ARDOT RWIS station from `prev_mesh` whose own
///   `observed_at` timestamp is still fresh (`<= 60 min` old, not `> 15 min` in the future) so a
///   transient IEM state-network drop (`AR_ASOS` timeout returning 34/165 stations) NEVER wipes
///   Arkansas FAA anchors or causes false `Gate 3: No FAA anchor` CWOP rejections.
/// - Re-runs full 6-gate meteorological QC on every ARDOT RWIS roadside probe against the complete
///   FAA anchor snapshot + 2.5 km RTMA double-lock.
pub fn merge_domain_station_mesh_with_carryover(
    fresh_asos: Vec<DomainStationObs>,
    fresh_rwis: Vec<DomainStationObs>,
    prev_mesh: Option<&[DomainStationObs]>,
    now_ts: i64,
) -> (Vec<DomainStationObs>, usize, usize, usize, usize) {
    let mut asos_by_id: std::collections::HashMap<String, DomainStationObs> =
        std::collections::HashMap::with_capacity(fresh_asos.len() + 32);
    for st in fresh_asos {
        asos_by_id.insert(st.station_id.clone(), st);
    }

    let mut rwis_by_id: std::collections::HashMap<String, DomainStationObs> =
        std::collections::HashMap::with_capacity(fresh_rwis.len() + 16);
    for rw in fresh_rwis {
        rwis_by_id.insert(rw.station_id.clone(), rw);
    }

    let mut carried_forward = 0usize;
    if let Some(prev) = prev_mesh {
        for st in prev {
            let Some(obs_ts) = obs_timestamp_epoch(&st.obs) else {
                continue;
            };
            // Strict <= 60-min freshness guard (never carry forward stale or dead stations)
            if now_ts - obs_ts > 3600 || obs_ts - now_ts > 900 {
                continue;
            }
            if st.kind == StationKind::FaaAsos {
                if !asos_by_id.contains_key(&st.station_id) {
                    asos_by_id.insert(st.station_id.clone(), st.clone());
                    carried_forward += 1;
                }
            } else if st.station_id.starts_with("ARD") && !rwis_by_id.contains_key(&st.station_id) {
                rwis_by_id.insert(st.station_id.clone(), st.clone());
                carried_forward += 1;
            }
        }
    }

    let mut combined: Vec<DomainStationObs> = asos_by_id.into_values().collect();
    let faa_count = combined.len();
    let faa_anchor_snapshot = combined.clone();

    // Compute live measured Arkansas lapse rate from FAA anchors so elevation normalization
    // inside Gate 3 adapts cleanly to both valley inversions and steep afternoon mixing!
    let live_lapse_f_kft = {
        let mut stn_topos = std::collections::HashMap::with_capacity(faa_anchor_snapshot.len());
        for st in &faa_anchor_snapshot {
            if let Some(tp) = crate::services::topo::lookup_point_topo("data", st.lat, st.lon) {
                stn_topos.insert(st.station_id.clone(), tp);
            }
        }
        crate::services::topo::compute_live_topo_regime(&faa_anchor_snapshot, &stn_topos)
            .map(|r| r.lapse_f_per_1000ft)
    };

    // Enforce full 6-gate automated meteorological QC (including solar-angle sun-bake, dewpoint,
    // live lapse-rate elevation normalization, CrowdQC+ m3 temporal persistence & RTMA double-lock!)
    // on EVERY ARDOT RWIS highway probe against the intact FAA anchor mesh.
    let mut rwis_passed = 0usize;
    let mut rwis_rejected = 0usize;
    for rw in rwis_by_id.into_values() {
        let rtma_local_t =
            crate::services::ar_rasters::sample_rtma_point("", rw.lat, rw.lon).map(|(t, _)| t);
        if qc_validate_citizen_obs_with_regime(
            &rw,
            &faa_anchor_snapshot,
            rtma_local_t,
            now_ts,
            live_lapse_f_kft,
            true,
        )
        .is_ok()
        {
            combined.push(rw);
            rwis_passed += 1;
        } else {
            rwis_rejected += 1;
        }
    }

    (combined, faa_count, rwis_passed, rwis_rejected, carried_forward)
}

/// Fetches the live statewide + 50-mile border ASOS/AWOS + ARDOT RWIS rural highway mesh
/// (~165 active stations across AR, MO, TN, MS, LA, TX, OK) from Iowa Environmental Mesonet (IEM),
/// retrying any transient failed state batch once and carrying forward still-fresh (`<= 60 min`)
/// prior stations so an IEM blip can never drop Arkansas FAA anchors or break Gate 3 QC.
pub async fn fetch_domain_station_mesh_with_prev(
    client: &Client,
    prev_mesh: Option<&[DomainStationObs]>,
) -> Result<DomainMeshRefreshResult> {
    rate_limit::check_or_err("iem")?;
    let networks = [
        "AR_ASOS", "AR_RWIS", "MO_ASOS", "TN_ASOS", "MS_ASOS", "LA_ASOS", "TX_ASOS", "OK_ASOS",
    ];
    let now_ts = chrono::Utc::now().timestamp();
    let max_age_secs = 5400; // 90-minute strict freshness QC

    let mut asos_list: Vec<DomainStationObs> = Vec::with_capacity(140);
    let mut rwis_list: Vec<DomainStationObs> = Vec::with_capacity(40);
    let mut seen = std::collections::HashSet::new();
    let mut failed_nets: Vec<&'static str> = Vec::new();

    async fn fetch_one_iem_net(
        http: Client,
        net: &'static str,
        now_ts: i64,
        max_age_secs: i64,
    ) -> (&'static str, Result<Vec<DomainStationObs>>) {
        let url = format!(
            "https://mesonet.agron.iastate.edu/api/1/currents.json?network={}",
            net
        );
        let res = async {
            let raw = http
                .get(&url)
                .timeout(std::time::Duration::from_secs(18))
                .send()
                .await?;
            let val: Value = rate_limit::check_response("iem", raw, 180, 1800)?
                .error_for_status()?
                .json()
                .await?;
            Ok::<Vec<DomainStationObs>, anyhow::Error>(parse_iem_network_mesh(
                &val,
                now_ts,
                max_age_secs,
            ))
        }
        .await;
        (net, res)
    }

    for chunk in networks.chunks(3) {
        let mut set = tokio::task::JoinSet::new();
        for &net in chunk {
            set.spawn(fetch_one_iem_net(client.clone(), net, now_ts, max_age_secs));
        }
        while let Some(joined) = set.join_next().await {
            if let Ok((net, Ok(list))) = joined {
                if list.is_empty() {
                    failed_nets.push(net);
                } else {
                    for st in list {
                        if seen.insert(st.station_id.clone()) {
                            if st.kind == StationKind::FaaAsos {
                                asos_list.push(st);
                            } else {
                                rwis_list.push(st);
                            }
                        }
                    }
                }
            } else if let Ok((net, Err(_))) = joined {
                failed_nets.push(net);
            }
        }
    }

    // One gentle retry for any state network that transiently timed out or returned empty
    let mut still_failed = 0usize;
    if !failed_nets.is_empty() && !rate_limit::is_cooling_down("iem") {
        tokio::time::sleep(std::time::Duration::from_millis(350)).await;
        let mut retry_set = tokio::task::JoinSet::new();
        for net in failed_nets {
            retry_set.spawn(fetch_one_iem_net(client.clone(), net, now_ts, max_age_secs));
        }
        while let Some(joined) = retry_set.join_next().await {
            if let Ok((_, Ok(list))) = joined {
                if list.is_empty() {
                    still_failed += 1;
                } else {
                    for st in list {
                        if seen.insert(st.station_id.clone()) {
                            if st.kind == StationKind::FaaAsos {
                                asos_list.push(st);
                            } else {
                                rwis_list.push(st);
                            }
                        }
                    }
                }
            } else {
                still_failed += 1;
            }
        }
    } else {
        still_failed = failed_nets.len();
    }

    let (combined, faa_count, rwis_passed, rwis_rejected, carried_forward) =
        merge_domain_station_mesh_with_carryover(asos_list, rwis_list, prev_mesh, now_ts);

    if combined.is_empty() {
        anyhow::bail!("No fresh ASOS/AWOS stations returned from IEM domain mesh");
    }
    Ok(DomainMeshRefreshResult {
        stations: combined,
        faa_count,
        rwis_passed,
        rwis_rejected,
        carried_forward,
        failed_networks: still_failed,
    })
}

/// Convenience wrapper without prior-mesh carry-forward.
#[allow(dead_code)]
pub async fn fetch_domain_station_mesh(client: &Client) -> Result<Vec<DomainStationObs>> {
    fetch_domain_station_mesh_with_prev(client, None)
        .await
        .map(|r| r.stations)
}

/// Returns true if a non-airport Arkansas NWS station ID belongs to an empirically verified
/// live weather network (ARDOT RWIS highway sensors `ARD##`, CWOP `[C-G]####`, or verified
/// live Ozark/RAWS mountain stations `AV###`/`TT###`), excluding USGS `*A4` river gauges,
/// `UP*` dewpoint-less sensors, and 404/offline `COOP`/`APRS`/`A####` entries.
pub fn is_verified_ar_weather_station_id(id: &str) -> bool {
    let b = id.as_bytes();
    if id.starts_with("ARD") && b.len() >= 4 && b[3..].iter().all(|c| c.is_ascii_digit()) {
        return true; // Official ARDOT RWIS highway weather stations (32/37 live)
    }
    if b.len() == 5
        && matches!(b[0], b'C' | b'D' | b'E' | b'F' | b'G')
        && b[1..].iter().all(|c| c.is_ascii_digit())
    {
        return true; // Arkansas CWOP citizen weather stations (43/69 live)
    }
    if b.len() == 5
        && (id.starts_with("TT") || id.starts_with("AV"))
        && b[2..].iter().all(|c| c.is_ascii_digit())
    {
        return true; // Verified live Ozark/RAWS mountain weather stations
    }
    false
}

/// Fetches the complete paginated Arkansas non-airport weather station catalog (ARDOT RWIS highway
/// sensors + CWOP + live RAWS mountain stations via official NOAA `api.weather.gov/stations?state=AR&limit=500`),
/// excluding USGS `*A4` river gauges and dead/404 prefixes, cached for 7 days.
pub async fn fetch_ar_citizen_station_catalog(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
) -> Vec<CitizenStationMeta> {
    const CACHE_KEY: &str = "ar_citizen_station_catalog:v2";
    if let Some(cached) = cache.get_fresh::<Vec<CitizenStationMeta>>(CACHE_KEY) {
        return cached;
    }
    if rate_limit::is_cooling_down("nws") {
        return cache
            .get_stale::<Vec<CitizenStationMeta>>(CACHE_KEY)
            .unwrap_or_default();
    }

    let parsed: Option<Vec<CitizenStationMeta>> = async {
        let mut next_url = Some("https://api.weather.gov/stations?state=AR&limit=500".to_string());
        let mut out = Vec::with_capacity(140);
        let mut seen = std::collections::HashSet::new();
        let mut pages = 0usize;

        while let Some(url) = next_url.take() {
            if pages >= 6 {
                break;
            }
            pages += 1;
            let raw = client
                .get(&url)
                .header("User-Agent", user_agent)
                .header("Accept", "application/geo+json")
                .timeout(std::time::Duration::from_secs(12))
                .send()
                .await
                .ok()?;
            let ok = rate_limit::check_response("nws", raw, 300, 3600)
                .ok()?
                .error_for_status()
                .ok()?;
            let val: Value = ok.json().await.ok()?;
            let Some(features) = val.get("features").and_then(|v| v.as_array()) else {
                break;
            };
            if features.is_empty() {
                break;
            }
            for feat in features {
                let coords = feat
                    .pointer("/geometry/coordinates")
                    .and_then(|v| v.as_array());
                let Some(coords) = coords else { continue };
                if coords.len() < 2 {
                    continue;
                }
                let (Some(lon), Some(lat)) = (coords[0].as_f64(), coords[1].as_f64()) else {
                    continue;
                };
                if !(32.8..=36.65).contains(&lat) || !(-94.8..=-89.5).contains(&lon) {
                    continue;
                }
                let Some(id_raw) = feat
                    .pointer("/properties/stationIdentifier")
                    .and_then(|v| v.as_str())
                else {
                    continue;
                };
                let id = id_raw.trim().to_uppercase();
                if !is_verified_ar_weather_station_id(&id) {
                    continue;
                }
                let name = feat
                    .pointer("/properties/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&id)
                    .to_string();
                if seen.insert(id.clone()) {
                    out.push(CitizenStationMeta { id, name, lat, lon });
                }
            }
            next_url = val
                .pointer("/pagination/next")
                .and_then(|v| v.as_str())
                .filter(|s| s.starts_with("https://api.weather.gov/"))
                .map(|s| s.to_string());
        }
        Some(out)
    }
    .await;

    if let Some(list) = parsed {
        if !list.is_empty() {
            cache.set(CACHE_KEY, &list, 604_800); // 7-day static station catalog cache
            return list;
        }
    }
    cache
        .get_stale::<Vec<CitizenStationMeta>>(CACHE_KEY)
        .unwrap_or_default()
}

/// Parses the tail of an official NOAA NCEI USCRN sub-hourly (5-min) fixed-column file
/// (e.g., `CRNS0101-05-YYYY-AR_Batesville_8_WNW.txt`) into a research-grade `DomainStationObs`.
pub fn parse_uscrn_subhourly_tail(
    text: &str,
    station_id: &str,
    now_ts: i64,
    max_age_secs: i64,
) -> Option<DomainStationObs> {
    // Walk lines in reverse to find the freshest valid measurement row
    for line in text.lines().rev() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 17 {
            continue;
        }
        let utc_date = cols[1];
        let utc_time = cols[2];
        if utc_date.len() != 8
            || utc_time.len() != 4
            || !utc_date.bytes().all(|b| b.is_ascii_digit())
            || !utc_time.bytes().all(|b| b.is_ascii_digit())
        {
            continue;
        }
        let iso = format!(
            "{}-{}-{}T{}:{}:00Z",
            &utc_date[0..4],
            &utc_date[4..6],
            &utc_date[6..8],
            &utc_time[0..2],
            &utc_time[2..4]
        );
        let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&iso) else {
            continue;
        };
        let obs_ts = dt.timestamp();
        if now_ts - obs_ts > max_age_secs || obs_ts - now_ts > 900 {
            continue;
        }
        let Ok(lon) = cols[6].parse::<f64>() else { continue };
        let Ok(lat) = cols[7].parse::<f64>() else { continue };
        let Ok(temp_c) = cols[8].parse::<f64>() else { continue };
        if temp_c <= -90.0 || temp_c >= 60.0 {
            continue; // -9999.0 missing sentinel
        }
        let temp_f = temp_c * 9.0 / 5.0 + 32.0;

        let rh_flag = cols[16];
        let humidity_pct = if rh_flag == "0" {
            cols[15]
                .parse::<f64>()
                .ok()
                .filter(|v| (1.0..=100.0).contains(v))
                .map(|v| v.round() as u8)
        } else {
            None
        };
        let dewpoint_f = humidity_pct.map(|rh| compute_dewpoint_f(temp_f, rh as f64).min(temp_f));

        return Some(DomainStationObs {
            station_id: station_id.to_string(),
            lat,
            lon,
            obs: NwsObs {
                temp_f: Some(temp_f),
                dewpoint_f,
                humidity_pct,
                // USCRN wind sensor is at 1.5 m height (not standard 10 m WMO height) -> leave wind to FAA ASOS
                wind_mph: None,
                wind_dir: None,
                description: None,
                observed_at: Some(iso),
                pressure_inhg: None,
                visibility_mi: None,
                freezing_fog: false,
                has_precip_or_obstruction: false,
            },
            kind: StationKind::GovResearch,
        });
    }
    None
}

/// Fetches the live triple-redundant aspirated NOAA NCEI USCRN research station
/// (`AR_Batesville_8_WNW`, Independence County, 35.82°N, -91.78°W) using a <1 KB HTTP Range tail fetch,
/// cached for 10 minutes. Only invoked when a requested location is within 30 miles of Batesville.
pub async fn fetch_uscrn_batesville_obs(
    client: &Client,
    cache: &CacheStore,
) -> Option<DomainStationObs> {
    const CACHE_KEY: &str = "uscrn_obs:AR_Batesville_8_WNW:v1";
    if let Some(cached) = cache.get_fresh::<Option<DomainStationObs>>(CACHE_KEY) {
        return cached;
    }

    let now = Utc::now();
    let year = now.format("%Y").to_string();
    let url = format!(
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/{}/CRNS0101-05-{}-AR_Batesville_8_WNW.txt",
        year, year
    );

    let parsed = async {
        let resp = client
            .get(&url)
            .header("Range", "bytes=-4096")
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
            .ok()?;
        // Require 206 Partial Content so a full 20 MB annual file is never buffered if Range is ignored
        if resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
            return None;
        }
        let body = resp.text().await.ok()?;
        parse_uscrn_subhourly_tail(&body, "USCRN-BVX", now.timestamp(), 5400)
    }
    .await;

    cache.set(CACHE_KEY, &parsed, 600); // 10-min cache (including negative sentinel on error)
    parsed
}

/// Strict 6-gate automated meteorological Quality Control for citizen weather stations (CWOP/PWS),
/// returning `Ok(())` when vetted or `Err(reason)` naming the exact QC gate that rejected the station.
/// In-memory CrowdQC+ (m3/m4) temporal quality state per citizen/RWIS station:
/// detects sudden unphysical step spikes (`|ΔT| > 12°F` within 20 min), frozen/stuck thermistors
/// (identical `T` and `Td` unchanged across `> 6h` of advancing timestamps), and persistent
/// systematic warm/cold bias (`>= 4` consecutive obs cycles with `|T - FAA| >= 4.0°F` of same sign).
#[derive(Debug, Clone)]
struct PwsTemporalState {
    last_obs_ts: i64,
    last_temp_f: f64,
    last_dewp_f: f64,
    stuck_since_ts: i64,
    bias_streak: i8, // positive = warm bias streak, negative = cold bias streak
    clean_recovery_streak: u8,
    quarantine_until_ts: i64,
    last_rejected_obs_ts: i64,
    last_rejected_reason: Option<&'static str>,
}

fn check_and_update_pws_temporal_qc(
    station_id: &str,
    obs_ts: i64,
    temp_f: f64,
    dewp_f: f64,
    temp_diff_vs_faa: f64,
    now_ts: i64,
) -> std::result::Result<(), &'static str> {
    static PWS_STATE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, PwsTemporalState>>,
    > = std::sync::OnceLock::new();
    let lock = PWS_STATE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let Ok(mut map) = lock.lock() else {
        return Ok(());
    };
    if map.len() > 1024 {
        map.retain(|_, st| now_ts - st.last_obs_ts < 86400);
    }

    let entry = map
        .entry(station_id.to_string())
        .or_insert_with(|| PwsTemporalState {
            last_obs_ts: obs_ts,
            last_temp_f: temp_f,
            last_dewp_f: dewp_f,
            stuck_since_ts: obs_ts,
            bias_streak: 0,
            clean_recovery_streak: 0,
            quarantine_until_ts: 0,
            last_rejected_obs_ts: -1,
            last_rejected_reason: None,
        });

    // If we already rejected this exact report timestamp, return the cached rejection immediately
    // (prevents repeat calls seconds later from bypassing spike or stuck-sensor rejections!)
    if obs_ts == entry.last_rejected_obs_ts {
        if let Some(reason) = entry.last_rejected_reason {
            return Err(reason);
        }
    }

    // Once a 3-hour quarantine expires, clear the old bias streak so legal post-quarantine readings
    // in (2.5, 4.0)°F do not trigger an infinite immediate re-quarantine loop!
    if entry.quarantine_until_ts > 0 && entry.quarantine_until_ts <= now_ts {
        entry.quarantine_until_ts = 0;
        entry.clean_recovery_streak = 0;
        entry.bias_streak = 0;
        entry.last_rejected_reason = None;
    }

    if entry.quarantine_until_ts > now_ts {
        // Require 2 advancing non-stuck clean reports (|bias| < 2.2°F) to exit quarantine early
        if obs_ts > entry.last_obs_ts {
            let dtemp = (temp_f - entry.last_temp_f).abs();
            let ddewp = (dewp_f - entry.last_dewp_f).abs();
            let is_stuck = dtemp < 0.05 && ddewp < 0.05 && (obs_ts - entry.stuck_since_ts > 6 * 3600);
            if dtemp >= 0.05 || ddewp >= 0.05 {
                entry.stuck_since_ts = obs_ts;
            }
            entry.last_obs_ts = obs_ts;
            entry.last_temp_f = temp_f;
            entry.last_dewp_f = dewp_f;
            if !is_stuck && temp_diff_vs_faa.abs() < 2.2 {
                entry.clean_recovery_streak = entry.clean_recovery_streak.saturating_add(1);
                if entry.clean_recovery_streak >= 2 {
                    entry.bias_streak = 0;
                    entry.clean_recovery_streak = 0;
                    entry.quarantine_until_ts = 0;
                    entry.last_rejected_reason = None;
                    return Ok(());
                }
            } else {
                entry.clean_recovery_streak = 0;
            }
        }
        entry.last_rejected_obs_ts = obs_ts;
        entry.last_rejected_reason = Some("Gate 3b: Persistent-bias quarantine (CrowdQC+ m3)");
        return Err("Gate 3b: Persistent-bias quarantine (CrowdQC+ m3)");
    }

    if obs_ts > entry.last_obs_ts {
        let dt_secs = obs_ts - entry.last_obs_ts;
        let dtemp = (temp_f - entry.last_temp_f).abs();
        let ddewp = (dewp_f - entry.last_dewp_f).abs();

        // Step-change spike guard: >12°F jump inside 20 minutes is physically implausible for PWS/RWIS.
        // Do NOT overwrite last_temp_f/last_dewp_f with the glitch spike so the legitimate recovery reading passes!
        if dt_secs <= 1200 && dtemp > 12.0 {
            entry.last_rejected_obs_ts = obs_ts;
            entry.last_rejected_reason = Some("Gate 2b: Step-change spike (>12°F/20m)");
            return Err("Gate 2b: Step-change spike (>12°F/20m)");
        }

        // Stuck-sensor persistence guard: identical T & Td for >6 hours across advancing reports
        if dtemp < 0.05 && ddewp < 0.05 {
            if obs_ts - entry.stuck_since_ts > 6 * 3600 {
                entry.last_obs_ts = obs_ts;
                entry.last_rejected_obs_ts = obs_ts;
                entry.last_rejected_reason = Some("Gate 2b: Stuck/frozen sensor (>6h)");
                return Err("Gate 2b: Stuck/frozen sensor (>6h)");
            }
        } else {
            entry.stuck_since_ts = obs_ts;
        }

        // CrowdQC+ m3 rolling persistent-bias counter (>=4 consecutive updates with |bias| >= 4.0°F)
        if temp_diff_vs_faa >= 4.0 {
            entry.bias_streak = (entry.bias_streak.max(0) + 1).min(10);
        } else if temp_diff_vs_faa <= -4.0 {
            entry.bias_streak = (entry.bias_streak.min(0) - 1).max(-10);
        } else if temp_diff_vs_faa.abs() <= 2.5 {
            entry.bias_streak = 0;
        }

        entry.last_obs_ts = obs_ts;
        entry.last_temp_f = temp_f;
        entry.last_dewp_f = dewp_f;
        entry.last_rejected_reason = None;

        if entry.bias_streak.abs() >= 4 {
            entry.quarantine_until_ts = now_ts + 3600 * 3; // 3-hour quarantine
            entry.clean_recovery_streak = 0;
            entry.last_rejected_obs_ts = obs_ts;
            entry.last_rejected_reason = Some("Gate 3b: Persistent-bias quarantine (CrowdQC+ m3)");
            return Err("Gate 3b: Persistent-bias quarantine (CrowdQC+ m3)");
        }
    }
    Ok(())
}

pub fn qc_validate_citizen_obs_reason(
    candidate: &DomainStationObs,
    faa_mesh: &[DomainStationObs],
    model_local_temp_f: Option<f64>,
    now_ts: i64,
) -> std::result::Result<(), &'static str> {
    qc_validate_citizen_obs_with_regime(candidate, faa_mesh, model_local_temp_f, now_ts, None, false)
}

pub fn qc_validate_citizen_obs_with_regime(
    candidate: &DomainStationObs,
    faa_mesh: &[DomainStationObs],
    model_local_temp_f: Option<f64>,
    now_ts: i64,
    live_lapse_f_kft: Option<f64>,
    apply_temporal_qc: bool,
) -> std::result::Result<(), &'static str> {
    // Gate 1: Strict Freshness (<= 60 min old, not > 15 min in future)
    let Some(obs_ts) = obs_timestamp_epoch(&candidate.obs) else {
        return Err("Gate 1: Missing timestamp");
    };
    if now_ts - obs_ts > 3600 || obs_ts - now_ts > 900 {
        return Err("Gate 1: Stale (>60m)");
    }

    // Gate 2: Physical Plausibility & Mandatory Dewpoint Completeness
    let Some(temp_f) = candidate.obs.temp_f else {
        return Err("Gate 2: Missing temp");
    };
    if !(-30.0..=125.0).contains(&temp_f) {
        return Err("Gate 2: Out-of-range temp");
    }
    let Some(dewp_f) = candidate.obs.dewpoint_f else {
        // Immediately rejects bare single-thermistor sensors & broken feeds missing humidity/dewpoint
        return Err("Gate 2: No dewpoint");
    };
    if !(-40.0..=86.0).contains(&dewp_f) || dewp_f > temp_f + 1.5 {
        return Err("Gate 2: Bad dewpoint");
    }
    if let Some(rh) = candidate.obs.humidity_pct {
        if !(5..=100).contains(&rh) {
            return Err("Gate 2: Bad RH");
        }
    }

    // Build 3-station 1/d² official FAA ASOS/AWOS spatial buddy consensus at candidate's (lat, lon)
    let mut faa_ranked: Vec<(f64, &DomainStationObs)> = faa_mesh
        .iter()
        .filter(|s| s.kind == StationKind::FaaAsos && s.obs.temp_f.is_some())
        .map(|s| (haversine_miles(candidate.lat, candidate.lon, s.lat, s.lon), s))
        .filter(|(d, _)| *d <= 65.0)
        .collect();
    faa_ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if faa_ranked.is_empty() {
        return Err("Gate 3: No FAA anchor");
    }

    // MET Norway titanlib / Båserud (2020) Elevation-Normalized, Variance-Scaled Spatial Consistency Test (SCT)
    // + Live measured Arkansas lapse rate (falls back to solar-angle climatology only if no regime available)
    // + Exact NOAA Solar-Angle Heating Gate (replaces hardcoded 9–18h clock & flat 2D buddy checks!).
    let utc_dt = DateTime::<Utc>::from_timestamp(now_ts, 0).unwrap_or_else(Utc::now);
    let solar_elev = solar::solar_elevation_deg_utc(candidate.lat, candidate.lon, utc_dt);
    let is_daytime = solar_elev >= 8.0;
    let effective_lapse_f_kft = live_lapse_f_kft
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(-5.5, 5.5))
        .unwrap_or(if is_daytime { -3.2 } else { -1.2 });
    let cand_elev_ft = crate::services::topo::lookup_point_topo("data", candidate.lat, candidate.lon)
        .map(|p| p.elev_ft);

    let mut wt_t = 0.0;
    let mut sum_t = 0.0;
    let mut wt_d = 0.0;
    let mut sum_d = 0.0;
    let mut norm_buddy_temps: Vec<f64> = Vec::with_capacity(5);
    for (dist, st) in faa_ranked.iter().take(5) {
        let w = 1.0 / dist.max(3.0).powi(2);
        if let Some(t) = st.obs.temp_f {
            // Normalize FAA buddy temperature to candidate's DEM elevation so Ozark summits/hollows aren't falsely flagged
            let t_norm = match (
                cand_elev_ft,
                crate::services::topo::lookup_point_topo("data", st.lat, st.lon).map(|p| p.elev_ft),
            ) {
                (Some(ce), Some(se)) => {
                    let dt_elev = ((ce - se) / 1000.0 * effective_lapse_f_kft).clamp(-5.5, 5.5);
                    t + dt_elev
                }
                _ => t,
            };
            norm_buddy_temps.push(t_norm);
            sum_t += t_norm * w;
            wt_t += w;
        }
        if let Some(d) = st.obs.dewpoint_f {
            sum_d += d * w;
            wt_d += w;
        }
    }
    if wt_t <= 0.0 {
        return Err("Gate 3: No FAA temp");
    }
    let faa_temp = sum_t / wt_t;
    // Estimate local spatial spread (sigma) across nearby FAA buddies for titanlib Z-score scaling
    let buddy_sigma = if norm_buddy_temps.len() >= 2 {
        let mean_b = norm_buddy_temps.iter().sum::<f64>() / norm_buddy_temps.len() as f64;
        let var_b = norm_buddy_temps
            .iter()
            .map(|&v| (v - mean_b).powi(2))
            .sum::<f64>()
            / norm_buddy_temps.len() as f64;
        var_b.sqrt().clamp(1.8, 3.8)
    } else {
        2.2
    };

    let temp_diff = temp_f - faa_temp;
    let sct_z = temp_diff / buddy_sigma;
    // Run temporal spike / stuck-sensor / CrowdQC+ m3 bias tracking BEFORE Gate 3 early returns
    // so grossly biased sensors and >12°F spikes properly increment bias_streak and enter quarantine!
    if apply_temporal_qc {
        check_and_update_pws_temporal_qc(
            &candidate.station_id,
            obs_ts,
            temp_f,
            dewp_f,
            temp_diff,
            now_ts,
        )?;
    }
    if is_daytime {
        // Strict solar-heating sun-bake guard + tightened CrowdQC+/titanlib daytime warm SCT (Z > 2.4)
        if temp_diff > 5.5 || sct_z > 2.4 {
            return Err("Gate 3: Daytime sun-bake/SCT");
        }
        if temp_diff < -6.5 || sct_z < -3.3 {
            return Err("Gate 3: Daytime cold outlier/SCT");
        }
    } else {
        if temp_diff > 8.5 || sct_z > 3.8 {
            return Err("Gate 3: Warm/indoor outlier/SCT");
        }
        if temp_diff < -7.5 || sct_z < -3.6 {
            return Err("Gate 3: Cold outlier/SCT");
        }
    }

    // Gate 4: Dewpoint Spatial Buddy Check (catches indoor/uncalibrated hygrometers)
    if wt_d > 0.0 {
        let faa_dewp = sum_d / wt_d;
        if (dewp_f - faa_dewp).abs() > 9.0 {
            return Err("Gate 4: Dewpoint mismatch");
        }
    }

    // Gate 5: Cross-Model Double-Lock (2.5km NBM / 3km HRRR agreement guard)
    // Reject if citizen sensor disagrees with BOTH FAA consensus (> 5.5°F) AND 2.5km model (> 6.5°F)
    // in the same direction.
    if let Some(m_temp) = model_local_temp_f {
        let m_diff = temp_f - m_temp;
        if (temp_diff > 5.5 && m_diff > 6.5) || (temp_diff < -5.5 && m_diff < -6.5) {
            return Err("Gate 5: Model+FAA double-lock");
        }
    }

    // Gate 6 (Trust weight cap <= 0.55, combined CWOP vote cap <= 45%, and strict FAA-only wind isolation)
    // is enforced inside synthesize_spatial_obs.
    Ok(())
}

/// Strict 6-gate automated meteorological Quality Control for citizen weather stations (CWOP/PWS).
#[allow(dead_code)]
pub fn qc_validate_citizen_obs(
    candidate: &DomainStationObs,
    faa_mesh: &[DomainStationObs],
    model_local_temp_f: Option<f64>,
    now_ts: i64,
) -> bool {
    qc_validate_citizen_obs_reason(candidate, faa_mesh, model_local_temp_f, now_ts).is_ok()
}

/// Parse a local Weather Station Hub `/api/v1/current` JSON payload into a standard `NwsObs`.
/// Rejects observations when the station hub itself reports `data_stopped`, `stale`, or `offline`.
pub fn parse_local_hub_observation(v: &Value) -> Option<NwsObs> {
    if let Some(qc) = v.get("qc") {
        if qc.get("data_stopped").and_then(|b| b.as_bool()).unwrap_or(false) {
            return None;
        }
        if qc.get("stale").and_then(|b| b.as_bool()).unwrap_or(false) {
            return None;
        }
        if qc
            .get("status")
            .and_then(|s| s.as_str())
            .map(|s| s.eq_ignore_ascii_case("offline"))
            .unwrap_or(false)
        {
            return None;
        }
    }

    let temp_f = v
        .get("temperature")
        .and_then(|t| t.get("outdoor"))
        .and_then(|n| n.as_f64())
        .filter(|x| x.is_finite())?;
    let dewpoint_f = v
        .get("temperature")
        .and_then(|t| t.get("dewpoint"))
        .and_then(|n| n.as_f64())
        .filter(|x| x.is_finite());
    let humidity_pct = v
        .get("humidity")
        .and_then(|h| h.get("outdoor_precise").or_else(|| h.get("outdoor")))
        .and_then(|n| n.as_f64())
        .filter(|x| x.is_finite() && (0.0..=100.0).contains(x))
        .map(|x| x.round() as u8);
    let pressure_inhg = v
        .get("pressure")
        .and_then(|p| p.get("current"))
        .and_then(|n| n.as_f64())
        .filter(|x| x.is_finite() && (25.0..=32.5).contains(x));
    let observed_at = v
        .get("observed_at_utc")
        .and_then(|s| s.as_str())
        .map(String::from);

    Some(NwsObs {
        temp_f: Some(temp_f),
        dewpoint_f,
        humidity_pct,
        wind_mph: None,
        wind_dir: None,
        description: None,
        observed_at,
        pressure_inhg,
        visibility_mi: None,
        freezing_fog: false,
        has_precip_or_obstruction: false,
    })
}

/// Fetch an optional env-configured local LAN weather station (when within 18 mi of `(lat, lon)`),
/// cached for 60s in SQLite with a tight 1.5s timeout so a rebooting local host never slows requests.
/// Always tagged `StationKind::CitizenCwop` so it is treated strictly identically to every other
/// citizen weather station under all 6 automated QC gates & Gate 6 FAA vote caps.
async fn fetch_local_station_candidate(
    client: &Client,
    cache: &CacheStore,
    ls: &crate::config::LocalStationConfig,
    lat: f64,
    lon: f64,
) -> Option<DomainStationObs> {
    if haversine_miles(lat, lon, ls.lat, ls.lon) > 18.0 {
        return None;
    }
    let key = format!("local_station_obs:v1:{}", ls.id);
    if let Some(cached) = cache.get_fresh::<Option<NwsObs>>(&key) {
        return cached.map(|obs| DomainStationObs {
            station_id: ls.id.clone(),
            lat: ls.lat,
            lon: ls.lon,
            obs,
            kind: StationKind::CitizenCwop,
        });
    }

    let fetched = match client
        .get(&ls.url)
        .timeout(std::time::Duration::from_millis(1500))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => resp
            .json::<Value>()
            .await
            .ok()
            .and_then(|v| parse_local_hub_observation(&v)),
        _ => None,
    };

    if let Some(obs) = fetched {
        cache.set(&key, &Some(obs.clone()), 60); // 60s fresh LAN cache
        Some(DomainStationObs {
            station_id: ls.id.clone(),
            lat: ls.lat,
            lon: ls.lon,
            obs,
            kind: StationKind::CitizenCwop,
        })
    } else {
        cache.set(&key, &None::<NwsObs>, 60); // 60s negative cache if local host is rebooting
        None
    }
}

/// On-demand fetcher for up to 3 closest non-airport Arkansas CWOP stations within 18 miles of `(lat, lon)`.
/// Also includes an optional env-configured local LAN station if within 18 miles, treated strictly identically
/// under all 6 `qc_validate_citizen_obs` gates & Gate 6 trust/vote caps.
pub async fn fetch_nearby_qc_citizen_obs(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    lat: f64,
    lon: f64,
    faa_mesh: &[DomainStationObs],
    model_local_temp_f: Option<f64>,
    local_station: Option<&crate::config::LocalStationConfig>,
) -> Vec<DomainStationObs> {
    // Only bother querying citizen stations inside Arkansas + immediate border
    if !(32.8..=36.65).contains(&lat) || !(-94.8..=-89.5).contains(&lon) {
        return Vec::new();
    }
    let (catalog, local_cand) = tokio::join!(
        fetch_ar_citizen_station_catalog(client, cache, user_agent),
        async {
            match local_station {
                Some(ls) => fetch_local_station_candidate(client, cache, ls, lat, lon).await,
                None => None,
            }
        }
    );

    // Filter out ARDOT `ARD*` highway stations here — `fetch_domain_station_mesh` already fetches ALL 37
    // ARDOT RWIS sensors in 1 batch IEM call every 5 min, so re-querying them via api.weather.gov wastes 1-4 slots!
    let mut nearby: Vec<(f64, &CitizenStationMeta)> = catalog
        .iter()
        .filter(|s| !s.id.starts_with("ARD"))
        .map(|s| (haversine_miles(lat, lon, s.lat, s.lon), s))
        .filter(|(d, _)| *d <= 18.0)
        .collect();
    nearby.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    nearby.truncate(4);
    if nearby.is_empty() && local_cand.is_none() {
        return Vec::new();
    }

    let now_ts = Utc::now().timestamp();
    let mut set = tokio::task::JoinSet::new();
    let mut candidates: Vec<DomainStationObs> = Vec::with_capacity(5);
    if let Some(lc) = local_cand {
        candidates.push(lc);
    }

    let kind_for_id = |_id: &str| {
        // ARDOT RWIS highway sensors (`ARD##`) sit beside interstate asphalt (radiative heat bias)
        // and must stay inside the capped non-official pool rather than sharing aspirated USCRN trust.
        StationKind::CitizenCwop
    };

    for (_, meta) in nearby {
        let key = format!("cwop_obs:v1:{}", meta.id);
        if let Some(cached_opt) = cache.get_fresh::<Option<NwsObs>>(&key) {
            if let Some(obs) = cached_opt {
                candidates.push(DomainStationObs {
                    station_id: meta.id.clone(),
                    lat: meta.lat,
                    lon: meta.lon,
                    obs,
                    kind: kind_for_id(&meta.id),
                });
            }
            continue;
        }
        if rate_limit::is_cooling_down("nws") {
            continue;
        }
        let http = client.clone();
        let ua = user_agent.to_string();
        let meta_owned = meta.clone();
        set.spawn(async move {
            let res = fetch_nws_station_recent_valid_obs(&http, &ua, &meta_owned.id, 5).await;
            (meta_owned, key, res.ok())
        });
    }

    while let Some(joined) = set.join_next().await {
        if let Ok((meta, key, obs_opt)) = joined {
            let valid_raw = obs_opt.filter(|o| o.temp_f.is_some());
            if let Some(ref obs) = valid_raw {
                cache.set(&key, &Some(obs.clone()), 600); // 10-min fresh cache
                let k = kind_for_id(&meta.id);
                candidates.push(DomainStationObs {
                    station_id: meta.id,
                    lat: meta.lat,
                    lon: meta.lon,
                    obs: obs.clone(),
                    kind: k,
                });
            } else {
                // Negative cache for 15 minutes so dead/offline stations aren't repeatedly queried
                cache.set(&key, &None::<NwsObs>, 900);
            }
        }
    }

    // Apply all 6 automated meteorological QC gates and log lightweight audit entries for local monitor
    // Deduplicate SQLite audit writes in memory (10-min TTL per station, or immediately if pass/fail flips)
    // so cached /api/home traffic never hammers the SQLite write mutex.
    static CWOP_AUDIT_WRITES: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, (i64, bool)>>> =
        std::sync::OnceLock::new();
    let audit_tracker = CWOP_AUDIT_WRITES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));

    // Compute live statewide lapse rate from FAA anchors for dynamic elevation-normalized Gate 3 QC
    let live_lapse_f_kft = {
        let mut stn_topos = std::collections::HashMap::with_capacity(faa_mesh.len());
        for st in faa_mesh {
            if st.kind == StationKind::FaaAsos {
                if let Some(tp) = crate::services::topo::lookup_point_topo("data", st.lat, st.lon) {
                    stn_topos.insert(st.station_id.clone(), tp);
                }
            }
        }
        crate::services::topo::compute_live_topo_regime(faa_mesh, &stn_topos)
            .map(|r| r.lapse_f_per_1000ft)
    };

    let mut vetted: Vec<DomainStationObs> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let qc_res = qc_validate_citizen_obs_with_regime(
            &cand,
            faa_mesh,
            model_local_temp_f,
            now_ts,
            live_lapse_f_kft,
            true,
        );
        let passed = qc_res.is_ok();
        let should_write_audit = audit_tracker
            .lock()
            .ok()
            .map(|mut map| {
                if map.len() > 512 {
                    map.retain(|_, (ts, _)| now_ts - *ts < 900);
                }
                match map.get(&cand.station_id) {
                    Some(&(last_ts, last_passed)) if now_ts - last_ts < 600 && last_passed == passed => false,
                    _ => {
                        map.insert(cand.station_id.clone(), (now_ts, passed));
                        true
                    }
                }
            })
            .unwrap_or(false);
        if should_write_audit {
            let audit_key = format!("cwop_qc_audit:v1:{}", cand.station_id);
            let audit_payload = serde_json::json!({
                "station_id": cand.station_id,
                "temp_f": cand.obs.temp_f.map(|t| (t * 10.0).round() / 10.0),
                "dewpoint_f": cand.obs.dewpoint_f.map(|d| (d * 10.0).round() / 10.0),
                "passed": passed,
                "reason": qc_res.err().unwrap_or("Passed all 6 gates"),
                "checked_at": now_ts,
            });
            cache.set(&audit_key, &audit_payload, 1800); // 30-min audit window
        }
        if passed {
            vetted.push(cand);
        }
    }
    vetted.sort_by(|a, b| {
        let da = haversine_miles(lat, lon, a.lat, a.lon);
        let db = haversine_miles(lat, lon, b.lat, b.lon);
        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
    });
    vetted
}

/// Synthesizes the most accurate live current observation for any `(lat, lon)` in Arkansas or the 50-mile buffer:
/// - Within 4 miles of a fresh official FAA ASOS/AWOS station: anchors directly to that airport
///   (with a single-airport outlier guard if it disagrees > 7.0°F from BOTH FAA peers AND the 2.5km model).
/// - Between 4 and 15 miles (suburban / small-town gap zones like Beebe, Cabot, Conway): smoothly blends
///   up to 3 nearest FAA stations + up to 2 NOAA USCRN / QC-passed CWOP stations + 0%→20% 2.5km terrain model
///   so a single cold airport runway hollow cannot pull an entire town 6–9°F off reality.
/// - Beyond 15 miles (rural highlands & deltas): full multi-station IDW blend + 20%→45% 2.5km terrain model.
/// - Gate 6 safety: official FAA + USCRN stations ALWAYS hold >= 55% of the station vote (combined CWOP capped <= 45%),
///   and wind speed / sky description are derived strictly from official FAA ASOS/AWOS stations (never backyard anemometers)
///   with FAA 3-knot calm-sensor stall recovery intact.
/// Optional live topographic elevation + cold-air drainage context passed into spatial interpolation.
pub struct TopoBlendContext<'a> {
    pub target_topo: &'a crate::services::topo::TopoProfile,
    pub station_topos: &'a std::collections::HashMap<String, crate::services::topo::TopoProfile>,
    pub regime: &'a crate::services::topo::LiveTopoRegime,
}

#[allow(dead_code)]
pub fn synthesize_spatial_obs(
    lat: f64,
    lon: f64,
    mesh: &[DomainStationObs],
    primary_station_id: Option<&str>,
    primary_nws_obs: Option<&NwsObs>,
    model_local_temp_f: Option<f64>,
    model_local_wind_mph: Option<f64>,
) -> Option<(NwsObs, String)> {
    synthesize_spatial_obs_with_topo(
        lat,
        lon,
        mesh,
        primary_station_id,
        primary_nws_obs,
        model_local_temp_f,
        model_local_wind_mph,
        None,
    )
}

pub fn synthesize_spatial_obs_with_topo(
    lat: f64,
    lon: f64,
    mesh: &[DomainStationObs],
    primary_station_id: Option<&str>,
    primary_nws_obs: Option<&NwsObs>,
    model_local_temp_f: Option<f64>,
    model_local_wind_mph: Option<f64>,
    topo_ctx: Option<&TopoBlendContext<'_>>,
) -> Option<(NwsObs, String)> {
    let mut ranked: Vec<(f64, DomainStationObs)> = mesh
        .iter()
        .filter(|s| s.obs.temp_f.is_some())
        .map(|s| {
            let mut st = s.clone();
            if st.kind == StationKind::FaaAsos {
                if let (Some(pid), Some(pobs)) = (primary_station_id, primary_nws_obs) {
                    if st.station_id.eq_ignore_ascii_case(pid) && pobs.temp_f.is_some() {
                        let p_ts = obs_timestamp_epoch(pobs).unwrap_or(0);
                        let m_ts = obs_timestamp_epoch(&st.obs).unwrap_or(0);
                        if p_ts >= m_ts {
                            st.obs = pobs.clone();
                        }
                    }
                }
            }
            let d = haversine_miles(lat, lon, st.lat, st.lon);
            (d, st)
        })
        .filter(|(d, _)| *d <= 75.0)
        .collect();

    ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if ranked.is_empty() {
        return None;
    }

    let faa_ranked: Vec<&(f64, DomainStationObs)> = ranked
        .iter()
        .filter(|(_, s)| s.kind == StationKind::FaaAsos)
        .collect();
    let nearest_faa = faa_ranked.first().copied();
    let d_faa = nearest_faa.map(|(d, _)| *d).unwrap_or(f64::INFINITY);
    let fallback_nearest = &ranked[0].1;

    // Helper: recover realistic local wind strictly from official FAA ASOS/AWOS peers when an airport hits its
    // 3-knot calm cutoff while BOTH surrounding FAA stations AND the local 2.5km/3km model independently confirm wind.
    let recover_calm_stall_wind = |obs: &mut NwsObs, exclude_station: Option<&str>| {
        let cur_w = obs.wind_mph.unwrap_or(0.0);
        if cur_w >= 2.5 {
            return;
        }
        let Some(m_wind) = model_local_wind_mph.filter(|w| *w >= 3.0) else {
            return;
        };
        let mut w_sum = 0.0;
        let mut wind_sum = 0.0;
        let mut best_dir: Option<String> = None;
        for (dist, st) in faa_ranked.iter().filter(|(d, _)| *d <= 55.0) {
            if let Some(ex) = exclude_station {
                if st.station_id.eq_ignore_ascii_case(ex) {
                    continue;
                }
            }
            if let Some(sw) = st.obs.wind_mph {
                let wt = 1.0 / dist.max(5.0).powi(2);
                wind_sum += sw * wt;
                w_sum += wt;
                if best_dir.is_none() && sw >= 3.0 {
                    best_dir = st.obs.wind_dir.clone();
                }
            }
        }
        if w_sum <= 0.0 {
            return;
        }
        let peer_wind = wind_sum / w_sum;
        if peer_wind >= 3.0 {
            let recovered = (peer_wind.min(m_wind) * 0.85).max(3.0);
            obs.wind_mph = Some((recovered * 10.0).round() / 10.0);
            if obs.wind_dir.is_none() {
                obs.wind_dir = best_dir;
            }
        }
    };

    // Case 1: Within 4.0 miles of a fresh official FAA ASOS/AWOS station -> direct airport ground-truth anchor
    // (guarded against a broken single-airport thermistor outlier differing > 7.0°F from BOTH FAA peers & model).
    let mut excluded_outlier_id: Option<&str> = None;
    if let Some((_, faa0)) = nearest_faa {
        if d_faa <= 4.0 {
            let mut single_airport_outlier = false;
            if let (Some(t0), Some(m_temp)) = (faa0.obs.temp_f, model_local_temp_f) {
                let faa0_elev = crate::services::topo::lookup_point_topo("data", faa0.lat, faa0.lon)
                    .map(|p| p.elev_ft);
                let utc_now = Utc::now();
                let is_day_faa = solar::solar_elevation_deg_utc(faa0.lat, faa0.lon, utc_now) >= 8.0;
                let faa_lapse = if is_day_faa { -3.2 } else { -1.2 };
                let mut pw = 0.0;
                let mut pt = 0.0;
                for (pd, pst) in faa_ranked.iter().skip(1).filter(|(d, _)| *d <= 45.0).take(3) {
                    if let Some(t) = pst.obs.temp_f {
                        // Elevation-normalize peer airport temperature before comparing against mountain/valley FAA stations
                        let t_adj = match (
                            faa0_elev,
                            crate::services::topo::lookup_point_topo("data", pst.lat, pst.lon).map(|p| p.elev_ft),
                        ) {
                            (Some(e0), Some(ep)) => t + ((e0 - ep) / 1000.0 * faa_lapse).clamp(-5.0, 5.0),
                            _ => t,
                        };
                        let w = 1.0 / pd.max(5.0).powi(2);
                        pt += t_adj * w;
                        pw += w;
                    }
                }
                if pw > 0.0 {
                    let peer_avg = pt / pw;
                    let diff_peer = t0 - peer_avg;
                    let diff_model = t0 - m_temp;
                    if (diff_peer > 7.0 && diff_model > 7.0) || (diff_peer < -7.0 && diff_model < -7.0)
                    {
                        single_airport_outlier = true;
                        excluded_outlier_id = Some(faa0.station_id.as_str());
                    }
                }
            }
            if !single_airport_outlier {
                let mut out_obs = faa0.obs.clone();
                recover_calm_stall_wind(&mut out_obs, Some(&faa0.station_id));
                let mut lbl = faa0.station_id.clone();
                // Even within 4 mi of an airport, adjust if the target sits >= 120 ft higher/lower (ridge overlooking valley runway)
                if let (Some(tctx), Some(raw_t)) = (topo_ctx, out_obs.temp_f) {
                    if let Some(st_topo) = tctx.station_topos.get(&faa0.station_id) {
                        if (tctx.target_topo.elev_ft - st_topo.elev_ft).abs() >= 120.0 {
                            let adj_t = crate::services::topo::adjust_station_temp_for_topo(
                                raw_t,
                                faa0.obs.wind_mph,
                                st_topo,
                                tctx.target_topo,
                                out_obs.wind_mph.or(model_local_wind_mph),
                                tctx.regime,
                            );
                            if (adj_t - raw_t).abs() >= 0.5 {
                                out_obs.temp_f = Some(adj_t);
                                if let Some(dp) = out_obs.dewpoint_f {
                                    let clamped_dp = dp.min(adj_t);
                                    out_obs.dewpoint_f = Some(clamped_dp);
                                    let new_rh = crate::services::ml_mos::magnus_rh_pct(adj_t, clamped_dp)
                                        .round()
                                        .clamp(1.0, 100.0) as u8;
                                    out_obs.humidity_pct = Some(new_rh);
                                }
                                lbl = format!("{} + Topo", lbl);
                            }
                        }
                    }
                }
                return Some((out_obs, lbl));
            }
        }
    }

    // Case 2: Graduated Spatial Blending (> 4 mi from airport, or single-airport outlier fallback)
    // Combine up to 3 FAA ASOS/AWOS + up to 2 NOAA USCRN (<= 25 mi) + up to 2 QC-passed CWOP (<= 15 mi).
    let max_faa_dist = if d_faa.is_finite() {
        (d_faa * 2.2 + 18.0).max(35.0)
    } else {
        75.0
    };
    let faa_peers: Vec<&(f64, DomainStationObs)> = faa_ranked
        .iter()
        .copied()
        .filter(|(d, s)| *d <= max_faa_dist && Some(s.station_id.as_str()) != excluded_outlier_id)
        .take(3)
        .collect();
    let gov_peers: Vec<&(f64, DomainStationObs)> = ranked
        .iter()
        .filter(|(d, s)| s.kind == StationKind::GovResearch && *d <= 25.0)
        .take(2)
        .collect();
    let cwop_peers: Vec<&(f64, DomainStationObs)> = ranked
        .iter()
        .filter(|(d, s)| s.kind == StationKind::CitizenCwop && *d <= 18.0)
        .take(2)
        .collect();

    // Softened IDW weights: trust / (dist² + 9.0) so a single nearby backyard or roadside sensor cannot overwhelm FAA peers.
    let base_weight = |dist: f64, kind: StationKind, station_id: &str| -> f64 {
        let trust = match kind {
            StationKind::FaaAsos => 1.0,
            StationKind::GovResearch => 0.90,
            StationKind::CitizenCwop if station_id.starts_with("ARD") => 0.35,
            StationKind::CitizenCwop => 0.55,
        };
        trust / (dist * dist + 9.0)
    };

    let faa_gov_w_sum: f64 = faa_peers
        .iter()
        .chain(gov_peers.iter())
        .map(|(d, s)| base_weight(*d, s.kind, &s.station_id))
        .sum();
    let cwop_w_sum: f64 = cwop_peers
        .iter()
        .map(|(d, s)| base_weight(*d, s.kind, &s.station_id))
        .sum();

    // Gate 6b: Official FAA + GovResearch stations ALWAYS hold at least 55% of the station vote
    // (total citizen CWOP contribution is hard-capped at <= 45% of station weights).
    let cwop_scale = if cwop_w_sum > 0.0 && faa_gov_w_sum > 0.0 {
        ((0.45 / 0.55) * faa_gov_w_sum / cwop_w_sum).min(1.0)
    } else {
        1.0
    };

    // Estimate target FAA wind first so topographic cold-pool damping knows if air is calm vs mixed
    let est_target_wind: Option<f64> = if d_faa <= 15.0 {
        nearest_faa
            .and_then(|(_, s)| s.obs.wind_mph)
            .or(model_local_wind_mph)
    } else {
        model_local_wind_mph.or_else(|| nearest_faa.and_then(|(_, s)| s.obs.wind_mph))
    };

    let mut w_temp = 0.0;
    let mut t_sum = 0.0;
    let mut t_raw_sum = 0.0;
    let mut w_dew = 0.0;
    let mut d_sum = 0.0;
    let mut w_rh = 0.0;
    let mut rh_sum = 0.0;
    let mut newest_ts: i64 = 0;
    let mut newest_iso: Option<String> = None;

    for (dist, st) in faa_peers
        .iter()
        .chain(gov_peers.iter())
        .chain(cwop_peers.iter())
    {
        let mut w = base_weight(*dist, st.kind, &st.station_id);
        if st.kind == StationKind::CitizenCwop {
            w *= cwop_scale;
        }
        if let Some(raw_t) = st.obs.temp_f {
            let eff_t = if let Some(tctx) = topo_ctx {
                if let Some(st_topo) = tctx.station_topos.get(&st.station_id) {
                    crate::services::topo::adjust_station_temp_for_topo(
                        raw_t,
                        st.obs.wind_mph,
                        st_topo,
                        tctx.target_topo,
                        est_target_wind,
                        tctx.regime,
                    )
                } else {
                    raw_t
                }
            } else {
                raw_t
            };
            t_sum += eff_t * w;
            t_raw_sum += raw_t * w;
            w_temp += w;
        }
        if let Some(dw) = st.obs.dewpoint_f {
            d_sum += dw * w;
            w_dew += w;
        }
        if let Some(rh) = st.obs.humidity_pct {
            rh_sum += (rh as f64) * w;
            w_rh += w;
        }
        if let Some(ts) = obs_timestamp_epoch(&st.obs) {
            if ts >= newest_ts {
                newest_ts = ts;
                newest_iso = st.obs.observed_at.clone();
            }
        }
    }

    // Wind & sky description strictly from official FAA ASOS/AWOS stations (never backyard anemometers!)
    let mut w_wind = 0.0;
    let mut wind_sum = 0.0;
    let mut best_wind_dir: Option<String> = None;
    let mut best_desc: Option<String> = None;
    if d_faa <= 15.0 {
        if let Some((_, faa0)) = nearest_faa {
            if let Some(wm) = faa0.obs.wind_mph {
                wind_sum = wm;
                w_wind = 1.0;
            }
            best_wind_dir = faa0.obs.wind_dir.clone();
            best_desc = faa0.obs.description.clone();
        }
    } else {
        for (dist, st) in &faa_peers {
            let w = 1.0 / dist.max(1.0).powi(2);
            if let Some(wm) = st.obs.wind_mph {
                wind_sum += wm * w;
                w_wind += w;
                if best_wind_dir.is_none() && wm >= 2.0 {
                    best_wind_dir = st.obs.wind_dir.clone();
                }
            }
            if best_desc.is_none() {
                best_desc = st.obs.description.clone();
            }
        }
    }

    if w_temp <= 0.0 {
        let mut out_obs = nearest_faa.map(|(_, s)| s.obs.clone()).unwrap_or_else(|| fallback_nearest.obs.clone());
        let st_id = nearest_faa
            .map(|(_, s)| s.station_id.clone())
            .unwrap_or_else(|| fallback_nearest.station_id.clone());
        recover_calm_stall_wind(&mut out_obs, Some(&st_id));
        return Some((out_obs, st_id));
    }

    let mut idw_temp = t_sum / w_temp;
    let mut kriging_dew_opt: Option<f64> = None;

    // Phase 2: Arkansas Neural-Kernel 3D Anisotropic Terrain Kriging (PyTorch -> <25µs Pure Rust)
    // Automatically declusters nearby FAA airports, adapts covariance to live wind/inversion/spacing,
    // and sharpens unseen Arkansas rural town temperatures & dewpoints while keeping <=45% CWOP cap intact.
    if let Some(tctx) = topo_ctx {
        if crate::services::microclimate::is_active() && faa_ranked.len() >= 3 {
            let mut kr_nbs = Vec::with_capacity(6);
            let mut faa_w_sum = 0.0;
            let mut faa_t_sum = 0.0;
            for (dist, st) in faa_ranked
                .iter()
                .filter(|(_, s)| Some(s.station_id.as_str()) != excluded_outlier_id)
                .take(6)
            {
                if let (Some(raw_t), Some(st_topo)) = (st.obs.temp_f, tctx.station_topos.get(&st.station_id)) {
                    let eff_t = crate::services::topo::adjust_station_temp_for_topo(
                        raw_t,
                        st.obs.wind_mph,
                        st_topo,
                        tctx.target_topo,
                        est_target_wind,
                        tctx.regime,
                    );
                    let wt = 1.0 / (dist * dist + 9.0);
                    faa_t_sum += eff_t * wt;
                    faa_w_sum += wt;
                    kr_nbs.push(crate::services::microclimate::KrigingNeighbor {
                        lat: st.lat,
                        lon: st.lon,
                        dist_mi: *dist,
                        temp_f: raw_t,
                        dew_f: st.obs.dewpoint_f,
                        wind_mph: st.obs.wind_mph,
                        wind_dir_deg: lookup_station_wind_deg(&st.station_id).or_else(|| {
                            crate::services::microclimate::parse_wind_dir_deg(st.obs.wind_dir.as_deref())
                        }),
                        topo: st_topo,
                    });
                }
            }
            if kr_nbs.len() >= 3 && faa_w_sum > 0.0 {
                let faa_idw_topo = faa_t_sum / faa_w_sum;
                let now_utc = chrono::Utc::now();
                let ct_off = crate::services::solar::us_central_offset_hours_utc(now_utc) as i64;
                let now_ct = now_utc + chrono::Duration::hours(ct_off);
                let local_hr = chrono::Timelike::hour(&now_ct);
                let doy = chrono::Datelike::ordinal(&now_ct);
                if let Some(pred) = crate::services::microclimate::predict_microclimate(
                    lat,
                    lon,
                    tctx.target_topo,
                    tctx.regime,
                    &kr_nbs,
                    faa_idw_topo,
                    local_hr,
                    doy,
                ) {
                    if let Some(kr_t) = pred.temp_f {
                        if gov_peers.is_empty() && cwop_peers.is_empty() {
                            idw_temp = kr_t;
                        } else {
                            // Keep exact FAA vs GovResearch/QC-CWOP weighting while upgrading the FAA spatial field
                            let faa_share = (faa_gov_w_sum / (faa_gov_w_sum + cwop_w_sum * cwop_scale).max(1e-6)).clamp(0.55, 1.0);
                            idw_temp = idw_temp + (kr_t - faa_idw_topo) * faa_share;
                        }
                    }
                    kriging_dew_opt = pred.dewpoint_f;
                }
            }
        }
    }

    let topo_shift_abs = (idw_temp - (t_raw_sum / w_temp)).abs();

    // Smooth graduated terrain model weight:
    // 0% at 4 mi -> 20% at 15 mi -> 45% at 50+ mi (always clamped ±8°F around ground-truth station blend).
    // NOAA EMC/GSL complex-terrain guard: damp 2.5 km RTMA warm-hollow bias by 50% on calm inversion nights in hollows!
    let mut model_w = if !d_faa.is_finite() {
        0.35
    } else if d_faa <= 15.0 {
        ((d_faa - 4.0) / 11.0).clamp(0.0, 1.0) * 0.20
    } else {
        0.20 + ((d_faa - 15.0) / 35.0).clamp(0.0, 1.0) * 0.25
    };
    if let Some(ref tctx) = topo_ctx {
        let est_wind = if w_wind > 0.0 { wind_sum / w_wind } else { 3.0 };
        if tctx.regime.inversion_contrast_f >= 2.0
            && tctx.target_topo.cold_drainage_index <= -0.30
            && est_wind <= 4.0
        {
            model_w *= 0.50;
        }
    }
    let final_temp = if let Some(m_temp) = model_local_temp_f {
        let clamped_model = m_temp.clamp(idw_temp - 8.0, idw_temp + 8.0);
        idw_temp * (1.0 - model_w) + clamped_model * model_w
    } else {
        idw_temp
    };

    let final_dew = if let Some(kr_d) = kriging_dew_opt {
        if w_dew > 0.0 && (!gov_peers.is_empty() || !cwop_peers.is_empty()) {
            Some((0.70 * kr_d + 0.30 * (d_sum / w_dew)).min(final_temp))
        } else {
            Some(kr_d.min(final_temp))
        }
    } else if w_dew > 0.0 {
        Some((d_sum / w_dew).min(final_temp))
    } else {
        None
    };
    let final_rh = if let Some(dw) = final_dew {
        Some(crate::services::ml_mos::magnus_rh_pct(final_temp, dw).round().clamp(1.0, 100.0) as u8)
    } else if w_rh > 0.0 {
        Some((rh_sum / w_rh).round().clamp(1.0, 100.0) as u8)
    } else {
        nearest_faa.and_then(|(_, s)| s.obs.humidity_pct).or(fallback_nearest.obs.humidity_pct)
    };
    let final_dew = final_dew.or_else(|| {
        final_rh.map(|rh| compute_dewpoint_f(final_temp, rh as f64).min(final_temp))
    });
    let final_wind = if w_wind > 0.0 {
        Some(wind_sum / w_wind)
    } else {
        nearest_faa.and_then(|(_, s)| s.obs.wind_mph)
    };

    // Build crisp, transparent source label for the Home hero card
    let mut parts: Vec<String> = Vec::new();
    if !faa_peers.is_empty() {
        let faa_take = if gov_peers.is_empty() && cwop_peers.is_empty() {
            3
        } else {
            2
        };
        let faa_str = faa_peers
            .iter()
            .take(faa_take)
            .map(|(_, s)| s.station_id.as_str())
            .collect::<Vec<_>>()
            .join("+");
        parts.push(faa_str);
    }
    if !gov_peers.is_empty() {
        let gov_str = gov_peers
            .iter()
            .map(|(_, s)| s.station_id.as_str())
            .collect::<Vec<_>>()
            .join("/");
        parts.push(gov_str);
    }
    if !cwop_peers.is_empty() {
        let cwop_str = cwop_peers
            .iter()
            .map(|(_, s)| s.station_id.as_str())
            .collect::<Vec<_>>()
            .join("/");
        parts.push(format!("{} (QC)", cwop_str));
    }
    if model_local_temp_f.is_some() && model_w >= 0.12 {
        parts.push("2.5km".to_string());
    }
    if topo_ctx.is_some() && topo_shift_abs >= 0.5 {
        parts.push("Topo".to_string());
    }
    let label = if parts.is_empty() {
        fallback_nearest.station_id.clone()
    } else {
        parts.join(" + ")
    };

    // Interpolate official FAA ASOS barometric altimeter readings (never let uncalibrated CWOP barometers corrupt pressure)
    let mut p_sum = 0.0_f64;
    let mut w_pres = 0.0_f64;
    for (dist, st) in faa_ranked.iter().take(4) {
        if let Some(p) = st.obs.pressure_inhg.filter(|v| (27.5..=31.5).contains(v)) {
            let wt = 1.0 / (dist * dist + 9.0);
            p_sum += p * wt;
            w_pres += wt;
        }
    }
    let final_pressure = if w_pres > 0.0 {
        Some(((p_sum / w_pres) * 100.0).round() / 100.0)
    } else {
        nearest_faa.and_then(|(_, s)| s.obs.pressure_inhg)
    };

    let closest_faa_vis_entry = faa_ranked
        .iter()
        .find(|(dist, s)| *dist <= 25.0 && s.obs.visibility_mi.is_some());
    let local_clear_airport = closest_faa_vis_entry
        .map(|(dist, s)| *dist <= 10.0 && !s.obs.freezing_fog && s.obs.visibility_mi.unwrap_or(0.0) >= 5.0)
        .unwrap_or(false);
    let fzfg_faa_entry = if local_clear_airport {
        None
    } else {
        faa_ranked
            .iter()
            .find(|(dist, s)| *dist <= 20.0 && s.obs.freezing_fog)
    };
    let nearest_faa_fzfg = fzfg_faa_entry.is_some() && final_temp <= 33.5;
    let nearest_faa_vis = if nearest_faa_fzfg {
        fzfg_faa_entry
            .and_then(|(_, s)| s.obs.visibility_mi)
            .or_else(|| closest_faa_vis_entry.and_then(|(_, s)| s.obs.visibility_mi))
    } else {
        closest_faa_vis_entry.and_then(|(_, s)| s.obs.visibility_mi)
    };
    let nearest_faa_obstr = closest_faa_vis_entry
        .map(|(_, s)| s.obs.has_precip_or_obstruction)
        .unwrap_or(false);

    let raw_synth_desc = best_desc.or_else(|| nearest_faa.and_then(|(_, s)| s.obs.description.clone()));
    let final_desc = if nearest_faa_fzfg {
        Some("Freezing Fog".to_string())
    } else if raw_synth_desc
        .as_deref()
        .map(|d| d.eq_ignore_ascii_case("Freezing Fog"))
        .unwrap_or(false)
    {
        // Never leak "Freezing Fog" from a colder valley airport onto a warmer hilltop/urban town!
        if nearest_faa_vis.map(|v| v <= 1.0).unwrap_or(false) {
            Some("Fog".to_string())
        } else {
            None
        }
    } else {
        raw_synth_desc
    };

    let mut out_obs = NwsObs {
        temp_f: Some(final_temp),
        dewpoint_f: final_dew,
        humidity_pct: final_rh,
        wind_mph: final_wind,
        wind_dir: best_wind_dir.or_else(|| nearest_faa.and_then(|(_, s)| s.obs.wind_dir.clone())),
        description: final_desc,
        observed_at: newest_iso
            .or_else(|| nearest_faa.and_then(|(_, s)| s.obs.observed_at.clone()))
            .or_else(|| fallback_nearest.obs.observed_at.clone()),
        pressure_inhg: final_pressure,
        visibility_mi: nearest_faa_vis,
        freezing_fog: nearest_faa_fzfg,
        has_precip_or_obstruction: nearest_faa_obstr,
    };
    let exclude_wind_st = if d_faa <= 15.0 {
        nearest_faa.map(|(_, s)| s.station_id.as_str())
    } else {
        None
    };
    recover_calm_stall_wind(&mut out_obs, exclude_wind_st);
    Some((out_obs, label))
}

pub async fn fetch_latest_afd(client: &Client, user_agent: &str, wfo: &str) -> Result<String> {
    rate_limit::check_or_err("nws")?;
    let list_url = format!(
        "https://api.weather.gov/products/types/AFD/locations/{}",
        wfo
    );
    let raw_list = client
        .get(&list_url)
        .header("User-Agent", user_agent)
        .header("Accept", "application/ld+json")
        .send()
        .await?;
    let list: Value = rate_limit::check_response("nws", raw_list, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let latest_id = list
        .pointer("/@graph/0/id")
        .and_then(|v| v.as_str())
        .filter(|id| {
            !id.is_empty()
                && id.len() <= 64
                && id
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        })
        .ok_or_else(|| anyhow::anyhow!("No valid AFD found for {}", wfo))?;

    let prod_url = format!("https://api.weather.gov/products/{}", latest_id);
    let raw_prod = client
        .get(&prod_url)
        .header("User-Agent", user_agent)
        .header("Accept", "application/ld+json")
        .send()
        .await?;
    let prod: Value = rate_limit::check_response("nws", raw_prod, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let raw_text = prod
        .get("productText")
        .and_then(|v| v.as_str())
        .unwrap_or_default();

    // Strip leading WMO routing/header lines (`000`, `FXUS64 KLZK`, `AFDLZK`, `Area Forecast Discussion`,
    // `National Weather Service...`) so raw bulletins never leak into LLM prompts or copy.
    let mut started = false;
    let mut cleaned_lines = Vec::new();
    for line in raw_text.lines() {
        let t = line.trim();
        if !started {
            if t.is_empty()
                || t == "000"
                || (t.len() <= 24 && t.starts_with("FXUS"))
                || (t.len() <= 8 && t.starts_with("AFD") && t.chars().all(|c| c.is_ascii_alphanumeric()))
                || t.eq_ignore_ascii_case("area forecast discussion")
                || t.to_ascii_lowercase().starts_with("national weather service")
                || (t.ends_with("CST") || t.ends_with("CDT")) && t.len() <= 40
            {
                continue;
            }
            started = true;
        }
        cleaned_lines.push(line);
    }
    let text = if cleaned_lines.is_empty() {
        raw_text.to_string()
    } else {
        cleaned_lines.join("\n")
    };

    // Trim to first ~3500 chars to keep AI prompt crisp
    Ok(text.chars().take(3500).collect())
}

/// Complete Tier-2 NWS Failover forecast builder directly from api.weather.gov.
pub async fn fetch_nws_failover_forecast(
    client: &Client,
    user_agent: &str,
    loc: &LocationSpec,
) -> Result<(CurrentConditions, DailyForecast, Vec<HourlyForecast>, Vec<DailyForecast>, String)> {
    rate_limit::check_or_err("nws")?;
    let pt_url = format!(
        "https://api.weather.gov/points/{:.4},{:.4}",
        loc.lat, loc.lon
    );
    let raw_pt = client
        .get(&pt_url)
        .header("User-Agent", user_agent)
        .header("Accept", "application/geo+json")
        .send()
        .await?;
    let pt: Value = rate_limit::check_response("nws", raw_pt, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let forecast_url = pt
        .pointer("/properties/forecast")
        .and_then(|v| v.as_str())
        .filter(|u| u.starts_with("https://api.weather.gov/"))
        .ok_or_else(|| anyhow::anyhow!("NWS missing or untrusted forecast URL"))?;
    let hourly_url = pt
        .pointer("/properties/forecastHourly")
        .and_then(|v| v.as_str())
        .filter(|u| u.starts_with("https://api.weather.gov/"))
        .ok_or_else(|| anyhow::anyhow!("NWS missing or untrusted forecastHourly URL"))?;

    let (fc_res, hr_res, obs_res) = tokio::join!(
        client
            .get(forecast_url)
            .header("User-Agent", user_agent)
            .send(),
        client
            .get(hourly_url)
            .header("User-Agent", user_agent)
            .send(),
        fetch_latest_obs(client, user_agent, &loc.asos_station)
    );

    let fc_val: Value = rate_limit::check_response("nws", fc_res?, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;
    let hr_val: Value = rate_limit::check_response("nws", hr_res?, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;
    let obs = obs_res.ok();

    let periods = fc_val
        .pointer("/properties/periods")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let hr_periods = hr_val
        .pointer("/properties/periods")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut weekly = Vec::new();
    let mut detailed_summary = String::new();
    let mut i = 0;
    while i < periods.len() && weekly.len() < 7 {
        let p = &periods[i];
        let is_day = p.get("isDaytime").and_then(|v| v.as_bool()).unwrap_or(true);
        let temp1 = p.get("temperature").and_then(|v| v.as_i64()).unwrap_or(65) as i32;
        let pop1 = p
            .pointer("/probabilityOfPrecipitation/value")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u8;
        let short_fc = p
            .get("shortForecast")
            .and_then(|v| v.as_str())
            .unwrap_or("Partly Cloudy")
            .to_string();
        if i == 0 {
            detailed_summary = p
                .get("detailedForecast")
                .and_then(|v| v.as_str())
                .unwrap_or(&short_fc)
                .to_string();
        }
        let name = p
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("Today")
            .to_string();
        let start = p
            .get("startTime")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let date = start.get(0..10).unwrap_or("2026-01-01").to_string();

        let (high, low, pop) = if is_day && i + 1 < periods.len() {
            let p2 = &periods[i + 1];
            let temp2 = p2.get("temperature").and_then(|v| v.as_i64()).unwrap_or(temp1 as i64 - 15) as i32;
            let pop2 = p2
                .pointer("/probabilityOfPrecipitation/value")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u8;
            i += 2;
            (temp1.max(temp2), temp1.min(temp2), pop1.max(pop2))
        } else {
            i += 1;
            // Nighttime first period: derive today's remaining max from hourly gridpoints + live obs
            // rather than fabricating a bogus `temp1 + 10` high.
            let mut obs_or_hr_max = obs
                .as_ref()
                .and_then(|o| o.temp_f)
                .map(|t| t.round() as i32)
                .unwrap_or(temp1);
            for hp in hr_periods.iter().take(12) {
                let st = hp.get("startTime").and_then(|v| v.as_str()).unwrap_or("");
                if st.starts_with(&date) {
                    if let Some(ht) = hp.get("temperature").and_then(|v| v.as_i64()) {
                        obs_or_hr_max = obs_or_hr_max.max(ht as i32);
                    }
                }
            }
            (obs_or_hr_max.max(temp1), temp1.min(obs_or_hr_max), pop1)
        };

        let day_solar = solar::sunrise_sunset_for_str(loc.lat, loc.lon, &date);
        let ptype = infer_precip_type(&short_fc);
        let sf_lc = short_fc.to_ascii_lowercase();
        let pint = if pop < 15 && ptype == "None" {
            None
        } else if sf_lc.contains("severe") {
            Some("Severe".to_string())
        } else if sf_lc.contains("heavy") || sf_lc.contains("thunder") {
            Some("Heavy".to_string())
        } else if sf_lc.contains("moderate") || sf_lc.contains("showers") || pop >= 65 {
            Some("Moderate".to_string())
        } else {
            Some("Light".to_string())
        };
        weekly.push(DailyForecast {
            date,
            day_label: name,
            high_min_f: high - 1,
            high_max_f: high + 1,
            low_min_f: low - 1,
            low_max_f: low + 1,
            condition: short_fc.clone(),
            icon: condition_to_icon(&short_fc),
            precip_chance_pct: pop,
            precip_type: ptype,
            humidity_min_pct: 45,
            humidity_max_pct: 80,
            uv_index_max: None,
            sunrise: day_solar.as_ref().map(|s| s.sunrise_label.clone()),
            sunset: day_solar.as_ref().map(|s| s.sunset_label.clone()),
            special_events: vec![],
            confidence_pct: 75,
            pressure_inhg: None,
            pressure_min_inhg: None,
            pressure_max_inhg: None,
            pressure_trend: None,
            precip_intensity: pint,
            precip_arrival: None,
            freezing_fog_pct: None,
            freezing_fog_label: None,
            min_visibility_mi: None,
            csgd_rainfall: None,
            min_bridge_temp_f: None,
            min_road_temp_f: None,
            bridge_ice_risk_pct: None,
        });
    }

    let mut hourly = Vec::new();
    for hp in hr_periods.iter().take(36) {
        let start = hp
            .get("startTime")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let temp = hp.get("temperature").and_then(|v| v.as_i64()).unwrap_or(60) as i32;
        let pop = hp
            .pointer("/probabilityOfPrecipitation/value")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u8;
        let rh = hp
            .pointer("/relativeHumidity/value")
            .and_then(|v| v.as_u64())
            .unwrap_or(60)
            .clamp(0, 100) as u8;
        let short_fc = hp
            .get("shortForecast")
            .and_then(|v| v.as_str())
            .unwrap_or("Fair")
            .to_string();
        let wind_str = hp
            .get("windSpeed")
            .and_then(|v| v.as_str())
            .unwrap_or("5 mph");
        let wind_mph = wind_str
            .split_whitespace()
            .next()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(5);

        let parsed_dt = DateTime::<FixedOffset>::parse_from_rfc3339(&start).ok();
        let hour_label = parsed_dt
            .map(|dt| dt.format("%-I %p").to_string())
            .unwrap_or_else(|| start.clone());
        let sol_hr = parsed_dt.and_then(|dt| {
            let d = dt.date_naive();
            solar::sunrise_sunset_for_date(loc.lat, loc.lon, d).map(|s| (s, dt.hour()))
        });
        let (is_sunrise_hour, sunrise_time) = match &sol_hr {
            Some((s, h)) if *h == s.sunrise_hour => (true, Some(s.sunrise_label.clone())),
            _ => (false, None),
        };
        let (is_sunset_hour, sunset_time) = match &sol_hr {
            Some((s, h)) if *h == s.sunset_hour => (true, Some(s.sunset_label.clone())),
            _ => (false, None),
        };

        hourly.push(HourlyForecast {
            time_iso: start,
            hour_label,
            temp_min_f: temp - 1,
            temp_max_f: temp + 1,
            precip_chance_pct: pop,
            precip_severity: if pop >= 60 {
                "Moderate".into()
            } else if pop >= 25 {
                "Light".into()
            } else {
                "None".into()
            },
            precip_type: infer_precip_type(&short_fc),
            humidity_min_pct: rh.saturating_sub(4),
            humidity_max_pct: (rh + 4).min(100),
            condition: short_fc.clone(),
            icon: condition_to_icon(&short_fc),
            uv_index: 0.0,
            wind_mph,
            is_sunrise_hour,
            is_sunset_hour,
            sunrise_time,
            sunset_time,
            pressure_inhg: None,
            visibility_mi: None,
            freezing_fog_pct: None,
            bridge_temp_f: None,
            road_temp_f: None,
            bridge_ice_risk_pct: None,
            road_ice_risk_pct: None,
            pavement_state: None,
        });
    }

    let first_hr = hourly.first();
    let cur_temp = obs
        .as_ref()
        .and_then(|o| o.temp_f)
        .unwrap_or_else(|| first_hr.map(|h| h.temp_max_f as f64).unwrap_or(60.0));
    let cur_rh = obs
        .as_ref()
        .and_then(|o| o.humidity_pct)
        .unwrap_or_else(|| first_hr.map(|h| h.humidity_max_pct).unwrap_or(60));
    let cur_wind = obs
        .as_ref()
        .and_then(|o| o.wind_mph)
        .unwrap_or_else(|| first_hr.map(|h| h.wind_mph as f64).unwrap_or(5.0));
    let cur_dew = obs
        .as_ref()
        .and_then(|o| o.dewpoint_f)
        .unwrap_or_else(|| compute_dewpoint_f(cur_temp, cur_rh as f64))
        .min(cur_temp);
    let cur_feels = compute_feels_like_f(cur_temp, cur_rh as f64, cur_wind);
    let cur_pres_inhg = obs
        .as_ref()
        .and_then(|o| o.pressure_inhg)
        .map(|v| (v * 100.0).round() / 100.0);
    let cur_pres_hpa = cur_pres_inhg.map(|v| (v * 33.8638866667 * 10.0).round() / 10.0);
    let current = CurrentConditions {
        temp_f: (cur_temp * 10.0).round() / 10.0,
        feels_like_f: (cur_feels * 10.0).round() / 10.0,
        humidity_pct: cur_rh,
        dewpoint_f: (cur_dew * 10.0).round() / 10.0,
        wind_mph: (cur_wind * 10.0).round() / 10.0,
        wind_dir: obs
            .as_ref()
            .and_then(|o| o.wind_dir.clone())
            .unwrap_or_else(|| "NW".into()),
        condition: obs
            .as_ref()
            .and_then(|o| o.description.clone())
            .unwrap_or_else(|| {
                first_hr
                    .map(|h| h.condition.clone())
                    .unwrap_or_else(|| "Clear".into())
            }),
        uv_index: 0.0,
        observation_station: loc.asos_station.clone(),
        observed_at: obs
            .as_ref()
            .and_then(|o| o.observed_at.clone())
            .or_else(|| Some(Utc::now().to_rfc3339())),
        heat_risk_level: None,
        heat_risk_label: None,
        wbgt_f: None,
        wbgt_source: None,
        ehf_c2: None,
        ehf_label: None,
        heat_risk_7d: None,
        pressure_inhg: cur_pres_inhg,
        pressure_hpa: cur_pres_hpa,
        pressure_trend: None,
        visibility_mi: obs.as_ref().and_then(|o| o.visibility_mi),
        freezing_fog_pct: obs.as_ref().and_then(|o| o.freezing_fog.then_some(90)),
        freezing_fog_label: obs
            .as_ref()
            .and_then(|o| o.freezing_fog.then_some("Freezing Fog Reported".to_string())),
    };

    let now_utc = Utc::now();
    let today_date = (now_utc + chrono::Duration::hours(solar::us_central_offset_hours_utc(now_utc) as i64))
        .format("%Y-%m-%d")
        .to_string();
    let fallback_solar = solar::sunrise_sunset_for_str(loc.lat, loc.lon, &today_date);
    let today = weekly.first().cloned().unwrap_or(DailyForecast {
        date: today_date,
        day_label: "Today".into(),
        high_min_f: 65,
        high_max_f: 68,
        low_min_f: 45,
        low_max_f: 48,
        condition: "Partly Cloudy".into(),
        icon: "partly-cloudy".into(),
        precip_chance_pct: 10,
        precip_type: "Rain".into(),
        humidity_min_pct: 50,
        humidity_max_pct: 80,
        uv_index_max: None,
        sunrise: fallback_solar.as_ref().map(|s| s.sunrise_label.clone()),
        sunset: fallback_solar.as_ref().map(|s| s.sunset_label.clone()),
        special_events: vec![],
        confidence_pct: 75,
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
    });

    Ok((current, today, hourly, weekly, detailed_summary))
}

/// Parses official NWS `eventMotionDescription` strings like
/// `2026-12-14T14:00:00-00:00...storm...235DEG...42KT...34.8,-92.3`
/// into human-readable `"Moving NE at 48 mph"`.
fn parse_storm_motion(raw: &str) -> Option<String> {
    let mut from_deg: Option<f64> = None;
    let mut knots: Option<f64> = None;
    for part in raw.split("...") {
        let p = part.trim().to_uppercase();
        if let Some(d) = p.strip_suffix("DEG") {
            from_deg = d.trim().parse::<f64>().ok();
        } else if let Some(k) = p.strip_suffix("KT") {
            knots = k.trim().parse::<f64>().ok();
        }
    }
    let mph = (knots? * 1.15078).round() as i32;
    let toward = degrees_to_cardinal((from_deg? + 180.0) % 360.0);
    if mph <= 2 {
        Some("Nearly stationary".into())
    } else {
        Some(format!("Moving {} at {} mph", toward, mph))
    }
}

/// Zero-quota-limit direct NOAA/NWS numerical backup (NDFD/NBM grid + live ASOS bias correction
/// + rolling 30-day Arkansas station calibration). Keeps local FOSS Ollama AI active even if
/// Open-Meteo hits a temporary daily rate limit or outage.
pub async fn fetch_nws_grid_as_ensemble(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    loc: &LocationSpec,
    obs: Option<&NwsObs>,
) -> Result<PointEnsembleResult> {
    let (mut current, mut today, mut hourly, mut weekly, _summary) =
        fetch_nws_failover_forecast(client, user_agent, loc).await?;

    // Populate UV Index from official U.S. EPA Envirofacts Hourly UV (with clear-sky solar fallback)
    let uv = crate::services::extras::fetch_epa_uv_or_estimate(
        client,
        cache,
        &loc.name,
        &loc.state,
        loc.lat,
        loc.lon,
    )
    .await;
    current.uv_index = uv.current_uv;
    today.uv_index_max = Some(uv.max_uv_today);
    if let Some(d0) = weekly.first_mut() {
        d0.uv_index_max = Some(uv.max_uv_today);
    }
    for h in &mut hourly {
        if let Ok(dt) = DateTime::<FixedOffset>::parse_from_rfc3339(&h.time_iso) {
            if let Some((_, u)) = uv.hourly_uv.iter().find(|(hr, _)| *hr == dt.hour()) {
                h.uv_index = *u;
            }
        }
    }

    let adaptive = cache.compute_adaptive_calibration(&loc.asos_station, 30);
    let model_now_f = hourly.first().map(|h| ((h.temp_min_f + h.temp_max_f) as f64) / 2.0);
    let obs_temp_f = obs.and_then(|o| o.temp_f);
    let live_bias_f = match (model_now_f, obs_temp_f) {
        (Some(m), Some(o)) => Some(((m - o) * 10.0).round() / 10.0),
        _ => None,
    };

    // Apply damped live ASOS bias correction ONLY to Day 0 (Today); apply 30-day adaptive station diurnal correction across Days 0–6
    let live_corr = live_bias_f.unwrap_or(0.0).clamp(-4.0, 4.0) * 0.45;
    let hi_corr_d0 = (live_corr * 0.5 + adaptive.high_bias_corr_f).round() as i32;
    let lo_corr_d0 = (live_corr * 0.5 + adaptive.low_bias_corr_f).round() as i32;
    let hi_corr_later = adaptive.high_bias_corr_f.round() as i32;
    let lo_corr_later = adaptive.low_bias_corr_f.round() as i32;

    let clamp_daily_bounds = |df: &mut crate::models::DailyForecast| {
        if df.high_max_f < df.high_min_f {
            df.high_max_f = df.high_min_f;
        }
        if df.low_min_f > df.high_min_f {
            df.low_min_f = df.high_min_f;
        }
        if df.low_max_f > df.high_max_f {
            df.low_max_f = df.high_max_f;
        }
        if df.low_max_f < df.low_min_f {
            df.low_max_f = df.low_min_f;
        }
    };
    today.high_min_f -= hi_corr_d0;
    today.high_max_f -= hi_corr_d0;
    today.low_min_f -= lo_corr_d0;
    today.low_max_f -= lo_corr_d0;
    clamp_daily_bounds(&mut today);
    for (d_idx, d) in weekly.iter_mut().enumerate() {
        let hc = if d_idx == 0 { hi_corr_d0 } else { hi_corr_later };
        let lc = if d_idx == 0 { lo_corr_d0 } else { lo_corr_later };
        d.high_min_f -= hc;
        d.high_max_f -= hc;
        d.low_min_f -= lc;
        d.low_max_f -= lc;
        clamp_daily_bounds(d);
    }
    let hr_corr = live_corr.round() as i32;
    for (idx, h) in hourly.iter_mut().enumerate() {
        let decay = if idx < 6 { hr_corr } else { (hr_corr as f64 * 0.5).round() as i32 };
        h.temp_min_f -= decay;
        h.temp_max_f -= decay;
        if h.temp_max_f < h.temp_min_f {
            h.temp_max_f = h.temp_min_f;
        }
    }

    let peak_gust_mph = hourly.iter().map(|h| h.wind_mph + 8).max().unwrap_or(15);
    let storm_hours: Vec<String> = hourly
        .iter()
        .take(24)
        .filter(|h| h.icon == "storm" || h.precip_type == "Thunderstorms")
        .map(|h| h.hour_label.clone())
        .collect();
    let peak_cape = if !storm_hours.is_empty() { 950 } else { 150 };

    Ok(PointEnsembleResult {
        current,
        today,
        hourly,
        weekly,
        model_weights: vec![ModelBiasEntry {
            model: "NOAA NDFD/NBM (Direct Grid)".into(),
            current_temp_f: model_now_f.map(|v| (v * 10.0).round() / 10.0),
            observed_temp_f: obs_temp_f.map(|v| (v * 10.0).round() / 10.0),
            bias_f: live_bias_f,
            weight_pct: 100,
        }],
        peak_cape,
        peak_gust_mph,
        peak_precip_in: if !storm_hours.is_empty() { 0.08 } else { 0.0 },
        min_freezing_level_ft: 14_000.0,
        storm_arrival: storm_hours.first().cloned(),
        storm_end: storm_hours.last().cloned(),
        ensemble_member_count: 0,
        used_stale_open_meteo: false,
        road_weather: None,
        arrival_timings: None,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NwsAnchorQpf {
    lat: f64,
    lon: f64,
    qpf_1d_in: f64,
    qpf_3d_in: f64,
    qpf_7d_in: f64,
    snow_1d_in: f64,
    snow_3d_in: f64,
    snow_7d_in: f64,
    ice_1d_in: f64,
    ice_3d_in: f64,
    ice_7d_in: f64,
    pop_1d: u8,
    pop_3d: u8,
    pop_7d: u8,
}

fn sum_nws_grid_mm_within(prop: Option<&Value>, now: DateTime<Utc>, max_hours: i64) -> f64 {
    let Some(p_obj) = prop else {
        return 0.0;
    };
    let Some(values) = p_obj.get("values").and_then(|v| v.as_array()) else {
        return 0.0;
    };
    // Respect exact NWS griddata `uom` unitCode (mm, cm, m, or in) so snowfallAmount/iceAccumulation never mis-scale!
    let uom = p_obj.get("uom").and_then(|v| v.as_str()).unwrap_or("wmoUnit:mm");
    let to_inches = if uom.ends_with(":m") || uom.ends_with("/m") {
        39.3701
    } else if uom.ends_with(":cm") || uom.ends_with("/cm") {
        1.0 / 2.54
    } else if uom.ends_with(":in") || uom.contains("inch") {
        1.0
    } else {
        1.0 / 25.4 // standard wmoUnit:mm
    };
    let cutoff = now + ChronoDuration::hours(max_hours);
    let mut sum_raw = 0.0_f64;
    for entry in values {
        let Some(vt) = entry.get("validTime").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(val) = entry.get("value").and_then(|v| v.as_f64()) else {
            continue;
        };
        if val <= 0.0 {
            continue;
        }
        let mut parts = vt.split('/');
        let start_str = parts.next().unwrap_or(vt);
        let dur_hrs = parts
            .next()
            .and_then(|d| {
                let d = d.trim();
                if let Some(rest) = d.strip_prefix("PT").and_then(|r| r.strip_suffix('H')) {
                    rest.parse::<i64>().ok()
                } else if let Some(rest) = d.strip_prefix('P').and_then(|r| r.strip_suffix('D')) {
                    rest.parse::<i64>().ok().map(|days| days * 24)
                } else {
                    None
                }
            })
            .unwrap_or(6)
            .max(1);
        if let Ok(dt) = DateTime::parse_from_rfc3339(start_str) {
            let start_utc = dt.with_timezone(&Utc);
            let end_utc = start_utc + ChronoDuration::hours(dur_hrs);
            // Only accumulate the future fraction overlapping [now, cutoff) so expired past QPF is excluded
            let ov_start = start_utc.max(now);
            let ov_end = end_utc.min(cutoff);
            if ov_end > ov_start {
                let frac = (ov_end - ov_start).num_seconds() as f64
                    / (end_utc - start_utc).num_seconds().max(1) as f64;
                sum_raw += val * frac;
            }
        }
    }
    sum_raw * to_inches
}

fn max_nws_pop_within(prop: Option<&Value>, now: DateTime<Utc>, max_hours: i64) -> u8 {
    let Some(values) = prop
        .and_then(|p| p.get("values"))
        .and_then(|v| v.as_array())
    else {
        return 0;
    };
    let cutoff = now + ChronoDuration::hours(max_hours);
    let mut max_p = 0u8;
    for entry in values {
        let Some(vt) = entry.get("validTime").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(val) = entry.get("value").and_then(|v| v.as_f64()) else {
            continue;
        };
        let start_str = vt.split('/').next().unwrap_or(vt);
        if let Ok(dt) = DateTime::parse_from_rfc3339(start_str) {
            let utc_dt = dt.with_timezone(&Utc);
            if utc_dt >= now - ChronoDuration::hours(3) && utc_dt < cutoff {
                max_p = max_p.max(val.round().clamp(0.0, 100.0) as u8);
            }
        }
    }
    max_p
}

/// Zero-quota-limit direct NOAA/NWS QPF (`forecastGridData`) spatial precipitation backup.
/// Samples 18 well-spaced Arkansas + 50-mile gridpoints concurrently (1h cached) and IDW-interpolates
/// to all 49 domain locations so the full-map NWS-color Precipitation contours NEVER fail on Open-Meteo 429.
pub async fn fetch_nws_spatial_precip_backup(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    timeframe: &str,
    precip_type: &str,
) -> Result<(Vec<PrecipPoint>, f64, f64)> {
    const ANCHOR_IDS: [&str; 18] = [
        "beebe-ar",
        "little-rock-ar",
        "fayetteville-ar",
        "fort-smith-ar",
        "harrison-ar",
        "mountain-home-ar",
        "jonesboro-ar",
        "blytheville-ar",
        "west-memphis-ar",
        "pine-bluff-ar",
        "hot-springs-ar",
        "mena-ar",
        "texarkana-ar",
        "el-dorado-ar",
        "monticello-ar",
        "springfield-mo",
        "shreveport-la",
        "memphis-tn",
    ];

    let all_locs = domain_locations();
    let raw_key = "nws_spatial_qpf:v1";
    let anchors: Vec<NwsAnchorQpf> = if let Some(cached) = cache.get_fresh::<Vec<NwsAnchorQpf>>(raw_key) {
        cached
    } else if rate_limit::is_cooling_down("nws") {
        if let Some(stale) = cache.get_stale::<Vec<NwsAnchorQpf>>(raw_key) {
            stale
        } else {
            return Err(anyhow::anyhow!("NWS HTTP 429 cooldown active"));
        }
    } else {
        let now = Utc::now();
        let anchor_locs: Vec<LocationSpec> = all_locs
            .iter()
            .filter(|l| ANCHOR_IDS.contains(&l.id.as_str()))
            .cloned()
            .collect();

        let mut futs = Vec::with_capacity(anchor_locs.len());
        for loc in anchor_locs {
            let client = client.clone();
            let ua = user_agent.to_string();
            let grid_url_key = format!("nws_grid_url:{}", loc.id);
            let cached_url = cache.get_fresh::<String>(&grid_url_key);
            futs.push(async move {
                let grid_url = if let Some(u) = cached_url {
                    u
                } else {
                    if rate_limit::is_cooling_down("nws") {
                        return None;
                    }
                    let pt_url = format!("https://api.weather.gov/points/{:.4},{:.4}", loc.lat, loc.lon);
                    let raw_pt = client
                        .get(&pt_url)
                        .header("User-Agent", &ua)
                        .header("Accept", "application/geo+json")
                        .send()
                        .await
                        .ok()?;
                    let pt_val: Value = rate_limit::check_response("nws", raw_pt, 300, 3600)
                        .ok()?
                        .error_for_status()
                        .ok()?
                        .json()
                        .await
                        .ok()?;
                    pt_val
                        .pointer("/properties/forecastGridData")
                        .and_then(|v| v.as_str())
                        .filter(|s| is_safe_nws_api_url(s))?
                        .to_string()
                };

                if rate_limit::is_cooling_down("nws") {
                    return None;
                }
                let raw_g = client
                    .get(&grid_url)
                    .header("User-Agent", &ua)
                    .header("Accept", "application/geo+json")
                    .send()
                    .await
                    .ok()?;
                let gval: Value = rate_limit::check_response("nws", raw_g, 300, 3600)
                    .ok()?
                    .error_for_status()
                    .ok()?
                    .json()
                    .await
                    .ok()?;
                let props = gval.get("properties")?;
                let qpf = props.get("quantitativePrecipitation");
                let snow = props.get("snowfallAmount");
                let ice = props.get("iceAccumulation");
                let pop = props.get("probabilityOfPrecipitation");

                Some((
                    grid_url_key,
                    grid_url,
                    NwsAnchorQpf {
                        lat: loc.lat,
                        lon: loc.lon,
                        qpf_1d_in: sum_nws_grid_mm_within(qpf, now, 24),
                        qpf_3d_in: sum_nws_grid_mm_within(qpf, now, 72),
                        qpf_7d_in: sum_nws_grid_mm_within(qpf, now, 168),
                        snow_1d_in: sum_nws_grid_mm_within(snow, now, 24),
                        snow_3d_in: sum_nws_grid_mm_within(snow, now, 72),
                        snow_7d_in: sum_nws_grid_mm_within(snow, now, 168),
                        ice_1d_in: sum_nws_grid_mm_within(ice, now, 24),
                        ice_3d_in: sum_nws_grid_mm_within(ice, now, 72),
                        ice_7d_in: sum_nws_grid_mm_within(ice, now, 168),
                        pop_1d: max_nws_pop_within(pop, now, 24),
                        pop_3d: max_nws_pop_within(pop, now, 72),
                        pop_7d: max_nws_pop_within(pop, now, 168),
                    },
                ))
            });
        }

        let mut fetched = Vec::new();
        // Run in batches of 6 via tokio::task::JoinSet to stay friendly with api.weather.gov
        let mut iter = futs.into_iter();
        loop {
            let chunk: Vec<_> = iter.by_ref().take(6).collect();
            if chunk.is_empty() {
                break;
            }
            let mut set = tokio::task::JoinSet::new();
            for fut in chunk {
                set.spawn(fut);
            }
            while let Some(res) = set.join_next().await {
                if let Ok(Some(item)) = res {
                    cache.set(&item.0, &item.1, 86400 * 7);
                    fetched.push(item.2);
                }
            }
        }

        if fetched.is_empty() {
            if let Some(stale) = cache.get_stale::<Vec<NwsAnchorQpf>>(raw_key) {
                stale
            } else {
                anyhow::bail!("Direct NOAA/NWS QPF backup returned no gridpoints");
            }
        } else {
            cache.set(raw_key, &fetched, 3600);
            fetched
        }
    };

    let mut points = Vec::with_capacity(all_locs.len());
    let mut max_likely = 0.0_f64;
    let mut max_worst = 0.0_f64;

    for loc in all_locs {
        let mut w_sum = 0.0_f64;
        let mut qpf_acc = 0.0_f64;
        let mut snow_acc = 0.0_f64;
        let mut ice_acc = 0.0_f64;
        let mut pop_acc = 0.0_f64;

        for a in &anchors {
            let dlat = loc.lat - a.lat;
            let dlon = (loc.lon - a.lon) * 0.82;
            let d2 = dlat * dlat + dlon * dlon;
            let w = 1.0 / (d2 + 0.008);
            w_sum += w;
            let (q, sn, ic, pp) = match timeframe {
                "3d" => (a.qpf_3d_in, a.snow_3d_in, a.ice_3d_in, a.pop_3d as f64),
                "7d" => (a.qpf_7d_in, a.snow_7d_in, a.ice_7d_in, a.pop_7d as f64),
                _ => (a.qpf_1d_in, a.snow_1d_in, a.ice_1d_in, a.pop_1d as f64),
            };
            qpf_acc += w * q;
            snow_acc += w * sn;
            ice_acc += w * ic;
            pop_acc += w * pp;
        }

        let tot_all = (qpf_acc / w_sum).max(0.0);
        let tot_snow = (snow_acc / w_sum).max(0.0);
        let tot_ice = (ice_acc / w_sum).max(0.0);
        let tot_rain = (tot_all - tot_ice - tot_snow * 0.1).max(0.0);
        let raw_pop = (pop_acc / w_sum).round().clamp(0.0, 100.0) as u8;

        let selected = match precip_type {
            "rain" => tot_rain,
            "snow" => tot_snow,
            "ice" => tot_ice,
            "sleet" => (tot_ice * 0.6 + tot_snow * 0.2).max(0.0),
            _ => tot_all,
        };
        // Never emit warm-rain PoP on Snow/Ice/Sleet tabs when winter accumulations are zero,
        // and never leak pure-snow/ice PoP onto the Rain tab when liquid rain is zero!
        let prob_pct = if (matches!(precip_type, "snow" | "ice" | "sleet") && selected < 0.01)
            || (precip_type == "rain" && tot_rain < 0.01 && (tot_snow >= 0.05 || tot_ice >= 0.01))
        {
            0
        } else {
            raw_pop
        };

        let (ml_min, ml_max, ml_label) = format_precip_range(selected);
        let worst_center = if selected > 0.01 {
            selected * 1.55 + 0.08
        } else if prob_pct >= 25 {
            0.08
        } else {
            0.0
        };
        let (wc_min, wc_max, wc_label) = format_precip_range(worst_center);

        if loc.in_arkansas {
            if ml_max > max_likely {
                max_likely = ml_max;
            }
            if wc_max > max_worst {
                max_worst = wc_max;
            }
        }

        let dominant_type = if tot_all < 0.02 && tot_snow < 0.05 && tot_ice < 0.01 {
            "Dry".into()
        } else if tot_ice >= 0.05 {
            "Freezing Rain".into()
        } else if tot_snow >= 0.25 && tot_rain >= 0.1 {
            "Mixed".into()
        } else if tot_snow >= 0.25 {
            "Snow".into()
        } else {
            "Rain".into()
        };

        points.push(PrecipPoint {
            id: loc.id,
            name: loc.name,
            state: loc.state,
            lat: loc.lat,
            lon: loc.lon,
            in_arkansas: loc.in_arkansas,
            most_likely_min_in: ml_min,
            most_likely_max_in: ml_max,
            most_likely_label: ml_label,
            worst_case_min_in: wc_min,
            worst_case_max_in: wc_max,
            worst_case_label: wc_label,
            dominant_type,
            prob_pct,
            refs_lpmm_qpf_in: None,
            refs_ffri_pct: None,
            refs_apcp2_pct: None,
            refs_asnow1_pct: None,
            refs_asnow3_pct: None,
            freezing_fog_pct: None,
            min_visibility_mi: None,
            freezing_fog_window: None,
            live_fzfg_active: None,
            live_visibility_mi: None,
            csgd_rainfall: None,
            min_bridge_temp_f: None,
            min_road_temp_f: None,
            bridge_ice_risk_pct: None,
        });
    }

    Ok((points, max_likely, max_worst))
}

pub fn heat_risk_label(level: u8) -> &'static str {
    match level {
        4 => "Extreme",
        3 => "Major",
        2 => "Moderate",
        1 => "Minor",
        _ => "Little to None",
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NwsHeatWbgtBundle {
    pub heat_risk_level: Option<u8>,
    pub heat_risk_label: Option<String>,
    pub ndfd_wbgt_f: Option<f64>,
    #[serde(default)]
    pub heat_risk_7d: Vec<crate::models::HeatRiskDay>,
}

/// Fetches official NWS/CDC 7-Day HeatRisk (0..=4) and NDFD Wet Bulb Globe Temperature (°F)
/// from `api.weather.gov/gridpoints` (with NOAA WPC HeatRisk ImageServer fallback; 2-hour cached).
pub async fn fetch_nws_heat_wbgt(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    loc: &LocationSpec,
) -> Option<NwsHeatWbgtBundle> {
    let key = format!("nws_heat_wbgt:v2:{}", loc.id);
    if let Some(cached) = cache.get_fresh::<NwsHeatWbgtBundle>(&key) {
        return Some(cached);
    }
    if rate_limit::is_cooling_down("nws") {
        return cache.get_stale::<NwsHeatWbgtBundle>(&key);
    }

    let grid_url_key = format!("nws_grid_url:{}", loc.id);
    let grid_url = if let Some(u) = cache.get_fresh::<String>(&grid_url_key) {
        u
    } else {
        let pt_url = format!(
            "https://api.weather.gov/points/{:.4},{:.4}",
            loc.lat, loc.lon
        );
        let r = client
            .get(&pt_url)
            .header("User-Agent", user_agent)
            .header("Accept", "application/geo+json")
            .timeout(std::time::Duration::from_secs(8))
            .send()
            .await
            .ok()?;
        let non429 = rate_limit::check_response("nws", r, 300, 3600).ok()?;
        let v: Value = non429.error_for_status().ok()?.json().await.ok()?;
        let gu = v
            .pointer("/properties/forecastGridData")
            .and_then(|x| x.as_str())
            .filter(|s| is_safe_nws_api_url(s))?
            .to_string();
        cache.set(&grid_url_key, &gu, 86400 * 7);
        gu
    };

    let gr = client
        .get(&grid_url)
        .header("User-Agent", user_agent)
        .header("Accept", "application/geo+json")
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .ok()?;
    let non429 = rate_limit::check_response("nws", gr, 300, 3600).ok()?;
    let gv: Value = non429.error_for_status().ok()?.json().await.ok()?;
    let props = gv.get("properties")?;

    let now = Utc::now();
    let cutoff = now + ChronoDuration::hours(24);
    let parse_interval = |vt: &str| -> Option<(DateTime<Utc>, DateTime<Utc>)> {
        let mut parts = vt.split('/');
        let start_s = parts.next()?;
        let start_dt = DateTime::parse_from_rfc3339(start_s).ok()?;
        let start_utc = start_dt.with_timezone(&Utc);
        let dur_hours = parts
            .next()
            .and_then(|dur| {
                // Full ISO-8601 P[<d>D][T[<h>H][<m>M]] parser (handles multi-day P4D and compound P1DT12H!)
                let d = dur.trim().strip_prefix('P')?;
                let (date_part, time_part) = match d.split_once('T') {
                    Some((dp, tp)) => (dp, tp),
                    None => (d, ""),
                };
                let days = date_part
                    .strip_suffix('D')
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let hrs = time_part
                    .split('H')
                    .next()
                    .filter(|_| time_part.contains('H'))
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let tot = days * 24 + hrs;
                (tot > 0).then_some(tot)
            })
            .unwrap_or(1)
            .clamp(1, 192);
        Some((start_utc, start_utc + ChronoDuration::hours(dur_hours)))
    };
    let interval_overlaps = |vt: &str, win_start: DateTime<Utc>, win_end: DateTime<Utc>| -> bool {
        let Some((s, e)) = parse_interval(vt) else {
            return false;
        };
        e > win_start && s < win_end
    };

    // Peak NWS HeatRisk (0..=4) over next 24h AND full 7-day daily max HeatRisk table
    let mut max_hr: Option<u8> = None;
    let mut hr_by_day: std::collections::BTreeMap<String, u8> = std::collections::BTreeMap::new();
    let off_hr = solar::us_central_offset_hours_utc(now);
    if let Some(vals) = props.pointer("/heatRisk/values").and_then(|v| v.as_array()) {
        for entry in vals {
            let Some(val) = entry.get("value").and_then(|v| v.as_u64()) else {
                continue;
            };
            let vt = entry.get("validTime").and_then(|v| v.as_str()).unwrap_or("");
            let lv = val.min(4) as u8;
            if interval_overlaps(vt, now, cutoff) {
                max_hr = Some(max_hr.map(|p| p.max(lv)).unwrap_or(lv));
            }
            if let Some((start_utc, end_utc)) = parse_interval(vt) {
                let win_start = start_utc.max(now);
                let win_end = end_utc.min(now + ChronoDuration::days(7));
                if win_end > win_start {
                    // Step every 6h across multi-day P<n>D intervals so EVERY spanned calendar day gets `lv`
                    let mut cursor = win_start;
                    while cursor < win_end {
                        let local_date = (cursor + ChronoDuration::hours(off_hr as i64))
                            .format("%Y-%m-%d")
                            .to_string();
                        let cur = hr_by_day.entry(local_date).or_insert(0);
                        if lv > *cur {
                            *cur = lv;
                        }
                        cursor += ChronoDuration::hours(6);
                    }
                }
            }
        }
    }

    // Fallback to official NOAA/WPC NWS_HeatRisk ImageServer if gridpoints omitted heatRisk
    if max_hr.is_none() {
        let geom = serde_json::json!({
            "x": loc.lon,
            "y": loc.lat,
            "spatialReference": {"wkid": 4326}
        })
        .to_string();
        if let Ok(r) = client
            .get("https://mapservices.weather.noaa.gov/experimental/rest/services/NWS_HeatRisk/ImageServer/identify")
            .query(&[
                ("geometry", geom.as_str()),
                ("geometryType", "esriGeometryPoint"),
                ("returnGeometry", "false"),
                ("returnCatalogItems", "false"),
                ("f", "json"),
            ])
            .header("User-Agent", user_agent)
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
        {
            if let Ok(v) = r.json::<Value>().await {
                if let Some(lv) = v
                    .get("value")
                    .and_then(|x| x.as_str())
                    .and_then(|s| s.trim().parse::<u8>().ok())
                {
                    max_hr = Some(lv.min(4));
                }
            }
        }
    }

    // Current direct-sunlight NDFD WBGT (used only as fallback when physical Liljegren solver lacks inputs)
    let wbgt_now_end = now + ChronoDuration::minutes(90);
    let wbgt_near_end = now + ChronoDuration::hours(3);
    let wbgt_is_degf = props
        .pointer("/wetBulbGlobeTemperature/uom")
        .and_then(|v| v.as_str())
        .map(|u| u.contains("degF"))
        .unwrap_or(false);
    let mut current_wbgt_f: Option<f64> = None;
    let mut near_wbgt_f: Option<f64> = None;
    if let Some(vals) = props
        .pointer("/wetBulbGlobeTemperature/values")
        .and_then(|v| v.as_array())
    {
        for entry in vals {
            let Some(raw_v) = entry.get("value").and_then(|v| v.as_f64()).filter(|v| v.is_finite()) else {
                continue;
            };
            let vt = entry.get("validTime").and_then(|v| v.as_str()).unwrap_or("");
            let deg_f = if wbgt_is_degf { raw_v } else { raw_v * 9.0 / 5.0 + 32.0 };
            let f = (deg_f * 10.0).round() / 10.0;
            if current_wbgt_f.is_none() && interval_overlaps(vt, now, wbgt_now_end) {
                current_wbgt_f = Some(f);
            } else if near_wbgt_f.is_none() && interval_overlaps(vt, now, wbgt_near_end) {
                near_wbgt_f = Some(f);
            }
        }
    }
    let peak_wbgt_f = current_wbgt_f.or(near_wbgt_f);

    let heat_risk_7d: Vec<crate::models::HeatRiskDay> = hr_by_day
        .into_iter()
        .take(7)
        .map(|(date, level)| crate::models::HeatRiskDay {
            date,
            level,
            label: heat_risk_label(level).to_string(),
        })
        .collect();

    let hr_lbl = max_hr.map(|l| heat_risk_label(l).to_string());
    let out = NwsHeatWbgtBundle {
        heat_risk_level: max_hr,
        heat_risk_label: hr_lbl,
        ndfd_wbgt_f: peak_wbgt_f,
        heat_risk_7d,
    };
    cache.set(&key, &out, 7200);
    Some(out)
}

pub fn degrees_to_cardinal(deg: f64) -> String {
    const DIRS: [&str; 16] = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW",
        "NW", "NNW",
    ];
    let norm = if deg.is_finite() {
        (deg + 11.25).rem_euclid(360.0)
    } else {
        0.0
    };
    let idx = (norm / 22.5).floor() as usize % 16;
    DIRS[idx].to_string()
}

pub fn infer_precip_type(desc: &str) -> String {
    let lc = desc.to_lowercase();
    if lc.contains("freezing rain") || lc.contains("ice") {
        "Freezing Rain".into()
    } else if lc.contains("sleet") || lc.contains("pellets") {
        "Sleet".into()
    } else if lc.contains("snow") || lc.contains("flurr") {
        "Snow".into()
    } else if lc.contains("thunder") || lc.contains("storm") {
        "Thunderstorms".into()
    } else if lc.contains("rain") || lc.contains("shower") || lc.contains("drizzle") {
        "Rain".into()
    } else {
        "None".into()
    }
}

pub fn condition_to_icon(desc: &str) -> String {
    let lc = desc.to_lowercase();
    if lc.contains("thunder") || lc.contains("storm") {
        "storm".into()
    } else if lc.contains("freezing") || lc.contains("sleet") {
        "ice".into()
    } else if lc.contains("snow") {
        "snow".into()
    } else if lc.contains("rain") || lc.contains("shower") || lc.contains("drizzle") {
        "rain".into()
    } else if lc.contains("fog") || lc.contains("mist") || lc.contains("haze") {
        "fog".into()
    } else if lc.contains("overcast") || lc.contains("mostly cloudy") || lc.contains("cloudy") {
        "cloudy".into()
    } else if lc.contains("partly") {
        "partly-cloudy".into()
    } else {
        "clear".into()
    }
}

#[cfg(test)]
mod alert_matching_tests {
    use super::*;

    #[test]
    fn rejects_city_vs_county_and_cross_state_collisions() {
        // Benton (Saline Co) must NOT match Benton County, AR
        assert!(!alert_matches_location(
            "Benton, AR",
            "NWS Tulsa OK",
            &["ARC007".into()],
            "Saline",
            "AR",
            "Benton",
            "LZK"
        ));
        // Searcy (White Co) must NOT match Searcy County, AR
        assert!(!alert_matches_location(
            "Searcy, AR",
            "NWS Little Rock AR",
            &["ARC129".into()],
            "White",
            "AR",
            "Searcy",
            "LZK"
        ));
        // Union Parish, LA must NOT match Union County, AR
        assert!(!alert_matches_location(
            "Union, LA",
            "NWS Shreveport LA",
            &["LAC111".into()],
            "Union",
            "AR",
            "El Dorado",
            "SHV"
        ));
        // Washington Co, OK (unqualified areaDesc, OKC147 UGC) must NOT match Washington Co, AR
        assert!(!alert_matches_location(
            "Washington; Osage",
            "NWS Tulsa OK",
            &["OKC147".into(), "OKC113".into()],
            "Washington",
            "AR",
            "Fayetteville",
            "TSA"
        ));
    }

    #[test]
    fn rejects_river_and_mountain_false_positives() {
        assert!(!alert_matches_location(
            "White River at Newport, AR",
            "NWS Little Rock AR",
            &["ARC067".into()],
            "White",
            "AR",
            "Beebe",
            "LZK"
        ));
        assert!(!alert_matches_location(
            "Arkansas River at Van Buren, AR",
            "NWS Tulsa OK",
            &["ARC033".into()],
            "Arkansas",
            "AR",
            "Stuttgart",
            "LZK"
        ));
        assert!(!alert_matches_location(
            "Ouachita Mountains, AR",
            "NWS Little Rock AR",
            &["ARZ040".into()],
            "Ouachita",
            "AR",
            "Camden",
            "SHV"
        ));
    }

    #[test]
    fn matches_directional_elevation_zones_parishes_and_iem_backup() {
        assert!(alert_matches_location(
            "Northern White, AR",
            "NWS Little Rock AR",
            &["ARZ033".into()],
            "White",
            "AR",
            "Beebe",
            "LZK"
        ));
        assert!(alert_matches_location(
            "Eastern, Central, and Southern Searcy County Higher Elevations",
            "NWS Little Rock AR",
            &["ARZ112".into()],
            "Searcy",
            "AR",
            "Marshall",
            "LZK"
        ));
        assert!(alert_matches_location(
            "St. Francis, AR",
            "NWS Memphis TN",
            &["ARC123".into()],
            "Saint Francis",
            "AR",
            "Forrest City",
            "MEG"
        ));
        assert!(alert_matches_location(
            "Caddo Parish, LA",
            "NWS Shreveport LA",
            &["LAC017".into()],
            "Caddo",
            "LA",
            "Shreveport",
            "SHV"
        ));
        assert!(alert_matches_location(
            "NWS LZK Forecast Area (via IEM Backup Mirror)",
            "NWS LZK (IEM Backup)",
            &[],
            "White",
            "AR",
            "Beebe",
            "LZK"
        ));
    }

    #[test]
    fn pip_resolves_exact_arkansas_county() {
        assert_eq!(resolve_ar_county_pip(35.07, -91.89).as_deref(), Some("White"));
        assert_eq!(resolve_ar_county_pip(34.7465, -92.2896).as_deref(), Some("Pulaski"));
        assert_eq!(resolve_ar_county_pip(36.0626, -94.1574).as_deref(), Some("Washington"));
    }

    #[test]
    fn warning_buffer_matches_exact_20_mile_arkansas_border() {
        // Inside Arkansas
        assert!(point_in_ar_20mi_warning_buffer(34.7465, -92.2896)); // Little Rock
        assert!(point_in_ar_20mi_warning_buffer(35.3859, -94.3985)); // Fort Smith
        // Within 20 miles of the Arkansas border (carry-over warning zone)
        assert!(point_in_ar_20mi_warning_buffer(35.1495, -90.0490)); // Memphis, TN (~1 mi)
        assert!(point_in_ar_20mi_warning_buffer(33.4251, -94.0477)); // Texarkana, TX (0 mi)
        assert!(point_in_ar_20mi_warning_buffer(35.4604, -94.7875)); // Sallisaw, OK (~18 mi W of AR line)
        assert!(point_in_ar_20mi_warning_buffer(36.6437, -93.2185)); // Branson, MO (~10 mi N of AR line)
        assert!(point_in_ar_20mi_warning_buffer(34.9889, -90.0126)); // Southaven, MS (~15 mi E of AR line)
        assert!(point_in_ar_20mi_warning_buffer(32.9057, -93.6974)); // Plain Dealing, LA (~8 mi S of AR line)
        // Beyond 20 miles from Arkansas (must NOT trigger Arkansas border warnings!)
        assert!(!point_in_ar_20mi_warning_buffer(36.1540, -95.9928)); // Tulsa, OK (~85 mi)
        assert!(!point_in_ar_20mi_warning_buffer(35.7479, -95.3697)); // Muskogee, OK (~48 mi)
        assert!(!point_in_ar_20mi_warning_buffer(32.5252, -93.7502)); // Shreveport, LA (~34 mi)
        assert!(!point_in_ar_20mi_warning_buffer(32.5093, -92.1193)); // Monroe, LA (~35 mi)
        assert!(!point_in_ar_20mi_warning_buffer(37.2090, -93.2923)); // Springfield, MO (~49 mi)
        assert!(!point_in_ar_20mi_warning_buffer(34.2576, -88.7034)); // Tupelo, MS (~105 mi)
        assert!(!point_in_ar_20mi_warning_buffer(35.6145, -88.8139)); // Jackson, TN (~65 mi)
        assert!(!point_in_ar_20mi_warning_buffer(37.0834, -88.6000)); // Paducah, KY (~100 mi)
    }

    #[test]
    fn local_station_parser_and_url_guard_enforce_strict_safety() {
        assert!(crate::config::is_allowed_local_station_url("http://192.168.1.47:8091/api/v1/current"));
        assert!(crate::config::is_allowed_local_station_url("http://127.0.0.1:8091/api/v1/current"));
        assert!(!crate::config::is_allowed_local_station_url("https://evil.example.com/api"));
        assert!(!crate::config::is_allowed_local_station_url("http://8.8.8.8:8091/api"));

        let ok_payload = serde_json::json!({
            "observed_at_utc": "2026-12-29T05:30:00Z",
            "qc": { "status": "ok", "data_stopped": false, "stale": false },
            "temperature": { "outdoor": 41.8, "dewpoint": 33.6 },
            "humidity": { "outdoor": 73, "outdoor_precise": 72.6 },
            "pressure": { "current": 30.046 }
        });
        let obs = parse_local_hub_observation(&ok_payload).expect("valid local hub obs");
        assert_eq!(obs.temp_f, Some(41.8));
        assert_eq!(obs.dewpoint_f, Some(33.6));
        assert_eq!(obs.humidity_pct, Some(73));
        assert_eq!(obs.pressure_inhg, Some(30.046));
        assert!(obs.wind_mph.is_none());

        let offline_payload = serde_json::json!({
            "observed_at_utc": "2026-12-29T05:30:00Z",
            "qc": { "status": "offline", "data_stopped": true, "stale": false },
            "temperature": { "outdoor": 41.8, "dewpoint": 33.6 }
        });
        assert!(parse_local_hub_observation(&offline_payload).is_none());
    }

    #[test]
    fn local_station_obeys_same_6_gate_qc_and_rejects_outliers() {
        let now_ts = 1_798_522_200_i64; // 2026-12-29T05:30:00Z
        let iso = "2026-12-29T05:29:00Z".to_string();
        let mk_faa = |id: &str, lat: f64, lon: f64, t: f64, d: f64| DomainStationObs {
            station_id: id.to_string(),
            lat,
            lon,
            kind: StationKind::FaaAsos,
            obs: NwsObs {
                temp_f: Some(t),
                dewpoint_f: Some(d),
                humidity_pct: Some(72),
                wind_mph: Some(4.0),
                wind_dir: Some("S".into()),
                description: Some("Clear".into()),
                observed_at: Some(iso.clone()),
                pressure_inhg: Some(30.05),
                ..Default::default()
            },
        };
        let faa_mesh = vec![
            mk_faa("KSRC", 35.211, -91.737, 41.0, 33.0),
            mk_faa("KLRF", 34.917, -92.150, 42.0, 34.0),
            mk_faa("KORK", 34.833, -92.259, 42.5, 34.0),
        ];

        // Realistic station reading passes all 6 gates
        let good = DomainStationObs {
            station_id: "HWN01".to_string(),
            lat: 35.193,
            lon: -91.926,
            kind: StationKind::CitizenCwop,
            obs: NwsObs {
                temp_f: Some(41.8),
                dewpoint_f: Some(33.6),
                humidity_pct: Some(73),
                wind_mph: None,
                wind_dir: None,
                description: None,
                observed_at: Some(iso.clone()),
                pressure_inhg: Some(30.046),
                ..Default::default()
            },
        };
        assert!(qc_validate_citizen_obs_reason(&good, &faa_mesh, Some(42.0), now_ts).is_ok());

        // Sun-baked / drifted +15°F reading from the exact same station MUST fail Gate 3
        let mut bad = good.clone();
        bad.obs.temp_f = Some(57.0);
        assert!(qc_validate_citizen_obs_reason(&bad, &faa_mesh, Some(42.0), now_ts).is_err());
    }

    #[test]
    fn iem_fzfg_parser_rejects_vicinity_shallow_snow_and_warm_false_positives() {
        // Real METAR FZFG at 29°F with 0.25 mi visibility -> freezing_fog=true, desc="Freezing Fog"
        let real = serde_json::json!({"vsby": 0.25, "wxcodes": ["FZFG"]});
        let (vis, fzfg, obstr, desc) = parse_iem_vis_and_fzfg(&real, Some(29.0));
        assert_eq!(vis, Some(0.25));
        assert!(fzfg);
        assert!(!obstr);
        assert_eq!(desc.as_deref(), Some("Freezing Fog"));

        // Vicinity VCFZFG & shallow ground fog MIFG MUST NOT trigger live freezing_fog
        let vic = serde_json::json!({"vsby": 6.0, "wxcodes": ["VCFZFG"]});
        assert!(!parse_iem_vis_and_fzfg(&vic, Some(29.0)).1);
        let shallow = serde_json::json!({"vsby": 4.0, "wxcodes": ["MIFG"]});
        assert!(!parse_iem_vis_and_fzfg(&shallow, Some(29.0)).1);

        // Active snowstorm + fog at 28°F MUST set has_precip_or_obstruction=true and freezing_fog=false
        let snow_fg = serde_json::json!({"vsby": 0.5, "wxcodes": ["-SN", "FG"]});
        let (_, fz_sn, ob_sn, desc_sn) = parse_iem_vis_and_fzfg(&snow_fg, Some(28.0));
        assert!(!fz_sn);
        assert!(ob_sn);
        assert!(desc_sn.is_none());

        // Smoke/haze obstruction at 30°F MUST flag has_precip_or_obstruction=true and freezing_fog=false
        let smoke = serde_json::json!({"vsby": 1.5, "wxcodes": ["FU", "HZ"]});
        let (_, fz_smk, ob_smk, _) = parse_iem_vis_and_fzfg(&smoke, Some(30.0));
        assert!(!fz_smk);
        assert!(ob_smk);

        // Warm FZFG typo at 42°F MUST be rejected by temperature sanity guard
        let warm = serde_json::json!({"vsby": 0.5, "wxcodes": ["FZFG"]});
        assert!(!parse_iem_vis_and_fzfg(&warm, Some(42.0)).1);
    }
}
