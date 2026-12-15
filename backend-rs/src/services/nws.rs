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

/// Resolves any clicked (lat, lon) inside the Arkansas + 50-mile domain to its exact
/// city/town, state, county, WFO, and nearest ASOS station using official NWS /points metadata.
/// Snaps arbitrary map clicks to a 0.05° (~3.5 mile) grid and caches results for 7 days
/// so repeated clicks across the same town never hammer api.weather.gov.
pub async fn resolve_point_location(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    lat: f64,
    lon: f64,
) -> LocationSpec {
    let nearest = nearest_location(lat, lon);
    // Snap to 0.05° (~3.5 mile) grid so nearby clicks share both /points metadata and model forecasts
    let snapped_lat = (lat * 20.0).round() / 20.0;
    let snapped_lon = (lon * 20.0).round() / 20.0;
    let id = format!("pt-{:.2}-{:.2}", snapped_lat, snapped_lon);
    let cache_key = format!("nws_pt_loc:v1:{}", id);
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
            .send()
            .await
        {
            if let Ok(resp) = rate_limit::check_response("nws", resp, 300, 3600) {
                if let Ok(val) = resp.json::<Value>().await {
                    let props = val.get("properties").cloned().unwrap_or(Value::Null);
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

                    let resolved = LocationSpec {
                        id,
                        name: city,
                        state: state.clone(),
                        county: nearest.county,
                        lat: snapped_lat,
                        lon: snapped_lon,
                        wfo,
                        asos_station: nearest.asos_station,
                        in_arkansas: in_ar,
                        region: if in_ar {
                            format!("Point Forecast ({:.2}°N, {:.2}°W)", snapped_lat, snapped_lon.abs())
                        } else {
                            format!("50mi Buffer ({})", state)
                        },
                    };
                    cache.set(&cache_key, &resolved, 604_800); // 7-day static GIS cache
                    return resolved;
                }
            }
        }
    }

    LocationSpec {
        id,
        name: format!("Near {}", nearest.name),
        state: nearest.state,
        county: nearest.county,
        lat: snapped_lat,
        lon: snapped_lon,
        wfo: nearest.wfo,
        asos_station: nearest.asos_station,
        in_arkansas: nearest.in_arkansas,
        region: format!("Point Forecast ({:.2}°N, {:.2}°W)", snapped_lat, snapped_lon.abs()),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NwsObs {
    pub temp_f: Option<f64>,
    pub dewpoint_f: Option<f64>,
    pub humidity_pct: Option<u8>,
    pub wind_mph: Option<f64>,
    pub wind_dir: Option<String>,
    pub description: Option<String>,
    pub observed_at: Option<String>,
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

    let county_lc = loc.county.to_lowercase();
    let city_lc = loc.name.to_lowercase();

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

        // Include if geometry intersects AR + 50-mile bbox, OR issued by one of the 7 domain WFOs
        let geom_in_domain = feat
            .get("geometry")
            .map(geometry_intersects_domain)
            .unwrap_or(false);
        let wfo_in_domain = domain_wfos.iter().any(|w| sender.contains(w));
        let ar_mentioned = area_desc.contains("AR") || sender.contains("Little Rock");

        if !(geom_in_domain || wfo_in_domain || ar_mentioned) {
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

        let area_lc = area_desc.to_lowercase();
        let local_match = area_lc.contains(&county_lc) || area_lc.contains(&city_lc);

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

    let domain_wfo_codes = ["LZK", "TSA", "MEG", "SHV", "JAN", "SGF", "PAH"];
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

        if !(geom_in_domain || domain_wfo_codes.iter().any(|c| *c == wfo)) {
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
        });
    }

    Ok(alerts)
}

fn geometry_intersects_domain(geom: &Value) -> bool {
    let Some(coords) = geom.get("coordinates") else {
        return false;
    };
    fn walk(v: &Value) -> bool {
        if let Some(arr) = v.as_array() {
            if arr.len() >= 2 && arr[0].is_f64() && arr[1].is_f64() {
                let lon = arr[0].as_f64().unwrap_or(0.0);
                let lat = arr[1].as_f64().unwrap_or(0.0);
                return point_in_domain_bbox(lat, lon);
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
    let dewpoint_f = row.get("dwpf").and_then(|v| v.as_f64());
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

    if temp_f.is_none() && observed_at.is_none() {
        return None;
    }

    Some(NwsObs {
        temp_f,
        dewpoint_f,
        humidity_pct,
        wind_mph,
        wind_dir,
        description: sky,
        observed_at,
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

async fn fetch_nws_station_obs_raw(
    client: &Client,
    user_agent: &str,
    station: &str,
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
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await?;
    let val: Value = rate_limit::check_response("nws", raw_resp, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let props = val.get("properties").cloned().unwrap_or(Value::Null);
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

    Ok(NwsObs {
        temp_f: temp_c.map(|c| c * 9.0 / 5.0 + 32.0),
        dewpoint_f: dew_c.map(|c| c * 9.0 / 5.0 + 32.0),
        humidity_pct: rh,
        wind_mph,
        wind_dir: wind_deg.map(degrees_to_cardinal),
        description: props
            .get("textDescription")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string()),
        observed_at: props
            .get("timestamp")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
    })
}

pub async fn fetch_latest_obs(
    client: &Client,
    user_agent: &str,
    station: &str,
) -> Result<NwsObs> {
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
        .ok_or_else(|| anyhow::anyhow!("No AFD found for {}", wfo))?;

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

    let text = prod
        .get("productText")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();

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
        .ok_or_else(|| anyhow::anyhow!("NWS missing forecast URL"))?;
    let hourly_url = pt
        .pointer("/properties/forecastHourly")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("NWS missing forecastHourly URL"))?;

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
            (temp1 + 10, temp1, pop1)
        };

        let day_solar = solar::sunrise_sunset_for_str(loc.lat, loc.lon, &date);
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
            precip_type: infer_precip_type(&short_fc),
            humidity_min_pct: 45,
            humidity_max_pct: 80,
            uv_index_max: None,
            sunrise: day_solar.as_ref().map(|s| s.sunrise_label.clone()),
            sunset: day_solar.as_ref().map(|s| s.sunset_label.clone()),
            special_events: vec![],
            confidence_pct: 75,
        });
    }

    let hr_periods = hr_val
        .pointer("/properties/periods")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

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
            .and_then(|o| o.observed_at)
            .or_else(|| Some(Utc::now().to_rfc3339())),
        heat_risk_level: None,
        heat_risk_label: None,
        wbgt_f: None,
    };

    let today_date = Utc::now().format("%Y-%m-%d").to_string();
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

    // Apply damped live ASOS bias correction + 30-day adaptive station diurnal correction
    let live_corr = live_bias_f.unwrap_or(0.0).clamp(-4.0, 4.0) * 0.45;
    let hi_corr = (live_corr * 0.5 + adaptive.high_bias_corr_f).round() as i32;
    let lo_corr = (live_corr * 0.5 + adaptive.low_bias_corr_f).round() as i32;

    today.high_min_f -= hi_corr;
    today.high_max_f -= hi_corr;
    today.low_min_f -= lo_corr;
    today.low_max_f -= lo_corr;
    for d in &mut weekly {
        d.high_min_f -= hi_corr;
        d.high_max_f -= hi_corr;
        d.low_min_f -= lo_corr;
        d.low_max_f -= lo_corr;
    }
    let hr_corr = live_corr.round() as i32;
    for (idx, h) in hourly.iter_mut().enumerate() {
        let decay = if idx < 6 { hr_corr } else { (hr_corr as f64 * 0.5).round() as i32 };
        h.temp_min_f -= decay;
        h.temp_max_f -= decay;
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
        storm_arrival: storm_hours.first().cloned(),
        storm_end: storm_hours.last().cloned(),
        ensemble_member_count: 0,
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
    let Some(values) = prop
        .and_then(|p| p.get("values"))
        .and_then(|v| v.as_array())
    else {
        return 0.0;
    };
    let cutoff = now + ChronoDuration::hours(max_hours);
    let mut sum_mm = 0.0_f64;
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
        let start_str = vt.split('/').next().unwrap_or(vt);
        if let Ok(dt) = DateTime::parse_from_rfc3339(start_str) {
            let utc_dt = dt.with_timezone(&Utc);
            if utc_dt >= now - ChronoDuration::hours(6) && utc_dt < cutoff {
                sum_mm += val;
            }
        }
    }
    sum_mm / 25.4 // mm -> inches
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
                        .and_then(|v| v.as_str())?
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
        let prob_pct = (pop_acc / w_sum).round().clamp(0.0, 100.0) as u8;

        let selected = match precip_type {
            "rain" => tot_rain,
            "snow" => tot_snow,
            "ice" => tot_ice,
            "sleet" => (tot_ice * 0.6 + tot_snow * 0.2).max(0.0),
            _ => tot_all,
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

        if ml_max > max_likely {
            max_likely = ml_max;
        }
        if wc_max > max_worst {
            max_worst = wc_max;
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

/// Fetches official NWS/CDC HeatRisk (0..=4) and Direct-Sunlight Wet Bulb Globe Temperature (°F)
/// from `api.weather.gov/gridpoints` (2-hour cached per location; zero API keys).
pub async fn fetch_nws_heat_wbgt(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    loc: &LocationSpec,
) -> Option<(Option<u8>, Option<String>, Option<f64>)> {
    let key = format!("nws_heat_wbgt:v1:{}", loc.id);
    if let Some(cached) = cache.get_fresh::<(Option<u8>, Option<String>, Option<f64>)>(&key) {
        return Some(cached);
    }
    if rate_limit::is_cooling_down("nws") {
        return cache.get_stale::<(Option<u8>, Option<String>, Option<f64>)>(&key);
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
            .and_then(|x| x.as_str())?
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

    // Peak NWS HeatRisk (0..=4) over next 24h
    let mut max_hr: Option<u8> = None;
    if let Some(vals) = props.pointer("/heatRisk/values").and_then(|v| v.as_array()) {
        for entry in vals {
            let Some(val) = entry.get("value").and_then(|v| v.as_u64()) else {
                continue;
            };
            let vt = entry.get("validTime").and_then(|v| v.as_str()).unwrap_or("");
            let start = vt.split('/').next().unwrap_or(vt);
            let within = DateTime::parse_from_rfc3339(start)
                .map(|dt| dt.with_timezone(&Utc) < cutoff)
                .unwrap_or(true);
            if within {
                let lv = val.min(4) as u8;
                max_hr = Some(max_hr.map(|p| p.max(lv)).unwrap_or(lv));
            }
        }
    }

    // Current / peak direct-sunlight WBGT (°C -> °F) over next 12h
    let wbgt_cutoff = now + ChronoDuration::hours(12);
    let mut peak_wbgt_f: Option<f64> = None;
    if let Some(vals) = props
        .pointer("/wetBulbGlobeTemperature/values")
        .and_then(|v| v.as_array())
    {
        for entry in vals {
            let Some(c) = entry.get("value").and_then(|v| v.as_f64()) else {
                continue;
            };
            let vt = entry.get("validTime").and_then(|v| v.as_str()).unwrap_or("");
            let start = vt.split('/').next().unwrap_or(vt);
            let within = DateTime::parse_from_rfc3339(start)
                .map(|dt| dt.with_timezone(&Utc) < wbgt_cutoff)
                .unwrap_or(true);
            if within {
                let f = ((c * 9.0 / 5.0 + 32.0) * 10.0).round() / 10.0;
                peak_wbgt_f = Some(peak_wbgt_f.map(|p| p.max(f)).unwrap_or(f));
            }
        }
    }

    let hr_lbl = max_hr.map(|l| heat_risk_label(l).to_string());
    let out = (max_hr, hr_lbl, peak_wbgt_f);
    cache.set(&key, &out, 7200);
    Some(out)
}

pub fn degrees_to_cardinal(deg: f64) -> String {
    const DIRS: [&str; 16] = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW",
        "NW", "NNW",
    ];
    let idx = (((deg + 11.25) % 360.0) / 22.5) as usize % 16;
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
