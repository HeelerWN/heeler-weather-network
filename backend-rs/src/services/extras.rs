use crate::cache::CacheStore;
use crate::config::point_in_domain_bbox;
use crate::models::{
    AirQualityResponse, RiverGauge, RiversResponse, StormReport, StormReportsResponse,
};
use anyhow::Result;
use chrono::Utc;
use reqwest::Client;
use serde_json::Value;

/// Parses NOAA SPC live daily Local Storm Reports (today_torn.csv, today_wind.csv, today_hail.csv)
/// filtered strictly to the Arkansas + 50-mile border domain.
pub async fn fetch_spc_storm_reports(
    client: &Client,
    user_agent: &str,
) -> Result<StormReportsResponse> {
    let urls = [
        ("tornado", "https://www.spc.noaa.gov/climo/reports/today_torn.csv"),
        ("hail", "https://www.spc.noaa.gov/climo/reports/today_hail.csv"),
        ("wind", "https://www.spc.noaa.gov/climo/reports/today_wind.csv"),
    ];

    let (torn_res, hail_res, wind_res) = tokio::join!(
        fetch_text(client, user_agent, urls[0].1),
        fetch_text(client, user_agent, urls[1].1),
        fetch_text(client, user_agent, urls[2].1),
    );

    if torn_res.is_err() && hail_res.is_err() && wind_res.is_err() {
        return Err(anyhow::anyhow!("All SPC live storm report CSV feeds unavailable"));
    }

    let mut reports = Vec::new();
    if let Ok(csv) = torn_res {
        parse_spc_csv(&csv, "tornado", &mut reports);
    }
    if let Ok(csv) = hail_res {
        parse_spc_csv(&csv, "hail", &mut reports);
    }
    if let Ok(csv) = wind_res {
        parse_spc_csv(&csv, "wind", &mut reports);
    }

    let tornado_count = reports.iter().filter(|r| r.report_type == "tornado").count();
    let hail_count = reports.iter().filter(|r| r.report_type == "hail").count();
    let wind_count = reports.iter().filter(|r| r.report_type == "wind").count();

    Ok(StormReportsResponse {
        fetched_at: Utc::now().to_rfc3339(),
        tornado_count,
        hail_count,
        wind_count,
        reports,
    })
}

async fn fetch_text(client: &Client, user_agent: &str, url: &str) -> Result<String> {
    crate::services::rate_limit::check_or_err("spc")?;
    let raw_resp = client
        .get(url)
        .header("User-Agent", user_agent)
        .send()
        .await?;
    let txt = crate::services::rate_limit::check_response("spc", raw_resp, 300, 3600)?
        .error_for_status()?
        .text()
        .await?;
    Ok(txt)
}

/// RFC-4180 quote-aware CSV splitter for SPC storm report rows (handles commas inside quoted Location/Comments).
fn split_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::with_capacity(8);
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' && cur.is_empty() {
            in_quotes = true;
        } else if c == ',' && fields.len() < 7 {
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    fields.push(cur);
    fields
}

fn parse_spc_csv(csv: &str, kind: &str, out: &mut Vec<StormReport>) {
    for (idx, line) in csv.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        // SPC CSV has 8 fields where Location or Comments may be quoted or contain commas
        let parts = split_csv_line(line);
        if parts.len() < 7 {
            continue;
        }
        let Ok(lat) = parts[5].trim().parse::<f64>() else {
            continue;
        };
        let Ok(lon) = parts[6].trim().parse::<f64>() else {
            continue;
        };
        if !point_in_domain_bbox(lat, lon) {
            continue;
        }

        let raw_time = parts[0].trim();
        let time_utc = if raw_time.len() == 4 && raw_time.bytes().all(|b| b.is_ascii_digit()) {
            format!("{}:{}Z", &raw_time[0..2], &raw_time[2..4])
        } else {
            raw_time.to_string()
        };

        let raw_mag = parts[1].trim();
        let magnitude = match kind {
            "tornado" => {
                if raw_mag.eq_ignore_ascii_case("UNK") || raw_mag.is_empty() {
                    "Tornado".into()
                } else {
                    format!("EF-{}", raw_mag)
                }
            }
            "hail" => {
                if let Ok(hundredths) = raw_mag.parse::<f64>() {
                    if hundredths.is_finite() && hundredths > 0.0 {
                        format!("{:.2}\" hail", hundredths / 100.0)
                    } else {
                        "Hail".into()
                    }
                } else {
                    "Hail".into()
                }
            }
            "wind" => {
                if let Ok(mph) = raw_mag.parse::<i32>() {
                    format!("{} mph", mph)
                } else {
                    "Wind Damage".into()
                }
            }
            _ => raw_mag.to_string(),
        };

        out.push(StormReport {
            report_type: kind.to_string(),
            time_utc,
            magnitude,
            location: parts[2].trim().to_string(),
            county: parts[3].trim().to_string(),
            state: parts[4].trim().to_string(),
            lat,
            lon,
            comments: parts.get(7).map(|s| s.trim().to_string()).unwrap_or_default(),
        });
    }
}

fn flood_rank(cat: &str) -> u8 {
    match cat {
        "major" => 0,
        "moderate" => 1,
        "minor" => 2,
        "action" => 3,
        "no_flooding" => 4,
        _ => 5,
    }
}

/// Fetches live public-domain NOAA National Water Prediction Service (NWPS) river & flood gauges
/// across the entire State of Arkansas + 50-mile border buffer.
pub async fn fetch_nwps_river_gauges(
    client: &Client,
    user_agent: &str,
) -> Result<RiversResponse> {
    crate::services::rate_limit::check_or_err("nwps")?;
    let url = "https://api.water.noaa.gov/nwps/v1/gauges?bbox.xmin=-95.52&bbox.ymin=32.29&bbox.xmax=-88.79&bbox.ymax=37.21&srid=EPSG_4326";
    let raw_resp = client
        .get(url)
        .header("User-Agent", user_agent)
        .send()
        .await?;
    let val: Value = crate::services::rate_limit::check_response("nwps", raw_resp, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let raw_gauges = val
        .get("gauges")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut all_valid = Vec::new();
    let mut major_count = 0usize;
    let mut moderate_count = 0usize;
    let mut minor_count = 0usize;
    let mut action_count = 0usize;

    for g in raw_gauges {
        let Some(lid) = g.get("lid").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(lat) = g.get("latitude").and_then(|v| v.as_f64()) else {
            continue;
        };
        let Some(lon) = g.get("longitude").and_then(|v| v.as_f64()) else {
            continue;
        };
        if !point_in_domain_bbox(lat, lon) {
            continue;
        }
        let state = g
            .pointer("/state/abbreviation")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let obs_val = g
            .pointer("/status/observed/primary")
            .and_then(|v| v.as_f64())
            .filter(|v| *v > -900.0);
        let obs_cat = g
            .pointer("/status/observed/floodCategory")
            .and_then(|v| v.as_str())
            .unwrap_or("not_defined")
            .to_string();
        let obs_unit = g
            .pointer("/status/observed/primaryUnit")
            .and_then(|v| v.as_str())
            .unwrap_or("ft")
            .to_string();
        let obs_time = g
            .pointer("/status/observed/validTime")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty() && !s.starts_with("0001"))
            .map(|s| s.to_string());

        let fc_val = g
            .pointer("/status/forecast/primary")
            .and_then(|v| v.as_f64())
            .filter(|v| *v > -900.0);
        let fc_cat = g
            .pointer("/status/forecast/floodCategory")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty() && *s != "obs_not_current" && *s != "fcst_not_current")
            .map(|s| s.to_string());
        let fc_time = g
            .pointer("/status/forecast/validTime")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty() && !s.starts_with("0001"))
            .map(|s| s.to_string());

        if obs_val.is_none() && fc_val.is_none() {
            continue;
        }

        // Count based on worst of observed or forecast category
        let eff_cat = match fc_cat.as_deref() {
            Some(fc) if flood_rank(fc) < flood_rank(&obs_cat) => fc,
            _ => obs_cat.as_str(),
        };
        match eff_cat {
            "major" => major_count += 1,
            "moderate" => moderate_count += 1,
            "minor" => minor_count += 1,
            "action" => action_count += 1,
            _ => {}
        }

        all_valid.push(RiverGauge {
            lid: lid.to_string(),
            name: g
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or(lid)
                .to_string(),
            state,
            lat,
            lon,
            observed_ft: obs_val.map(|v| (v * 100.0).round() / 100.0),
            observed_unit: obs_unit,
            observed_category: obs_cat,
            observed_time: obs_time,
            forecast_ft: fc_val.map(|v| (v * 100.0).round() / 100.0),
            forecast_category: fc_cat,
            forecast_time: fc_time,
            rfc: g
                .pointer("/rfc/abbreviation")
                .and_then(|v| v.as_str())
                .unwrap_or("LMRFC")
                .to_string(),
            detail_url: format!("https://water.noaa.gov/gauges/{}", lid.to_lowercase()),
        });
    }

    let total_monitored = all_valid.len();

    // Sort: flooding/action gauges first, then AR official forecast gauges, then other AR gauges
    all_valid.sort_by_key(|g| {
        let worst_rank = g
            .forecast_category
            .as_deref()
            .map(flood_rank)
            .unwrap_or(9)
            .min(flood_rank(&g.observed_category));
        let in_ar_rank = if g.state == "AR" { 0u8 } else { 1u8 };
        let has_fcst_rank = if g.forecast_ft.is_some() { 0u8 } else { 1u8 };
        (worst_rank, in_ar_rank, has_fcst_rank)
    });

    // Keep ALL elevated/flooding gauges + up to 75 primary gauges so map stays super crisp & fast
    let mut trimmed = Vec::new();
    for g in all_valid {
        let elevated = flood_rank(&g.observed_category) <= 3
            || g.forecast_category
                .as_deref()
                .map(|c| flood_rank(c) <= 3)
                .unwrap_or(false);
        if elevated || trimmed.len() < 75 {
            trimmed.push(g);
        }
    }

    Ok(RiversResponse {
        fetched_at: Utc::now().to_rfc3339(),
        total_monitored,
        major_count,
        moderate_count,
        minor_count,
        action_count,
        gauges: trimmed,
        flash_hydro: None,
    })
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct AirNowAreaEntry {
    area_name: String,
    state: String,
    lat: f64,
    lon: f64,
    us_aqi: i32,
    parameter: String,
    observed_at: String,
    agency: String,
    priority: u8, // 3 = live observation (O), 2 = today forecast (F, seq 0), 1 = yesterday (Y)
}

fn aqi_band_meta(us_aqi: i32) -> (&'static str, &'static str, &'static str) {
    match us_aqi {
        0..=50 => (
            "Good",
            "#22c55e",
            "Clean air with little or no risk from smoke or ozone.",
        ),
        51..=100 => (
            "Moderate",
            "#eab308",
            "Acceptable air quality; unusually sensitive individuals should monitor outdoor exertion.",
        ),
        101..=150 => (
            "Unhealthy for Sensitive Groups",
            "#f97316",
            "Elevated smoke or ozone — people with asthma, heart, or lung conditions should reduce prolonged outdoor activity.",
        ),
        151..=200 => (
            "Unhealthy",
            "#ef4444",
            "Everyone may experience respiratory irritation; limit strenuous outdoor activity.",
        ),
        201..=300 => (
            "Very Unhealthy",
            "#a855f7",
            "Health alert — avoid prolonged outdoor exertion; keep windows closed.",
        ),
        _ => (
            "Hazardous",
            "#991b1b",
            "Emergency air quality conditions — stay indoors with filtered air.",
        ),
    }
}

fn parse_epa_airnow_reporting_areas(text: &str) -> Vec<AirNowAreaEntry> {
    const REGION_STATES: [&str; 7] = ["AR", "MO", "TN", "MS", "LA", "TX", "OK"];
    let mut by_area: std::collections::HashMap<String, AirNowAreaEntry> = std::collections::HashMap::new();

    for line in text.lines() {
        let cols: Vec<&str> = line.split('|').collect();
        if cols.len() < 14 {
            continue;
        }
        let state = cols[8].trim();
        if !REGION_STATES.contains(&state) {
            continue;
        }
        let Ok(lat) = cols[9].trim().parse::<f64>() else {
            continue;
        };
        let Ok(lon) = cols[10].trim().parse::<f64>() else {
            continue;
        };
        let Ok(aqi) = cols[12].trim().parse::<i32>() else {
            continue;
        };
        if !(0..=500).contains(&aqi) {
            continue;
        }
        // Only keep rows within a generous buffer around Arkansas
        if !(29.5..=39.5).contains(&lat) || !(-98.0..=-86.5).contains(&lon) {
            continue;
        }

        let data_type = cols[5].trim();
        let seq = cols[4].trim();
        let priority: u8 = match data_type {
            "O" => 3, // Live observation
            "F" if seq == "0" => 2, // Today forecast
            "Y" => 1,
            _ => continue,
        };

        let area_name = cols[7].trim().to_string();
        let parameter = cols[11].trim().to_string();
        let valid_date = cols[1].trim();
        let valid_time = cols[2].trim();
        let tz = cols[3].trim();
        let observed_at = if !valid_time.is_empty() {
            format!("{} {} {}", valid_date, valid_time, tz).trim().to_string()
        } else {
            format!("{} (EPA AirNow)", valid_date)
        };
        let agency = cols
            .get(16)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "U.S. EPA AirNow".to_string());

        let key = format!("{}|{}", area_name.to_lowercase(), state);
        let replace = match by_area.get(&key) {
            None => true,
            Some(prev) => priority > prev.priority || (priority == prev.priority && aqi > prev.us_aqi),
        };
        if replace {
            by_area.insert(
                key,
                AirNowAreaEntry {
                    area_name,
                    state: state.to_string(),
                    lat,
                    lon,
                    us_aqi: aqi,
                    parameter,
                    observed_at,
                    agency,
                    priority,
                },
            );
        }
    }

    by_area.into_values().collect()
}

async fn fetch_epa_airnow_aqi(
    client: &Client,
    cache: &CacheStore,
    lat: f64,
    lon: f64,
) -> Result<AirQualityResponse> {
    let raw_key = "epa_airnow_areas:v1";
    let areas: Vec<AirNowAreaEntry> = if let Some(cached) = cache.get_fresh::<Vec<AirNowAreaEntry>>(raw_key) {
        cached
    } else {
        crate::services::rate_limit::check_or_err("epa_airnow")?;
        let url = "https://s3-us-west-1.amazonaws.com/files.airnowtech.org/airnow/today/reportingarea.dat";
        match client
            .get(url)
            .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
            .timeout(std::time::Duration::from_secs(12))
            .send()
            .await
        {
            Ok(resp) => {
                let text = crate::services::rate_limit::check_response("epa_airnow", resp, 300, 3600)?
                    .error_for_status()?
                    .text()
                    .await?;
                let parsed = parse_epa_airnow_reporting_areas(&text);
                if !parsed.is_empty() {
                    cache.set(raw_key, &parsed, 1800); // 30-min shared Arkansas+region EPA AirNow cache
                    parsed
                } else if let Some(stale) = cache.get_stale::<Vec<AirNowAreaEntry>>(raw_key) {
                    stale
                } else {
                    return Err(anyhow::anyhow!("EPA AirNow returned no regional reporting areas"));
                }
            }
            Err(e) => {
                if let Some(stale) = cache.get_stale::<Vec<AirNowAreaEntry>>(raw_key) {
                    stale
                } else {
                    return Err(e.into());
                }
            }
        }
    };

    let cos_lat = lat.to_radians().cos();
    let best = areas
        .iter()
        .min_by(|a, b| {
            let da = ((a.lat - lat).powi(2) + ((a.lon - lon) * cos_lat).powi(2)).sqrt();
            let db = ((b.lat - lat).powi(2) + ((b.lon - lon) * cos_lat).powi(2)).sqrt();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .ok_or_else(|| anyhow::anyhow!("No nearby EPA AirNow station found"))?;

    let dist_mi = ((best.lat - lat).powi(2) + ((best.lon - lon) * cos_lat).powi(2)).sqrt() * 69.0;
    if dist_mi > 200.0 {
        return Err(anyhow::anyhow!("Nearest EPA AirNow area too far ({:.0} mi)", dist_mi));
    }

    let (category, color, base_note) = aqi_band_meta(best.us_aqi);
    let health_note = format!(
        "{} (Official {} · {}, {} · Primary: {})",
        base_note, best.agency, best.area_name, best.state, best.parameter
    );

    Ok(AirQualityResponse {
        lat,
        lon,
        us_aqi: best.us_aqi,
        category: category.into(),
        color: color.into(),
        pm2_5: None,
        pm10: None,
        ozone_ugm3: None,
        health_note,
        observed_at: best.observed_at.clone(),
    })
}

/// Fetches 60-minute cached US Air Quality Index (AQI):
/// - Tier 1 (Primary): Official U.S. EPA AirNow / Arkansas DEQ ground monitors (zero quota, zero key)
/// - Tier 2 (Backup): Open-Meteo CAMS Air Quality model
pub async fn fetch_air_quality(
    client: &Client,
    cache: &CacheStore,
    lat: f64,
    lon: f64,
) -> Result<AirQualityResponse> {
    let key = format!("aqi:v2:{:.1}:{:.1}", (lat * 5.0).round() / 5.0, (lon * 5.0).round() / 5.0);
    if let Some(cached) = cache.get_fresh::<AirQualityResponse>(&key) {
        return Ok(cached);
    }

    // Tier 1: Official EPA AirNow / Arkansas DEQ ground-truth monitors
    if let Ok(epa_resp) = fetch_epa_airnow_aqi(client, cache, lat, lon).await {
        cache.set(&key, &epa_resp, 1800);
        return Ok(epa_resp);
    }

    // Tier 2: Open-Meteo Air Quality model backup
    if crate::services::rate_limit::is_cooling_down("open_meteo_aqi")
        || crate::services::rate_limit::is_cooling_down("open_meteo")
    {
        if let Some(stale) = cache.get_stale::<AirQualityResponse>(&key) {
            return Ok(stale);
        }
        return Err(anyhow::anyhow!("EPA AirNow unavailable and Open-Meteo AQI cooldown active"));
    }

    let url = format!(
        "https://air-quality-api.open-meteo.com/v1/air-quality?latitude={:.4}&longitude={:.4}&current=us_aqi,pm2_5,pm10,ozone&timezone=America%2FChicago",
        lat, lon
    );
    let val: Value = match client.get(&url).send().await {
        Ok(resp) => match crate::services::rate_limit::check_response("open_meteo_aqi", resp, 900, 21600) {
            Ok(non429) => match non429.error_for_status() {
                Ok(ok) => ok.json().await?,
                Err(e) => {
                    if let Some(stale) = cache.get_stale::<AirQualityResponse>(&key) {
                        return Ok(stale);
                    }
                    return Err(e.into());
                }
            },
            Err(e) => {
                if let Some(stale) = cache.get_stale::<AirQualityResponse>(&key) {
                    return Ok(stale);
                }
                return Err(e);
            }
        },
        Err(e) => {
            if let Some(stale) = cache.get_stale::<AirQualityResponse>(&key) {
                return Ok(stale);
            }
            return Err(e.into());
        }
    };

    let cur = val.get("current").cloned().unwrap_or(Value::Null);
    let Some(raw_aqi) = cur
        .get("us_aqi")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v >= 0.0)
    else {
        if let Some(stale) = cache.get_stale::<AirQualityResponse>(&key) {
            return Ok(stale);
        }
        return Err(anyhow::anyhow!("Open-Meteo air-quality response missing valid us_aqi"));
    };
    let us_aqi = raw_aqi.round().max(0.0) as i32;
    let pm2_5 = cur.get("pm2_5").and_then(|v| v.as_f64()).map(|v| (v * 10.0).round() / 10.0);
    let pm10 = cur.get("pm10").and_then(|v| v.as_f64()).map(|v| (v * 10.0).round() / 10.0);
    let ozone_ugm3 = cur.get("ozone").and_then(|v| v.as_f64()).map(|v| (v * 10.0).round() / 10.0);
    let observed_at = cur
        .get("time")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| Utc::now().to_rfc3339());

    let (category, color, health_note) = aqi_band_meta(us_aqi);

    let resp = AirQualityResponse {
        lat,
        lon,
        us_aqi,
        category: category.into(),
        color: color.into(),
        pm2_5,
        pm10,
        ozone_ugm3,
        health_note: health_note.into(),
        observed_at,
    };
    cache.set(&key, &resp, 3600);
    Ok(resp)
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EpaUvSummary {
    pub current_uv: f64,
    pub max_uv_today: f64,
    /// Hourly UV by local 24h hour (0..23)
    pub hourly_uv: Vec<(u32, f64)>,
}

/// Fetches official U.S. EPA Envirofacts Hourly UV Index for a city/state (zero API key, 6h cached).
/// Falls back to an astronomical solar-elevation clear-sky UV estimate if EPA lacks the village name.
pub async fn fetch_epa_uv_or_estimate(
    client: &Client,
    cache: &CacheStore,
    city: &str,
    state: &str,
    lat: f64,
    lon: f64,
) -> EpaUvSummary {
    let clean_city: String = city
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ')
        .collect();
    let city_slug = clean_city.trim().replace(' ', "%20");
    let st = state.trim().to_uppercase();
    let now_utc = Utc::now();
    let off = crate::services::solar::us_central_offset_hours_utc(now_utc);
    let now_local = now_utc + chrono::Duration::hours(off as i64);
    let local_date_str = now_local.format("%Y-%m-%d").to_string();
    let local_hr_now = chrono::Timelike::hour(&now_local);
    let key = format!("epa_uv:v2:{}:{}:{}", clean_city.trim().to_lowercase(), st, local_date_str);

    if let Some(mut cached) = cache.get_fresh::<EpaUvSummary>(&key) {
        // Always recompute current_uv for the live local hour instead of freezing a 6h-old reading!
        if let Some((_, u)) = cached.hourly_uv.iter().find(|(h, _)| *h == local_hr_now) {
            cached.current_uv = *u;
        } else {
            cached.current_uv = 0.0;
        }
        return cached;
    }

    if !city_slug.is_empty() && st.len() == 2 && !crate::services::rate_limit::is_cooling_down("epa_uv") {
        let url = format!(
            "https://data.epa.gov/efservice/getEnvirofactsUVHOURLY/CITY/{}/STATE/{}/JSON",
            city_slug, st
        );
        if let Ok(resp) = client
            .get(&url)
            .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
            .timeout(std::time::Duration::from_secs(6))
            .send()
            .await
        {
            if let Ok(non429) = crate::services::rate_limit::check_response("epa_uv", resp, 300, 3600) {
                if let Ok(ok_resp) = non429.error_for_status() {
                    if let Ok(rows) = ok_resp.json::<Vec<Value>>().await {
                        if let Some(summary) = parse_epa_uv_rows(&rows) {
                            cache.set(&key, &summary, 21600); // 6h cache
                            return summary;
                        }
                    }
                }
            }
        }
    }

    // Zero-network astronomical solar-elevation UV estimate fallback
    estimate_clear_sky_uv(lat, lon)
}

fn parse_epa_uv_rows(rows: &[Value]) -> Option<EpaUvSummary> {
    use chrono::Timelike;
    if rows.is_empty() {
        return None;
    }
    let mut hourly = Vec::new();
    let mut max_uv = 0.0_f64;
    for r in rows {
        let uv = r.get("UV_VALUE").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);
        if uv > max_uv {
            max_uv = uv;
        }
        if let Some(dt_str) = r.get("DATE_TIME").and_then(|v| v.as_str()) {
            // Format: "Dec/14/2026 07 AM"
            let parts: Vec<&str> = dt_str.split_whitespace().collect();
            if parts.len() >= 3 {
                if let Ok(mut hr) = parts[1].parse::<u32>() {
                    let ampm = parts[2].to_uppercase();
                    if ampm == "PM" && hr < 12 {
                        hr += 12;
                    } else if ampm == "AM" && hr == 12 {
                        hr = 0;
                    }
                    hourly.push((hr, uv));
                }
            }
        }
    }
    if hourly.is_empty() {
        return None;
    }
    let now_utc = Utc::now();
    let off = crate::services::solar::us_central_offset_hours_utc(now_utc);
    let local_hr = (now_utc + chrono::Duration::hours(off as i64)).hour();
    let current_uv = hourly
        .iter()
        .find(|(h, _)| *h == local_hr)
        .map(|(_, u)| *u)
        .unwrap_or(0.0);

    Some(EpaUvSummary {
        current_uv,
        max_uv_today: max_uv,
        hourly_uv: hourly,
    })
}

fn estimate_clear_sky_uv(lat: f64, lon: f64) -> EpaUvSummary {
    use chrono::{Datelike, Timelike};
    let now_utc = Utc::now();
    let off_i = crate::services::solar::us_central_offset_hours_utc(now_utc);
    let now_local = now_utc + chrono::Duration::hours(off_i as i64);
    let d = now_local.date_naive();
    let doy = d.ordinal() as f64;
    let decl = (-23.44_f64).to_radians() * ((2.0 * std::f64::consts::PI / 365.0) * (doy + 10.0)).cos();
    let lat_r = lat.to_radians();
    let off = off_i as f64;
    let local_hr_now = now_local.hour();

    let mut hourly = Vec::new();
    let mut max_uv = 0.0_f64;
    for hr in 0..24u32 {
        let solar_time = (hr as f64) + 0.5 + (lon - off * 15.0) / 15.0;
        let ha = ((solar_time - 12.0) * 15.0).to_radians();
        let sin_elev = (lat_r.sin() * decl.sin() + lat_r.cos() * decl.cos() * ha.cos()).max(0.0);
        // Clear-sky empirical UV curve calibrated to mid-latitude U.S. (~11.5 at overhead sun)
        let uv = if sin_elev > 0.05 {
            ((11.5 * sin_elev.powf(1.25)) * 10.0).round() / 10.0
        } else {
            0.0
        };
        if uv > max_uv {
            max_uv = uv;
        }
        hourly.push((hr, uv));
    }
    let current_uv = hourly
        .iter()
        .find(|(h, _)| *h == local_hr_now)
        .map(|(_, u)| *u)
        .unwrap_or(0.0);
    EpaUvSummary {
        current_uv,
        max_uv_today: max_uv,
        hourly_uv: hourly,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_epa_airnow_arkansas_reporting_areas() {
        let sample = "\
12/14/26|12/13/26||CST|-1|Y|Y|Little Rock-North Little Rock|AR|34.7220|-92.3540|PM2.5|31|Good|No||Arkansas Department of Environmental Quality
12/14/26|12/14/26|16:00|CST|0|O|Y|Little Rock-North Little Rock|AR|34.7220|-92.3540|OZONE|28|Good|No||Arkansas Department of Environmental Quality
12/14/26|12/14/26|16:00|CST|0|O|Y|Arkadelphia-Caddo Valley|AR|34.1800|-93.1000|OZONE|29|Good|No||Arkansas Department of Environmental Quality";
        let areas = parse_epa_airnow_reporting_areas(sample);
        assert_eq!(areas.len(), 2);
        let lr = areas.iter().find(|a| a.area_name.contains("Little Rock")).unwrap();
        // Prefers live Observation (O, priority 3) over Yesterday (Y, priority 1)
        assert_eq!(lr.us_aqi, 28);
        assert_eq!(lr.priority, 3);
    }
}
