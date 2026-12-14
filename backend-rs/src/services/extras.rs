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

fn parse_spc_csv(csv: &str, kind: &str, out: &mut Vec<StormReport>) {
    for (idx, line) in csv.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        // SPC CSV has 8 fields where field 7 (Comments) may contain commas
        let parts: Vec<&str> = line.splitn(8, ',').collect();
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
        let time_utc = if raw_time.len() == 4 {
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
                    format!("{:.2}\" hail", hundredths / 100.0)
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
    })
}

/// Fetches 60-minute cached US Air Quality Index (AQI), PM2.5, PM10, and Ozone for any point.
pub async fn fetch_air_quality(
    client: &Client,
    cache: &CacheStore,
    lat: f64,
    lon: f64,
) -> Result<AirQualityResponse> {
    let key = format!("aqi:v1:{:.1}:{:.1}", (lat * 5.0).round() / 5.0, (lon * 5.0).round() / 5.0);
    if let Some(cached) = cache.get_fresh::<AirQualityResponse>(&key) {
        return Ok(cached);
    }
    if crate::services::rate_limit::is_cooling_down("open_meteo_aqi")
        || crate::services::rate_limit::is_cooling_down("open_meteo")
    {
        if let Some(stale) = cache.get_stale::<AirQualityResponse>(&key) {
            return Ok(stale);
        }
        return Err(anyhow::anyhow!("Open-Meteo AQI HTTP 429 cooldown active"));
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
    let us_aqi = cur.get("us_aqi").and_then(|v| v.as_f64()).unwrap_or(25.0).round() as i32;
    let pm2_5 = cur.get("pm2_5").and_then(|v| v.as_f64()).map(|v| (v * 10.0).round() / 10.0);
    let pm10 = cur.get("pm10").and_then(|v| v.as_f64()).map(|v| (v * 10.0).round() / 10.0);
    let ozone_ugm3 = cur.get("ozone").and_then(|v| v.as_f64()).map(|v| (v * 10.0).round() / 10.0);
    let observed_at = cur
        .get("time")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| Utc::now().to_rfc3339());

    let (category, color, health_note) = match us_aqi {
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
    };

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
