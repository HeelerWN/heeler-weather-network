use crate::cache::CacheStore;
use crate::config::{find_location, LocationSpec};
use crate::services::ensemble::{
    central_utc_offset_hours, open_meteo_in_cooldown, prior_model_weight,
    trip_open_meteo_cooldown_from_resp,
    ENSEMBLE_MODELS,
};
use chrono::{Duration as ChronoDuration, Utc};
use reqwest::Client;
use serde_json::Value;
use std::collections::HashMap;
use tracing::{info, warn};

/// 10 geographically diverse Arkansas ASOS hubs spanning Central, Ozarks, River Valley, Delta, Ouachitas & South AR.
pub const VERIFICATION_HUB_IDS: [&str; 10] = [
    "little-rock-ar", // KLIT
    "beebe-ar",       // KSRC
    "fayetteville-ar",// KXNA
    "fort-smith-ar",  // KFSM
    "jonesboro-ar",   // KJBR
    "hot-springs-ar", // KHOT
    "pine-bluff-ar",  // KPBF
    "texarkana-ar",   // KTXK
    "el-dorado-ar",   // KELD
    "harrison-ar",    // KHRO
];

/// Runs a full automated head-to-head verification cycle:
/// 1. Ingests official daily observed High/Low/Precip for the past 3 days across all AR_ASOS stations (IEM public domain).
/// 2. Logs Day 1..3 forecasts for all 6 individual NWP/AI models + Heeler's calibrated blend in ONE batch Open-Meteo call.
/// 3. Logs official NWS Day 1..3 point forecasts from api.weather.gov for exact head-to-head comparison.
pub async fn run_verification_cycle(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
) -> (usize, usize) {
    let obs_logged = ingest_recent_ar_observations(client, cache, user_agent).await;
    let fcsts_logged = log_head_to_head_forecasts(client, cache, user_agent).await;
    info!(
        "Verification cycle complete: {} AR ASOS observations ingested, {} Day 1-3 head-to-head forecasts logged.",
        obs_logged, fcsts_logged
    );
    (obs_logged, fcsts_logged)
}

async fn ingest_recent_ar_observations(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
) -> usize {
    let now_utc = Utc::now();
    let today_central = (now_utc + ChronoDuration::hours(central_utc_offset_hours(now_utc)))
        .date_naive();
    let mut count = 0usize;

    // Fetch yesterday through 3 days ago so finalized ASOS daily summaries are always captured
    for days_back in 1..=3 {
        if crate::services::rate_limit::is_cooling_down("iem") {
            break;
        }
        let obs_date = (today_central - ChronoDuration::days(days_back))
            .format("%Y-%m-%d")
            .to_string();
        let url = format!(
            "https://mesonet.agron.iastate.edu/api/1/daily.json?network=AR_ASOS&date={}",
            obs_date
        );
        let Ok(resp) = client
            .get(&url)
            .header("User-Agent", user_agent)
            .timeout(std::time::Duration::from_secs(15))
            .send()
            .await
        else {
            continue;
        };
        let Ok(resp) = crate::services::rate_limit::check_response("iem", resp, 300, 3600) else {
            break;
        };
        let Ok(val) = resp.json::<Value>().await else {
            continue;
        };
        if let Some(rows) = val.get("data").and_then(|d| d.as_array()) {
            for r in rows {
                let Some(stn3) = r.get("station").and_then(|s| s.as_str()) else {
                    continue;
                };
                let icao = if stn3.len() == 3 {
                    format!("K{}", stn3.to_uppercase())
                } else {
                    stn3.to_uppercase()
                };
                let hi = r.get("max_tmpf").and_then(|v| v.as_f64());
                let lo = r.get("min_tmpf").and_then(|v| v.as_f64());
                let pcp = r
                    .get("precip")
                    .and_then(|v| v.as_f64())
                    .map(|p| if p < 0.0 { 0.0 } else { p });
                if hi.is_some() || lo.is_some() {
                    cache.upsert_verification_observation(&icao, &obs_date, hi, lo, pcp);
                    count += 1;
                }
            }
        }
    }
    count
}

async fn log_head_to_head_forecasts(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
) -> usize {
    let hubs: Vec<LocationSpec> = VERIFICATION_HUB_IDS
        .iter()
        .map(|id| find_location(Some(id)))
        .collect();

    let mut logged = 0usize;

    // 1. Single lightweight batch Open-Meteo call for all 10 AR hubs across all 6 models (4 daily vars -> minimal quota!)
    let lats = hubs
        .iter()
        .map(|l| format!("{:.4}", l.lat))
        .collect::<Vec<_>>()
        .join(",");
    let lons = hubs
        .iter()
        .map(|l| format!("{:.4}", l.lon))
        .collect::<Vec<_>>()
        .join(",");
    let models_param = ENSEMBLE_MODELS.join(",");
    let url = format!(
        "https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}&models={}&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum&temperature_unit=fahrenheit&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=4",
        lats, lons, models_param
    );

    if !open_meteo_in_cooldown(cache) {
        if let Ok(resp) = client
            .get(&url)
            .timeout(std::time::Duration::from_secs(18))
            .send()
            .await
        {
            if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
                let cd = trip_open_meteo_cooldown_from_resp(cache, &resp);
                warn!("Verification batch hit Open-Meteo 429; tripping {}m cooldown", cd / 60);
            } else if let Ok(val) = resp.json::<Value>().await {
                if let Some(entries) = val.as_array() {
                for (loc, entry) in hubs.iter().zip(entries.iter()) {
                    let Some(daily) = entry.get("daily") else {
                        continue;
                    };
                    let Some(dates) = daily.get("time").and_then(|t| t.as_array()) else {
                        continue;
                    };
                    let adaptive = cache.compute_adaptive_calibration(&loc.asos_station, 30);

                    // Log Day 1, Day 2, Day 3 (indices 1..=3; index 0 is today)
                    for d_idx in 1..=3usize {
                        let Some(target_date) = dates.get(d_idx).and_then(|v| v.as_str()) else {
                            continue;
                        };
                        let lead_h = d_idx * 24 + 12;
                        let mut hi_num = 0.0;
                        let mut hi_den = 0.0;
                        let mut lo_num = 0.0;
                        let mut lo_den = 0.0;
                        let mut pop_num = 0.0;
                        let mut pop_den = 0.0;
                        let mut pcp_num = 0.0;
                        let mut pcp_den = 0.0;

                        for m in ENSEMBLE_MODELS {
                            let hi = daily
                                .get(format!("temperature_2m_max_{}", m))
                                .and_then(|a| a.as_array())
                                .and_then(|a| a.get(d_idx))
                                .and_then(|v| v.as_f64());
                            let lo = daily
                                .get(format!("temperature_2m_min_{}", m))
                                .and_then(|a| a.as_array())
                                .and_then(|a| a.get(d_idx))
                                .and_then(|v| v.as_f64());
                            let pop_opt = daily
                                .get(format!("precipitation_probability_max_{}", m))
                                .and_then(|a| a.as_array())
                                .and_then(|a| a.get(d_idx))
                                .and_then(|v| v.as_f64())
                                .filter(|v| v.is_finite());
                            let pop = pop_opt.unwrap_or(0.0);
                            let pcp = daily
                                .get(format!("precipitation_sum_{}", m))
                                .and_then(|a| a.as_array())
                                .and_then(|a| a.get(d_idx))
                                .and_then(|v| v.as_f64())
                                .filter(|v| v.is_finite())
                                .unwrap_or(0.0);

                            if let (Some(hf), Some(lf)) = (hi, lo) {
                                cache.upsert_verification_forecast(
                                    &loc.asos_station,
                                    &loc.id,
                                    target_date,
                                    d_idx as i32,
                                    m,
                                    hf,
                                    lf,
                                    pop,
                                    pcp,
                                );
                                logged += 1;

                                let adapt_m = adaptive.model_multipliers.get(m).copied().unwrap_or(1.0);
                                let wt = prior_model_weight(m, lead_h, false) * adapt_m;
                                let wp = prior_model_weight(m, lead_h, true) * adapt_m;
                                hi_num += hf * wt;
                                hi_den += wt;
                                lo_num += lf * wt;
                                lo_den += wt;
                                // Only average PoP across models that actually publish PoP (never dilute with 0.0!)
                                if let Some(p_val) = pop_opt {
                                    pop_num += p_val * wp;
                                    pop_den += wp;
                                }
                                pcp_num += pcp * wp;
                                pcp_den += wp;
                            }
                        }

                        if hi_den > 0.0 && lo_den > 0.0 {
                            let heeler_hi = (hi_num / hi_den) - adaptive.high_bias_corr_f;
                            let heeler_lo = (lo_num / lo_den) - adaptive.low_bias_corr_f;
                            let heeler_pop = if pop_den > 0.0 { pop_num / pop_den } else { 0.0 };
                            let heeler_pcp = if pcp_den > 0.0 { pcp_num / pcp_den } else { 0.0 };
                            cache.upsert_verification_forecast(
                                &loc.asos_station,
                                &loc.id,
                                target_date,
                                d_idx as i32,
                                "heeler_ai",
                                heeler_hi,
                                heeler_lo,
                                heeler_pop,
                                heeler_pcp,
                            );
                            logged += 1;
                        }
                    }
                }
                }
            }
        } else {
            warn!("Verification batch model fetch failed");
        }
    } else {
        warn!("Skipping Open-Meteo verification batch while 429 cooldown is active");
    }

    // 2. Log Official NWS Day 1..3 forecasts for each of the 10 Arkansas ASOS hubs (head-to-head baseline!)
    let today_central = (Utc::now() + ChronoDuration::hours(central_utc_offset_hours(Utc::now())))
        .date_naive();
    for loc in &hubs {
        if let Some(nws_days) = fetch_nws_daily_benchmark(client, cache, user_agent, loc).await {
            for d_idx in 1..=3i64 {
                let target_date = (today_central + ChronoDuration::days(d_idx))
                    .format("%Y-%m-%d")
                    .to_string();
                if let Some((hi, lo, pop)) = nws_days.get(&target_date) {
                    cache.upsert_verification_forecast(
                        &loc.asos_station,
                        &loc.id,
                        &target_date,
                        d_idx as i32,
                        "nws_official",
                        *hi,
                        *lo,
                        *pop,
                        0.0,
                    );
                    logged += 1;
                }
            }
        }
    }

    logged
}

/// Fetches official NWS daily High, Low, and PoP per YYYY-MM-DD from api.weather.gov (caching the /points URL for 7 days).
async fn fetch_nws_daily_benchmark(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    loc: &LocationSpec,
) -> Option<HashMap<String, (f64, f64, f64)>> {
    if crate::services::rate_limit::is_cooling_down("nws") {
        return None;
    }
    let pt_key = format!("nws_fcst_url:{}", loc.id);
    let fcst_url = match cache.get_fresh::<String>(&pt_key) {
        Some(u) => u,
        None => {
            let p_url = format!("https://api.weather.gov/points/{:.4},{:.4}", loc.lat, loc.lon);
            let raw_p = client
                .get(&p_url)
                .header("User-Agent", user_agent)
                .header("Accept", "application/geo+json")
                .timeout(std::time::Duration::from_secs(12))
                .send()
                .await
                .ok()?;
            let pv: Value = crate::services::rate_limit::check_response("nws", raw_p, 300, 3600)
                .ok()?
                .error_for_status()
                .ok()?
                .json()
                .await
                .ok()?;
            let u = pv.pointer("/properties/forecast")?.as_str()?.to_string();
            cache.set(&pt_key, &u, 86400 * 7);
            u
        }
    };

    let raw_f = client
        .get(&fcst_url)
        .header("User-Agent", user_agent)
        .header("Accept", "application/geo+json")
        .timeout(std::time::Duration::from_secs(12))
        .send()
        .await
        .ok()?;
    let fv: Value = crate::services::rate_limit::check_response("nws", raw_f, 300, 3600)
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .await
        .ok()?;

    let periods = fv.pointer("/properties/periods")?.as_array()?;
    let mut by_date: HashMap<String, (Option<f64>, Option<f64>, f64)> = HashMap::new();

    for p in periods {
        let Some(start) = p.get("startTime").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(date) = start.get(0..10) else {
            continue;
        };
        let Some(temp) = p.get("temperature").and_then(|v| v.as_f64()) else {
            continue;
        };
        let is_day = p.get("isDaytime").and_then(|v| v.as_bool()).unwrap_or(true);
        let pop = p
            .pointer("/probabilityOfPrecipitation/value")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        let entry = by_date.entry(date.to_string()).or_insert((None, None, 0.0));
        if is_day {
            entry.0 = Some(temp);
        } else {
            entry.1 = Some(temp);
        }
        if pop > entry.2 {
            entry.2 = pop;
        }
    }

    let mut out = HashMap::new();
    for (date, (hi_o, lo_o, pop)) in by_date {
        if let (Some(hi), Some(lo)) = (hi_o, lo_o) {
            out.insert(date, (hi, lo, pop));
        }
    }
    Some(out)
}
