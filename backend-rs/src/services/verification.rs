use crate::cache::CacheStore;
use crate::config::{find_location, LocationSpec};
use crate::models::{HourlyForecast, PrecipPoint, SeverePoint};
#[allow(unused_imports)]
use crate::services::ensemble::{
    central_utc_offset_hours, combine_daily_temp_shift, compute_dewpoint_f,
    open_meteo_in_cooldown, prior_low_model_weight, prior_model_weight,
    snap_ens182_coord, snap_model_coord, snapped_grid_topo_delta_with_pcaps_f,
    trip_open_meteo_cooldown_from_resp, DailyEnsemblePercentiles, ENSEMBLE_MODELS,
};
use crate::services::ml_mos::{MlMosAdjustment, MlMosEngine, MlMosInput};
use crate::services::nws::{haversine_miles, DomainStationObs};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use reqwest::Client;
use serde_json::Value;
use std::collections::HashMap;
use tracing::{info, warn};

/// 32 geographically diverse, live-verified Arkansas ASOS/AWOS hubs spanning EVERY Arkansas
/// climate regime (Central, Ozarks, NW AR, River Valley, Ouachitas, SW, South, SE, Grand Prairie,
/// Mississippi Delta, Northeast & North Central AR) — 3.2x faster bias & ML-MOS convergence in ONE batch call!
pub const VERIFICATION_HUB_IDS: [&str; 32] = [
    "little-rock-ar",       // KLIT
    "beebe-ar",             // KSRC
    "north-little-rock-ar", // KORK
    "conway-ar",            // KCXW
    "cabot-ar",             // KLRF
    "benton-ar",            // KSUZ
    "morrilton-ar",         // KBDQ
    "hot-springs-ar",       // KHOT
    "arkadelphia-ar",       // KADF
    "mena-ar",              // KMEZ
    "de-queen-ar",          // KDEQ
    "texarkana-ar",         // KTXK
    "camden-ar",            // KCDH
    "el-dorado-ar",         // KELD
    "pine-bluff-ar",        // KPBF
    "stuttgart-ar",         // KSGT
    "monticello-ar",        // KLLQ
    "forrest-city-ar",      // KDRP
    "west-memphis-ar",      // KAWM
    "jonesboro-ar",         // KJBR
    "blytheville-ar",       // KHKA
    "pocahontas-ar",        // KARG
    "batesville-ar",        // KBVX
    "mountain-home-ar",     // KBPK
    "harrison-ar",          // KHRO
    "russellville-ar",      // KRUE
    "fort-smith-ar",        // KFSM
    "fayetteville-ar",      // KFYV
    "springdale-ar",        // KASG
    "rogers-ar",            // KROG
    "bentonville-ar",       // KXNA
    "siloam-springs-ar",    // KSLG
];

/// 10 primary regional NWS forecast anchors (retained for backwards compatibility; all 32 hubs now verify).
#[allow(dead_code)]
pub const NWS_BASELINE_HUB_IDS: [&str; 10] = [
    "little-rock-ar",
    "beebe-ar",
    "fayetteville-ar",
    "fort-smith-ar",
    "jonesboro-ar",
    "hot-springs-ar",
    "pine-bluff-ar",
    "texarkana-ar",
    "el-dorado-ar",
    "harrison-ar",
];

/// Runs a full automated head-to-head verification cycle:
/// 1. Ingests official daily observed High/Low/Precip for the past 3 days across all AR_ASOS stations (IEM public domain).
/// 2. Logs Day 1..3 forecasts for all 6 individual NWP/AI models + Heeler's calibrated blend in ONE batch Open-Meteo call.
/// 3. Logs official NWS Day 1..3 point forecasts from api.weather.gov for exact head-to-head comparison.
pub async fn run_verification_cycle(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    ml_mos: Option<&MlMosEngine>,
) -> (usize, usize, usize) {
    let _ = crate::services::road_weather::refresh_uscrn_batesville_obs(client, cache).await;
    verify_uscrn_batesville_skin_now(cache);
    cache.flush_ocv_telemetry();
    let obs_logged = ingest_recent_ar_observations(client, cache, user_agent).await;
    let fcsts_logged = log_head_to_head_forecasts(client, cache, user_agent, ml_mos).await;
    let storms_verified = verify_yesterday_storms_and_qpe(client, cache, user_agent).await;
    let spatial_px = run_spatial_urma_mrms_verification(cache, ml_mos.map(|m| m.data_dir()).unwrap_or("data"), ml_mos).await;
    info!(
        "Verification cycle complete: {} AR ASOS observations ingested, {} Day 1-3 head-to-head forecasts logged, {} storm/MRMS QPE hub-days verified, {} 2.5km URMA/MRMS spatial pixels verified.",
        obs_logged, fcsts_logged, storms_verified, spatial_px
    );
    (obs_logged, fcsts_logged, spatial_px)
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
                    .filter(|p| p.is_finite() && *p >= 0.0);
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
    ml_mos: Option<&MlMosEngine>,
) -> usize {
    let hubs: Vec<LocationSpec> = VERIFICATION_HUB_IDS
        .iter()
        .map(|id| find_location(Some(id)))
        .collect();

    let mut logged = 0usize;
    let nbm_s3_snap = crate::services::s3_nwp::get_cached_nbm_s3(cache);
    let aifs_s3_snap = crate::services::s3_nwp::get_cached_ecmwf_aifs(cache);
    let dwd_icon_direct_snap = crate::services::s3_nwp::get_cached_dwd_icon_direct(cache);
    let eccc_direct_snap = crate::services::s3_nwp::get_cached_eccc_direct(cache);
    let dem_dir = ml_mos.map(|m| m.data_dir()).unwrap_or("data");
    archive_lead_locked_forecast_rasters(Some(cache), dem_dir, ml_mos);

    // 1. Single lightweight batch Open-Meteo call for all 32 AR hubs at exact airport ASOS/AWOS coordinates
    //    (0 extra API quota vs snapped coordinates, eliminating off-airport ridge/valley snapping handicap on high-res NWP!)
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
        "https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}&models={}&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,relative_humidity_2m_mean,wind_speed_10m_mean,cloud_cover_mean,weather_code&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=4",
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
                    let om_key = crate::services::ensemble::om_det_cache_key(loc.lat, loc.lon);
                    let om_det_cached = cache
                        .get_fresh::<Value>(&om_key)
                        .or_else(|| {
                            cache
                                .get_stale_with_age::<Value>(&om_key)
                                .and_then(|(v, age)| (age <= 43_200).then_some(v))
                        });
                    let today_ct_ver = (Utc::now()
                        + ChronoDuration::hours(central_utc_offset_hours(Utc::now())))
                    .date_naive();

                    // Log Day 1, Day 2, Day 3 strictly by calendar delta `(target_date - today_ct)`
                    // so midnight UTC/CT cache transitions never log off-by-one lead_days!
                    for (d_idx, date_val) in dates.iter().enumerate() {
                        let Some(target_date) = date_val.as_str() else {
                            continue;
                        };
                        let Ok(target_nd) = chrono::NaiveDate::parse_from_str(target_date, "%Y-%m-%d") else {
                            continue;
                        };
                        let lead_days_i64 = (target_nd - today_ct_ver).num_days();
                        if !(1..=3).contains(&lead_days_i64) {
                            continue;
                        }
                        let lead_days_i32 = lead_days_i64 as i32;
                        let lead_h = (lead_days_i64 as usize) * 24 + 12;
                        let nbm_s3_day = nbm_s3_snap
                            .as_ref()
                            .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, target_date));
                        let nbm_s3_hi_opt = nbm_s3_day
                            .as_ref()
                            .and_then(|d| d.tmax_f)
                            .filter(|v| v.is_finite() && (-30.0..=125.0).contains(v));
                        let nbm_s3_lo_opt = nbm_s3_day
                            .as_ref()
                            .and_then(|d| d.tmin_f)
                            .filter(|v| v.is_finite() && (-30.0..=110.0).contains(v));

                        if !loc.asos_station.is_empty() {
                            if let Some(dwd_d) = dwd_icon_direct_snap
                                .as_ref()
                                .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, target_date))
                            {
                                if let (Some(dh), Some(dl)) = (dwd_d.tmax_f, dwd_d.tmin_f) {
                                    cache.upsert_verification_forecast(
                                        &loc.asos_station,
                                        &loc.id,
                                        target_date,
                                        lead_days_i32,
                                        "dwd_icon_direct",
                                        dh,
                                        dl,
                                        -1.0,
                                        dwd_d.qpf_in,
                                    );
                                    logged += 1;
                                }
                            }
                            if let Some(ec_d) = eccc_direct_snap
                                .as_ref()
                                .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, target_date))
                            {
                                if let (Some(eh), Some(el)) = (ec_d.tmax_f, ec_d.tmin_f) {
                                    cache.upsert_verification_forecast(
                                        &loc.asos_station,
                                        &loc.id,
                                        target_date,
                                        lead_days_i32,
                                        "eccc_direct",
                                        eh,
                                        el,
                                        -1.0,
                                        ec_d.qpf_in,
                                    );
                                    logged += 1;
                                }
                            }
                        }

                        // First pass: collect per-model values for Gray Swan extreme-tail physics guard (1-to-1 with ensemble.rs!)
                        let mut model_rows: Vec<(&str, f64, f64, Option<f64>, f64, Option<f64>, Option<f64>, Option<f64>, Option<u8>)> = Vec::new();
                        let mut phys_min_lo = f64::INFINITY;
                        let mut phys_max_hi = f64::NEG_INFINITY;
                        let mut phys_max_pcp = 0.0_f64;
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
                            let pcp = daily
                                .get(format!("precipitation_sum_{}", m))
                                .and_then(|a| a.as_array())
                                .and_then(|a| a.get(d_idx))
                                .and_then(|v| v.as_f64())
                                .filter(|v| v.is_finite())
                                .unwrap_or(0.0);
                            let rh_opt = daily
                                .get(format!("relative_humidity_2m_mean_{}", m))
                                .and_then(|a| a.as_array())
                                .and_then(|a| a.get(d_idx))
                                .and_then(|v| v.as_f64())
                                .filter(|v| v.is_finite());
                            let wind_opt = daily
                                .get(format!("wind_speed_10m_mean_{}", m))
                                .and_then(|a| a.as_array())
                                .and_then(|a| a.get(d_idx))
                                .and_then(|v| v.as_f64())
                                .filter(|v| v.is_finite());
                            let cloud_opt = daily
                                .get(format!("cloud_cover_mean_{}", m))
                                .and_then(|a| a.as_array())
                                .and_then(|a| a.get(d_idx))
                                .and_then(|v| v.as_f64())
                                .filter(|v| v.is_finite());
                            let wcode_opt = daily
                                .get(format!("weather_code_{}", m))
                                .and_then(|a| a.as_array())
                                .and_then(|a| a.get(d_idx))
                                .and_then(|v| v.as_u64())
                                .map(|u| u as u8);
                            if let (Some(hf), Some(lf)) = (hi, lo) {
                                // Pure-physics Gray Swan detector (matches ensemble.rs — excludes AI-blended NBM v5.1!)
                                if matches!(m, "gfs_hrrr" | "ncep_rrfs_conus" | "ecmwf_ifs" | "icon_seamless" | "gem_seamless") {
                                    phys_min_lo = phys_min_lo.min(lf);
                                    phys_max_hi = phys_max_hi.max(hf);
                                }
                                if matches!(m, "gfs_seamless" | "gfs_hrrr" | "ncep_rrfs_conus" | "ecmwf_ifs" | "icon_seamless" | "gem_seamless" | "ukmo_seamless") {
                                    phys_max_pcp = phys_max_pcp.max(pcp);
                                }
                                model_rows.push((m, hf, lf, pop_opt, pcp, rh_opt, wind_opt, cloud_opt, wcode_opt));
                            }
                        }

                        let mut hi_raw_num = 0.0;
                        let mut lo_raw_num = 0.0;
                        let mut hi_num = 0.0;
                        let mut hi_den = 0.0;
                        let mut lo_num = 0.0;
                        let mut lo_den = 0.0;
                        let mut pop_num = 0.0;
                        let mut pop_den = 0.0;
                        let mut pcp_num = 0.0;
                        let mut pcp_den = 0.0;
                        let mut rh_num = 0.0;
                        let mut rh_den = 0.0;
                        let mut wind_num = 0.0;
                        let mut wind_den = 0.0;
                        let mut cloud_num = 0.0;
                        let mut cloud_den = 0.0;
                        let mut wcode_votes: HashMap<u8, f64> = HashMap::new();
                        let mut gfs_hi_opt: Option<f64> = None;
                        let mut nbm_hi_opt: Option<f64> = None;
                        let mut gfs_lo_opt: Option<f64> = None;
                        let mut nbm_lo_opt: Option<f64> = None;
                        let has_non_nbm_om = model_rows.iter().any(|r| {
                            r.0 != "ncep_nbm_conus" && prior_model_weight(r.0, lead_h, false) > 0.0
                        });
                        let has_non_nbm_om_lo = model_rows.iter().any(|r| {
                            r.0 != "ncep_nbm_conus" && prior_low_model_weight(r.0, lead_h) > 0.0
                        });
                        let has_non_nbm_pop = model_rows.iter().any(|r| {
                            r.0 != "ncep_nbm_conus"
                                && r.3.is_some()
                                && prior_model_weight(r.0, lead_h, true) > 0.0
                        });
                        // Cold-front morning-TMIN vs 24h calendar-day-low guard (1-to-1 with ensemble.rs!):
                        // Skip 12h morning-only `noaa_nbm_s3` TMIN when an evening cold front drops 24h calendar min >5°F lower.
                        let cal_lo_ref = model_rows
                            .iter()
                            .find(|r| r.0 == "ncep_nbm_conus")
                            .map(|r| r.2)
                            .or_else(|| {
                                let mut vs: Vec<f64> = model_rows.iter().map(|r| r.2).collect();
                                if vs.is_empty() {
                                    None
                                } else {
                                    vs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                                    Some(vs[vs.len() / 2])
                                }
                            });
                        let nbm_s3_lo_opt = nbm_s3_lo_opt
                            .filter(|&nl| cal_lo_ref.map(|cl| nl - cl <= 5.0).unwrap_or(true));

                        let mut det_hi_pairs: Vec<(f64, f64)> = Vec::new();
                        let mut det_lo_pairs: Vec<(f64, f64)> = Vec::new();
                        let mut det_pop_pairs: Vec<(f64, f64)> = Vec::new();

                        for &(m, hf, lf, pop_opt, pcp, rh_opt, wind_opt, cloud_opt, wcode_opt) in &model_rows {
                            let pop = pop_opt.unwrap_or(-1.0);
                            if m == "gfs_seamless" {
                                gfs_hi_opt = Some(hf);
                                gfs_lo_opt = Some(lf);
                            } else if m == "ncep_nbm_conus" {
                                nbm_hi_opt = Some(hf);
                                nbm_lo_opt = Some(lf);
                            }
                            cache.upsert_verification_forecast(
                                &loc.asos_station,
                                &loc.id,
                                target_date,
                                lead_days_i32,
                                m,
                                hf,
                                lf,
                                pop,
                                pcp,
                            );
                            logged += 1;

                            let is_ai = matches!(m, "ncep_aigfs025" | "ecmwf_aifs025_single");
                            let mut wt_hi = prior_model_weight(m, lead_h, false) * adaptive.high_mult(m);
                            let mut wt_lo = prior_low_model_weight(m, lead_h) * adaptive.low_mult(m);
                            let mut wp = prior_model_weight(m, lead_h, true) * adaptive.precip_mult(m);
                            if is_ai && phys_max_hi >= 95.0 { wt_hi *= 0.40; }
                            if is_ai && phys_min_lo <= 26.0 { wt_lo *= 0.40; }
                            if is_ai && phys_max_pcp >= 2.0 { wp *= 0.40; }
                            // Deduplicate Open-Meteo 1h-clipped NBM from heeler_ai base (Temp + PoP/QPF!) when direct S3 NBM is present
                            if m == "ncep_nbm_conus" {
                                if has_non_nbm_om && nbm_s3_hi_opt.is_some() { wt_hi = 0.0; }
                                if has_non_nbm_om_lo && nbm_s3_lo_opt.is_some() { wt_lo = 0.0; }
                                if has_non_nbm_pop && nbm_s3_day.is_some() { wp = 0.0; }
                            }

                            let mb_hi = adaptive.model_high_bias_f.get(m).copied().unwrap_or(0.0);
                            let mb_lo = adaptive.model_low_bias_f.get(m).copied().unwrap_or(0.0);
                            if wt_hi > 0.0 {
                                det_hi_pairs.push((hf - mb_hi, wt_hi));
                            }
                            if wt_lo > 0.0 {
                                det_lo_pairs.push((lf - mb_lo, wt_lo));
                            }
                            hi_raw_num += hf * wt_hi;
                            lo_raw_num += lf * wt_lo;
                            hi_num += (hf - mb_hi) * wt_hi;
                            hi_den += wt_hi;
                            lo_num += (lf - mb_lo) * wt_lo;
                            lo_den += wt_lo;
                            if let Some(p_val) = pop_opt {
                                pop_num += p_val * wp;
                                pop_den += wp;
                                if wp > 0.0 && p_val.is_finite() {
                                    det_pop_pairs.push((p_val, wp));
                                }
                            }
                            pcp_num += pcp * wp;
                            pcp_den += wp;
                            let wt_meta = if wt_hi > 0.0 { wt_hi } else { 1.0 };
                            if let Some(rv) = rh_opt {
                                rh_num += rv * wt_meta;
                                rh_den += wt_meta;
                            }
                            if let Some(wv) = wind_opt {
                                wind_num += wv * wt_meta;
                                wind_den += wt_meta;
                            }
                            if let Some(cv) = cloud_opt {
                                cloud_num += cv.clamp(0.0, 100.0) * wt_meta;
                                cloud_den += wt_meta;
                            }
                            if let Some(wc) = wcode_opt {
                                *wcode_votes.entry(wc).or_insert(0.0) += wp;
                            }
                        }

                        if hi_den > 0.0 && lo_den > 0.0 {
                            let ens_hi_om_raw = hi_raw_num / hi_den;
                            let ens_lo_om_raw = lo_raw_num / lo_den;
                            let ens_hi_om_deb = hi_num / hi_den;
                            let ens_lo_om_deb = lo_num / lo_den;
                            // Pre-blend Direct AWS S3 NBM v5.1 BEFORE ML-MOS/adaptive shifts (1-to-1 with ensemble.rs: 48%/45% D1–3!)
                            let (w_nbm_hi, w_nbm_lo) = (0.48_f64, 0.45_f64);
                            let nbm_hb = adaptive.model_high_bias_f.get("noaa_nbm_s3").copied().unwrap_or(0.0);
                            let nbm_lb = adaptive.model_low_bias_f.get("noaa_nbm_s3").copied().unwrap_or(0.0);
                            let (ens_hi_raw, ens_hi) = match nbm_s3_hi_opt {
                                Some(nh) => (
                                    ens_hi_om_raw * (1.0 - w_nbm_hi) + nh * w_nbm_hi,
                                    ens_hi_om_deb * (1.0 - w_nbm_hi) + (nh - nbm_hb) * w_nbm_hi,
                                ),
                                None => (ens_hi_om_raw, ens_hi_om_deb),
                            };
                            let (ens_lo_raw, ens_lo) = match nbm_s3_lo_opt {
                                Some(nl) => (
                                    ens_lo_om_raw * (1.0 - w_nbm_lo) + nl * w_nbm_lo,
                                    ens_lo_om_deb * (1.0 - w_nbm_lo) + (nl - nbm_lb) * w_nbm_lo,
                                ),
                                None => (ens_lo_om_raw, ens_lo_om_deb),
                            };
                            let applied_online_hi_bias = ens_hi_raw - ens_hi;
                            let applied_online_lo_bias = ens_lo_raw - ens_lo;
                            let det_pop = if pop_den > 0.0 { pop_num / pop_den } else { 0.0 };
                            let mut ens_pcp = if pcp_den > 0.0 { pcp_num / pcp_den } else { 0.0 };
                            if let Some(ref nbm_d) = nbm_s3_day {
                                if nbm_d.qpf_in.is_finite() && nbm_d.qpf_in >= 0.0 {
                                    ens_pcp = if pcp_den > 0.0 {
                                        ens_pcp * 0.65 + nbm_d.qpf_in * 0.35
                                    } else {
                                        nbm_d.qpf_in
                                    };
                                }
                            }
                            let rh_mean = if rh_den > 0.0 { (rh_num / rh_den).clamp(15.0, 100.0) } else { 65.0 };
                            let wind_mean = if wind_den > 0.0 { (wind_num / wind_den).max(0.0) } else { 7.0 };
                            let dom_wcode = wcode_votes
                                .iter()
                                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                                .map(|(&c, _)| c)
                                .unwrap_or(1);
                            let cloud_est = if cloud_den > 0.0 {
                                (cloud_num / cloud_den).clamp(0.0, 100.0)
                            } else {
                                match dom_wcode {
                                    0 => 10.0,
                                    1 => 25.0,
                                    2 => 55.0,
                                    3 | 45 | 48 => 85.0,
                                    _ => 90.0,
                                }
                            };
                            let dew_est = compute_dewpoint_f(0.5 * (ens_hi_raw + ens_lo_raw), rh_mean);
                            let mos_rh_pct = crate::services::ml_mos::magnus_rh_pct(
                                0.5 * (ens_hi_raw + ens_lo_raw),
                                dew_est,
                            );

                            let ml_adj = if let Some(mos) = ml_mos.filter(|m| m.is_active()) {
                                let gfs_hi = gfs_hi_opt.unwrap_or(ens_hi_raw);
                                let nbm_hi = nbm_s3_hi_opt.or(nbm_hi_opt).unwrap_or(ens_hi_raw);
                                let gfs_lo = gfs_lo_opt.unwrap_or(ens_lo_raw);
                                let nbm_lo = nbm_s3_lo_opt.or(nbm_lo_opt).unwrap_or(ens_lo_raw);
                                let diff_hi = (nbm_hi - gfs_hi).clamp(-22.0, 22.0);
                                let diff_lo = (nbm_lo - gfs_lo).clamp(-22.0, 22.0);
                                let doy = chrono::NaiveDate::parse_from_str(target_date, "%Y-%m-%d")
                                    .map(|d| chrono::Datelike::ordinal(&d))
                                    .unwrap_or(180);
                                let (predawn_wind_mph, predawn_cloud_pct, predawn_dew_f, evening_fropa_drop_f) =
                                    om_det_cached
                                        .as_ref()
                                        .map(|om| {
                                            crate::services::ensemble::extract_cached_subdaily_nocturnal_for_date(
                                                om,
                                                target_date,
                                                lead_h,
                                            )
                                        })
                                        .unwrap_or((None, None, None, None));
                                mos.predict_daily_adjustments(&MlMosInput {
                                    ens_high_f: ens_hi_raw,
                                    ens_low_f: ens_lo_raw,
                                    model_hi_spread_f: diff_hi.abs(),
                                    model_lo_spread_f: diff_lo.abs(),
                                    nbm_minus_gfs_hi_f: diff_hi,
                                    nbm_minus_gfs_lo_f: diff_lo,
                                    dewpoint_mean_f: dew_est,
                                    rh_mean_pct: mos_rh_pct,
                                    wind_mean_mph: wind_mean,
                                    cloud_cover_pct: cloud_est,
                                    ens_precip_in: ens_pcp,
                                    det_pop_pct: det_pop,
                                    day_of_year: doy,
                                    lat: loc.lat,
                                    lon: loc.lon,
                                    lead_day: lead_days_i64 as usize,
                                    predawn_wind_mph,
                                    predawn_cloud_pct,
                                    predawn_dew_f,
                                    evening_fropa_drop_f,
                                })
                            } else {
                                MlMosAdjustment::default()
                            };

                            let clear_frac = ((100.0 - cloud_est) / 80.0).clamp(0.0, 1.0)
                                * (1.0 - (det_pop / 80.0).clamp(0.0, 1.0))
                                * if ens_pcp >= 0.10 { 0.25 } else { 1.0 };
                            let has_per_model_bias =
                                !adaptive.model_high_bias_f.is_empty() && !adaptive.model_low_bias_f.is_empty();
                            let (regime_hi_raw, regime_lo_raw) = adaptive.daily_bias_for_sky(clear_frac);
                            let (regime_hi_corr, regime_lo_corr) = if has_per_model_bias {
                                (
                                    (regime_hi_raw - adaptive.high_bias_corr_f).clamp(-2.0, 2.0),
                                    (regime_lo_raw - adaptive.low_bias_corr_f).clamp(-2.0, 2.0),
                                )
                            } else {
                                (regime_hi_raw, regime_lo_raw)
                            };
                            // Open-Meteo batch above is queried at exact `(loc.lat, loc.lon)`, so its 90 m DEM
                            // already matches exact airport elevation (`glat = loc.lat`, `glon = loc.lon` -> zero double elevation shift).
                            let glat = loc.lat;
                            let glon = loc.lon;
                            let grid_topo_opt = crate::services::topo::lookup_point_topo(dem_dir, glat, glon);
                            let loc_topo_opt = crate::services::topo::lookup_point_topo(dem_dir, loc.lat, loc.lon);
                            let day_month = chrono::Datelike::month(&target_nd);
                            let w_nbm_hi_used = if nbm_s3_hi_opt.is_some() { w_nbm_hi } else { 0.0 };
                            let w_nbm_lo_used = if nbm_s3_lo_opt.is_some() { w_nbm_lo } else { 0.0 };
                            let hi_topo_shift = snapped_grid_topo_delta_with_pcaps_f(
                                grid_topo_opt.as_ref(),
                                loc_topo_opt.as_ref(),
                                1.0,
                                cloud_est,
                                wind_mean,
                                day_month,
                                ens_hi_raw,
                            ) * (1.0 - w_nbm_hi_used * 0.70);
                            let lo_topo_shift = snapped_grid_topo_delta_with_pcaps_f(
                                grid_topo_opt.as_ref(),
                                loc_topo_opt.as_ref(),
                                0.0,
                                cloud_est,
                                wind_mean,
                                day_month,
                                ens_lo_raw,
                            ) * (1.0 - w_nbm_lo_used * 0.70);
                            let mut heeler_hi = ens_hi_raw
                                + combine_daily_temp_shift(
                                    applied_online_hi_bias + regime_hi_corr,
                                    ml_adj.high_delta_f,
                                )
                                + hi_topo_shift;
                            let mut heeler_lo = (ens_lo_raw
                                + combine_daily_temp_shift(
                                    applied_online_lo_bias + regime_lo_corr,
                                    ml_adj.low_delta_f,
                                )
                                + lo_topo_shift)
                                .min(heeler_hi);
                            let ens182_key = format!(
                                "ens182:v5:{:.2}:{:.2}",
                                snap_ens182_coord(loc.lat),
                                snap_ens182_coord(loc.lon)
                            );
                            let ens182_vec_opt = crate::services::ensemble::pool_direct_dwd_eccc_for_verification(
                                cache
                                    .get_fresh::<Vec<DailyEnsemblePercentiles>>(&ens182_key)
                                    .or_else(|| cache.get_stale::<Vec<DailyEnsemblePercentiles>>(&ens182_key)),
                                cache,
                                loc.lat,
                                loc.lon,
                            );
                            let ens_day_opt = ens182_vec_opt
                                .as_ref()
                                .and_then(|v| v.iter().find(|e| e.date == target_date));
                            let mos_or_csgd_pop = ml_adj
                                .calibrated_pop_pct
                                .or_else(|| ml_adj.csgd.map(|c| c.p_01_pct as f64));
                            // 1-to-1 parity with ensemble.rs: Ranjan & Gneiting (2010) log-odds extremized PoP + open-loop CORP PAV
                            let raw_v9_pop = crate::services::ensemble::pool_extremized_daily_pop_raw_pct(
                                &det_pop_pairs,
                                det_pop,
                                ens_day_opt.and_then(|e| e.precip_wet_pct),
                                mos_or_csgd_pop,
                                nbm_s3_day.as_ref().map(|d| d.pop12_max_pct as f64),
                                lead_days_i64 as usize,
                            );
                            let heeler_pop = adaptive.apply_pop_isotonic(raw_v9_pop);
                            if let Some(aifs_d) = aifs_s3_snap
                                .as_ref()
                                .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, target_date))
                            {
                                if let (Some(ah), Some(al)) = (aifs_d.tmax_f, aifs_d.tmin_f) {
                                    // Match ensemble.rs 1-to-1: never double-count AIFS when ecmwf_aifs025_single
                                    // is already inside ENSEMBLE_MODELS (standalone S3 logging runs below!).
                                    let aifs_in_om = daily
                                        .get("temperature_2m_max_ecmwf_aifs025_single")
                                        .and_then(|a| a.as_array())
                                        .and_then(|a| a.get(d_idx))
                                        .and_then(|v| v.as_f64())
                                        .is_some();
                                    if lead_days_i64 >= 2 && !aifs_in_om {
                                        let aifs_hb = adaptive.model_high_bias_f.get("ecmwf_aifs_s3").copied().unwrap_or(0.0);
                                        let aifs_lb = adaptive.model_low_bias_f.get("ecmwf_aifs_s3").copied().unwrap_or(0.0);
                                        heeler_hi = heeler_hi * 0.86 + (ah - aifs_hb) * 0.14;
                                        heeler_lo = (heeler_lo * 0.86 + (al - aifs_lb) * 0.14).min(heeler_hi);
                                    }
                                }
                            }
                            cache.upsert_verification_forecast(
                                &loc.asos_station,
                                &loc.id,
                                target_date,
                                lead_days_i32,
                                "heeler_ai",
                                heeler_hi,
                                heeler_lo,
                                heeler_pop,
                                ens_pcp,
                            );
                            cache.record_verification_raw_pop_pct(
                                &loc.asos_station,
                                target_date,
                                lead_days_i32,
                                "heeler_ai",
                                raw_v9_pop,
                            );
                            // Persist true issued [p10, p90] bounds matching ensemble.rs's exact formula
                            // (35% deterministic 1.2816σ spread + 65% Mondrian CQR-r -> 65/35 blend with NBM S3 tails!)
                            let det_spread_80 = |pairs: &[(f64, f64)], mean: f64| -> f64 {
                                let wsum: f64 = pairs.iter().map(|(_, w)| *w).sum();
                                if wsum <= 0.0 || pairs.len() < 2 {
                                    return (1.25_f64 * (1.2816_f64 / 1.15_f64)).clamp(1.4, 7.5);
                                }
                                let var: f64 = pairs.iter().map(|(v, w)| *w * (v - mean).powi(2)).sum::<f64>() / wsum;
                                let half_115 = (var.sqrt() * 1.15).clamp(1.25, 5.5);
                                (half_115 * (1.2816 / 1.15)).clamp(1.4, 7.5)
                            };
                            let mut hi_half_80 = det_spread_80(&det_hi_pairs, ens_hi_om_deb);
                            let mut lo_half_80 = det_spread_80(&det_lo_pairs, ens_lo_om_deb);
                            if let Some(e182) = ens_day_opt {
                                if e182.member_count >= 10 {
                                    let hi_ens_80 = (0.5 * (e182.high_p75 - e182.high_p25) * 1.90).clamp(1.4, 7.5);
                                    let lo_ens_80 = (0.5 * (e182.low_p75 - e182.low_p25) * 1.90).clamp(1.4, 7.5);
                                    hi_half_80 = (hi_half_80 * 0.50 + hi_ens_80 * 0.50).clamp(1.4, 7.5);
                                    lo_half_80 = (lo_half_80 * 0.50 + lo_ens_80 * 0.50).clamp(1.4, 7.5);
                                }
                            }
                            let mut h_lo_t = ml_adj
                                .high_lo_tail_f
                                .map(|q| (hi_half_80 * 0.35 + q * 0.65).clamp(1.0, 7.5))
                                .unwrap_or(hi_half_80);
                            let mut h_hi_t = ml_adj
                                .high_hi_tail_f
                                .map(|q| (hi_half_80 * 0.35 + q * 0.65).clamp(1.0, 7.5))
                                .unwrap_or(hi_half_80);
                            let mut l_lo_t = ml_adj
                                .low_lo_tail_f
                                .map(|q| (lo_half_80 * 0.35 + q * 0.65).clamp(1.0, 7.5))
                                .unwrap_or(lo_half_80);
                            let mut l_hi_t = ml_adj
                                .low_hi_tail_f
                                .map(|q| (lo_half_80 * 0.35 + q * 0.65).clamp(1.0, 7.5))
                                .unwrap_or(lo_half_80);
                            if let Some(ref nbm_d) = nbm_s3_day {
                                if let (Some(tm), Some(p10), Some(p90)) = (nbm_d.tmax_f, nbm_d.tmax_p10_f, nbm_d.tmax_p90_f) {
                                    h_lo_t = (h_lo_t * 0.65 + (tm - p10).clamp(1.0, 7.5) * 0.35).clamp(1.0, 7.5);
                                    h_hi_t = (h_hi_t * 0.65 + (p90 - tm).clamp(1.0, 7.5) * 0.35).clamp(1.0, 7.5);
                                }
                                if let (Some(tm), Some(p10), Some(p90)) = (nbm_d.tmin_f, nbm_d.tmin_p10_f, nbm_d.tmin_p90_f) {
                                    l_lo_t = (l_lo_t * 0.65 + (tm - p10).clamp(1.0, 7.5) * 0.35).clamp(1.0, 7.5);
                                    l_hi_t = (l_hi_t * 0.65 + (p90 - tm).clamp(1.0, 7.5) * 0.35).clamp(1.0, 7.5);
                                }
                            }
                            cache.record_verification_intervals_and_meta(
                                &loc.asos_station,
                                target_date,
                                lead_days_i32,
                                "heeler_ai",
                                Some((heeler_hi - h_lo_t).round()),
                                Some((heeler_hi + h_hi_t).round()),
                                Some((heeler_lo - l_lo_t).round()),
                                Some((heeler_lo + l_hi_t).round()),
                                Some(cloud_est),
                                Some(rh_mean),
                                Some(wind_mean),
                                Some(dew_est),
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

    // 1b. Always log zero-quota Direct AWS S3 NOAA NBM v5.1 & ECMWF AIFS v2 for all tracked AR hubs
    //     regardless of Open-Meteo 429 cooldown state so our verification scorecard has zero S3 gaps!
    let today_central = (Utc::now() + ChronoDuration::hours(central_utc_offset_hours(Utc::now())))
        .date_naive();
    for loc in &hubs {
        for d_idx in 1..=3i64 {
            let target_date = (today_central + ChronoDuration::days(d_idx))
                .format("%Y-%m-%d")
                .to_string();
            if let Some(nbm_d) = nbm_s3_snap
                .as_ref()
                .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, &target_date))
            {
                if let (Some(nbm_hi), Some(nbm_lo)) = (nbm_d.tmax_f, nbm_d.tmin_f) {
                    cache.upsert_verification_forecast(
                        &loc.asos_station,
                        &loc.id,
                        &target_date,
                        d_idx as i32,
                        "noaa_nbm_s3",
                        nbm_hi,
                        nbm_lo,
                        nbm_d.pop12_max_pct as f64,
                        nbm_d.qpf_in,
                    );
                    if nbm_d.tmax_p10_f.is_some()
                        || nbm_d.tmax_p90_f.is_some()
                        || nbm_d.tmin_p10_f.is_some()
                        || nbm_d.tmin_p90_f.is_some()
                    {
                        cache.record_verification_intervals_and_meta(
                            &loc.asos_station,
                            &target_date,
                            d_idx as i32,
                            "noaa_nbm_s3",
                            nbm_d.tmax_p10_f,
                            nbm_d.tmax_p90_f,
                            nbm_d.tmin_p10_f,
                            nbm_d.tmin_p90_f,
                            None,
                            None,
                            None,
                            None,
                        );
                    }
                    logged += 1;
                }
            }
            if let Some(aifs_d) = aifs_s3_snap
                .as_ref()
                .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, &target_date))
            {
                if let (Some(ah), Some(al)) = (aifs_d.tmax_f, aifs_d.tmin_f) {
                    cache.upsert_verification_forecast(
                        &loc.asos_station,
                        &loc.id,
                        &target_date,
                        d_idx as i32,
                        "ecmwf_aifs_s3",
                        ah,
                        al,
                        -1.0,
                        aifs_d.qpf_in,
                    );
                    logged += 1;
                }
            }
        }
    }

    // 2. Log Official NWS Day 1..3 24-hour calendar-day forecasts across ALL 32 tracked Arkansas ASOS/AWOS hubs
    //    (with polite 120 ms spacing and 7-day /points caching -> ~0.18 req/min average on api.weather.gov)
    for (idx, loc) in hubs.iter().enumerate() {
        if idx > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(120)).await;
        }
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
                        -1.0,
                    );
                    logged += 1;
                }
            }
        }
    }

    // 3. Refresh online Adaptive Conformal Inference (ACI — Gibbs & Candès 2021) scale multipliers
    //    from recent 21-day verified Arkansas ASOS Day 1-2 interval coverage so ML-MOS bands auto-adapt
    //    to multi-week regime shifts (e.g., sudden Arctic cold outbreaks)!
    let (aci_hi_cov, aci_lo_cov) = cache.compute_rolling_aci_coverage(21);
    crate::services::ml_mos::update_online_aci_scales(aci_hi_cov, aci_lo_cov);

    logged
}

/// Fetches official NWS 24-hour Central Time calendar-day `[00:00–23:59 CT]` High, Low, and PoP per `YYYY-MM-DD`
/// from `api.weather.gov` by combining `/properties/forecast` (12-hour synoptic extrema) with `/properties/forecastHourly`
/// (hourly 2 m trajectory & 6-hour block PoP union with rho=0.55), matching IEM `AR_ASOS` daily `max_tmpf`/`min_tmpf` 1-to-1.
async fn fetch_nws_daily_benchmark(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    loc: &LocationSpec,
) -> Option<HashMap<String, (f64, f64, f64)>> {
    if crate::services::rate_limit::is_cooling_down("nws") {
        return None;
    }
    let pt_key = format!("nws_fcst_urls:v2:{}", loc.id);
    let (fcst_url, hourly_url_opt): (String, Option<String>) = match cache.get_fresh::<(String, Option<String>)>(&pt_key) {
        Some(pair) => pair,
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
            let u = pv
                .pointer("/properties/forecast")?
                .as_str()
                .filter(|s| crate::services::nws::is_safe_nws_api_url(s))?
                .to_string();
            let hu = pv
                .pointer("/properties/forecastHourly")
                .and_then(|v| v.as_str())
                .filter(|s| crate::services::nws::is_safe_nws_api_url(s))
                .map(|s| s.to_string());
            let pair = (u, hu);
            cache.set(&pt_key, &pair, 86400 * 7);
            pair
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
    let mut by_date_12h: HashMap<String, (Option<f64>, Option<f64>, f64)> = HashMap::new();

    for p in periods {
        let Some(start) = p.get("startTime").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(date_str) = start.get(0..10) else {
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

        let target_date = if !is_day {
            let start_hr = start
                .get(11..13)
                .and_then(|h| h.parse::<u32>().ok())
                .unwrap_or(18);
            if start_hr >= 15 {
                chrono::NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
                    .map(|d| (d + ChronoDuration::days(1)).format("%Y-%m-%d").to_string())
                    .unwrap_or_else(|_| date_str.to_string())
            } else {
                date_str.to_string()
            }
        } else {
            date_str.to_string()
        };

        let entry = by_date_12h.entry(target_date).or_insert((None, None, 0.0));
        if is_day {
            if entry.0.is_none() {
                entry.0 = Some(temp);
            }
        } else {
            entry.1 = Some(entry.1.map(|prev| prev.min(temp)).unwrap_or(temp));
        }
        if pop > entry.2 {
            entry.2 = pop;
        }
    }

    #[derive(Clone)]
    struct HrDayAcc {
        count: usize,
        hr_max: f64,
        hr_min: f64,
        day_max: Option<f64>,
        morn_min: Option<f64>,
        block_pop: [Option<f64>; 4],
    }
    let mut by_date_hr: HashMap<String, HrDayAcc> = HashMap::new();

    if let Some(ref hu) = hourly_url_opt {
        if !crate::services::rate_limit::is_cooling_down("nws") {
            if let Ok(raw_h) = client
                .get(hu)
                .header("User-Agent", user_agent)
                .header("Accept", "application/geo+json")
                .timeout(std::time::Duration::from_secs(12))
                .send()
                .await
            {
                if let Ok(ok_h) = crate::services::rate_limit::check_response("nws", raw_h, 300, 3600) {
                    if let Ok(ok_h2) = ok_h.error_for_status() {
                        if let Ok(hv) = ok_h2.json::<Value>().await {
                            if let Some(h_periods) = hv.pointer("/properties/periods").and_then(|v| v.as_array()) {
                                for hp in h_periods {
                                    let Some(start) = hp.get("startTime").and_then(|v| v.as_str()) else {
                                        continue;
                                    };
                                    let Some(date_str) = start.get(0..10) else {
                                        continue;
                                    };
                                    let Some(hr) = start.get(11..13).and_then(|h| h.parse::<u32>().ok()) else {
                                        continue;
                                    };
                                    let Some(temp) = hp.get("temperature").and_then(|v| v.as_f64()).filter(|t| t.is_finite()) else {
                                        continue;
                                    };
                                    let pop_opt = hp
                                        .pointer("/probabilityOfPrecipitation/value")
                                        .and_then(|v| v.as_f64())
                                        .filter(|p| p.is_finite() && *p >= 0.0)
                                        .map(|p| p.clamp(0.0, 100.0));
                                    let acc = by_date_hr.entry(date_str.to_string()).or_insert(HrDayAcc {
                                        count: 0,
                                        hr_max: f64::NEG_INFINITY,
                                        hr_min: f64::INFINITY,
                                        day_max: None,
                                        morn_min: None,
                                        block_pop: [None; 4],
                                    });
                                    acc.count += 1;
                                    acc.hr_max = acc.hr_max.max(temp);
                                    acc.hr_min = acc.hr_min.min(temp);
                                    if (6..=18).contains(&hr) {
                                        acc.day_max = Some(acc.day_max.map(|prev| prev.max(temp)).unwrap_or(temp));
                                    }
                                    if hr <= 9 {
                                        acc.morn_min = Some(acc.morn_min.map(|prev| prev.min(temp)).unwrap_or(temp));
                                    }
                                    if let Some(p_val) = pop_opt {
                                        let blk = ((hr / 6) as usize).min(3);
                                        acc.block_pop[blk] = Some(acc.block_pop[blk].map(|prev| prev.max(p_val)).unwrap_or(p_val));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut all_dates: std::collections::BTreeSet<String> = by_date_12h.keys().cloned().collect();
    for k in by_date_hr.keys() {
        all_dates.insert(k.clone());
    }

    let mut out = HashMap::new();
    for date in all_dates {
        let p12 = by_date_12h.get(&date).cloned();
        if let Some(h) = by_date_hr.get(&date).filter(|h| h.count >= 20 && h.hr_max.is_finite() && h.hr_min.is_finite()) {
            // True 24-hour `[00:00–23:59 CT]` calendar-day extrema:
            // - Captures midnight warm-sector highs & 23:59 CT evening cold-front plunges (`h.hr_max` / `h.hr_min`).
            // - Preserves genuine inter-hour afternoon peaks / sunrise dips from 12h period extrema ONLY when
            //   consistent (within 2.5°F) with that same day's daytime/morning hourly curve (preventing previous-evening
            //   warm-advection lows from contaminating the next calendar day!).
            let mut hi = h.hr_max;
            let mut lo = h.hr_min;
            let mut pop12_max = 0.0_f64;
            if let Some((hi_12_opt, lo_12_opt, p12_pop)) = p12 {
                pop12_max = p12_pop;
                if let (Some(h12), Some(dm)) = (hi_12_opt, h.day_max) {
                    if (h12 - dm).abs() <= 2.5 {
                        hi = hi.max(h12);
                    }
                }
                if let (Some(l12), Some(mm)) = (lo_12_opt, h.morn_min) {
                    if (mm - l12).abs() <= 2.5 {
                        lo = lo.min(l12);
                    }
                }
            }
            let valid_blocks: Vec<f64> = h
                .block_pop
                .iter()
                .filter_map(|b| b.map(|v| (v / 100.0).clamp(0.0, 1.0)))
                .collect();
            let pop24 = if valid_blocks.len() >= 2 {
                let p_max = valid_blocks.iter().copied().fold(0.0_f64, f64::max);
                let dry_prod = valid_blocks.iter().fold(1.0_f64, |acc, &pi| acc * (1.0 - pi));
                let p_ind = 1.0 - dry_prod;
                ((p_max + 0.45 * (p_ind - p_max)) * 100.0).max(pop12_max).clamp(0.0, 100.0)
            } else {
                pop12_max.clamp(0.0, 100.0)
            };
            out.insert(date, (hi, lo.min(hi), pop24));
        } else if let Some((Some(hi), Some(lo), pop)) = p12 {
            out.insert(date, (hi, lo, pop));
        }
    }
    Some(out)
}

/// Logs future pre-arrival hourly temperature & wind predictions (Hours +1..+12) for any of our
/// 10 tracked Arkansas ASOS hubs. Zero extra API calls — piggybacks on normal Home pre-warming.
pub fn log_home_hourly_predictions(
    cache: &CacheStore,
    location_id: &str,
    station_id: &str,
    hourly: &[HourlyForecast],
) {
    if !VERIFICATION_HUB_IDS.contains(&location_id) || station_id.is_empty() {
        return;
    }
    for slot in hourly.iter().skip(1).take(12) {
        let Some(target_hour_ct) = slot.time_iso.get(0..16) else {
            continue;
        };
        let Some(local_hour_ct) = slot.time_iso.get(11..13).and_then(|h| h.parse::<u32>().ok()) else {
            continue;
        };
        let pred_temp = 0.5 * (slot.temp_min_f as f64 + slot.temp_max_f as f64);
        cache.upsert_hourly_verification_forecast(
            station_id,
            target_hour_ct,
            local_hour_ct,
            pred_temp,
            Some(slot.wind_mph as f64),
        );
    }
}

/// Logs pre-arrival `1D METRo` Batesville surface-skin trajectories (Hours `+1..+12` vs USCRN Batesville IR `SUR_TEMP`),
/// daily `FZFG` maximum probability across all 32 tracked Arkansas hubs, and pre-onset `[t10, t50, t90]` arrival windows.
pub fn log_home_hazard_and_pavement_predictions(
    cache: &CacheStore,
    location_id: &str,
    station_id: &str,
    hourly: &[HourlyForecast],
    weekly: &[crate::models::DailyForecast],
    arrival_timings: Option<&crate::models::HazardArrivalTimings>,
) {
    if !VERIFICATION_HUB_IDS.contains(&location_id) || station_id.is_empty() {
        return;
    }
    // 1. Pre-issued daily FZFG probability for tomorrow (Day 1, pure pre-onset!) and today (before 05:00 CT)
    let now_u = Utc::now();
    let now_ct = now_u + ChronoDuration::hours(central_utc_offset_hours(now_u));
    let cur_hr_ct = chrono::Timelike::hour(&now_ct);
    for (di, d) in weekly.iter().take(3).enumerate() {
        if di == 0 && cur_hr_ct >= 6 {
            continue;
        }
        let fz_p = d.freezing_fog_pct.unwrap_or(0) as f64;
        cache.upsert_fzfg_daily_forecast(station_id, &d.date, fz_p);
    }

    // 2. Pre-onset `[t10, t50, t90]` arrival windows (`precip_onset` & `freeze_32f`) when not already ongoing
    if let Some(at) = arrival_timings {
        let ev_date = now_ct.format("%Y-%m-%d").to_string();
        for (kind, win_opt) in [("precip_onset", &at.precip_onset), ("freeze_32f", &at.freeze_32f)] {
            if let Some(w) = win_opt.as_ref().filter(|w| !w.is_ongoing && w.prob_pct >= 30) {
                if let (Some(t10), Some(t50), Some(t90)) = (w.t10_epoch, w.t50_epoch, w.t90_epoch) {
                    if t10 > now_u.timestamp() {
                        cache.upsert_arrival_window_forecast(station_id, &ev_date, kind, t10, t50, t90, w.prob_pct);
                    }
                }
            }
        }
    }

    // 3. At Batesville (`batesville-ar` / `KBVX`), solve `1D METRo` natural-albedo reference skin & road/bridge
    //    for Hours `+1..+12` and log pre-arrival predictions for verification against NOAA USCRN Batesville `SUR_TEMP`!
    if location_id == "batesville-ar" && hourly.len() >= 6 {
        let off_h = central_utc_offset_hours(now_u);
        let mut forcings = Vec::with_capacity(hourly.len());
        let mut slot_utc_tags = Vec::with_capacity(hourly.len());
        for slot in hourly.iter().take(16) {
            let Some(nd_ct) = chrono::NaiveDateTime::parse_from_str(
                slot.time_iso.get(0..16).unwrap_or(""),
                "%Y-%m-%dT%H:%M",
            )
            .ok() else {
                continue;
            };
            let valid_utc = DateTime::<Utc>::from_naive_utc_and_offset(
                nd_ct - ChronoDuration::hours(off_h),
                Utc,
            );
            let air_f = 0.5 * (slot.temp_min_f as f64 + slot.temp_max_f as f64);
            let rh = (0.5 * (slot.humidity_min_pct as f64 + slot.humidity_max_pct as f64)).clamp(15.0, 100.0);
            let dew_f = compute_dewpoint_f(air_f, rh).min(air_f);
            let cond_lc = slot.condition.to_ascii_lowercase();
            let cloud_pct = if cond_lc.contains("clear") || cond_lc.contains("sunny") {
                12.0
            } else if cond_lc.contains("partly") {
                45.0
            } else if cond_lc.contains("mostly cloudy") {
                78.0
            } else {
                92.0
            };
            let p_in = if slot.precip_chance_pct >= 65 {
                0.04
            } else if slot.precip_chance_pct >= 40 {
                0.01
            } else {
                0.0
            };
            let is_frz_p = matches!(
                slot.precip_type.as_str(),
                "Snow" | "Sleet" | "Freezing Rain" | "Wintry Mix"
            );
            let is_fzfg = slot.freezing_fog_pct.unwrap_or(0) >= 30;
            slot_utc_tags.push(valid_utc.format("%Y-%m-%dT%H:00Z").to_string());
            forcings.push(crate::services::road_weather::RoadForcingHour {
                valid_utc,
                air_temp_f: air_f,
                dewpoint_f: dew_f,
                wind_mph: slot.wind_mph as f64,
                cloud_pct,
                precip_in: p_in,
                pop_pct: slot.precip_chance_pct as f64,
                is_frozen_precip: is_frz_p,
                is_freezing_fog: is_fzfg,
                snow_cover_in: 0.0,
            });
        }
        if forcings.len() >= 4 {
            // Prepend 8 hours of Crank-Nicolson thermal spin-up anchored to slot 0 so subsurface nodes
            // equilibrate before logging ahead-of-time (`>= +1h`, immutably locked via `DO NOTHING`) skin forecasts!
            let spin_n = 8usize;
            let f0 = forcings[0];
            let mut spun_forcings = Vec::with_capacity(spin_n + forcings.len());
            for back in (1..=spin_n).rev() {
                let mut fb = f0;
                fb.valid_utc = f0.valid_utc - ChronoDuration::hours(back as i64);
                spun_forcings.push(fb);
            }
            spun_forcings.extend_from_slice(&forcings);
            let solved = crate::services::road_weather::solve_bridge_and_road_series(
                crate::services::road_weather::USCRN_BATESVILLE_LAT,
                crate::services::road_weather::USCRN_BATESVILLE_LON,
                crate::services::road_weather::USCRN_BATESVILLE_ELEV_FT,
                &spun_forcings,
            );
            // Skip `spin_n` + index 0 (current hour) so only spun-up ahead-of-time (`+1..+12h`) predictions are locked
            for (tag_utc, s) in slot_utc_tags.iter().skip(1).zip(solved.iter().skip(spin_n + 1)).take(12) {
                cache.upsert_pavement_skin_forecast(
                    tag_utc,
                    s.natural_skin_temp_f,
                    s.road_temp_f,
                    s.bridge_temp_f,
                );
            }
        }
    }
}

pub fn verify_uscrn_batesville_skin_now(cache: &CacheStore) -> bool {
    if let Some(obs) = crate::services::road_weather::current_uscrn_batesville_obs() {
        // Strictly use exact `:00Z` `hourly02` `hourly_skin_temp_f` so `:55Z` `subhourly01` updates never shift phase!
        if let Some(skin_f) = obs.hourly_skin_temp_f {
            if !obs.target_hour_utc.is_empty() {
                return cache.record_pavement_skin_observation(&obs.target_hour_utc, skin_f);
            }
        }
    }
    false
}

/// Records a `360° QVP` rapid melting-layer collapse alert from a rendered NEXRAD Level II sweep JSON
/// so subsequent 5-minute ASOS/AWOS METARs within 140 km can verify surface wintry changeover within `+3h`.
pub fn log_qvp_scan_if_rapid_collapse(cache: &CacheStore, site_id: &str, radar_json: &Value) {
    let Some(qvp) = radar_json.get("qvp") else { return };
    let rapid = qvp.get("rapid_collapse").and_then(|v| v.as_bool()).unwrap_or(false);
    let bb_det = qvp.get("bright_band_detected").and_then(|v| v.as_bool()).unwrap_or(false);
    if !rapid || !bb_det {
        return;
    }
    let Some(bb_km) = qvp.get("bright_band_km").and_then(|v| v.as_f64()).filter(|v| v.is_finite()) else {
        return;
    };
    let desc_m_hr = qvp
        .get("descent_rate_m_hr")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let now_u = Utc::now();
    let hr_utc = now_u.format("%Y-%m-%dT%H:00Z").to_string();
    cache.upsert_qvp_rapid_collapse_alert(site_id, &hr_utc, bb_km, desc_m_hr, now_u.timestamp());
}

/// Matches live 5-minute FAA ASOS observations against pre-logged hourly forecasts for the
/// current Central Time hour across all tracked Arkansas ASOS hubs (zero extra API calls).
pub fn verify_hourly_against_live_mesh(cache: &CacheStore, mesh: &[DomainStationObs]) -> usize {
    let now_utc = Utc::now();
    let now_ep = now_utc.timestamp();
    let now_ct = now_utc + ChronoDuration::hours(central_utc_offset_hours(now_utc));
    let cur_hour_ct = now_ct.format("%Y-%m-%dT%H:00").to_string();
    let cur_date_ct = now_ct.format("%Y-%m-%d").to_string();

    let tracked_stations: [&str; 32] = [
        "KLIT", "KSRC", "KORK", "KCXW", "KLRF", "KSUZ", "KBDQ", "KHOT",
        "KADF", "KMEZ", "KDEQ", "KTXK", "KCDH", "KELD", "KPBF", "KSGT",
        "KLLQ", "KDRP", "KAWM", "KJBR", "KHKA", "KARG", "KBVX", "KBPK",
        "KHRO", "KRUE", "KFSM", "KFYV", "KASG", "KROG", "KXNA", "KSLG",
    ];
    let nexrad_anchors: [(&str, f64, f64); 7] = [
        ("KLZK", 34.8364, -92.2622),
        ("KSRX", 35.2906, -94.3619),
        ("KNQA", 35.3447, -89.8733),
        ("KSHV", 32.4508, -93.8414),
        ("KSGF", 37.2353, -93.4006),
        ("KDGX", 32.2800, -89.9844),
        ("KPAH", 37.0683, -88.7719),
    ];
    let _ = verify_uscrn_batesville_skin_now(cache);

    let mut matched = 0usize;
    for st in mesh {
        let sid = st.station_id.trim().to_uppercase();
        let desc_lc = st
            .obs
            .description
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_winter_metar = desc_lc.contains("snow")
            || desc_lc.contains("sleet")
            || desc_lc.contains("ice pellets")
            || desc_lc.contains("freezing rain")
            || desc_lc.contains("freezing drizzle")
            || desc_lc.contains("wintry");
        if is_winter_metar {
            for &(rad_id, rlat, rlon) in &nexrad_anchors {
                if haversine_miles(st.lat, st.lon, rlat, rlon) <= 90.0 {
                    cache.record_qvp_winter_obs_hit(rad_id, now_ep);
                }
            }
        }
        if !tracked_stations.iter().any(|&t| t == sid) {
            continue;
        }
        if let Some(temp_f) = st.obs.temp_f {
            if cache.record_hourly_verification_obs(&sid, &cur_hour_ct, temp_f, st.obs.wind_mph) {
                matched += 1;
            }
            let fzfg_hit = st.obs.freezing_fog
                || desc_lc.contains("freezing fog")
                || (temp_f <= 32.2 && st.obs.visibility_mi.map(|v| v < 1.0).unwrap_or(false) && !is_winter_metar);
            cache.record_fzfg_live_obs(&sid, &cur_date_ct, fzfg_hit, st.obs.visibility_mi, Some(temp_f));
            cache.record_arrival_window_obs(&sid, "freeze_32f", now_ep, temp_f <= 32.0);
        }
        let precip_active = is_winter_metar
            || desc_lc.contains("rain")
            || desc_lc.contains("drizzle")
            || desc_lc.contains("shower")
            || desc_lc.contains("thunderstorm")
            || desc_lc.contains("storm");
        cache.record_arrival_window_obs(&sid, "precip_onset", now_ep, precip_active);
    }
    matched
}

fn today_central_date_str() -> String {
    let now_utc = Utc::now();
    (now_utc + ChronoDuration::hours(central_utc_offset_hours(now_utc)))
        .format("%Y-%m-%d")
        .to_string()
}

/// SPC Convective Day (12Z–12Z): 00:00–11:59 UTC belongs to the PREVIOUS convective date so
/// overnight Arkansas severe outbreaks (00:00–05:59 CT) align 1-to-1 with NOAA SPC WCM reports!
fn convective_day_date_str() -> String {
    (Utc::now() - ChronoDuration::hours(12))
        .format("%Y-%m-%d")
        .to_string()
}

/// Logs Day 1 Severe probabilities (Tornado/Wind/Hail/Combined) for all tracked Arkansas hubs
/// into `verification_storm_events` using the exact SPC convective target date (preventing
/// 06Z–12Z rollover from overwriting yesterday's storm verification row!).
pub fn log_day1_severe_predictions(cache: &CacheStore, target_date_opt: Option<&str>, points: &[SeverePoint]) {
    let fallback = convective_day_date_str();
    let target_date = target_date_opt.unwrap_or(&fallback);
    for pt in points {
        if !VERIFICATION_HUB_IDS.contains(&pt.id.as_str()) {
            continue;
        }
        let loc = find_location(Some(&pt.id));
        let combined_sev = pt
            .tornado_prob_pct
            .max(pt.wind_prob_pct)
            .max(pt.hail_prob_pct);
        cache.upsert_storm_verification_forecast(
            &target_date,
            &pt.id,
            &loc.asos_station,
            combined_sev,
            pt.tornado_prob_pct,
            pt.wind_prob_pct,
            pt.hail_prob_pct,
            None,
        );
    }
}

/// Logs Day 1 QPF (Most-Likely midpoint rainfall in inches) for all tracked Arkansas hubs
/// into `verification_storm_events` (zero extra API calls; piggybacks on Day 1 Precip map).
pub fn log_day1_precip_predictions(cache: &CacheStore, points: &[PrecipPoint]) {
    let target_date = today_central_date_str();
    for pt in points {
        if !VERIFICATION_HUB_IDS.contains(&pt.id.as_str()) {
            continue;
        }
        let loc = find_location(Some(&pt.id));
        let mid_qpf = 0.5 * (pt.most_likely_min_in + pt.most_likely_max_in);
        cache.upsert_storm_verification_forecast(
            &target_date,
            &pt.id,
            &loc.asos_station,
            0,
            0,
            0,
            0,
            Some(mid_qpf.max(0.0)),
        );
    }
}

/// RFC-4180 aware CSV line splitter so quoted commas in SPC Location/Comments never shift Lat/Lon columns.
fn split_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    cur.push('"');
                    let _ = chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                fields.push(std::mem::take(&mut cur));
            }
            _ => cur.push(c),
        }
    }
    fields.push(cur);
    fields
}

/// Parse official NOAA SPC storm report CSV (`Time,F_Scale/Speed/Size,Location,County,State,Lat,Lon,Comments`)
/// returning `(lat, lon)` coordinates for every valid report row.
fn parse_spc_report_coords(csv_text: &str) -> Vec<(f64, f64)> {
    let mut coords = Vec::new();
    for (idx, line) in csv_text.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols = split_csv_line(line);
        if cols.len() < 7 {
            continue;
        }
        let lat = cols[5].trim().parse::<f64>().ok();
        let lon = cols[6].trim().parse::<f64>().ok();
        if let (Some(la), Some(lo)) = (lat, lon) {
            if la.is_finite() && lo.is_finite() && (20.0..=55.0).contains(&la) && (-130.0..=-60.0).contains(&lo) {
                coords.push((la, lo));
            }
        }
    }
    coords
}

async fn fetch_spc_dated_coords(
    client: &Client,
    user_agent: &str,
    yymmdd: &str,
    kind: &str,
) -> Option<Vec<(f64, f64)>> {
    let urls = [
        format!("https://www.spc.noaa.gov/climo/reports/{}_rpts_filtered_{}.csv", yymmdd, kind),
        format!("https://www.spc.noaa.gov/climo/reports/{}_rpts_{}.csv", yymmdd, kind),
    ];
    for url in urls {
        if crate::services::rate_limit::check_or_err("spc").is_err() {
            return None;
        }
        if let Ok(resp) = client
            .get(&url)
            .header("User-Agent", user_agent)
            .timeout(std::time::Duration::from_secs(12))
            .send()
            .await
        {
            let Ok(resp) = crate::services::rate_limit::check_response("spc", resp, 300, 3600) else {
                return None;
            };
            if resp.status().is_success() {
                if let Ok(text) = resp.text().await {
                    return Some(parse_spc_report_coords(&text));
                }
            }
        }
    }
    None
}

/// Samples NOAA MRMS 1 km Multi-Sensor 24h QPE (Pass2) from AWS Open Data for all 10 Arkansas hubs.
async fn fetch_mrms_24h_qpe_for_date(target_date: &str) -> HashMap<String, f64> {
    let mut out = HashMap::new();
    // Strictly validate YYYY-MM-DD before invoking worker subprocess
    if chrono::NaiveDate::parse_from_str(target_date, "%Y-%m-%d").is_err() {
        return out;
    }
    let env_py = std::env::var("HEELER_PYTHON_BIN").ok().filter(|p| std::path::Path::new(p).exists());
    let py = env_py.unwrap_or_else(|| {
        if std::path::Path::new("../backend/.venv/bin/python").exists() {
            "../backend/.venv/bin/python".to_string()
        } else if std::path::Path::new("backend/.venv/bin/python").exists() {
            "backend/.venv/bin/python".to_string()
        } else {
            "python3".to_string()
        }
    });
    let script = if std::path::Path::new("../backend/mrms_qpe_worker.py").exists() {
        "../backend/mrms_qpe_worker.py"
    } else {
        "backend/mrms_qpe_worker.py"
    };

    let mut cmd = tokio::process::Command::new(&py);
    cmd.arg(script).arg(target_date).kill_on_drop(true);
    let Ok(Ok(output)) =
        tokio::time::timeout(std::time::Duration::from_secs(35), cmd.output()).await
    else {
        return out;
    };
    if !output.status.success() {
        return out;
    }
    let Ok(val) = serde_json::from_slice::<Value>(&output.stdout) else {
        return out;
    };
    if let Some(obj) = val.get("stations").and_then(|v| v.as_object()) {
        for (stn, q) in obj {
            if let Some(inches) = q.as_f64().filter(|v| v.is_finite() && *v >= 0.0) {
                out.insert(stn.clone(), inches);
            }
        }
    }
    out
}

/// Verifies yesterday's Day 1 Severe & QPF predictions against official NOAA SPC Local Storm Reports
/// (exact 25-statute-mile SPC verification radius) and NOAA MRMS 1 km Multi-Sensor 24h QPE
/// (with automatic AR ASOS rain-gauge backup).
pub async fn verify_yesterday_storms_and_qpe(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
) -> usize {
    use chrono::Timelike;
    let now_utc = Utc::now();
    // SPC convective day runs 12Z -> 12Z; wait until >= 12Z before finalizing yesterday's exact dated CSV
    if now_utc.hour() < 12 {
        return 0;
    }
    let yest_date = (now_utc + ChronoDuration::hours(central_utc_offset_hours(now_utc))
        - ChronoDuration::days(1))
    .date_naive();
    let yesterday_ct = yest_date.format("%Y-%m-%d").to_string();
    let yymmdd = yest_date.format("%y%m%d").to_string();

    let (torn_opt, wind_opt, hail_opt, mrms_qpe) = tokio::join!(
        fetch_spc_dated_coords(client, user_agent, &yymmdd, "torn"),
        fetch_spc_dated_coords(client, user_agent, &yymmdd, "wind"),
        fetch_spc_dated_coords(client, user_agent, &yymmdd, "hail"),
        fetch_mrms_24h_qpe_for_date(&yesterday_ct),
    );
    // Require ALL THREE SPC CSV feeds (tornado, wind, hail) before permanently recording storm verification
    // so a transient failure on one CSV never locks an active tornado outbreak as 0 reports!
    let (Some(torn_pts), Some(wind_pts), Some(hail_pts)) = (torn_opt, wind_opt, hail_opt) else {
        return 0;
    };

    let mut verified = 0usize;
    for hub_id in VERIFICATION_HUB_IDS {
        let loc = find_location(Some(hub_id));
        let count_25mi = |pts: &[(f64, f64)]| -> usize {
            pts.iter()
                .filter(|(la, lo)| haversine_miles(loc.lat, loc.lon, *la, *lo) <= 25.0)
                .count()
        };
        let n_torn = count_25mi(&torn_pts);
        let n_wind = count_25mi(&wind_pts);
        let n_hail = count_25mi(&hail_pts);
        let total_rpts = n_torn + n_wind + n_hail;

        let (actual_qpe, qpe_src) = if let Some(m) = mrms_qpe.get(&loc.asos_station).copied() {
            (Some(m), "NOAA MRMS 1km")
        } else if let Some(a) = cache.get_observed_precip_in(&loc.asos_station, &yesterday_ct) {
            (Some(a), "AR ASOS Gauge")
        } else {
            (None, "Unavailable")
        };

        if cache.record_storm_verification_obs(
            &yesterday_ct,
            &loc.id,
            &loc.asos_station,
            total_rpts,
            n_torn,
            n_wind,
            n_hail,
            actual_qpe,
            qpe_src,
        ) {
            verified += 1;
        }
    }
    verified
}

/// Classifies any `(lat, lon)` + elevation (`ft`) inside Arkansas into its official USGS/AGS
/// physiographic province (`None` when outside Arkansas political borders).
fn classify_arkansas_physiographic_region(lat: f64, lon: f64, elev_ft: f64) -> Option<&'static str> {
    if !(33.004..=36.500).contains(&lat) || lon < -94.618 {
        return None;
    }
    // Approximate eastern Mississippi River + Missouri Bootheel border of Arkansas
    let east_border_lon = if lat >= 36.00 {
        -89.96 - (lat - 36.00) * 0.42
    } else if lat >= 35.00 {
        -90.15 + (lat - 35.00) * 0.35
    } else if lat >= 34.00 {
        -90.92 + (lat - 34.00) * 0.65
    } else {
        -91.15 + (lat - 33.00) * 0.22
    };
    if lon > east_border_lon {
        return None;
    }
    // Southwest corner west of Texarkana before Oklahoma border steps west at ~33.65°N
    if lat < 33.55 && lon < -94.06 {
        return None;
    }

    // 1. Crowley's Ridge: narrow elevated loess ridge rising >=255 ft above the flat Delta plain
    if (34.55..=36.50).contains(&lat) && (-91.05..=-90.38).contains(&lon) && elev_ft >= 255.0 {
        return Some("Crowley's Ridge");
    }
    // 2. Mississippi Alluvial Plain (Delta): east of the Fall Line (`~Little Rock -> Searcy -> Pocahontas`)
    let fall_line_lon = -92.32 + (lat - 34.74) * 0.68;
    if lon >= fall_line_lon && elev_ft < 315.0 {
        return Some("Mississippi Alluvial Plain (Delta)");
    }
    // 3. Ozark Plateaus: northern highlands >= 35.46°N west of the Fall Line
    if lat >= 35.46 {
        return Some("Ozark Plateaus");
    }
    // 4. Arkansas River Valley: trough between Ozarks and Ouachitas (`34.88..35.46°N`, `<950 ft`)
    if (34.88..35.46).contains(&lat) && elev_ft < 950.0 {
        return Some("Arkansas River Valley");
    }
    // 5. Ouachita Mountains: folded east-west ridges (`34.15..35.15°N` or `>=500 ft`)
    if lat >= 34.32 || elev_ft >= 480.0 {
        return Some("Ouachita Mountains");
    }
    // 6. West Gulf Coastal Plain: southern pine/timber rolling plain
    Some("West Gulf Coastal Plain")
}

/// Computes Roberts & Lean (2008 MWR) Fractions Skill Score (`FSS`) over a `5×5` (`~22–25 km`)
/// neighborhood window on `grid_n × grid_n` forecast and MRMS QPE planes.
fn compute_fss_5x5(
    fcst: &[f32],
    obs: &[f32],
    mask: &[bool],
    grid_n: usize,
    thresh_in: f32,
) -> Option<f64> {
    if fcst.len() != grid_n * grid_n || obs.len() != grid_n * grid_n || mask.len() != grid_n * grid_n {
        return None;
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    let mut valid_cells = 0usize;
    for r in 0..grid_n {
        for c in 0..grid_n {
            let idx = r * grid_n + c;
            if !mask[idx] {
                continue;
            }
            let r0 = r.saturating_sub(2);
            let r1 = (r + 2).min(grid_n - 1);
            let c0 = c.saturating_sub(2);
            let c1 = (c + 2).min(grid_n - 1);
            let mut f_hits = 0usize;
            let mut o_hits = 0usize;
            let mut n_box = 0usize;
            for rr in r0..=r1 {
                for cc in c0..=c1 {
                    let k = rr * grid_n + cc;
                    let fv = fcst[k];
                    let ov = obs[k];
                    if fv.is_finite() && ov.is_finite() {
                        n_box += 1;
                        if fv >= thresh_in {
                            f_hits += 1;
                        }
                        if ov >= thresh_in {
                            o_hits += 1;
                        }
                    }
                }
            }
            if n_box >= 9 {
                let f_frac = f_hits as f64 / n_box as f64;
                let o_frac = o_hits as f64 / n_box as f64;
                num += (f_frac - o_frac).powi(2);
                den += f_frac * f_frac + o_frac * o_frac;
                valid_cells += 1;
            }
        }
    }
    if valid_cells >= 20 && den > 1e-6 {
        Some((1.0 - num / den).clamp(0.0, 1.0))
    } else {
        None
    }
}

/// Archives lead-locked `128×128` daily forecast slices BEFORE the target day expires:
///   - `nbm_ar128_YYYY-MM-DD.bin` : raw operational NOAA NBM v5.1 2.5 km baseline (`tmax_f`, `tmin_f`, `qpf_in`)
///   - `fcst_ar128_YYYY-MM-DD.bin`: true Heeler multi-model (`nbm` + `hrrr`/`rrfs`) + `1 km USGS 3DEP DEM/CDI`
///                                  cold-air drainage + `ML-MOS v9` (31-feature nocturnal Low & High) spatial forecast!
/// Never overwrites an already-locked archive file.
pub fn archive_lead_locked_forecast_rasters(
    cache: Option<&CacheStore>,
    data_dir: &str,
    ml_mos: Option<&MlMosEngine>,
) {
    let rasters_dir = std::path::Path::new(data_dir).join("radar_cache").join("rasters");
    let src_path = rasters_dir.join("nbm_ar128.bin");
    let Some(bundle) = crate::services::ar_rasters::ArRasterBundle::from_file(&src_path) else {
        return;
    };
    let hrrr_bundle = crate::services::ar_rasters::ArRasterBundle::from_file(&rasters_dir.join("hrrr_ar128.bin"));
    let rrfs_bundle = crate::services::ar_rasters::ArRasterBundle::from_file(&rasters_dir.join("rrfs_ar128.bin"));
    let arch_dir = rasters_dir.join("archive");
    let _ = std::fs::create_dir_all(&arch_dir);

    let now_utc = Utc::now();
    let today_ct = (now_utc + ChronoDuration::hours(central_utc_offset_hours(now_utc)))
        .date_naive();
    let sw_adaptive = cache
        .map(|c| c.compute_adaptive_calibration("", 30))
        .unwrap_or_default();
    let nbm_hb = sw_adaptive.model_high_bias_f.get("noaa_nbm_s3").copied().unwrap_or(0.0);
    let nbm_lb = sw_adaptive.model_low_bias_f.get("noaa_nbm_s3").copied().unwrap_or(0.0);

    let write_hwn1_three = |dest: &std::path::Path, tmp: &std::path::Path, model_tag: &str, t_date: &str, p1: &[f32], p2: &[f32], p3: &[f32]| {
        let hdr = serde_json::json!({
            "model": model_tag,
            "cycle_utc": bundle.timestamp_utc,
            "grid_n": bundle.grid_n,
            "dom_south": bundle.dom_south,
            "dom_north": bundle.dom_north,
            "dom_west": bundle.dom_west,
            "dom_east": bundle.dom_east,
            "dates": [t_date],
            "layers": ["tmax_f", "tmin_f", "qpf_in"],
        });
        if let Ok(hdr_bytes) = serde_json::to_vec(&hdr) {
            let mut buf = Vec::with_capacity(8 + hdr_bytes.len() + p1.len() * 12);
            buf.extend_from_slice(b"HWN1");
            buf.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(&hdr_bytes);
            for plane in [p1, p2, p3] {
                for &v in plane {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            if std::fs::write(tmp, &buf).is_ok() {
                let _ = std::fs::rename(tmp, dest);
            }
        }
    };

    // Only archive `offset_days in [0, 1]` where `nbm_ar128.bin` (`f001..f036`) carries real sub-daily `h:` slices
    // for 31-feature ML-MOS v9 nocturnal Low (`offset_days = 2` is >36h out and has zero `h:` slices!).
    for offset_days in [0i64, 1] {
        // Lock Day 0 strictly before 06:00 UTC (midnight CST) so NBM's pre-dawn 00Z-12Z TMIN window is intact
        if offset_days == 0 && chrono::Timelike::hour(&now_utc) >= 6 {
            continue;
        }
        let target_nd = today_ct + ChronoDuration::days(offset_days);
        let target_date = target_nd.format("%Y-%m-%d").to_string();
        let dest_heeler = arch_dir.join(format!("fcst_ar128_{}.bin", target_date));
        let dest_nbm = arch_dir.join(format!("nbm_ar128_{}.bin", target_date));
        if dest_heeler.exists() && dest_nbm.exists() {
            continue;
        }

        let k_hi = format!("d:{}:tmax_f", target_date);
        let k_lo = format!("d:{}:tmin_f", target_date);
        let k_qp = format!("d:{}:qpf_in", target_date);
        let k_pop = format!("d:{}:pop12", target_date);
        let (Some(p_hi), Some(p_lo), Some(p_qp)) = (
            bundle.plane(&k_hi),
            bundle.plane(&k_lo),
            bundle.plane(&k_qp),
        ) else {
            continue;
        };
        if p_hi.iter().filter(|v| v.is_finite()).count() < 8_000
            || p_lo.iter().filter(|v| v.is_finite()).count() < 8_000
        {
            continue;
        }
        let p_pop_opt = bundle.plane(&k_pop);

        // Extract pre-dawn (`02..07 CT`) & morning/evening (`00..09 CT` / `19..23 CT`) slices from `nbm_ar128.bin`
        let mut nbm_pd_wind = Vec::new();
        let mut nbm_pd_cloud = Vec::new();
        let mut nbm_pd_dew = Vec::new();
        let mut nbm_morn_t = Vec::new();
        let mut nbm_eve_t = Vec::new();
        for hr in [2u32, 3, 4, 5, 6, 7] {
            if let Some(p) = bundle.plane(&format!("h:{}T{:02}:00:wind_mph", target_date, hr)) { nbm_pd_wind.push(p); }
            if let Some(p) = bundle.plane(&format!("h:{}T{:02}:00:cloud_pct", target_date, hr)) { nbm_pd_cloud.push(p); }
            if let Some(p) = bundle.plane(&format!("h:{}T{:02}:00:dew_f", target_date, hr)) { nbm_pd_dew.push(p); }
        }
        for hr in 0..=9u32 {
            if let Some(p) = bundle.plane(&format!("h:{}T{:02}:00:temp_f", target_date, hr)) { nbm_morn_t.push(p); }
        }
        for hr in 19..=23u32 {
            if let Some(p) = bundle.plane(&format!("h:{}T{:02}:00:temp_f", target_date, hr)) { nbm_eve_t.push(p); }
        }
        // On `offset_days == 1` (`00Z`/`06Z` cycles where `f036` stops at `06`/`12 CT`), wait until afternoon `12Z`/`18Z`
        // NBM covers `target_date` through evening (`19..23 CT`) so both rasters lock at identical lead with full 31-feat v9 coverage!
        if offset_days == 1 && (nbm_pd_wind.len() < 3 || nbm_morn_t.len() < 4 || nbm_eve_t.len() < 2) {
            continue;
        }

        // 1. Always archive raw NBM v5.1 2.5 km baseline untouched at the exact same lead epoch as Heeler
        if !dest_nbm.exists() {
            let tmp_nbm = arch_dir.join(format!(".nbm_ar128_{}.tmp", target_date));
            write_hwn1_three(&dest_nbm, &tmp_nbm, "noaa_nbm_v51_ar128_lead_locked", &target_date, p_hi, p_lo, p_qp);
        }
        if dest_heeler.exists() {
            continue;
        }

        // 2. Build true Heeler 128×128 (`16,384`-pixel) spatial forecast blending NBM + HRRR/RRFS + 1 km DEM/CDI + ML-MOS v9
        let gn = bundle.grid_n;
        let n_px = gn * gn;
        let doy = chrono::Datelike::ordinal(&target_nd);
        let day_month = chrono::Datelike::month(&target_nd);

        // Collect sub-daily hourly slices for `target_date` from `hrrr_ar128.bin` and `rrfs_ar128.bin`,
        // guarding against sparse 3h/6h partial-day diurnal clipping and integrating 1-hour `qpf_in` rates by step `dt_h`!
        let collect_cam_extrema = |cam_opt: Option<&crate::services::ar_rasters::ArRasterBundle>| -> (Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>) {
            let Some(cam) = cam_opt else { return (None, None, None); };
            if cam.grid_n != gn {
                return (None, None, None);
            }
            let mut hi_v = vec![f32::NEG_INFINITY; n_px];
            let mut lo_v = vec![f32::INFINITY; n_px];
            let mut present_t_hrs = Vec::new();
            let mut q_planes: Vec<(u32, &[f32])> = Vec::new();
            for hr in 0..24u32 {
                let kt = format!("h:{}T{:02}:00:temp_f", target_date, hr);
                if let Some(tp) = cam.plane(&kt) {
                    present_t_hrs.push(hr);
                    for i in 0..n_px {
                        let v = tp[i];
                        if v.is_finite() {
                            if v > hi_v[i] { hi_v[i] = v; }
                            if v < lo_v[i] { lo_v[i] = v; }
                        }
                    }
                }
                let kq = format!("h:{}T{:02}:00:qpf_in", target_date, hr);
                if let Some(qp) = cam.plane(&kq) {
                    q_planes.push((hr, qp));
                }
            }
            let has_aft_peak = present_t_hrs.iter().any(|h| (14..=16).contains(h));
            let has_predawn = present_t_hrs.iter().any(|h| (3..=7).contains(h));
            let has_late_eve = present_t_hrs.iter().any(|h| (20..=23).contains(h));
            let hi_out = (present_t_hrs.len() >= 7 && has_aft_peak).then_some(hi_v);
            let lo_out = (present_t_hrs.len() >= 7 && has_predawn && has_late_eve).then_some(lo_v);

            let qp_out = if q_planes.len() >= 6 {
                let span_cov = q_planes.last().unwrap().0.saturating_sub(q_planes[0].0);
                if span_cov >= 18 {
                    let mut qp_v = vec![0.0_f32; n_px];
                    for idx_q in 0..q_planes.len() {
                        let h_cur = q_planes[idx_q].0 as f32;
                        let left = if idx_q == 0 { h_cur.min(3.0) } else { 0.5 * (h_cur - q_planes[idx_q - 1].0 as f32) };
                        let right = if idx_q + 1 == q_planes.len() { (24.0 - h_cur).clamp(0.5, 3.0) } else { 0.5 * (q_planes[idx_q + 1].0 as f32 - h_cur) };
                        let dt_h = (left + right).clamp(1.0, 6.0);
                        let qp = q_planes[idx_q].1;
                        for i in 0..n_px {
                            if qp[i].is_finite() && qp[i] > 0.0 {
                                qp_v[i] += qp[i] * dt_h;
                            }
                        }
                    }
                    Some(qp_v)
                } else {
                    None
                }
            } else {
                None
            };
            (hi_out, lo_out, qp_out)
        };
        let (hrrr_hi, hrrr_lo, hrrr_qp) = collect_cam_extrema(hrrr_bundle.as_ref());
        let (rrfs_hi, rrfs_lo, rrfs_qp) = collect_cam_extrema(rrfs_bundle.as_ref());

        let mut h_hi_out = Vec::with_capacity(n_px);
        let mut h_lo_out = Vec::with_capacity(n_px);
        let mut h_qp_out = Vec::with_capacity(n_px);

        for r in 0..gn {
            let lat = bundle.dom_north - (r as f64 / (gn - 1).max(1) as f64) * (bundle.dom_north - bundle.dom_south);
            for c in 0..gn {
                let lon = bundle.dom_west + (c as f64 / (gn - 1).max(1) as f64) * (bundle.dom_east - bundle.dom_west);
                let idx = r * gn + c;
                let nh = p_hi[idx] as f64;
                let nl = p_lo[idx] as f64;
                let nq = p_qp[idx].max(0.0) as f64;
                if !nh.is_finite() || !nl.is_finite() {
                    h_hi_out.push(p_hi[idx]);
                    h_lo_out.push(p_lo[idx]);
                    h_qp_out.push(p_qp[idx]);
                    continue;
                }

                let mut raw_hi = nh;
                let mut raw_lo = nl;
                let mut raw_qp = nq;
                let mut spread_hi = 2.0_f64;
                let mut spread_lo = 2.2_f64;
                if let Some(ref hh) = hrrr_hi {
                    if hh[idx].is_finite() {
                        spread_hi = (nh - hh[idx] as f64).abs().clamp(0.5, 14.0);
                        raw_hi = 0.76 * raw_hi + 0.24 * (hh[idx] as f64);
                    }
                }
                if let Some(ref hl) = hrrr_lo {
                    if hl[idx].is_finite() {
                        spread_lo = (nl - hl[idx] as f64).abs().clamp(0.5, 14.0);
                        raw_lo = 0.76 * raw_lo + 0.24 * (hl[idx] as f64);
                    }
                }
                if let Some(ref hq) = hrrr_qp {
                    if hq[idx].is_finite() {
                        raw_qp = 0.75 * raw_qp + 0.25 * (hq[idx] as f64);
                    }
                }
                if let Some(ref rh) = rrfs_hi {
                    if rh[idx].is_finite() {
                        raw_hi = 0.85 * raw_hi + 0.15 * (rh[idx] as f64);
                    }
                }
                if let Some(ref rl) = rrfs_lo {
                    if rl[idx].is_finite() {
                        raw_lo = 0.85 * raw_lo + 0.15 * (rl[idx] as f64);
                    }
                }
                if let Some(ref rq) = rrfs_qp {
                    if rq[idx].is_finite() {
                        raw_qp = 0.85 * raw_qp + 0.15 * (rq[idx] as f64);
                    }
                }

                let avg_slice = |pls: &[&[f32]]| -> Option<f64> {
                    let mut s = 0.0_f64;
                    let mut cnt = 0usize;
                    for pl in pls {
                        let v = pl[idx] as f64;
                        if v.is_finite() {
                            s += v;
                            cnt += 1;
                        }
                    }
                    (cnt > 0).then(|| s / cnt as f64)
                };
                let min_slice = |pls: &[&[f32]]| -> Option<f64> {
                    let mut m = f64::INFINITY;
                    for pl in pls {
                        let v = pl[idx] as f64;
                        if v.is_finite() && v < m {
                            m = v;
                        }
                    }
                    m.is_finite().then_some(m)
                };
                let pw_opt = avg_slice(&nbm_pd_wind);
                let pc_opt = avg_slice(&nbm_pd_cloud);
                let pd_opt = avg_slice(&nbm_pd_dew);
                let fropa_opt = match (min_slice(&nbm_eve_t), min_slice(&nbm_morn_t)) {
                    (Some(ev), Some(mo)) => Some((ev - mo).clamp(-25.0, 15.0)),
                    _ => None,
                };
                let wind_m = pw_opt.unwrap_or(6.5).clamp(0.0, 45.0);
                let cloud_m = pc_opt.unwrap_or(45.0).clamp(0.0, 100.0);
                let dew_m = pd_opt.unwrap_or(raw_lo - 3.5);
                let det_pop = p_pop_opt
                    .map(|pp| (pp[idx] as f64).clamp(0.0, 100.0))
                    .unwrap_or_else(|| if raw_qp >= 0.05 { 60.0 } else { 15.0 });

                let ml_adj = if let Some(mos) = ml_mos.filter(|m| m.is_active()) {
                    let rh_m = crate::services::ml_mos::magnus_rh_pct(0.5 * (raw_hi + raw_lo), dew_m);
                    mos.predict_daily_adjustments(&MlMosInput {
                        ens_high_f: raw_hi,
                        ens_low_f: raw_lo,
                        model_hi_spread_f: spread_hi,
                        model_lo_spread_f: spread_lo,
                        nbm_minus_gfs_hi_f: 0.0,
                        nbm_minus_gfs_lo_f: 0.0,
                        dewpoint_mean_f: dew_m,
                        rh_mean_pct: rh_m,
                        wind_mean_mph: wind_m,
                        cloud_cover_pct: cloud_m,
                        ens_precip_in: raw_qp,
                        det_pop_pct: det_pop,
                        day_of_year: doy,
                        lat,
                        lon,
                        lead_day: (offset_days.max(1)) as usize,
                        predawn_wind_mph: pw_opt,
                        predawn_cloud_pct: pc_opt,
                        predawn_dew_f: pd_opt,
                        evening_fropa_drop_f: fropa_opt,
                    })
                } else {
                    MlMosAdjustment::default()
                };

                // Sub-grid 1 km USGS DEM/CDI terrain shift relative to 2.5 km NBM grid cell (`0.025°` box mean)
                let loc_topo = crate::services::topo::lookup_point_topo(data_dir, lat, lon);
                let coarse_topo = crate::services::topo::lookup_point_topo(
                    data_dir,
                    (lat / 0.03).round() * 0.03,
                    (lon / 0.03).round() * 0.03,
                );
                let hi_topo = snapped_grid_topo_delta_with_pcaps_f(
                    coarse_topo.as_ref(),
                    loc_topo.as_ref(),
                    1.0,
                    cloud_m,
                    wind_m,
                    day_month,
                    raw_hi,
                ) * 0.45;
                let lo_topo = snapped_grid_topo_delta_with_pcaps_f(
                    coarse_topo.as_ref(),
                    loc_topo.as_ref(),
                    0.0,
                    cloud_m,
                    wind_m,
                    day_month,
                    raw_lo,
                ) * 0.45;

                // Gently blend ML-MOS v9 spatial delta (0.55 weight on grid vs station) + online NBM bias + 1 km terrain
                let f_hi = raw_hi - 0.50 * nbm_hb + 0.55 * ml_adj.high_delta_f + hi_topo;
                let f_lo = (raw_lo - 0.50 * nbm_lb + 0.55 * ml_adj.low_delta_f + lo_topo).min(f_hi);
                h_hi_out.push(f_hi as f32);
                h_lo_out.push(f_lo as f32);
                h_qp_out.push(raw_qp as f32);
            }
        }
        let tmp_heeler = arch_dir.join(format!(".fcst_ar128_{}.tmp", target_date));
        write_hwn1_three(
            &dest_heeler,
            &tmp_heeler,
            "heeler_v9_ar128_lead_locked_fcst",
            &target_date,
            &h_hi_out,
            &h_lo_out,
            &h_qp_out,
        );
    }
}

/// Scores lead-locked `128×128` (`16,384`-pixel) Heeler AND matched `NBM v5.1` forecast rasters against daily
/// 24h `NOAA URMA 2.5 km` + `1 km MRMS Gauge-Corrected QPE Pass2` (`RQI >= 0.35`) across the full domain and
/// all Arkansas physiographic regions!
pub async fn run_spatial_urma_mrms_verification(
    cache: &CacheStore,
    data_dir: &str,
    ml_mos: Option<&MlMosEngine>,
) -> usize {
    archive_lead_locked_forecast_rasters(Some(cache), data_dir, ml_mos);
    let now_utc = Utc::now();
    // URMA runs ~6h behind real time; wait until >= 12:00 UTC (~6 AM CT) so all 24 CT hours of yesterday are finalized
    if chrono::Timelike::hour(&now_utc) < 12 {
        return 0;
    }
    let today_ct = (now_utc + ChronoDuration::hours(central_utc_offset_hours(now_utc))).date_naive();
    let cache_dir = std::path::Path::new(data_dir).join("radar_cache");
    let arch_dir = cache_dir.join("rasters").join("archive");

    let env_py = std::env::var("HEELER_PYTHON_BIN").ok().filter(|p| std::path::Path::new(p).exists());
    let py = env_py.unwrap_or_else(|| {
        if std::path::Path::new("../backend/.venv/bin/python").exists() {
            "../backend/.venv/bin/python".to_string()
        } else if std::path::Path::new("backend/.venv/bin/python").exists() {
            "backend/.venv/bin/python".to_string()
        } else {
            "python3".to_string()
        }
    });
    let script = if std::path::Path::new("../backend/urma_spatial_worker.py").exists() {
        "../backend/urma_spatial_worker.py"
    } else {
        "backend/urma_spatial_worker.py"
    };

    let mut total_scored_px = 0usize;
    for days_back in 1..=2i64 {
        let target_date = (today_ct - ChronoDuration::days(days_back))
            .format("%Y-%m-%d")
            .to_string();

        // Strictly score lead-locked full-day `fcst_ar128_YYYY-MM-DD.bin` AND optional matched `nbm_ar128_YYYY-MM-DD.bin`
        let fcst_arch_path = arch_dir.join(format!("fcst_ar128_{}.bin", target_date));
        let nbm_arch_path = arch_dir.join(format!("nbm_ar128_{}.bin", target_date));
        let fcst_arch = crate::services::ar_rasters::ArRasterBundle::from_file(&fcst_arch_path);
        let nbm_arch = crate::services::ar_rasters::ArRasterBundle::from_file(&nbm_arch_path);
        let fcst_planes: Option<(&[f32], &[f32], &[f32], usize, f64, f64, f64, f64)> =
            if let Some(ref fa) = fcst_arch {
                match (fa.plane("tmax_f"), fa.plane("tmin_f"), fa.plane("qpf_in")) {
                    (Some(hi), Some(lo), Some(qp)) => Some((
                        hi, lo, qp, fa.grid_n, fa.dom_south, fa.dom_north, fa.dom_west, fa.dom_east,
                    )),
                    _ => None,
                }
            } else {
                None
            };
        let Some((f_hi, f_lo, f_qp, grid_n, dom_s, dom_n, dom_w, dom_e)) = fcst_planes else {
            continue;
        };

        let truth_path = arch_dir.join(format!("urma_truth_ar128_{}.bin", target_date));
        if !truth_path.exists() {
            let mut cmd = tokio::process::Command::new(&py);
            cmd.arg(script)
                .arg("--mode")
                .arg("daily")
                .arg("--date")
                .arg(&target_date)
                .arg("--cache-dir")
                .arg(&cache_dir)
                .kill_on_drop(true);
            let _ = tokio::time::timeout(std::time::Duration::from_secs(75), cmd.output()).await;
        }
        let Some(truth) = crate::services::ar_rasters::ArRasterBundle::from_file(&truth_path) else {
            continue;
        };
        if truth.grid_n != grid_n {
            continue;
        }
        let (Some(o_hi), Some(o_lo)) = (truth.plane("tmax_f"), truth.plane("tmin_f")) else {
            continue;
        };
        let o_qp_opt = truth.plane("qpe24h_in");

        // Build per-pixel physiographic region masks across the `grid_n × grid_n` (`16,384`) grid
        let n_px = grid_n * grid_n;
        let region_names = [
            "Full 128×128 Domain",
            "Statewide (AR)",
            "Ozark Plateaus",
            "Arkansas River Valley",
            "Ouachita Mountains",
            "West Gulf Coastal Plain",
            "Mississippi Alluvial Plain (Delta)",
            "Crowley's Ridge",
        ];
        let mut masks: Vec<Vec<bool>> = vec![vec![false; n_px]; region_names.len()];
        for r in 0..grid_n {
            let lat = dom_n - (r as f64 / (grid_n - 1).max(1) as f64) * (dom_n - dom_s);
            for c in 0..grid_n {
                let lon = dom_w + (c as f64 / (grid_n - 1).max(1) as f64) * (dom_e - dom_w);
                let idx = r * grid_n + c;
                masks[0][idx] = true;
                let elev_ft = crate::services::topo::lookup_point_topo(data_dir, lat, lon)
                    .map(|tp| tp.elev_ft)
                    .unwrap_or_else(|| crate::services::ml_mos::estimate_arkansas_elevation_ft(lat, lon));
                if let Some(reg) = classify_arkansas_physiographic_region(lat, lon, elev_ft) {
                    masks[1][idx] = true;
                    if let Some(ri) = region_names.iter().position(|&rn| rn == reg) {
                        masks[ri][idx] = true;
                    }
                }
            }
        }

        let nbm_planes = nbm_arch.as_ref().filter(|na| na.grid_n == grid_n).and_then(|na| {
            Some((na.plane("tmax_f")?, na.plane("tmin_f")?, na.plane("qpf_in")?))
        });

        for (ri, &reg_name) in region_names.iter().enumerate() {
            let mask = &masks[ri];
            let mut n_t = 0usize;
            let mut sum_abs_hi = 0.0_f64;
            let mut sum_abs_lo = 0.0_f64;
            let mut sum_bias_hi = 0.0_f64;
            let mut sum_bias_lo = 0.0_f64;
            let mut n_q = 0usize;
            let mut sum_abs_q = 0.0_f64;
            let mut n_nbm_t = 0usize;
            let mut sum_nbm_abs_hi = 0.0_f64;
            let mut sum_nbm_abs_lo = 0.0_f64;
            let mut n_nbm_q = 0usize;
            let mut sum_nbm_abs_q = 0.0_f64;

            for i in 0..n_px {
                if !mask[i] {
                    continue;
                }
                let (fh, oh, fl, ol) = (f_hi[i] as f64, o_hi[i] as f64, f_lo[i] as f64, o_lo[i] as f64);
                if fh.is_finite() && oh.is_finite() && fl.is_finite() && ol.is_finite() {
                    if let Some((nh_p, nl_p, _)) = nbm_planes {
                        let (nh, nl) = (nh_p[i] as f64, nl_p[i] as f64);
                        if nh.is_finite() && nl.is_finite() {
                            n_nbm_t += 1;
                            sum_nbm_abs_hi += (nh - oh).abs();
                            sum_nbm_abs_lo += (nl - ol).abs();
                        }
                    }
                    n_t += 1;
                    sum_abs_hi += (fh - oh).abs();
                    sum_abs_lo += (fl - ol).abs();
                    sum_bias_hi += fh - oh;
                    sum_bias_lo += fl - ol;
                }
                if let Some(o_qp) = o_qp_opt {
                    let (fq, oq) = (f_qp[i] as f64, o_qp[i] as f64);
                    if fq.is_finite() && oq.is_finite() && fq >= 0.0 && oq >= 0.0 {
                        n_q += 1;
                        sum_abs_q += (fq - oq).abs();
                        if let Some((_, _, nq_p)) = nbm_planes {
                            let nqv = nq_p[i] as f64;
                            if nqv.is_finite() && nqv >= 0.0 {
                                n_nbm_q += 1;
                                sum_nbm_abs_q += (nqv - oq).abs();
                            }
                        }
                    }
                }
            }
            if n_t == 0 {
                continue;
            }
            let (fss10, fss50, nbm_fss10) = match o_qp_opt {
                Some(o_qp) => (
                    compute_fss_5x5(f_qp, o_qp, mask, grid_n, 0.10),
                    compute_fss_5x5(f_qp, o_qp, mask, grid_n, 0.50),
                    nbm_planes.and_then(|(_, _, nq_p)| compute_fss_5x5(nq_p, o_qp, mask, grid_n, 0.10)),
                ),
                None => (None, None, None),
            };
            cache.upsert_spatial_verification_score(
                &target_date,
                reg_name,
                n_t,
                Some(sum_abs_hi / n_t as f64),
                Some(sum_abs_lo / n_t as f64),
                Some(sum_bias_hi / n_t as f64),
                Some(sum_bias_lo / n_t as f64),
                (n_q > 0).then(|| sum_abs_q / n_q as f64),
                fss10,
                fss50,
                (n_nbm_t > 0).then(|| sum_nbm_abs_hi / n_nbm_t as f64),
                (n_nbm_t > 0).then(|| sum_nbm_abs_lo / n_nbm_t as f64),
                (n_nbm_q > 0).then(|| sum_nbm_abs_q / n_nbm_q as f64),
                nbm_fss10,
            );
            if ri == 0 {
                total_scored_px += n_t;
            }
        }
    }
    total_scored_px
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_spc_csv_and_counts_25mi_reports() {
        let sample = "Time,Speed,Location,County,State,Lat,Lon,Comments\n\
                      2130,65,\"2 N Little Rock, Near I-40\",Pulaski,AR,34.77,-92.29,\"Tree down, power out\"\n\
                      2215,70,5 E Memphis,Shelby,TN,35.15,-89.95,Power lines\n";
        let coords = parse_spc_report_coords(sample);
        assert_eq!(coords.len(), 2);
        let lit = find_location(Some("little-rock-ar"));
        let near_lit = coords
            .iter()
            .filter(|(la, lo)| haversine_miles(lit.lat, lit.lon, *la, *lo) <= 25.0)
            .count();
        assert_eq!(near_lit, 1);
    }
}
