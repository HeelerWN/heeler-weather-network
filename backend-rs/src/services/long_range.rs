use crate::cache::CacheStore;
use crate::config::{AppConfig, LocationSpec};
use crate::models::{
    ArkansasRegionalSplit, CpcVerdict, CpcWeek34Outlook, EnsoStatus, FailoverMeta,
    LongRangeDayOutlook,
    LongRangeGridPoint, LongRangeMapSnapshot, LongRangeResponse, LongRangeSnowOutlook,
    LongRangeSnowPoint, LongRangeTrendShift, SeasonalHorizonOutlook, SeasonalMonthSlice,
    SeasonalOutlookResponse, SeasonalRegionOutlook, SpecialEventSpotlight, SynopticFeatureMarker,
    TeleconnectionIndex,
};
use crate::services::{rag::MeteorologyRag, rate_limit, solar};
use anyhow::{anyhow, Result};
use chrono::{Datelike, Duration as ChronoDuration, NaiveDate, Timelike, Utc, Weekday};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;
use tracing::warn;

// Wide regional 7×9 synoptic grid (24°N–48°N, 110°W–78°W) so zoomed map fills edge-to-edge cleanly
const GRID_LATS: [f64; 7] = [24.0, 28.0, 32.0, 36.0, 40.0, 44.0, 48.0];
const GRID_LONS: [f64; 9] = [-110.0, -106.0, -102.0, -98.0, -94.0, -90.0, -86.0, -82.0, -78.0];

// Official NOAA CPC transparent PNG export URLs matching our regional bounds [-108,25,-80,47]
// Exact EPSG:3857 Web Mercator aspect ratio for [-108,25,-80,47] is 1.0165:1 -> 960x944 (<0.5 px error vs ArcGIS bbox auto-expand)
pub const CPC_6_10_TEMP_OVERLAY_URL: &str = "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/cpc_6_10_day_outlk/MapServer/export?bbox=-108,25,-80,47&bboxSR=4326&imageSR=3857&size=960,944&layers=show:0&transparent=true&format=png32&f=image";
pub const CPC_6_10_PRECIP_OVERLAY_URL: &str = "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/cpc_6_10_day_outlk/MapServer/export?bbox=-108,25,-80,47&bboxSR=4326&imageSR=3857&size=960,944&layers=show:1&transparent=true&format=png32&f=image";
pub const CPC_TEMP_OVERLAY_URL: &str = "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/cpc_8_14_day_outlk/MapServer/export?bbox=-108,25,-80,47&bboxSR=4326&imageSR=3857&size=960,944&layers=show:0&transparent=true&format=png32&f=image";
pub const CPC_PRECIP_OVERLAY_URL: &str = "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/cpc_8_14_day_outlk/MapServer/export?bbox=-108,25,-80,47&bboxSR=4326&imageSR=3857&size=960,944&layers=show:1&transparent=true&format=png32&f=image";
pub const CPC_1M_TEMP_OVERLAY_URL: &str = "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/cpc_mthly_temp_outlk/MapServer/export?bbox=-108,25,-80,47&bboxSR=4326&imageSR=3857&size=960,944&layers=show:0&transparent=true&format=png32&f=image";
pub const CPC_1M_PRECIP_OVERLAY_URL: &str = "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/cpc_mthly_precip_outlk/MapServer/export?bbox=-108,25,-80,47&bboxSR=4326&imageSR=3857&size=960,944&layers=show:0&transparent=true&format=png32&f=image";
pub const CPC_3M_TEMP_OVERLAY_URL: &str = "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/cpc_sea_temp_outlk/MapServer/export?bbox=-108,25,-80,47&bboxSR=4326&imageSR=3857&size=960,944&layers=show:0&transparent=true&format=png32&f=image";
pub const CPC_3M_PRECIP_OVERLAY_URL: &str = "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/cpc_sea_precip_outlk/MapServer/export?bbox=-108,25,-80,47&bboxSR=4326&imageSR=3857&size=960,944&layers=show:0&transparent=true&format=png32&f=image";

/// Ensures cached or stale-while-revalidate responses always carry current EPSG:3857-matched CPC URLs
/// and universal responsive copy (stripping legacy desktop-only directional wording & teleconnection double signs).
pub fn refresh_long_range_cpc_urls(resp: &mut LongRangeResponse) {
    resp.cpc_temp_overlay_url = CPC_TEMP_OVERLAY_URL.into();
    resp.cpc_precip_overlay_url = CPC_PRECIP_OVERLAY_URL.into();
    resp.cpc_6_10_temp_overlay_url = CPC_6_10_TEMP_OVERLAY_URL.into();
    resp.cpc_6_10_precip_overlay_url = CPC_6_10_PRECIP_OVERLAY_URL.into();
    resp.pattern_headline = crate::services::ai_analyst::sanitize_ai_prose(&resp.pattern_headline);
    if let Some(ref mut sp) = resp.snow_potential {
        for b in &mut sp.bullets {
            *b = crate::services::ai_analyst::sanitize_ai_prose(b);
        }
    }
}

/// Ensures cached or stale-while-revalidate seasonal responses always carry current EPSG:3857-matched CPC URLs.
pub fn refresh_seasonal_cpc_urls(resp: &mut SeasonalOutlookResponse) {
    resp.one_month.cpc_temp_overlay_url = CPC_1M_TEMP_OVERLAY_URL.into();
    resp.one_month.cpc_precip_overlay_url = CPC_1M_PRECIP_OVERLAY_URL.into();
    resp.three_month.cpc_temp_overlay_url = CPC_3M_TEMP_OVERLAY_URL.into();
    resp.three_month.cpc_precip_overlay_url = CPC_3M_PRECIP_OVERLAY_URL.into();
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PrevRunSummary {
    cycle_id: String,
    avg_high_f: f64,
    max_precip_pct: u8,
    max_frozen_pct: u8,
}

#[derive(Debug, Clone)]
struct RegionalDailySummary {
    avg_high_f: i32,
    avg_low_f: i32,
    max_precip_pct: u8,
    max_frozen_pct: u8,
}

#[derive(Debug, Deserialize)]
struct AiLongRangeJson {
    pattern_headline: String,
    bullets: Vec<String>,
    #[serde(default)]
    special_event_summary: Option<String>,
    #[serde(default)]
    special_event_summaries: Vec<String>,
    #[serde(default)]
    ozarks_note: Option<String>,
    #[serde(default)]
    central_note: Option<String>,
    #[serde(default)]
    south_delta_note: Option<String>,
}

/// Computes exact 6-hour Central Time cycle timestamps (00:00, 06:00, 12:00, 18:00 CST/CDT).
pub fn compute_update_schedule(now_utc: chrono::DateTime<Utc>) -> (String, String, String, String) {
    let offset_h = solar::us_central_offset_hours_utc(now_utc);
    let tz = if offset_h == -5 { "CDT" } else { "CST" };
    let local = now_utc + ChronoDuration::hours(offset_h as i64);

    let cycle_hour = (local.hour() / 6) * 6;
    let cycle_start_local = local
        .date_naive()
        .and_hms_opt(cycle_hour, 0, 0)
        .unwrap_or_else(|| local.naive_utc());
    let next_local = cycle_start_local + ChronoDuration::hours(6);
    let next_utc = next_local - ChronoDuration::hours(offset_h as i64);

    let cycle_id = format!("{}-{:02}", cycle_start_local.format("%Y-%m-%d"), cycle_hour);
    let updated_label = format!("{} {}", local.format("%-I:%M %p"), tz);
    let next_label = format!("{} {}", next_local.format("%-I:%M %p"), tz);
    let next_iso = format!("{}Z", next_utc.format("%Y-%m-%dT%H:%M:%S"));
    (cycle_id, updated_label, next_label, next_iso)
}

/// Arkansas latitude-adjusted 30-year normal daily High / Low (°F) based on NOAA NCEI Little Rock/Fayetteville/El Dorado normals.
pub fn arkansas_normal_temps(lat: f64, date: NaiveDate) -> (i32, i32) {
    let doy = date.ordinal() as f64;
    // Coldest around Jan 16 (doy 16), warmest around Jul 23 (doy 204)
    let phase = 2.0 * std::f64::consts::PI * (doy - 199.0) / 365.25;
    let seasonal = phase.cos(); // +1 in late July, -1 in mid-January
    let lat_adj = (34.75 - lat) * 1.45; // South AR ~2-3°F warmer, Ozarks ~2-3°F cooler
    let high = (71.5 + 21.0 * seasonal + lat_adj).round() as i32;
    let low = (50.5 + 20.5 * seasonal + lat_adj * 0.9).round() as i32;
    (high, low)
}

/// Approximate 500mb seasonal latitude normal height (dam) for anomaly computation across Central/Southern US.
fn normal_z500_dam(lat: f64, date: NaiveDate) -> f64 {
    let doy = date.ordinal() as f64;
    let seasonal = (2.0 * std::f64::consts::PI * (doy - 205.0) / 365.25).cos();
    let lat_slope = if seasonal < 0.0 { 1.15 } else { 0.55 };
    574.0 + 13.5 * seasonal - lat_slope * (lat - 35.0)
}

/// Latitude-scaled 24°N–48°N daily normal high (°F) for synoptic steering map anomalies
/// (Northern Plains ~±30°F seasonal swing vs. Gulf Coast ~±12°F; matches Arkansas at 34.75°N).
fn synoptic_normal_high_f(lat: f64, date: NaiveDate) -> f64 {
    let doy = date.ordinal() as f64;
    let seasonal = (2.0 * std::f64::consts::PI * (doy - 199.0) / 365.25).cos();
    let dlat = (lat - 34.75).clamp(-12.0, 15.0);
    // Cap southern linear slope at 29.25°N (Gulf Coast maritime moderation prevents 99°F Key West summer bias)
    let mean_hi = 71.5 - dlat.max(-5.5) * 1.45;
    let amp_hi = (21.0 + dlat * 0.78).clamp(11.0, 32.0);
    mean_hi + amp_hi * seasonal
}

/// Latitude/season climatological 850 hPa temperature (°C) baseline for UCAR 500mb backup.
fn normal_t850_c(lat: f64, date: NaiveDate) -> f64 {
    let doy = date.ordinal() as f64;
    let seasonal = (2.0 * std::f64::consts::PI * (doy - 205.0) / 365.25).cos();
    let dlat = (lat - 35.0).clamp(-12.0, 15.0);
    let mean_t = 11.5 - dlat.max(-5.5) * 0.65;
    let amp_t = (9.5 + dlat * 0.30).clamp(5.0, 15.0);
    mean_t + amp_t * seasonal
}

/// Meeus/Jones/Butcher Gregorian Easter date algorithm.
fn easter_sunday(year: i32) -> NaiveDate {
    let a = year % 19;
    let b = year / 100;
    let c = year % 100;
    let d = b / 4;
    let e = b % 4;
    let f = (b + 8) / 25;
    let g = (b - f + 1) / 3;
    let h = (19 * a + b - d - g + 15) % 30;
    let i = c / 4;
    let k = c % 4;
    let l = (32 + 2 * e + 2 * i - h - k) % 7;
    let m = (a + 11 * h + 22 * l) / 451;
    let month = ((h + l - 7 * m + 114) / 31) as u32;
    let day = (((h + l - 7 * m + 114) % 31) + 1) as u32;
    NaiveDate::from_ymd_opt(year, month, day).unwrap()
}

fn nth_weekday_of_month(year: i32, month: u32, wd: Weekday, nth: u32) -> NaiveDate {
    let first = NaiveDate::from_ymd_opt(year, month, 1).unwrap();
    let offset = (7 + wd.num_days_from_monday() as i32 - first.weekday().num_days_from_monday() as i32) % 7;
    first + ChronoDuration::days((offset as u32 + (nth - 1) * 7) as i64)
}

fn last_weekday_of_month(year: i32, month: u32, wd: Weekday) -> NaiveDate {
    let next_month_first = if month == 12 {
        NaiveDate::from_ymd_opt(year + 1, 1, 1).unwrap()
    } else {
        NaiveDate::from_ymd_opt(year, month + 1, 1).unwrap()
    };
    let last_day = next_month_first - ChronoDuration::days(1);
    let back = (7 + last_day.weekday().num_days_from_monday() as i32 - wd.num_days_from_monday() as i32) % 7;
    last_day - ChronoDuration::days(back as i64)
}

/// Detects ALL major US holidays & peak Arkansas travel/outdoor events overlapping the Days 6–14 window,
/// returned in chronological order without cross-year duplicates (e.g. Christmas AND New Year's both appear!).
pub fn detect_special_events_meta(dates: &[NaiveDate]) -> Vec<(String, String, String, Vec<NaiveDate>)> {
    let (Some(&start), Some(&end)) = (dates.first(), dates.last()) else {
        return Vec::new();
    };
    let mut years = vec![start.year()];
    if end.year() != start.year() {
        years.push(end.year());
    }

    let mut candidates: Vec<(String, String, NaiveDate, NaiveDate)> = Vec::new();
    for y in years {
        // Christmas Eve / Christmas Day Pattern (Dec 23 – Dec 26)
        candidates.push((
            "Christmas Week Pattern".into(),
            "Special Holiday Outlook".into(),
            NaiveDate::from_ymd_opt(y, 12, 23).unwrap(),
            NaiveDate::from_ymd_opt(y, 12, 26).unwrap(),
        ));
        // New Year's Holiday Pattern (Dec 31 – Jan 2)
        candidates.push((
            "New Year's Eve & Day Pattern".into(),
            "Special Holiday Outlook".into(),
            NaiveDate::from_ymd_opt(y, 12, 31).unwrap(),
            NaiveDate::from_ymd_opt(y + 1, 1, 2).unwrap(),
        ));
        candidates.push((
            "New Year's Eve & Day Pattern".into(),
            "Special Holiday Outlook".into(),
            NaiveDate::from_ymd_opt(y - 1, 12, 31).unwrap(),
            NaiveDate::from_ymd_opt(y, 1, 2).unwrap(),
        ));
        // MLK Weekend
        let mlk = nth_weekday_of_month(y, 1, Weekday::Mon, 3);
        candidates.push((
            "MLK Jr. Holiday Weekend".into(),
            "Holiday Travel Outlook".into(),
            mlk - ChronoDuration::days(2),
            mlk,
        ));
        // Easter Weekend
        let easter = easter_sunday(y);
        candidates.push((
            "Easter Weekend Pattern".into(),
            "Special Holiday Outlook".into(),
            easter - ChronoDuration::days(2),
            easter,
        ));
        // Memorial Day Weekend
        let mem = last_weekday_of_month(y, 5, Weekday::Mon);
        candidates.push((
            "Memorial Day Weekend Pattern".into(),
            "Holiday Travel & Lake Outlook".into(),
            mem - ChronoDuration::days(3),
            mem,
        ));
        // Independence Day (Jul 3 – Jul 5)
        candidates.push((
            "4th of July Holiday Pattern".into(),
            "Special Holiday & Fireworks Outlook".into(),
            NaiveDate::from_ymd_opt(y, 7, 3).unwrap(),
            NaiveDate::from_ymd_opt(y, 7, 5).unwrap(),
        ));
        // Labor Day Weekend
        let labor = nth_weekday_of_month(y, 9, Weekday::Mon, 1);
        candidates.push((
            "Labor Day Weekend Pattern".into(),
            "Holiday Travel & Outdoor Outlook".into(),
            labor - ChronoDuration::days(3),
            labor,
        ));
        // Halloween
        let hallow = NaiveDate::from_ymd_opt(y, 10, 31).unwrap();
        candidates.push((
            "Halloween Evening Pattern".into(),
            "Special Event Outlook".into(),
            hallow - ChronoDuration::days(1),
            hallow,
        ));
        // Thanksgiving Travel Week (Wed–Sun)
        let thx = nth_weekday_of_month(y, 11, Weekday::Thu, 4);
        candidates.push((
            "Thanksgiving Travel Week Pattern".into(),
            "Special Holiday Travel Outlook".into(),
            thx - ChronoDuration::days(1),
            thx + ChronoDuration::days(3),
        ));
    }

    let mut found: Vec<(NaiveDate, String, String, String, Vec<NaiveDate>)> = Vec::new();
    let mut seen_keys: std::collections::HashSet<(String, NaiveDate)> = std::collections::HashSet::new();
    for (name, badge, ev_start, ev_end) in candidates {
        if !seen_keys.insert((name.clone(), ev_start)) {
            continue;
        }
        let overlap: Vec<NaiveDate> = dates
            .iter()
            .copied()
            .filter(|&d| d >= ev_start && d <= ev_end)
            .collect();
        if !overlap.is_empty() {
            let range_lbl = if ev_start.month() == ev_end.month() {
                format!("{} {}–{}", ev_start.format("%b"), ev_start.day(), ev_end.day())
            } else {
                format!("{} {} – {} {}", ev_start.format("%b"), ev_start.day(), ev_end.format("%b"), ev_end.day())
            };
            found.push((overlap[0], name, badge, range_lbl, overlap));
        }
    }
    found.sort_by_key(|x| x.0);
    found
        .into_iter()
        .map(|(_, name, badge, range_lbl, overlap)| (name, badge, range_lbl, overlap))
        .collect()
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).clamp(0.0, (sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Parses one location's multi-center ensemble daily JSON object into Days 6–14 outlooks.
fn parse_ensemble_days_8_14(
    daily_obj: &serde_json::Map<String, Value>,
    lat: f64,
    snow_is_cm: bool,
) -> Result<(Vec<LongRangeDayOutlook>, RegionalDailySummary)> {
    let times = daily_obj
        .get("time")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("Ensemble missing daily.time"))?;

    let mut max_keys: Vec<(String, bool, bool, bool, bool)> = Vec::new();
    let mut min_keys: Vec<(String, bool, bool, bool, bool)> = Vec::new();
    let mut prcp_keys: Vec<String> = Vec::new();
    let mut snow_keys: Vec<String> = Vec::new();

    for k in daily_obj.keys() {
        if k.starts_with("temperature_2m_max") {
            let is_euro = k.contains("ecmwf");
            let is_gefs = k.contains("gefs") || k.contains("gfs") || k.contains("aigefs");
            let is_cmc = k.contains("gem");
            let is_ukmo = k.contains("ukmo");
            max_keys.push((k.clone(), is_euro, is_gefs, is_cmc, is_ukmo));
        } else if k.starts_with("temperature_2m_min") {
            let is_euro = k.contains("ecmwf");
            let is_gefs = k.contains("gefs") || k.contains("gfs") || k.contains("aigefs");
            let is_cmc = k.contains("gem");
            let is_ukmo = k.contains("ukmo");
            min_keys.push((k.clone(), is_euro, is_gefs, is_cmc, is_ukmo));
        } else if k.starts_with("precipitation_sum") {
            prcp_keys.push(k.clone());
        } else if k.starts_with("snowfall_sum") {
            snow_keys.push(k.clone());
        }
    }

    if max_keys.is_empty() {
        return Err(anyhow!("Ensemble returned zero temperature_2m_max members"));
    }

    let mut out = Vec::new();
    // NOAA CPC convention: Day 1 = tomorrow (idx 1), so Days 6–10 = idx 6..=10 and Days 8–14 = idx 8..=14
    for idx in 6..15 {
        let Some(date_str) = times.get(idx).and_then(|v| v.as_str()) else {
            break;
        };
        let Ok(date) = NaiveDate::parse_from_str(date_str, "%Y-%m-%d") else {
            continue;
        };

        let mut highs = Vec::with_capacity(max_keys.len());
        let mut euro_highs = Vec::new();
        let mut gefs_highs = Vec::new();
        let mut cmc_highs = Vec::new();
        let mut ukmo_highs = Vec::new();
        for (k, is_euro, is_gefs, is_cmc, is_ukmo) in &max_keys {
            if let Some(val) = daily_obj.get(k).and_then(|v| v.as_array()).and_then(|a| a.get(idx)).and_then(|x| x.as_f64()) {
                if val.is_finite() {
                    highs.push(val);
                    if *is_euro {
                        euro_highs.push(val);
                    } else if *is_gefs {
                        gefs_highs.push(val);
                    } else if *is_cmc {
                        cmc_highs.push(val);
                    } else if *is_ukmo {
                        ukmo_highs.push(val);
                    }
                }
            }
        }

        let mut lows = Vec::with_capacity(min_keys.len());
        let mut euro_lows = Vec::new();
        let mut gefs_lows = Vec::new();
        let mut cmc_lows = Vec::new();
        let mut ukmo_lows = Vec::new();
        for (k, is_euro, is_gefs, is_cmc, is_ukmo) in &min_keys {
            if let Some(val) = daily_obj.get(k).and_then(|v| v.as_array()).and_then(|a| a.get(idx)).and_then(|x| x.as_f64()) {
                if val.is_finite() {
                    lows.push(val);
                    if *is_euro {
                        euro_lows.push(val);
                    } else if *is_gefs {
                        gefs_lows.push(val);
                    } else if *is_cmc {
                        cmc_lows.push(val);
                    } else if *is_ukmo {
                        ukmo_lows.push(val);
                    }
                }
            }
        }

        if highs.is_empty() {
            continue;
        }
        highs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        lows.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        // 4-Center Skill-Balanced Consensus (42% Euro IFS+AIFS, 30% NOAA GEFS+AI-GEFS, 14% Canadian CMC GEPS, 14% UKMO ENS)
        // prevents any single agency's member count from drowning out independent global centers while preserving full 203-member spread!
        let center_blend = |e: &[f64], g: &[f64], c: &[f64], u: &[f64], fallback_p50: f64| -> i32 {
            let mut w_sum = 0.0;
            let mut v_sum = 0.0;
            if !e.is_empty() {
                v_sum += 0.42 * (e.iter().sum::<f64>() / e.len() as f64);
                w_sum += 0.42;
            }
            if !g.is_empty() {
                v_sum += 0.30 * (g.iter().sum::<f64>() / g.len() as f64);
                w_sum += 0.30;
            }
            if !c.is_empty() {
                v_sum += 0.14 * (c.iter().sum::<f64>() / c.len() as f64);
                w_sum += 0.14;
            }
            if !u.is_empty() {
                v_sum += 0.14 * (u.iter().sum::<f64>() / u.len() as f64);
                w_sum += 0.14;
            }
            if w_sum > 0.0 {
                (v_sum / w_sum).round() as i32
            } else {
                fallback_p50.round() as i32
            }
        };

        let high_p10 = percentile_sorted(&highs, 0.10).round() as i32;
        let high_p90 = percentile_sorted(&highs, 0.90).round() as i32;
        let high_p50 = center_blend(
            &euro_highs,
            &gefs_highs,
            &cmc_highs,
            &ukmo_highs,
            percentile_sorted(&highs, 0.50),
        )
        .clamp(high_p10, high_p90);

        let (low_p10, low_p50, low_p90) = if !lows.is_empty() {
            let lp10 = percentile_sorted(&lows, 0.10).round() as i32;
            let lp90 = percentile_sorted(&lows, 0.90).round() as i32;
            let lp50 = center_blend(
                &euro_lows,
                &gefs_lows,
                &cmc_lows,
                &ukmo_lows,
                percentile_sorted(&lows, 0.50),
            )
            .clamp(lp10, lp90);
            (lp10, lp50, lp90)
        } else {
            (high_p10 - 18, high_p50 - 18, high_p90 - 18)
        };

        let mut wet_cnt = 0usize;
        let mut prcp_total = 0usize;
        for k in &prcp_keys {
            if let Some(val) = daily_obj.get(k).and_then(|v| v.as_array()).and_then(|a| a.get(idx)).and_then(|x| x.as_f64()) {
                if val.is_finite() {
                    prcp_total += 1;
                    if val >= 0.04 {
                        wet_cnt += 1;
                    }
                }
            }
        }
        let raw_pop = if prcp_total > 0 {
            (wet_cnt as f64 / prcp_total as f64) * 100.0
        } else {
            15.0
        };
        let precip_prob_pct = (((raw_pop / 5.0).round() as i32) * 5).clamp(0, 90) as u8;

        let mut frozen_cnt = 0usize;
        let mut snow_total = 0usize;
        let snow_div = if snow_is_cm { 2.54 } else { 1.0 };
        for k in &snow_keys {
            if let Some(val) = daily_obj.get(k).and_then(|v| v.as_array()).and_then(|a| a.get(idx)).and_then(|x| x.as_f64()) {
                if val.is_finite() {
                    snow_total += 1;
                    if (val / snow_div) >= 0.05 {
                        frozen_cnt += 1;
                    }
                }
            }
        }
        // Also count cold rain/ice risk when p10 low <= 32°F and wet
        let raw_frozen = if snow_total > 0 {
            (frozen_cnt as f64 / snow_total as f64) * 100.0
        } else {
            0.0
        };
        let frozen_member_pct = if frozen_cnt >= 2 && raw_frozen > 0.0 {
            (raw_frozen.round() as u8).clamp(5, 90)
        } else if low_p10 <= 32 && precip_prob_pct >= 25 && high_p50 <= 44 {
            10
        } else {
            0
        };

        let euro_mean = if !euro_highs.is_empty() {
            Some((euro_highs.iter().sum::<f64>() / euro_highs.len() as f64).round() as i32)
        } else {
            None
        };
        let gefs_mean = if !gefs_highs.is_empty() {
            Some((gefs_highs.iter().sum::<f64>() / gefs_highs.len() as f64).round() as i32)
        } else {
            None
        };
        let cmc_mean = if !cmc_highs.is_empty() {
            Some((cmc_highs.iter().sum::<f64>() / cmc_highs.len() as f64).round() as i32)
        } else {
            None
        };
        let ukmo_mean = if !ukmo_highs.is_empty() {
            Some((ukmo_highs.iter().sum::<f64>() / ukmo_highs.len() as f64).round() as i32)
        } else {
            None
        };

        let spread_deg_f = (high_p90 - high_p10).max(2);
        let center_vals: Vec<i32> = [euro_mean, gefs_mean, cmc_mean, ukmo_mean]
            .into_iter()
            .flatten()
            .collect();
        let inter_model_gap = if center_vals.len() >= 2 {
            center_vals.iter().max().unwrap() - center_vals.iter().min().unwrap()
        } else {
            0
        };
        let agreement = if spread_deg_f <= 11 && inter_model_gap <= 4 {
            "High".to_string()
        } else if spread_deg_f <= 18 && inter_model_gap <= 8 {
            "Moderate".to_string()
        } else {
            "Low".to_string()
        };

        let (normal_high_f, normal_low_f) = arkansas_normal_temps(lat, date);
        let temp_anomaly_f = high_p50 - normal_high_f;

        out.push(LongRangeDayOutlook {
            day_offset: idx as u8,
            date: date_str.to_string(),
            day_label: date.format("%a %b %-d").to_string(),
            high_p10_f: high_p10,
            high_p50_f: high_p50,
            high_p90_f: high_p90,
            low_p10_f: low_p10,
            low_p50_f: low_p50,
            low_p90_f: low_p90,
            normal_high_f,
            normal_low_f,
            temp_anomaly_f,
            precip_prob_pct,
            frozen_member_pct,
            spread_deg_f,
            euro_mean_high_f: euro_mean,
            gefs_mean_high_f: gefs_mean,
            cmc_mean_high_f: cmc_mean,
            agreement,
            is_key_system_day: false,
        });
    }

    if out.is_empty() {
        return Err(anyhow!("Ensemble returned no Days 8-14 entries"));
    }

    let avg_high = (out.iter().map(|d| d.high_p50_f).sum::<i32>() as f64 / out.len() as f64).round() as i32;
    let avg_low = (out.iter().map(|d| d.low_p50_f).sum::<i32>() as f64 / out.len() as f64).round() as i32;
    let max_precip = out.iter().map(|d| d.precip_prob_pct).max().unwrap_or(0);
    let max_frozen = out.iter().map(|d| d.frozen_member_pct).max().unwrap_or(0);

    Ok((
        out,
        RegionalDailySummary {
            avg_high_f: avg_high,
            avg_low_f: avg_low,
            max_precip_pct: max_precip,
            max_frozen_pct: max_frozen,
        },
    ))
}

/// Converts Above / Near / Below Normal member percentages into exact Official NOAA CPC
/// category & probability wording ("Above Normal", "Below Normal", "Near Normal", or "Equal Chances").
fn tercile_to_cpc_verdict(above_pct: u8, near_pct: u8, below_pct: u8, valid_label: String) -> CpcVerdict {
    let mut cats = [
        ("Above Normal", above_pct),
        ("Below Normal", below_pct),
        ("Near Normal", near_pct),
    ];
    cats.sort_by(|a, b| b.1.cmp(&a.1));
    let (top_cat, top_pct) = cats[0];
    let runner_pct = cats[1].1;
    if top_pct >= 36 && top_pct.saturating_sub(runner_pct) >= 3 {
        CpcVerdict {
            valid_label,
            category: top_cat.to_string(),
            probability_pct: top_pct.clamp(33, 90),
        }
    } else {
        CpcVerdict {
            valid_label,
            category: "Equal Chances".to_string(),
            probability_pct: 33,
        }
    }
}

/// Season- and window-length-aware Arkansas ±0.43σ temperature tercile half-width (°F).
/// Scales variance cleanly by temporal averaging window (`1/sqrt(N_eff)` with synoptic
/// autocorrelation τ ≈ 3.5 days) so 5-day, 7-day, 30-day, and 90-day terciles stay statistically
/// calibrated against climatology without false "Near Normal" inflation.
fn arkansas_temp_tercile_halfwidth_f(month: u32, n_days: usize) -> f64 {
    let base_5d: f64 = match month {
        12 | 1 | 2 => 2.8,      // Winter 5-day Arkansas σ ≈ 6.5°F -> 0.43σ ≈ 2.8°F
        3 | 4 | 10 | 11 => 2.2, // Spring/Fall σ ≈ 5.1°F -> 0.43σ ≈ 2.2°F
        5 | 9 => 1.8,
        _ => 1.4,               // Summer σ ≈ 3.3°F -> 0.43σ ≈ 1.4°F
    };
    let n = (n_days.max(1)) as f64;
    // Synoptic correlation timescale ~3.5d: N_eff(5) ≈ 2.43; scale as sqrt(N_eff(5) / N_eff(n))
    let scale = if n <= 5.0 {
        1.0
    } else {
        ((1.0 + 5.0 / 3.5) / (1.0 + n / 3.5)).sqrt().clamp(0.45, 1.0)
    };
    (base_5d * scale).max(0.85)
}

/// Identifies the agency center bucket for an Open-Meteo ensemble member key so tercile
/// probabilities use the exact same 4-Center skill weights (42% Euro / 30% NOAA / 14% CMC / 14% UKMO)
/// as our daily consensus temperatures.
fn ensemble_key_center_bucket(key: &str) -> usize {
    let lk = key.to_ascii_lowercase();
    if lk.contains("ecmwf") {
        0 // Euro IFS + AIFS (42%)
    } else if lk.contains("gfs") || lk.contains("ncep") || lk.contains("gefs") {
        1 // NOAA GEFS + AI-GEFS (30%)
    } else if lk.contains("gem") || lk.contains("cmc") {
        2 // Canadian CMC GEPS (14%)
    } else if lk.contains("ukmo") {
        3 // UKMO ENS (14%)
    } else {
        0
    }
}

/// Computes apples-to-apples NOAA-CPC-style Temperature & Precipitation tercile verdicts
/// using 4-Center skill-weighted ensemble votes over `idx_start..=idx_end`.
fn compute_ensemble_window_verdicts(
    daily_obj: &serde_json::Map<String, Value>,
    lat: f64,
    idx_start: usize,
    idx_end: usize,
) -> (CpcVerdict, CpcVerdict) {
    let Some(times) = daily_obj.get("time").and_then(|v| v.as_array()) else {
        let fb = CpcVerdict {
            valid_label: String::new(),
            category: "Equal Chances".into(),
            probability_pct: 33,
        };
        return (fb.clone(), fb);
    };

    let end = idx_end.min(times.len().saturating_sub(1));
    let mut dates: Vec<(usize, NaiveDate, f64, f64)> = Vec::new();
    for idx in idx_start..=end {
        if let Some(ds) = times.get(idx).and_then(|v| v.as_str()) {
            if let Ok(d) = NaiveDate::parse_from_str(ds, "%Y-%m-%d") {
                let (nh, nl) = arkansas_normal_temps(lat, d);
                dates.push((idx, d, 0.5 * (nh as f64 + nl as f64), arkansas_normal_daily_precip_in_for_lat(lat, d)));
            }
        }
    }
    if dates.is_empty() {
        let fb = CpcVerdict {
            valid_label: String::new(),
            category: "Equal Chances".into(),
            probability_pct: 33,
        };
        return (fb.clone(), fb);
    }

    let first_d = dates.first().unwrap().1;
    let last_d = dates.last().unwrap().1;
    let valid_label = if first_d.month() == last_d.month() {
        format!("{} {}–{}", first_d.format("%b"), first_d.day(), last_d.day())
    } else {
        format!(
            "{} {} – {} {}",
            first_d.format("%b"),
            first_d.day(),
            last_d.format("%b"),
            last_d.day()
        )
    };

    let norm_temp_mean = dates.iter().map(|x| x.2).sum::<f64>() / dates.len() as f64;
    let norm_pcp_sum = dates.iter().map(|x| x.3).sum::<f64>().max(0.15);
    let t_thresh = arkansas_temp_tercile_halfwidth_f(first_d.month(), dates.len());
    const CENTER_W: [f64; 4] = [0.42, 0.30, 0.14, 0.14];

    // Pair temperature_2m_max* with its matching temperature_2m_min* suffix, bucketed by 4 centers
    let mut above_t_c = [0usize; 4];
    let mut below_t_c = [0usize; 4];
    let mut total_t_c = [0usize; 4];
    for (k, v) in daily_obj {
        if !k.starts_with("temperature_2m_max") {
            continue;
        }
        let Some(hi_arr) = v.as_array() else { continue };
        let min_key = k.replacen("temperature_2m_max", "temperature_2m_min", 1);
        let lo_arr = daily_obj.get(&min_key).and_then(|x| x.as_array());
        let mut sum_mean = 0.0_f64;
        let mut n = 0usize;
        for &(idx, _, _, _) in &dates {
            if let Some(hi) = hi_arr.get(idx).and_then(|x| x.as_f64()).filter(|x| x.is_finite()) {
                let lo = lo_arr
                    .and_then(|a| a.get(idx))
                    .and_then(|x| x.as_f64())
                    .filter(|x| x.is_finite())
                    .unwrap_or(hi - 18.0);
                sum_mean += 0.5 * (hi + lo);
                n += 1;
            }
        }
        if n >= (dates.len() / 2).max(1) {
            let b = ensemble_key_center_bucket(k);
            total_t_c[b] += 1;
            let anom = (sum_mean / n as f64) - norm_temp_mean;
            if anom >= t_thresh {
                above_t_c[b] += 1;
            } else if anom <= -t_thresh {
                below_t_c[b] += 1;
            }
        }
    }

    let mut above_p_c = [0usize; 4];
    let mut below_p_c = [0usize; 4];
    let mut total_p_c = [0usize; 4];
    for (k, v) in daily_obj {
        if !k.starts_with("precipitation_sum") {
            continue;
        }
        let Some(p_arr) = v.as_array() else { continue };
        let mut sum_p = 0.0_f64;
        let mut n = 0usize;
        for &(idx, _, _, _) in &dates {
            if let Some(p) = p_arr.get(idx).and_then(|x| x.as_f64()).filter(|x| x.is_finite()) {
                sum_p += p.max(0.0);
                n += 1;
            }
        }
        if n >= (dates.len() / 2).max(1) {
            let b = ensemble_key_center_bucket(k);
            total_p_c[b] += 1;
            let scaled = sum_p * (dates.len() as f64 / n as f64);
            let ratio = scaled / norm_pcp_sum;
            // Right-skewed Gamma-consistent precip terciles (avoids symmetric-ratio dry bias!)
            if ratio >= 1.25 {
                above_p_c[b] += 1;
            } else if ratio <= 0.72 {
                below_p_c[b] += 1;
            }
        }
    }

    let weighted_tercile = |ab_c: &[usize; 4], bl_c: &[usize; 4], tot_c: &[usize; 4], vl: String| -> CpcVerdict {
        let mut w_sum = 0.0_f64;
        let mut ab_w = 0.0_f64;
        let mut bl_w = 0.0_f64;
        for i in 0..4 {
            if tot_c[i] > 0 {
                let w = CENTER_W[i];
                w_sum += w;
                ab_w += w * (ab_c[i] as f64 / tot_c[i] as f64);
                bl_w += w * (bl_c[i] as f64 / tot_c[i] as f64);
            }
        }
        if w_sum > 0.0 {
            let ab = ((ab_w / w_sum) * 100.0).round() as u8;
            let bl = ((bl_w / w_sum) * 100.0).round() as u8;
            let nr = 100u8.saturating_sub(ab.saturating_add(bl));
            tercile_to_cpc_verdict(ab, nr, bl, vl)
        } else {
            CpcVerdict {
                valid_label: vl,
                category: "Equal Chances".into(),
                probability_pct: 33,
            }
        }
    };

    let temp_v = weighted_tercile(&above_t_c, &below_t_c, &total_t_c, valid_label.clone());
    let precip_v = weighted_tercile(&above_p_c, &below_p_c, &total_p_c, valid_label);

    (temp_v, precip_v)
}

struct HeelerWindowVerdicts {
    t_6_10: CpcVerdict,
    p_6_10: CpcVerdict,
    t_8_14: CpcVerdict,
    p_8_14: CpcVerdict,
}

/// Zero-quota Direct AWS S3 Dual-AI Grand Ensemble failover (`ECMWF AIFS-ENS 0.25°` + `NOAA EAGLE AI-GEFS 0.25°`)
struct EnsembleDaysResult {
    days: Vec<LongRangeDayOutlook>,
    ozarks: RegionalDailySummary,
    central: RegionalDailySummary,
    south: RegionalDailySummary,
    member_count: u16,
    ens_source: String,
    verdicts: HeelerWindowVerdicts,
    is_s3_failover: bool,
    models_used: Vec<String>,
}

/// used automatically whenever Open-Meteo is in 429 cooldown and no stale `lr_ens203` cache exists.
fn synthesize_s3_dual_ai_days_8_14(
    cache: &CacheStore,
    loc: &LocationSpec,
) -> Option<EnsembleDaysResult> {
    let aifs_snap = crate::services::s3_nwp::get_cached_ecmwf_aifs_ens(cache);
    let aigefs_snap = crate::services::s3_nwp::get_cached_noaa_aigefs_ens(cache);
    let geps_snap = crate::services::s3_nwp::get_cached_eccc_geps_direct(cache);
    let icon_eps_snap = crate::services::s3_nwp::get_cached_dwd_icon_eps_direct(cache);
    if aifs_snap.is_none() && aigefs_snap.is_none() && geps_snap.is_none() && icon_eps_snap.is_none() {
        return None;
    }

    let now_utc = Utc::now();
    let ct_today = (now_utc + ChronoDuration::hours(solar::us_central_offset_hours_utc(now_utc) as i64)).date_naive();

    let build_for = |cid: &str, lat: f64, lon: f64| -> (Vec<LongRangeDayOutlook>, RegionalDailySummary) {
        let mut out = Vec::new();
        for day_off in 6u8..=14u8 {
            let date = ct_today + ChronoDuration::days(day_off as i64);
            let date_str = date.format("%Y-%m-%d").to_string();
            let a_row = aifs_snap.as_ref().and_then(|s| s.lookup_day(cid, lat, lon, &date_str));
            let g_row = aigefs_snap.as_ref().and_then(|s| s.lookup_day(cid, lat, lon, &date_str));
            let c_row = geps_snap.as_ref().and_then(|s| s.lookup_day(cid, lat, lon, &date_str));
            let i_row = icon_eps_snap.as_ref().and_then(|s| s.lookup_day(cid, lat, lon, &date_str));
            if a_row.is_none() && g_row.is_none() && c_row.is_none() && i_row.is_none() {
                continue;
            }
            let blend_4 = |av: Option<f64>, gv: Option<f64>, cv: Option<f64>, iv: Option<f64>| -> Option<f64> {
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                if let Some(v) = av.filter(|x| x.is_finite()) { num += 0.42 * v; den += 0.42; }
                if let Some(v) = gv.filter(|x| x.is_finite()) { num += 0.30 * v; den += 0.30; }
                if let Some(v) = cv.filter(|x| x.is_finite()) { num += 0.14 * v; den += 0.14; }
                if let Some(v) = iv.filter(|x| x.is_finite()) { num += 0.14 * v; den += 0.14; }
                (den > 0.0).then(|| num / den)
            };
            let Some(hp50_f) = blend_4(
                a_row.and_then(|r| r.high_p50_f),
                g_row.and_then(|r| r.high_p50_f),
                c_row.and_then(|r| r.high_p50_f),
                i_row.and_then(|r| r.high_p50_f),
            ) else {
                continue;
            };
            let hp50 = hp50_f.round() as i32;
            let hp10 = (blend_4(
                a_row.and_then(|r| r.high_p10_f),
                g_row.and_then(|r| r.high_p10_f),
                c_row.and_then(|r| r.high_p10_f),
                i_row.and_then(|r| r.high_p10_f),
            )
            .unwrap_or(hp50_f - 6.0)
            .round() as i32)
                .min(hp50);
            let hp90 = (blend_4(
                a_row.and_then(|r| r.high_p90_f),
                g_row.and_then(|r| r.high_p90_f),
                c_row.and_then(|r| r.high_p90_f),
                i_row.and_then(|r| r.high_p90_f),
            )
            .unwrap_or(hp50_f + 6.0)
            .round() as i32)
                .max(hp50);
            let lp50_f = blend_4(
                a_row.and_then(|r| r.low_p50_f),
                g_row.and_then(|r| r.low_p50_f),
                c_row.and_then(|r| r.low_p50_f),
                i_row.and_then(|r| r.low_p50_f),
            )
            .unwrap_or(hp50_f - 18.0);
            let lp50 = (lp50_f.round() as i32).min(hp50);
            let lp10 = (blend_4(
                a_row.and_then(|r| r.low_p10_f),
                g_row.and_then(|r| r.low_p10_f),
                c_row.and_then(|r| r.low_p10_f),
                i_row.and_then(|r| r.low_p10_f),
            )
            .unwrap_or(lp50_f - 6.0)
            .round() as i32)
                .min(lp50);
            let lp90 = (blend_4(
                a_row.and_then(|r| r.low_p90_f),
                g_row.and_then(|r| r.low_p90_f),
                c_row.and_then(|r| r.low_p90_f),
                i_row.and_then(|r| r.low_p90_f),
            )
            .unwrap_or(lp50_f + 6.0)
            .round() as i32)
                .max(lp50);
            let (norm_hi, norm_lo) = arkansas_normal_temps(lat, date);
            let pop_pct = blend_4(
                a_row.map(|r| r.pop_pct as f64),
                g_row.map(|r| r.pop_pct as f64),
                c_row.map(|r| r.pop_pct as f64),
                i_row.map(|r| r.pop_pct as f64),
            )
            .map(|p| p.round().clamp(0.0, 90.0) as u8)
            .unwrap_or(15);
            let raw_frz = a_row
                .map(|a| a.snow_prob_pct)
                .unwrap_or(0)
                .max(c_row.map(|c| c.snow_prob_pct.max(c.ice_prob_pct)).unwrap_or(0))
                .max(i_row.map(|i| i.snow_prob_pct).unwrap_or(0));
            let frz_pct = if raw_frz == 0 && lp10 <= 32 && pop_pct >= 25 && hp50 <= 44 {
                10
            } else {
                raw_frz.min(90)
            };
            let euro_h = a_row.and_then(|r| r.high_p50_f).map(|v| v.round() as i32);
            let gefs_h = g_row.and_then(|r| r.high_p50_f).map(|v| v.round() as i32);
            let cmc_h = c_row.and_then(|r| r.high_p50_f).map(|v| v.round() as i32);
            let spread = (hp90 - hp10).max(2);
            let gap = match (euro_h, gefs_h) {
                (Some(e), Some(g)) => (e - g).abs(),
                _ => 0,
            };
            let agreement = if spread <= 12 && gap <= 4 {
                "High"
            } else if spread <= 20 && gap <= 8 {
                "Moderate"
            } else {
                "Low"
            };
            out.push(LongRangeDayOutlook {
                day_offset: day_off,
                date: date_str,
                day_label: date.format("%a %b %-d").to_string(),
                high_p10_f: hp10,
                high_p50_f: hp50,
                high_p90_f: hp90,
                low_p10_f: lp10,
                low_p50_f: lp50,
                low_p90_f: lp90,
                normal_high_f: norm_hi,
                normal_low_f: norm_lo,
                temp_anomaly_f: hp50 - norm_hi,
                precip_prob_pct: pop_pct,
                frozen_member_pct: frz_pct,
                spread_deg_f: spread,
                euro_mean_high_f: euro_h,
                gefs_mean_high_f: gefs_h,
                cmc_mean_high_f: cmc_h,
                agreement: agreement.into(),
                is_key_system_day: false,
            });
        }
        let n = out.len().max(1) as f64;
        let reg = RegionalDailySummary {
            avg_high_f: (out.iter().map(|d| d.high_p50_f as f64).sum::<f64>() / n).round() as i32,
            avg_low_f: (out.iter().map(|d| d.low_p50_f as f64).sum::<f64>() / n).round() as i32,
            max_precip_pct: out.iter().map(|d| d.precip_prob_pct).max().unwrap_or(15),
            max_frozen_pct: out.iter().map(|d| d.frozen_member_pct).max().unwrap_or(0),
        };
        (out, reg)
    };

    let (days, _) = build_for(&loc.id, loc.lat, loc.lon);
    if days.len() < 4 {
        return None;
    }
    let (_, ozarks) = build_for("fayetteville-ar", 36.06, -94.16);
    let (_, central) = build_for("little-rock-ar", 34.75, -92.29);
    let (_, south) = build_for("el-dorado-ar", 33.21, -92.67);

    let win_verdict = |s_off: u8, e_off: u8| -> (CpcVerdict, CpcVerdict) {
        let sub: Vec<&LongRangeDayOutlook> = days
            .iter()
            .filter(|d| d.day_offset >= s_off && d.day_offset <= e_off)
            .collect();
        let valid_label = match (
            sub.first().and_then(|a| NaiveDate::parse_from_str(&a.date, "%Y-%m-%d").ok()),
            sub.last().and_then(|b| NaiveDate::parse_from_str(&b.date, "%Y-%m-%d").ok()),
        ) {
            (Some(a), Some(b)) if a.month() == b.month() => {
                format!("{}–{}", a.format("%b %-d"), b.format("%-d"))
            }
            (Some(a), Some(b)) => format!("{} – {}", a.format("%b %-d"), b.format("%b %-d")),
            _ => format!("Days {}–{}", s_off, e_off),
        };
        if sub.is_empty() {
            let fb = CpcVerdict { valid_label, category: "Equal Chances".into(), probability_pct: 33 };
            return (fb.clone(), fb);
        }
        let mid_month = NaiveDate::parse_from_str(&sub[sub.len() / 2].date, "%Y-%m-%d")
            .map(|d| d.month())
            .unwrap_or_else(|_| ct_today.month());
        let thresh_f = arkansas_temp_tercile_halfwidth_f(mid_month, sub.len());
        let mean_anom = sub
            .iter()
            .map(|d| ((d.high_p50_f + d.low_p50_f) as f64 * 0.5) - ((d.normal_high_f + d.normal_low_f) as f64 * 0.5))
            .sum::<f64>()
            / sub.len() as f64;
        let t_v = if mean_anom >= thresh_f {
            CpcVerdict { valid_label: valid_label.clone(), category: "Above Normal".into(), probability_pct: (40.0 + mean_anom * 3.5).round().clamp(38.0, 80.0) as u8 }
        } else if mean_anom <= -thresh_f {
            CpcVerdict { valid_label: valid_label.clone(), category: "Below Normal".into(), probability_pct: (40.0 + mean_anom.abs() * 3.5).round().clamp(38.0, 80.0) as u8 }
        } else {
            CpcVerdict { valid_label: valid_label.clone(), category: "Near Normal".into(), probability_pct: 38 }
        };
        let avg_pop = sub.iter().map(|d| d.precip_prob_pct as f64).sum::<f64>() / sub.len() as f64;
        let p_v = if avg_pop >= 45.0 {
            CpcVerdict { valid_label, category: "Above Normal".into(), probability_pct: (38.0 + (avg_pop - 35.0) * 0.6).round().clamp(38.0, 75.0) as u8 }
        } else if avg_pop <= 20.0 {
            let dry_pct = (36.0 + (20.0 - avg_pop) * 0.6).round().clamp(36.0, 52.0) as u8;
            CpcVerdict { valid_label, category: "Below Normal".into(), probability_pct: dry_pct }
        } else {
            CpcVerdict { valid_label, category: "Equal Chances".into(), probability_pct: 33 }
        };
        (t_v, p_v)
    };

    let (t_6_10, p_6_10) = win_verdict(6, 10);
    let (t_8_14, p_8_14) = win_verdict(8, 14);
    let eff_m = |s: &crate::services::s3_nwp::DirectEnsSnapshot| -> usize {
        if s.sampled_members > 0 {
            s.sampled_members
        } else {
            s.member_count
        }
    };
    let m_cnt = (aifs_snap.as_ref().map(|s| s.member_count).unwrap_or(0)
        + aigefs_snap.as_ref().map(|s| s.member_count).unwrap_or(0)
        + geps_snap.as_ref().map(eff_m).unwrap_or(0)
        + icon_eps_snap.as_ref().map(eff_m).unwrap_or(0)) as u16;
    let mut s3_models = Vec::new();
    if let Some(ref a) = aifs_snap {
        s3_models.push(format!("ECMWF AIFS-ENS Direct S3 ({}m)", a.member_count));
    }
    if let Some(ref g) = aigefs_snap {
        s3_models.push(format!("NOAA EAGLE AI-GEFS Direct S3 ({}m)", g.member_count));
    }
    if let Some(ref c) = geps_snap {
        s3_models.push(format!("ECCC GEPS Direct ({}m)", eff_m(c)));
    }
    if let Some(ref ic) = icon_eps_snap {
        s3_models.push(format!(
            "DWD ICON-EPS Direct ({}m sampled / {}m pool, Days 6–7)",
            eff_m(ic),
            ic.member_count
        ));
    }
    s3_models.push("NOAA CPC AO/NAO/PNA & 6–14d".into());
    let src_lbl = format!(
        "Direct Zero-Quota Multi-Center Grand Ensemble ({}m across {})",
        m_cnt.max(21),
        s3_models[..s3_models.len().saturating_sub(1)].join(" + ")
    );
    Some(EnsembleDaysResult {
        days,
        ozarks,
        central,
        south,
        member_count: m_cnt.max(15),
        ens_source: src_lbl,
        verdicts: HeelerWindowVerdicts { t_6_10, p_6_10, t_8_14, p_8_14 },
        is_s3_failover: true,
        models_used: s3_models,
    })
}

/// Fetches 203-member 4-Center Dual-AI Grand Ensemble
/// (ECMWF IFS 51 + ECMWF AIFS 51 + NOAA GEFS 31 + NOAA AI-GEFS 31 + Canadian CMC GEPS 21 + UKMO ENS 18).
/// Caches the 3 regional Arkansas anchors ONCE globally (6h) and queries ONLY 1 coordinate per town
/// (0 extra calls near regional anchors -> 75% Open-Meteo quota reduction!), with automatic zero-quota
/// Direct AWS S3 Dual-AI (`ECMWF AIFS-ENS` + `NOAA EAGLE AI-GEFS`) failover on 429 cooldown!
async fn fetch_arkansas_ensemble_days_8_14(
    client: &Client,
    cache: &CacheStore,
    loc: &LocationSpec,
) -> Result<EnsembleDaysResult> {
    const MODELS_Q: &str = "ecmwf_ifs025,ecmwf_aifs025,gfs_seamless,ncep_aigefs025,gem_global,ukmo_global_ensemble_20km";
    const ANCHORS: [(f64, f64); 3] = [(36.06, -94.16), (34.75, -92.29), (33.21, -92.67)];

    let fetch_om_cached = |key: String, url: String| async move {
        if let Some(cached) = cache.get_fresh::<Value>(&key) {
            return Ok::<Value, anyhow::Error>(cached);
        }
        if let Err(e) = rate_limit::check_or_err("open_meteo") {
            return cache.get_stale::<Value>(&key).ok_or(e);
        }
        match client.get(&url).timeout(Duration::from_secs(10)).send().await {
            Ok(resp) => match rate_limit::check_response("open_meteo", resp, 600, 43_200) {
                Ok(ok_resp) => {
                    let val = ok_resp.error_for_status()?.json::<Value>().await?;
                    cache.set(&key, &val, 21_600);
                    Ok(val)
                }
                Err(e) => cache.get_stale::<Value>(&key).ok_or(e),
            },
            Err(e) => cache.get_stale::<Value>(&key).ok_or_else(|| e.into()),
        }
    };

    let anchors_url = format!(
        "https://ensemble-api.open-meteo.com/v1/ensemble?latitude=36.06,34.75,33.21&longitude=-94.16,-92.29,-92.67&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum&models={}&temperature_unit=fahrenheit&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=15",
        MODELS_Q
    );
    let anchors_res = fetch_om_cached("lr_ens203_anchors:v2".into(), anchors_url).await;

    let snap_lat = (loc.lat / 0.25).round() * 0.25;
    let snap_lon = (loc.lon / 0.25).round() * 0.25;
    let near_anchor_idx = ANCHORS
        .iter()
        .position(|&(alat, alon)| (loc.lat - alat).abs() <= 0.22 && (loc.lon - alon).abs() <= 0.22);

    let (loc_val_res, anchors_arr_opt) = match anchors_res {
        Ok(anc_json) => {
            let anc_arr = anc_json.as_array().cloned().filter(|a| a.len() >= 3);
            if anc_arr.is_none() {
                (Err(anyhow!("Open-Meteo anchors returned non-array payload")), None)
            } else if let (Some(ai), Some(ref a_vec)) = (near_anchor_idx, &anc_arr) {
                (Ok(a_vec[ai].clone()), anc_arr)
            } else {
                let pt_key = format!("lr_ens203_pt:v2:{:.2}:{:.2}", snap_lat, snap_lon);
                let pt_url = format!(
                    "https://ensemble-api.open-meteo.com/v1/ensemble?latitude={:.2}&longitude={:.2}&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum&models={}&temperature_unit=fahrenheit&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=15",
                    snap_lat, snap_lon, MODELS_Q
                );
                (fetch_om_cached(pt_key, pt_url).await, anc_arr)
            }
        }
        Err(e) => (Err(e), None),
    };

    let (Ok(loc_entry), Some(anc_arr)) = (loc_val_res, anchors_arr_opt) else {
        if let Some(s3_res) = synthesize_s3_dual_ai_days_8_14(cache, loc) {
            return Ok(s3_res);
        }
        return Err(anyhow!("Open-Meteo long-range ensemble unavailable and no S3 Dual-AI fallback cached"));
    };

    let parse_entry = |entry: &Value, lat: f64| -> Result<(Vec<LongRangeDayOutlook>, RegionalDailySummary)> {
        let daily = entry
            .get("daily")
            .and_then(|d| d.as_object())
            .ok_or_else(|| anyhow!("Missing daily object in ensemble entry"))?;
        let snow_is_cm = entry
            .get("daily_units")
            .and_then(|u| u.as_object())
            .and_then(|u| {
                u.iter()
                    .find(|(k, _)| k.starts_with("snowfall_sum"))
                    .and_then(|(_, v)| v.as_str())
            })
            .map(|s| s.eq_ignore_ascii_case("cm"))
            .unwrap_or(false);
        parse_ensemble_days_8_14(daily, lat, snow_is_cm)
    };

    let mut member_count: u16 = loc_entry
        .get("daily")
        .and_then(|d| d.as_object())
        .map(|o| o.keys().filter(|k| k.starts_with("temperature_2m_max")).count() as u16)
        .unwrap_or(203);

    let (mut days, _) = parse_entry(&loc_entry, loc.lat)?;
    let (_, ozarks) = parse_entry(&anc_arr[0], 36.06)?;
    let (_, central) = parse_entry(&anc_arr[1], 34.75)?;
    let (_, south) = parse_entry(&anc_arr[2], 33.21)?;

    // Pool direct zero-quota 40-member DWD ICON-EPS (20 km, Days 1–7) and direct full 21/21-member ECCC GEPS (Days 1–15)
    let icon_eps_direct = crate::services::s3_nwp::get_cached_dwd_icon_eps_direct(cache);
    let geps_direct = crate::services::s3_nwp::get_cached_eccc_geps_direct(cache);
    let mut icon_matched_days = 0usize;
    if let Some(ref ic) = icon_eps_direct {
        for d in &mut days {
            if let Some(ir) = ic.lookup_day(&loc.id, loc.lat, loc.lon, &d.date) {
                icon_matched_days += 1;
                if let Some(ih50) = ir.high_p50_f {
                    d.high_p50_f = (0.88 * d.high_p50_f as f64 + 0.12 * ih50).round() as i32;
                }
                if let Some(ih10) = ir.high_p10_f {
                    d.high_p10_f = ((0.88 * d.high_p10_f as f64 + 0.12 * ih10).round() as i32).min(d.high_p50_f);
                }
                if let Some(ih90) = ir.high_p90_f {
                    d.high_p90_f = ((0.88 * d.high_p90_f as f64 + 0.12 * ih90).round() as i32).max(d.high_p50_f);
                }
                if let Some(il50) = ir.low_p50_f {
                    d.low_p50_f = ((0.88 * d.low_p50_f as f64 + 0.12 * il50).round() as i32).min(d.high_p50_f);
                }
                if let Some(il10) = ir.low_p10_f {
                    d.low_p10_f = ((0.88 * d.low_p10_f as f64 + 0.12 * il10).round() as i32).min(d.low_p50_f);
                }
                if let Some(il90) = ir.low_p90_f {
                    d.low_p90_f = ((0.88 * d.low_p90_f as f64 + 0.12 * il90).round() as i32).max(d.low_p50_f);
                }
                d.precip_prob_pct = ((0.88 * d.precip_prob_pct as f64 + 0.12 * ir.pop_pct as f64).round() as u8).min(95);
                if ir.snow_prob_pct > d.frozen_member_pct {
                    d.frozen_member_pct = ((0.85 * d.frozen_member_pct as f64 + 0.15 * ir.snow_prob_pct as f64).round() as u8).min(90);
                }
                d.spread_deg_f = (d.high_p90_f - d.high_p10_f).max(2);
                d.temp_anomaly_f = d.high_p50_f - d.normal_high_f;
            }
        }
    }
    let has_icon_eps = icon_matched_days >= 1;
    let mut icon_sampled_m = 0usize;
    let mut icon_pool_m = 40usize;
    if has_icon_eps {
        if let Some(ref ic) = icon_eps_direct {
            icon_pool_m = ic.member_count;
            icon_sampled_m = if ic.sampled_members > 0 {
                ic.sampled_members
            } else {
                ic.member_count
            };
            member_count = member_count.saturating_add(icon_sampled_m as u16);
        }
    }
    if let Some(ref gp) = geps_direct {
        for d in &mut days {
            if let Some(gr) = gp.lookup_day(&loc.id, loc.lat, loc.lon, &d.date) {
                if d.cmc_mean_high_f.is_none() {
                    d.cmc_mean_high_f = gr.high_p50_f.map(|v| v.round() as i32);
                }
                let geps_wint = gr.snow_prob_pct.max(gr.ice_prob_pct);
                if geps_wint > d.frozen_member_pct {
                    d.frozen_member_pct = ((0.75 * d.frozen_member_pct as f64 + 0.25 * geps_wint as f64).round() as u8).min(90);
                }
            }
        }
    }

    let loc_daily = loc_entry
        .get("daily")
        .and_then(|d| d.as_object())
        .ok_or_else(|| anyhow!("Missing daily object at index 0"))?;
    let (t_6_10, p_6_10) = compute_ensemble_window_verdicts(loc_daily, loc.lat, 6, 10);
    let (t_8_14, p_8_14) = compute_ensemble_window_verdicts(loc_daily, loc.lat, 8, 14);

    let mut models_used_vec = vec![
        "ECMWF IFS (51m)".into(),
        "ECMWF AIFS (51m)".into(),
        "NOAA GEFS (31m)".into(),
        "NOAA AI-GEFS (31m)".into(),
        "Canadian ECCC GEPS (21m)".into(),
        "UKMO ENS (18m)".into(),
    ];
    if has_icon_eps {
        models_used_vec.insert(
            4,
            format!(
                "DWD ICON-EPS Direct ({}m sampled / {}m pool, Days 6–7)",
                icon_sampled_m, icon_pool_m
            ),
        );
    }
    models_used_vec.push("NOAA GFS 500mb".into());
    models_used_vec.push("NOAA CPC AO/NAO/PNA & 6–14d".into());

    let ens_source_lbl = if has_icon_eps {
        format!(
            "{}-Member Sampled 5-Center Dual-AI Ensemble (243m pool on Days 6–7 incl. DWD ICON-EPS {}m/{}m; 203m 4-Center on Days 8–14)",
            member_count, icon_sampled_m, icon_pool_m
        )
    } else {
        format!(
            "{}-Member 4-Center Dual-AI Grand Ensemble (Euro IFS 51 + Euro AIFS 51 + NOAA GEFS 31 + NOAA AI-GEFS 31 + Canadian CMC 21 + UKMO 18)",
            member_count
        )
    };

    Ok(EnsembleDaysResult {
        days,
        ozarks,
        central,
        south,
        member_count,
        ens_source: ens_source_lbl,
        verdicts: HeelerWindowVerdicts {
            t_6_10,
            p_6_10,
            t_8_14,
            p_8_14,
        },
        is_s3_failover: false,
        models_used: models_used_vec,
    })
}

// 26 statewide Arkansas anchor cities for Days 8-14 Snow Probability & Outlier Spread maps
const AR_SNOW_ANCHORS: &[(&str, f64, f64, &str)] = &[
    ("Rogers", 36.33, -94.12, "Ozarks"),
    ("Fayetteville", 36.06, -94.16, "Ozarks"),
    ("Harrison", 36.23, -93.11, "Ozarks"),
    ("Mountain Home", 36.34, -92.39, "Ozarks"),
    ("Pocahontas", 36.26, -90.97, "Northeast"),
    ("Jonesboro", 35.84, -90.70, "Northeast"),
    ("Blytheville", 35.93, -89.92, "Northeast"),
    ("Fort Smith", 35.39, -94.40, "River Valley"),
    ("Russellville", 35.28, -93.13, "River Valley"),
    ("Clinton", 35.59, -92.46, "Ozarks"),
    ("Batesville", 35.77, -91.64, "North Central"),
    ("Searcy", 35.25, -91.74, "Central"),
    ("Wynne", 35.22, -90.79, "East AR"),
    ("West Memphis", 35.15, -90.18, "East AR"),
    ("Mena", 34.59, -94.24, "Ouachitas"),
    ("Danville", 35.05, -93.39, "Ouachitas"),
    ("Conway", 35.09, -92.44, "Central"),
    ("Little Rock", 34.75, -92.29, "Central"),
    ("Hot Springs", 34.50, -93.06, "Ouachitas"),
    ("Stuttgart", 34.50, -91.55, "East AR"),
    ("Pine Bluff", 34.23, -92.00, "Central"),
    ("Arkadelphia", 34.12, -93.05, "Southwest"),
    ("Texarkana", 33.43, -94.05, "Southwest"),
    ("Camden", 33.58, -92.83, "South AR"),
    ("El Dorado", 33.21, -92.67, "South AR"),
    ("Monticello", 33.63, -91.79, "Southeast"),
];

/// Returns true when any day in the Days 8-14 window falls within Arkansas snow season (Oct 1 - Mar 31).
fn is_snow_season_window(days: &[LongRangeDayOutlook]) -> bool {
    days.iter()
        .filter_map(|d| NaiveDate::parse_from_str(&d.date, "%Y-%m-%d").ok())
        .any(|dt| matches!(dt.month(), 10 | 11 | 12 | 1 | 2 | 3))
}

/// Shows the Snow Potential card unconditionally Oct 1 - Mar 31, and outside that window
/// only when a strong snow signal is detected (>=30% dusting or >=15% >=1" across 103 members).
fn should_show_snow_potential(in_season: bool, max_dusting_pct: u8, max_1in_pct: u8) -> bool {
    in_season || max_dusting_pct >= 30 || max_1in_pct >= 15
}

/// Fetches 103-member physics snowfall ensemble (ECMWF IFS 51 + NOAA GEFS 31 + Canadian CMC GEPS 21)
/// across 26 Arkansas cities for Days 8-14 in ONE batched zero-quota call (cached 6h statewide).
/// Displays Oct 1 - Mar 31, or outside that window only when a strong snow signal is detected.
async fn fetch_statewide_snow_potential(
    client: &Client,
    cache: &CacheStore,
    days: &[LongRangeDayOutlook],
    ozarks: &RegionalDailySummary,
) -> Option<LongRangeSnowOutlook> {
    let first_date = days
        .first()
        .and_then(|d| NaiveDate::parse_from_str(&d.date, "%Y-%m-%d").ok())?;
    let in_season = is_snow_season_window(days);

    // Outside Oct 1 - Mar 31: skip deep summer (Jun-Aug) completely, and in shoulder months (Apr/May/Sep)
    // only query the 26-city snowfall ensemble if cold air or wintry members are already flagged.
    if !in_season {
        if matches!(first_date.month(), 6 | 7 | 8) {
            return None;
        }
        let has_offseason_wintry_hint = ozarks.max_frozen_pct >= 15
            || days
                .iter()
                .any(|d| d.frozen_member_pct >= 15 || d.low_p10_f <= 36);
        if !has_offseason_wintry_hint {
            return None;
        }
    }

    let window_label = format!(
        "{} – {}",
        days.first().map(|d| d.day_label.as_str()).unwrap_or("Day 8"),
        days.last().map(|d| d.day_label.as_str()).unwrap_or("Day 14")
    );
    let cache_key = format!("lr_snow_103m:v1:{}", first_date.format("%Y-%m-%d"));
    if let Some(mut cached) = cache.get_fresh::<LongRangeSnowOutlook>(&cache_key) {
        for b in &mut cached.bullets {
            *b = crate::services::ai_analyst::sanitize_ai_prose(b);
        }
        return should_show_snow_potential(
            in_season,
            cached.max_dusting_prob_pct,
            cached.max_1in_prob_pct,
        )
        .then_some(cached);
    }

    if rate_limit::is_cooling_down("open_meteo") {
        return cache
            .get_stale::<LongRangeSnowOutlook>(&cache_key)
            .filter(|c| should_show_snow_potential(in_season, c.max_dusting_prob_pct, c.max_1in_prob_pct));
    }

    let lats: String = AR_SNOW_ANCHORS
        .iter()
        .map(|(_, la, _, _)| format!("{:.2}", la))
        .collect::<Vec<_>>()
        .join(",");
    let lons: String = AR_SNOW_ANCHORS
        .iter()
        .map(|(_, _, lo, _)| format!("{:.2}", lo))
        .collect::<Vec<_>>()
        .join(",");

    let url = format!(
        "https://ensemble-api.open-meteo.com/v1/ensemble?latitude={}&longitude={}&daily=snowfall_sum&models=ecmwf_ifs025,gfs_seamless,gem_global&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=15",
        lats, lons
    );

    let stale_filtered = || {
        cache
            .get_stale::<LongRangeSnowOutlook>(&cache_key)
            .filter(|c| should_show_snow_potential(in_season, c.max_dusting_prob_pct, c.max_1in_prob_pct))
    };

    let raw_json: Value = match client.get(&url).timeout(Duration::from_secs(10)).send().await {
        Ok(resp) => match rate_limit::check_response("open_meteo", resp, 600, 43_200) {
            Ok(ok_resp) => match ok_resp.error_for_status() {
                Ok(r) => match r.json::<Value>().await {
                    Ok(v) => v,
                    Err(_) => return stale_filtered(),
                },
                Err(_) => return stale_filtered(),
            },
            Err(_) => return stale_filtered(),
        },
        Err(_) => return stale_filtered(),
    };

    let arr = raw_json.as_array()?;
    if arr.len() < AR_SNOW_ANCHORS.len() {
        return stale_filtered();
    }

    // Determine exact Days 8-14 index slice matching `days` dates
    let first_daily = arr[0].get("daily")?.as_object()?;
    let times: Vec<String> = first_daily
        .get("time")?
        .as_array()?
        .iter()
        .filter_map(|v| v.as_str().map(|s| s.to_string()))
        .collect();
    let target_dates: Vec<&str> = days.iter().map(|d| d.date.as_str()).collect();
    let day_indices: Vec<usize> = times
        .iter()
        .enumerate()
        .filter(|(_, t)| target_dates.contains(&t.as_str()))
        .map(|(i, _)| i)
        .collect();
    if day_indices.is_empty() {
        return None;
    }

    let snow_keys: Vec<String> = first_daily
        .keys()
        .filter(|k| k.starts_with("snowfall_sum"))
        .cloned()
        .collect();
    if snow_keys.is_empty() {
        return None;
    }
    let member_count = snow_keys.len() as u16;

    // Detect if Open-Meteo returned cm instead of inch (defensive unit check)
    let is_cm = arr[0]
        .get("daily_units")
        .and_then(|u| u.as_object())
        .and_then(|u| snow_keys.first().and_then(|k| u.get(k)))
        .and_then(|v| v.as_str())
        .map(|u| u.eq_ignore_ascii_case("cm"))
        .unwrap_or(false);
    let unit_div = if is_cm { 2.54 } else { 1.0 };

    let mut per_day_hits: Vec<u32> = vec![0; day_indices.len()];
    let mut points: Vec<LongRangeSnowPoint> = Vec::with_capacity(AR_SNOW_ANCHORS.len());

    for (idx, &(name, lat, lon, region)) in AR_SNOW_ANCHORS.iter().enumerate() {
        let Some(daily) = arr[idx].get("daily").and_then(|d| d.as_object()) else {
            continue;
        };
        let mut totals: Vec<f64> = Vec::with_capacity(snow_keys.len());
        for k in &snow_keys {
            let Some(vals) = daily.get(k).and_then(|v| v.as_array()) else {
                continue;
            };
            let mut sum_in = 0.0;
            let mut any_valid = false;
            for (slot, &di) in day_indices.iter().enumerate() {
                if let Some(raw_v) = vals.get(di).and_then(|v| v.as_f64()) {
                    if raw_v.is_finite() {
                        let v_in = (raw_v / unit_div).max(0.0);
                        sum_in += v_in;
                        any_valid = true;
                        if v_in >= 0.1 {
                            per_day_hits[slot] += 1;
                        }
                    }
                }
            }
            if any_valid {
                totals.push(sum_in);
            }
        }
        if totals.is_empty() {
            continue;
        }
        totals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = totals.len();
        let prob_dusting = ((totals.iter().filter(|&&x| x >= 0.1).count() as f64 / n as f64) * 100.0).round() as u8;
        let prob_1in = ((totals.iter().filter(|&&x| x >= 1.0).count() as f64 / n as f64) * 100.0).round() as u8;
        let prob_3in = ((totals.iter().filter(|&&x| x >= 3.0).count() as f64 / n as f64) * 100.0).round() as u8;
        let p50 = (totals[n / 2] * 10.0).round() / 10.0;
        let p90 = (totals[((n - 1) as f64 * 0.90).round() as usize] * 10.0).round() / 10.0;
        // 98th percentile / extreme outlier (1-2 members only), capped at 18" for realism
        let max_out = (totals[n - 1].min(18.0) * 10.0).round() / 10.0;

        points.push(LongRangeSnowPoint {
            name: name.into(),
            lat,
            lon,
            region: region.into(),
            prob_dusting_pct: prob_dusting,
            prob_1in_pct: prob_1in,
            prob_3in_pct: prob_3in,
            p50_in: p50,
            p90_in: p90,
            max_outlier_in: max_out,
        });
    }

    if points.is_empty() {
        return None;
    }

    let max_dusting = points.iter().map(|p| p.prob_dusting_pct).max().unwrap_or(0);
    let max_1in = points.iter().map(|p| p.prob_1in_pct).max().unwrap_or(0);
    let max_outlier = points
        .iter()
        .map(|p| p.max_outlier_in)
        .fold(0.0_f64, f64::max);

    let peak_day_label = per_day_hits
        .iter()
        .enumerate()
        .max_by_key(|(_, &h)| h)
        .filter(|(_, &h)| h > 0)
        .and_then(|(slot, _)| {
            let di = day_indices[slot];
            let date_str = times.get(di)?;
            days.iter()
                .find(|d| d.date == *date_str)
                .map(|d| d.day_label.clone())
        });

    let north_max = points
        .iter()
        .filter(|p| p.lat >= 35.6)
        .map(|p| p.prob_dusting_pct)
        .max()
        .unwrap_or(0);
    let central_avg = {
        let c: Vec<u8> = points
            .iter()
            .filter(|p| p.lat >= 34.4 && p.lat < 35.6)
            .map(|p| p.prob_dusting_pct)
            .collect();
        if c.is_empty() { 0 } else { (c.iter().map(|&x| x as u32).sum::<u32>() / c.len() as u32) as u8 }
    };
    let south_avg = {
        let s: Vec<u8> = points
            .iter()
            .filter(|p| p.lat < 34.4)
            .map(|p| p.prob_dusting_pct)
            .collect();
        if s.is_empty() { 0 } else { (s.iter().map(|&x| x as u32).sum::<u32>() / s.len() as u32) as u8 }
    };

    let headline = if max_dusting >= 45 {
        format!("Watchable Snow Signal Developing Across Northern Arkansas ({})", window_label)
    } else if max_dusting >= 15 {
        format!("Accumulating Snow Remains Unlikely for Most of Arkansas — Low Signal North ({})", window_label)
    } else if max_dusting >= 5 {
        format!("Very Low Snow Signal Across Arkansas ({})", window_label)
    } else {
        format!("No Meaningful Snow Signal Across Arkansas ({})", window_label)
    };

    let mut bullets = Vec::new();
    bullets.push(format!(
        "Across {} physics ensemble members (Euro IFS 51 + NOAA GEFS 31 + Canadian GEPS 21), chances for at least a dusting (≥0.1\") peak near {}% in the northern Ozarks, averaging ~{}% in Central Arkansas and ~{}% in South Arkansas{}.",
        member_count,
        north_max,
        central_avg,
        south_avg,
        peak_day_label
            .as_ref()
            .map(|d| format!(" (highest signal around {})", d))
            .unwrap_or_default()
    ));
    if max_outlier >= 0.5 {
        bullets.push(format!(
            "High Uncertainty: The Extreme Max Spread map highlights 1–2 outlier members reaching up to {:.1}\" — these look dramatic on social media snowfall maps, but should be treated strictly as low-probability outliers rather than a forecast.",
            max_outlier
        ));
    } else {
        bullets.push(
            "Almost all ensemble members remain dry or liquid rain across the state, with even the highest outlier members showing little to no accumulation.".into()
        );
    }
    bullets.push(
        "Long-range snowfall potential updates every 6 hours — check the Precipitation tab once a potential winter system enters the 7-day window for exact accumulation ranges.".into()
    );

    let out = LongRangeSnowOutlook {
        window_label,
        member_count,
        peak_day_label,
        max_dusting_prob_pct: max_dusting,
        max_1in_prob_pct: max_1in,
        max_outlier_in: (max_outlier * 10.0).round() / 10.0,
        headline,
        bullets,
        points,
    };
    cache.set(&cache_key, &out, 21_600);
    should_show_snow_potential(in_season, out.max_dusting_prob_pct, out.max_1in_prob_pct)
        .then_some(out)
}

/// Parses a NOAA CPC GEFS 14-day teleconnection CSV (`lead,member,time,<index>,valid_time`)
/// and extracts the latest run's 31-member mean for lead 0 (current) and leads 8–14 (extended window).
pub fn parse_cpc_gefs_teleconnection_csv(id: &str, name: &str, csv: &str) -> Option<TeleconnectionIndex> {
    let mut latest_run = String::new();
    let mut rows: Vec<(u8, String, f64)> = Vec::new();
    for line in csv.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 4 {
            continue;
        }
        let Ok(lead) = cols[0].trim().parse::<u8>() else {
            continue;
        };
        let run_date = cols[2].trim();
        let Ok(val) = cols[3].trim().parse::<f64>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        if run_date > latest_run.as_str() {
            latest_run = run_date.to_string();
        }
        rows.push((lead, run_date.to_string(), val));
    }
    if latest_run.is_empty() {
        return None;
    }

    let mut cur_vals = Vec::new();
    let mut ext_vals = Vec::new();
    for (lead, run_date, val) in rows {
        if run_date != latest_run {
            continue;
        }
        if lead <= 1 {
            cur_vals.push(val);
        }
        if (8..=14).contains(&lead) {
            ext_vals.push(val);
        }
    }
    if ext_vals.is_empty() {
        return None;
    }
    let ext_mean = (ext_vals.iter().sum::<f64>() / ext_vals.len() as f64 * 100.0).round() / 100.0;
    let cur_mean = if !cur_vals.is_empty() {
        (cur_vals.iter().sum::<f64>() / cur_vals.len() as f64 * 100.0).round() / 100.0
    } else {
        ext_mean
    };

    let phase = if ext_mean >= 0.45 {
        "Positive"
    } else if ext_mean <= -0.45 {
        "Negative"
    } else {
        "Neutral"
    };

    let impact = match (id, phase) {
        ("AO", "Negative") => "Negative (-AO): Weakened surface Arctic jet stream (1000 hPa) increases odds of cold-air spills into the Plains & Arkansas.",
        ("AO", "Positive") => "Positive (+AO): Stronger surface Arctic jet stream (1000 hPa) keeps the deepest cold air bottled north of Arkansas.",
        ("AO", _) => "Neutral AO: No strong surface Arctic blocking signal; Pacific flow and fronts dominate.",
        ("NAO", "Negative") => "Negative (-NAO): Greenland blocking slows storm tracks and helps reinforce cooler troughs across the Mid-South.",
        ("NAO", "Positive") => "Positive (+NAO): Progressive Atlantic jet favors faster-moving fronts and quicker warmups between systems.",
        ("NAO", _) => "Neutral NAO: Unblocked North Atlantic allows systems to move steadily across Arkansas.",
        ("PNA", "Positive") => "Positive (+PNA): Western U.S. ridge favors downstream troughing, colder fronts, and active storm tracks into Arkansas.",
        ("PNA", "Negative") => "Negative (-PNA): Western U.S. trough tends to pump milder ridging over Arkansas and the Southeast.",
        _ => "Neutral PNA: Balanced West-to-East flow with mixed warm and cool swings across Arkansas.",
    };

    Some(TeleconnectionIndex {
        id: id.into(),
        name: name.into(),
        current_value: cur_mean,
        day_8_14_mean: ext_mean,
        phase: phase.into(),
        arkansas_impact: impact.into(),
    })
}

#[derive(Debug, Deserialize)]
struct Era5PchClimo {
    pch100_mean_m: Vec<f64>,
    pch100_std_m: Vec<f64>,
    pch150_mean_m: Vec<f64>,
    pch150_std_m: Vec<f64>,
}

fn era5_pch_climo() -> &'static Era5PchClimo {
    static CLIMO: std::sync::OnceLock<Era5PchClimo> = std::sync::OnceLock::new();
    CLIMO.get_or_init(|| {
        serde_json::from_str(include_str!("../../data/era5_pch_climo_1991_2020.json"))
            .expect("embedded era5_pch_climo_1991_2020.json must be valid JSON")
    })
}

fn pch_climo_for_doy(doy: u32) -> (f64, f64, f64, f64) {
    let c = era5_pch_climo();
    let idx = (doy.saturating_sub(1) as usize).min(c.pch100_mean_m.len().saturating_sub(1));
    (
        c.pch100_mean_m[idx],
        c.pch100_std_m[idx].max(15.0),
        c.pch150_mean_m[idx],
        c.pch150_std_m[idx].max(15.0),
    )
}

/// Shared Arkansas MJO phase impact wording (Wheeler & Hendon 2004; Gensini & Marinaro 2016).
fn format_mjo_phase_impact(phase_num: u8, amp: f64, month: u32, extra_note: Option<&str>) -> (String, String) {
    let cool_season = matches!(month, 10 | 11 | 12 | 1 | 2 | 3 | 4);
    let (phase_lbl, mut impact) = if amp < 1.0 {
        (
            format!("Weak (Ph {})", phase_num),
            format!(
                "Weak MJO (amplitude {:.2}, inside unit circle, Phase {}) — minimal tropical Rossby-wave forcing; mid-latitude jet swings dominate Arkansas.",
                amp, phase_num
            ),
        )
    } else if matches!(phase_num, 8 | 1 | 2) {
        (
            format!("Phase {}", phase_num),
            if cool_season {
                format!(
                    "Active MJO Phase {} (amp {:.2}): Tropical convection near Africa/Indian Ocean historically favors downstream U.S. troughing and colder/more active Days 10–14 swings into Arkansas.",
                    phase_num, amp
                )
            } else {
                format!(
                    "Active MJO Phase {} (amp {:.2}): Tropical wave forcing supports enhanced synoptic wave activity and periodic rain corridors into the Mid-South.",
                    phase_num, amp
                )
            },
        )
    } else if matches!(phase_num, 4 | 5 | 6) {
        (
            format!("Phase {}", phase_num),
            if cool_season {
                format!(
                    "Active MJO Phase {} (amp {:.2}): Maritime Continent/West Pacific convection favors milder Southeast ridging over Arkansas, keeping deeper cold pools farther north.",
                    phase_num, amp
                )
            } else {
                format!(
                    "Active MJO Phase {} (amp {:.2}): Maritime Continent/West Pacific convection tends to reinforce warm subtropical ridging over the Mid-South.",
                    phase_num, amp
                )
            },
        )
    } else if phase_num == 7 {
        (
            format!("Phase {}", phase_num),
            if cool_season {
                format!(
                    "Active MJO Phase 7 (amp {:.2}): West Pacific convection historically builds North Pacific/Alaskan ridging, acting as a classic Days 10–14 precursor for downstream cold fronts and wintry/Arctic surges toward Arkansas.",
                    amp
                )
            } else {
                format!(
                    "Active MJO Phase 7 (amp {:.2}): West Pacific forcing often amplifies Plains-to-Mid-South troughs and periodic storm corridors across Arkansas.",
                    amp
                )
            },
        )
    } else {
        (
            format!("Phase {}", phase_num),
            if cool_season {
                format!(
                    "Active MJO Phase 3 (amp {:.2}): Eastern Indian Ocean convection often precedes milder-to-wet Plains-to-Mid-South storm corridors across Arkansas before transitioning toward Southeast ridging.",
                    amp
                )
            } else {
                format!(
                    "Active MJO Phase 3 (amp {:.2}): Eastern Indian Ocean convection tends to support active subtropical moisture transport and passing rain/storm waves into Arkansas.",
                    amp
                )
            },
        )
    };
    if let Some(note) = extra_note {
        impact.push(' ');
        impact.push_str(note);
    }
    (phase_lbl, impact)
}

/// Extracts latest (date_iso, phase_num, amp) from NOAA PSL Real-time OLR MJO Index (`romi.cpcolr.1x.txt`).
fn extract_psl_romi_latest(raw: &str) -> Option<(String, u8, f64)> {
    let mut latest: Option<(String, f64, f64, f64)> = None;
    for line in raw.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() < 7 {
            continue;
        }
        let (Ok(yr), Ok(mo), Ok(dy)) = (p[0].parse::<i32>(), p[1].parse::<u32>(), p[2].parse::<u32>()) else {
            continue;
        };
        let (Ok(pc1), Ok(pc2), Ok(amp)) = (p[4].parse::<f64>(), p[5].parse::<f64>(), p[6].parse::<f64>()) else {
            continue;
        };
        if pc1.is_finite() && pc2.is_finite() && amp.is_finite() && amp < 50.0 {
            latest = Some((format!("{:04}-{:02}-{:02}", yr, mo, dy), pc1, pc2, amp));
        }
    }
    let (date_s, pc1, pc2, amp) = latest?;
    let rmm1_eq = pc2;
    let rmm2_eq = -pc1;
    let deg = rmm2_eq.atan2(rmm1_eq).to_degrees().rem_euclid(360.0);
    let phase_num: u8 = ((((deg + 180.0).rem_euclid(360.0) / 45.0).floor() as u8) % 8) + 1;
    Some((date_s, phase_num, amp))
}

#[cfg(test)]
fn build_bom_rmm_teleconnection(
    phase_num: u8,
    amp: f64,
    month: u32,
    romi_diag: Option<(u8, f64)>,
) -> TeleconnectionIndex {
    let extra = romi_diag.and_then(|(romi_ph, romi_amp)| {
        if amp >= 1.0 && romi_amp < 0.80 {
            Some(format!(
                "(Note: tropical OLR convection via NOAA ROMI has eased to amp {:.2}, so planetary wind inertia is driving the remaining RMM signal.)",
                romi_amp
            ))
        } else if amp < 1.0 && romi_amp >= 1.15 {
            Some(format!(
                "(Note: emerging tropical convection detected on NOAA ROMI Phase {} amp {:.2} ahead of wind-index RMM response.)",
                romi_ph, romi_amp
            ))
        } else {
            None
        }
    });
    let (phase_lbl, impact) = format_mjo_phase_impact(phase_num, amp, month, extra.as_deref());

    TeleconnectionIndex {
        id: "MJO".into(),
        name: "Madden-Julian Oscillation (MJO · RMM)".into(),
        current_value: (amp * 100.0).round() / 100.0,
        day_8_14_mean: phase_num as f64,
        phase: phase_lbl,
        arkansas_impact: impact,
    }
}

/// Parses live official Australian Bureau of Meteorology (BoM) Wheeler-Hendon Real-time Multivariate MJO
/// (`rmm.74toRealtime.txt`, Wheeler & Hendon 2004 MWR — matching NOAA CPC & Gensini Arkansas lag composites)
/// and cross-checks with NOAA PSL convective `ROMI` (Kiladis et al. 2014) to flag circulation-vs-convection decoupling!
#[cfg(test)]
fn parse_bom_rmm_mjo(raw: &str, month: u32, romi_diag: Option<(u8, f64)>) -> Option<TeleconnectionIndex> {
    let mut latest: Option<(String, f64, f64, u8, f64)> = None;
    for line in raw.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() < 7 {
            continue;
        }
        let (Ok(yr), Ok(mo), Ok(dy)) = (p[0].parse::<i32>(), p[1].parse::<u32>(), p[2].parse::<u32>()) else {
            continue;
        };
        let (Ok(rmm1), Ok(rmm2), Ok(ph), Ok(amp)) = (
            p[3].parse::<f64>(),
            p[4].parse::<f64>(),
            p[5].parse::<u8>(),
            p[6].parse::<f64>(),
        ) else {
            continue;
        };
        if rmm1.is_finite() && rmm2.is_finite() && amp.is_finite() && amp < 50.0 && (1..=8).contains(&ph) {
            latest = Some((format!("{:04}-{:02}-{:02}", yr, mo, dy), rmm1, rmm2, ph, amp));
        }
    }
    let (_date_s, _rmm1, _rmm2, phase_num, amp) = latest?;
    Some(build_bom_rmm_teleconnection(phase_num, amp, month, romi_diag))
}

/// Fallback parser for live NOAA PSL Real-time OLR MJO Index (`romi.cpcolr.1x.txt`, Kiladis et al. 2014)
/// enriched with 50-hPa QBO–MJO modulation (Yoo & Son 2016) and warm-season BSISO1/2 awareness.
fn parse_psl_romi_mjo(raw: &str, month: u32, qbo_ms: Option<f64>) -> Option<TeleconnectionIndex> {
    let (_date_s, phase_num, amp) = extract_psl_romi_latest(raw)?;
    let cool_season = matches!(month, 10 | 11 | 12 | 1 | 2 | 3 | 4);
    let extra = if cool_season {
        match qbo_ms {
            Some(q) if q <= -3.0 => Some(format!(
                "Easterly 50 hPa QBO ({:+.1} m/s) amplifies and extends MJO Rossby-wave teleconnections across North America.",
                q
            )),
            Some(q) if q >= 3.0 => Some(format!(
                "Westerly 50 hPa QBO ({:+.1} m/s) modestly dampens MJO amplitude and favors faster eastward propagation.",
                q
            )),
            _ => None,
        }
    } else {
        Some(
            "May–Oct Boreal Summer Intraseasonal Oscillation (BSISO) regime: northward-propagating monsoon convection modulates Gulf moisture surges and ridge placement across the Mid-South."
                .to_string(),
        )
    };
    let (phase_lbl, impact) = format_mjo_phase_impact(phase_num, amp, month, extra.as_deref());

    Some(TeleconnectionIndex {
        id: "MJO".into(),
        name: if cool_season {
            "Madden-Julian Oscillation (MJO · ROMI)".into()
        } else {
            "Tropical Intraseasonal (ROMI / BSISO)".into()
        },
        current_value: (amp * 100.0).round() / 100.0,
        day_8_14_mean: phase_num as f64,
        phase: phase_lbl,
        arkansas_impact: impact,
    })
}

/// Parses the latest valid monthly value from NOAA PSL 50-hPa QBO (`qbo.data`) or NCEI ERSSTv5 PDO (`ersst.v5.pdo.dat`).
fn parse_latest_monthly_table_val(raw: &str, missing_abs_threshold: f64) -> Option<(i32, usize, f64)> {
    let mut latest: Option<(i32, usize, f64)> = None;
    for line in raw.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() < 13 {
            continue;
        }
        let Ok(yr) = p[0].parse::<i32>() else {
            continue;
        };
        if !(1850..=2100).contains(&yr) {
            continue;
        }
        for (m_idx, tok) in p.iter().skip(1).take(12).enumerate() {
            if let Ok(v) = tok.parse::<f64>() {
                if v.is_finite() && v.abs() < missing_abs_threshold {
                    latest = Some((yr, m_idx + 1, v));
                }
            }
        }
    }
    latest
}

/// Parses the `ORIGINAL DATA` section of NOAA CPC's operational 50-hPa QBO index (`qbo.u50.index`).
/// Uses fixed-width 7-char columns after the 4-char year because `-999.90` sentinels abut adjacent numbers
/// with no separating space (e.g. `12.76-999.90`). Returns `(year, month_1_12, u50_ms)` for the newest valid month.
fn parse_cpc_qbo_u50(raw: &str) -> Option<(i32, usize, f64)> {
    let mut in_original = false;
    let mut latest: Option<(i32, usize, f64)> = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.contains("ORIGINAL") && trimmed.contains("DATA") {
            in_original = true;
            continue;
        }
        if in_original && (trimmed.contains("ANOMALY") || trimmed.contains("STANDARDIZED")) {
            break;
        }
        if !in_original || !line.is_ascii() || line.len() < 11 {
            continue;
        }
        let Ok(yr) = line[0..4].trim().parse::<i32>() else {
            continue;
        };
        if !(1950..=2100).contains(&yr) {
            continue;
        }
        let rest = &line[4..];
        for m_idx in 0..12 {
            let start = m_idx * 7;
            let end = (start + 7).min(rest.len());
            if start >= rest.len() {
                break;
            }
            if let Ok(v) = rest[start..end].trim().parse::<f64>() {
                if v.is_finite() && v.abs() < 90.0 {
                    latest = Some((yr, m_idx + 1, v));
                }
            }
        }
    }
    latest
}

/// Fetches live zero-quota NOAA CPC 50-hPa Quasi-Biennial Oscillation (`qbo.u50.index`, 24h cached),
/// enforcing freshness (<= 4 months old) so a stalled upstream table can never inject opposite-phase QBO!
async fn fetch_noaa_psl_qbo(client: &Client, cache: &CacheStore) -> Option<(f64, TeleconnectionIndex)> {
    let key = "noaa_cpc_qbo_u50:v2";
    if let Some(cached) = cache.get_fresh::<(f64, TeleconnectionIndex)>(key) {
        return Some(cached);
    }
    let Ok(resp) = client
        .get("https://www.cpc.ncep.noaa.gov/data/indices/qbo.u50.index")
        .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
        .timeout(Duration::from_secs(8))
        .send()
        .await
    else {
        return cache.get_stale::<(f64, TeleconnectionIndex)>(key);
    };
    let Ok(ok_resp) = resp.error_for_status() else {
        return cache.get_stale::<(f64, TeleconnectionIndex)>(key);
    };
    let Ok(txt) = ok_resp.text().await else {
        return cache.get_stale::<(f64, TeleconnectionIndex)>(key);
    };
    let Some((yr, mo, val)) = parse_cpc_qbo_u50(&txt) else {
        return cache.get_stale::<(f64, TeleconnectionIndex)>(key);
    };
    // Reject stalled upstream QBO tables older than 4 months so opposite-phase modulation never leaks
    let now = Utc::now().date_naive();
    let age_months = (now.year() - yr) * 12 + (now.month() as i32 - mo as i32);
    if age_months > 4 || age_months < -2 {
        return None;
    }
    let (phase, impact) = if val <= -3.0 {
        (
            "Easterly (QBO-E)".to_string(),
            format!(
                "Easterly 50 hPa tropical stratospheric winds ({:+.1} m/s as of {:04}-{:02}) strengthen winter MJO teleconnections and slightly raise mid-to-late winter Polar Vortex disruption odds.",
                val, yr, mo
            ),
        )
    } else if val >= 3.0 {
        (
            "Westerly (QBO-W)".to_string(),
            format!(
                "Westerly 50 hPa tropical stratospheric winds ({:+.1} m/s as of {:04}-{:02}) favor a more stable Polar Vortex and somewhat weaker winter MJO-to-Mid-South teleconnection amplitude.",
                val, yr, mo
            ),
        )
    } else {
        (
            "Transition".to_string(),
            format!(
                "Near-neutral/transitioning 50 hPa QBO ({:+.1} m/s as of {:04}-{:02}) — minimal stratospheric modulation of MJO or Polar Vortex coupling.",
                val, yr, mo
            ),
        )
    };
    let idx = TeleconnectionIndex {
        id: "QBO".into(),
        name: "Quasi-Biennial Oscillation (50 hPa QBO)".into(),
        current_value: (val * 10.0).round() / 10.0,
        day_8_14_mean: (val * 10.0).round() / 10.0,
        phase,
        arkansas_impact: impact,
    };
    let out = (val, idx);
    cache.set(key, &out, 86_400);
    Some(out)
}

/// Fetches live zero-quota NOAA NCEI ERSSTv5 Pacific Decadal Oscillation (`ersst.v5.pdo.dat`, 24h cached).
async fn fetch_ncei_pdo(client: &Client, cache: &CacheStore) -> Option<(f64, String, TeleconnectionIndex)> {
    let key = "ncei_ersst_pdo:v1";
    if let Some(cached) = cache.get_fresh::<(f64, String, TeleconnectionIndex)>(key) {
        return Some(cached);
    }
    let Ok(resp) = client
        .get("https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat")
        .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
        .timeout(Duration::from_secs(8))
        .send()
        .await
    else {
        return cache.get_stale::<(f64, String, TeleconnectionIndex)>(key);
    };
    let Ok(ok_resp) = resp.error_for_status() else {
        return cache.get_stale::<(f64, String, TeleconnectionIndex)>(key);
    };
    let Ok(txt) = ok_resp.text().await else {
        return cache.get_stale::<(f64, String, TeleconnectionIndex)>(key);
    };
    let Some((_yr, _mo, val)) = parse_latest_monthly_table_val(&txt, 50.0) else {
        return cache.get_stale::<(f64, String, TeleconnectionIndex)>(key);
    };
    let (phase, impact) = if val <= -0.5 {
        (
            "Negative".to_string(),
            format!(
                "Negative PDO ({:+.2}) reinforces cooler West Coast waters and a stronger North Pacific ridge — amplifying warm/dry southern swings during La Niña and modulating storm tracks across Arkansas.",
                val
            ),
        )
    } else if val >= 0.5 {
        (
            "Positive".to_string(),
            format!(
                "Positive PDO ({:+.2}) supports warmer eastern North Pacific SSTs and a deeper Aleutian low — generally boosting subtropical jet moisture into the Southern Plains and Arkansas.",
                val
            ),
        )
    } else {
        (
            "Neutral".to_string(),
            format!(
                "Near-neutral PDO ({:+.2}) leaves seasonal Pacific jet-stream modulation mainly to ENSO and intraseasonal PNA/MJO swings.",
                val
            ),
        )
    };
    let idx = TeleconnectionIndex {
        id: "PDO".into(),
        name: "Pacific Decadal Oscillation (NCEI PDO)".into(),
        current_value: (val * 100.0).round() / 100.0,
        day_8_14_mean: (val * 100.0).round() / 100.0,
        phase: phase.clone(),
        arkansas_impact: impact,
    };
    let out = (val, phase, idx);
    cache.set(key, &out, 86_400);
    Some(out)
}

/// Parses latest `(nino12_ssta, nino4_ssta)` from NOAA CPC `wksst9120.for` fixed-width table
/// (exact 4-byte SSTA columns `[19..23]` and `[58..62]`, ASCII-guarded).
fn parse_cpc_wksst_latest(txt: &str) -> Option<(f64, f64)> {
    let mut latest: Option<(f64, f64)> = None;
    for line in txt.lines() {
        if !line.is_ascii() || line.len() < 62 {
            continue;
        }
        let date_part = line[0..10].trim();
        if date_part.len() < 9 || !date_part.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
            continue;
        }
        let n12_anom = line[19..23].trim().parse::<f64>().ok();
        let n4_anom = line[58..62].trim().parse::<f64>().ok();
        if let (Some(a12), Some(a4)) = (n12_anom, n4_anom) {
            if a12.is_finite() && a4.is_finite() && a12.abs() < 10.0 && a4.abs() < 10.0 {
                latest = Some((a12, a4));
            }
        }
    }
    latest
}

/// Fetches live zero-quota NOAA CPC Weekly Niño 1+2 / Niño 4 SST anomalies (`wksst9120.for`).
async fn fetch_cpc_enso_diversity(client: &Client, cache: &CacheStore) -> Option<(f64, f64)> {
    let key = "cpc_enso_diversity:v2";
    if let Some(cached) = cache.get_fresh::<(f64, f64)>(key) {
        return Some(cached);
    }
    let Ok(resp) = client
        .get("https://www.cpc.ncep.noaa.gov/data/indices/wksst9120.for")
        .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
        .timeout(Duration::from_secs(8))
        .send()
        .await
    else {
        return cache.get_stale::<(f64, f64)>(key);
    };
    let Ok(ok_resp) = resp.error_for_status() else {
        return cache.get_stale::<(f64, f64)>(key);
    };
    let Ok(txt) = ok_resp.text().await else {
        return cache.get_stale::<(f64, f64)>(key);
    };
    let Some((n12, n4)) = parse_cpc_wksst_latest(&txt) else {
        return cache.get_stale::<(f64, f64)>(key);
    };
    let out = ((n12 * 100.0).round() / 100.0, (n4 * 100.0).round() / 100.0);
    cache.set(key, &out, 86_400);
    Some(out)
}

/// UTF-8 char-boundary-safe text truncation to at most `max_bytes` preferring sentence breaks.
fn truncate_utf8_sentence(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut cap = max_bytes.min(s.len());
    while cap > 0 && !s.is_char_boundary(cap) {
        cap -= 1;
    }
    let slice = &s[..cap];
    if let Some(pos) = slice.rfind(". ") {
        if pos >= cap / 3 {
            return slice[..=pos].to_string();
        }
    }
    if let Some(pos) = slice.rfind(' ') {
        return format!("{}…", &slice[..pos]);
    }
    slice.to_string()
}

/// Fetches official zero-quota NOAA CPC Week 3–4 Prognostic Discussion (`week34fcst.txt`, 12h cached).
async fn fetch_cpc_week_3_4_outlook(client: &Client, cache: &CacheStore) -> Option<CpcWeek34Outlook> {
    let key = "cpc_week_3_4_outlook:v2";
    if let Some(cached) = cache.get_fresh::<CpcWeek34Outlook>(key) {
        return Some(cached);
    }
    let Ok(resp) = client
        .get("https://www.cpc.ncep.noaa.gov/products/predictions/WK34/texts/week34fcst.txt")
        .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
        .timeout(Duration::from_secs(10))
        .send()
        .await
    else {
        return cache.get_stale::<CpcWeek34Outlook>(key);
    };
    let Ok(ok_resp) = resp.error_for_status() else {
        return cache.get_stale::<CpcWeek34Outlook>(key);
    };
    let Ok(raw) = ok_resp.text().await else {
        return cache.get_stale::<CpcWeek34Outlook>(key);
    };
    // Decode HTML break/entity variants and decode `&amp;` LAST to avoid double-unescaping
    let cleaned = raw
        .replace("<br/>", "\n")
        .replace("<br />", "\n")
        .replace("<BR/>", "\n")
        .replace("<BR />", "\n")
        .replace("<br>", "\n")
        .replace("<BR>", "\n")
        .replace("<p>", "\n")
        .replace("</p>", "\n")
        .replace("&nbsp;", " ")
        .replace("&ndash;", "–")
        .replace("&mdash;", "—")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&");
    let mut issued_label = String::new();
    let mut valid_label = "Weeks 3–4".to_string();
    let mut body_paras: Vec<String> = Vec::new();
    for line in cleaned.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('<') {
            continue;
        }
        let lc = t.to_ascii_lowercase();
        if issued_label.is_empty() && (lc.contains("est ") || lc.contains("edt ") || lc.contains("pm ") || lc.contains("am ")) && t.len() < 48 {
            issued_label = t.to_string();
            continue;
        }
        if valid_label == "Weeks 3–4" && lc.contains("valid ") && t.len() < 90 {
            if let Some(pos) = lc.find("valid ") {
                valid_label = t[pos..].trim().to_string();
            }
            continue;
        }
        if t.len() >= 80 && !lc.starts_with("prognostic discussion") && !lc.starts_with("nws climate prediction") {
            body_paras.push(t.to_string());
        }
    }
    if body_paras.is_empty() {
        return cache.get_stale::<CpcWeek34Outlook>(key);
    }
    // Prefer a CONUS/regional temperature/precipitation outlook paragraph alongside a concise global overview
    let regional = body_paras.iter().skip(1).find(|p| {
        let l = p.to_ascii_lowercase();
        l.contains("temperature outlook")
            || l.contains("precipitation outlook")
            || l.contains("southern")
            || l.contains("plains")
            || l.contains("mississippi")
            || l.contains("gulf")
    });
    let summary = if let Some(reg) = regional {
        let lead = truncate_utf8_sentence(&body_paras[0], 290);
        let tail = truncate_utf8_sentence(reg, 330);
        format!("{} {}", lead, tail)
    } else {
        truncate_utf8_sentence(&body_paras[0], 620)
    };
    let out = CpcWeek34Outlook {
        valid_label,
        issued_label: if issued_label.is_empty() {
            "Latest Official NOAA CPC Release".into()
        } else {
            issued_label
        },
        summary,
        source_url: "https://www.cpc.ncep.noaa.gov/products/predictions/WK34/".into(),
    };
    cache.set(key, &out, 43_200);
    Some(out)
}

/// Classifies the dominant Days 8–14 **North American Weather Regime (`NAWR`)** (Lee et al. 2019:
/// `Alaskan Ridge`, `Arctic High`, `Arctic Low`, `Pacific Trough`, plus explicit `Central/Eastern Trough`,
/// `Continental Ridge`, and `Transitional / Neutral`) directly from the 7-day Days 8–14 500 hPa map!
fn classify_north_american_weather_regime(maps: &[LongRangeMapSnapshot], month: u32) -> Option<TeleconnectionIndex> {
    let target_map = maps
        .iter()
        .find(|m| m.id == "days_8_14")
        .or_else(|| maps.last())?;
    if target_map.points.is_empty() {
        return None;
    }
    let mean_anom = |lat_lo: f64, lat_hi: f64, lon_lo: f64, lon_hi: f64| -> Option<f64> {
        let mut s = 0.0_f64;
        let mut n = 0usize;
        for pt in &target_map.points {
            if pt.lat >= lat_lo && pt.lat <= lat_hi && pt.lon >= lon_lo && pt.lon <= lon_hi {
                s += pt.z500_anom_dam;
                n += 1;
            }
        }
        (n > 0).then_some(s / n as f64)
    };
    let nw_ridge = mean_anom(39.0, 50.0, -118.0, -100.0).unwrap_or(0.0);
    let central_north = mean_anom(38.0, 50.0, -100.0, -84.0).unwrap_or(0.0);
    let se_gulf = mean_anom(25.0, 36.0, -96.0, -80.0).unwrap_or(0.0);
    let cool_season = matches!(month, 10 | 11 | 12 | 1 | 2 | 3 | 4);

    let (regime, score, impact) = if nw_ridge >= 4.0 && central_north <= -2.0 {
        (
            "Alaskan Ridge",
            nw_ridge - central_north,
            if cool_season {
                "Western/Alaskan ridging paired with a downstream Central/Eastern U.S. trough — the classic Arctic cold-air corridor into Arkansas with heightened wintry/freeze risk."
            } else {
                "Northwest ridging and Central U.S. troughing keep Arkansas cooler than normal with periodic northwest-flow storm tracks."
            },
        )
    } else if nw_ridge <= -3.5 && se_gulf >= 2.0 {
        (
            "Pacific Trough",
            se_gulf - nw_ridge,
            if cool_season {
                "Western U.S. troughing with downstream Southeast ridging pulls warm Gulf moisture northward — favoring milder temperatures and active rain/storm corridors across Arkansas."
            } else {
                "Western troughing and Southeast ridging favor warm, humid southerly flow across Arkansas with periodic Plains storm systems."
            },
        )
    } else if central_north <= -3.5 && se_gulf <= -2.0 {
        (
            "Central/Eastern Trough",
            -(central_north + se_gulf) * 0.5,
            if cool_season {
                "Broad upper-level troughing anchored directly across the Central and Southern U.S. favors below-normal temperatures, brisk cold fronts, and periodic rain/wintry chances in Arkansas."
            } else {
                "Deep Central/Southern U.S. troughing suppresses excessive heat and keeps Arkansas cooler than normal with passing rain/storm waves."
            },
        )
    } else if central_north >= 3.5 && se_gulf >= 2.5 {
        (
            "Continental Ridge",
            (central_north + se_gulf) * 0.5,
            if cool_season {
                "Broad continental high-pressure ridging over the Central and Southern U.S. promotes warmer-than-normal and mostly drier stretches across Arkansas."
            } else {
                "Strong continental heat-dome ridging across the Central and Southern U.S. promotes hotter, drier weather across Arkansas."
            },
        )
    } else if central_north >= 4.0 && se_gulf <= 1.5 {
        (
            "Arctic High",
            central_north,
            if cool_season {
                "High-latitude blocking over the Northern Plains/Canada suppresses the jet stream southward — watch for slow-moving frontal boundaries and cold surface high pressure sliding into Arkansas."
            } else {
                "Northern-tier ridging and lighter steering winds favor slower-moving systems and warmer, drier stretches across Arkansas."
            },
        )
    } else if central_north <= -2.0 && se_gulf >= 1.0 {
        (
            "Arctic Low",
            (se_gulf - central_north) * 0.5,
            if cool_season {
                "Lower heights locked over the northern tier with mild heights over the Southeast keep the deepest polar air north of Arkansas, favoring seasonable-to-mild swings."
            } else {
                "Progressive northern-tier flow with warm Southeast heights keeps Arkansas warm and near-to-above normal."
            },
        )
    } else {
        (
            "Transitional / Neutral",
            central_north.abs().max(se_gulf.abs()),
            "No single locked North American blocking regime dominates Days 8–14 — progressive synoptic waves drive alternating mild and cool swings across Arkansas.",
        )
    };

    Some(TeleconnectionIndex {
        id: "NAWR".into(),
        name: "North American Weather Regime (500 hPa)".into(),
        current_value: (central_north * 10.0).round() / 10.0,
        day_8_14_mean: (score * 10.0).round() / 10.0,
        phase: regime.to_string(),
        arkansas_impact: format!(
            "{} (Days 8–14 500 hPa anomaly gradient: West {:+.1} dam, Central {:+.1} dam, SE {:+.1} dam.)",
            impact, nw_ridge, central_north, se_gulf
        ),
    })
}

/// Three-layer Stratospheric Polar Vortex SSW & Planetary Wave Reflection tracker
/// (Baldwin & Thompson 2009; Karpechko et al. 2017; Kretschmer et al. 2018; Matthias & Kretschmer 2020):
/// - **Primary (Zero Open-Meteo Quota!)**: Direct AWS S3 NOAA GFS 0.25° (`gfs_s3_synoptic_worker.py`),
///   computing true 360° 10 hPa 60°N zonal-mean wind `U10`, 60–90°N polar cap temperature `T10`, AND
///   100 hPa 45–75°N eddy meridional heat flux `v'T'` over Hemisphere, Siberia, and North America to detect
///   **Stratospheric Planetary Wave Reflection** (Arctic cold-outbreak trigger even without full SSW reversal!).
/// - **Fallback**: Open-Meteo 22-point GFS 10/100/150 hPa coupling only if AWS S3 snapshot is unavailable.
async fn fetch_stratospheric_vortex_coupling(
    client: &Client,
    cache: &CacheStore,
    data_dir: &str,
    today: NaiveDate,
) -> Option<TeleconnectionIndex> {
    let cache_key = "strat_polar_vortex_gfs:v3";
    if let Some(cached) = cache.get_fresh::<TeleconnectionIndex>(cache_key) {
        return Some(cached);
    }

    let is_summer_strat = (105..=273).contains(&today.ordinal());

    // 1. PRIMARY: Zero-quota AWS S3 GFS 0.25° global 10 hPa + 100 hPa wave-flux diagnostics
    let s3_syn = match crate::services::s3_nwp::fetch_gfs_s3_synoptic_snapshot(cache, data_dir).await {
        Ok(s) => Some(s),
        Err(_) => crate::services::s3_nwp::get_cached_gfs_s3_synoptic(cache),
    };
    if let Some(snap) = s3_syn {
        if let Some(u10_now) = snap.spv_series.iter().find_map(|p| p.u10_60n_ms.filter(|u| u.is_finite())) {
            let mut u10_min = u10_now;
            let mut ssw_onset_day: Option<u16> = if u10_now <= 0.0 { Some(0) } else { None };
            let mut max_sib_vt = f64::NEG_INFINITY;
            let mut min_na_vt = f64::INFINITY;
            let mut mean_hem_vt = 0.0_f64;
            let mut hem_n = 0usize;

            for pt in &snap.spv_series {
                if let Some(u) = pt.u10_60n_ms.filter(|v| v.is_finite()) {
                    if u < u10_min {
                        u10_min = u;
                    }
                    if u <= 0.0 && ssw_onset_day.is_none() {
                        ssw_onset_day = Some(if u10_now <= 0.0 { 0 } else { (pt.fh / 24).max(1) });
                    }
                }
                if let Some(vs) = pt.vt100_sib_kms.filter(|v| v.is_finite()) {
                    if vs > max_sib_vt {
                        max_sib_vt = vs;
                    }
                }
                if let Some(vn) = pt.vt100_na_kms.filter(|v| v.is_finite()) {
                    if vn < min_na_vt {
                        min_na_vt = vn;
                    }
                }
                if let Some(vh) = pt.vt100_hem_kms.filter(|v| v.is_finite()) {
                    mean_hem_vt += vh;
                    hem_n += 1;
                }
            }
            if hem_n > 0 {
                mean_hem_vt /= hem_n as f64;
            }
            // Require physically coupled Planetary Wave Reflection: Siberian upward wave pulse (>= +10 K*m/s)
            // co-temporal with OR leading North American downward reflection (<= -6 K*m/s) by 0..72 hours!
            let wave_reflection = !is_summer_strat
                && snap.spv_series.iter().any(|p_sib| {
                    let Some(vs) = p_sib.vt100_sib_kms.filter(|v| v.is_finite() && *v >= 10.0) else {
                        return false;
                    };
                    let _ = vs;
                    snap.spv_series.iter().any(|p_na| {
                        p_na.fh >= p_sib.fh
                            && p_na.fh - p_sib.fh <= 96
                            && p_na
                                .vt100_na_kms
                                .filter(|v| v.is_finite() && *v <= -6.0)
                                .is_some()
                    })
                });
            let vt_note = if max_sib_vt.is_finite() && min_na_vt.is_finite() {
                format!(
                    " 100 hPa wave heat flux v'T': Hem {:+.1}, Siberia peak {:+.1}, N. America min {:+.1} K·m/s.",
                    mean_hem_vt, max_sib_vt, min_na_vt
                )
            } else {
                String::new()
            };

            let (phase, impact) = if is_summer_strat {
                (
                    "Summer Regime".to_string(),
                    format!(
                        "Warm-season stratospheric easterlies (60°N U10 {:+.1} m/s via direct AWS S3 GFS) are normal Apr–Sep and do not drive Arctic cold outbreaks into Arkansas.",
                        u10_now
                    ),
                )
            } else if u10_now <= 0.0 || u10_min <= 0.0 {
                let onset_txt = ssw_onset_day
                    .map(|d| if d == 0 { "ongoing now".into() } else { format!("projected near Day {}", d) })
                    .unwrap_or_else(|| "projected".into());
                (
                    if u10_now <= 0.0 { "SSW Active" } else { "SSW Watch" }.to_string(),
                    format!(
                        "Major 10 hPa Polar Vortex wind reversal {} (60°N U10 {:+.1} → {:+.1} m/s via direct AWS S3 GFS).{} Elevated risk of downstream Arctic cold surges reaching Arkansas over the next 2–4 weeks.",
                        onset_txt, u10_now, u10_min, vt_note
                    ),
                )
            } else if wave_reflection {
                (
                    "Wave Reflection".to_string(),
                    format!(
                        "Stratospheric Planetary Wave Reflection active (upward Siberian wave pulse {:+.1} K·m/s reflecting downward over North America at {:+.1} K·m/s; 60°N U10 {:+.1} → {:+.1} m/s) — stretched-vortex pattern that frequently triggers sharp Arctic cold plunges into the Plains and Arkansas within 7–14 days!",
                        max_sib_vt, min_na_vt, u10_now, u10_min
                    ),
                )
            } else if u10_min < 15.0 {
                (
                    "Weakened".to_string(),
                    format!(
                        "Disturbed/weakened Stratospheric Polar Vortex (60°N U10 {:+.1} → {:+.1} m/s via direct AWS S3 GFS).{} Monitor for downstream cold-air coupling into the Mid-South.",
                        u10_now, u10_min, vt_note
                    ),
                )
            } else {
                (
                    "Strong".to_string(),
                    format!(
                        "Strong, intact Stratospheric Polar Vortex (60°N U10 {:+.1} m/s, 10d min {:+.1} m/s via direct AWS S3 GFS).{} No SSW or stretched-vortex Arctic disruption signaled for Arkansas.",
                        u10_now, u10_min, vt_note
                    ),
                )
            };

            let idx = TeleconnectionIndex {
                id: "SPV".into(),
                name: "Stratospheric Polar Vortex (10/100 hPa S3)".into(),
                current_value: (u10_now * 10.0).round() / 10.0,
                day_8_14_mean: (u10_min * 10.0).round() / 10.0,
                phase,
                arkansas_impact: impact,
            };
            cache.set(cache_key, &idx, 21_600);
            return Some(idx);
        }
    }

    // 2. FALLBACK ONLY: Open-Meteo 22-point 10/100/150 hPa coupling if AWS S3 snapshot is unavailable
    if rate_limit::check_or_err("open_meteo").is_err() {
        return cache.get_stale::<TeleconnectionIndex>(cache_key);
    }

    // 22 points: 8 @ 60°N (U10 zonal wind), 8 @ 65°N + 4 @ 75°N + 2 @ 85°N (0° & 180° for symmetric polar cap PCH!)
    let url = "https://api.open-meteo.com/v1/gfs?latitude=60,60,60,60,60,60,60,60,65,65,65,65,65,65,65,65,75,75,75,75,85,85&longitude=0,45,90,135,180,-135,-90,-45,0,45,90,135,180,-135,-90,-45,0,90,180,-90,0,180&hourly=wind_speed_10hPa,wind_direction_10hPa,geopotential_height_100hPa,geopotential_height_150hPa&wind_speed_unit=ms&forecast_days=10&timezone=UTC";
    let resp = match client
        .get(url)
        .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
        .timeout(Duration::from_secs(12))
        .send()
        .await
    {
        Ok(r) => match rate_limit::check_response("open_meteo", r, 600, 43_200) {
            Ok(ok_r) => ok_r,
            Err(_) => return cache.get_stale::<TeleconnectionIndex>(cache_key),
        },
        Err(_) => return cache.get_stale::<TeleconnectionIndex>(cache_key),
    };
    let arr = match resp.error_for_status() {
        Ok(valid) => match valid.json::<Value>().await {
            Ok(v) => v,
            Err(_) => return cache.get_stale::<TeleconnectionIndex>(cache_key),
        },
        Err(_) => return cache.get_stale::<TeleconnectionIndex>(cache_key),
    };
    let Some(pts) = arr.as_array().filter(|p| p.len() >= 22) else {
        return cache.get_stale::<TeleconnectionIndex>(cache_key);
    };

    let u10_at_hr = |hr: usize| -> Option<f64> {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for pt in &pts[0..8] {
            let (Some(spd), Some(dir)) = (
                pt.pointer(&format!("/hourly/wind_speed_10hPa/{}", hr)).and_then(|v| v.as_f64()),
                pt.pointer(&format!("/hourly/wind_direction_10hPa/{}", hr)).and_then(|v| v.as_f64()),
            ) else {
                continue;
            };
            if spd.is_finite() && dir.is_finite() {
                sum += -spd * dir.to_radians().sin();
                cnt += 1;
            }
        }
        (cnt >= 6).then_some(sum / cnt as f64)
    };

    let pch_level_at_hr = |hr: usize, var_name: &str, lo_m: f64, hi_m: f64| -> Option<f64> {
        let ring_mean = |slice: &[Value]| -> Option<f64> {
            let mut s = 0.0_f64;
            let mut n = 0usize;
            for pt in slice {
                if let Some(z) = pt.pointer(&format!("/hourly/{}/{}", var_name, hr)).and_then(|v| v.as_f64()) {
                    if z.is_finite() && z > lo_m && z < hi_m {
                        s += z;
                        n += 1;
                    }
                }
            }
            (n > 0).then_some(s / n as f64)
        };
        let r65 = ring_mean(&pts[8..16])?;
        let r75 = ring_mean(&pts[16..20])?;
        let r85 = ring_mean(&pts[20..22]).unwrap_or(r75);
        let w65 = 65.0_f64.to_radians().cos() * 0.5;
        let w75 = 75.0_f64.to_radians().cos();
        let w85 = 85.0_f64.to_radians().cos();
        Some((r65 * w65 + r75 * w75 + r85 * w85) / (w65 + w75 + w85))
    };

    let now_utc_hr = (chrono::Timelike::hour(&Utc::now()) as usize).min(23);
    let Some(u10_now) = u10_at_hr(now_utc_hr).or_else(|| u10_at_hr(0)) else {
        return cache.get_stale::<TeleconnectionIndex>(cache_key);
    };
    let mut u10_min_fcst = u10_now;
    let mut ssw_onset_day: Option<usize> = if u10_now <= 0.0 { Some(0) } else { None };
    let mut peak_sig100 = f64::NEG_INFINITY;
    let mut peak_sig150 = f64::NEG_INFINITY;
    let mut cur_run_100 = 0usize;
    let mut max_run_100 = 0usize;
    let mut cur_run_150 = 0usize;
    let mut max_run_150 = 0usize;

    for day_off in 0..=9usize {
        // Daily mean across 4 synoptic times (00Z, 06Z, 12Z, 18Z) matching WMO Charlton & Polvani (2007)
        // daily-mean SSW criteria (for day_off == 0, ignore already-elapsed past synoptic hours!)
        let mut u_vals = Vec::with_capacity(4);
        let mut z100_vals = Vec::with_capacity(4);
        let mut z150_vals = Vec::with_capacity(4);
        for &syn in &[0usize, 6, 12, 18] {
            let hr = day_off * 24 + syn;
            if day_off > 0 || syn >= now_utc_hr {
                if let Some(u) = u10_at_hr(hr) {
                    u_vals.push(u);
                }
            }
            if let Some(z) = pch_level_at_hr(hr, "geopotential_height_100hPa", 12_000.0, 19_000.0) {
                z100_vals.push(z);
            }
            if let Some(z) = pch_level_at_hr(hr, "geopotential_height_150hPa", 10_000.0, 16_000.0) {
                z150_vals.push(z);
            }
        }
        if day_off == 0 && u_vals.is_empty() {
            u_vals.push(u10_now);
        }
        if !u_vals.is_empty() {
            let u_mean = u_vals.iter().sum::<f64>() / u_vals.len() as f64;
            if u_mean < u10_min_fcst {
                u10_min_fcst = u_mean;
            }
            if u_mean <= 0.0 && ssw_onset_day.is_none() {
                ssw_onset_day = Some(day_off);
            }
        }
        let d_valid = today + ChronoDuration::days(day_off as i64);
        let (m100, s100, m150, s150) = pch_climo_for_doy(d_valid.ordinal());
        if !z100_vals.is_empty() {
            let z100 = z100_vals.iter().sum::<f64>() / z100_vals.len() as f64;
            let sig = (z100 - m100) / s100;
            if sig > peak_sig100 {
                peak_sig100 = sig;
            }
            if sig >= 1.5 {
                cur_run_100 += 1;
                max_run_100 = max_run_100.max(cur_run_100);
            } else {
                cur_run_100 = 0;
            }
        }
        if !z150_vals.is_empty() {
            let z150 = z150_vals.iter().sum::<f64>() / z150_vals.len() as f64;
            let sig = (z150 - m150) / s150;
            if sig > peak_sig150 {
                peak_sig150 = sig;
            }
            if sig >= 1.2 {
                cur_run_150 += 1;
                max_run_150 = max_run_150.max(cur_run_150);
            } else {
                cur_run_150 = 0;
            }
        }
    }
    if !peak_sig100.is_finite() {
        peak_sig100 = 0.0;
    }
    if !peak_sig150.is_finite() {
        peak_sig150 = 0.0;
    }

    let is_summer_strat = (105..=273).contains(&today.ordinal());
    let sustained_coupled = max_run_100 >= 5 && (max_run_150 >= 3 || peak_sig150 >= 1.5);
    let developing_coupled = peak_sig100 >= 1.5 && (max_run_100 >= 2 || peak_sig150 >= 1.2);
    let late_window_onset = u10_now > 0.0 && ssw_onset_day.map(|d| d >= 6).unwrap_or(false);

    let (phase, impact) = if is_summer_strat {
        (
            "Summer Regime".to_string(),
            format!(
                "Warm-season stratospheric easterlies (U10 {:+.1} m/s) are normal Apr–Sep and do not drive Arctic cold outbreaks into Arkansas.",
                u10_now
            ),
        )
    } else if u10_now <= 0.0 || u10_min_fcst <= 0.0 {
        if sustained_coupled {
            (
                "SSW Coupled".to_string(),
                format!(
                    "Major 10 hPa vortex reversal (U10 {:+.1} → {:+.1} m/s) WITH sustained 100/150 hPa downward coupling (peak {:+.1}σ / {:+.1}σ vs. ERA5 1991–2020, {} consecutive days >=+1.5σ) — elevated odds of Arctic cold surges reaching Arkansas in 2–4 weeks.",
                    u10_now, u10_min_fcst, peak_sig100, peak_sig150, max_run_100
                ),
            )
        } else if developing_coupled {
            (
                "Coupling Watch".to_string(),
                format!(
                    "Major 10 hPa reversal (U10 {:+.1} → {:+.1} m/s) with initial 100/150 hPa warming (peak {:+.1}σ / {:+.1}σ, {}d >=+1.5σ; 5-day sustained coupling not yet locked in) — watch closely for late-month Arkansas cold risk.",
                    u10_now, u10_min_fcst, peak_sig100, peak_sig150, max_run_100
                ),
            )
        } else if late_window_onset {
            (
                "SSW Watch (Late-Window)".to_string(),
                format!(
                    "Projected late-window 10 hPa vortex reversal near Day {} (U10 {:+.1} → {:+.1} m/s) — too early in the 10-day forecast to evaluate 100/150 hPa downward coupling (currently {:+.1}σ / {:+.1}σ); monitor next 5–7 days closely.",
                    ssw_onset_day.unwrap_or(7), u10_now, u10_min_fcst, peak_sig100, peak_sig150
                ),
            )
        } else {
            (
                "SSW Uncoupled".to_string(),
                format!(
                    "Upper 10 hPa reversal detected (U10 {:+.1} → {:+.1} m/s), but 100/150 hPa tropopause coupling is NOT confirmed (peak {:+.1}σ / {:+.1}σ vs. ERA5 1991–2020) — ~43% of SSWs fail to propagate downward to Arkansas.",
                    u10_now, u10_min_fcst, peak_sig100, peak_sig150
                ),
            )
        }
    } else if u10_min_fcst < 15.0 {
        (
            "Weakened".to_string(),
            format!(
                "Disturbed/weakened stratospheric polar vortex (60°N U10 {:+.1} → {:+.1} m/s; 100/150 hPa PCH {:+.1}σ / {:+.1}σ vs. ERA5 normal) — monitor for potential late-month downward coupling.",
                u10_now, u10_min_fcst, peak_sig100, peak_sig150
            ),
        )
    } else {
        (
            "Strong".to_string(),
            format!(
                "Strong, intact stratospheric polar vortex (60°N U10 {:+.1} m/s, 10d min {:+.1} m/s; 100/150 hPa PCH {:+.1}σ / {:+.1}σ vs. ERA5 1991–2020) — no SSW-driven Arctic disruption signaled for Arkansas.",
                u10_now, u10_min_fcst, peak_sig100, peak_sig150
            ),
        )
    };

    let idx = TeleconnectionIndex {
        id: "SPV".into(),
        name: "Stratospheric Polar Vortex (10/100/150 hPa)".into(),
        current_value: (u10_now * 10.0).round() / 10.0,
        day_8_14_mean: (u10_min_fcst * 10.0).round() / 10.0,
        phase,
        arkansas_impact: impact,
    };
    cache.set(cache_key, &idx, 43_200);
    Some(idx)
}

/// Fetches live official NOAA CPC GEFS 14-day AO/NAO/PNA + U.S. Public-Domain NOAA PSL ROMI MJO
/// (modulated by live 50 hPa QBO) + NCEI ERSSTv5 PDO + zero-quota AWS S3 GFS 10/100 hPa Stratospheric Polar Vortex.
async fn fetch_cpc_teleconnections(
    client: &Client,
    cache: &CacheStore,
    data_dir: &str,
) -> Vec<TeleconnectionIndex> {
    let cache_key = "cpc_teleconnections_gefs:v5";
    if let Some(cached) = cache.get_fresh::<Vec<TeleconnectionIndex>>(cache_key) {
        return cached;
    }

    let specs = [
        ("AO", "Arctic Oscillation (AO · 1000 hPa)", "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.ao.gefs.z1000.120days.csv"),
        ("NAO", "North Atlantic Oscillation (NAO)", "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.nao.gefs.z500.120days.csv"),
        ("PNA", "Pacific–North American (PNA)", "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.pna.gefs.z500.120days.csv"),
    ];

    let today = Utc::now().date_naive();
    let cpc_fut = async {
        let futs = specs.iter().map(|&(id, name, url)| async move {
            let resp = client
                .get(url)
                .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
                .timeout(Duration::from_secs(10))
                .send()
                .await
                .ok()?;
            let csv = resp.error_for_status().ok()?.text().await.ok()?;
            parse_cpc_gefs_teleconnection_csv(id, name, &csv)
        });
        futures_util_join3(futs).await
    };
    let romi_raw_fut = async {
        let resp = client
            .get("https://psl.noaa.gov/mjo/mjoindex/romi.cpcolr.1x.txt")
            .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .ok()?;
        resp.error_for_status().ok()?.text().await.ok()
    };
    let qbo_fut = fetch_noaa_psl_qbo(client, cache);
    let pdo_fut = fetch_ncei_pdo(client, cache);
    let spv_fut = fetch_stratospheric_vortex_coupling(client, cache, data_dir, today);

    let (cpc_res, romi_txt, qbo_res, pdo_res, spv_res) =
        tokio::join!(cpc_fut, romi_raw_fut, qbo_fut, pdo_fut, spv_fut);
    let mut out: Vec<TeleconnectionIndex> = cpc_res.into_iter().flatten().collect();
    let qbo_val = qbo_res.as_ref().map(|(v, _)| *v);
    if let Some(mjo) = romi_txt
        .as_deref()
        .and_then(|rt| parse_psl_romi_mjo(rt, today.month(), qbo_val))
    {
        out.push(mjo);
    }
    if let Some(spv) = spv_res {
        out.push(spv);
    }
    if let Some((_, qbo_idx)) = qbo_res {
        out.push(qbo_idx);
    }
    if let Some((_, _, pdo_idx)) = pdo_res {
        out.push(pdo_idx);
    }
    let live_count = out.len();
    if out.len() < 7 {
        if let Some(prev) = cache.get_stale::<Vec<TeleconnectionIndex>>(cache_key) {
            for item in prev {
                if !out.iter().any(|x| x.id == item.id) {
                    out.push(item);
                }
            }
        }
    }

    if !out.is_empty() {
        let ttl = if live_count >= 6 { 21_600 } else { 600 };
        cache.set(cache_key, &out, ttl);
        out
    } else {
        cache.get_stale::<Vec<TeleconnectionIndex>>(cache_key).unwrap_or_default()
    }
}

async fn futures_util_join3<F, T>(mut iter: impl Iterator<Item = F>) -> [Option<T>; 3]
where
    F: std::future::Future<Output = Option<T>>,
{
    let f0 = iter.next();
    let f1 = iter.next();
    let f2 = iter.next();
    let (r0, r1, r2) = tokio::join!(
        async { match f0 { Some(f) => f.await, None => None } },
        async { match f1 { Some(f) => f.await, None => None } },
        async { match f2 { Some(f) => f.await, None => None } },
    );
    [r0, r1, r2]
}

/// Detects major Upper-Level Low ('L') and Upper-Level Ridge ('H') centers on the regional grid,
/// preferring interior points (`28..=44°N, -106..=-82°W`) so markers are not pinned to off-viewport edges!
fn detect_synoptic_markers(points: &[LongRangeGridPoint]) -> Vec<SynopticFeatureMarker> {
    let mut markers = Vec::new();
    if points.is_empty() {
        return markers;
    }
    let interior: Vec<&LongRangeGridPoint> = points
        .iter()
        .filter(|p| (28.0..=44.0).contains(&p.lat) && (-106.0..=-82.0).contains(&p.lon))
        .collect();
    let pool: Vec<&LongRangeGridPoint> = if !interior.is_empty() {
        interior
    } else {
        points.iter().collect()
    };

    if let Some(&min_pt) = pool
        .iter()
        .min_by(|a, b| a.z500_anom_dam.partial_cmp(&b.z500_anom_dam).unwrap_or(std::cmp::Ordering::Equal))
    {
        if min_pt.z500_anom_dam <= -2.5 {
            markers.push(SynopticFeatureMarker {
                kind: "L".into(),
                label: "Upper-Level Low / Trough".into(),
                lat: min_pt.lat,
                lon: min_pt.lon,
                value_dam: (min_pt.z500_dam * 10.0).round() / 10.0,
            });
        }
    }

    if let Some(&max_pt) = pool
        .iter()
        .max_by(|a, b| a.z500_anom_dam.partial_cmp(&b.z500_anom_dam).unwrap_or(std::cmp::Ordering::Equal))
    {
        if max_pt.z500_anom_dam >= 2.5 {
            markers.push(SynopticFeatureMarker {
                kind: "H".into(),
                label: "Upper-Level Ridge".into(),
                lat: max_pt.lat,
                lon: max_pt.lon,
                value_dam: (max_pt.z500_dam * 10.0).round() / 10.0,
            });
        }
    }

    markers
}

async fn fetch_synoptic_model_grid(
    client: &Client,
    cache: &CacheStore,
    cache_key: &str,
    prev_cache_key: &str,
    url: &str,
    tag: &str,
) -> Option<(Value, bool)> {
    if let Some(cached) = cache.get_fresh::<Value>(cache_key) {
        return Some((cached, false));
    }
    let stale_fallback = || {
        cache
            .get_stale::<Value>(cache_key)
            .or_else(|| cache.get_stale::<Value>(prev_cache_key))
            .map(|v| (v, false))
    };
    if rate_limit::check_or_err("open_meteo").is_err() {
        return stale_fallback();
    }
    match client.get(url).timeout(Duration::from_secs(8)).send().await {
        Ok(resp) => match rate_limit::check_response("open_meteo", resp, 600, 43_200) {
            Ok(ok_resp) => match ok_resp.error_for_status() {
                Ok(valid) => match valid.json::<Value>().await {
                    Ok(val) => {
                        cache.set(cache_key, &val, 21_600);
                        Some((val, true))
                    }
                    Err(e) => {
                        warn!("Long-range {} synoptic JSON parse failed: {}", tag, e);
                        stale_fallback()
                    }
                },
                Err(e) => {
                    warn!("Long-range {} synoptic HTTP error: {}", tag, e);
                    stale_fallback()
                }
            },
            Err(_) => stale_fallback(),
        },
        Err(e) => {
            warn!("Long-range {} synoptic network error: {}", tag, e);
            stale_fallback()
        }
    }
}

fn extract_synoptic_cell_sample(
    cell: &Value,
    lat: f64,
    lon: f64,
    day_off: u8,
    target_date: &str,
    target_noon_iso: &str,
    parsed_date: NaiveDate,
) -> Option<(f64, f64, f64, f64, f64, f64)> {
    let hourly = cell.get("hourly")?;
    let times = hourly.get("time").and_then(|v| v.as_array());
    // When `time` array is present, require an exact date match (never silently sample a wrong day!).
    // Only fall back to Day-5-anchored index if `time` is absent.
    let hr_idx = if let Some(ts) = times {
        ts.iter()
            .position(|t| t.as_str() == Some(target_noon_iso))
            .or_else(|| ts.iter().position(|t| t.as_str().map(|s| s.starts_with(target_date)).unwrap_or(false)))?
    } else {
        let arr_len = hourly
            .get("geopotential_height_500hPa")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if arr_len == 0 {
            return None;
        }
        ((day_off.saturating_sub(5) as usize) * 24 + 12).min(arr_len - 1)
    };

    let get_f = |field: &str, i: usize| -> Option<f64> {
        hourly
            .get(field)?
            .as_array()?
            .get(i)?
            .as_f64()
            .filter(|v| v.is_finite())
    };

    let z500_raw = get_f("geopotential_height_500hPa", hr_idx)?;
    let z500_m = if z500_raw > 9000.0 {
        z500_raw * 0.3048
    } else {
        z500_raw
    };
    let z500_dam = z500_m / 10.0;

    let spd_kt = get_f("wind_speed_500hPa", hr_idx).unwrap_or(35.0);
    let dir_deg = get_f("wind_direction_500hPa", hr_idx).unwrap_or(270.0);
    let rad = (dir_deg + 180.0).to_radians();
    let u_kt = spd_kt * rad.sin();
    let v_kt = spd_kt * rad.cos();

    let t850_f = get_f("temperature_850hPa", hr_idx).unwrap_or(36.0);
    let t850_c = (t850_f - 32.0) * 5.0 / 9.0;

    let start_h = hr_idx.saturating_sub(12);
    let end_h = hr_idx + 12;
    let mut precip_24h = 0.0;
    let mut t2m_max = f64::NEG_INFINITY;
    for hi in start_h..end_h {
        if let Some(p) = get_f("precipitation", hi) {
            precip_24h += p.max(0.0);
        }
        if let Some(t) = get_f("temperature_2m", hi) {
            if t > t2m_max {
                t2m_max = t;
            }
        }
    }
    let norm_hi = synoptic_normal_high_f(lat, parsed_date);
    // Adjust reference climatology for High Plains / Rockies terrain west of -101°W so
    // mountain elevation does not paint a permanent false -20°F cold anomaly on the steering map.
    let terrain_norm_shift: f64 = if lon < -101.0 {
        ((-101.0 - lon) * 2.6).min(18.0)
    } else {
        0.0
    };
    let temp_anom_f = if t2m_max.is_finite() {
        t2m_max - (norm_hi - terrain_norm_shift)
    } else {
        0.0
    };

    Some((z500_dam, u_kt, v_kt, t850_c, temp_anom_f, precip_24h))
}

/// Fetches the regional 7×9 Rockies→Southeast 500mb/850mb/surface synoptic grid blended across
/// ECMWF IFS 0.25° (40%) + ECMWF AIFS 0.25° (30%) + NOAA GFS 0.25° (30%), cached 6h globally.
async fn fetch_regional_synoptic_maps(
    client: &Client,
    cache: &CacheStore,
    data_dir: &str,
    key_day_offset: u8,
    days: &[LongRangeDayOutlook],
) -> (Vec<LongRangeMapSnapshot>, String) {
    let mut lats = Vec::with_capacity(GRID_LATS.len() * GRID_LONS.len());
    let mut lons = Vec::with_capacity(GRID_LATS.len() * GRID_LONS.len());
    for &lat in &GRID_LATS {
        for &lon in &GRID_LONS {
            lats.push(format!("{:.1}", lat));
            lons.push(format!("{:.1}", lon));
        }
    }
    let lat_q = lats.join(",");
    let lon_q = lons.join(",");
    let now_utc = Utc::now();
    let ct_today = (now_utc + ChronoDuration::hours(solar::us_central_offset_hours_utc(now_utc) as i64)).date_naive();
    let win_start = (ct_today + ChronoDuration::days(5)).format("%Y-%m-%d").to_string();
    let win_end = (ct_today + ChronoDuration::days(14)).format("%Y-%m-%d").to_string();
    // Request only Days 5–14 via start_date/end_date (cuts Open-Meteo synoptic payload by ~40%!)
    let common_q = format!(
        "hourly=geopotential_height_500hPa,wind_speed_500hPa,wind_direction_500hPa,temperature_850hPa,temperature_2m,precipitation&wind_speed_unit=kn&temperature_unit=fahrenheit&precipitation_unit=inch&start_date={}&end_date={}&timezone=UTC",
        win_start, win_end
    );

    let ifs_url = format!(
        "https://api.open-meteo.com/v1/ecmwf?latitude={}&longitude={}&{}&models=ecmwf_ifs025",
        lat_q, lon_q, common_q
    );
    let aifs_url = format!(
        "https://api.open-meteo.com/v1/ecmwf?latitude={}&longitude={}&{}&models=ecmwf_aifs025_single",
        lat_q, lon_q, common_q
    );
    let gfs_url = format!(
        "https://api.open-meteo.com/v1/gfs?latitude={}&longitude={}&{}",
        lat_q, lon_q, common_q
    );

    let prev_win_start = (ct_today + ChronoDuration::days(4)).format("%Y-%m-%d").to_string();
    let ifs_key = format!("lr_synoptic_grid_ifs:v3:{}", win_start);
    let aifs_key = format!("lr_synoptic_grid_aifs:v3:{}", win_start);
    let gfs_key = format!("lr_synoptic_grid_gfs:v5:{}", win_start);
    let prev_ifs_key = format!("lr_synoptic_grid_ifs:v3:{}", prev_win_start);
    let prev_aifs_key = format!("lr_synoptic_grid_aifs:v3:{}", prev_win_start);
    let prev_gfs_key = format!("lr_synoptic_grid_gfs:v5:{}", prev_win_start);
    // Fetch IFS, AIFS (150ms stagger to stay polite on /v1/ecmwf), and GFS in parallel so worst-case
    // synoptic latency is <= 8.2s instead of 3 x 12s = 36s (preventing 22s Cloudflare Edge timeouts!).
    let (ifs_res, aifs_res, gfs_res) = tokio::join!(
        fetch_synoptic_model_grid(client, cache, &ifs_key, &prev_ifs_key, &ifs_url, "ECMWF IFS"),
        async {
            if cache.get_fresh::<Value>(&aifs_key).is_none() {
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
            fetch_synoptic_model_grid(client, cache, &aifs_key, &prev_aifs_key, &aifs_url, "ECMWF AIFS").await
        },
        fetch_synoptic_model_grid(client, cache, &gfs_key, &prev_gfs_key, &gfs_url, "NOAA GFS"),
    );

    let expected_len = GRID_LATS.len() * GRID_LONS.len();
    let mut active_grids: Vec<(&str, f64, Vec<Value>)> = Vec::new();
    if let Some(arr) = ifs_res.and_then(|(v, _)| v.as_array().cloned()).filter(|a| a.len() == expected_len) {
        active_grids.push(("ECMWF IFS", 0.40, arr));
    }
    if let Some(arr) = aifs_res.and_then(|(v, _)| v.as_array().cloned()).filter(|a| a.len() == expected_len) {
        active_grids.push(("ECMWF AIFS", 0.30, arr));
    }
    if let Some(arr) = gfs_res.and_then(|(v, _)| v.as_array().cloned()).filter(|a| a.len() == expected_len) {
        active_grids.push(("NOAA GFS", 0.30, arr));
    }

    // Multi-day pattern means for Days 6–10 and Days 8–14 (matching official CPC pattern charts) + single-day Key System snapshot!
    let kd_clamped = key_day_offset.clamp(6, 14);
    let targets: Vec<(&str, &str, u8, u8)> = vec![
        ("days_6_10", "Days 6–10 Pattern", 6, 10),
        ("key_system", "Key System Day", kd_clamped, kd_clamped),
        ("days_8_14", "Days 8–14 Pattern", 8, 14),
    ];

    if !active_grids.is_empty() {
        let total_w: f64 = active_grids.iter().map(|(_, w, _)| *w).sum();
        let parts: Vec<String> = active_grids
            .iter()
            .map(|(name, w, _)| format!("{} {}%", name, ((*w / total_w) * 100.0).round() as u32))
            .collect();
        let blend_label = if active_grids.len() > 1 {
            format!("Heeler Multi-Center Blend ({})", parts.join(" · "))
        } else {
            format!("{} 0.25° 500mb/850mb Upper-Air Grid", active_grids[0].0)
        };

        let mut maps = Vec::new();
        for &(id, label, start_off, end_off) in &targets {
            let span_dates: Vec<(u8, String, String, NaiveDate)> = (start_off..=end_off)
                .map(|off| {
                    let ds = days
                        .iter()
                        .find(|d| d.day_offset == off)
                        .map(|d| d.date.clone())
                        .unwrap_or_else(|| (ct_today + ChronoDuration::days(off as i64)).format("%Y-%m-%d").to_string());
                    let pd = NaiveDate::parse_from_str(&ds, "%Y-%m-%d")
                        .unwrap_or_else(|_| ct_today + ChronoDuration::days(off as i64));
                    let noon = format!("{}T12:00", ds);
                    (off, ds, noon, pd)
                })
                .collect();
            let mid_idx = span_dates.len() / 2;
            let mid_date = span_dates[mid_idx].3;
            let first_date_s = span_dates.first().map(|x| x.1.clone()).unwrap_or_default();

            let mut pts = Vec::with_capacity(expected_len);
            let mut valid_cells = 0usize;
            for idx in 0..expected_len {
                let r = idx / GRID_LONS.len();
                let c = idx % GRID_LONS.len();
                let lat = GRID_LATS[r];
                let lon = GRID_LONS[c];

                let mut w_sum = 0.0_f64;
                let mut z_sum = 0.0_f64;
                let mut u_sum = 0.0_f64;
                let mut v_sum = 0.0_f64;
                let mut t850_sum = 0.0_f64;
                let mut tanom_sum = 0.0_f64;
                let mut pcp_window_total = 0.0_f64;

                for &(off, ref ds, ref noon_iso, pd) in &span_dates {
                    let mut day_w = 0.0_f64;
                    let mut day_pcp = 0.0_f64;
                    for (_, w, arr) in &active_grids {
                        if let Some((z500, u, v, t850, tanom, pcp)) = extract_synoptic_cell_sample(
                            &arr[idx],
                            lat,
                            lon,
                            off,
                            ds,
                            noon_iso,
                            pd,
                        ) {
                            w_sum += *w;
                            z_sum += z500 * *w;
                            u_sum += u * *w;
                            v_sum += v * *w;
                            t850_sum += t850 * *w;
                            tanom_sum += tanom * *w;
                            day_w += *w;
                            day_pcp += pcp * *w;
                        }
                    }
                    if day_w > 0.0 {
                        // Accumulate window-total precipitation (inches across all days in window) so multi-day
                        // corridors match PRECIP_STOPS cleanly instead of washing a 2" storm out to 0.28 in/day!
                        pcp_window_total += day_pcp / day_w;
                    }
                }

                let (z500_dam, u_kt, v_kt, t850_c, temp_anom_f, precip_in_val) = if w_sum > 0.0 {
                    valid_cells += 1;
                    (
                        z_sum / w_sum,
                        u_sum / w_sum,
                        v_sum / w_sum,
                        t850_sum / w_sum,
                        tanom_sum / w_sum,
                        pcp_window_total,
                    )
                } else {
                    (normal_z500_dam(lat, mid_date), 30.0, 0.0, normal_t850_c(lat, mid_date), 0.0, 0.0)
                };

                let z500_dam_r = (z500_dam * 10.0).round() / 10.0;
                let z500_anom = ((z500_dam_r - normal_z500_dam(lat, mid_date)) * 10.0).round() / 10.0;
                let spd_kt = (u_kt * u_kt + v_kt * v_kt).sqrt();

                pts.push(LongRangeGridPoint {
                    lat,
                    lon,
                    z500_dam: z500_dam_r,
                    z500_anom_dam: z500_anom,
                    u500_kt: (u_kt * 10.0).round() / 10.0,
                    v500_kt: (v_kt * 10.0).round() / 10.0,
                    wind500_kt: (spd_kt * 10.0).round() / 10.0,
                    t850_c: (t850_c * 10.0).round() / 10.0,
                    temp_anom_f: (temp_anom_f * 10.0).round() / 10.0,
                    precip_in: (precip_in_val * 100.0).round() / 100.0,
                });
            }
            // Never emit a flat-climatology blank map if zero cells matched target dates (e.g., midnight Day-14 edge)
            if valid_cells == 0 {
                continue;
            }

            let markers = detect_synoptic_markers(&pts);
            let valid_label = if start_off == end_off {
                let ct_slot = if crate::services::solar::us_central_offset_hours(mid_date) == -5 {
                    "7 AM CDT"
                } else {
                    "6 AM CST"
                };
                format!("Valid {} · {}", mid_date.format("%a, %b %-d, %Y"), ct_slot)
            } else {
                format!(
                    "{}-Day Mean ({} – {})",
                    span_dates.len(),
                    span_dates.first().unwrap().3.format("%b %-d"),
                    span_dates.last().unwrap().3.format("%b %-d")
                )
            };
            maps.push(LongRangeMapSnapshot {
                id: id.into(),
                label: label.into(),
                valid_date: first_date_s,
                valid_label,
                rows: GRID_LATS.len(),
                cols: GRID_LONS.len(),
                min_lat: GRID_LATS[0],
                max_lat: GRID_LATS[GRID_LATS.len() - 1],
                min_lon: GRID_LONS[0],
                max_lon: GRID_LONS[GRID_LONS.len() - 1],
                points: pts,
                markers,
                model_source: blend_label.clone(),
            });
        }
        return (maps, blend_label);
    }

    // Independent zero-quota AWS S3 NOAA GFS 0.25° backup on a 3×4 regional grid (replaces retired UCAR THREDDS!)
    let s3_maps = fetch_gfs_s3_500mb_backup(cache, data_dir, &targets, days).await;
    if !s3_maps.is_empty() {
        return (s3_maps, "AWS S3 NOAA GFS 0.25° Direct Backup".into());
    }

    (Vec::new(), "Synoptic grid temporarily unavailable".into())
}

async fn fetch_gfs_s3_500mb_backup(
    cache: &CacheStore,
    data_dir: &str,
    targets: &[(&str, &str, u8, u8)],
    days: &[LongRangeDayOutlook],
) -> Vec<LongRangeMapSnapshot> {
    let Ok(snap) = crate::services::s3_nwp::fetch_gfs_s3_synoptic_snapshot(cache, data_dir).await else {
        return Vec::new();
    };
    if snap.synoptic_days.is_empty() || snap.lats.is_empty() || snap.lons.is_empty() {
        return Vec::new();
    }
    let Some(first_date) = days.first().map(|d| d.date.clone()) else {
        return Vec::new();
    };
    let u_lats = &snap.lats;
    let u_lons = &snap.lons;

    let mut maps = Vec::new();
    let now_utc = Utc::now();
    let ct_today = (now_utc + ChronoDuration::hours(solar::us_central_offset_hours_utc(now_utc) as i64)).date_naive();
    for &(id, label, start_off, end_off) in targets {
        let span_dates: Vec<(String, NaiveDate)> = (start_off..=end_off)
            .map(|off| {
                let ds = days
                    .iter()
                    .find(|d| d.day_offset == off)
                    .map(|d| d.date.clone())
                    .unwrap_or_else(|| (ct_today + ChronoDuration::days(off as i64)).format("%Y-%m-%d").to_string());
                let pd = NaiveDate::parse_from_str(&ds, "%Y-%m-%d")
                    .unwrap_or_else(|_| ct_today + ChronoDuration::days(off as i64));
                (ds, pd)
            })
            .collect();
        let mid_date = span_dates[span_dates.len() / 2].1;
        let first_date_s = span_dates.first().map(|x| x.0.clone()).unwrap_or_else(|| first_date.clone());
        let mut pts = Vec::with_capacity(u_lats.len() * u_lons.len());
        let mut any_valid = false;
        for &lat in u_lats {
            for &lon in u_lons {
                let mut z_s = 0.0_f64;
                let mut u_s = 0.0_f64;
                let mut v_s = 0.0_f64;
                let mut t850_s = 0.0_f64;
                let mut t850_n = 0usize;
                let mut cnt = 0usize;
                for (ds, _) in &span_dates {
                    if let Some(day_pts) = snap.synoptic_days.get(ds) {
                        if let Some(p) = day_pts.iter().find(|p| (p.lat - lat).abs() < 0.25 && (p.lon - lon).abs() < 0.25) {
                            if let Some(z) = p.z500_dam {
                                z_s += z;
                                u_s += p.u500_kt.unwrap_or(25.0);
                                v_s += p.v500_kt.unwrap_or(0.0);
                                cnt += 1;
                                any_valid = true;
                            }
                            if let Some(t8) = p.t850_c {
                                t850_s += t8;
                                t850_n += 1;
                            }
                        }
                    }
                }
                let (z500_dam, u_kt, v_kt) = if cnt > 0 {
                    (z_s / cnt as f64, u_s / cnt as f64, v_s / cnt as f64)
                } else {
                    (normal_z500_dam(lat, mid_date), 30.0, 0.0)
                };
                let z500_anom = ((z500_dam - normal_z500_dam(lat, mid_date)) * 10.0).round() / 10.0;
                let spd = (u_kt * u_kt + v_kt * v_kt).sqrt();
                let t850_val = if t850_n > 0 {
                    t850_s / t850_n as f64
                } else {
                    normal_t850_c(lat, mid_date) + z500_anom * 0.65
                };
                pts.push(LongRangeGridPoint {
                    lat,
                    lon,
                    z500_dam: (z500_dam * 10.0).round() / 10.0,
                    z500_anom_dam: z500_anom,
                    u500_kt: (u_kt * 10.0).round() / 10.0,
                    v500_kt: (v_kt * 10.0).round() / 10.0,
                    wind500_kt: (spd * 10.0).round() / 10.0,
                    t850_c: (t850_val * 10.0).round() / 10.0,
                    temp_anom_f: (z500_anom * 1.4).clamp(-20.0, 20.0),
                    precip_in: if z500_anom < -3.0 { 0.45 } else { 0.05 },
                });
            }
        }
        if !any_valid {
            continue;
        }
        let markers = detect_synoptic_markers(&pts);
        let valid_label = if start_off == end_off {
            let ct_slot = if crate::services::solar::us_central_offset_hours(mid_date) == -5 {
                "7 AM CDT"
            } else {
                "6 AM CST"
            };
            format!("Valid {} · {}", mid_date.format("%a, %b %-d, %Y"), ct_slot)
        } else {
            format!(
                "{}-Day Mean ({} – {})",
                span_dates.len(),
                span_dates.first().unwrap().1.format("%b %-d"),
                span_dates.last().unwrap().1.format("%b %-d")
            )
        };
        maps.push(LongRangeMapSnapshot {
            id: id.into(),
            label: label.into(),
            valid_date: first_date_s,
            valid_label,
            rows: u_lats.len(),
            cols: u_lons.len(),
            min_lat: u_lats[0],
            max_lat: u_lats[u_lats.len() - 1],
            min_lon: u_lons[0],
            max_lon: u_lons[u_lons.len() - 1],
            points: pts,
            markers,
            model_source: "AWS S3 NOAA GFS 0.25° Direct Backup".into(),
        });
    }
    maps
}

/// Computes the 6-hour run-to-run trend shift against the prior cached run.
fn compute_trend_shift(
    prev: Option<&PrevRunSummary>,
    curr_avg_high: f64,
    curr_max_precip: u8,
) -> LongRangeTrendShift {
    let Some(p) = prev else {
        return LongRangeTrendShift {
            direction: "baseline".into(),
            label: "Baseline 6-hour run established — next 6h cycle will track shift".into(),
            delta_temp_f: 0,
            delta_precip_pct: 0,
        };
    };
    let dt = (curr_avg_high - p.avg_high_f).round() as i32;
    let dp = (curr_max_precip as i32) - (p.max_precip_pct as i32);

    let temp_part = if dt <= -2 {
        Some(format!("cooler ({}°F)", dt))
    } else if dt >= 2 {
        Some(format!("warmer (+{}°F)", dt))
    } else {
        None
    };
    let precip_part = if dp >= 10 {
        Some(format!("wetter (+{}%)", dp))
    } else if dp <= -10 {
        Some(format!("drier ({}%)", dp))
    } else {
        None
    };

    match (temp_part, precip_part) {
        (None, None) => LongRangeTrendShift {
            direction: "steady".into(),
            label: "Holding steady with the previous 6-hour run".into(),
            delta_temp_f: dt,
            delta_precip_pct: dp,
        },
        (Some(t), Some(pr)) => LongRangeTrendShift {
            direction: if dt < 0 { "cooler" } else { "warmer" }.into(),
            label: format!("Trending {} & {} vs. 6h ago", t, pr),
            delta_temp_f: dt,
            delta_precip_pct: dp,
        },
        (Some(t), None) => LongRangeTrendShift {
            direction: if dt < 0 { "cooler" } else { "warmer" }.into(),
            label: format!("Trending {} vs. 6h ago", t),
            delta_temp_f: dt,
            delta_precip_pct: dp,
        },
        (None, Some(pr)) => LongRangeTrendShift {
            direction: if dp > 0 { "wetter" } else { "drier" }.into(),
            label: format!("Trending {} vs. 6h ago", pr),
            delta_temp_f: dt,
            delta_precip_pct: dp,
        },
    }
}

/// UTF-8 safe numeric & hallucination guardrail for Long-Range AI prose:
/// rejects unsupported winter/arctic claims and any absolute Fahrenheit temperature exceeding
/// `[min_low_p10_win - 12, max_high_p90_win + 12]` without panicking on multi-byte prefixes (`≤`, `≥`, `≈`, `“`).
fn is_long_range_bad_claim(
    txt: &str,
    max_frozen_win: u8,
    min_low_p50_win: i32,
    max_high_p90_win: i32,
    min_low_p10_win: i32,
) -> bool {
    let lc = txt.to_ascii_lowercase();
    // Evaluate winter/arctic negation PER SENTENCE so "Low risk of rain early. Heavy snow arrives next week." is caught!
    for sent in lc.split(['.', '!', '?', ';']) {
        let neg = sent.contains("unlikely")
            || sent.contains("low risk")
            || sent.contains("low chance")
            || sent.contains("low odds")
            || sent.contains("low signal")
            || sent.contains("low probability")
            || sent.contains("low threat")
            || sent.contains("low wintry")
            || sent.contains("<20%")
            || sent.contains("little to no")
            || sent.contains("no major")
            || sent.contains("minimal")
            || sent.contains("remains liquid");
        if max_frozen_win < 20
            && !neg
            && (sent.contains("rain/snow") || sent.contains("snow mix") || sent.contains("wintry mix"))
        {
            return true;
        }
        if max_frozen_win < 5
            && !neg
            && (sent.contains("accumulating snow")
                || sent.contains("heavy snow")
                || sent.contains("blizzard")
                || sent.contains("ice storm"))
        {
            return true;
        }
        if min_low_p50_win >= 36
            && !neg
            && (sent.contains("sub-freezing air returns") || sent.contains("arctic blast"))
        {
            return true;
        }
    }
    let words: Vec<&str> = txt.split_whitespace().collect();
    for (wi, &tok) in words.iter().enumerate() {
        if !tok.contains("°F") {
            continue;
        }
        if tok.contains('±')
            || tok.starts_with('+')
            || tok.starts_with("(+")
            || tok.starts_with("(±")
            || tok.starts_with("(-")
            || tok.starts_with("(−")
        {
            continue;
        }
        let prev_lc = wi
            .checked_sub(1)
            .and_then(|p| words.get(p))
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let next_lc = words
            .get(wi + 1)
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let is_delta_ctx = matches!(
            prev_lc.trim_matches(|c: char| !c.is_alphabetic()),
            "spread" | "range" | "swing" | "drop" | "rise" | "warmer" | "cooler" | "by" | "within" | "normal" | "anomaly"
        ) || matches!(
            next_lc.trim_matches(|c: char| !c.is_alphabetic()),
            "spread" | "swing" | "warmer" | "cooler" | "above" | "below" | "range" | "drop" | "rise" | "anomaly"
        );
        if is_delta_ctx {
            continue;
        }
        let before_deg = tok.split("°F").next().unwrap_or("");
        let normalized_minus = before_deg.replace('−', "-");
        let trimmed = normalized_minus.trim_matches(|c: char| {
            matches!(c, '(' | '[' | '"' | '\'' | '≤' | '≥' | '≈' | '~' | '“' | '”' | '‘' | '’' | '<' | '>')
        });
        // UTF-8 char-safe range split ("55-68" or "55–68") preserving leading negative temps like "-5"
        let sub_nums: Vec<&str> = if trimmed.contains('–') {
            trimmed.split('–').collect()
        } else if trimmed.contains('—') {
            trimmed.split('—').collect()
        } else if trimmed.chars().skip(1).any(|c| c == '-') {
            trimmed.split('-').collect()
        } else {
            vec![trimmed]
        };
        let abs_temp_ctx = matches!(
            prev_lc.trim_matches(|c: char| !c.is_alphabetic()),
            "near" | "around" | "to" | "of" | "at" | "lows" | "highs" | "temps" | "temperatures" | "below" | "dip" | "plunge" | "cooling" | "down"
        );
        for part in sub_nums {
            let clean = part.trim_matches(|c: char| !c.is_ascii_digit() && c != '-');
            if let Ok(t) = clean.parse::<i32>() {
                if (t >= 18 || t <= 0 || abs_temp_ctx)
                    && (t > max_high_p90_win + 12 || t < min_low_p10_win - 12)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Calls local `heeler-met:14b-v4` (with automatic failover chain) to write crisp, honest Long Range takeaways.
#[allow(clippy::too_many_arguments)]
async fn synthesize_long_range_ai(
    client: &Client,
    cfg: &AppConfig,
    rag: &MeteorologyRag,
    loc: &LocationSpec,
    window_label: &str,
    spread_level: &str,
    avg_spread: i32,
    days: &[LongRangeDayOutlook],
    key_day: &LongRangeDayOutlook,
    ozarks: &RegionalDailySummary,
    central: &RegionalDailySummary,
    south: &RegionalDailySummary,
    special_metas: &[(String, String, String, Vec<NaiveDate>)],
    teleconnections: &[TeleconnectionIndex],
    snow_potential: Option<&LongRangeSnowOutlook>,
    trend_label: &str,
    ens_source: &str,
    ensemble_member_count: u16,
) -> Option<(AiLongRangeJson, String)> {
    if cfg.force_nws_failover {
        return None;
    }
    let has_winter = days.iter().any(|d| d.frozen_member_pct >= 15);
    let rag_query = format!(
        "Arkansas extended day 8-14 teleconnection AO NAO PNA {} trough ridge {}",
        loc.name,
        if has_winter { "winter sleet freezing rain snow" } else { "rain storm track" }
    );
    let rag_context = rag.retrieve_by_keywords(&rag_query, 3);

    let fmt_opt_f = |v: Option<i32>| -> String {
        v.map(|x| format!("{}°F", x)).unwrap_or_else(|| "n/a".into())
    };
    let day_lines: Vec<String> = days
        .iter()
        .map(|d| {
            format!(
                "{} (Day {}): Highs {}-{}°F (consensus {}°F, normal {}°F), Lows {}-{}°F, Precip {}%, Frozen {}%, Euro={} GEFS={} CMC={}, Agreement={}",
                d.day_label, d.day_offset, d.high_p10_f, d.high_p90_f, d.high_p50_f, d.normal_high_f,
                d.low_p10_f, d.low_p90_f, d.precip_prob_pct, d.frozen_member_pct,
                fmt_opt_f(d.euro_mean_high_f), fmt_opt_f(d.gefs_mean_high_f), fmt_opt_f(d.cmc_mean_high_f), d.agreement
            )
        })
        .collect();

    let tele_lines = if teleconnections.is_empty() {
        "Teleconnections unavailable".into()
    } else {
        teleconnections
            .iter()
            .map(|t| match t.id.as_str() {
                "MJO" => format!(
                    "MJO (NOAA PSL ROMI): Phase {} amp {:.2} ({}) — {}",
                    t.day_8_14_mean.round() as i32,
                    t.current_value,
                    t.phase,
                    t.arkansas_impact
                ),
                "SPV" => format!(
                    "SPV (10/100 hPa S3): 60°N U10 now {:+.1} m/s -> min {:+.1} m/s ({}) — {}",
                    t.current_value, t.day_8_14_mean, t.phase, t.arkansas_impact
                ),
                "QBO" => format!(
                    "QBO (50 hPa): {:+.1} m/s ({}) — {}",
                    t.current_value, t.phase, t.arkansas_impact
                ),
                "PDO" => format!(
                    "PDO (NCEI ERSSTv5): {:+.2} ({}) — {}",
                    t.current_value, t.phase, t.arkansas_impact
                ),
                "NAWR" => format!(
                    "North American Weather Regime: {} — {}",
                    t.phase, t.arkansas_impact
                ),
                _ => format!(
                    "{}: now {:+.2} -> Days 8-14 {:+.2} ({}) — {}",
                    t.id, t.current_value, t.day_8_14_mean, t.phase, t.arkansas_impact
                ),
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let in_window_dates: std::collections::HashSet<&str> =
        days.iter().map(|d| d.date.as_str()).collect();
    let holiday_ctx = if special_metas.is_empty() {
        "No major holiday in this 6-14 day window (set special_event_summaries to []).".into()
    } else {
        let items: Vec<String> = special_metas
            .iter()
            .enumerate()
            .map(|(i, (name, _, range, dates))| {
                let clipped: Vec<String> = dates
                    .iter()
                    .filter(|dt| in_window_dates.contains(dt.format("%Y-%m-%d").to_string().as_str()))
                    .map(|dt| dt.format("%b %-d").to_string())
                    .collect();
                let lbl = if clipped.is_empty() {
                    range.clone()
                } else if clipped.len() == 1 {
                    clipped[0].clone()
                } else {
                    format!("{} – {}", clipped.first().unwrap(), clipped.last().unwrap())
                };
                format!("{}. {} (in-window dates ONLY: {})", i + 1, name, lbl)
            })
            .collect();
        format!(
            "SPECIAL HOLIDAYS IN WINDOW: {}. Populate special_event_summaries with EXACTLY {} element(s) in that exact order — each a tailored 1-2 sentence outlook strictly matching ONLY the in-window dates listed above.",
            items.join("; "),
            special_metas.len()
        )
    };

    let snow_ctx = match snow_potential {
        Some(sp) if sp.max_dusting_prob_pct >= 5 => format!(
            "STATEWIDE 103-MEMBER SNOWFALL ENSEMBLE (Euro IFS 51 + NOAA GEFS 31 + Canadian GEPS 21): Peak dusting (≥0.1\") odds {}% (≥1\" peak {}%), extreme 1–2 member outlier max {:.1}\" (HIGH UNCERTAINTY — outliers only, NOT a forecast){}.",
            sp.max_dusting_prob_pct,
            sp.max_1in_prob_pct,
            sp.max_outlier_in,
            sp.peak_day_label
                .as_ref()
                .map(|d| format!(" around {}", d))
                .unwrap_or_default()
        ),
        Some(_) => "STATEWIDE 103-MEMBER SNOWFALL ENSEMBLE: Negligible snow signal (<5% dusting odds statewide).".into(),
        None => "STATEWIDE SNOWFALL ENSEMBLE: Warm season (no snow threat).".into(),
    };

    let sys_prompt = format!(
        "You are the Lead Meteorologist for Heeler Weather Network in Arkansas. Write an honest, calm, plain-English Days 6-14 Extended Pattern Outlook for {loc_name}, {loc_state}.\n\
        RULES:\n\
        - ONLY discuss dates strictly inside WINDOW ({window_label}). NEVER mention dates outside this window (such as New Year's Eve if Dec 31 is not in the table).\n\
        - NEVER invent exact snowfall/rainfall totals at Days 6-14. Speak in patterns, storm tracks, temperature trends, and honest odds.\n\
        - NEVER write 'X% chance of rain/snow' by combining liquid rain % with a low wintry %. Always separate liquid rain odds from wintry-member % (for example: 'up to 85% rain odds on Wed Dec 23, while wintry mix remains unlikely with <20% of members showing frozen precip').\n\
        - Stay strictly faithful to the exact day-by-day temperatures and precip % in the table below (note warm-to-cold swings accurately, contrasting Days 6-10 vs Days 8-14 when relevant!).\n\
        - Highlight model spread ({spread_level}, avg {avg_spread}°F spread) and Euro vs GEFS agreement clearly.\n\
        - Write plain Arkansas English in pattern_headline — NEVER use raw teleconnection codes or double signs like 'Negative -AO' or 'Positive +PNA' (describe the actual weather pattern, e.g. 'Colder, Stormier Pattern Returns Mid-Window').\n\
        - Make ozarks_note, central_note, and south_delta_note DISTINCT using the exact regional anchor averages provided below.\n\
        - Return STRICT JSON ONLY matching this exact schema:\n\
        {{\"pattern_headline\":\"short 5-9 word title\",\"bullets\":[\"bullet 1\",\"bullet 2\",\"bullet 3\",\"bullet 4\"],\"special_event_summaries\":[\"1-2 sentence summary for each listed holiday in order, or []\"],\"ozarks_note\":\"1 short sentence\",\"central_note\":\"1 short sentence\",\"south_delta_note\":\"1 short sentence\"}}",
        loc_name = loc.name,
        loc_state = loc.state,
        spread_level = spread_level,
        avg_spread = avg_spread,
        window_label = window_label,
    );
    let user_prompt = format!(
        "WINDOW: {window_label}\n\
        KEY SYSTEM DAY: {key_label} ({key_pop}% precip, {key_frz}% frozen members, spread {key_spr}°F)\n\
        6-HOUR TREND: {trend_label}\n\
        NOAA CPC TELECONNECTIONS (DAYS 8-14 GEFS MEAN):\n{tele_lines}\n\
        REGIONAL ANCHORS (Days 6-14 avg): Ozarks (Fayetteville) avg {oz_hi}/{oz_lo}°F max precip {oz_p}% frozen {oz_f}%; Central (Little Rock) avg {ct_hi}/{ct_lo}°F max precip {ct_p}% frozen {ct_f}%; South/Delta (El Dorado) avg {so_hi}/{so_lo}°F max precip {so_p}% frozen {so_f}%.\n\
        {snow_ctx}\n\
        {holiday_ctx}\n\
        DAILY {ens_members}-MEMBER ENSEMBLE ({ens_src}):\n{days_txt}\n\
        ARKANSAS METEOROLOGY CONTEXT:\n{rag_context}",
        window_label = window_label,
        key_label = key_day.day_label,
        key_pop = key_day.precip_prob_pct,
        key_frz = key_day.frozen_member_pct,
        key_spr = key_day.spread_deg_f,
        trend_label = trend_label,
        tele_lines = tele_lines,
        oz_hi = ozarks.avg_high_f, oz_lo = ozarks.avg_low_f, oz_p = ozarks.max_precip_pct, oz_f = ozarks.max_frozen_pct,
        ct_hi = central.avg_high_f, ct_lo = central.avg_low_f, ct_p = central.max_precip_pct, ct_f = central.max_frozen_pct,
        so_hi = south.avg_high_f, so_lo = south.avg_low_f, so_p = south.max_precip_pct, so_f = south.max_frozen_pct,
        snow_ctx = snow_ctx,
        holiday_ctx = holiday_ctx,
        ens_members = ensemble_member_count,
        ens_src = ens_source,
        days_txt = day_lines.join("\n"),
        rag_context = rag_context
    );

    let max_frozen_win = days.iter().map(|d| d.frozen_member_pct).max().unwrap_or(0);
    let min_low_p50_win = days.iter().map(|d| d.low_p50_f).min().unwrap_or(40);
    let max_high_p90_win = days.iter().map(|d| d.high_p90_f).max().unwrap_or(90);
    let min_low_p10_win = days.iter().map(|d| d.low_p10_f).min().unwrap_or(10);
    let sanitize_lr = |mut parsed: AiLongRangeJson| -> Option<AiLongRangeJson> {
        let san = crate::services::ai_analyst::sanitize_ai_prose;
        parsed.pattern_headline = san(&parsed.pattern_headline);
        parsed.bullets = parsed
            .bullets
            .into_iter()
            .map(|b| san(&b))
            .filter(|b| !b.is_empty())
            .collect();
        // Keep positional holiday slots intact BEFORE bad_claim (do NOT filter empty strings here!)
        parsed.special_event_summaries = parsed
            .special_event_summaries
            .into_iter()
            .map(|s| san(&s))
            .collect();
        parsed.special_event_summary = parsed
            .special_event_summary
            .map(|s| san(&s))
            .filter(|s| !s.is_empty());
        parsed.ozarks_note = parsed.ozarks_note.map(|s| san(&s)).filter(|s| !s.is_empty());
        parsed.central_note = parsed.central_note.map(|s| san(&s)).filter(|s| !s.is_empty());
        parsed.south_delta_note = parsed.south_delta_note.map(|s| san(&s)).filter(|s| !s.is_empty());

        let bad_claim = |txt: &str| -> bool {
            is_long_range_bad_claim(txt, max_frozen_win, min_low_p50_win, max_high_p90_win, min_low_p10_win)
        };
        if bad_claim(&parsed.pattern_headline) {
            return None;
        }
        parsed.bullets.retain(|b| !bad_claim(b));
        // Preserve positional indices for multi-holiday slots (never shift Holiday #2 onto Holiday #1!)
        for s in &mut parsed.special_event_summaries {
            if bad_claim(s) {
                s.clear();
            }
        }
        if parsed.special_event_summary.as_deref().map(bad_claim).unwrap_or(false) {
            parsed.special_event_summary = None;
        }
        if parsed.ozarks_note.as_deref().map(bad_claim).unwrap_or(false) {
            parsed.ozarks_note = None;
        }
        if parsed.central_note.as_deref().map(bad_claim).unwrap_or(false) {
            parsed.central_note = None;
        }
        if parsed.south_delta_note.as_deref().map(bad_claim).unwrap_or(false) {
            parsed.south_delta_note = None;
        }
        if !parsed.pattern_headline.trim().is_empty() && !parsed.bullets.is_empty() {
            Some(parsed)
        } else {
            None
        }
    };

    let lr_schema = json!({
        "type": "object",
        "properties": {
            "pattern_headline": {"type": "string"},
            "bullets": {"type": "array", "items": {"type": "string"}},
            "special_event_summaries": {"type": "array", "items": {"type": "string"}},
            "ozarks_note": {"type": "string"},
            "central_note": {"type": "string"},
            "south_delta_note": {"type": "string"}
        },
        "required": ["pattern_headline", "bullets", "special_event_summaries", "ozarks_note", "central_note", "south_delta_note"]
    });

    let call_lr = |target_url: &str, model_name: &str, timeout_s: u64| {
        let endpoint = format!("{}/api/chat", target_url.trim_end_matches('/'));
        let body = json!({
            "model": model_name,
            "format": lr_schema,
            "stream": false,
            "think": false,
            "options": {
                "temperature": 0.08,
                "top_p": 0.85,
                "top_k": 30,
                "min_p": 0.05,
                "repeat_penalty": 1.05,
                "num_predict": 720
            },
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt}
            ]
        });
        async move {
            let resp = match client
                .post(&endpoint)
                .json(&body)
                .timeout(Duration::from_secs(timeout_s))
                .send()
                .await
            {
                Ok(r) => r,
                Err(_) => return Err(true), // hard transport/timeout failure
            };
            if !resp.status().is_success() {
                return Err(true); // hard HTTP 4xx/5xx failure
            }
            let val = match resp.json::<Value>().await {
                Ok(v) => v,
                Err(_) => return Err(false), // soft parse hiccup
            };
            let Some(raw) = val
                .get("message")
                .and_then(|m| m.get("content"))
                .and_then(|v| v.as_str())
                .or_else(|| val.get("response").and_then(|v| v.as_str()))
            else {
                return Err(false);
            };
            if crate::services::ai_analyst::contains_cjk_leak(raw) {
                return Err(false);
            }
            let cleaned = crate::services::ai_analyst::strip_json_wrappers(raw);
            let Ok(parsed) = serde_json::from_str::<AiLongRangeJson>(&cleaned) else {
                return Err(false);
            };
            sanitize_lr(parsed).ok_or(false)
        }
    };

    let primary_permit = match crate::services::ai_analyst::try_acquire_primary_slot(cfg) {
        Some(p) => p,
        None => {
            if let Some(ref surge_url) = cfg.ollama_surge_url {
                if let Ok(parsed) = call_lr(surge_url, &cfg.surge_model, 16).await {
                    return Some((parsed, format!("{} (4060 Ti surge)", cfg.surge_model)));
                }
            }
            match tokio::time::timeout(
                Duration::from_secs(10),
                crate::services::ai_analyst::primary_ollama_semaphore(cfg).acquire(),
            )
            .await
            {
                Ok(Ok(p)) => p,
                _ => return None,
            }
        }
    };

    let mut tried_surge_on_err = false;
    for model in crate::services::ai_analyst::ordered_models_with_health(cfg) {
        let is_primary_model = model == cfg.primary_model;
        // Prefer already-hot RTX 4060 Ti surge worker before evicting primary `14b-v4` from VRAM!
        if !is_primary_model && !tried_surge_on_err {
            tried_surge_on_err = true;
            if let Some(ref surge_url) = cfg.ollama_surge_url {
                if let Ok(parsed) = call_lr(surge_url, &cfg.surge_model, 16).await {
                    drop(primary_permit);
                    return Some((parsed, format!("{} (4060 Ti backup)", cfg.surge_model)));
                }
            }
        }
        match call_lr(&cfg.ollama_url, &model, 24).await {
            Ok(parsed) => {
                drop(primary_permit);
                crate::services::ai_analyst::clear_model_failure(&model);
                return Some((parsed, model));
            }
            Err(is_hard_err) => {
                if is_hard_err {
                    // Hard transport/HTTP/timeout failure cools down primary too so subsequent requests
                    // fail over instantly to surge instead of burning 24s (> Edge 22s timeout).
                    crate::services::ai_analyst::mark_model_failed(&model, if is_primary_model { 180 } else { 45 });
                } else if !(is_primary_model && cfg.ollama_surge_url.is_some()) {
                    crate::services::ai_analyst::mark_model_failed(&model, 20);
                }
            }
        }
    }
    drop(primary_permit);

    if !tried_surge_on_err {
        if let Some(ref surge_url) = cfg.ollama_surge_url {
            if let Ok(parsed) = call_lr(surge_url, &cfg.surge_model, 16).await {
                return Some((parsed, format!("{} (4060 Ti backup)", cfg.surge_model)));
            }
        }
    }
    None
}

/// Builds the full Days 8–14 Long Range Pattern Outlook (cached 6 hours per snapped location).
pub async fn build_long_range_outlook(
    client: &Client,
    cfg: &AppConfig,
    cache: &CacheStore,
    rag: &MeteorologyRag,
    loc: &LocationSpec,
    simulate_ai_down: bool,
) -> Result<LongRangeResponse> {
    let now_utc = Utc::now();
    let (cycle_id, updated_at_label, next_update_label, next_update_iso) = compute_update_schedule(now_utc);
    let cache_key = format!(
        "long_range:v7:{:.2}:{:.2}:{}:sim{}",
        (loc.lat / 0.15).round() * 0.15,
        (loc.lon / 0.15).round() * 0.15,
        cycle_id,
        if simulate_ai_down { 1 } else { 0 }
    );

    if let Some(mut cached) = cache.get_fresh::<LongRangeResponse>(&cache_key) {
        if cached.ensemble_member_count == 243 {
            cached.ensemble_member_count = 211;
        }
        for m in &mut cached.failover.models_used {
            if m == "DWD ICON-EPS Direct (40m)" {
                *m = "DWD ICON-EPS Direct (8m sampled / 40m pool, Days 6–7)".into();
            }
        }
        refresh_long_range_cpc_urls(&mut cached);
        return Ok(cached);
    }

    let EnsembleDaysResult {
        mut days,
        ozarks,
        central,
        south,
        member_count: ensemble_member_count,
        ens_source,
        verdicts: heeler_verdicts,
        is_s3_failover,
        models_used: ens_models_used,
    } = fetch_arkansas_ensemble_days_8_14(client, cache, loc).await?;

    // Log Days 8-14 consensus forecasts into SQLite verification_forecasts under exact provider tag
    let ver_provider = if is_s3_failover {
        "heeler_long_range_s3_dual_ai"
    } else if ensemble_member_count > 203 {
        "heeler_long_range_211m"
    } else {
        "heeler_long_range_203m"
    };
    if !simulate_ai_down && !loc.asos_station.is_empty() {
        for d in &days {
            cache.upsert_verification_forecast(
                &loc.asos_station,
                &loc.id,
                &d.date,
                d.day_offset as i32,
                ver_provider,
                d.high_p50_f as f64,
                d.low_p50_f as f64,
                d.precip_prob_pct as f64,
                0.0,
            );
        }
    }

    // Pick the highest-signal "Key System Day" (precip + frozen + strong anomaly)
    let key_idx = days
        .iter()
        .enumerate()
        .max_by_key(|(_, d)| {
            (d.precip_prob_pct as i32) * 3
                + (d.frozen_member_pct as i32) * 4
                + d.temp_anomaly_f.abs()
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    if let Some(kd) = days.get_mut(key_idx) {
        kd.is_key_system_day = true;
    }
    let key_day = days[key_idx].clone();

    let ((maps, grid_source), mut teleconnections, snow_potential, cpc_6_10_temp, cpc_6_10_precip, cpc_8_14_temp, cpc_8_14_precip, week_3_4_outlook) = tokio::join!(
        fetch_regional_synoptic_maps(client, cache, &cfg.data_dir, key_day.day_offset, &days),
        fetch_cpc_teleconnections(client, cache, &cfg.data_dir),
        fetch_statewide_snow_potential(client, cache, &days, &ozarks),
        query_cpc_point_verdict_at(client, "cpc_6_10_day_outlk", 0, loc.lat, loc.lon, "Days 6–10"),
        query_cpc_point_verdict_at(client, "cpc_6_10_day_outlk", 1, loc.lat, loc.lon, "Days 6–10"),
        query_cpc_point_verdict_at(client, "cpc_8_14_day_outlk", 0, loc.lat, loc.lon, "Days 8–14"),
        query_cpc_point_verdict_at(client, "cpc_8_14_day_outlk", 1, loc.lat, loc.lon, "Days 8–14"),
        fetch_cpc_week_3_4_outlook(client, cache),
    );
    if let Some(nawr) = classify_north_american_weather_regime(&maps, now_utc.month()) {
        if !teleconnections.iter().any(|t| t.id == "NAWR") {
            teleconnections.push(nawr);
        }
    }

    let window_label = format!(
        "{} – {}",
        days.first().map(|d| d.day_label.as_str()).unwrap_or("Day 8"),
        days.last().map(|d| d.day_label.as_str()).unwrap_or("Day 14")
    );

    let avg_spread = (days.iter().map(|d| d.spread_deg_f).sum::<i32>() as f64 / days.len() as f64).round() as i32;
    let member_family_short = if is_s3_failover {
        "ECMWF AIFS-ENS + NOAA EAGLE AI-GEFS"
    } else {
        "Euro + NOAA + CMC + UKMO"
    };
    let (spread_level, spread_badge_note) = if avg_spread <= 11 {
        (
            "Low Spread".to_string(),
            format!("{} members are tightly clustered — higher confidence in the broad pattern.", member_family_short),
        )
    } else if avg_spread <= 19 {
        (
            "Moderate Spread".to_string(),
            "Models agree on the broad pattern, though exact timing and strength remain fluid.".to_string(),
        )
    } else {
        (
            "High Spread".to_string(),
            format!(
                "Large spread across the {} members ({}) — timing and precipitation type are still subject to change.",
                ensemble_member_count, member_family_short
            ),
        )
    };

    let avg_anom = days.iter().map(|d| d.temp_anomaly_f).sum::<i32>() as f64 / days.len() as f64;
    let avg_high = days.iter().map(|d| d.high_p50_f as f64).sum::<f64>() / days.len() as f64;
    let (temp_trend_label, temp_trend_pct) = if avg_anom <= -3.0 {
        ("Leaning Cooler Than Normal".to_string(), (55.0 + (avg_anom.abs() * 3.0)).min(85.0).round() as u8)
    } else if avg_anom >= 3.0 {
        ("Leaning Warmer Than Normal".to_string(), (55.0 + (avg_anom * 3.0)).min(85.0).round() as u8)
    } else {
        ("Near Seasonal Normal".to_string(), 50)
    };

    let max_precip = days.iter().map(|d| d.precip_prob_pct).max().unwrap_or(15);
    let precip_signal_label = if max_precip >= 55 {
        "Active Storm Signal".to_string()
    } else if max_precip >= 35 {
        "Unsettled / Periodic Rain Odds".to_string()
    } else {
        "Leaning Quiet & Drier".to_string()
    };

    let max_frozen = days.iter().map(|d| d.frozen_member_pct).max().unwrap_or(0);
    let has_cold_air = days.iter().any(|d| d.low_p10_f <= 34);
    let is_warm_season = days.iter().any(|d| d.high_p50_f >= 72) && max_frozen < 10 && !has_cold_air;
    let (hazard_signal_label, hazard_signal_pct) = if !is_warm_season {
        if max_frozen >= 30 {
            ("Wintry Mix / Snow Watchable".to_string(), max_frozen)
        } else if max_frozen >= 10 {
            ("Low Wintry Signal (Mainly Rain)".to_string(), max_frozen)
        } else {
            ("Winter Precip Unlikely".to_string(), max_frozen)
        }
    } else if max_precip >= 50 {
        ("Storm / Heavy Rain Potential".to_string(), (max_precip / 2).max(15))
    } else {
        ("Low Severe / Storm Signal".to_string(), 10)
    };

    // 6-hour run-to-run trend comparison
    let prev_key = format!(
        "long_range_prev:v1:{:.2}:{:.2}",
        (loc.lat / 0.15).round() * 0.15,
        (loc.lon / 0.15).round() * 0.15
    );
    let prev_summary = cache.get_stale::<PrevRunSummary>(&prev_key);
    let prev_different_cycle = prev_summary
        .as_ref()
        .filter(|p| p.cycle_id != cycle_id);
    let trend_vs_prev_run = compute_trend_shift(prev_different_cycle, avg_high, max_precip);
    cache.set(
        &prev_key,
        &PrevRunSummary {
            cycle_id: cycle_id.clone(),
            avg_high_f: avg_high,
            max_precip_pct: max_precip,
            max_frozen_pct: max_frozen,
        },
        86_400, // retain 24h for next 6h comparison
    );

    // Cleanest travel / outdoor window (lowest precip 2-day span)
    let mut best_travel_pair = (0usize, 1usize, u16::MAX);
    for i in 0..days.len().saturating_sub(1) {
        let score = days[i].precip_prob_pct as u16
            + days[i + 1].precip_prob_pct as u16
            + (days[i].frozen_member_pct as u16 * 2)
            + (days[i + 1].frozen_member_pct as u16 * 2);
        if score < best_travel_pair.2 {
            best_travel_pair = (i, i + 1, score);
        }
    }
    let cleanest_travel_window = if days.len() >= 2 {
        format!(
            "{} – {} look like the quietest travel & outdoor days (precip odds ≤{}%)",
            days[best_travel_pair.0].day_label,
            days[best_travel_pair.1].day_label,
            days[best_travel_pair.0].precip_prob_pct.max(days[best_travel_pair.1].precip_prob_pct)
        )
    } else {
        "Quiet stretch expected across most of the window".into()
    };

    // Detect ALL Holidays / Major Events in Days 6-14 (e.g. both Christmas and New Year's!)
    let parsed_dates: Vec<NaiveDate> = days
        .iter()
        .filter_map(|d| NaiveDate::parse_from_str(&d.date, "%Y-%m-%d").ok())
        .collect();
    let special_metas = detect_special_events_meta(&parsed_dates);

    // Try local heeler-met:14b-v4 synthesis unless simulating AI failover
    let ai_result = if !simulate_ai_down {
        synthesize_long_range_ai(
            client,
            cfg,
            rag,
            loc,
            &window_label,
            &spread_level,
            avg_spread,
            &days,
            &key_day,
            &ozarks,
            &central,
            &south,
            &special_metas,
            &teleconnections,
            snow_potential.as_ref(),
            &trend_vs_prev_run.label,
            &ens_source,
            ensemble_member_count,
        )
        .await
    } else {
        None
    };

    // Deterministic meteorology fallback guarantees zero downtime even if Ollama is busy/offline
    let fallback_headline = if max_precip >= 45 {
        format!("System Approaching Arkansas Around {}", key_day.day_label)
    } else if avg_anom <= -3.0 {
        format!("Cooler Upper-Level Trough Pattern ({})", window_label)
    } else if avg_anom >= 3.0 {
        format!("Milder Ridge Pattern Building ({})", window_label)
    } else {
        format!("Seasonable Pattern Across Arkansas ({})", window_label)
    };

    let fallback_bullets = vec![
        if max_precip >= 35 {
            format!(
                "Long-range ensembles are highlighting a system near {} with up to {}% rain/storm odds across Arkansas.",
                key_day.day_label, key_day.precip_prob_pct
            )
        } else {
            format!(
                "Extended guidance favors a mostly quiet stretch across {}, with rain chances staying at or below {}%.",
                window_label, max_precip
            )
        },
        format!(
            "Model spread is {} (avg ±{}°F across {} {} members) — exact timing and precipitation amounts cannot be locked in yet.",
            spread_level.to_lowercase(),
            (avg_spread / 2).max(2),
            ensemble_member_count,
            member_family_short
        ),
        if !is_warm_season {
            if max_frozen >= 25 {
                format!(
                    "Roughly {}% of ensemble members hint at wintry precipitation potential (highest in the northern Ozarks), while central and southern Arkansas lean cold rain.",
                    max_frozen
                )
            } else {
                format!(
                    "Current ensemble guidance leans winter precipitation unlikely ({}% of members), favoring liquid rain or dry cool air — subject to change as details sharpen.",
                    max_frozen
                )
            }
        } else {
            format!(
                "Temperatures trend {} (typical highs near {}°F vs. normal {}°F), with {}.",
                temp_trend_label.to_lowercase(),
                avg_high.round() as i32,
                days[0].normal_high_f,
                cleanest_travel_window.to_lowercase()
            )
        },
    ];

    let fallback_ozarks = format!(
        "Northern Ozarks (Fayetteville): avg {}/{}°F, peak precip {}%{}",
        ozarks.avg_high_f,
        ozarks.avg_low_f,
        ozarks.max_precip_pct,
        if ozarks.max_frozen_pct >= 10 {
            format!(" ({}% wintry member signal)", ozarks.max_frozen_pct)
        } else {
            " (wintry risk low)".into()
        }
    );
    let fallback_central = format!(
        "Central AR (Little Rock/White Co.): avg {}/{}°F, peak precip {}%, leaning {}",
        central.avg_high_f,
        central.avg_low_f,
        central.max_precip_pct,
        if central.max_frozen_pct >= 20 { "cold rain / watchable mix" } else { "liquid rain or dry" }
    );
    let fallback_south = format!(
        "South AR & Delta (El Dorado): avg {}/{}°F, peak precip {}%, warmest sector with lowest frozen risk ({}%)",
        south.avg_high_f, south.avg_low_f, south.max_precip_pct, south.max_frozen_pct
    );

    let (pattern_headline, bullets, ai_special_sums, ozarks_note, central_note, south_delta_note, ai_model_used, failover) =
        if let Some((ai, model_name)) = ai_result {
            let distinct_regional = ai.ozarks_note.as_deref() != ai.south_delta_note.as_deref()
                && !ai.bullets.iter().any(|b| Some(b.as_str()) == ai.ozarks_note.as_deref());
            let mut sums = ai.special_event_summaries;
            if sums.is_empty() {
                if let Some(s) = ai.special_event_summary.filter(|s| !s.trim().is_empty()) {
                    sums.push(s);
                }
            }
            (
                ai.pattern_headline,
                ai.bullets.into_iter().take(4).collect(),
                sums,
                if distinct_regional { ai.ozarks_note.filter(|s| !s.trim().is_empty()).unwrap_or(fallback_ozarks) } else { fallback_ozarks },
                if distinct_regional { ai.central_note.filter(|s| !s.trim().is_empty()).unwrap_or(fallback_central) } else { fallback_central },
                if distinct_regional { ai.south_delta_note.filter(|s| !s.trim().is_empty()).unwrap_or(fallback_south) } else { fallback_south },
                Some(model_name.clone()),
                FailoverMeta {
                    source_mode: "heeler_ai".into(),
                    ai_active: true,
                    ai_model: Some(model_name),
                    fallback_reason: if is_s3_failover {
                        Some(format!(
                            "Primary 203–211-member ensemble rate-limited — serving zero-quota {} with official NOAA CPC guidance.",
                            ens_source
                        ))
                    } else {
                        None
                    },
                    generated_at: now_utc.to_rfc3339(),
                    models_used: ens_models_used.clone(),
                },
            )
        } else {
            let ens_desc = if is_s3_failover {
                format!("{} & NOAA CPC guidance active.", ens_source)
            } else {
                let centers_n = if ensemble_member_count > 203 { 5 } else { 4 };
                format!(
                    "pure {}-member {}-center Dual-AI ensemble & NOAA guidance active.",
                    ensemble_member_count, centers_n
                )
            };
            (
                fallback_headline,
                fallback_bullets,
                Vec::new(),
                fallback_ozarks,
                fallback_central,
                fallback_south,
                None,
                FailoverMeta {
                    source_mode: "nws_failover".into(),
                    ai_active: false,
                    ai_model: None,
                    fallback_reason: Some(if simulate_ai_down {
                        format!("Simulated AI failover — {}", ens_desc)
                    } else {
                        format!("Local Ollama AI busy/unavailable — {}", ens_desc)
                    }),
                    generated_at: now_utc.to_rfc3339(),
                    models_used: ens_models_used.clone(),
                },
            )
        };

    let special_events: Vec<SpecialEventSpotlight> = special_metas
        .into_iter()
        .enumerate()
        .map(|(idx, (name, badge, date_range, ev_dates))| {
            let ev_days: Vec<&LongRangeDayOutlook> = days
                .iter()
                .filter(|d| {
                    NaiveDate::parse_from_str(&d.date, "%Y-%m-%d")
                        .map(|nd| ev_dates.contains(&nd))
                        .unwrap_or(false)
                })
                .collect();
            let ev_max_p = ev_days.iter().map(|d| d.precip_prob_pct).max().unwrap_or(max_precip);
            let ev_max_f = ev_days.iter().map(|d| d.frozen_member_pct).max().unwrap_or(max_frozen);
            let ev_hi_min = ev_days.iter().map(|d| d.high_p10_f).min().unwrap_or(key_day.high_p10_f);
            let ev_hi_max = ev_days.iter().map(|d| d.high_p90_f).max().unwrap_or(key_day.high_p90_f);
            let ev_date_strs: Vec<String> = ev_days.iter().map(|d| d.date.clone()).collect();
            let ev_offsets: Vec<u8> = ev_days.iter().map(|d| d.day_offset).collect();

            // Pick cleanest/driest day within this holiday's dates (or window fallback)
            let holiday_travel_note = ev_days
                .iter()
                .min_by_key(|d| d.precip_prob_pct)
                .map(|best| {
                    if best.precip_prob_pct <= 25 {
                        format!(
                            "{} looks driest for {} travel/plans ({}% precip odds)",
                            best.day_label, name, best.precip_prob_pct
                        )
                    } else {
                        format!(
                            "Keep plans flexible near {} — lowest precip odds currently {} ({}%)",
                            name, best.day_label, best.precip_prob_pct
                        )
                    }
                })
                .unwrap_or_else(|| cleanest_travel_window.clone());

            let default_sum = if ev_max_p >= 40 {
                format!(
                    "Long-range models are tracking an active system near {} ({}) with up to {}% precip odds. {} — check back every 6 hours as timing sharpens.",
                    name,
                    date_range,
                    ev_max_p,
                    if ev_max_f >= 20 {
                        "A cold-air/wintry signal exists mainly in northern AR, though spread remains high"
                    } else {
                        "Guidance currently favors liquid rain over winter weather"
                    }
                )
            } else {
                format!(
                    "Early extended signals for {} ({}) lean relatively quiet with precip odds near {}% and ensemble highs spanning {}–{}°F.",
                    name, date_range, ev_max_p, ev_hi_min, ev_hi_max
                )
            };

            let ai_sum = ai_special_sums
                .get(idx)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            SpecialEventSpotlight {
                name,
                date_range,
                badge,
                summary: ai_sum.unwrap_or(default_sum),
                precip_outlook: format!("Up to {}% precip ({}% wintry members)", ev_max_p, ev_max_f),
                temp_outlook: format!("Ensemble highs {}–{}°F", ev_hi_min, ev_hi_max),
                best_travel_note: holiday_travel_note,
                dates: ev_date_strs,
                day_offsets: ev_offsets,
            }
        })
        .collect();
    let special_event = special_events.first().cloned();

    let resp = LongRangeResponse {
        location: loc.clone(),
        generated_at: now_utc.to_rfc3339(),
        updated_at_label,
        next_update_label,
        next_update_iso,
        update_cadence_hours: 6,
        window_label,
        pattern_headline,
        bullets,
        spread_level,
        spread_badge_note,
        avg_spread_deg_f: avg_spread,
        temp_trend_label,
        temp_trend_pct,
        precip_signal_label,
        precip_signal_pct: max_precip,
        hazard_signal_label,
        hazard_signal_pct,
        trend_vs_prev_run,
        special_event,
        special_events,
        regional_split: ArkansasRegionalSplit {
            ozarks_note,
            central_note,
            south_delta_note,
            cleanest_travel_window,
        },
        teleconnections,
        ensemble_member_count,
        days,
        maps,
        snow_potential,
        cpc_temp_overlay_url: CPC_TEMP_OVERLAY_URL.into(),
        cpc_precip_overlay_url: CPC_PRECIP_OVERLAY_URL.into(),
        cpc_6_10_temp_overlay_url: CPC_6_10_TEMP_OVERLAY_URL.into(),
        cpc_6_10_precip_overlay_url: CPC_6_10_PRECIP_OVERLAY_URL.into(),
        cpc_6_10_temp: Some(cpc_6_10_temp),
        cpc_6_10_precip: Some(cpc_6_10_precip),
        cpc_8_14_temp: Some(cpc_8_14_temp),
        cpc_8_14_precip: Some(cpc_8_14_precip),
        heeler_6_10_temp: Some(heeler_verdicts.t_6_10),
        heeler_6_10_precip: Some(heeler_verdicts.p_6_10),
        heeler_8_14_temp: Some(heeler_verdicts.t_8_14),
        heeler_8_14_precip: Some(heeler_verdicts.p_8_14),
        week_3_4_outlook,
        model_sources: format!("{} + {} + Official NOAA CPC AO/NAO/PNA & Weeks 3–4, NOAA PSL ROMI MJO + 50 hPa QBO, NCEI PDO, Direct AWS S3 10/100 hPa SPV/Wave-Reflection & NAWR", ens_source, grid_source),
        ai_model_used,
        failover,
    };

    // Shorten cache TTL on S3 failover or missing synoptic maps so recovery after a 429 cooldown is fast!
    let lr_ttl = if is_s3_failover || resp.maps.is_empty() { 1_800 } else { 21_600 };
    cache.set(&cache_key, &resp, lr_ttl);
    Ok(resp)
}

// ---------------------------------------------------------------------------
// 1-Month (ECMWF EC46 + SEAS5 + CPC) & 3-Month Seasonal (ECMWF SEAS5 + CPC + ENSO)
// ---------------------------------------------------------------------------

/// 3-Zone Arkansas 30-year monthly normal precipitation (inches/month, NOAA NCEI 1991–2020):
/// smoothly interpolates between North AR / Ozarks (36.1°N, ~47.5"/yr), Central AR (34.75°N, ~49.8"/yr),
/// and South AR / Delta (33.2°N, ~54.5"/yr) so Ozarks winter dry bias & South AR wet winters verify accurately!
fn arkansas_normal_monthly_precip_in_for_lat(lat: f64, month: u32) -> f64 {
    const NORTH_OZARKS: [f64; 12] = [2.8, 3.1, 4.4, 4.9, 5.7, 4.5, 3.6, 3.4, 4.1, 4.0, 4.0, 3.0];
    const CENTRAL_AR: [f64; 12] = [3.6, 4.0, 4.9, 5.3, 5.1, 3.8, 3.4, 3.1, 3.5, 4.3, 4.8, 4.6];
    const SOUTH_DELTA: [f64; 12] = [4.7, 4.8, 5.3, 5.5, 5.0, 4.2, 3.9, 3.3, 3.6, 4.6, 4.9, 5.3];
    let idx = (month as usize).saturating_sub(1).min(11);
    if lat >= 34.75 {
        let t = ((lat - 34.75) / (36.10 - 34.75)).clamp(0.0, 1.0);
        CENTRAL_AR[idx] * (1.0 - t) + NORTH_OZARKS[idx] * t
    } else {
        let t = ((34.75 - lat) / (34.75 - 33.20)).clamp(0.0, 1.0);
        CENTRAL_AR[idx] * (1.0 - t) + SOUTH_DELTA[idx] * t
    }
}

fn arkansas_normal_daily_precip_in_for_lat(lat: f64, date: NaiveDate) -> f64 {
    arkansas_normal_monthly_precip_in_for_lat(lat, date.month()) / 30.44
}

/// Official NOAA CPC Oceanic Niño Index (ONI) parser enforcing the validated
/// **5-consecutive-overlapping-season** threshold (±0.5°C) for full El Niño / La Niña
/// classification (distinguishing developing conditions <5 seasons from established episodes).
fn parse_cpc_enso_oni(raw: &str) -> Option<EnsoStatus> {
    let mut rows: Vec<(String, i32, f64)> = Vec::new();
    for line in raw.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 4 {
            continue;
        }
        let seas = parts[0];
        if seas.len() != 3 || !seas.chars().all(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        let Ok(yr) = parts[1].parse::<i32>() else {
            continue;
        };
        let Ok(anom) = parts[3].parse::<f64>() else {
            continue;
        };
        if anom.is_finite() {
            rows.push((seas.to_string(), yr, anom));
        }
    }
    let (seas, yr, oni) = rows.last()?.clone();
    let tail5: Vec<f64> = rows.iter().rev().take(5).map(|x| x.2).collect();
    let consec_nina = tail5.len() == 5 && tail5.iter().all(|&v| v <= -0.5);
    let consec_nino = tail5.len() == 5 && tail5.iter().all(|&v| v >= 0.5);
    let (phase, impact) = if consec_nina {
        (
            "La Niña".to_string(),
            "La Niña (confirmed ≥5 consecutive seasons ≤-0.5°C) often steers the storm track toward the Mid-South/Ohio Valley, favoring milder spells across southern Arkansas alongside active winter/spring storm & severe-weather corridors.".to_string(),
        )
    } else if oni <= -0.5 {
        (
            "La Niña Conditions".to_string(),
            "Developing La Niña conditions (latest ONI ≤-0.5°C, <5 consecutive seasons) lean toward a more active Mid-South/Ohio Valley storm track with milder spells across southern Arkansas.".to_string(),
        )
    } else if consec_nino {
        (
            "El Niño".to_string(),
            "El Niño (confirmed ≥5 consecutive seasons ≥+0.5°C) strengthens the southern subtropical jet stream, often bringing cooler, wetter winter/early-spring periods across Arkansas and suppressing late-season drought.".to_string(),
        )
    } else if oni >= 0.5 {
        (
            "El Niño Conditions".to_string(),
            "Developing El Niño conditions (latest ONI ≥+0.5°C, <5 consecutive seasons) strengthen the southern jet stream, tilting Arkansas toward cooler, wetter late-season periods.".to_string(),
        )
    } else {
        (
            "ENSO-Neutral".to_string(),
            "ENSO-Neutral Pacific temperatures leave Arkansas more sensitive to shorter-range Arctic (AO/NAO), tropical (MJO), and Pacific (PNA) swings rather than a single dominant seasonal jet track.".to_string(),
        )
    };
    Some(EnsoStatus {
        season_label: format!("{} {}", seas, yr),
        oni_c: (oni * 100.0).round() / 100.0,
        phase,
        arkansas_impact: impact,
        flavor: None,
        nino12_c: None,
        nino4_c: None,
        pdo_index: None,
        pdo_phase: None,
    })
}

async fn fetch_cpc_enso_status(client: &Client, cache: &CacheStore) -> EnsoStatus {
    let key = "cpc_enso_oni:v3";
    if let Some(cached) = cache.get_fresh::<EnsoStatus>(key) {
        return cached;
    }
    let oni_fut = async {
        let resp = client
            .get("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt")
            .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .ok()?;
        let txt = resp.error_for_status().ok()?.text().await.ok()?;
        parse_cpc_enso_oni(&txt)
    };
    let (oni_opt, div_opt, pdo_opt) = tokio::join!(
        oni_fut,
        fetch_cpc_enso_diversity(client, cache),
        fetch_ncei_pdo(client, cache),
    );
    if let Some(mut st) = oni_opt {
        if let Some((n12, n4)) = div_opt {
            st.nino12_c = Some(n12);
            st.nino4_c = Some(n4);
            if st.oni_c.abs() >= 0.4 {
                // Sign-aware EP vs CP/Modoki classification — guard against ENSO transition periods where
                // lagging 3-month ONI still carries the opposite sign of weekly Niño 1+2 / Niño 4 anomalies!
                let weekly_mean = 0.5 * (n12 + n4);
                let signs_agree = (st.oni_c > 0.0 && weekly_mean >= -0.15)
                    || (st.oni_c < 0.0 && weekly_mean <= 0.15);
                let signed_diff = if st.oni_c < 0.0 { n4 - n12 } else { n12 - n4 };
                let flavor = if !signs_agree {
                    "Transitioning / Reversing"
                } else if signed_diff >= 0.45 {
                    "Eastern Pacific (EP)"
                } else if signed_diff <= -0.45 {
                    "Central Pacific (CP / Modoki)"
                } else {
                    "Basin-Wide / Mixed"
                }
                .to_string();
                st.flavor = Some(flavor.clone());
                st.arkansas_impact.push_str(&format!(
                    " Pacific flavor: {} (Niño 1+2 {:+.2}°C vs Niño 4 {:+.2}°C).",
                    flavor, n12, n4
                ));
            }
        }
        if let Some((pdo_val, pdo_phase, _)) = pdo_opt {
            st.pdo_index = Some((pdo_val * 100.0).round() / 100.0);
            st.pdo_phase = Some(pdo_phase);
        }
        cache.set(key, &st, 86_400);
        return st;
    }
    cache.get_stale::<EnsoStatus>(key).unwrap_or_else(|| EnsoStatus {
        season_label: "Latest".into(),
        oni_c: 0.0,
        phase: "ENSO-Neutral".into(),
        arkansas_impact: "Pacific ENSO index temporarily unavailable; rely on ensemble temperature and precipitation spreads.".into(),
        flavor: None,
        nino12_c: None,
        nino4_c: None,
        pdo_index: None,
        pdo_phase: None,
    })
}

async fn query_cpc_point_verdict(
    client: &Client,
    service: &str,
    layer: u8,
    fallback_valid: &str,
) -> CpcVerdict {
    query_cpc_point_verdict_at(client, service, layer, 34.75, -92.29, fallback_valid).await
}

static CPC_VERDICT_MEM_CACHE: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, (std::time::Instant, CpcVerdict)>>,
> = std::sync::OnceLock::new();

async fn query_cpc_point_verdict_at(
    client: &Client,
    service: &str,
    layer: u8,
    lat: f64,
    lon: f64,
    fallback_valid: &str,
) -> CpcVerdict {
    let mem_key = format!("{}:{}:{:.1}:{:.1}", service, layer, lat, lon);
    let cache_map = CPC_VERDICT_MEM_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(guard) = cache_map.lock() {
        if let Some((ts, cached)) = guard.get(&mem_key) {
            if ts.elapsed() < Duration::from_secs(3600) {
                return cached.clone();
            }
        }
    }
    let url = format!(
        "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/{}/MapServer/{}/query?geometry={:.4},{:.4}&geometryType=esriGeometryPoint&inSR=4326&spatialRel=esriSpatialRelIntersects&outFields=*&returnGeometry=false&f=json",
        service, layer, lon, lat
    );
    if let Ok(resp) = client
        .get(&url)
        .header("User-Agent", "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)")
        .timeout(Duration::from_secs(8))
        .send()
        .await
    {
        if let Ok(ok_r) = resp.error_for_status() {
            if let Ok(val) = ok_r.json::<Value>().await {
                if let Some(attrs) = val
                    .get("features")
                    .and_then(|f| f.as_array())
                    .and_then(|a| a.first())
                    .and_then(|f| f.get("attributes"))
                {
                    let raw_cat = attrs
                        .get("cat")
                        .and_then(|v| v.as_str())
                        .unwrap_or("EC")
                        .trim();
                    let category = match raw_cat.to_uppercase().as_str() {
                        "ABOVE" => "Above Normal".to_string(),
                        "BELOW" => "Below Normal".to_string(),
                        "NORMAL" => "Near Normal".to_string(),
                        _ => "Equal Chances".to_string(),
                    };
                    let prob = attrs
                        .get("prob")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(33.0)
                        .clamp(33.0, 90.0)
                        .round() as u8;
                    let valid_label = attrs
                        .get("valid_seas")
                        .and_then(|v| v.as_str())
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            let s_ms = attrs.get("start_date").and_then(|v| v.as_i64())?;
                            let e_ms = attrs.get("end_date").and_then(|v| v.as_i64())?;
                            let sd = chrono::DateTime::from_timestamp_millis(s_ms)?.date_naive();
                            let ed = chrono::DateTime::from_timestamp_millis(e_ms)?.date_naive();
                            if sd.month() == ed.month() {
                                Some(format!("{} {}–{}", sd.format("%b"), sd.day(), ed.day()))
                            } else {
                                Some(format!(
                                    "{} {} – {} {}",
                                    sd.format("%b"),
                                    sd.day(),
                                    ed.format("%b"),
                                    ed.day()
                                ))
                            }
                        })
                        .unwrap_or_else(|| fallback_valid.to_string());
                    let verdict = CpcVerdict {
                        valid_label,
                        category,
                        probability_pct: prob,
                    };
                    if let Ok(mut guard) = cache_map.lock() {
                        if guard.len() > 256 {
                            guard.clear();
                        }
                        guard.insert(mem_key, (std::time::Instant::now(), verdict.clone()));
                    }
                    return verdict;
                }
            }
        }
    }
    // Fall back to stale cached verdict if available; never fabricate "Equal Chances (33%)" on outage
    if let Ok(guard) = cache_map.lock() {
        if let Some((_, stale)) = guard.get(&mem_key) {
            return stale.clone();
        }
    }
    CpcVerdict {
        valid_label: fallback_valid.to_string(),
        category: "Temporarily Unavailable".to_string(),
        probability_pct: 0,
    }
}

async fn fetch_open_meteo_seasonal_model(
    client: &Client,
    cache: &CacheStore,
    model: &str,
    forecast_days: u16,
    ttl_secs: i64,
) -> Option<Value> {
    let key = format!("seasonal_{}:v2", model);
    if let Some(cached) = cache.get_fresh::<Value>(&key) {
        return Some(cached);
    }
    if rate_limit::check_or_err("open_meteo").is_err() {
        return cache.get_stale::<Value>(&key);
    }
    // 3 Arkansas regional anchors: North AR (Fayetteville), Central AR (Little Rock), South AR (El Dorado)
    let url = format!(
        "https://seasonal-api.open-meteo.com/v1/seasonal?latitude=36.06,34.75,33.21&longitude=-94.16,-92.29,-92.67&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&models={}&temperature_unit=fahrenheit&precipitation_unit=inch&timezone=America%2FChicago&forecast_days={}",
        model, forecast_days
    );
    match client.get(&url).timeout(Duration::from_secs(15)).send().await {
        Ok(resp) => match rate_limit::check_response("open_meteo", resp, 600, 43_200) {
            Ok(ok_r) => match ok_r.error_for_status() {
                Ok(v) => match v.json::<Value>().await {
                    Ok(j) => {
                        cache.set(&key, &j, ttl_secs);
                        Some(j)
                    }
                    Err(e) => {
                        warn!("Open-Meteo seasonal {} JSON parse error: {}", model, e);
                        cache.get_stale::<Value>(&key)
                    }
                },
                Err(e) => {
                    warn!("Open-Meteo seasonal {} HTTP error: {}", model, e);
                    cache.get_stale::<Value>(&key)
                }
            },
            Err(_) => cache.get_stale::<Value>(&key),
        },
        Err(e) => {
            warn!("Open-Meteo seasonal {} network error: {}", model, e);
            cache.get_stale::<Value>(&key)
        }
    }
}

#[derive(Debug, Clone, Default)]
struct SeasonalSliceStats {
    members: usize,
    temp_anom_f: f64,
    has_temp_anom: bool,
    avg_high_f: f64,
    avg_low_f: f64,
    norm_high_f: f64,
    norm_low_f: f64,
    total_precip_in: f64,
    precip_anom_pct: f64,
    has_precip_anom: bool,
    prob_above_temp: u8,
    prob_near_temp: u8,
    prob_below_temp: u8,
    prob_above_precip: u8,
    prob_near_precip: u8,
    prob_below_precip: u8,
}

fn evaluate_seasonal_entry_window(
    entry: &Value,
    lat: f64,
    day_start: usize,
    day_end: usize,
) -> Option<SeasonalSliceStats> {
    let daily = entry.get("daily")?.as_object()?;
    let times = daily.get("time")?.as_array()?;
    let end = day_end.min(times.len());
    if day_start >= end {
        return None;
    }

    let mut max_keys: Vec<&String> = daily
        .keys()
        .filter(|k| k.starts_with("temperature_2m_max"))
        .collect();
    let mut min_keys: Vec<&String> = daily
        .keys()
        .filter(|k| k.starts_with("temperature_2m_min"))
        .collect();
    let mut pcp_keys: Vec<&String> = daily
        .keys()
        .filter(|k| k.starts_with("precipitation_sum"))
        .collect();
    max_keys.sort();
    min_keys.sort();
    pcp_keys.sort();

    if max_keys.is_empty() || min_keys.is_empty() {
        return None;
    }

    let mut dates = Vec::new();
    let mut norm_hi_sum = 0.0_f64;
    let mut norm_lo_sum = 0.0_f64;
    let mut norm_pcp_sum = 0.0_f64;
    for idx in day_start..end {
        let Some(ds) = times.get(idx).and_then(|v| v.as_str()) else {
            continue;
        };
        let Ok(d) = NaiveDate::parse_from_str(ds, "%Y-%m-%d") else {
            continue;
        };
        let (nh, nl) = arkansas_normal_temps(lat, d);
        dates.push((idx, nh as f64, nl as f64));
        norm_hi_sum += nh as f64;
        norm_lo_sum += nl as f64;
        norm_pcp_sum += arkansas_normal_daily_precip_in_for_lat(lat, d);
    }
    if dates.is_empty() {
        return None;
    }
    let nd = dates.len() as f64;
    let norm_high = norm_hi_sum / nd;
    let norm_low = norm_lo_sum / nd;
    let norm_mean = 0.5 * (norm_high + norm_low);

    let m_count = max_keys.len().min(min_keys.len());
    let mut member_temp_anoms = Vec::with_capacity(m_count);
    let mut member_hi_means = Vec::with_capacity(m_count);
    let mut member_lo_means = Vec::with_capacity(m_count);
    let mut above_t = 0usize;
    let mut below_t = 0usize;

    for mi in 0..m_count {
        let Some(hi_arr) = daily.get(max_keys[mi]).and_then(|v| v.as_array()) else {
            continue;
        };
        let Some(lo_arr) = daily.get(min_keys[mi]).and_then(|v| v.as_array()) else {
            continue;
        };
        let mut s_hi = 0.0_f64;
        let mut s_lo = 0.0_f64;
        let mut valid_n = 0usize;
        for &(idx, _, _) in &dates {
            if let (Some(h), Some(l)) = (
                hi_arr.get(idx).and_then(|v| v.as_f64()).filter(|v| v.is_finite()),
                lo_arr.get(idx).and_then(|v| v.as_f64()).filter(|v| v.is_finite()),
            ) {
                s_hi += h;
                s_lo += l;
                valid_n += 1;
            }
        }
        if valid_n >= (dates.len() / 2).max(1) {
            let mh = s_hi / valid_n as f64;
            let ml = s_lo / valid_n as f64;
            let anom = 0.5 * (mh + ml) - norm_mean;
            let mid_month = times
                .get(dates[dates.len() / 2].0)
                .and_then(|v| v.as_str())
                .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
                .map(|d| d.month())
                .unwrap_or(6);
            let s_thresh = arkansas_temp_tercile_halfwidth_f(mid_month, dates.len());
            member_hi_means.push(mh);
            member_lo_means.push(ml);
            member_temp_anoms.push(anom);
            if anom >= s_thresh {
                above_t += 1;
            } else if anom <= -s_thresh {
                below_t += 1;
            }
        }
    }
    if member_temp_anoms.is_empty() {
        return None;
    }

    let mut member_pcps = Vec::with_capacity(pcp_keys.len());
    let mut above_p = 0usize;
    let mut below_p = 0usize;
    for pk in &pcp_keys {
        let Some(p_arr) = daily.get(*pk).and_then(|v| v.as_array()) else {
            continue;
        };
        let mut s_p = 0.0_f64;
        let mut valid_n = 0usize;
        for &(idx, _, _) in &dates {
            if let Some(p) = p_arr.get(idx).and_then(|v| v.as_f64()).filter(|v| v.is_finite()) {
                s_p += p.max(0.0);
                valid_n += 1;
            }
        }
        if valid_n >= (dates.len() / 2).max(1) {
            let scaled = s_p * (nd / valid_n as f64);
            member_pcps.push(scaled);
            let ratio = scaled / norm_pcp_sum.max(0.1);
            // Right-skewed Gamma-consistent seasonal precip terciles
            if ratio >= 1.18 {
                above_p += 1;
            } else if ratio <= 0.80 {
                below_p += 1;
            }
        }
    }

    let tm = member_temp_anoms.len() as f64;
    let mean_anom = member_temp_anoms.iter().sum::<f64>() / tm;
    let mean_hi = member_hi_means.iter().sum::<f64>() / tm;
    let mean_lo = member_lo_means.iter().sum::<f64>() / tm;

    let (mean_pcp, pcp_anom_pct, prob_ab_p, prob_bl_p) = if !member_pcps.is_empty() {
        let pm = member_pcps.len() as f64;
        let mp = member_pcps.iter().sum::<f64>() / pm;
        let pa = ((mp - norm_pcp_sum) / norm_pcp_sum.max(0.1)) * 100.0;
        (
            mp,
            pa.clamp(-75.0, 120.0),
            ((above_p as f64 / pm) * 100.0).round() as u8,
            ((below_p as f64 / pm) * 100.0).round() as u8,
        )
    } else {
        (norm_pcp_sum, 0.0, 33, 33)
    };

    let p_ab_t = ((above_t as f64 / tm) * 100.0).round() as u8;
    let p_bl_t = ((below_t as f64 / tm) * 100.0).round() as u8;
    let p_nr_t = 100u8.saturating_sub(p_ab_t.saturating_add(p_bl_t));
    let p_nr_p = 100u8.saturating_sub(prob_ab_p.saturating_add(prob_bl_p));
    Some(SeasonalSliceStats {
        members: member_temp_anoms.len(),
        temp_anom_f: (mean_anom * 10.0).round() / 10.0,
        has_temp_anom: true,
        avg_high_f: mean_hi,
        avg_low_f: mean_lo,
        norm_high_f: norm_high,
        norm_low_f: norm_low,
        total_precip_in: (mean_pcp * 100.0).round() / 100.0,
        precip_anom_pct: pcp_anom_pct.round(),
        has_precip_anom: !member_pcps.is_empty(),
        prob_above_temp: p_ab_t,
        prob_near_temp: p_nr_t,
        prob_below_temp: p_bl_t,
        prob_above_precip: prob_ab_p,
        prob_near_precip: p_nr_p,
        prob_below_precip: prob_bl_p,
    })
}

fn blend_seasonal_stats(a: Option<SeasonalSliceStats>, wa: f64, b: Option<SeasonalSliceStats>, wb: f64) -> Option<SeasonalSliceStats> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let ws = wa + wb;
            let mix = |vx: f64, vy: f64| (vx * wa + vy * wb) / ws;
            let norm3 = |ab: f64, nr: f64, bl: f64| -> (u8, u8, u8) {
                let s = (ab + nr + bl).max(1.0);
                let a_u = ((ab * 100.0 / s).round() as i32).clamp(0, 100) as u8;
                let b_u = ((bl * 100.0 / s).round() as i32).clamp(0, 100 - a_u as i32) as u8;
                let n_u = 100u8.saturating_sub(a_u.saturating_add(b_u));
                (a_u, n_u, b_u)
            };
            // Never dilute real anomalies with missing None -> 0.0°F/0% placeholders!
            let (temp_anom, avg_hi, avg_lo, has_t) = match (x.has_temp_anom, y.has_temp_anom) {
                (true, true) => (mix(x.temp_anom_f, y.temp_anom_f), mix(x.avg_high_f, y.avg_high_f), mix(x.avg_low_f, y.avg_low_f), true),
                (true, false) => (x.temp_anom_f, x.avg_high_f, x.avg_low_f, true),
                (false, true) => (y.temp_anom_f, y.avg_high_f, y.avg_low_f, true),
                (false, false) => (0.0, mix(x.norm_high_f, y.norm_high_f), mix(x.norm_low_f, y.norm_low_f), false),
            };
            let (pcp_anom, tot_pcp, has_p) = match (x.has_precip_anom, y.has_precip_anom) {
                (true, true) => (mix(x.precip_anom_pct, y.precip_anom_pct), mix(x.total_precip_in, y.total_precip_in), true),
                (true, false) => (x.precip_anom_pct, x.total_precip_in, true),
                (false, true) => (y.precip_anom_pct, y.total_precip_in, true),
                (false, false) => (0.0, mix(x.total_precip_in, y.total_precip_in), false),
            };
            let (t_ab, t_nr, t_bl) = norm3(
                mix(x.prob_above_temp as f64, y.prob_above_temp as f64),
                mix(x.prob_near_temp as f64, y.prob_near_temp as f64),
                mix(x.prob_below_temp as f64, y.prob_below_temp as f64),
            );
            let (p_ab, p_nr, p_bl) = norm3(
                mix(x.prob_above_precip as f64, y.prob_above_precip as f64),
                mix(x.prob_near_precip as f64, y.prob_near_precip as f64),
                mix(x.prob_below_precip as f64, y.prob_below_precip as f64),
            );
            Some(SeasonalSliceStats {
                members: x.members + y.members,
                temp_anom_f: (temp_anom * 10.0).round() / 10.0,
                has_temp_anom: has_t,
                avg_high_f: avg_hi,
                avg_low_f: avg_lo,
                norm_high_f: mix(x.norm_high_f, y.norm_high_f),
                norm_low_f: mix(x.norm_low_f, y.norm_low_f),
                total_precip_in: (tot_pcp * 100.0).round() / 100.0,
                precip_anom_pct: pcp_anom.round(),
                has_precip_anom: has_p,
                prob_above_temp: t_ab,
                prob_near_temp: t_nr,
                prob_below_temp: t_bl,
                prob_above_precip: p_ab,
                prob_near_precip: p_nr,
                prob_below_precip: p_bl,
            })
        }
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// Unifies seasonal headline verdicts 1-to-1 with NOAA CPC / `SeasonalOutlookView.tsx` tercile rules.
fn classify_temp_verdict(prob_above: u8, prob_near: u8, prob_below: u8) -> String {
    let v = tercile_to_cpc_verdict(prob_above, prob_near, prob_below, String::new());
    match v.category.as_str() {
        "Above Normal" => format!("Above Normal ({}%)", v.probability_pct),
        "Below Normal" => format!("Below Normal ({}%)", v.probability_pct),
        "Near Normal" => format!("Near Normal ({}%)", v.probability_pct),
        _ => "Equal Chances".into(),
    }
}

fn classify_precip_verdict(prob_above: u8, prob_near: u8, prob_below: u8) -> String {
    let v = tercile_to_cpc_verdict(prob_above, prob_near, prob_below, String::new());
    match v.category.as_str() {
        "Above Normal" => format!("Above Normal ({}%)", v.probability_pct),
        "Below Normal" => format!("Below Normal ({}%)", v.probability_pct),
        "Near Normal" => format!("Near Normal ({}%)", v.probability_pct),
        _ => "Equal Chances".into(),
    }
}

/// Builds the 1-Month (ECMWF EC46 + SEAS5 + CPC) and 3-Month Seasonal (ECMWF SEAS5 + CPC + ENSO) outlook for Arkansas.
pub async fn build_seasonal_outlook(
    client: &Client,
    cfg: &AppConfig,
    cache: &CacheStore,
    rag: &MeteorologyRag,
    simulate_ai_down: bool,
) -> Result<SeasonalOutlookResponse> {
    let now_utc = Utc::now();
    let (_, updated_at_label, _, _) = compute_update_schedule(now_utc);
    let cache_key = format!("seasonal_outlook:v5:sim{}", if simulate_ai_down { 1 } else { 0 });
    if let Some(mut cached) = cache.get_fresh::<SeasonalOutlookResponse>(&cache_key) {
        refresh_seasonal_cpc_urls(&mut cached);
        return Ok(cached);
    }

    let ct_today = (now_utc + ChronoDuration::hours(solar::us_central_offset_hours_utc(now_utc) as i64)).date_naive();
    let m1_start = ct_today + ChronoDuration::days(1);
    let m1_end = ct_today + ChronoDuration::days(30);
    let m3_end = ct_today + ChronoDuration::days(90);
    let m1_window = format!("{} – {}", m1_start.format("%b %-d"), m1_end.format("%b %-d"));
    let m3_window = format!("{} – {}", m1_start.format("%b %-d"), m3_end.format("%b %-d, %Y"));

    // Fetch hindcast-debiased NOAA NMME (eliminating raw coupled-model climate drift!) concurrently
    // alongside ECMWF EC46/SEAS5, ENSO ONI, and official NOAA CPC outlooks.
    let seasonal_models_fut = async {
        let ec46 = fetch_open_meteo_seasonal_model(client, cache, "ecmwf_ec46", 45, 43_200).await;
        tokio::time::sleep(Duration::from_millis(750)).await;
        let seas5 = fetch_open_meteo_seasonal_model(client, cache, "ecmwf_seas5", 92, 86_400).await;
        (ec46, seas5)
    };
    let nmme_fut = async {
        match crate::services::s3_nwp::fetch_noaa_nmme_snapshot(cache, &cfg.data_dir).await {
            Ok(s) => Some(s),
            Err(_) => crate::services::s3_nwp::get_cached_noaa_nmme(cache),
        }
    };
    let ((ec46_opt, seas5_opt), nmme_opt, enso, cpc_1m_t, cpc_1m_p, cpc_3m_t, cpc_3m_p, week_3_4_outlook) = tokio::join!(
        seasonal_models_fut,
        nmme_fut,
        fetch_cpc_enso_status(client, cache),
        query_cpc_point_verdict(client, "cpc_mthly_temp_outlk", 0, &m1_window),
        query_cpc_point_verdict(client, "cpc_mthly_precip_outlk", 0, &m1_window),
        query_cpc_point_verdict(client, "cpc_sea_temp_outlk", 0, &m3_window),
        query_cpc_point_verdict(client, "cpc_sea_precip_outlk", 0, &m3_window),
        fetch_cpc_week_3_4_outlook(client, cache),
    );

    let ec46_arr = ec46_opt.as_ref().and_then(|v| v.as_array()).filter(|a| a.len() >= 3);
    let seas5_arr = seas5_opt.as_ref().and_then(|v| v.as_array()).filter(|a| a.len() >= 3);

    let region_defs: [(&str, f64, usize); 3] = [
        ("North AR (Ozarks)", 36.06, 0),
        ("Central Arkansas", 34.75, 1),
        ("South AR & Delta", 33.21, 2),
    ];

    let nmme_to_stats = |nm: &crate::services::s3_nwp::NmmeRegionMetrics,
                         rlat: f64,
                         day_s: usize,
                         day_e: usize,
                         n_models: usize|
     -> SeasonalSliceStats {
        let mut norm_hi_s = 0.0_f64;
        let mut norm_lo_s = 0.0_f64;
        let mut norm_pcp_s = 0.0_f64;
        let mut cnt = 0usize;
        for d_off in day_s..day_e {
            let d = ct_today + ChronoDuration::days(d_off as i64);
            let (nh, nl) = arkansas_normal_temps(rlat, d);
            norm_hi_s += nh as f64;
            norm_lo_s += nl as f64;
            norm_pcp_s += arkansas_normal_daily_precip_in_for_lat(rlat, d);
            cnt += 1;
        }
        let nd = cnt.max(1) as f64;
        let nh = norm_hi_s / nd;
        let nl = norm_lo_s / nd;
        let has_t = nm.temp_anomaly_f.is_some();
        let has_p = nm.precip_anomaly_pct.is_some();
        let t_anom = nm.temp_anomaly_f.unwrap_or(0.0);
        let p_anom = nm.precip_anomaly_pct.unwrap_or(0) as f64;
        let tot_pcp = (norm_pcp_s * (1.0 + p_anom / 100.0)).max(0.0);
        SeasonalSliceStats {
            members: n_models * 15,
            temp_anom_f: (t_anom * 10.0).round() / 10.0,
            has_temp_anom: has_t,
            avg_high_f: nh + t_anom,
            avg_low_f: nl + t_anom,
            norm_high_f: nh,
            norm_low_f: nl,
            total_precip_in: (tot_pcp * 10.0).round() / 10.0,
            precip_anom_pct: p_anom,
            has_precip_anom: has_p,
            prob_above_temp: nm.prob_above_temp_pct,
            prob_near_temp: nm.prob_near_temp_pct,
            prob_below_temp: nm.prob_below_temp_pct,
            prob_above_precip: nm.prob_above_precip_pct,
            prob_near_precip: nm.prob_near_precip_pct,
            prob_below_precip: nm.prob_below_precip_pct,
        }
    };

    let build_horizon = |horizon_id: &str,
                         title: &str,
                         window_label: &str,
                         use_ec46: bool,
                         day_end: usize,
                         slices: &[(&str, usize, usize)],
                         cpc_t: CpcVerdict,
                         cpc_p: CpcVerdict,
                         cpc_t_url: &str,
                         cpc_p_url: &str|
     -> SeasonalHorizonOutlook {
        let mut regions = Vec::with_capacity(3);
        let mut center_stat = SeasonalSliceStats::default();
        let mut have_center = false;
        let has_nmme = nmme_opt.is_some();

        for &(rname, rlat, ridx) in &region_defs {
            let s_ec46 = if use_ec46 {
                ec46_arr.and_then(|a| evaluate_seasonal_entry_window(&a[ridx], rlat, 1, day_end))
            } else {
                None
            };
            let s_seas = seas5_arr.and_then(|a| evaluate_seasonal_entry_window(&a[ridx], rlat, 1, day_end));
            let s_ecmwf = if use_ec46 {
                blend_seasonal_stats(s_ec46, 0.70, s_seas, 0.30)
            } else {
                s_seas
            };
            let s_nmme = nmme_opt.as_ref().and_then(|nm| {
                let map = if use_ec46 { &nm.horizon_1m } else { &nm.horizon_3m };
                map.get(rname)
                    .map(|rm| nmme_to_stats(rm, rlat, 1, day_end, nm.model_count.max(4)))
            });
            let blended = if use_ec46 {
                blend_seasonal_stats(s_nmme, 0.55, s_ecmwf, 0.45)
            } else {
                blend_seasonal_stats(s_nmme, 0.75, s_ecmwf, 0.25)
            };
            if let Some(st) = blended {
                if ridx == 1 {
                    center_stat = st.clone();
                    have_center = true;
                }
                regions.push(SeasonalRegionOutlook {
                    region: rname.to_string(),
                    temp_anomaly_f: st.temp_anom_f,
                    precip_anomaly_pct: st.precip_anom_pct as i32,
                    prob_above_temp_pct: st.prob_above_temp,
                    prob_below_temp_pct: st.prob_below_temp,
                    prob_above_precip_pct: st.prob_above_precip,
                    prob_below_precip_pct: st.prob_below_precip,
                });
            }
        }

        let mut months = Vec::with_capacity(slices.len());
        for (sl_i, &(mlabel, s_idx, e_idx)) in slices.iter().enumerate() {
            let s_ec46 = if use_ec46 {
                ec46_arr.and_then(|a| evaluate_seasonal_entry_window(&a[1], 34.75, s_idx, e_idx))
            } else {
                None
            };
            let s_seas = seas5_arr.and_then(|a| evaluate_seasonal_entry_window(&a[1], 34.75, s_idx, e_idx));
            let s_ecmwf = if use_ec46 {
                blend_seasonal_stats(s_ec46, 0.70, s_seas, 0.30)
            } else {
                s_seas
            };
            let s_nmme_slice = nmme_opt.as_ref().and_then(|nm| {
                if use_ec46 {
                    nm.horizon_1m
                        .get("Central Arkansas")
                        .map(|rm| nmme_to_stats(rm, 34.75, s_idx, e_idx, nm.model_count.max(4)))
                } else {
                    nm.monthly_slices.get(sl_i).map(|ms| {
                        let rm = crate::services::s3_nwp::NmmeRegionMetrics {
                            temp_anomaly_f: ms.temp_anomaly_f,
                            precip_anomaly_pct: ms.precip_anomaly_pct,
                            prob_above_temp_pct: ms.prob_above_temp_pct,
                            prob_near_temp_pct: ms.prob_near_temp_pct,
                            prob_below_temp_pct: ms.prob_below_temp_pct,
                            prob_above_precip_pct: ms.prob_above_precip_pct,
                            prob_near_precip_pct: ms.prob_near_precip_pct,
                            prob_below_precip_pct: ms.prob_below_precip_pct,
                        };
                        nmme_to_stats(&rm, 34.75, s_idx, e_idx, nm.model_count.max(4))
                    })
                }
            });
            let blended = if use_ec46 {
                // Weeks 1–2 (`sl_i == 0`): weight ECMWF EC46 80% / NMME 20% to preserve synoptic-wave
                // initial-condition skill; Weeks 3–4 (`sl_i >= 1`): 50% NMME / 50% EC46!
                let (w_nm, w_ec) = if sl_i == 0 { (0.20, 0.80) } else { (0.50, 0.50) };
                blend_seasonal_stats(s_nmme_slice, w_nm, s_ecmwf, w_ec)
            } else {
                blend_seasonal_stats(s_nmme_slice, 0.75, s_ecmwf, 0.25)
            };
            if let Some(st) = blended {
                months.push(SeasonalMonthSlice {
                    month_label: mlabel.to_string(),
                    temp_anomaly_f: st.temp_anom_f,
                    avg_high_f: st.avg_high_f.round() as i32,
                    avg_low_f: st.avg_low_f.round() as i32,
                    normal_high_f: st.norm_high_f.round() as i32,
                    normal_low_f: st.norm_low_f.round() as i32,
                    total_precip_in: st.total_precip_in,
                    precip_anomaly_pct: st.precip_anom_pct as i32,
                    prob_above_temp_pct: st.prob_above_temp,
                    prob_below_temp_pct: st.prob_below_temp,
                    prob_above_precip_pct: st.prob_above_precip,
                    prob_below_precip_pct: st.prob_below_precip,
                });
            }
        }

        let nmme_n = nmme_opt.as_ref().map(|n| n.model_count.max(4)).unwrap_or(5);
        let model_name = if has_nmme && use_ec46 && ec46_arr.is_some() {
            format!("NOAA NMME ({}-Model Hindcast-Debiased) + ECMWF EC46 (51m)", nmme_n)
        } else if has_nmme && !use_ec46 && seas5_arr.is_some() {
            format!("NOAA NMME ({}-Model Hindcast-Debiased) + ECMWF SEAS5 (51m)", nmme_n)
        } else if has_nmme {
            format!("NOAA NMME ({}-Model Hindcast-Debiased Seasonal Ensemble)", nmme_n)
        } else if use_ec46 && ec46_arr.is_some() && seas5_arr.is_some() {
            "ECMWF EC46 (51m) + ECMWF SEAS5 (51m)".to_string()
        } else if use_ec46 && ec46_arr.is_some() {
            "ECMWF EC46 (51-Member Sub-Seasonal)".to_string()
        } else if seas5_arr.is_some() {
            "ECMWF SEAS5 (51-Member Seasonal Climate)".to_string()
        } else {
            "Official NOAA CPC Seasonal Guidance".to_string()
        };

        let (prob_ab_t, prob_bl_t, prob_nr_t) = if have_center {
            (center_stat.prob_above_temp, center_stat.prob_below_temp, center_stat.prob_near_temp)
        } else {
            (33, 33, 34)
        };
        let (prob_ab_p, prob_bl_p, prob_nr_p) = if have_center {
            (center_stat.prob_above_precip, center_stat.prob_below_precip, center_stat.prob_near_precip)
        } else {
            (33, 33, 34)
        };

        let temp_verdict = if have_center {
            classify_temp_verdict(prob_ab_t, prob_nr_t, prob_bl_t)
        } else {
            cpc_t.category.clone()
        };
        let precip_verdict = if have_center {
            classify_precip_verdict(prob_ab_p, prob_nr_p, prob_bl_p)
        } else {
            cpc_p.category.clone()
        };

        let fmt_cpc_label = |v: &CpcVerdict| -> String {
            if v.category == "Equal Chances" || v.probability_pct == 0 {
                v.category.clone()
            } else {
                format!("{} ({}%)", v.category, v.probability_pct)
            }
        };
        let bullets = if have_center {
            vec![
                format!(
                    "Temperature Signal ({}): Heeler {} projects {:+.1}°F vs. Arkansas 30-year normal ({}% warmer / {}% near / {}% cooler); Official NOAA CPC ({}) calls {}.",
                    window_label, model_name, center_stat.temp_anom_f, prob_ab_t, prob_nr_t, prob_bl_t, cpc_t.valid_label, fmt_cpc_label(&cpc_t)
                ),
                format!(
                    "Precipitation Signal: Heeler ensemble averages {:+}% vs. seasonal normal (~{:.1}\" projected in Central AR; {}% wetter / {}% drier); Official NOAA CPC ({}) calls {}.",
                    center_stat.precip_anom_pct as i32, center_stat.total_precip_in, prob_ab_p, prob_bl_p, cpc_p.valid_label, fmt_cpc_label(&cpc_p)
                ),
                format!(
                    "Global Climate Driver: {} (ONI {:+.2}°C for {}) — seasonal outlooks represent broad 30–90 day temperature and rainfall leanings, not day-by-day storms.",
                    enso.phase, enso.oni_c, enso.season_label
                ),
            ]
        } else {
            vec![
                format!(
                    "Temperature Signal ({}): ECMWF climate ensemble is refreshing; Official NOAA CPC ({}) currently calls {}.",
                    window_label, cpc_t.valid_label, fmt_cpc_label(&cpc_t)
                ),
                format!(
                    "Precipitation Signal: Official NOAA CPC ({}) currently calls {} across Arkansas.",
                    cpc_p.valid_label, fmt_cpc_label(&cpc_p)
                ),
                format!(
                    "Global Climate Driver: {} (ONI {:+.2}°C for {}) — seasonal outlooks represent broad 30–90 day temperature and rainfall leanings, not day-by-day storms.",
                    enso.phase, enso.oni_c, enso.season_label
                ),
            ]
        };

        SeasonalHorizonOutlook {
            horizon_id: horizon_id.to_string(),
            title: title.to_string(),
            window_label: window_label.to_string(),
            model_name,
            member_count: center_stat.members as u16,
            temp_anomaly_f: center_stat.temp_anom_f,
            temp_verdict,
            prob_above_temp_pct: prob_ab_t,
            prob_near_temp_pct: prob_nr_t,
            prob_below_temp_pct: prob_bl_t,
            precip_anomaly_pct: center_stat.precip_anom_pct as i32,
            precip_verdict,
            prob_above_precip_pct: prob_ab_p,
            prob_near_precip_pct: prob_nr_p,
            prob_below_precip_pct: prob_bl_p,
            cpc_temp: cpc_t,
            cpc_precip: cpc_p,
            cpc_temp_overlay_url: cpc_t_url.to_string(),
            cpc_precip_overlay_url: cpc_p_url.to_string(),
            regions,
            months,
            bullets,
        }
    };

    let m1_mid_label = format!(
        "First Half ({} – {})",
        m1_start.format("%b %-d"),
        (ct_today + ChronoDuration::days(15)).format("%b %-d")
    );
    let m1_late_label = format!(
        "Second Half ({} – {})",
        (ct_today + ChronoDuration::days(16)).format("%b %-d"),
        m1_end.format("%b %-d")
    );
    let one_month = build_horizon(
        "1m",
        "1-Month Temperature & Precipitation Outlook",
        &m1_window,
        true,
        31,
        &[(&m1_mid_label, 1, 16), (&m1_late_label, 16, 31)],
        cpc_1m_t,
        cpc_1m_p,
        CPC_1M_TEMP_OVERLAY_URL,
        CPC_1M_PRECIP_OVERLAY_URL,
    );

    let mo1_lbl = format!(
        "Month 1 ({} – {})",
        m1_start.format("%b %-d"),
        (ct_today + ChronoDuration::days(30)).format("%b %-d")
    );
    let mo2_lbl = format!(
        "Month 2 ({} – {})",
        (ct_today + ChronoDuration::days(31)).format("%b %-d"),
        (ct_today + ChronoDuration::days(60)).format("%b %-d")
    );
    let mo3_lbl = format!(
        "Month 3 ({} – {})",
        (ct_today + ChronoDuration::days(61)).format("%b %-d"),
        m3_end.format("%b %-d")
    );
    let three_month = build_horizon(
        "3m",
        "3-Month Seasonal Temperature & Precipitation Outlook",
        &m3_window,
        false,
        91,
        &[(&mo1_lbl, 1, 31), (&mo2_lbl, 31, 61), (&mo3_lbl, 61, 91)],
        cpc_3m_t,
        cpc_3m_p,
        CPC_3M_TEMP_OVERLAY_URL,
        CPC_3M_PRECIP_OVERLAY_URL,
    );

    let fmt_cpc_fact = |v: &CpcVerdict| -> String {
        if v.category == "Equal Chances" || v.category == "Temporarily Unavailable" || v.probability_pct == 0 {
            v.category.clone()
        } else {
            format!("{} ({}%)", v.category, v.probability_pct)
        }
    };
    let m1_heeler_str = if one_month.member_count > 0 {
        format!(
            "Heeler {} projects {:+.1}°F temp anomaly ({}% warmer / {}% cooler) and {:+}% precip anomaly",
            one_month.model_name,
            one_month.temp_anomaly_f,
            one_month.prob_above_temp_pct,
            one_month.prob_below_temp_pct,
            one_month.precip_anomaly_pct,
        )
    } else {
        "Heeler ECMWF climate ensemble is refreshing".to_string()
    };
    let m3_heeler_str = if three_month.member_count > 0 {
        format!(
            "Heeler {} projects {:+.1}°F temp anomaly ({}% warmer / {}% cooler) and {:+}% precip anomaly",
            three_month.model_name,
            three_month.temp_anomaly_f,
            three_month.prob_above_temp_pct,
            three_month.prob_below_temp_pct,
            three_month.precip_anomaly_pct,
        )
    } else {
        "Heeler ECMWF SEAS5 climate ensemble is refreshing".to_string()
    };
    let has_nmme = nmme_opt.is_some();
    let has_ec46 = ec46_arr.is_some();
    let has_seas5 = seas5_arr.is_some();
    let m1_ens_label = one_month.model_name.as_str();
    let m3_ens_label = three_month.model_name.as_str();
    let active_feeds_summary = match (has_nmme, has_ec46 || has_seas5) {
        (true, true) => "NOAA NMME + ECMWF EC46/SEAS5",
        (true, false) => "NOAA NMME (hindcast-debiased)",
        (false, true) => "ECMWF EC46/SEAS5",
        (false, false) => "Official NOAA CPC",
    };
    let facts = format!(
        "Arkansas 1-Month Rolling 30-Day ({}) outlook ({}): {}; Official NOAA CPC Calendar Monthly ({}) calls {} Temp and {} Precip. Arkansas 3-Month Rolling 90-Day Seasonal ({}) outlook ({}): {}; Official NOAA CPC Calendar Seasonal ({}) calls {} Temp and {} Precip. Note: our {} seasonal blend anchors to multi-model climate anomalies while NOAA CPC uses fixed calendar months. Current Pacific ENSO phase: {} (ONI {:+.2}°C for {}).",
        one_month.window_label,
        m1_ens_label,
        m1_heeler_str,
        one_month.cpc_temp.valid_label,
        fmt_cpc_fact(&one_month.cpc_temp),
        fmt_cpc_fact(&one_month.cpc_precip),
        three_month.window_label,
        m3_ens_label,
        m3_heeler_str,
        three_month.cpc_temp.valid_label,
        fmt_cpc_fact(&three_month.cpc_temp),
        fmt_cpc_fact(&three_month.cpc_precip),
        active_feeds_summary,
        enso.phase,
        enso.oni_c,
        enso.season_label
    );

    let fallback_briefing = format!(
        "Over the next 30 days ({}), our {} outlook calls {} ({:+.1}°F vs. normal) with {} precipitation ({:+}% vs. normal), compared alongside Official NOAA CPC ({} Temp / {} Precip). Over the full 3-month season ({}), our {} outlook calls {} ({:+.1}°F) with {} precipitation ({:+}%) under {} Pacific conditions (ONI {:+.2}°C).",
        one_month.window_label,
        m1_ens_label,
        one_month.temp_verdict,
        one_month.temp_anomaly_f,
        one_month.precip_verdict,
        one_month.precip_anomaly_pct,
        fmt_cpc_fact(&one_month.cpc_temp),
        fmt_cpc_fact(&one_month.cpc_precip),
        three_month.window_label,
        m3_ens_label,
        three_month.temp_verdict,
        three_month.temp_anomaly_f,
        three_month.precip_verdict,
        three_month.precip_anomaly_pct,
        enso.phase,
        enso.oni_c
    );

    let mut eff_cfg = cfg.clone();
    if simulate_ai_down {
        eff_cfg.force_nws_failover = true;
    }

    let (ai_briefing, ai_active, ai_model_used_opt, source_mode, fallback_reason) = if eff_cfg.force_nws_failover {
        (
            fallback_briefing,
            false,
            None,
            "nws_failover".to_string(),
            Some(format!("Seasonal AI summary in failover mode; displaying full {} & NOAA CPC climate data.", active_feeds_summary)),
        )
    } else {
        let rag_ctx = rag.retrieve_by_keywords(
            &format!("Arkansas seasonal climate ENSO {} NMME EC46 SEAS5 NOAA CPC", enso.phase),
            2,
        );
        let sys_prompt = format!(
            "You are the Lead Meteorologist for Heeler Weather Network covering Arkansas. \
            Write 2 to 3 crisp, conversational, plain-English sentences summarizing the 1-Month and 3-Month seasonal outlook for Arkansas residents. \
            Cover ALL THREE points: (1) how our 1-Month {m1_lbl} outlook compares with the 3-Month {m3_lbl} outlook for Arkansas temperatures and rainfall, \
            (2) how the current Pacific ENSO phase ({phase}, ONI {oni:+.2}°C) shapes the Arkansas storm track, and \
            (3) whether our seasonal ensemble agrees with or leans differently than Official NOAA CPC. \
            Strict rules: Use ONLY the verified models and numbers provided (do not mention a model not listed in the facts). Speak in seasonal odds and broad trends—NEVER invent specific storm dates or snow totals. \
            NEVER repeat raw key=value labels, NEVER start with 'Arkansas 1-Month', and NEVER use bullet lists.\n\
            ARKANSAS SEASONAL CONTEXT:\n{rag_ctx}",
            m1_lbl = m1_ens_label,
            m3_lbl = m3_ens_label,
            phase = enso.phase,
            oni = enso.oni_c,
            rag_ctx = rag_ctx
        );
        match crate::services::ai_analyst::synthesize_chat_briefing(client, &eff_cfg, &sys_prompt, &facts).await {
            Ok((txt, used_model)) => {
                let cleaned = txt.trim().to_string();
                let lc = cleaned.to_ascii_lowercase();
                let mentions_enso = lc.contains("el niño")
                    || lc.contains("el nino")
                    || lc.contains("la niña")
                    || lc.contains("la nina")
                    || lc.contains("enso")
                    || lc.contains("oni");
                let mentions_cpc = lc.contains("cpc") || lc.contains("noaa");
                let looks_like_echo = cleaned.len() < 40
                    || cleaned.starts_with('-')
                    || cleaned.contains("\n- ")
                    || cleaned.starts_with("Arkansas 1-Month (")
                    || (!mentions_enso && !mentions_cpc);
                if looks_like_echo {
                    (
                        fallback_briefing,
                        false,
                        None,
                        "nws_failover".to_string(),
                        Some("Seasonal AI omitted required ENSO/CPC context; displaying verified seasonal summary.".to_string()),
                    )
                } else {
                    (cleaned, true, Some(used_model), "heeler_ai".to_string(), None)
                }
            }
            Err(e) => (
                fallback_briefing,
                false,
                None,
                "nws_failover".to_string(),
                Some(format!("Seasonal AI summary fallback ({}); displaying full {} & NOAA CPC climate data.", e, active_feeds_summary)),
            ),
        }
    };

    let mut models_used = Vec::new();
    if let Some(ref nmme) = nmme_opt {
        models_used.push(format!(
            "NOAA NMME ({}-Model Hindcast-Debiased Multi-Model Ensemble)",
            nmme.model_count.max(nmme.models_used.len()).max(4)
        ));
    }
    if ec46_arr.is_some() {
        models_used.push("ECMWF EC46 (51-Member 45-Day Sub-Seasonal)".into());
    }
    if seas5_arr.is_some() {
        models_used.push("ECMWF SEAS5 (51-Member 92-Day Seasonal)".into());
    }
    models_used.push("Official NOAA CPC 1-Month & 3-Month Outlooks".into());
    models_used.push(format!("NOAA CPC ENSO ONI ({} {:+.2}°C)", enso.phase, enso.oni_c));

    let resp = SeasonalOutlookResponse {
        generated_at: now_utc.to_rfc3339(),
        updated_at_label,
        enso,
        one_month,
        three_month,
        week_3_4_outlook,
        ai_briefing,
        ai_model_used: ai_model_used_opt.clone(),
        model_sources: models_used.join(" + "),
        failover: FailoverMeta {
            source_mode,
            ai_active,
            ai_model: ai_model_used_opt,
            fallback_reason,
            generated_at: now_utc.to_rfc3339(),
            models_used,
        },
    };

    let cpc_unavailable = resp.one_month.cpc_temp.category == "Temporarily Unavailable"
        || resp.three_month.cpc_temp.category == "Temporarily Unavailable";
    let ai_failed = !resp.failover.ai_active && !simulate_ai_down;
    let mut ttl_secs = if has_ec46 && has_seas5 && has_nmme {
        43_200 // Full 12-hour cache when NMME + EC46 + SEAS5 all succeeded
    } else if has_ec46 && has_seas5 {
        14_400 // Both ECMWF models present; retry NMME in 4h
    } else if has_nmme || has_ec46 || has_seas5 {
        1_800 // Partial ensemble cache (e.g. NMME succeeded while Open-Meteo 429'd): retry missing model in 30m
    } else {
        90 // Transient upstream 429/timeout: short 90s cache so it self-heals rapidly!
    };
    if cpc_unavailable || ai_failed {
        ttl_secs = ttl_secs.min(1_800);
    }
    cache.set(&cache_key, &resp, ttl_secs);
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_multiple_holidays_in_6_14_window_without_duplicates() {
        // Dec 25 – Jan 2 spans BOTH Christmas (First Half) AND New Year's Eve/Day (Second Half)
        let dec_jan_window: Vec<NaiveDate> = (0..9)
            .map(|i| NaiveDate::from_ymd_opt(2026, 12, 25).unwrap() + ChronoDuration::days(i))
            .collect();
        let evs = detect_special_events_meta(&dec_jan_window);
        assert_eq!(evs.len(), 2, "Should detect both Christmas and New Year's without dupes");
        assert!(evs[0].0.contains("Christmas"));
        assert!(evs[1].0.contains("New Year"));

        let nov_window: Vec<NaiveDate> = (24..=30)
            .map(|d| NaiveDate::from_ymd_opt(2026, 11, d).unwrap())
            .collect();
        let thx = detect_special_events_meta(&nov_window);
        assert_eq!(thx.len(), 1);
        assert!(thx[0].0.contains("Thanksgiving"));
    }

    #[test]
    fn schedule_and_trend_shift_work() {
        // 2026-12-16 00:45:00Z = 2026-12-15 6:45 PM CST -> cycle 18, next 12:00 AM CST
        let now = chrono::DateTime::parse_from_rfc3339("2026-12-16T00:45:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let (cycle_id, updated, next, _) = compute_update_schedule(now);
        assert_eq!(cycle_id, "2026-12-15-18");
        assert!(updated.contains("CST"));
        assert_eq!(next, "12:00 AM CST");

        let prev = PrevRunSummary {
            cycle_id: "2026-12-15-12".into(),
            avg_high_f: 52.0,
            max_precip_pct: 30,
            max_frozen_pct: 5,
        };
        let shift = compute_trend_shift(Some(&prev), 48.0, 50);
        assert_eq!(shift.direction, "cooler");
        assert!(shift.label.contains("cooler") && shift.label.contains("wetter"));
    }

    #[test]
    fn parses_cpc_gefs_teleconnection_csv_cleanly() {
        let sample = "lead,member,time,pna_index,valid_time\n\
            0,0,2026-12-15,0.20,2026-12-15\n\
            0,1,2026-12-15,0.40,2026-12-15\n\
            8,0,2026-12-15,0.80,2026-12-23\n\
            10,1,2026-12-15,1.20,2026-12-25\n";
        let idx = parse_cpc_gefs_teleconnection_csv("PNA", "Pacific-North American (PNA)", sample)
            .expect("parsed PNA");
        assert_eq!(idx.phase, "Positive");
        assert!((idx.current_value - 0.30).abs() < 0.01);
        assert!((idx.day_8_14_mean - 1.00).abs() < 0.01);
        assert!(idx.arkansas_impact.contains("Arkansas"));
    }

    #[test]
    fn snow_anchors_cover_all_arkansas_regions() {
        assert_eq!(AR_SNOW_ANCHORS.len(), 26);
        assert!(AR_SNOW_ANCHORS.iter().any(|(n, _, _, _)| *n == "Fayetteville"));
        assert!(AR_SNOW_ANCHORS.iter().any(|(n, _, _, _)| *n == "Little Rock"));
        assert!(AR_SNOW_ANCHORS.iter().any(|(n, _, _, _)| *n == "Jonesboro"));
        assert!(AR_SNOW_ANCHORS.iter().any(|(n, _, _, _)| *n == "El Dorado"));
        for &(_, lat, lon, _) in AR_SNOW_ANCHORS {
            assert!((33.0..=36.6).contains(&lat));
            assert!((-94.6..=-89.7).contains(&lon));
        }

        // Oct 1 - Mar 31 always shows; outside that window requires strong snow signal (>=30% dusting or >=15% >=1")
        assert!(should_show_snow_potential(true, 0, 0));
        assert!(!should_show_snow_potential(false, 25, 10));
        assert!(should_show_snow_potential(false, 30, 8));
        assert!(should_show_snow_potential(false, 22, 15));
    }

    #[test]
    fn parses_cpc_enso_oni_and_classifies_seasonal_verdicts() {
        let sample_dev = " SEAS    YR   TOTAL   ANOM\n\
                       ASO  2026   26.10  -0.62\n\
                       SON  2026   25.95  -0.78\n";
        let st_dev = parse_cpc_enso_oni(sample_dev).expect("parsed developing ONI");
        assert_eq!(st_dev.season_label, "SON 2026");
        assert!((st_dev.oni_c - (-0.78)).abs() < 0.001);
        assert_eq!(st_dev.phase, "La Niña Conditions");
        assert!(st_dev.arkansas_impact.contains("Arkansas"));

        let sample_full = " SEAS    YR   TOTAL   ANOM\n\
                       JJA  2026   26.20  -0.55\n\
                       JAS  2026   26.15  -0.60\n\
                       ASO  2026   26.10  -0.62\n\
                       SON  2026   25.95  -0.78\n\
                       OND  2026   25.85  -0.82\n";
        let st = parse_cpc_enso_oni(sample_full).expect("parsed 5-season ONI");
        assert_eq!(st.phase, "La Niña");

        // Verify NOAA PSL ROMI -> Wheeler-Hendon MJO phase rotation (RMM1=PC2, RMM2=-PC1) + QBO-E modulation
        let romi_sample = "2026 12 16  0  -1.10  0.40  1.17\n";
        let mjo = parse_psl_romi_mjo(romi_sample, 12, Some(-14.2)).expect("parsed ROMI");
        // RMM1=0.40, RMM2=+1.10 -> ~70° -> Phase 6
        assert_eq!(mjo.phase, "Phase 6");
        assert!((mjo.current_value - 1.17).abs() < 0.01);
        assert!(
            mjo.arkansas_impact.contains("Easterly 50 hPa QBO"),
            "Expected Easterly QBO-MJO modulation note: {}",
            mjo.arkansas_impact
        );
        // Warm-season BSISO note
        let bsiso = parse_psl_romi_mjo(romi_sample, 7, None).expect("parsed summer ROMI");
        assert!(bsiso.arkansas_impact.contains("BSISO"));

        // Verify monthly table parser (QBO / PDO) ignores -999 missing sentinels
        let qbo_sample = "2025 -12.4 -14.1 -15.0 -13.2 -999.0 -999.0 -999.0 -999.0 -999.0 -999.0 -999.0 -999.0\n";
        let (q_yr, q_mo, q_val) = parse_latest_monthly_table_val(qbo_sample, 90.0).expect("parsed QBO");
        assert_eq!((q_yr, q_mo), (2025, 4));
        assert!((q_val + 13.2).abs() < 1e-6);

        // Verify 3-zone Arkansas precipitation normals (South AR wetter in Jan, Ozarks wetter in May)
        let jan_ozarks = arkansas_normal_monthly_precip_in_for_lat(36.1, 1);
        let jan_south = arkansas_normal_monthly_precip_in_for_lat(33.2, 1);
        assert!(jan_south > jan_ozarks + 1.5, "South AR Jan normal ({}) must exceed Ozarks ({})", jan_south, jan_ozarks);
        let may_ozarks = arkansas_normal_monthly_precip_in_for_lat(36.1, 5);
        let may_south = arkansas_normal_monthly_precip_in_for_lat(33.2, 5);
        assert!(may_ozarks > may_south + 0.5, "Ozarks May normal ({}) must exceed South AR ({})", may_ozarks, may_south);

        // Verify live official BoM Wheeler-Hendon RMM parser + Kiladis et al. (2014) ROMI decoupling cross-check
        let bom_sample = "2026 12 19 0.6209 -0.9852 3 1.1646 Gottschalk10_method:_OLR_&_ACCESS_wind\n";
        let rmm = parse_bom_rmm_mjo(bom_sample, 12, Some((6, 0.38))).expect("parsed BoM RMM");
        assert_eq!(rmm.phase, "Phase 3");
        assert!((rmm.current_value - 1.16).abs() < 0.01);
        assert!(
            rmm.arkansas_impact.contains("NOAA ROMI"),
            "Expected Kiladis convective-decoupling note when RMM>=1.0 & ROMI<0.80: {}",
            rmm.arkansas_impact
        );

        // Verify embedded 30-year ECMWF ERA5 (1991-2020) 100/150 hPa PCH climatology table
        let (m100_jan, s100_jan, m150_jan, s150_jan) = pch_climo_for_doy(15);
        let (m100_jul, s100_jul, _, _) = pch_climo_for_doy(196);
        assert!(m100_jan > 15_000.0 && m100_jan < 15_600.0);
        assert!(m150_jan > 12_400.0 && m150_jan < 13_200.0);
        assert!(s100_jan > 120.0 && s150_jan > 80.0, "Winter PCH std dev should be large");
        assert!(m100_jul > m100_jan + 900.0 && s100_jul < 60.0, "Summer PCH should be higher with low variance");

        // Verify temporal scaling of tercile half-widths: 90d < 30d < 7d < 5d
        let h5 = arkansas_temp_tercile_halfwidth_f(1, 5);
        let h7 = arkansas_temp_tercile_halfwidth_f(1, 7);
        let h30 = arkansas_temp_tercile_halfwidth_f(1, 30);
        let h90 = arkansas_temp_tercile_halfwidth_f(1, 90);
        assert!(h5 > h7 && h7 > h30 && h30 > h90, "expected strict temporal variance scaling: {} > {} > {} > {}", h5, h7, h30, h90);

        assert!(classify_temp_verdict(60, 25, 15).starts_with("Above Normal"));
        assert!(classify_temp_verdict(12, 30, 58).starts_with("Below Normal"));
        assert_eq!(classify_temp_verdict(35, 34, 31), "Equal Chances");
        assert!(classify_precip_verdict(56, 24, 20).starts_with("Above Normal"));
        assert!(classify_precip_verdict(15, 27, 58).starts_with("Below Normal"));
        assert_eq!(classify_precip_verdict(35, 33, 32), "Equal Chances");

        let v_ab = tercile_to_cpc_verdict(58, 24, 18, "Dec 26–30".into());
        assert_eq!(v_ab.category, "Above Normal");
        assert_eq!(v_ab.probability_pct, 58);

        let v_ec = tercile_to_cpc_verdict(34, 33, 33, "Dec 26–30".into());
        assert_eq!(v_ec.category, "Equal Chances");
        assert_eq!(v_ec.probability_pct, 33);
    }

    #[test]
    fn long_range_bad_claim_is_utf8_safe_and_catches_temperature_hallucinations() {
        // Multi-byte UTF-8 prefixes (`≤`, `≥`, `≈`, `−`, `“`) previously panicked via byte-slicing `&tok[1..]`!
        let utf8_cases = [
            "Cold lows ≤32°F possible if arctic air deepens.",
            "Afternoon highs ≥70°F unlikely during this window.",
            "Temperatures stay ≈60°F across central Arkansas.",
            "Wind chills near −5°F are NOT supported in this mild pattern.",
            "Models cluster around “55-68°F” with moderate spread.",
        ];
        for s in utf8_cases {
            // Must NEVER panic on multi-byte UTF-8 punctuation
            let _ = is_long_range_bad_claim(s, 10, 38, 72, 28);
        }
        // Negative/absurd out-of-envelope claims MUST be caught (`max_high_p90 = 72`, `min_low_p10 = 28`)
        assert!(is_long_range_bad_claim("Highs around 95°F will roast Arkansas.", 0, 42, 72, 28));
        assert!(is_long_range_bad_claim("Average temperatures near 92°F through Friday.", 0, 42, 72, 28));
        assert!(is_long_range_bad_claim("Lows around −5°F plunge across the Ozarks.", 0, 42, 72, 28));
        // Honest within-envelope temperature & anomaly delta MUST pass
        assert!(!is_long_range_bad_claim("Highs near 62–68°F with lows in the upper 30s to 40s.", 0, 38, 72, 28));
        assert!(!is_long_range_bad_claim("Temperatures average +6°F above normal through the period.", 0, 38, 72, 28));
        // Snow hallucination when max_frozen_win < 5% MUST be rejected
        assert!(is_long_range_bad_claim("Accumulating snow and blizzard conditions likely.", 0, 42, 72, 28));
        // Words containing "low" ("lows", "below", "flow") MUST NOT disable winter/arctic hallucination checks!
        assert!(is_long_range_bad_claim("Heavy snow is expected with overnight lows in the 40s.", 0, 42, 72, 28));
        assert!(is_long_range_bad_claim("An arctic blast pushes temperatures below normal with lows near 45°F.", 0, 45, 72, 34));
        // Explicit negation phrases ("low risk", "low chance") MUST still pass
        assert!(!is_long_range_bad_claim("There is a low risk of snow with lows in the upper 30s.", 0, 38, 72, 28));
        // Compound-sentence bypass & 1..=17°F extreme-cold hallucinations MUST be caught
        assert!(is_long_range_bad_claim("Low risk of rain early. Heavy snow and an arctic blast arrive next week.", 0, 42, 72, 28));
        assert!(is_long_range_bad_claim("Overnight lows plunge to 12°F across northern Arkansas.", 0, 45, 75, 36));
    }

    #[test]
    fn parses_cpc_qbo_u50_wksst_and_utf8_truncation_cleanly() {
        // Real NOAA CPC 50 hPa qbo.u50.index format (including abutted 7-char -999.90 sentinel)
        let qbo_raw = "\
         50 MB ZONAL WIND INDEX\n\
         ORIGINAL DATA\n\
         2025  15.10  14.80  13.20  10.00   6.50   2.10  -3.40  -9.20 -15.10 -18.40 -19.00 -17.50\n\
         2026 -14.20 -10.50  -6.00  -1.20   3.40   7.80  10.20  11.90  12.40  12.60  12.76-999.90\n\
         STANDARDIZED DATA\n\
         2026  -1.20  -0.90  -0.50  -0.10   0.30   0.70   0.90   1.00   1.10   1.10   1.12-999.90\n";
        let (yr, mo, val) = parse_cpc_qbo_u50(qbo_raw).expect("parsed CPC 50 hPa QBO");
        assert_eq!((yr, mo), (2026, 11));
        assert!((val - 12.76).abs() < 1e-6);

        // Real NOAA CPC wksst9120.for fixed-width columns: [19..23] Niño 1+2, [58..62] Niño 4
        let wksst_raw = concat!(
            " Weekly SST data starts week centered on 3Jan1990\n",
            " Week          Nino1+2     Nino3     Nino34     Nino4\n",
            " 16DEC2026     27.1-0.7     25.0-0.9     26.1-0.6     28.4-0.3\n",
            " 23DEC2026     28.4 5.2     30.1 4.9     30.2 3.6     29.7 1.4\n",
        );
        let (n12, n4) = parse_cpc_wksst_latest(wksst_raw).expect("parsed wksst9120.for");
        assert!((n12 - 5.2).abs() < 1e-6, "got n12={}", n12);
        assert!((n4 - 1.4).abs() < 1e-6, "got n4={}", n4);

        // Multi-byte UTF-8 boundary truncation must never panic
        let utf8_text = "El Niño — warm central Pacific waters favor an active subtropical jet across Arkansas. Above-normal rain likely.";
        for lim in 5..=30 {
            let t = truncate_utf8_sentence(utf8_text, lim);
            assert!(t.len() <= lim + 3); // char-boundary safe
        }
    }
}
