use crate::cache::{AdaptiveCalibration, CacheStore};
use crate::config::{domain_locations, LocationSpec};
use crate::models::{
    ArrivalQuantileWindow, CsgdRainfallOdds, CurrentConditions, DailyForecast,
    HazardArrivalTimings, HourlyForecast, ModelBiasEntry, PrecipPoint, SeverePoint,
    SevereSummaryCard,
};
use crate::services::nws::{degrees_to_cardinal, NwsObs};
use crate::services::rate_limit;
use crate::services::solar;
use crate::services::spc::{evaluate_point, SpcBundle};
use anyhow::{anyhow, Result};
use chrono::{NaiveDate, NaiveDateTime, Utc};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

/// 10 non-redundant deterministic models (High-Res 3km CONUS HRRR + RRFS + 2.5km NBM + 9km ECMWF IFS + Dual-AI).
pub const ENSEMBLE_MODELS: [&str; 10] = [
    "gfs_seamless",         // NOAA GFS Global (index 0 for ML-MOS reference)
    "ncep_nbm_conus",       // NOAA National Blend of Models 2.5km (index 1 for ML-MOS reference)
    "gfs_hrrr",             // Standalone NOAA HRRR 3km CONUS (0-61h!)
    "ncep_rrfs_conus",      // Standalone NOAA RRFS 3km CONUS (0-91h!)
    "ncep_aigfs025",        // NOAA Operational AI-GFS 0.25° (precip & Days 4-7)
    "ecmwf_ifs",            // ECMWF IFS Operational 9km Physics!
    "ecmwf_aifs025_single", // ECMWF AIFS Graph-NN AI 0.25°
    "ukmo_seamless",        // UK Met Office Global 10km (#1 PoP Brier 0.0074!)
    "icon_seamless",        // DWD ICON Physics (not in NBM v4.3!)
    "gem_seamless",         // CMC RDPS 10km + GEM Global
];

/// 8 physics-strong non-redundant models for spatial precipitation maps (excludes AI MSE rain blurring;
/// includes HRRR 3km alongside RRFS 3km so RRFS never dominates short-range QPF/PoP alone).
pub const SPATIAL_PRECIP_MODELS: [&str; 8] = [
    "gfs_seamless",
    "ncep_nbm_conus",
    "gfs_hrrr",
    "ncep_rrfs_conus",
    "ecmwf_ifs",
    "ukmo_seamless",
    "icon_seamless",
    "gem_seamless",
];

pub fn model_display_name(id: &str) -> &'static str {
    match id {
        "gfs_seamless" => "NOAA GFS",
        "gfs_hrrr" => "NOAA HRRR 3km",
        "ncep_rrfs_conus" => "NOAA RRFS 3km",
        "ncep_nbm_conus" => "NOAA NBM 2.5km",
        "ncep_aigfs025" => "NOAA AI-GFS",
        "ecmwf_ifs" | "ecmwf_ifs025" => "ECMWF IFS 9km (Euro)",
        "ecmwf_aifs025_single" => "ECMWF AIFS (Euro AI)",
        "ukmo_seamless" => "UK Met Office (UKMO)",
        "icon_seamless" => "DWD ICON",
        "gem_seamless" => "CMC RDPS+GEM",
        _ => "NWP Model",
    }
}

/// Lead-time and variable-specific skill priors grounded in live Arkansas ASOS verification:
/// - Days 0-2 Temps: 2.5 km NBM + 3 km HRRR + 3 km RRFS + 9 km ECMWF IFS anchor the center;
///   `ncep_aigfs025` (+7.2°F warm-low bias) and `ukmo_seamless` (-4.6°F high / +6.5°F low diurnal crush)
///   are strictly ZEROED on Day 0-2 temps while kept for precip/PoP (where UKMO Brier 0.0074 is #1!).
/// - Days 4-7 Temps: NBM + 9 km ECMWF IFS + ECMWF AIFS lead synoptic guidance.
pub fn prior_model_weight(model: &str, lead_hours: usize, is_precip: bool) -> f64 {
    if is_precip {
        return match model {
            "ukmo_seamless" => 1.85,
            "ncep_nbm_conus" => 1.65,
            "ecmwf_ifs" | "ecmwf_ifs025" => 1.60,
            "gfs_hrrr" => if lead_hours <= 48 { 1.40 } else { 0.0 },
            "gem_seamless" => 1.25,
            "gfs_seamless" => 1.00,
            "icon_seamless" => 1.00,
            // NOAA HWT SFE 2024–2026 documented FV3-RRFS convective wet bias -> keep below HRRR & ECMWF
            "ncep_rrfs_conus" => if lead_hours <= 84 { 0.95 } else { 0.0 },
            "ncep_aigfs025" => 0.70,
            "ecmwf_aifs025_single" => 0.55,
            _ => 1.0,
        };
    }

    if lead_hours <= 18 {
        match model {
            "ncep_nbm_conus" => 2.10,
            "gfs_hrrr" => 1.80,
            "ncep_rrfs_conus" => 1.50,
            "ecmwf_ifs" | "ecmwf_ifs025" => 1.30,
            "ecmwf_aifs025_single" => 1.00,
            "icon_seamless" => 0.90,
            "gem_seamless" => 0.65,
            "gfs_seamless" => 0.60,
            "ncep_aigfs025" => 0.0,
            "ukmo_seamless" => 0.0,
            _ => 1.0,
        }
    } else if lead_hours <= 72 {
        match model {
            "ncep_nbm_conus" => 2.40,
            "gfs_hrrr" => 1.55,
            "ncep_rrfs_conus" => 1.45,
            "ecmwf_ifs" | "ecmwf_ifs025" => 1.35,
            "ecmwf_aifs025_single" => 1.15,
            "icon_seamless" => 0.90,
            "gem_seamless" => 0.65,
            "gfs_seamless" => 0.65,
            "ncep_aigfs025" => 0.0,
            "ukmo_seamless" => 0.0,
            _ => 1.0,
        }
    } else {
        match model {
            "ncep_nbm_conus" => 1.75,
            "ecmwf_ifs" | "ecmwf_ifs025" => 1.45,
            "ecmwf_aifs025_single" => 1.40,
            "icon_seamless" => 1.00,
            "gfs_seamless" => 0.85,
            "gem_seamless" => 0.80,
            "ncep_aigfs025" => 0.50,
            "ukmo_seamless" => 0.45,
            "gfs_hrrr" | "ncep_rrfs_conus" => 0.0,
            _ => 1.0,
        }
    }
}

/// Overnight Low-specific prior weights verified against Arkansas ASOS nocturnal inversions:
/// 2.5 km NOAA NBM + 3 km HRRR + 3 km RRFS capture shallow radiative cooling; coarse global models
/// with verified +6°F to +7°F warm-low bias (UKMO, AI-GFS) are zeroed on Days 0-2 lows!
pub fn prior_low_model_weight(model: &str, lead_hours: usize) -> f64 {
    if lead_hours <= 18 {
        match model {
            "ncep_nbm_conus" => 3.10,
            "gfs_hrrr" => 1.85,
            "ncep_rrfs_conus" => 1.50,
            "ecmwf_aifs025_single" => 1.20,
            "ecmwf_ifs" | "ecmwf_ifs025" => 1.15,
            "gem_seamless" => 0.95,
            "icon_seamless" => 0.70,
            "gfs_seamless" => 0.35,
            "ncep_aigfs025" => 0.0,
            "ukmo_seamless" => 0.0,
            _ => 0.8,
        }
    } else if lead_hours <= 72 {
        match model {
            "ncep_nbm_conus" => 3.10,
            "gfs_hrrr" => 1.65,
            "ncep_rrfs_conus" => 1.45,
            "ecmwf_aifs025_single" => 1.20,
            "ecmwf_ifs" | "ecmwf_ifs025" => 1.15,
            "gem_seamless" => 0.95,
            "icon_seamless" => 0.70,
            "gfs_seamless" => 0.35,
            "ncep_aigfs025" => 0.0,
            "ukmo_seamless" => 0.0,
            _ => 0.8,
        }
    } else {
        match model {
            "ncep_nbm_conus" => 2.30,
            "ecmwf_aifs025_single" => 1.35,
            "ecmwf_ifs" | "ecmwf_ifs025" => 1.30,
            "gem_seamless" => 0.90,
            "icon_seamless" => 0.85,
            "gfs_seamless" => 0.55,
            "ncep_aigfs025" => 0.30,
            "ukmo_seamless" => 0.30,
            "gfs_hrrr" | "ncep_rrfs_conus" => 0.0,
            _ => 0.8,
        }
    }
}

/// Pre-PAV Ranjan & Gneiting (2010 JRSS-B) Log-Odds Extremized PoP Pooler (`0..=100%`).
/// Exposed separately so `verification.rs` can log open-loop `raw_pop_pct` for CORP PAV fitting
/// (preventing closed-loop feedback oscillation and pre-v9 epoch contamination!).
pub fn pool_extremized_daily_pop_raw_pct(
    det_pop_pairs: &[(f64, f64)],
    fallback_det_pop_pct: f64,
    ens_wet_pct: Option<f64>,
    mos_csgd_pop_pct: Option<f64>,
    nbm_s3_pop_pct: Option<f64>,
    lead_day: usize,
) -> f64 {
    let to_logit = |pct: f64| -> f64 {
        let p = (pct / 100.0).clamp(0.012, 0.988);
        (p / (1.0 - p)).ln()
    };

    let mut det_z_num = 0.0_f64;
    let mut det_w_den = 0.0_f64;
    for &(pct, w) in det_pop_pairs {
        if pct.is_finite() && (0.0..=100.0).contains(&pct) && w > 0.0 && w.is_finite() {
            det_z_num += w * to_logit(pct);
            det_w_den += w;
        }
    }
    let z_det = if det_w_den > 0.0 {
        det_z_num / det_w_den
    } else {
        to_logit(fallback_det_pop_pct)
    };

    let mut z_sum = z_det * 1.00;
    let mut w_sum = 1.00_f64;
    if let Some(ew) = ens_wet_pct.filter(|v| v.is_finite() && (0.0..=100.0).contains(v)) {
        let w_e = if lead_day == 0 { 0.45 } else { 0.65 };
        z_sum += w_e * to_logit(ew);
        w_sum += w_e;
    }
    if let Some(mp) = mos_csgd_pop_pct.filter(|v| v.is_finite() && (0.0..=100.0).contains(v)) {
        let w_m = 0.72;
        z_sum += w_m * to_logit(mp);
        w_sum += w_m;
    }
    if let Some(np) = nbm_s3_pop_pct.filter(|v| v.is_finite() && (0.0..=100.0).contains(v)) {
        let w_n = 0.68;
        z_sum += w_n * to_logit(np);
        w_sum += w_n;
    }

    let z_pool = (1.15 * (z_sum / w_sum)).clamp(-20.0, 20.0);
    (100.0 / (1.0 + (-z_pool).exp())).clamp(0.0, 100.0)
}

/// Ranjan & Gneiting (2010 JRSS-B) / Satopää et al. (2014) Log-Odds Extremized PoP Pooler + CORP PAV:
/// Replaces nested 4-stage linear probability averaging (which provably shrinks calibrated forecasts toward 50%)
/// with log-odds pooling (`a = 1.15`) across multi-model deterministic PoP, 5-center ensemble wet fraction,
/// ML-MOS v9 CSGD P(>=0.01"), and Direct S3 NBM v5.1 PoP12, followed by causal trailing CORP PAV recalibration.
pub fn pool_extremized_daily_pop_pct(
    det_pop_pairs: &[(f64, f64)],
    fallback_det_pop_pct: f64,
    ens_wet_pct: Option<f64>,
    mos_csgd_pop_pct: Option<f64>,
    nbm_s3_pop_pct: Option<f64>,
    lead_day: usize,
    adaptive: &crate::cache::AdaptiveCalibration,
) -> f64 {
    let raw_pct = pool_extremized_daily_pop_raw_pct(
        det_pop_pairs,
        fallback_det_pop_pct,
        ens_wet_pct,
        mos_csgd_pop_pct,
        nbm_s3_pop_pct,
        lead_day,
    );
    adaptive.apply_pop_isotonic(raw_pct)
}

/// Extracts sub-daily pre-dawn (`02–07 CT`) wind/cloud/dewpoint and evening-fropa (`19–23 CT` vs `00–09 CT`)
/// temperature drop for `date_str` from a cached Open-Meteo `hourly` multi-model JSON object (`0` extra API calls).
/// Uses `prior_model_weight(m, lead_hours, false)` so warm-biased models (`ncep_aigfs025`, `ukmo_seamless`)
/// are zeroed on Days 0–2 with 1-to-1 parity against `fetch_point_ensemble`.
pub fn extract_cached_subdaily_nocturnal_for_date(
    om_root: &Value,
    date_str: &str,
    lead_hours: usize,
) -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
    let Some(hourly_obj) = om_root.get("hourly") else {
        return (None, None, None, None);
    };
    let Some(times_arr) = hourly_obj.get("time").and_then(|v| v.as_array()) else {
        return (None, None, None, None);
    };
    let temp_w: Vec<f64> = ENSEMBLE_MODELS
        .iter()
        .map(|m| prior_model_weight(m, lead_hours, false))
        .collect();
    let mut pd_wind = Vec::new();
    let mut pd_cloud = Vec::new();
    let mut pd_dew = Vec::new();
    let mut morn_min_t = f64::INFINITY;
    let mut eve_min_t = f64::INFINITY;
    for (hi, tv) in times_arr.iter().enumerate() {
        let Some(ts) = tv.as_str() else { continue };
        if ts.get(0..10) != Some(date_str) {
            continue;
        }
        let Some(hr_ct) = ts.get(11..13).and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        if (2..=7).contains(&hr_ct) {
            if let Some(wm) = weighted_mean_indexed(&collect_indexed_models_at(hourly_obj, "wind_speed_10m", hi), &temp_w) {
                pd_wind.push(wm);
            }
            if let Some(cm) = weighted_mean_indexed(&collect_indexed_models_at(hourly_obj, "cloud_cover", hi), &temp_w) {
                pd_cloud.push(cm.clamp(0.0, 100.0));
            }
            if let Some(dm) = weighted_mean_indexed(&collect_indexed_models_at(hourly_obj, "dew_point_2m", hi), &temp_w) {
                pd_dew.push(dm);
            }
        }
        if hr_ct <= 9 || hr_ct >= 19 {
            if let Some(tm) = weighted_mean_indexed(&collect_indexed_models_at(hourly_obj, "temperature_2m", hi), &temp_w) {
                if hr_ct <= 9 && tm < morn_min_t {
                    morn_min_t = tm;
                }
                if hr_ct >= 19 && tm < eve_min_t {
                    eve_min_t = tm;
                }
            }
        }
    }
    let avg = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    let fropa = (morn_min_t.is_finite() && eve_min_t.is_finite()).then_some((eve_min_t - morn_min_t).clamp(-25.0, 15.0));
    (avg(&pd_wind), avg(&pd_cloud), avg(&pd_dew), fropa)
}

/// Computes the physical 1 km USGS DEM elevation lapse-rate & nocturnal cold-air drainage
/// adjustment (°F) from the `0.15°` snapped Open-Meteo grid coordinate `(glat, glon)` to the
/// exact user location `(lat, lon)`. Zero extra API calls — uses our embedded `ar_dem_grid.bin`.
#[allow(dead_code)]
pub fn snapped_grid_topo_delta_f(
    grid_topo: Option<&crate::services::topo::TopoProfile>,
    loc_topo: Option<&crate::services::topo::TopoProfile>,
    high_phase: f64,
    cloud_pct: f64,
    wind_mph: f64,
) -> f64 {
    snapped_grid_topo_delta_with_pcaps_f(grid_topo, loc_topo, high_phase, cloud_pct, wind_mph, 6, 70.0)
}

/// Full thermal-belt inversion + Utah PCAPS (Persistent Cold-Air Pool) topographic adjustment (°F):
/// - Allows positive thermal-belt inversions (`night_lapse` up to `+2.0°F/kft`) on calm clear nights.
/// - Preserves 40% of valley cold-air drainage during winter (`Nov–Mar`) cloudy/foggy calm days
///   (`cloud >= 70%`, `wind <= 7 mph`, `T <= 42°F`) when NWP mixes out Ozark/Ouachita cold pools too early!
pub fn snapped_grid_topo_delta_with_pcaps_f(
    grid_topo: Option<&crate::services::topo::TopoProfile>,
    loc_topo: Option<&crate::services::topo::TopoProfile>,
    high_phase: f64,
    cloud_pct: f64,
    wind_mph: f64,
    month: u32,
    temp_f: f64,
) -> f64 {
    let (Some(gt), Some(lt)) = (grid_topo, loc_topo) else {
        return 0.0;
    };
    let delev_kft = (lt.elev_ft - gt.elev_ft) / 1000.0;
    let dcdi = lt.cold_drainage_index - gt.cold_drainage_index;
    if delev_kft.abs() < 0.06 && dcdi.abs() < 0.20 {
        return 0.0;
    }
    let cloud_f = (cloud_pct / 100.0).clamp(0.0, 1.0);
    let calm_f = (1.0 - (wind_mph / 12.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let calm_clear = ((1.0 - cloud_f) * calm_f).clamp(0.0, 1.0);
    let is_winter_pcaps = (month <= 3 || month >= 11) && cloud_f >= 0.70 && wind_mph <= 7.0 && temp_f <= 42.0;
    let pcaps_strength = if is_winter_pcaps {
        ((cloud_f - 0.65) / 0.35).clamp(0.0, 1.0) * (1.0 - (wind_mph / 8.0).clamp(0.0, 1.0))
    } else {
        0.0
    };
    // Dry/mixed daytime lapse (-3.5°F/kft sunny, -2.3°F/kft cloudy, weakening to +0.5°F/kft under winter PCAPS stratus)
    let day_lapse = (-3.5 + 1.2 * cloud_f) * (1.0 - 0.85 * pcaps_strength) + 0.5 * pcaps_strength;
    // Overnight lapse flips positive (thermal-belt inversion up to +2.0°F/kft) under calm clear skies
    let night_lapse = -1.8 + 3.8 * calm_clear;
    let lapse = high_phase * day_lapse + (1.0 - high_phase) * night_lapse;
    let elev_shift = lapse * delev_kft;
    // Negative cold_drainage_index = hollow/valley -> cools strongly on calm clear nights & persists in winter PCAPS
    let night_cdi = (1.0 - high_phase) * calm_clear * 2.4 * dcdi;
    let pcaps_cdi = high_phase * pcaps_strength * 1.15 * dcdi;
    (elev_shift + night_cdi + pcaps_cdi).clamp(-4.5, 4.5)
}

/// Cobb/Baxter/Roebber dynamic thermal Snow-to-Liquid Ratio (SLR, 6:1 to 15:1) calibrated for Arkansas
/// winter profiles (replaces naive static 10:1 so wet 32°F Ozark snow isn't over-predicted and 15°F
/// Arctic fluff isn't under-predicted).
pub fn dynamic_thermal_slr(temp_f: f64) -> f64 {
    if !temp_f.is_finite() {
        return 10.0;
    }
    if temp_f >= 33.0 {
        6.0
    } else if temp_f >= 28.0 {
        // 33°F -> 6:1, 28°F -> 10:1
        6.0 + (33.0 - temp_f) * 0.8
    } else if temp_f >= 18.0 {
        // 28°F -> 10:1, 18°F -> 13.5:1
        10.0 + (28.0 - temp_f) * 0.35
    } else if temp_f >= 10.0 {
        // 18°F -> 13.5:1, 10°F -> 15:1
        13.5 + (18.0 - temp_f) * 0.1875
    } else {
        15.0
    }
}

/// Sanders & Barjenbruch (2016 WAF) FRAM (Freezing Rain Accumulation Model) physical Ice-to-Liquid Ratio (ILR)
/// driven by WET-BULB temperature `Tw`, wind speed, liquid precipitation rate, and Jones (2022) daytime solar term.
/// Light cold drizzle (`<= 0.04"/hr`, `Tw <= 28°F`) accretes efficiently (`~0.72–0.80`), moderate `0.10"/hr` at `30°F`
/// accretes near `~0.50`, and heavy `>= 0.25"/hr`, marginal `Tw >= 31.5°F`, or midday solar radiation drops to
/// `~0.18–0.38` because latent heat of fusion + solar melt cannot dissipate before liquid runoff!
pub fn fram_ice_to_liquid_ratio_wetbulb(tw_f: f64, wind_mph: f64, p_1h_in: f64, solar_wm2: f64) -> f64 {
    if !tw_f.is_finite() || p_1h_in <= 0.0 {
        return 0.48;
    }
    if tw_f >= 32.8 {
        return 0.0;
    }
    let rate = p_1h_in.clamp(0.005, 1.50);
    // Sanders & Barjenbruch (2016) power-law rate attenuation (calibrated radial-to-flat FRAM curve)
    let rate_ilr = (0.24 + 0.56 * (-7.2 * (rate - 0.01).max(0.0)).exp()).clamp(0.22, 0.80);
    // Wet-bulb sub-cooling factor (exact evaporative cooling depression governs freezing efficiency)
    let subcool = (32.2 - tw_f).clamp(0.05, 14.0);
    let tw_mult = if subcool < 1.2 {
        0.52 + 0.34 * subcool // ~0.59 at Tw=32.0°F -> ~0.93 at Tw=31.0°F
    } else {
        (0.93 + 0.032 * (subcool - 1.2)).min(1.18)
    };
    // Convective wind heat-dissipation multiplier (stronger wind removes latent heat of fusion faster)
    let w = if wind_mph.is_finite() { wind_mph.clamp(0.0, 50.0) } else { 9.0 };
    let wind_mult = (0.92 + 0.0075 * w).clamp(0.92, 1.22);
    // Jones (2022) daytime shortwave solar absorption penalty (100-400 W/m² under thin overcast melts glaze!)
    let sol = if solar_wm2.is_finite() { solar_wm2.clamp(0.0, 900.0) } else { 0.0 };
    let solar_mult = (1.0 - (sol / 650.0).min(0.45)).clamp(0.55, 1.0);
    (rate_ilr * tw_mult * wind_mult * solar_mult).clamp(0.15, 0.88)
}

/// Backward-compatible FRAM helper when only dry-bulb °F (no explicit dewpoint/wet-bulb) is available.
/// Allows slight evaporative cooling margin up to 34.0°F dry-bulb for explicit WMO freezing-rain codes
/// (`56/57/66/67`), mapping dry-bulb ~32.5–34.0°F gently toward marginal wet-bulb ~31.8°F instead of zeroing!
pub fn fram_ice_to_liquid_ratio(temp_f: f64, wind_mph: f64, p_1h_in: f64) -> f64 {
    if !temp_f.is_finite() || temp_f >= 34.0 {
        return 0.0;
    }
    // Monotonically taper marginal 32.0..34.0°F dry-bulb temperatures upward toward the 32.8°F
    // wet-bulb cutoff and smoothly to 0.0 at 34.0°F (never spiking upward above 32.0°F!).
    let eff_tw_f = if temp_f > 32.0 {
        32.0 + (temp_f - 32.0) * 0.40
    } else {
        temp_f
    };
    let base = fram_ice_to_liquid_ratio_wetbulb(eff_tw_f, wind_mph, p_1h_in, 0.0);
    if temp_f > 32.0 {
        base * ((34.0 - temp_f) / 2.0).clamp(0.0, 1.0)
    } else {
        base
    }
}

/// Smoothly interpolates the 4 six-hour diurnal block biases (`0-5`, `6-11`, `12-17`, `18-23`)
/// across their block centers (`3, 9, 15, 21`) with circular wraparound so hourly curves never
/// jump artificially at 06:00, 12:00, 18:00, or midnight.
fn smooth_diurnal_block_bias(blocks: &[f64; 4], hour_f: f64) -> f64 {
    let h = hour_f.rem_euclid(24.0);
    // Block centers: idx 0 -> 3.0, idx 1 -> 9.0, idx 2 -> 15.0, idx 3 -> 21.0 (6h spacing)
    let shifted = (h - 3.0).rem_euclid(24.0);
    let idx0 = ((shifted / 6.0).floor() as usize) % 4;
    let idx1 = (idx0 + 1) % 4;
    let frac = (shifted / 6.0) - (shifted / 6.0).floor();
    blocks[idx0] * (1.0 - frac) + blocks[idx1] * frac
}

/// Blends an ensemble-calibrated daily High, Low, and PoP with Direct AWS S3 NOAA NBM v4.3
/// true 12-hour continuous `TMAX`/`TMIN` & calibrated `PoP12` (eliminating Open-Meteo's
/// 1-hour snapshot diurnal clipping). Shared 1-to-1 between `ensemble.rs` and `verification.rs`!
#[allow(dead_code)]
pub fn blend_nbm_s3_daily(
    cur_hi: f64,
    cur_lo: f64,
    cur_pop: f64,
    nbm_d: &crate::services::s3_nwp::NbmCityDay,
    adaptive: &AdaptiveCalibration,
    d_idx: usize,
) -> (f64, f64, f64) {
    let w_temp = if d_idx <= 3 {
        if adaptive.sample_count < 15 { 0.55 } else { 0.48 }
    } else {
        0.35
    };
    let nbm_hi_bias = adaptive
        .model_high_bias_f
        .get("noaa_nbm_s3")
        .copied()
        .unwrap_or(0.0);
    let nbm_lo_bias = adaptive
        .model_low_bias_f
        .get("noaa_nbm_s3")
        .copied()
        .unwrap_or(0.0);

    let out_hi = match nbm_d
        .tmax_f
        .filter(|v| v.is_finite() && (-30.0..=125.0).contains(v))
    {
        Some(nbm_hi) => cur_hi * (1.0 - w_temp) + (nbm_hi - nbm_hi_bias) * w_temp,
        None => cur_hi,
    };
    let out_lo = match nbm_d
        .tmin_f
        .filter(|v| v.is_finite() && (-30.0..=110.0).contains(v))
    {
        Some(nbm_lo) => cur_lo * (1.0 - w_temp) + (nbm_lo - nbm_lo_bias) * w_temp,
        None => cur_lo,
    };
    let out_pop = cur_pop * 0.65 + (nbm_d.pop12_max_pct as f64) * 0.35;
    (out_hi, out_lo.min(out_hi), out_pop.clamp(0.0, 100.0))
}

/// Safely combines exogenous 14-day adaptive bias correction (`bias_corr_f = forecast - actual`)
/// with Arkansas LightGBM ML-MOS conditional delta (`ml_delta_f = actual - forecast`) without
/// double-correcting when both push in the same direction.
pub fn combine_daily_temp_shift(bias_corr_f: f64, ml_delta_f: f64) -> f64 {
    let adapt_shift = -bias_corr_f; // positive means warm up forecast
    let combined = if adapt_shift * ml_delta_f > 0.0 {
        // Same sign: let the stronger term lead and add 45% of the secondary term to avoid overshoot
        if adapt_shift.abs() >= ml_delta_f.abs() {
            adapt_shift + 0.45 * ml_delta_f
        } else {
            ml_delta_f + 0.45 * adapt_shift
        }
    } else {
        adapt_shift + ml_delta_f
    };
    combined.clamp(-4.5, 4.5)
}

/// Exact America/Chicago UTC offset evaluated at the exact UTC instant (-5 CDT / -6 CST).
pub fn central_utc_offset_hours(now: chrono::DateTime<Utc>) -> i64 {
    solar::us_central_offset_hours_utc(now) as i64
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DailyEnsemblePercentiles {
    pub date: String,
    pub high_p25: f64,
    pub high_p50: f64,
    pub high_p75: f64,
    pub low_p25: f64,
    pub low_p50: f64,
    pub low_p75: f64,
    pub precip_p50: f64,
    pub precip_p90: f64,
    #[serde(default)]
    pub precip_wet_pct: Option<f64>,
    pub member_count: usize,
    /// True when global operational centers exhibit a statistically separated bimodal frontal-timing split
    /// (Ashman's `D > 2.0` and between-center median separation `>= 9.0°F`).
    #[serde(default)]
    pub bimodal_split: bool,
    #[serde(default)]
    pub bimodal_delta_f: Option<f64>,
}

pub struct PointEnsembleResult {
    pub current: CurrentConditions,
    pub today: DailyForecast,
    pub hourly: Vec<HourlyForecast>,
    pub weekly: Vec<DailyForecast>,
    pub model_weights: Vec<ModelBiasEntry>,
    pub peak_cape: i32,
    pub peak_gust_mph: i32,
    pub peak_precip_in: f64,
    pub min_freezing_level_ft: f64,
    pub storm_arrival: Option<String>,
    pub storm_end: Option<String>,
    pub ensemble_member_count: usize,
    pub used_stale_open_meteo: bool,
    pub road_weather: Option<crate::services::road_weather::RoadWeatherSummary>,
    pub arrival_timings: Option<HazardArrivalTimings>,
}

fn upsert_indexed_val(vec: &mut Vec<(usize, f64)>, idx: usize, val: f64) {
    if !val.is_finite() {
        return;
    }
    if let Some(slot) = vec.iter_mut().find(|(mi, _)| *mi == idx) {
        slot.1 = val;
    } else {
        vec.push((idx, val));
    }
}

fn parse_ct_iso_to_utc(t_iso: &str, fallback_offset_hrs: i64) -> chrono::DateTime<Utc> {
    let head = t_iso.get(0..16).unwrap_or(t_iso);
    if let Ok(ndt) = NaiveDateTime::parse_from_str(head, "%Y-%m-%dT%H:%M") {
        let rough_utc = ndt.and_utc() - chrono::Duration::hours(fallback_offset_hrs);
        let exact_off = central_utc_offset_hours(rough_utc);
        ndt.and_utc() - chrono::Duration::hours(exact_off)
    } else {
        Utc::now()
    }
}

fn format_arrival_offset_label(times: &[String], start_idx: usize, offset_f: f64, today_iso: &str) -> String {
    let idx = (start_idx + (offset_f.round().max(0.0) as usize)).min(times.len().saturating_sub(1));
    let Some(t_iso) = times.get(idx) else {
        return "Soon".to_string();
    };
    let base_hr = format_hour_label(t_iso);
    let d_part = t_iso.get(0..10).unwrap_or("");
    if d_part.is_empty() || d_part == today_iso {
        base_hr
    } else if let Ok(nd) = NaiveDate::parse_from_str(d_part, "%Y-%m-%d") {
        format!("{} {}", base_hr, nd.format("%a"))
    } else {
        base_hr
    }
}

fn weighted_onset_quantile(sorted_pairs: &[(f64, f64)], q: f64) -> f64 {
    if sorted_pairs.is_empty() {
        return 0.0;
    }
    let tot_w: f64 = sorted_pairs.iter().map(|(_, w)| *w).sum();
    if tot_w <= 1e-9 {
        return sorted_pairs[sorted_pairs.len() / 2].0;
    }
    let target = (q.clamp(0.0, 1.0)) * tot_w;
    let mut acc = 0.0;
    for &(val, w) in sorted_pairs {
        acc += w;
        if acc >= target {
            return val;
        }
    }
    sorted_pairs.last().map(|(v, _)| *v).unwrap_or(0.0)
}

/// Extracts weighted multi-model arrival-time quantiles `[t_10, t_50, t_90]` over the next 36 hours
/// for precipitation/storm onset, the 32°F air-freeze line, METRo elevated bridge icing, and >=35 mph gusts.
#[allow(clippy::too_many_arguments)]
fn compute_hazard_arrival_quantiles(
    hourly_obj: &Value,
    times: &[String],
    start_idx: usize,
    today_iso: &str,
    hourly: &[HourlyForecast],
    w_pcp_ref: &[f64],
    w_low_ref: &[f64],
    nbm_s3_snap: Option<&crate::services::s3_nwp::NbmS3Snapshot>,
    hrrr_s3_snap: Option<&crate::services::s3_nwp::HrrrS3Snapshot>,
    rrfs_s3_snap: Option<&crate::services::s3_nwp::RrfsS3Snapshot>,
    dwd_icon_snap: Option<&crate::services::s3_nwp::DirectGlobalDetSnapshot>,
    eccc_det_snap: Option<&crate::services::s3_nwp::DirectGlobalDetSnapshot>,
    loc: &LocationSpec,
    loc_elev_ft: f64,
    road_forcings_full: &[crate::services::road_weather::RoadForcingHour],
    spinup_cnt: usize,
    road_solved_36: &[crate::services::road_weather::RoadWeatherHour],
) -> HazardArrivalTimings {
    let horizon = hourly.len().min(36);
    if horizon == 0 || start_idx >= times.len() {
        return HazardArrivalTimings::default();
    }

    let mut pcp_onsets: Vec<(f64, f64)> = Vec::new();
    let mut pcp_tot_w = 0.0_f64;
    let mut frz_onsets: Vec<(f64, f64)> = Vec::new();
    let mut frz_tot_w = 0.0_f64;
    let mut wnd_onsets: Vec<(f64, f64)> = Vec::new();
    let mut wnd_tot_w = 0.0_f64;

    for (mi, &m_name) in ENSEMBLE_MODELS.iter().enumerate() {
        let wp = w_pcp_ref.get(mi).copied().unwrap_or(0.5).max(0.20);
        let wl = w_low_ref.get(mi).copied().unwrap_or(0.5).max(0.15);
        let mut has_any_p = false;
        let mut has_any_t = false;
        let mut has_any_g = false;
        let mut first_p: Option<f64> = None;
        let mut first_t: Option<f64> = None;
        let mut first_g: Option<f64> = None;

        for off in 0..horizon {
            let idx = start_idx + off;
            if idx >= times.len() {
                break;
            }
            let t_iso = &times[idx];

            // Overlay direct zero-quota feeds onto their canonical ensemble slots so timing uses highest-res native steps
            let mut t_val = read_series_at(hourly_obj, &format!("temperature_2m_{}", m_name), idx);
            let mut p_val = read_series_at(hourly_obj, &format!("precipitation_{}", m_name), idx);
            let mut pop_val = read_series_at(hourly_obj, &format!("precipitation_probability_{}", m_name), idx);
            let mut g_val = read_series_at(hourly_obj, &format!("wind_gusts_10m_{}", m_name), idx);

            if mi == 1 {
                if let Some(nh) = nbm_s3_snap.and_then(|s| s.lookup_hourly(&loc.id, loc.lat, loc.lon, t_iso)) {
                    if nh.temp_f.is_some() { t_val = nh.temp_f; }
                    if nh.qpf_in.is_some() { p_val = nh.qpf_in; }
                    if nh.pop_pct.is_some() { pop_val = nh.pop_pct; }
                    if nh.gust_mph.is_some() { g_val = nh.gust_mph; }
                }
            } else if mi == 2 {
                if let Some(hh) = hrrr_s3_snap.and_then(|s| s.lookup_hourly(&loc.id, loc.lat, loc.lon, t_iso)) {
                    if hh.temp_f.is_some() { t_val = hh.temp_f; }
                    if hh.qpf_in.is_some() { p_val = hh.qpf_in; }
                    if g_val.is_none() {
                        g_val = hh.wind_mph.map(|w| w * 1.38);
                    }
                }
            } else if mi == 3 {
                if let Some(rh) = rrfs_s3_snap.and_then(|s| s.lookup_hourly(&loc.id, loc.lat, loc.lon, t_iso)) {
                    if rh.temp_f.is_some() { t_val = rh.temp_f; }
                    if rh.qpf_in.is_some() { p_val = rh.qpf_in; }
                    if g_val.is_none() {
                        g_val = rh.wind_mph.map(|w| w * 1.38);
                    }
                }
            } else if mi == 8 {
                if let Some((dt, _, _, dg, _, dq)) =
                    dwd_icon_snap.and_then(|s| s.sample_hourly_interpolated(&loc.id, loc.lat, loc.lon, t_iso))
                {
                    t_val = Some(dt);
                    p_val = Some(dq);
                    if dg.is_some() { g_val = dg; }
                }
            } else if mi == 9 {
                if let Some((et, _, _, eg, _, eq)) =
                    eccc_det_snap.and_then(|s| s.sample_hourly_interpolated(&loc.id, loc.lat, loc.lon, t_iso))
                {
                    t_val = Some(et);
                    p_val = Some(eq);
                    if eg.is_some() { g_val = eg; }
                }
            }

            if p_val.is_some() || pop_val.is_some() {
                has_any_p = true;
                if first_p.is_none()
                    && (p_val.unwrap_or(0.0) >= 0.012 || pop_val.unwrap_or(0.0) >= 50.0)
                {
                    first_p = Some(off as f64);
                }
            }
            if let Some(tv) = t_val.filter(|v| v.is_finite()) {
                has_any_t = true;
                if first_t.is_none() && tv <= 32.0 {
                    first_t = Some(off as f64);
                }
            }
            if let Some(gv) = g_val.filter(|v| v.is_finite()) {
                has_any_g = true;
                if first_g.is_none() && gv >= 35.0 {
                    first_g = Some(off as f64);
                }
            }
        }

        if has_any_p {
            pcp_tot_w += wp;
            if let Some(fo) = first_p {
                pcp_onsets.push((fo, wp));
            }
        }
        if has_any_t {
            frz_tot_w += wl;
            if let Some(fo) = first_t {
                frz_onsets.push((fo, wl));
            }
        }
        if has_any_g {
            wnd_tot_w += wp;
            if let Some(fo) = first_g {
                wnd_onsets.push((fo, wp));
            }
        }
    }

    let base_epoch = road_forcings_full
        .get(spinup_cnt)
        .map(|f| f.valid_utc.timestamp())
        .unwrap_or_else(|| Utc::now().timestamp());

    let build_win = |hazard_lbl: &str,
                     mut pairs: Vec<(f64, f64)>,
                     tot_w: f64,
                     ongoing_now: bool|
     -> Option<ArrivalQuantileWindow> {
        if pairs.is_empty() || tot_w <= 1e-6 {
            return None;
        }
        let hit_w: f64 = pairs.iter().map(|(_, w)| *w).sum();
        let prob_pct = ((hit_w / tot_w) * 100.0).round().clamp(0.0, 100.0) as u8;
        if prob_pct < 25 && !ongoing_now {
            return None;
        }
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let h10 = weighted_onset_quantile(&pairs, 0.10);
        let h50 = weighted_onset_quantile(&pairs, 0.50).max(h10);
        let h90 = weighted_onset_quantile(&pairs, 0.90).max(h50);
        let is_ongoing = ongoing_now || h10 <= 0.4;
        Some(ArrivalQuantileWindow {
            hazard: hazard_lbl.to_string(),
            t10_label: if is_ongoing {
                "Now".to_string()
            } else {
                format_arrival_offset_label(times, start_idx, h10, today_iso)
            },
            t50_label: if is_ongoing && h50 <= 0.5 {
                "Ongoing".to_string()
            } else {
                format_arrival_offset_label(times, start_idx, h50, today_iso)
            },
            t90_label: if is_ongoing && h90 <= 0.5 {
                "Ongoing".to_string()
            } else {
                format_arrival_offset_label(times, start_idx, h90, today_iso)
            },
            spread_hours: ((h90 - h10).max(0.0) * 10.0).round() / 10.0,
            prob_pct: if is_ongoing { prob_pct.max(80) } else { prob_pct },
            is_ongoing,
            t10_epoch: Some(base_epoch + (h10 * 3600.0).round() as i64),
            t50_epoch: Some(base_epoch + (h50 * 3600.0).round() as i64),
            t90_epoch: Some(base_epoch + (h90 * 3600.0).round() as i64),
        })
    };

    let hr0_wet = hourly
        .first()
        .map(|h| h.precip_chance_pct >= 50 && h.precip_type != "None")
        .unwrap_or(false);
    let hr0_frz = hourly
        .first()
        .map(|h| (h.temp_min_f + h.temp_max_f) <= 64)
        .unwrap_or(false);
    let hr0_wnd = hourly.first().map(|h| h.wind_mph >= 26).unwrap_or(false);

    let precip_onset = build_win("Precipitation Onset", pcp_onsets, pcp_tot_w, hr0_wet);
    let freeze_32f = build_win("32°F Freeze Line", frz_onsets, frz_tot_w, hr0_frz);
    let wind_35mph = build_win("35+ mph Wind Gusts", wnd_onsets, wnd_tot_w, hr0_wnd);

    // Bridge-icing [t_10, t_50, t_90] solved physically by running METRo 1D bridge solver on
    // cold-tail (p10 air), central (p50 air), and warm-tail (p90 air) calibrated temperature trajectories!
    let max_bi = road_solved_36
        .iter()
        .map(|r| r.bridge_ice_risk_pct)
        .max()
        .unwrap_or(0);
    let bridge_icing = if max_bi >= 25 && road_forcings_full.len() > spinup_cnt {
        let mut cold_forcings = road_forcings_full.to_vec();
        let mut warm_forcings = road_forcings_full.to_vec();
        for off in 0..horizon {
            if let (Some(cf), Some(wf), Some(hf)) = (
                cold_forcings.get_mut(spinup_cnt + off),
                warm_forcings.get_mut(spinup_cnt + off),
                hourly.get(off),
            ) {
                let half = ((hf.temp_max_f - hf.temp_min_f) as f64 * 0.5).clamp(1.0, 5.0);
                cf.air_temp_f -= half;
                cf.dewpoint_f = cf.dewpoint_f.min(cf.air_temp_f);
                wf.air_temp_f += half;
            }
        }
        let cold_solved = crate::services::road_weather::solve_bridge_and_road_series(
            loc.lat,
            loc.lon,
            loc_elev_ft,
            &cold_forcings,
        );
        let warm_solved = crate::services::road_weather::solve_bridge_and_road_series(
            loc.lat,
            loc.lon,
            loc_elev_ft,
            &warm_forcings,
        );
        let first_ice = |sl: &[crate::services::road_weather::RoadWeatherHour]| -> Option<usize> {
            sl.iter()
                .position(|r| r.bridge_temp_f <= 32.0 && r.bridge_ice_risk_pct >= 25)
        };
        let i50 = first_ice(road_solved_36);
        let i10 = first_ice(cold_solved.get(spinup_cnt..).unwrap_or(&[])).or(i50);
        if let Some(c_idx) = i10 {
            let m_idx = i50.unwrap_or(c_idx).max(c_idx);
            let w_idx = first_ice(warm_solved.get(spinup_cnt..).unwrap_or(&[]))
                .unwrap_or((m_idx + 2).min(horizon.saturating_sub(1)))
                .max(m_idx);
            let ongoing_b = c_idx == 0 && road_solved_36.first().map(|r| r.bridge_ice_risk_pct >= 25).unwrap_or(false);
            Some(ArrivalQuantileWindow {
                hazard: "Elevated Bridge Icing".to_string(),
                t10_label: if ongoing_b {
                    "Now".to_string()
                } else {
                    format_arrival_offset_label(times, start_idx, c_idx as f64, today_iso)
                },
                t50_label: if ongoing_b && m_idx == 0 {
                    "Ongoing".to_string()
                } else {
                    format_arrival_offset_label(times, start_idx, m_idx as f64, today_iso)
                },
                t90_label: if ongoing_b && w_idx == 0 {
                    "Ongoing".to_string()
                } else {
                    format_arrival_offset_label(times, start_idx, w_idx as f64, today_iso)
                },
                spread_hours: (w_idx.saturating_sub(c_idx)) as f64,
                prob_pct: max_bi,
                is_ongoing: ongoing_b,
                t10_epoch: Some(base_epoch + (c_idx as i64) * 3600),
                t50_epoch: Some(base_epoch + (m_idx as i64) * 3600),
                t90_epoch: Some(base_epoch + (w_idx as i64) * 3600),
            })
        } else {
            None
        }
    } else {
        None
    };

    HazardArrivalTimings {
        precip_onset,
        freeze_32f,
        bridge_icing,
        wind_35mph,
    }
}

/// Standard normal CDF `\Phi(z)` accurate to `< 7.5e-8` (Abramowitz & Stegun 7.1.26).
pub fn standard_normal_cdf(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.5;
    }
    if z <= -8.0 {
        return 0.0;
    }
    if z >= 8.0 {
        return 1.0;
    }
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erfc_x = poly * (-x * x).exp();
    if z >= 0.0 {
        (1.0 - 0.5 * erfc_x).clamp(0.0, 1.0)
    } else {
        (0.5 * erfc_x).clamp(0.0, 1.0)
    }
}

/// Exact CDF-space split-Gaussian mixture quantile solver (`F_mix(x) = \sum_k w_k F_k(x) = u`),
/// plus Ashman's `D` bimodal frontal-timing split detector (Ashman, Bird & Zepf 1994 AJ).
/// Preserves the full law of total variance `\sigma_tot^2 = \sum w_k \sigma_k^2 + \sum w_k (\mu_k - \bar{\mu})^2`
/// instead of under-dispersed linear quantile averaging ("vincentization").
/// Input tuples: `(q25, q50, q75, member_weight)`.
pub fn solve_cdf_mixture_quartiles_and_bimodality(
    components: &[(f64, f64, f64, f64)],
) -> (f64, f64, f64, bool, Option<f64>) {
    const Z_75: f64 = 0.674_489_75;
    let valid: Vec<(f64, f64, f64, f64)> = components
        .iter()
        .copied()
        .filter(|(q25, q50, q75, w)| {
            q25.is_finite() && q50.is_finite() && q75.is_finite() && w.is_finite() && *w > 0.0
        })
        .collect();
    if valid.is_empty() {
        return (0.0, 0.0, 0.0, false, None);
    }
    if valid.len() == 1 {
        let (q25, q50, q75, _) = valid[0];
        return (q25, q50.max(q25), q75.max(q50), false, None);
    }

    let w_tot: f64 = valid.iter().map(|c| c.3).sum();
    // Precompute `(mu, sig_lo, sig_hi, norm_w, raw_members)`
    let params: Vec<(f64, f64, f64, f64, f64)> = valid
        .iter()
        .map(|&(q25, q50, q75, w)| {
            let mu = q50;
            let sig_lo = ((mu - q25).max(0.35) / Z_75).max(0.45);
            let sig_hi = ((q75 - mu).max(0.35) / Z_75).max(0.45);
            (mu, sig_lo, sig_hi, w / w_tot, w)
        })
        .collect();

    let cdf_mix = |x: f64| -> f64 {
        let mut s = 0.0_f64;
        for &(mu, sig_lo, sig_hi, nw, _) in &params {
            let z = if x <= mu {
                (x - mu) / sig_lo
            } else {
                (x - mu) / sig_hi
            };
            s += nw * standard_normal_cdf(z);
        }
        s.clamp(0.0, 1.0)
    };

    let min_lo = params
        .iter()
        .map(|&(mu, sl, _, _, _)| mu - 6.0 * sl)
        .fold(f64::INFINITY, f64::min);
    let max_hi = params
        .iter()
        .map(|&(mu, _, sh, _, _)| mu + 6.0 * sh)
        .fold(f64::NEG_INFINITY, f64::max);

    let invert = |target_u: f64| -> f64 {
        let mut lo = min_lo;
        let mut hi = max_hi;
        for _ in 0..26 {
            let mid = 0.5 * (lo + hi);
            if cdf_mix(mid) < target_u {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    let mix_q25 = invert(0.25);
    let mix_q50 = invert(0.50).max(mix_q25);
    let mix_q75 = invert(0.75).max(mix_q50);

    // Ashman's D across centers with >= 8 sampled trajectories
    let mut max_bimodal_delta: Option<f64> = None;
    for i in 0..params.len() {
        if params[i].4 < 8.0 {
            continue;
        }
        let sig_i = 0.5 * (params[i].1 + params[i].2);
        for j in (i + 1)..params.len() {
            if params[j].4 < 8.0 {
                continue;
            }
            let delta = (params[i].0 - params[j].0).abs();
            if delta < 9.0 {
                continue;
            }
            let sig_j = 0.5 * (params[j].1 + params[j].2);
            let ashman_d = std::f64::consts::SQRT_2 * delta / (sig_i * sig_i + sig_j * sig_j).sqrt().max(0.5);
            if ashman_d > 2.0 {
                max_bimodal_delta = Some(max_bimodal_delta.map_or(delta, |prev| prev.max(delta)));
            }
        }
    }
    (mix_q25, mix_q50, mix_q75, max_bimodal_delta.is_some(), max_bimodal_delta)
}

/// Public wrapper used by `verification.rs` so live daily verification logs identical 5-center CDF-mixture spread & wet fraction.
pub fn pool_direct_dwd_eccc_for_verification(
    base_opt: Option<Vec<DailyEnsemblePercentiles>>,
    cache: &CacheStore,
    lat: f64,
    lon: f64,
) -> Option<Vec<DailyEnsemblePercentiles>> {
    pool_direct_dwd_eccc_into_daily_percentiles(base_opt, cache, lat, lon)
}

/// Pools direct zero-quota 40-member DWD ICON-EPS (`opendata.dwd.de`, all 40 operational members)
/// and 21-member ECCC GEPS (`dd.weather.gc.ca`) into the 182-member Open-Meteo ensemble (up to 243 sampled
/// trajectories across 5 global centers on Days 0–7) via exact CDF-space Gaussian mixture inversion
/// while keeping 100% of Open-Meteo backup caching intact.
fn pool_direct_dwd_eccc_into_daily_percentiles(
    base_opt: Option<Vec<DailyEnsemblePercentiles>>,
    cache: &CacheStore,
    lat: f64,
    lon: f64,
) -> Option<Vec<DailyEnsemblePercentiles>> {
    let icon_eps = crate::services::s3_nwp::get_cached_dwd_icon_eps_direct(cache);
    let eccc_geps = crate::services::s3_nwp::get_cached_eccc_geps_direct(cache);
    if icon_eps.is_none() && eccc_geps.is_none() {
        return base_opt;
    }

    if let Some(mut rows) = base_opt {
        for r in &mut rows {
            let mut n_tot = r.member_count as f64;
            let mut hi_comps = vec![(r.high_p25, r.high_p50, r.high_p75, n_tot)];
            let mut lo_comps = vec![(r.low_p25, r.low_p50, r.low_p75, n_tot)];
            let mut p50 = r.precip_p50 * n_tot;
            let mut p90 = r.precip_p90 * n_tot;
            let mut wet_sum = r.precip_wet_pct.unwrap_or(0.0) * n_tot;
            let mut has_wet = r.precip_wet_pct.is_some();

            for (snap_opt, cap_m) in [(&icon_eps, 40usize), (&eccc_geps, 21usize)] {
                let Some(snap) = snap_opt.as_ref() else { continue };
                let Some(d) = snap.lookup_day("", lat, lon, &r.date) else { continue };
                let (Some(dh50), Some(dl50)) = (d.high_p50_f, d.low_p50_f) else { continue };
                let eff_m = if snap.sampled_members > 0 {
                    snap.sampled_members.clamp(1, cap_m)
                } else {
                    snap.member_count.clamp(1, cap_m)
                };
                let nm = eff_m as f64;
                let dh25 = d.high_p25_f.or(d.high_p10_f).unwrap_or(dh50 - 2.0);
                let dh75 = d.high_p75_f.or(d.high_p90_f).unwrap_or(dh50 + 2.0);
                let dl25 = d.low_p25_f.or(d.low_p10_f).unwrap_or(dl50 - 2.0);
                let dl75 = d.low_p75_f.or(d.low_p90_f).unwrap_or(dl50 + 2.0);
                hi_comps.push((dh25, dh50, dh75, nm));
                lo_comps.push((dl25, dl50, dl75, nm));
                p50 += d.qpf_p50_in.max(0.0) * nm;
                p90 += d.qpf_p90_in.max(d.qpf_p50_in) * nm;
                wet_sum += (d.pop_pct as f64) * nm;
                has_wet = true;
                n_tot += nm;
            }
            if n_tot > 0.0 {
                let (hp25, hp50, hp75, h_bi, h_del) = solve_cdf_mixture_quartiles_and_bimodality(&hi_comps);
                let (lp25, lp50, lp75, l_bi, l_del) = solve_cdf_mixture_quartiles_and_bimodality(&lo_comps);
                r.high_p25 = hp25;
                r.high_p50 = hp50;
                r.high_p75 = hp75;
                r.low_p25 = lp25;
                r.low_p50 = lp50;
                r.low_p75 = lp75;
                r.precip_p50 = p50 / n_tot;
                r.precip_p90 = (p90 / n_tot).max(r.precip_p50);
                if has_wet {
                    r.precip_wet_pct = Some((wet_sum / n_tot).clamp(0.0, 100.0));
                }
                if h_bi || l_bi {
                    r.bimodal_split = true;
                    let best_d = match (r.bimodal_delta_f, h_del, l_del) {
                        (Some(a), Some(b), Some(c)) => Some(a.max(b).max(c)),
                        (Some(a), Some(b), None) | (Some(a), None, Some(b)) | (None, Some(a), Some(b)) => Some(a.max(b)),
                        (Some(a), None, None) | (None, Some(a), None) | (None, None, Some(a)) => Some(a),
                        (None, None, None) => None,
                    };
                    r.bimodal_delta_f = best_d;
                }
                r.member_count = (n_tot.round() as usize).max(1);
            }
        }
        return Some(rows);
    }

    // Zero-quota failover when Open-Meteo `ens182` has no cached entry during 429 cooldown:
    // synthesize directly from cached 40m DWD ICON-EPS + 21m ECCC GEPS (61 direct physics members) via CDF mixture!
    let mut date_set = std::collections::BTreeSet::new();
    for snap_opt in [&icon_eps, &eccc_geps] {
        if let Some(snap) = snap_opt.as_ref() {
            if let Some(first_city) = snap.cities.values().next() {
                for d in first_city.iter().take(8) {
                    date_set.insert(d.date.clone());
                }
            }
        }
    }
    let mut synth = Vec::new();
    for date in date_set.into_iter().take(8) {
        let mut n_tot = 0.0_f64;
        let mut hi_comps = Vec::new();
        let mut lo_comps = Vec::new();
        let (mut p50, mut p90, mut wet_s) = (0.0, 0.0, 0.0);
        for (snap_opt, cap_m) in [(&icon_eps, 40usize), (&eccc_geps, 21usize)] {
            let Some(snap) = snap_opt.as_ref() else { continue };
            let Some(d) = snap.lookup_day("", lat, lon, &date) else { continue };
            let (Some(dh50), Some(dl50)) = (d.high_p50_f, d.low_p50_f) else { continue };
            let eff_m = if snap.sampled_members > 0 {
                snap.sampled_members.clamp(1, cap_m)
            } else {
                snap.member_count.clamp(1, cap_m)
            };
            let nm = eff_m as f64;
            hi_comps.push((
                d.high_p25_f.or(d.high_p10_f).unwrap_or(dh50 - 2.0),
                dh50,
                d.high_p75_f.or(d.high_p90_f).unwrap_or(dh50 + 2.0),
                nm,
            ));
            lo_comps.push((
                d.low_p25_f.or(d.low_p10_f).unwrap_or(dl50 - 2.0),
                dl50,
                d.low_p75_f.or(d.low_p90_f).unwrap_or(dl50 + 2.0),
                nm,
            ));
            p50 += d.qpf_p50_in.max(0.0) * nm;
            p90 += d.qpf_p90_in.max(d.qpf_p50_in) * nm;
            wet_s += (d.pop_pct as f64) * nm;
            n_tot += nm;
        }
        if n_tot > 0.0 {
            let (hp25, hp50, hp75, h_bi, h_del) = solve_cdf_mixture_quartiles_and_bimodality(&hi_comps);
            let (lp25, lp50, lp75, l_bi, l_del) = solve_cdf_mixture_quartiles_and_bimodality(&lo_comps);
            let qp50: f64 = p50 / n_tot;
            let qp90 = (p90 / n_tot).max(qp50);
            synth.push(DailyEnsemblePercentiles {
                date,
                high_p25: hp25,
                high_p50: hp50,
                high_p75: hp75,
                low_p25: lp25,
                low_p50: lp50,
                low_p75: lp75,
                precip_p50: qp50,
                precip_p90: qp90,
                precip_wet_pct: Some((wet_s / n_tot).clamp(0.0, 100.0)),
                member_count: (n_tot.round() as usize).max(1),
                bimodal_split: h_bi || l_bi,
                bimodal_delta_f: match (h_del, l_del) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                },
            });
        }
    }
    (!synth.is_empty()).then_some(synth)
}

/// Returns true if Open-Meteo recently returned HTTP 429 and is in automatic cooldown
/// so callers immediately use stale cache or zero-quota NOAA/NWS backups without hammering.
pub fn open_meteo_in_cooldown(_cache: &CacheStore) -> bool {
    rate_limit::is_cooling_down("open_meteo")
}

/// Trips the shared Open-Meteo circuit breaker on HTTP 429.
#[allow(dead_code)]
pub fn trip_open_meteo_cooldown(_cache: &CacheStore, secs: i64) {
    rate_limit::trip_cooldown("open_meteo", secs);
}

/// Reads Open-Meteo's `Retry-After` header (delta-seconds or HTTP-date) via the shared rate limiter.
/// Honors full daily quota resets up to 12 hours (43,200s) so we never retry before 00:00 UTC reset.
pub fn trip_open_meteo_cooldown_from_resp(_cache: &CacheStore, resp: &reqwest::Response) -> i64 {
    rate_limit::trip_from_response("open_meteo", resp, 900, 43200)
}

pub const OM_DET_CACHE_PREFIX: &str = "om_det:v6:";

pub(crate) fn snap_model_coord(v: f64) -> f64 {
    // 0.25° (~15 mile) model-grid bucket cuts Open-Meteo API load ~65% while native 1 km SRTM DEM PCAPS
    // + 2.5 km Direct AWS S3 NBM/RTMA + 3 km Direct S3 HRRR/RRFS supply exact hyperlocal point resolution!
    (v / 0.25).round() * 0.25
}

/// Shared canonical deterministic Open-Meteo cache key (single source of truth across ensemble.rs & main.rs).
pub fn om_det_cache_key(lat: f64, lon: f64) -> String {
    format!(
        "{}{:.2}:{:.2}",
        OM_DET_CACHE_PREFIX,
        snap_model_coord(lat),
        snap_model_coord(lon)
    )
}

pub(crate) fn snap_ens182_coord(v: f64) -> f64 {
    // 0.75° (~50 mile) regional bucket (~6 AR anchors total) for synoptic 182-member global IQR spread & PoP!
    (v / 0.75).round() * 0.75
}

/// Fetches & caches (6h TTL) the 182-member 4-center Dual-AI probabilistic ensemble
/// (51 ECMWF IFS-ENS + 51 ECMWF AIFS-ENS + 31 NOAA GEFS + 31 NOAA AI-GEFS + 18 UKMO ENS)
/// using `daily=` variables across ~6 regional AR anchors (cuts Open-Meteo payload & quota >94%!).
async fn fetch_133_member_daily_percentiles(
    client: &Client,
    cache: &CacheStore,
    lat: f64,
    lon: f64,
) -> Option<Vec<DailyEnsemblePercentiles>> {
    let glat = snap_ens182_coord(lat);
    let glon = snap_ens182_coord(lon);
    let cache_key = format!("ens182:v5:{:.2}:{:.2}", glat, glon);
    if let Some(cached) = cache.get_fresh::<Vec<DailyEnsemblePercentiles>>(&cache_key) {
        return pool_direct_dwd_eccc_into_daily_percentiles(Some(cached), cache, lat, lon);
    }
    if open_meteo_in_cooldown(cache) {
        return pool_direct_dwd_eccc_into_daily_percentiles(
            cache.get_stale::<Vec<DailyEnsemblePercentiles>>(&cache_key),
            cache,
            lat,
            lon,
        );
    }

    let url = format!(
        "https://ensemble-api.open-meteo.com/v1/ensemble?latitude={:.3}&longitude={:.3}&models=ecmwf_ifs025,ecmwf_aifs025,gfs_seamless,ncep_aigefs025,ukmo_global_ensemble_20km&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&forecast_days=8&temperature_unit=fahrenheit&precipitation_unit=inch&timezone=America%2FChicago",
        glat, glon
    );

    let resp = match client
        .get(&url)
        .timeout(std::time::Duration::from_secs(6))
        .send()
        .await
    {
        Ok(r) => r,
        Err(_) => {
            return pool_direct_dwd_eccc_into_daily_percentiles(
                cache.get_stale::<Vec<DailyEnsemblePercentiles>>(&cache_key),
                cache,
                lat,
                lon,
            )
        }
    };
    if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
        trip_open_meteo_cooldown_from_resp(cache, &resp);
        return pool_direct_dwd_eccc_into_daily_percentiles(
            cache.get_stale::<Vec<DailyEnsemblePercentiles>>(&cache_key),
            cache,
            lat,
            lon,
        );
    }
    let val: Value = resp.error_for_status().ok()?.json().await.ok()?;

    let d_obj = val.get("daily")?.as_object()?;
    let dates: Vec<String> = d_obj
        .get("time")?
        .as_array()?
        .iter()
        .filter_map(|x| x.as_str().map(|s| s.to_string()))
        .collect();
    if dates.is_empty() {
        return None;
    }

    let mut high_series: Vec<(u8, Vec<Option<f64>>)> = Vec::new();
    let mut low_series: Vec<(u8, Vec<Option<f64>>)> = Vec::new();
    let mut precip_series: Vec<(bool, Vec<Option<f64>>)> = Vec::new();
    let center_id_of = |key: &str| -> u8 {
        if key.contains("ecmwf_aifs") {
            1
        } else if key.contains("ecmwf_ifs") {
            0
        } else if key.contains("aigefs") {
            3
        } else if key.contains("ukmo") {
            4
        } else {
            2 // gfs_seamless
        }
    };

    for (k, v) in d_obj {
        if k.starts_with("temperature_2m_max") {
            if let Some(arr) = v.as_array() {
                high_series.push((center_id_of(k), arr.iter().map(|x| x.as_f64()).collect()));
            }
        } else if k.starts_with("temperature_2m_min") {
            if let Some(arr) = v.as_array() {
                low_series.push((center_id_of(k), arr.iter().map(|x| x.as_f64()).collect()));
            }
        } else if k.starts_with("precipitation_sum") {
            if let Some(arr) = v.as_array() {
                let is_ai = k.contains("aifs") || k.contains("aigefs");
                precip_series.push((is_ai, arr.iter().map(|x| x.as_f64()).collect()));
            }
        }
    }

    if high_series.len() < 10 {
        return None;
    }

    let mut out = Vec::with_capacity(dates.len().min(8));
    for (di, date) in dates.into_iter().take(8).enumerate() {
        let member_highs: Vec<f64> = high_series
            .iter()
            .filter_map(|(_, s)| s.get(di).and_then(|x| *x).filter(|v| v.is_finite()))
            .collect();
        let member_lows: Vec<f64> = low_series
            .iter()
            .filter_map(|(_, s)| s.get(di).and_then(|x| *x).filter(|v| v.is_finite()))
            .collect();
        if member_highs.len() < 10 || member_lows.len() < 10 {
            continue;
        }

        // Check Ashman's D across the 5 sub-ensembles inside `ens182` before pooling with ICON-EPS/GEPS
        let mut hi_center_comps = Vec::new();
        let mut lo_center_comps = Vec::new();
        for cid in 0..5u8 {
            let ch: Vec<f64> = high_series
                .iter()
                .filter(|(c, _)| *c == cid)
                .filter_map(|(_, s)| s.get(di).and_then(|x| *x).filter(|v| v.is_finite()))
                .collect();
            if ch.len() >= 8 {
                if let (Some(q25), Some(q50), Some(q75)) = (percentile(&ch, 0.25), percentile(&ch, 0.50), percentile(&ch, 0.75)) {
                    hi_center_comps.push((q25, q50, q75, ch.len() as f64));
                }
            }
            let cl: Vec<f64> = low_series
                .iter()
                .filter(|(c, _)| *c == cid)
                .filter_map(|(_, s)| s.get(di).and_then(|x| *x).filter(|v| v.is_finite()))
                .collect();
            if cl.len() >= 8 {
                if let (Some(q25), Some(q50), Some(q75)) = (percentile(&cl, 0.25), percentile(&cl, 0.50), percentile(&cl, 0.75)) {
                    lo_center_comps.push((q25, q50, q75, cl.len() as f64));
                }
            }
        }
        let (_, _, _, h_bi_5, h_del_5) = solve_cdf_mixture_quartiles_and_bimodality(&hi_center_comps);
        let (_, _, _, l_bi_5, l_del_5) = solve_cdf_mixture_quartiles_and_bimodality(&lo_center_comps);

        let mut member_precips = Vec::with_capacity(precip_series.len());
        let mut physics_precips = Vec::with_capacity(precip_series.len());
        for (is_ai, series) in &precip_series {
            if let Some(p) = series.get(di).and_then(|x| *x).filter(|v| v.is_finite()) {
                let pv = p.max(0.0);
                member_precips.push(pv);
                if !*is_ai {
                    physics_precips.push(pv);
                }
            }
        }

        let precip_wet_pct = if member_precips.is_empty() {
            None
        } else {
            let wet = member_precips.iter().filter(|&&p| p >= 0.01).count();
            Some((wet as f64 / member_precips.len() as f64) * 100.0)
        };
        // Weight physics ensemble members 75% on upper-tail precip_p90 so MSE-smoothed AI members
        // (82/182) never suppress Arkansas heavy-rain / flash-flood ceilings (KIT Karlsruhe / PNAS 2025).
        let all_p90 = percentile(&member_precips, 0.90).unwrap_or(0.0);
        let eff_p90 = if physics_precips.len() >= 15 {
            let phys_p90 = percentile(&physics_precips, 0.90).unwrap_or(all_p90);
            0.75 * phys_p90 + 0.25 * all_p90
        } else {
            all_p90
        };

        out.push(DailyEnsemblePercentiles {
            date,
            high_p25: percentile(&member_highs, 0.25).unwrap_or(55.0),
            high_p50: percentile(&member_highs, 0.50).unwrap_or(58.0),
            high_p75: percentile(&member_highs, 0.75).unwrap_or(61.0),
            low_p25: percentile(&member_lows, 0.25).unwrap_or(35.0),
            low_p50: percentile(&member_lows, 0.50).unwrap_or(38.0),
            low_p75: percentile(&member_lows, 0.75).unwrap_or(41.0),
            precip_p50: percentile(&member_precips, 0.50).unwrap_or(0.0),
            precip_p90: eff_p90,
            precip_wet_pct,
            member_count: member_highs.len(),
            bimodal_split: h_bi_5 || l_bi_5,
            bimodal_delta_f: match (h_del_5, l_del_5) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            },
        });
    }

    if out.is_empty() {
        return pool_direct_dwd_eccc_into_daily_percentiles(None, cache, lat, lon);
    }

    cache.set(&cache_key, &out, 21600);
    pool_direct_dwd_eccc_into_daily_percentiles(Some(out), cache, lat, lon)
}

/// Fetches our 6-model Physics + AI hybrid ensemble (NOAA GFS+HRRR, NOAA NBM 2.5km, ECMWF IFS,
/// ECMWF AIFS AI, DWD ICON, CMC RDPS+GEM) + 6h cached 133-member probabilistic ensemble percentiles,
/// applies real-time ASOS bias correction + rolling 30-day adaptive station calibration.
/// Pre-warms `om_det` (8s timeout) and `ens182` (5s timeout) concurrently into SQLite so
/// `build_home_forecast` can overlap Open-Meteo network I/O with NWS/CWOP/AFD/SPC/RAOB fetches.
pub async fn prewarm_point_open_meteo(client: &Client, cache: &CacheStore, lat: f64, lon: f64) {
    let glat = snap_model_coord(lat);
    let glon = snap_model_coord(lon);
    let det_cache_key = om_det_cache_key(lat, lon);
    let det_fut = async {
        if cache.get_fresh::<Value>(&det_cache_key).is_some() || open_meteo_in_cooldown(cache) {
            return;
        }
        let models_param = ENSEMBLE_MODELS.join(",");
        let url = format!(
            "https://api.open-meteo.com/v1/forecast?latitude={:.3}&longitude={:.3}&models={}&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,cloud_cover,precipitation_probability,precipitation,rain,snowfall,weather_code,wind_speed_10m,wind_gusts_10m,wind_direction_10m,uv_index,cape,convective_inhibition,freezing_level_height,pressure_msl&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,uv_index_max,weather_code&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=8",
            glat, glon, models_param
        );
        if let Ok(resp) = client
            .get(&url)
            .timeout(std::time::Duration::from_secs(8))
            .send()
            .await
        {
            if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
                trip_open_meteo_cooldown_from_resp(cache, &resp);
            } else if let Ok(ok_resp) = resp.error_for_status() {
                if let Ok(v) = ok_resp.json::<Value>().await {
                    cache.set(&det_cache_key, &v, 21600); // 6-hour global-cycle shared cache (zero-quota S3 HRRR/RRFS/NBM/RTMA + 5m ASOS keep hourly live!)
                }
            }
        }
    };
    let ens_fut = fetch_133_member_daily_percentiles(client, cache, lat, lon);
    let _ = tokio::join!(det_fut, ens_fut);
}

pub async fn fetch_point_ensemble(
    client: &Client,
    cache: &CacheStore,
    loc: &LocationSpec,
    obs: Option<&NwsObs>,
    ml_mos: Option<&crate::services::ml_mos::MlMosEngine>,
) -> Result<PointEnsembleResult> {
    let glat = snap_model_coord(loc.lat);
    let glon = snap_model_coord(loc.lon);
    let models_param = ENSEMBLE_MODELS.join(",");
    let url = format!(
        "https://api.open-meteo.com/v1/forecast?latitude={:.3}&longitude={:.3}&models={}&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,cloud_cover,precipitation_probability,precipitation,rain,snowfall,weather_code,wind_speed_10m,wind_gusts_10m,wind_direction_10m,uv_index,cape,convective_inhibition,freezing_level_height,pressure_msl&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,uv_index_max,weather_code&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=8",
        glat, glon, models_param
    );

    let det_cache_key = om_det_cache_key(loc.lat, loc.lon);
    let det_fut = async {
        if let Some(cached) = cache.get_fresh::<Value>(&det_cache_key) {
            return Ok::<(Value, bool), anyhow::Error>((cached, false));
        }
        if open_meteo_in_cooldown(cache) {
            if let Some(stale) = cache.get_stale::<Value>(&det_cache_key) {
                return Ok((stale, true));
            }
            return Err(anyhow!("Open-Meteo circuit breaker cooldown active"));
        }
        match client
            .get(&url)
            .timeout(std::time::Duration::from_secs(8))
            .send()
            .await
        {
            Ok(resp) => {
                if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
                    let cd = trip_open_meteo_cooldown_from_resp(cache, &resp);
                    if let Some(stale) = cache.get_stale::<Value>(&det_cache_key) {
                        return Ok((stale, true));
                    }
                    return Err(anyhow!("Open-Meteo HTTP 429 (cooldown set for {}m)", cd / 60));
                }
                match resp.error_for_status() {
                    Ok(ok_resp) => {
                        let v: Value = ok_resp.json().await?;
                        cache.set(&det_cache_key, &v, 21600); // 6-hour global-cycle cache (zero-quota S3 HRRR/RRFS/NBM/RTMA + 5m ASOS stay live!)
                        Ok((v, false))
                    }
                    Err(e) => {
                        if let Some(stale) = cache.get_stale::<Value>(&det_cache_key) {
                            return Ok((stale, true));
                        }
                        Err(e.into())
                    }
                }
            }
            Err(e) => {
                if let Some(stale) = cache.get_stale::<Value>(&det_cache_key) {
                    return Ok((stale, true));
                }
                Err(e.into())
            }
        }
    };
    let ens_fut = fetch_133_member_daily_percentiles(client, cache, loc.lat, loc.lon);
    let (det_res, ens133_opt) = tokio::join!(det_fut, ens_fut);
    let (val, used_stale_open_meteo) = det_res?;

    let adaptive: AdaptiveCalibration = cache.compute_adaptive_calibration(&loc.asos_station, 30);

    // Look up 1 km USGS DEM terrain profiles for both the 0.15° snapped Open-Meteo grid point
    // and the user's exact location so mountainous Ozark/Ouachita towns get physical elevation
    // & cold-drainage downscaling with zero extra API calls!
    let dem_dir = ml_mos.map(|m| m.data_dir()).unwrap_or("data");
    let grid_topo_opt = crate::services::topo::lookup_point_topo(dem_dir, glat, glon);
    let loc_topo_opt = crate::services::topo::lookup_point_topo(dem_dir, loc.lat, loc.lon);

    let hourly_obj = val
        .get("hourly")
        .ok_or_else(|| anyhow!("Missing hourly data in ensemble response"))?;
    let daily_obj = val
        .get("daily")
        .ok_or_else(|| anyhow!("Missing daily data in ensemble response"))?;

    let times: Vec<String> = hourly_obj
        .get("time")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    if times.is_empty() {
        return Err(anyhow!("Empty hourly timeline from ensemble API"));
    }

    let now_utc = Utc::now();
    let now_central = now_utc + chrono::Duration::hours(central_utc_offset_hours(now_utc));
    let now_str = now_central.format("%Y-%m-%dT%H:00").to_string();
    let start_idx = times
        .iter()
        .position(|t| t >= &now_str)
        .unwrap_or(0)
        .min(times.len().saturating_sub(1));

    let dwd_icon_snap = crate::services::s3_nwp::get_cached_dwd_icon_direct(cache);
    let eccc_det_snap = crate::services::s3_nwp::get_cached_eccc_direct(cache);
    let obs_temp = obs.and_then(|o| o.temp_f);
    let mut live_obs_weights = Vec::with_capacity(ENSEMBLE_MODELS.len());
    let mut adaptive_mults = Vec::with_capacity(ENSEMBLE_MODELS.len());
    let mut display_weights = Vec::with_capacity(ENSEMBLE_MODELS.len());
    let mut bias_entries = Vec::with_capacity(ENSEMBLE_MODELS.len());
    let mut weighted_bias_sum = 0.0;
    let mut weight_sum = 0.0;

    let start_iso_ref = times.get(start_idx).map(String::as_str).unwrap_or("");
    for (m_idx, m) in ENSEMBLE_MODELS.iter().copied().enumerate() {
        let direct_t = if m_idx == 8 {
            dwd_icon_snap
                .as_ref()
                .and_then(|s| s.sample_hourly_interpolated(&loc.id, loc.lat, loc.lon, start_iso_ref))
                .map(|x| x.0)
        } else if m_idx == 9 {
            eccc_det_snap
                .as_ref()
                .and_then(|s| s.sample_hourly_interpolated(&loc.id, loc.lat, loc.lon, start_iso_ref))
                .map(|x| x.0)
        } else {
            None
        };
        let model_temp = direct_t.or_else(|| read_series_at(hourly_obj, &format!("temperature_2m_{}", m), start_idx));
        let mult_key = if m_idx == 8 && direct_t.is_some() {
            "dwd_icon_direct"
        } else if m_idx == 9 && direct_t.is_some() {
            "eccc_direct"
        } else {
            m
        };
        let adapt_mult = adaptive
            .model_multipliers
            .get(mult_key)
            .or_else(|| adaptive.model_multipliers.get(m))
            .copied()
            .unwrap_or(1.0);
        let prior_short = prior_model_weight(m, 6, false);
        let prior_day = prior_model_weight(m, 24, false);

        let (bias, obs_w) = match (model_temp, obs_temp) {
            (Some(mt), Some(ot)) => {
                let b = mt - ot;
                // Gentle damping so a single nighttime reading never lets a weak global model hijack weights
                let w = (1.0 / (1.0 + b.abs() * 0.25)).clamp(0.55, 1.0);
                (Some(b), w)
            }
            (Some(_), None) => (None, 1.0),
            (None, _) => (None, 0.2),
        };

        let eff_w_short = prior_short * obs_w * adapt_mult;
        let eff_w_display = prior_day * adapt_mult;
        if let Some(b) = bias {
            weighted_bias_sum += b * eff_w_short;
            weight_sum += eff_w_short;
        }
        live_obs_weights.push(obs_w);
        adaptive_mults.push(adapt_mult);
        display_weights.push(eff_w_display);
        bias_entries.push(ModelBiasEntry {
            model: model_display_name(m).into(),
            current_temp_f: model_temp.map(|v| (v * 10.0).round() / 10.0),
            observed_temp_f: obs_temp.map(|v| (v * 10.0).round() / 10.0),
            bias_f: bias.map(|v| (v * 10.0).round() / 10.0),
            weight_pct: 17,
        });
    }

    let total_w: f64 = display_weights.iter().sum::<f64>().max(1e-6);
    for (entry, w) in bias_entries.iter_mut().zip(display_weights.iter()) {
        entry.weight_pct = ((w / total_w) * 100.0).round() as u8;
    }
    let avg_bias = if weight_sum > 0.0 {
        (weighted_bias_sum / weight_sum).clamp(-6.0, 6.0)
    } else {
        0.0
    };

    let weights_for = |lead_hours: usize, is_precip: bool| -> Vec<f64> {
        // Live instantaneous ASOS reading only nudges Hours 0–18; Days 1–7 rely strictly on verified skill!
        let obs_blend = (1.0 - (lead_hours as f64 / 18.0)).clamp(0.0, 1.0);
        ENSEMBLE_MODELS
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let prior = prior_model_weight(m, lead_hours, is_precip);
                if is_precip {
                    prior * adaptive.precip_mult(m)
                } else {
                    let live_factor = 1.0 + (live_obs_weights[i] - 1.0) * obs_blend;
                    prior * live_factor * adaptive_mults[i]
                }
            })
            .collect()
    };

    let weights_for_high = |lead_hours: usize| -> Vec<f64> {
        let obs_blend = (1.0 - (lead_hours as f64 / 18.0)).clamp(0.0, 1.0);
        ENSEMBLE_MODELS
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let prior = prior_model_weight(m, lead_hours, false);
                let live_factor = 1.0 + (live_obs_weights[i] - 1.0) * obs_blend;
                prior * live_factor * adaptive.high_mult(m)
            })
            .collect()
    };

    let weights_for_low = |lead_hours: usize| -> Vec<f64> {
        let obs_blend = (1.0 - (lead_hours as f64 / 18.0)).clamp(0.0, 1.0);
        ENSEMBLE_MODELS
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let prior = prior_low_model_weight(m, lead_hours);
                let live_factor = 1.0 + (live_obs_weights[i] - 1.0) * obs_blend;
                prior * live_factor * adaptive.low_mult(m)
            })
            .collect()
    };

    let nbm_s3_snap = crate::services::s3_nwp::get_cached_nbm_s3(cache);
    let hrrr_s3_snap = crate::services::s3_nwp::get_cached_hrrr_s3(cache);
    let rrfs_s3_snap = crate::services::s3_nwp::get_cached_rrfs_s3(cache);
    let ecmwf_s3_snap = crate::services::s3_nwp::get_cached_ecmwf_s3(cache);
    let aifs_s3_snap = crate::services::s3_nwp::get_cached_ecmwf_aifs(cache);
    let aigfs_s3_snap = crate::services::s3_nwp::get_cached_noaa_aigfs(cache);
    let hrrr_subhf_snap = crate::services::s3_nwp::get_cached_hrrr_subhf(cache);
    let goes_fog_local = crate::services::goes::get_cached_goes(cache)
        .map(|g| g.local_fog_detected(loc.lat, loc.lon))
        .unwrap_or(false);
    let loc_cdi = loc_topo_opt
        .as_ref()
        .map(|t| t.cold_drainage_index)
        .unwrap_or(0.0);
    let loc_elev_ft = loc_topo_opt
        .as_ref()
        .map(|t| t.elev_ft)
        .unwrap_or_else(|| crate::services::ml_mos::estimate_arkansas_elevation_ft(loc.lat, loc.lon));

    // Resolve live 3 km HRRR/RRFS snowpack depth & topsoil moisture once for land-surface bust protection
    let local_snow_depth_in = hrrr_s3_snap
        .as_ref()
        .and_then(|s| s.lookup_city(&loc.id, loc.lat, loc.lon))
        .map(|c| c.snow_depth_in)
        .unwrap_or(0.0)
        .max(
            rrfs_s3_snap
                .as_ref()
                .and_then(|s| s.lookup_city(&loc.id, loc.lat, loc.lon))
                .map(|c| c.snow_depth_in)
                .unwrap_or(0.0),
        );
    let local_soil_moist_pct = hrrr_s3_snap
        .as_ref()
        .and_then(|s| s.lookup_city(&loc.id, loc.lat, loc.lon))
        .and_then(|c| c.soil_moisture_pct)
        .or_else(|| {
            rrfs_s3_snap
                .as_ref()
                .and_then(|s| s.lookup_city(&loc.id, loc.lat, loc.lon))
                .and_then(|c| {
                    c.soil_moisture_pct.or_else(|| {
                        c.soilw_10cm
                            .filter(|&w| w > 0.02 && w <= 1.0)
                            .map(|w| ((w - 0.08) / 0.30 * 100.0).clamp(0.0, 100.0))
                    })
                })
        });
    let cur_month_ct = chrono::Datelike::month(&now_central);
    let today_ct_iso = now_central.format("%Y-%m-%d").to_string();

    // Hoist loop-invariant unit check, per-date solar cache, and trailing 6h precip/PoP arrays
    // before the 36-hour loop (eliminates 216+ redundant JSON scans & matches train_ml_mos_v3 `p06`/`q06`!)
    let frz_unit_is_m = val
        .pointer("/hourly_units/freezing_level_height_gfs_seamless")
        .or_else(|| val.pointer("/hourly_units/freezing_level_height_ecmwf_ifs"))
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("m"))
        .unwrap_or(false);
    let mut solar_by_date: HashMap<String, Option<solar::SolarTimes>> = HashMap::new();
    let pre_start = start_idx.saturating_sub(5);
    let pre_end = (start_idx + 36).min(times.len());
    let mut pre_hr_precip: Vec<f64> = Vec::with_capacity(pre_end.saturating_sub(pre_start));
    let mut pre_hr_pop: Vec<f64> = Vec::with_capacity(pre_end.saturating_sub(pre_start));
    for qi in pre_start..pre_end {
        let lead_q = qi.saturating_sub(start_idx);
        let w_pq = weights_for(lead_q, true);
        let mut qp = collect_indexed_models_at(hourly_obj, "precipitation", qi);
        if let Some(q_iso) = times.get(qi) {
            if let Some((_, _, _, _, _, dq)) = dwd_icon_snap
                .as_ref()
                .and_then(|s| s.sample_hourly_interpolated(&loc.id, loc.lat, loc.lon, q_iso))
            {
                upsert_indexed_val(&mut qp, 8, dq.max(0.0));
            }
            if let Some((_, _, _, _, _, eq)) = eccc_det_snap
                .as_ref()
                .and_then(|s| s.sample_hourly_interpolated(&loc.id, loc.lat, loc.lon, q_iso))
            {
                upsert_indexed_val(&mut qp, 9, eq.max(0.0));
            }
        }
        pre_hr_precip.push(weighted_mean_indexed(&qp, &w_pq).unwrap_or(0.0).max(0.0));
        let qpop = collect_indexed_models_at(hourly_obj, "precipitation_probability", qi);
        pre_hr_pop.push(weighted_mean_indexed(&qpop, &w_pq).unwrap_or(0.0).clamp(0.0, 100.0));
    }

    let mut hourly = Vec::new();
    let mut hr_forcing_forecast: Vec<crate::services::road_weather::RoadForcingHour> = Vec::with_capacity(36);
    let ct_off_now = central_utc_offset_hours(now_utc);
    let mut peak_cape = 0i32;
    let mut peak_gust = 0i32;
    let mut peak_precip_in = 0.0_f64;
    let mut min_freezing_level_ft = 18_000.0_f64;
    let mut storm_hours: Vec<String> = Vec::new();
    let mut hr0_wdir_opt: Option<f64> = None;
    let mut raw_hr_temps: Vec<f64> = Vec::with_capacity(36);
    let mut front_detected_offset: Option<usize> = None;

    for offset in 0..36 {
        let idx = start_idx + offset;
        if idx >= times.len() {
            break;
        }
        let t_iso = &times[idx];
        let hr_date = t_iso.get(0..10).unwrap_or("");
        let hr_num = t_iso.get(11..13).and_then(|h| h.parse::<u32>().ok());
        // Smooth diurnal weighting: afternoon high weights near 3:30 PM, nocturnal low weights near 3:30 AM
        let high_phase = (0.5
            * (1.0
                + (((hr_num.unwrap_or(12) as f64) - 15.5) * std::f64::consts::PI / 12.0).cos()))
            .clamp(0.0, 1.0);
        let w_hi_hr = weights_for_high(offset);
        let w_lo_hr = weights_for_low(offset);
        let w_temp: Vec<f64> = w_hi_hr
            .iter()
            .zip(w_lo_hr.iter())
            .map(|(wh, wl)| wh * high_phase + wl * (1.0 - high_phase))
            .collect();
        let w_pcp = weights_for(offset, true);

        let mut temps = collect_indexed_models_at(hourly_obj, "temperature_2m", idx);
        let mut dews = collect_indexed_models_at(hourly_obj, "dew_point_2m", idx);
        let rhs = collect_indexed_models_at(hourly_obj, "relative_humidity_2m", idx);
        let pops = collect_indexed_models_at(hourly_obj, "precipitation_probability", idx);
        let mut precips = collect_indexed_models_at(hourly_obj, "precipitation", idx);
        let snows = collect_indexed_models_at(hourly_obj, "snowfall", idx);
        let mut winds = collect_indexed_models_at(hourly_obj, "wind_speed_10m", idx);
        let mut gusts = collect_indexed_models_at(hourly_obj, "wind_gusts_10m", idx);
        let wdirs = collect_indexed_models_at(hourly_obj, "wind_direction_10m", idx);
        let capes = collect_indexed_models_at(hourly_obj, "cape", idx);
        let uvs = collect_indexed_models_at(hourly_obj, "uv_index", idx);
        let wcodes = collect_indexed_models_at(hourly_obj, "weather_code", idx);
        let frz_lvls = collect_indexed_models_at(hourly_obj, "freezing_level_height", idx);

        // Overlay direct zero-quota DWD ICON 13km (`opendata.dwd.de`) onto slot 8 (`icon_seamless`)
        // and ECCC RDPS 10km + GDPS 15km (`dd.weather.gc.ca`) onto slot 9 (`gem_seamless`),
        // keeping Open-Meteo `icon_seamless` & `gem_seamless` 100% active whenever direct caches are absent!
        let mut used_dwd_hr = false;
        let mut used_eccc_hr = false;
        if let Some((dt, dd, dw, dg, _dc, dq)) = dwd_icon_snap
            .as_ref()
            .and_then(|s| s.sample_hourly_interpolated(&loc.id, loc.lat, loc.lon, t_iso))
        {
            upsert_indexed_val(&mut temps, 8, dt);
            if let Some(d_v) = dd { upsert_indexed_val(&mut dews, 8, d_v); }
            if let Some(w_v) = dw { upsert_indexed_val(&mut winds, 8, w_v); }
            if let Some(g_v) = dg { upsert_indexed_val(&mut gusts, 8, g_v); }
            upsert_indexed_val(&mut precips, 8, dq.max(0.0));
            used_dwd_hr = true;
        }
        if let Some((et, ed, ew, eg, _ec, eq)) = eccc_det_snap
            .as_ref()
            .and_then(|s| s.sample_hourly_interpolated(&loc.id, loc.lat, loc.lon, t_iso))
        {
            upsert_indexed_val(&mut temps, 9, et);
            if let Some(d_v) = ed { upsert_indexed_val(&mut dews, 9, d_v); }
            if let Some(w_v) = ew { upsert_indexed_val(&mut winds, 9, w_v); }
            if let Some(g_v) = eg { upsert_indexed_val(&mut gusts, 9, g_v); }
            upsert_indexed_val(&mut precips, 9, eq.max(0.0));
            used_eccc_hr = true;
        }

        let cur_wdir_opt = weighted_circular_mean_indexed(&wdirs, &w_temp);
        let cur_wind_raw = weighted_mean_indexed(&winds, &w_temp).unwrap_or(5.0);
        let ens_temp_probe = weighted_mean_indexed(&temps, &w_temp).unwrap_or(55.0);
        if offset == 0 {
            hr0_wdir_opt = cur_wdir_opt;
        } else if front_detected_offset.is_none() && offset < 12 {
            if let (Some(w0), Some(wh)) = (hr0_wdir_opt, cur_wdir_opt) {
                let dtheta = ((wh - w0 + 540.0) % 360.0 - 180.0).abs();
                if dtheta >= 60.0 && cur_wind_raw >= 6.0 {
                    front_detected_offset = Some(offset);
                }
            }
            if front_detected_offset.is_none() && offset >= 3 {
                let dt3 = ens_temp_probe - raw_hr_temps[offset - 3];
                if dt3 <= -8.0 || dt3 >= 10.0 {
                    front_detected_offset = Some(offset);
                }
            }
        }
        raw_hr_temps.push(ens_temp_probe);
        // Smooth Front-Aware Kalman exponential persistence: ramps 1.0 -> 0.55 -> 0.15 across frontal passage (zero hard cliff!)
        let front_mult = match front_detected_offset {
            None => 1.0,
            Some(fo) if offset <= fo => 0.55,
            Some(_) => 0.15,
        };
        let bias_corr = if offset < 12 {
            avg_bias * (-(offset as f64) / 4.5).exp() * 0.65 * front_mult
        } else {
            0.0
        };

        let has_hr_model_bias =
            !adaptive.model_high_bias_f.is_empty() && !adaptive.model_low_bias_f.is_empty();
        let debiased_temps: Vec<(usize, f64)> = temps
            .iter()
            .map(|&(mi, v)| {
                let bkey = if mi == 8 && used_dwd_hr {
                    Some("dwd_icon_direct")
                } else if mi == 9 && used_eccc_hr {
                    Some("eccc_direct")
                } else {
                    ENSEMBLE_MODELS.get(mi).copied()
                };
                let b_hi = bkey
                    .and_then(|m| adaptive.model_high_bias_f.get(m))
                    .copied()
                    .unwrap_or(0.0);
                let b_lo = bkey
                    .and_then(|m| adaptive.model_low_bias_f.get(m))
                    .copied()
                    .unwrap_or(0.0);
                let b = high_phase * b_hi + (1.0 - high_phase) * b_lo;
                (mi, v - b)
            })
            .collect();
        let ens_temp_raw = weighted_mean_indexed(&temps, &w_temp)
            .unwrap_or_else(|| temps.first().map(|(_, v)| *v).unwrap_or(55.0));
        let ens_temp_deb = weighted_mean_indexed(&debiased_temps, &w_temp).unwrap_or(ens_temp_raw);
        let applied_hr_online_bias = ens_temp_raw - ens_temp_deb;
        let t_half_raw =
            weighted_half_spread_indexed(&debiased_temps, &w_temp, ens_temp_deb, 1.0, 5.5);
        let (rh_min_raw, rh_max_raw) = weighted_range_indexed(&rhs, &w_temp, 3.0);

        let pcp_vals: Vec<f64> = precips.iter().map(|(_, v)| *v).collect();
        let snow_vals: Vec<f64> = snows.iter().map(|(_, v)| *v).collect();
        let precip_med = weighted_mean_indexed(&precips, &w_pcp).unwrap_or(0.0);
        let precip_p90 = percentile(&pcp_vals, 0.9).unwrap_or(0.0);
        let snow_med = percentile(&snow_vals, 0.5).unwrap_or(0.0);
        let pop_raw = weighted_mean_indexed(&pops, &w_pcp).unwrap_or_else(|| {
            if precip_p90 >= 0.05 {
                60.0
            } else if precip_p90 >= 0.01 {
                30.0
            } else {
                5.0
            }
        });
        let pop = pop_raw.round().clamp(0.0, 100.0) as u8;

        let cape = capes.iter().map(|(_, v)| *v).fold(0.0_f64, f64::max).round() as i32;
        let gust_raw_max = gusts.iter().map(|(_, v)| *v).fold(0.0_f64, f64::max);
        let hr_adapt_scale = ((offset as f64 - 2.0) / 6.0).clamp(0.0, 1.0);
        let wind_raw_f = (weighted_mean_indexed(&winds, &w_temp).unwrap_or(5.0)
            - adaptive.hourly_wind_bias_mph * hr_adapt_scale)
            .max(0.0);
        let wind = wind_raw_f.round() as i32;
        let uv = (uvs.iter().map(|(_, v)| *v).fold(0.0_f64, f64::max) * 10.0).round() / 10.0;

        let wcode = dominant_wcode_weighted(&wcodes, &w_pcp);

        // Phase 1 Arkansas Hourly & Multi-Hazard ML-MOS v3 calibration (fed raw un-debiased temps matching training)
        let ens_temp_mid = ens_temp_raw;
        let ens_dew_mid = weighted_mean_indexed(&dews, &w_temp).unwrap_or(ens_temp_mid - 10.0);
        let clouds_h = collect_indexed_models_at(hourly_obj, "cloud_cover", idx);
        let cloud_est = weighted_mean_indexed(&clouds_h, &w_temp)
            .map(|c| c.clamp(0.0, 100.0))
            .unwrap_or_else(|| match wcode {
                0 => 10.0,
                1 => 25.0,
                2 => 55.0,
                3 | 45 | 48 => 85.0,
                _ => 92.0,
            });
        let hr_ml = if let Some(mos) = ml_mos.filter(|m| m.has_hourly_models()) {
            let gfs_t = temps.iter().find(|(i, _)| *i == 0).map(|(_, v)| *v).unwrap_or(ens_temp_mid);
            let nbm_t = temps.iter().find(|(i, _)| *i == 1).map(|(_, v)| *v).unwrap_or(ens_temp_mid);
            let gfs_d = dews.iter().find(|(i, _)| *i == 0).map(|(_, v)| *v).unwrap_or(ens_dew_mid);
            let nbm_d = dews.iter().find(|(i, _)| *i == 1).map(|(_, v)| *v).unwrap_or(ens_dew_mid);
            let wdir_deg = weighted_circular_mean_indexed(&wdirs, &w_temp).unwrap_or(180.0);
            // Match train_ml_mos_v3.py trailing 6-hour QPF (`q06`) and trailing 6-hour max PoP (`p06`)
            let q6_start = idx.saturating_sub(5).saturating_sub(pre_start);
            let q6_end = (idx + 1).min(pre_end).saturating_sub(pre_start);
            let precip_6h: f64 = pre_hr_precip
                .get(q6_start..q6_end)
                .map(|s| s.iter().sum())
                .unwrap_or(0.0);
            let pop_6h_max: f64 = pre_hr_pop
                .get(q6_start..q6_end)
                .and_then(|s| s.iter().copied().reduce(f64::max))
                .unwrap_or(pop_raw)
                .max(pop_raw);
            let doy = chrono::NaiveDate::parse_from_str(hr_date, "%Y-%m-%d")
                .map(|d| chrono::Datelike::ordinal(&d))
                .unwrap_or(180);
            let gust_for_ml = weighted_mean_indexed(&gusts, &w_temp).unwrap_or(gust_raw_max).max(wind_raw_f);
            // Evaluate winter p-type using live bias-adjusted temp so Arctic surges aren't missed
            let pre_cal_temp = ens_temp_mid - bias_corr;
            mos.predict_hourly_adjustments(&crate::services::ml_mos::MlMosHourlyInput {
                ens_temp_f: ens_temp_mid,
                ens_dew_f: ens_dew_mid,
                nbm_minus_gfs_temp_f: (nbm_t - gfs_t).clamp(-22.0, 22.0),
                nbm_minus_gfs_dew_f: (nbm_d - gfs_d).clamp(-22.0, 22.0),
                wind_mph: wind_raw_f,
                gust_mph: gust_for_ml,
                wind_dir_deg: wdir_deg,
                cloud_cover_pct: cloud_est,
                pop_pct: pop_6h_max,
                precip_in: precip_6h.max(precip_med),
                lead_h: (offset + 1) as f64,
                local_hour: hr_num.unwrap_or(12),
                day_of_year: doy,
                lat: loc.lat,
                lon: loc.lon,
                eval_winter_ptype: (precip_p90 >= 0.01 || wcode >= 51) && wcode < 95 && pre_cal_temp <= 44.0,
            })
        } else {
            crate::services::ml_mos::MlMosHourlyAdjustment::default()
        };

        // Smooth handoff from live ASOS bias_corr (Hours 0–5) to ML-MOS v3 + smoothly interpolated diurnal bias (Hours 6–35)
        let ml_temp_scale = if offset < 6 {
            0.45 + 0.55 * (offset as f64 / 6.0)
        } else {
            1.0
        };
        let ml_temp_shift = hr_ml.temp_delta_f * ml_temp_scale;
        let smooth_blk_bias = smooth_diurnal_block_bias(
            &adaptive.hourly_temp_bias_by_block,
            hr_num.unwrap_or(12) as f64,
        );
        let block_mean_bias = 0.25 * adaptive.hourly_temp_bias_by_block.iter().sum::<f64>();
        let hr_diurnal_corr = if has_hr_model_bias {
            (smooth_blk_bias - block_mean_bias).clamp(-2.0, 2.0) * hr_adapt_scale
        } else {
            smooth_blk_bias * hr_adapt_scale
        };
        // Look up native 2.5–3 km Direct AWS S3 hourly guidance (NBM v4.3 + HRRR 3 km + RRFS 3 km)
        // and blend into the RAW BASE temperature BEFORE applying Kalman/ML-MOS/DEM/snowpack shifts
        // so 100% of our live local calibration is preserved instead of 55% wiped out!
        let nbm_hr = nbm_s3_snap
            .as_ref()
            .and_then(|s| s.lookup_hourly(&loc.id, loc.lat, loc.lon, t_iso));
        let hrrr_hr = hrrr_s3_snap
            .as_ref()
            .and_then(|s| s.lookup_hourly(&loc.id, loc.lat, loc.lon, t_iso));
        let rrfs_hr = rrfs_s3_snap
            .as_ref()
            .and_then(|s| s.lookup_hourly(&loc.id, loc.lat, loc.lon, t_iso));
        let nbm_t = nbm_hr.as_deref().and_then(|n| n.temp_f).filter(|v| v.is_finite() && (-35.0..=125.0).contains(v));
        let hrrr_t = hrrr_hr.as_deref().and_then(|h| h.temp_f).filter(|v| v.is_finite() && (-35.0..=125.0).contains(v));
        let rrfs_t = rrfs_hr.as_deref().and_then(|r| r.temp_f).filter(|v| v.is_finite() && (-35.0..=125.0).contains(v));
        // Smooth taper past hour 24 so HRRR/NBM horizon ends produce zero step discontinuity
        let s3_fade = if offset <= 24 {
            1.0
        } else {
            (1.0 - ((offset - 24) as f64 / 14.0) * 0.45).clamp(0.55, 1.0)
        };
        let (s3_raw_sum, s3_w_total) = {
            let mut s = 0.0_f64;
            let mut w = 0.0_f64;
            if let Some(nt) = nbm_t { s += nt * 0.23 * s3_fade; w += 0.23 * s3_fade; }
            if let Some(ht) = hrrr_t { s += ht * 0.17 * s3_fade; w += 0.17 * s3_fade; }
            if let Some(rt) = rrfs_t { s += rt * 0.12 * s3_fade; w += 0.12 * s3_fade; }
            (s, w)
        };
        // Deduplicate Open-Meteo NBM/HRRR/RRFS (indices 1, 2, 3) when native 2.5–3 km Direct AWS S3
        // hourly values exist so ECMWF IFS/AIFS/ICON/GEM/GFS retain ~25–30% global diversity AND
        // Open-Meteo `ncep_nbm_conus` bias never leaks onto direct S3 NBM v5.1!
        let mut w_temp_non_dup = w_temp.clone();
        if nbm_t.is_some() && w_temp_non_dup.len() > 1 { w_temp_non_dup[1] = 0.0; }
        if hrrr_t.is_some() && w_temp_non_dup.len() > 2 { w_temp_non_dup[2] = 0.0; }
        if rrfs_t.is_some() && w_temp_non_dup.len() > 3 { w_temp_non_dup[3] = 0.0; }
        let ens_temp_non_dup = weighted_mean_indexed(&temps, &w_temp_non_dup).unwrap_or(ens_temp_raw);
        let ens_temp_non_dup_deb =
            weighted_mean_indexed(&debiased_temps, &w_temp_non_dup).unwrap_or(ens_temp_non_dup);
        let nbm_s3_hr_bias = {
            let b_hi = adaptive.model_high_bias_f.get("noaa_nbm_s3").copied().unwrap_or(0.0);
            let b_lo = adaptive.model_low_bias_f.get("noaa_nbm_s3").copied().unwrap_or(0.0);
            high_phase * b_hi + (1.0 - high_phase) * b_lo
        };
        let (base_temp, eff_hr_online_bias) = if s3_w_total > 0.0 {
            let bt = ens_temp_non_dup * (1.0 - s3_w_total) + s3_raw_sum;
            let s3_deb_sum = {
                let mut s = 0.0_f64;
                if let Some(nt) = nbm_t { s += (nt - nbm_s3_hr_bias) * 0.23 * s3_fade; }
                if let Some(ht) = hrrr_t {
                    let hb = high_phase * adaptive.model_high_bias_f.get("gfs_hrrr").copied().unwrap_or(0.0)
                        + (1.0 - high_phase) * adaptive.model_low_bias_f.get("gfs_hrrr").copied().unwrap_or(0.0);
                    s += (ht - hb) * 0.17 * s3_fade;
                }
                if let Some(rt) = rrfs_t {
                    let rb = high_phase * adaptive.model_high_bias_f.get("ncep_rrfs_conus").copied().unwrap_or(0.0)
                        + (1.0 - high_phase) * adaptive.model_low_bias_f.get("ncep_rrfs_conus").copied().unwrap_or(0.0);
                    s += (rt - rb) * 0.12 * s3_fade;
                }
                s
            };
            let bt_deb = ens_temp_non_dup_deb * (1.0 - s3_w_total) + s3_deb_sum;
            (bt, bt - bt_deb)
        } else {
            (ens_temp_raw, applied_hr_online_bias)
        };
        let net_hr_shift = combine_daily_temp_shift(
            eff_hr_online_bias + bias_corr + hr_diurnal_corr,
            ml_temp_shift,
        );
        let hr_month = chrono::NaiveDate::parse_from_str(hr_date, "%Y-%m-%d")
            .map(|d| chrono::Datelike::month(&d))
            .unwrap_or(cur_month_ct);
        // Scale snapped 0.15° DEM shift by non-S3 fraction so native 2.5–3 km S3 terrain isn't double-shifted
        let hr_topo_shift = snapped_grid_topo_delta_with_pcaps_f(
            grid_topo_opt.as_ref(),
            loc_topo_opt.as_ref(),
            high_phase,
            cloud_est,
            wind_raw_f,
            hr_month,
            base_temp,
        ) * (1.0 - s3_w_total * 0.70);
        // Decay morning/f01 snowpack across lead hours when daytime air temperatures rise above freezing
        // so a 0.2" dawn dusting doesn't cool Hour +30 at 50°F by -2°F!
        let eff_hr_snow_in = if local_snow_depth_in > 0.0 && base_temp > 34.0 {
            let melt_rate_in_per_hr = ((base_temp - 34.0) * 0.015).clamp(0.0, 0.35);
            (local_snow_depth_in - melt_rate_in_per_hr * (offset as f64 * 0.5)).max(0.0)
        } else {
            local_snow_depth_in
        };
        let hr_land_shift = crate::services::s3_nwp::snow_soil_albedo_temp_shift_f(
            eff_hr_snow_in,
            local_soil_moist_pct,
            high_phase,
            cloud_est,
            wind_raw_f,
            hr_month,
        );
        let t_center_final = base_temp + net_hr_shift + hr_topo_shift + hr_land_shift;
        // Blend S3 high-res dewpoint consistently (with matching deduplication) so final T/Td/RH stay locked!
        let nbm_d = nbm_hr.as_deref().and_then(|n| n.dew_f).filter(|v| v.is_finite() && (-45.0..=95.0).contains(v));
        let hrrr_d = hrrr_hr.as_deref().and_then(|h| h.dew_f).filter(|v| v.is_finite() && (-45.0..=95.0).contains(v));
        let rrfs_d = rrfs_hr.as_deref().and_then(|r| r.dew_f).filter(|v| v.is_finite() && (-45.0..=95.0).contains(v));
        let mut w_dew_non_dup = w_temp.clone();
        if nbm_d.is_some() && w_dew_non_dup.len() > 1 { w_dew_non_dup[1] = 0.0; }
        if hrrr_d.is_some() && w_dew_non_dup.len() > 2 { w_dew_non_dup[2] = 0.0; }
        if rrfs_d.is_some() && w_dew_non_dup.len() > 3 { w_dew_non_dup[3] = 0.0; }
        let ens_dew_non_dup = weighted_mean_indexed(&dews, &w_dew_non_dup).unwrap_or(ens_dew_mid);
        let base_dew = {
            let mut s = 0.0_f64;
            let mut w = 0.0_f64;
            if let Some(nd) = nbm_d { s += nd * 0.23 * s3_fade; w += 0.23 * s3_fade; }
            if let Some(hd) = hrrr_d { s += hd * 0.17 * s3_fade; w += 0.17 * s3_fade; }
            if let Some(rd) = rrfs_d { s += rd * 0.12 * s3_fade; w += 0.12 * s3_fade; }
            if w > 0.0 { ens_dew_non_dup * (1.0 - w) + s } else { ens_dew_mid }
        };
        let final_dew = (base_dew + hr_ml.dewpoint_delta_f).min(t_center_final);

        let pop = match nbm_hr.as_deref().and_then(|n| n.pop_pct).filter(|v| v.is_finite()) {
            Some(np) => {
                // Deduplicate Open-Meteo NBM (index 1) from hourly PoP before blending S3 NBM PoP
                let mut w_pcp_nd = w_pcp.clone();
                if w_pcp_nd.len() > 1 { w_pcp_nd[1] = 0.0; }
                let pop_nd = weighted_mean_indexed(&pops, &w_pcp_nd).unwrap_or(pop_raw);
                (0.65 * pop_nd + 0.35 * np).round().clamp(0.0, 100.0) as u8
            }
            None => pop,
        };
        let wind = match (
            nbm_hr.as_deref().and_then(|n| n.wind_mph).filter(|v| v.is_finite()),
            hrrr_hr.as_deref().and_then(|h| h.wind_mph).filter(|v| v.is_finite()),
        ) {
            (Some(nw), Some(hw)) => {
                let mut w_wnd_nd = w_temp.clone();
                if w_wnd_nd.len() > 1 { w_wnd_nd[1] = 0.0; }
                if w_wnd_nd.len() > 2 { w_wnd_nd[2] = 0.0; }
                let base_w = (weighted_mean_indexed(&winds, &w_wnd_nd).unwrap_or(wind_raw_f)
                    - adaptive.hourly_wind_bias_mph * hr_adapt_scale)
                    .max(0.0);
                (0.55 * base_w + 0.25 * nw + 0.20 * hw).round().max(0.0) as i32
            }
            (Some(nw), None) => {
                let mut w_wnd_nd = w_temp.clone();
                if w_wnd_nd.len() > 1 { w_wnd_nd[1] = 0.0; }
                let base_w = (weighted_mean_indexed(&winds, &w_wnd_nd).unwrap_or(wind_raw_f)
                    - adaptive.hourly_wind_bias_mph * hr_adapt_scale)
                    .max(0.0);
                (0.65 * base_w + 0.35 * nw).round().max(0.0) as i32
            }
            _ => wind,
        };
        let t_min = (t_center_final - t_half_raw).round() as i32;
        let t_max = ((t_center_final + t_half_raw).round() as i32).max(t_min + 1);

        // Enforce exact Magnus T/Td/RH parity using final calibrated temperature & dewpoint
        let rh_half_spread = (0.5 * (rh_max_raw - rh_min_raw)).clamp(3.0, 12.0);
        let rh_center_cal = crate::services::ml_mos::magnus_rh_pct(t_center_final, final_dew);
        let rh_min = (rh_center_cal - rh_half_spread).round().clamp(5.0, 100.0) as u8;
        let rh_max = (rh_center_cal + rh_half_spread).round().clamp(rh_min as f64, 100.0) as u8;

        // Calibrate peak wind gusts consistently from weighted mean gust (zero cliff at 6 mph / 10 mph!)
        let mean_gust = weighted_mean_indexed(&gusts, &w_temp).unwrap_or(gust_raw_max).max(wind_raw_f);
        let gust_cal_f = if hr_ml.gust_delta_mph.abs() > 0.05 {
            let adjusted = (mean_gust + hr_ml.gust_delta_mph).max(wind_raw_f);
            if wcode >= 95 || cape >= 800 || gust_raw_max >= 45.0 {
                adjusted.max(gust_raw_max * 0.85)
            } else {
                adjusted
            }
        } else if wcode >= 95 || cape >= 800 || gust_raw_max >= 45.0 {
            mean_gust.max(gust_raw_max * 0.85)
        } else {
            mean_gust
        };
        let gust_min_f = (wind as f64).clamp(0.0, 130.0);
        let gust_safe = if gust_cal_f.is_finite() { gust_cal_f.round() } else { gust_min_f };
        let gust = gust_safe.clamp(gust_min_f, 130.0) as i32;

        if offset < 24 {
            let cin_vals = collect_indexed_models_at(hourly_obj, "convective_inhibition", idx);
            let cin_mag = weighted_mean_indexed(&cin_vals, &w_temp).unwrap_or(0.0).abs();
            let eff_cape = if cin_mag >= 220.0 {
                0
            } else if cin_mag >= 140.0 {
                cape / 2
            } else {
                cape
            };
            if eff_cape > peak_cape {
                peak_cape = eff_cape;
            }
            if gust > peak_gust {
                peak_gust = gust;
            }
            if precip_p90 > peak_precip_in {
                peak_precip_in = precip_p90;
            }
            for (_, fl_val) in &frz_lvls {
                let fl_ft = if frz_unit_is_m { *fl_val * 3.28084 } else { *fl_val };
                if fl_ft.is_finite() && fl_ft >= 0.0 && fl_ft < min_freezing_level_ft {
                    min_freezing_level_ft = fl_ft;
                }
            }
        }

        let mut precip_type = classify_precip_type_ml(
            wcode,
            t_min,
            t_max,
            snow_med,
            precip_p90,
            hr_ml.winter_frozen_prob,
            hr_ml.winter_ice_prob,
        );
        // Reinforce cold-season precip-type using direct 3 km HRRR categorical p-type; fall through cleanly
        // to ECMWF 925/850/700 hPa Birk wet-bulb warm-nose whenever HRRR reports "None"/"Rain"!
        // Gate on hourly center temp (<= 34.5°F) so high-spread 38°F afternoon hours don't inherit daily ice!
        let hr_mid_f = (t_min + t_max) as f64 * 0.5;
        if (pop >= 20 || precip_p90 >= 0.01) && hr_mid_f <= 34.5 && wcode < 95 {
            let hrrr_winter_hit = hrrr_hr.as_deref().and_then(|h| match h.winter_ptype.as_str() {
                "Freezing Rain" | "Sleet" => Some(h.winter_ptype.as_str()),
                "Snow" if precip_type == "Rain" && hr_mid_f <= 33.5 => Some("Snow"),
                _ => None,
            });
            if let Some(hp) = hrrr_winter_hit {
                precip_type = hp.to_string();
            } else if let Some(ec_day) = ecmwf_s3_snap
                .as_ref()
                .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, hr_date))
            {
                if ec_day.winter_profile == "Freezing Rain" && hr_mid_f <= 33.5 {
                    precip_type = "Freezing Rain".to_string();
                } else if matches!(ec_day.winter_profile.as_str(), "Sleet" | "Wintry Mix")
                    && hr_mid_f <= 33.5
                    && precip_type == "Rain"
                {
                    precip_type = ec_day.winter_profile.clone();
                } else if ec_day.winter_profile == "Snow" && hr_mid_f <= 32.5 && precip_type == "Rain" {
                    precip_type = "Snow".to_string();
                }
            }
        }
        let wmo_temp_for_label = if wcode == 45 || wcode == 48 {
            hr_mid_f.round() as i32
        } else {
            t_min
        };
        let (mut cond_text, mut icon) = wmo_code_to_label_icon(wcode, wmo_temp_for_label, snow_med);
        let mut eff_wcode_fzfg = wcode;
        // Reconcile condition, icon, AND precip_type on dry hours so phantom Snow/Ice NEVER bleeds into Daily cards!
        if pop < 15 && precip_p90 < 0.01 && wcode >= 51 {
            precip_type = "None".into();
            eff_wcode_fzfg = 0;
            cond_text = if cloud_est >= 75.0 { "Mostly Cloudy".into() } else if cloud_est >= 40.0 { "Partly Cloudy".into() } else { "Mostly Clear".into() };
            icon = if cloud_est >= 75.0 { "cloudy".into() } else if cloud_est >= 40.0 { "partly-cloudy".into() } else { "clear".into() };
        } else if precip_type == "Freezing Rain" {
            cond_text = "Freezing Rain".into();
            icon = "ice".into();
        } else if precip_type == "Wintry Mix" || precip_type == "Sleet" {
            cond_text = "Wintry Mix".into();
            icon = "ice".into();
        } else if precip_type == "Snow" {
            cond_text = if wcode == 85 || wcode == 86 { "Snow Showers".into() } else { "Snow".into() };
            icon = "snow".into();
        } else if precip_type == "Rain" && (icon == "snow" || icon == "ice") {
            cond_text = "Light Rain".into();
            icon = "rain".into();
        }
        let severity = classify_precip_severity(pop, precip_med, precip_p90, cape, gust, wcode);

        if offset < 24 && (wcode >= 95 || (cape >= 600 && precip_p90 >= 0.08) || gust >= 45) {
            storm_hours.push(format_hour_label(t_iso));
        }

        let sol = solar_by_date
            .entry(hr_date.to_string())
            .or_insert_with(|| solar::sunrise_sunset_for_str(loc.lat, loc.lon, hr_date))
            .clone();
        let (is_sunrise, sunrise_time) = match (&sol, hr_num) {
            (Some(s), Some(h)) if h == s.sunrise_hour => (true, Some(s.sunrise_label.clone())),
            _ => (false, None),
        };
        let (is_sunset, sunset_time) = match (&sol, hr_num) {
            (Some(s), Some(h)) if h == s.sunset_hour => (true, Some(s.sunset_label.clone())),
            _ => (false, None),
        };

        let hr_press_inhg = weighted_mean_indexed(
            &collect_indexed_models_at(hourly_obj, "pressure_msl", idx),
            &w_temp,
        )
        .filter(|v| (930.0..=1067.0).contains(v))
        .map(|hpa| ((hpa * 0.029529983) * 100.0).round() / 100.0);

        // Preserve native HRRR/NBM dewpoint depression relative to calibrated `hr_mid_f` so a warm-biased
        // raw model dewpoint never creates artificial 100% saturation against a cooler calibrated temperature!
        let hr_dew_f = hrrr_hr
            .as_deref()
            .and_then(|h| match (h.temp_f, h.dew_f) {
                (Some(mt), Some(md)) => Some(hr_mid_f - (mt - md).max(0.0)),
                (None, Some(md)) => Some(md),
                _ => None,
            })
            .or_else(|| {
                nbm_hr.as_deref().and_then(|n| match (n.temp_f, n.dew_f) {
                    (Some(mt), Some(md)) => Some(hr_mid_f - (mt - md).max(0.0)),
                    (None, Some(md)) => Some(md),
                    _ => None,
                })
            })
            .unwrap_or_else(|| compute_dewpoint_f(hr_mid_f, (rh_min as f64 + rh_max as f64) * 0.5))
            .min(hr_mid_f);
        let hr_is_overnight = hr_num.map(|h| h >= 21 || h <= 10).unwrap_or(false);
        let (hr_fzfg_pct, hr_vis_mi) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: hr_mid_f,
            dewpoint_f: hr_dew_f,
            wind_mph: wind as f64,
            cloud_pct: cloud_est,
            precip_in: precip_med.max(precip_p90 * 0.5),
            precip_type: precip_type.as_str(),
            wmo_code: eff_wcode_fzfg,
            hrrr_vis_mi: hrrr_hr.as_deref().and_then(|h| h.vis_mi),
            nbm_vis_mi: nbm_hr.as_deref().and_then(|n| n.vis_mi),
            nbm_vis_lt1_pct: nbm_hr.as_deref().and_then(|n| n.vis_lt1_pct),
            cold_drainage_index: loc_cdi,
            goes_fog_active: offset < 3 && goes_fog_local,
            live_fzfg_obs: offset < 2 && obs.map(|o| o.freezing_fog).unwrap_or(false),
            live_vis_mi: if offset < 2 { obs.and_then(|o| o.visibility_mi) } else { None },
            live_has_precip_or_obstruction: offset < 2
                && obs.map(|o| o.has_precip_or_obstruction).unwrap_or(false),
            is_overnight_or_morning: hr_is_overnight,
        });
        if hr_fzfg_pct >= 55 && precip_type == "None" {
            cond_text = "Freezing Fog".into();
            icon = "fog".into();
        }

        hr_forcing_forecast.push(crate::services::road_weather::RoadForcingHour {
            valid_utc: parse_ct_iso_to_utc(t_iso, ct_off_now),
            air_temp_f: hr_mid_f,
            dewpoint_f: hr_dew_f,
            wind_mph: (wind as f64).max(0.0),
            cloud_pct: cloud_est,
            precip_in: precip_med.max(0.0),
            pop_pct: pop as f64,
            is_frozen_precip: matches!(
                precip_type.as_str(),
                "Snow" | "Sleet" | "Wintry Mix" | "Freezing Rain"
            ),
            is_freezing_fog: hr_fzfg_pct >= 25,
            snow_cover_in: eff_hr_snow_in,
        });

        hourly.push(HourlyForecast {
            time_iso: t_iso.clone(),
            hour_label: format_hour_label(t_iso),
            temp_min_f: t_min,
            temp_max_f: t_max,
            precip_chance_pct: pop,
            precip_severity: severity,
            precip_type,
            humidity_min_pct: rh_min,
            humidity_max_pct: rh_max,
            condition: cond_text,
            icon,
            uv_index: uv,
            wind_mph: wind,
            is_sunrise_hour: is_sunrise,
            is_sunset_hour: is_sunset,
            sunrise_time,
            sunset_time,
            pressure_inhg: hr_press_inhg,
            visibility_mi: hr_vis_mi.map(|v| (v * 100.0).round() / 100.0),
            freezing_fog_pct: (hr_fzfg_pct > 0).then_some(hr_fzfg_pct),
            bridge_temp_f: None,
            road_temp_f: None,
            bridge_ice_risk_pct: None,
            road_ice_risk_pct: None,
            pavement_state: None,
        });
    }

    // Solve 1D METRo multi-layer heat-conduction PDE (12h spin-up + 36h calibrated forecast)
    // for elevated concrete bridge decks vs. highway asphalt roadbeds, and extract [t10, t50, t90] arrival quantiles!
    let spinup_start = start_idx.saturating_sub(12);
    let spinup_cnt = start_idx.saturating_sub(spinup_start);
    let mut road_forcings_full: Vec<crate::services::road_weather::RoadForcingHour> =
        Vec::with_capacity(spinup_cnt + hr_forcing_forecast.len());
    let w_spin_t = weights_for(0, false);
    let w_spin_p = weights_for(0, true);
    for sp_i in spinup_start..start_idx {
        let sp_iso = &times[sp_i];
        let sp_t = weighted_mean_indexed(&collect_indexed_models_at(hourly_obj, "temperature_2m", sp_i), &w_spin_t)
            .unwrap_or(50.0);
        let sp_d = weighted_mean_indexed(&collect_indexed_models_at(hourly_obj, "dew_point_2m", sp_i), &w_spin_t)
            .unwrap_or(sp_t - 6.0)
            .min(sp_t);
        let sp_w = weighted_mean_indexed(&collect_indexed_models_at(hourly_obj, "wind_speed_10m", sp_i), &w_spin_t)
            .unwrap_or(5.0)
            .max(0.0);
        let sp_c = weighted_mean_indexed(&collect_indexed_models_at(hourly_obj, "cloud_cover", sp_i), &w_spin_t)
            .unwrap_or(40.0)
            .clamp(0.0, 100.0);
        let sp_p = weighted_mean_indexed(&collect_indexed_models_at(hourly_obj, "precipitation", sp_i), &w_spin_p)
            .unwrap_or(0.0)
            .max(0.0);
        let sp_pop = weighted_mean_indexed(
            &collect_indexed_models_at(hourly_obj, "precipitation_probability", sp_i),
            &w_spin_p,
        )
        .unwrap_or(0.0)
        .clamp(0.0, 100.0);
        road_forcings_full.push(crate::services::road_weather::RoadForcingHour {
            valid_utc: parse_ct_iso_to_utc(sp_iso, ct_off_now),
            air_temp_f: sp_t,
            dewpoint_f: sp_d,
            wind_mph: sp_w,
            cloud_pct: sp_c,
            precip_in: sp_p,
            pop_pct: sp_pop,
            is_frozen_precip: sp_t <= 32.5 && sp_p >= 0.01,
            is_freezing_fog: false,
            snow_cover_in: local_snow_depth_in,
        });
    }
    road_forcings_full.extend_from_slice(&hr_forcing_forecast);
    let road_solved_all = crate::services::road_weather::solve_bridge_and_road_series(
        loc.lat,
        loc.lon,
        loc_elev_ft,
        &road_forcings_full,
    );
    let road_solved_36 = road_solved_all.get(spinup_cnt..).unwrap_or(&[]);
    for (h, rw) in hourly.iter_mut().zip(road_solved_36.iter()) {
        h.bridge_temp_f = Some(rw.bridge_temp_f);
        h.road_temp_f = Some(rw.road_temp_f);
        h.bridge_ice_risk_pct = (rw.bridge_ice_risk_pct > 0).then_some(rw.bridge_ice_risk_pct);
        h.road_ice_risk_pct = (rw.road_ice_risk_pct > 0).then_some(rw.road_ice_risk_pct);
        h.pavement_state = Some(rw.pavement_state.clone());
        // Radiatively sub-freezing bridge deck under dense marginal fog (air 32.3–33.8°F, vis <= 1.5 mi)
        // accretes supercooled rime on elevated overpasses before 2m shelter air hits 32.0°F!
        if rw.bridge_temp_f <= 32.0
            && rw.bridge_frost_rime
            && h.precip_type == "None"
            && h.visibility_mi.unwrap_or(10.0) <= 1.5
        {
            let cur_fz = h.freezing_fog_pct.unwrap_or(0);
            let rime_floor = rw.bridge_ice_risk_pct.min(45);
            if rime_floor > cur_fz && rime_floor >= 20 {
                h.freezing_fog_pct = Some(rime_floor);
            }
        }
    }
    let road_summary = crate::services::road_weather::summarize_road_weather(
        &hr_forcing_forecast,
        road_solved_36,
    );
    let arrival_timings = compute_hazard_arrival_quantiles(
        hourly_obj,
        &times,
        start_idx,
        &today_ct_iso,
        &hourly,
        &weights_for(12, true),
        &weights_for_low(12),
        nbm_s3_snap.as_ref(),
        hrrr_s3_snap.as_ref(),
        rrfs_s3_snap.as_ref(),
        dwd_icon_snap.as_ref(),
        eccc_det_snap.as_ref(),
        loc,
        loc_elev_ft,
        &road_forcings_full,
        spinup_cnt,
        road_solved_36,
    );

    let dates: Vec<String> = daily_obj
        .get("time")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let ens_by_date: HashMap<String, DailyEnsemblePercentiles> = ens133_opt
        .as_ref()
        .map(|list| list.iter().cloned().map(|e| (e.date.clone(), e)).collect())
        .unwrap_or_default();
    let ensemble_member_count = ens133_opt
        .as_ref()
        .and_then(|l| l.iter().map(|e| e.member_count).max())
        .unwrap_or(0);

    let mut weekly = Vec::new();
    // Filter out yesterday's expired date if a cached `om_det` payload crosses 00:00 Central Time
    // (prevents all 7 forecast cards shifting back 1 full day between 00:00 and 01:00 CT!)
    let mut valid_days: Vec<(usize, &String)> = dates
        .iter()
        .enumerate()
        .filter(|(_, d)| d.as_str() >= today_ct_iso.as_str())
        .take(7)
        .collect();
    if valid_days.is_empty() {
        valid_days = dates.iter().enumerate().take(7).collect();
    }
    for (d_idx, (raw_d_idx, date_str)) in valid_days.into_iter().enumerate() {
        let lead_h = d_idx * 24 + 12;
        let w_temp = weights_for(lead_h, false);
        let mut w_high = weights_for_high(lead_h);
        let mut w_low = weights_for_low(lead_h);
        let mut w_pcp = weights_for(lead_h, true);

        let mut highs = collect_indexed_models_at(daily_obj, "temperature_2m_max", raw_d_idx);
        let mut lows = collect_indexed_models_at(daily_obj, "temperature_2m_min", raw_d_idx);
        let pops = collect_indexed_models_at(daily_obj, "precipitation_probability_max", raw_d_idx);
        let mut psums = collect_indexed_models_at(daily_obj, "precipitation_sum", raw_d_idx);
        let uvs = collect_indexed_models_at(daily_obj, "uv_index_max", raw_d_idx);
        let wcodes = collect_indexed_models_at(daily_obj, "weather_code", raw_d_idx);

        // Overlay direct zero-quota DWD ICON 13km (`opendata.dwd.de`) onto slot 8 and
        // ECCC RDPS 10km + GDPS 15km (`dd.weather.gc.ca`) onto slot 9 while keeping Open-Meteo backups 100% intact!
        let dwd_day_opt = dwd_icon_snap
            .as_ref()
            .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, date_str));
        if let Some(dd) = dwd_day_opt {
            if let Some(th) = dd.tmax_f.filter(|v| v.is_finite() && (-30.0..=125.0).contains(v)) {
                upsert_indexed_val(&mut highs, 8, th);
            }
            if let Some(tl) = dd.tmin_f.filter(|v| v.is_finite() && (-35.0..=110.0).contains(v)) {
                upsert_indexed_val(&mut lows, 8, tl);
            }
            if dd.qpf_in.is_finite() && dd.qpf_in >= 0.0 {
                upsert_indexed_val(&mut psums, 8, dd.qpf_in);
            }
        }
        let eccc_day_opt = eccc_det_snap
            .as_ref()
            .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, date_str));
        if let Some(ed) = eccc_day_opt {
            if let Some(th) = ed.tmax_f.filter(|v| v.is_finite() && (-30.0..=125.0).contains(v)) {
                upsert_indexed_val(&mut highs, 9, th);
            }
            if let Some(tl) = ed.tmin_f.filter(|v| v.is_finite() && (-35.0..=110.0).contains(v)) {
                upsert_indexed_val(&mut lows, 9, tl);
            }
            if ed.qpf_in.is_finite() && ed.qpf_in >= 0.0 {
                upsert_indexed_val(&mut psums, 9, ed.qpf_in);
            }
        }

        // Extreme-Tail "Gray Swan" Pure-Physics Guard (Sun et al. 2025 PNAS; KIT Karlsruhe 2025–2026):
        // Strictly evaluate PURE physics NWP (HRRR=2, RRFS=3, ECMWF IFS=5, ICON=8, GEM=9; plus GFS=0, UKMO=7
        // for precip) — EXCLUDING NBM v5.1 (index 1, which internally blends AIFS/AIGFS) — so MSE-smoothed
        // global AI models (indices 4 & 6) are damped 60% whenever physics detects an Arkansas tail event!
        let phys_min_lo = lows
            .iter()
            .filter(|(mi, _)| matches!(*mi, 2 | 3 | 5 | 8 | 9))
            .map(|(_, v)| *v)
            .fold(f64::INFINITY, f64::min);
        let phys_max_hi = highs
            .iter()
            .filter(|(mi, _)| matches!(*mi, 2 | 3 | 5 | 8 | 9))
            .map(|(_, v)| *v)
            .fold(f64::NEG_INFINITY, f64::max);
        let phys_max_pcp = psums
            .iter()
            .filter(|(mi, _)| matches!(*mi, 0 | 2 | 3 | 5 | 7 | 8 | 9))
            .map(|(_, v)| *v)
            .fold(0.0_f64, f64::max);
        if phys_min_lo <= 26.0 {
            w_low[4] *= 0.40;
            w_low[6] *= 0.40;
        }
        if phys_max_hi >= 95.0 {
            w_high[4] *= 0.40;
            w_high[6] *= 0.40;
        }
        if phys_max_pcp >= 2.0 {
            w_pcp[4] *= 0.40;
            w_pcp[6] *= 0.40;
        }

        // Diurnal-aware live ASOS persistence:
        // Early morning (00:00-09:00) informs Today's Low; midday/afternoon (10:00-17:00) informs Today's High;
        // evening (18:00-23:00) informs TOMORROW morning's Low (`d_idx == 1`), NEVER today's passed morning low!
        let local_hr_now = chrono::Timelike::hour(&now_central);
        let (live_bias_hi, live_bias_lo) = if d_idx == 0 {
            if (10..=17).contains(&local_hr_now) {
                (avg_bias * 0.40, 0.0)
            } else if local_hr_now <= 9 {
                (0.0, avg_bias * 0.40)
            } else {
                (0.0, 0.0)
            }
        } else if d_idx == 1 && local_hr_now >= 18 {
            (0.0, avg_bias * 0.35)
        } else {
            (0.0, 0.0)
        };

        // Per-model online bias removal BEFORE weighted blending (eliminates +5-7°F GFS/AI-GFS/UKMO warm-low
        // drag and -4°F UKMO/GEM cold-high drag while preserving all 8 models' synoptic diversity!)
        let has_per_model_bias = !adaptive.model_high_bias_f.is_empty() && !adaptive.model_low_bias_f.is_empty();
        let used_dwd_hi = dwd_day_opt.and_then(|d| d.tmax_f).filter(|v| v.is_finite() && (-30.0..=125.0).contains(v)).is_some();
        let used_dwd_lo = dwd_day_opt.and_then(|d| d.tmin_f).filter(|v| v.is_finite() && (-35.0..=110.0).contains(v)).is_some();
        let used_eccc_hi = eccc_day_opt.and_then(|d| d.tmax_f).filter(|v| v.is_finite() && (-30.0..=125.0).contains(v)).is_some();
        let used_eccc_lo = eccc_day_opt.and_then(|d| d.tmin_f).filter(|v| v.is_finite() && (-35.0..=110.0).contains(v)).is_some();
        let debiased_highs: Vec<(usize, f64)> = highs
            .iter()
            .map(|&(mi, v)| {
                let bkey = if mi == 8 && used_dwd_hi {
                    Some("dwd_icon_direct")
                } else if mi == 9 && used_eccc_hi {
                    Some("eccc_direct")
                } else {
                    ENSEMBLE_MODELS.get(mi).copied()
                };
                let b = bkey
                    .and_then(|m| adaptive.model_high_bias_f.get(m))
                    .copied()
                    .unwrap_or(0.0);
                (mi, v - b)
            })
            .collect();
        let debiased_lows: Vec<(usize, f64)> = lows
            .iter()
            .map(|&(mi, v)| {
                let bkey = if mi == 8 && used_dwd_lo {
                    Some("dwd_icon_direct")
                } else if mi == 9 && used_eccc_lo {
                    Some("eccc_direct")
                } else {
                    ENSEMBLE_MODELS.get(mi).copied()
                };
                let b = bkey
                    .and_then(|m| adaptive.model_low_bias_f.get(m))
                    .copied()
                    .unwrap_or(0.0);
                (mi, v - b)
            })
            .collect();

        // Look up Direct AWS S3 NOAA NBM v4.3 (true 12-hour continuous TMAX/TMIN) BEFORE post-processing
        // and deduplicate Open-Meteo's 1h-clipped `ncep_nbm_conus` (index 1) so S3 NBM anchors the raw
        // consensus WITHOUT wiping out 48-55% of ML-MOS v5.1, PCAPS DEM, snowpack, and online bias!
        let nbm_s3_day = nbm_s3_snap
            .as_ref()
            .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, date_str));
        let nbm_s3_hi_opt = nbm_s3_day
            .as_ref()
            .and_then(|d| d.tmax_f)
            .filter(|v| v.is_finite() && (-30.0..=125.0).contains(v));
        // Cold-front morning-TMIN vs 24h calendar-day-low guard: NBM S3 TMIN covers 00Z–12Z (morning low only).
        // When a strong afternoon/evening cold front drops temperatures sharply before midnight CT (e.g., 53°F morning
        // vs 31°F late-evening calendar min), skip 12h morning-only S3 TMIN and keep calendar-day `ncep_nbm_conus`!
        let cal_lo_ref: Option<f64> = lows
            .iter()
            .find(|(mi, _)| *mi == 1)
            .map(|(_, v)| *v)
            .or_else(|| {
                let mut vs: Vec<f64> = lows.iter().map(|(_, v)| *v).collect();
                if vs.is_empty() {
                    None
                } else {
                    vs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    Some(vs[vs.len() / 2])
                }
            });
        let nbm_s3_lo_opt = nbm_s3_day
            .as_ref()
            .and_then(|d| d.tmin_f)
            .filter(|v| v.is_finite() && (-30.0..=110.0).contains(v))
            .filter(|&nl| cal_lo_ref.map(|cl| nl - cl <= 5.0).unwrap_or(true));
        if nbm_s3_hi_opt.is_some()
            && highs.iter().any(|(mi, _)| *mi != 1 && w_high.get(*mi).copied().unwrap_or(0.0) > 0.0)
            && w_high.len() > 1
        {
            w_high[1] = 0.0;
        }
        if nbm_s3_lo_opt.is_some()
            && lows.iter().any(|(mi, _)| *mi != 1 && w_low.get(*mi).copied().unwrap_or(0.0) > 0.0)
            && w_low.len() > 1
        {
            w_low[1] = 0.0;
        }
        // Preserve full Open-Meteo weights (`w_wcode`) for weather codes & hourly wet-hour detection
        // (direct S3 NBM does not carry WMO weather codes), while zeroing Open-Meteo `ncep_nbm_conus`
        // (index 1) in `w_pcp` whenever direct AWS S3 NBM v5.1 supplies calibrated PoP & QPF!
        let w_wcode = w_pcp.clone();
        if nbm_s3_day.is_some()
            && pops.iter().any(|(mi, _)| *mi != 1 && w_pcp.get(*mi).copied().unwrap_or(0.0) > 0.0)
            && w_pcp.len() > 1
        {
            w_pcp[1] = 0.0;
        }

        // Track raw un-debiased consensus alongside per-model debiased consensus so LightGBM ML-MOS
        // receives raw inputs matching its training distribution and combine_daily_temp_shift sees the
        // full online debiasing shift (preventing 2x bias double-correction!).
        let hi_om_raw = weighted_mean_indexed(&highs, &w_high)
            .unwrap_or_else(|| highs.first().map(|(_, v)| *v).unwrap_or(58.0));
        let lo_om_raw = weighted_mean_indexed(&lows, &w_low)
            .unwrap_or_else(|| lows.first().map(|(_, v)| *v).unwrap_or(38.0));
        let hi_om_deb = weighted_mean_indexed(&debiased_highs, &w_high).unwrap_or(hi_om_raw);
        let lo_om_deb = weighted_mean_indexed(&debiased_lows, &w_low).unwrap_or(lo_om_raw);

        // Calibrated deduplicated NBM v5.1 anchor (true 24h CT calendar-day TMAX/TMIN + 6h-combined PoP):
        // causal walk-forward replay (n=559 AR station-days) shows 48%/45% D0–3 (36% D4–6) optimizes
        // combined MAE (-0.245°F) & within-±3°F (+5.3%) without double-counting Open-Meteo NBM!
        let (w_nbm_hi, w_nbm_lo) = if d_idx <= 3 {
            (0.48_f64, 0.45_f64)
        } else {
            (0.36_f64, 0.36_f64)
        };
        let nbm_hi_bias = adaptive.model_high_bias_f.get("noaa_nbm_s3").copied().unwrap_or(0.0);
        let nbm_lo_bias = adaptive.model_low_bias_f.get("noaa_nbm_s3").copied().unwrap_or(0.0);
        let (hi_center_raw, hi_center, w_nbm_hi_used) = match nbm_s3_hi_opt {
            Some(nh) => (
                hi_om_raw * (1.0 - w_nbm_hi) + nh * w_nbm_hi,
                hi_om_deb * (1.0 - w_nbm_hi) + (nh - nbm_hi_bias) * w_nbm_hi,
                w_nbm_hi,
            ),
            None => (hi_om_raw, hi_om_deb, 0.0),
        };
        let (lo_center_raw, lo_center, w_nbm_lo_used) = match nbm_s3_lo_opt {
            Some(nl) => (
                lo_om_raw * (1.0 - w_nbm_lo) + nl * w_nbm_lo,
                lo_om_deb * (1.0 - w_nbm_lo) + (nl - nbm_lo_bias) * w_nbm_lo,
                w_nbm_lo,
            ),
            None => (lo_om_raw, lo_om_deb, 0.0),
        };
        let applied_online_hi_bias = hi_center_raw - hi_center;
        let applied_online_lo_bias = lo_center_raw - lo_center;
        // Center Open-Meteo deterministic spread on `hi_om_deb`/`lo_om_deb` (eliminating parallel-axis S3-shift bias!)
        // and convert `weighted_half_spread_indexed` (`1.15σ` -> `1.2816σ`, factor `1.1144x`) INDEPENDENTLY
        // from 182-member IQR (`0.6745σ` -> `1.2816σ`, factor `1.90x`) BEFORE blending so 80% intervals never inflate to 97%!
        let hi_det_half = weighted_half_spread_indexed(&debiased_highs, &w_high, hi_om_deb, 1.25, 5.5);
        let lo_det_half = weighted_half_spread_indexed(&debiased_lows, &w_low, lo_om_deb, 1.25, 5.5);
        let mut hi_half_80 = (hi_det_half * (1.2816 / 1.15)).clamp(1.4, 7.5);
        let mut lo_half_80 = (lo_det_half * (1.2816 / 1.15)).clamp(1.4, 7.5);

        // Preserve our sharp NBM/adaptive-calibrated center while using true 182-member global ensemble IQR
        // strictly to calibrate uncertainty spread width (prevents coarse 0.25°-0.5° global ensembles from
        // re-injecting cold-high / warm-low diurnal bias into Arkansas forecasts).
        if let Some(e133) = ens_by_date.get(date_str) {
            let spread_w = if d_idx == 0 { 0.30 } else { 0.50 };
            let hi_ens_80 = (0.5 * (e133.high_p75 - e133.high_p25) * 1.90).clamp(1.4, 7.5);
            hi_half_80 = (hi_half_80 * (1.0 - spread_w) + hi_ens_80 * spread_w).clamp(1.4, 7.5);

            let lo_ens_80 = (0.5 * (e133.low_p75 - e133.low_p25) * 1.90).clamp(1.4, 7.5);
            lo_half_80 = (lo_half_80 * (1.0 - spread_w) + lo_ens_80 * spread_w).clamp(1.4, 7.5);
        }
        let hi_min_f = hi_center_raw - hi_half_80 * 0.55;
        let lo_max_f = lo_center_raw + hi_half_80.min(lo_half_80) * 0.55;

        // Group hourly steps by exact calendar date prefix (DST-safe on 23h/25h transition days)
        // AND track coincident wet-hour thermal profile so dry-freeze morning + warm-rain afternoon
        // days NEVER trigger false "Freezing Rain" icons!
        let mut day_rh_vals = Vec::new();
        let mut day_dew_vals = Vec::new();
        let mut day_wind_vals = Vec::new();
        let mut day_cloud_vals = Vec::new();
        let mut predawn_wind_vals = Vec::new();
        let mut predawn_cloud_vals = Vec::new();
        let mut predawn_dew_vals = Vec::new();
        let mut morn_min_temp_f = f64::INFINITY;
        let mut eve_min_temp_f = f64::INFINITY;
        let mut day_press_hpa = Vec::new();
        let mut day_snow_in = 0.0_f64;
        let mut wet_min_tw_f = f64::INFINITY;
        let mut wet_min_t_f = f64::INFINITY;
        let mut wet_hours_cnt = 0usize;
        let mut wet_ice_code_hours = 0usize;
        let mut wet_snow_code_hours = 0usize;
        for (hi, ts) in times.iter().enumerate() {
            if ts.get(0..10) != Some(date_str.as_str()) {
                continue;
            }
            let hr_ct_opt = ts.get(11..13).and_then(|s| s.parse::<u32>().ok());
            let is_predawn = hr_ct_opt.map(|h| (2..=7).contains(&h)).unwrap_or(false);
            let rhs_h = collect_indexed_models_at(hourly_obj, "relative_humidity_2m", hi);
            if let Some(m) = weighted_mean_indexed(&rhs_h, &w_temp) {
                day_rh_vals.push(m);
            }
            let dews_h = collect_indexed_models_at(hourly_obj, "dew_point_2m", hi);
            let dm_opt = weighted_mean_indexed(&dews_h, &w_temp);
            if let Some(dm) = dm_opt {
                day_dew_vals.push(dm);
                if is_predawn {
                    predawn_dew_vals.push(dm);
                }
            }
            let winds_h = collect_indexed_models_at(hourly_obj, "wind_speed_10m", hi);
            if let Some(wm) = weighted_mean_indexed(&winds_h, &w_temp) {
                day_wind_vals.push(wm);
                if is_predawn {
                    predawn_wind_vals.push(wm);
                }
            }
            let clouds_h = collect_indexed_models_at(hourly_obj, "cloud_cover", hi);
            if let Some(cm) = weighted_mean_indexed(&clouds_h, &w_temp) {
                let c_clamped = cm.clamp(0.0, 100.0);
                day_cloud_vals.push(c_clamped);
                if is_predawn {
                    predawn_cloud_vals.push(c_clamped);
                }
            }
            if let Some(hr_ct) = hr_ct_opt {
                if hr_ct <= 9 || hr_ct >= 19 {
                    let t_h_sub = collect_indexed_models_at(hourly_obj, "temperature_2m", hi);
                    if let Some(tm_sub) = weighted_mean_indexed(&t_h_sub, &w_temp) {
                        if hr_ct <= 9 && tm_sub < morn_min_temp_f {
                            morn_min_temp_f = tm_sub;
                        }
                        if hr_ct >= 19 && tm_sub < eve_min_temp_f {
                            eve_min_temp_f = tm_sub;
                        }
                    }
                }
            }
            let press_h = collect_indexed_models_at(hourly_obj, "pressure_msl", hi);
            if let Some(pm) = weighted_mean_indexed(&press_h, &w_temp) {
                if (930.0..=1067.0).contains(&pm) {
                    day_press_hpa.push(pm);
                }
            }
            let snow_h = collect_indexed_models_at(hourly_obj, "snowfall", hi);
            if let Some(sm) = weighted_mean_indexed(&snow_h, &w_pcp) {
                day_snow_in += sm.max(0.0);
            }
            let pcp_h = collect_indexed_models_at(hourly_obj, "precipitation", hi);
            let pcp_hr_val = weighted_mean_indexed(&pcp_h, &w_wcode).unwrap_or(0.0);
            let wc_h = collect_indexed_models_at(hourly_obj, "weather_code", hi);
            let wc_hr = dominant_wcode_weighted(&wc_h, &w_wcode);
            if pcp_hr_val >= 0.01 || wc_hr >= 51 {
                wet_hours_cnt += 1;
                if matches!(wc_hr, 56 | 57 | 66 | 67) {
                    wet_ice_code_hours += 1;
                } else if matches!(wc_hr, 71 | 73 | 75 | 77 | 85 | 86) {
                    wet_snow_code_hours += 1;
                }
                let t_h = collect_indexed_models_at(hourly_obj, "temperature_2m", hi);
                if let Some(tm) = weighted_mean_indexed(&t_h, &w_temp) {
                    if tm < wet_min_t_f {
                        wet_min_t_f = tm;
                    }
                    let dm = dm_opt.unwrap_or(tm - 4.0);
                    let tw_c = crate::services::raob::wet_bulb_pressure_c(
                        (tm - 32.0) * 5.0 / 9.0,
                        (dm - 32.0) * 5.0 / 9.0,
                        1013.25,
                    );
                    let tw_f = tw_c * 9.0 / 5.0 + 32.0;
                    if tw_f < wet_min_tw_f {
                        wet_min_tw_f = tw_f;
                    }
                }
            }
        }
        let rh_min = day_rh_vals
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min)
            .clamp(10.0, 100.0);
        let rh_max = day_rh_vals
            .iter()
            .cloned()
            .fold(0.0_f64, f64::max)
            .clamp(rh_min, 100.0);
        let (humidity_min_pct, humidity_max_pct) = if day_rh_vals.is_empty() {
            (45, 80)
        } else {
            (rh_min.round() as u8, rh_max.round() as u8)
        };
        let _day_rh_mean = if day_rh_vals.is_empty() {
            65.0
        } else {
            day_rh_vals.iter().sum::<f64>() / day_rh_vals.len() as f64
        };
        let day_dew_mean = if day_dew_vals.is_empty() {
            ((hi_min_f + lo_max_f) * 0.5) - 10.0
        } else {
            day_dew_vals.iter().sum::<f64>() / day_dew_vals.len() as f64
        };
        let day_wind_mean = if day_wind_vals.is_empty() {
            7.0
        } else {
            day_wind_vals.iter().sum::<f64>() / day_wind_vals.len() as f64
        };

        let psum_vals: Vec<f64> = psums.iter().map(|(_, v)| *v).collect();
        let mut p90_sum = percentile(&psum_vals, 0.9).unwrap_or(0.0);
        if let Some(e133) = ens_by_date.get(date_str) {
            p90_sum = p90_sum * 0.6 + e133.precip_p90 * 0.4;
        }
        let mut ens_precip_mean = weighted_mean_indexed(&psums, &w_pcp).unwrap_or(0.0).max(0.0);
        // Mirror verification.rs: blend direct AWS S3 NBM v5.1 daily QPF back into `ens_precip_mean`
        // (since `w_pcp[1]` was zeroed above to prevent Open-Meteo NBM double-counting!)
        if let Some(ref nbm_d) = nbm_s3_day {
            if nbm_d.qpf_in.is_finite() && nbm_d.qpf_in >= 0.0 {
                ens_precip_mean = ens_precip_mean * 0.65 + nbm_d.qpf_in * 0.35;
            }
        }
        let wcode = dominant_wcode_weighted(&wcodes, &w_wcode);
        let cloud_est = if !day_cloud_vals.is_empty() {
            (day_cloud_vals.iter().sum::<f64>() / day_cloud_vals.len() as f64).clamp(0.0, 100.0)
        } else {
            match wcode {
                0 => 10.0,
                1 => 25.0,
                2 => 55.0,
                3 | 45 | 48 => 85.0,
                _ => 90.0,
            }
        };

        // Blend NBM/GFS deterministic PoP with true 133-member multi-center wet-fraction probability (>= 0.01")
        // for improved Brier Skill Score on Days 1–7.
        let det_pop = weighted_mean_indexed(&pops, &w_pcp)
            .unwrap_or_else(|| if p90_sum >= 0.1 { 50.0 } else { 10.0 });

        // Apply verified Arkansas ML-MOS (LightGBM) conditional bias & wet-day calibration
        // Feed raw un-debiased centers matching training distribution.
        let day_date_opt = chrono::NaiveDate::parse_from_str(date_str, "%Y-%m-%d").ok();
        let day_month = day_date_opt
            .map(|d| chrono::Datelike::month(&d))
            .unwrap_or(cur_month_ct);
        let ml_adj = if let Some(mos) = ml_mos.filter(|m| m.is_active()) {
            let ens_hi_mid = hi_center_raw;
            let ens_lo_mid = lo_center_raw;
            let gfs_hi = highs.iter().find(|(i, _)| *i == 0).map(|(_, v)| *v).unwrap_or(ens_hi_mid);
            let nbm_hi = nbm_s3_hi_opt
                .or_else(|| highs.iter().find(|(i, _)| *i == 1).map(|(_, v)| *v))
                .unwrap_or(ens_hi_mid);
            let gfs_lo = lows.iter().find(|(i, _)| *i == 0).map(|(_, v)| *v).unwrap_or(ens_lo_mid);
            let nbm_lo = nbm_s3_lo_opt
                .or_else(|| lows.iter().find(|(i, _)| *i == 1).map(|(_, v)| *v))
                .unwrap_or(ens_lo_mid);
            let doy = day_date_opt
                .map(|d| chrono::Datelike::ordinal(&d))
                .unwrap_or(180);
            // Match `train_ml_mos_v4.py:638` & `train_ml_mos_v6.py`: allow full Arctic-front NBM-GFS spread
            // (±22°F) and compute exact Magnus RH at `(0.5 * (ens_hi + ens_lo), day_dew_mean)`!
            let diff_hi = (nbm_hi - gfs_hi).clamp(-22.0, 22.0);
            let diff_lo = (nbm_lo - gfs_lo).clamp(-22.0, 22.0);
            let mos_rh_pct = crate::services::ml_mos::magnus_rh_pct(
                0.5 * (ens_hi_mid + ens_lo_mid),
                day_dew_mean,
            );
            let predawn_wind_mph = (!predawn_wind_vals.is_empty())
                .then(|| predawn_wind_vals.iter().sum::<f64>() / predawn_wind_vals.len() as f64);
            let predawn_cloud_pct = (!predawn_cloud_vals.is_empty())
                .then(|| predawn_cloud_vals.iter().sum::<f64>() / predawn_cloud_vals.len() as f64);
            let predawn_dew_f = (!predawn_dew_vals.is_empty())
                .then(|| predawn_dew_vals.iter().sum::<f64>() / predawn_dew_vals.len() as f64);
            let evening_fropa_drop_f = (morn_min_temp_f.is_finite() && eve_min_temp_f.is_finite())
                .then_some((eve_min_temp_f - morn_min_temp_f).clamp(-25.0, 15.0));
            mos.predict_daily_adjustments(&crate::services::ml_mos::MlMosInput {
                ens_high_f: ens_hi_mid,
                ens_low_f: ens_lo_mid,
                model_hi_spread_f: diff_hi.abs(),
                model_lo_spread_f: diff_lo.abs(),
                nbm_minus_gfs_hi_f: diff_hi,
                nbm_minus_gfs_lo_f: diff_lo,
                dewpoint_mean_f: day_dew_mean,
                rh_mean_pct: mos_rh_pct,
                wind_mean_mph: day_wind_mean,
                cloud_cover_pct: cloud_est,
                ens_precip_in: ens_precip_mean,
                det_pop_pct: det_pop,
                day_of_year: doy,
                lat: loc.lat,
                lon: loc.lon,
                lead_day: d_idx,
                predawn_wind_mph,
                predawn_cloud_pct,
                predawn_dew_f,
                evening_fropa_drop_f,
            })
        } else {
            crate::services::ml_mos::MlMosAdjustment::default()
        };

        // Sky-regime conditioned adaptive diurnal bias:
        // When per-model online debiasing already removed each model's mean bias above, apply ONLY
        // the clear-vs-cloudy sky-regime *differential* (`regime - overall`) so we NEVER double-correct!
        let clear_frac = ((100.0 - cloud_est) / 80.0).clamp(0.0, 1.0)
            * (1.0 - (det_pop / 80.0).clamp(0.0, 1.0))
            * if ens_precip_mean >= 0.10 { 0.25 } else { 1.0 };
        let (regime_hi_raw, regime_lo_raw) = adaptive.daily_bias_for_sky(clear_frac);
        let (regime_hi_corr, regime_lo_corr) = if has_per_model_bias {
            (
                (regime_hi_raw - adaptive.high_bias_corr_f).clamp(-2.0, 2.0),
                (regime_lo_raw - adaptive.low_bias_corr_f).clamp(-2.0, 2.0),
            )
        } else {
            (regime_hi_raw, regime_lo_raw)
        };
        let hi_corr = applied_online_hi_bias + live_bias_hi + regime_hi_corr;
        let lo_corr = applied_online_lo_bias + live_bias_lo + regime_lo_corr;

        let hi_shift = combine_daily_temp_shift(hi_corr, ml_adj.high_delta_f);
        let lo_shift = combine_daily_temp_shift(lo_corr, ml_adj.low_delta_f);
        // Scale snapped 0.15° DEM shift by non-S3 NBM fraction so native 2.5 km NBM terrain isn't double-shifted!
        let hi_topo_shift = snapped_grid_topo_delta_with_pcaps_f(
            grid_topo_opt.as_ref(),
            loc_topo_opt.as_ref(),
            1.0,
            cloud_est,
            day_wind_mean,
            day_month,
            hi_center_raw,
        ) * (1.0 - w_nbm_hi_used * 0.70);
        let lo_topo_shift = snapped_grid_topo_delta_with_pcaps_f(
            grid_topo_opt.as_ref(),
            loc_topo_opt.as_ref(),
            0.0,
            cloud_est,
            day_wind_mean,
            day_month,
            lo_center_raw,
        ) * (1.0 - w_nbm_lo_used * 0.70);
        // Blend calibrated 80% ensemble spread (`hi_half_80`/`lo_half_80`, already exact 1.2816σ)
        // 35/65 with calibrated 80% Mondrian CQR-r [p10, p90] tails.
        let mut eff_hi_lo_tail = match ml_adj.high_lo_tail_f.or(ml_adj.high_half_width_f) {
            Some(q_t) => (hi_half_80 * 0.35 + q_t * 0.65).clamp(1.0, 7.5),
            None => hi_half_80,
        };
        let mut eff_hi_hi_tail = match ml_adj.high_hi_tail_f.or(ml_adj.high_half_width_f) {
            Some(q_t) => (hi_half_80 * 0.35 + q_t * 0.65).clamp(1.0, 7.5),
            None => hi_half_80,
        };
        let mut eff_lo_lo_tail = match ml_adj.low_lo_tail_f.or(ml_adj.low_half_width_f) {
            Some(q_t) => (lo_half_80 * 0.35 + q_t * 0.65).clamp(1.0, 7.5),
            None => lo_half_80,
        };
        let mut eff_lo_hi_tail = match ml_adj.low_hi_tail_f.or(ml_adj.low_half_width_f) {
            Some(q_t) => (lo_half_80 * 0.35 + q_t * 0.65).clamp(1.0, 7.5),
            None => lo_half_80,
        };

        let day_land_scale = match d_idx {
            0 => 1.0,
            1 => 0.75,
            2 => 0.45,
            _ => 0.0,
        };
        let hi_land_shift = crate::services::s3_nwp::snow_soil_albedo_temp_shift_f(
            local_snow_depth_in,
            local_soil_moist_pct,
            1.0,
            cloud_est,
            day_wind_mean,
            day_month,
        ) * day_land_scale;
        let lo_land_shift = crate::services::s3_nwp::snow_soil_albedo_temp_shift_f(
            local_snow_depth_in,
            local_soil_moist_pct,
            0.0,
            cloud_est,
            day_wind_mean,
            day_month,
        ) * day_land_scale;

        let mut hi_center_final = hi_center_raw + hi_shift + hi_topo_shift + hi_land_shift;
        let mut lo_center_final = lo_center_raw + lo_shift + lo_topo_shift + lo_land_shift;

        // Blend Direct AWS S3 NOAA NBM v4.3 asymmetric [p10, p90] uncertainty tails & log hub verification
        if let Some(ref nbm_d) = nbm_s3_day {
            if let (Some(tm), Some(p10), Some(p90)) = (nbm_d.tmax_f, nbm_d.tmax_p10_f, nbm_d.tmax_p90_f) {
                let nbm_lo_t = (tm - p10).clamp(1.0, 7.5);
                let nbm_hi_t = (p90 - tm).clamp(1.0, 7.5);
                eff_hi_lo_tail = (eff_hi_lo_tail * 0.65 + nbm_lo_t * 0.35).clamp(1.0, 7.5);
                eff_hi_hi_tail = (eff_hi_hi_tail * 0.65 + nbm_hi_t * 0.35).clamp(1.0, 7.5);
            }
            if let (Some(tm), Some(p10), Some(p90)) = (nbm_d.tmin_f, nbm_d.tmin_p10_f, nbm_d.tmin_p90_f) {
                let nbm_lo_t = (tm - p10).clamp(1.0, 7.5);
                let nbm_hi_t = (p90 - tm).clamp(1.0, 7.5);
                eff_lo_lo_tail = (eff_lo_lo_tail * 0.65 + nbm_lo_t * 0.35).clamp(1.0, 7.5);
                eff_lo_hi_tail = (eff_lo_hi_tail * 0.65 + nbm_hi_t * 0.35).clamp(1.0, 7.5);
            }
            // Log direct AWS S3 NBM v4.3 strictly for the 14 canonical VERIFICATION_HUB_IDS (zero non-hub pollution!)
            if crate::services::verification::VERIFICATION_HUB_IDS.contains(&loc.id.as_str())
                && !loc.asos_station.is_empty()
                && (1..=3).contains(&d_idx)
            {
                if let (Some(nbm_hi), Some(nbm_lo)) = (nbm_d.tmax_f, nbm_d.tmin_f) {
                    cache.upsert_verification_forecast(
                        &loc.asos_station,
                        &loc.id,
                        date_str,
                        d_idx as i32,
                        "noaa_nbm_s3",
                        nbm_hi,
                        nbm_lo,
                        nbm_d.pop12_max_pct as f64,
                        nbm_d.qpf_in,
                    );
                }
            }
        }
        if crate::services::verification::VERIFICATION_HUB_IDS.contains(&loc.id.as_str())
            && !loc.asos_station.is_empty()
            && (1..=3).contains(&d_idx)
        {
            if let Some(dd) = dwd_day_opt {
                if let (Some(dhi), Some(dlo)) = (dd.tmax_f, dd.tmin_f) {
                    cache.upsert_verification_forecast(
                        &loc.asos_station,
                        &loc.id,
                        date_str,
                        d_idx as i32,
                        "dwd_icon_direct",
                        dhi,
                        dlo,
                        -1.0,
                        dd.qpf_in,
                    );
                }
            }
            if let Some(ed) = eccc_day_opt {
                if let (Some(ehi), Some(elo)) = (ed.tmax_f, ed.tmin_f) {
                    cache.upsert_verification_forecast(
                        &loc.asos_station,
                        &loc.id,
                        date_str,
                        d_idx as i32,
                        "eccc_direct",
                        ehi,
                        elo,
                        -1.0,
                        ed.qpf_in,
                    );
                }
            }
        }

        // On Days 2–6, use direct zero-quota ECMWF AIFS 0.25° S3 ONLY when `ecmwf_aifs025_single`
        // was absent from the Open-Meteo deterministic feed — preserving asymmetric CQR tails intact!
        let aifs_already_in_det = highs.iter().any(|(mi, _)| *mi == 6) || lows.iter().any(|(mi, _)| *mi == 6);
        if d_idx >= 2 && !aifs_already_in_det {
            if let Some(aifs_d) = aifs_s3_snap
                .as_ref()
                .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, date_str))
            {
                let w_aifs = if d_idx <= 3 { 0.14 } else { 0.18 };
                let aifs_hb = adaptive.model_high_bias_f.get("ecmwf_aifs_s3").copied().unwrap_or(0.0);
                let aifs_lb = adaptive.model_low_bias_f.get("ecmwf_aifs_s3").copied().unwrap_or(0.0);
                if let Some(ah) = aifs_d.tmax_f.filter(|v| v.is_finite() && (-30.0..=125.0).contains(v)) {
                    hi_center_final = hi_center_final * (1.0 - w_aifs) + (ah - aifs_hb) * w_aifs;
                }
                if let Some(al) = aifs_d.tmin_f.filter(|v| v.is_finite() && (-30.0..=110.0).contains(v)) {
                    lo_center_final = lo_center_final * (1.0 - w_aifs) + (al - aifs_lb) * w_aifs;
                }
            }
        }
        // On Days 4–6, wire direct zero-quota NOAA AIGFS 0.25° S3 when `ncep_aigfs025` (index 4) was absent!
        let aigfs_already_in_det = highs.iter().any(|(mi, _)| *mi == 4) || lows.iter().any(|(mi, _)| *mi == 4);
        if d_idx >= 4 && !aigfs_already_in_det {
            if let Some(ag_d) = aigfs_s3_snap
                .as_ref()
                .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, date_str))
            {
                let w_ag = 0.08;
                let ag_hb = adaptive.model_high_bias_f.get("ncep_aigfs025").copied().unwrap_or(0.0);
                let ag_lb = adaptive.model_low_bias_f.get("ncep_aigfs025").copied().unwrap_or(0.0);
                if let Some(ah) = ag_d.tmax_f.filter(|v| v.is_finite() && (-30.0..=125.0).contains(v)) {
                    hi_center_final = hi_center_final * (1.0 - w_ag) + (ah - ag_hb) * w_ag;
                }
                if let Some(al) = ag_d.tmin_f.filter(|v| v.is_finite() && (-30.0..=110.0).contains(v)) {
                    lo_center_final = lo_center_final * (1.0 - w_ag) + (al - ag_lb) * w_ag;
                }
            }
        }

        let mut high_min = (hi_center_final - eff_hi_lo_tail).round() as i32;
        let mut high_max = ((hi_center_final + eff_hi_hi_tail).round() as i32).max(high_min + 2);
        let mut low_min = (lo_center_final - eff_lo_lo_tail).round() as i32;
        let mut low_max = ((lo_center_final + eff_lo_hi_tail).round() as i32).max(low_min + 2);

        // Enforce physical low <= high ordering after independent high/low bias, ML-MOS & NBM S3 anchoring
        if low_min > high_min {
            low_min = high_min;
        }
        if low_max > high_max {
            low_max = high_max;
        }
        if low_max < low_min {
            low_max = low_min;
        }

        // On Today (d_idx == 0), anchor forecast bounds against live observed ASOS temperature
        // so today's high/low range never contradicts the temperature already observed outside.
        if d_idx == 0 {
            if let Some(ot) = obs_temp {
                let ot_i = ot.round() as i32;
                if high_max < ot_i {
                    high_max = ot_i;
                    high_min = high_min.min(high_max - 1);
                }
                if low_min > ot_i {
                    low_min = ot_i;
                    low_max = low_max.max(low_min + 1);
                }
            }
        }

        let det_pop_pairs: Vec<(f64, f64)> = pops
            .iter()
            .filter_map(|(mi, pv)| {
                let w = w_pcp.get(*mi).copied().unwrap_or(0.0);
                (w > 0.0 && pv.is_finite()).then_some((*pv, w))
            })
            .collect();
        let ens_wet_opt = ens_by_date.get(date_str).and_then(|e| e.precip_wet_pct);
        let day_csgd_odds = ml_adj.csgd.map(|c| CsgdRainfallOdds {
            p_01_pct: c.p_01_pct,
            p_10_pct: c.p_10_pct,
            p_25_pct: c.p_25_pct,
            p_50_pct: c.p_50_pct,
            p_100_pct: c.p_100_pct,
            p_200_pct: c.p_200_pct,
            q50_in: c.q50_in,
            q90_in: c.q90_in,
        });
        let mos_or_csgd_pop = ml_adj
            .calibrated_pop_pct
            .or_else(|| day_csgd_odds.map(|c| c.p_01_pct as f64));
        let blended_pop = pool_extremized_daily_pop_pct(
            &det_pop_pairs,
            det_pop,
            ens_wet_opt,
            mos_or_csgd_pop,
            nbm_s3_day.as_ref().map(|d| d.pop12_max_pct as f64),
            d_idx,
            &adaptive,
        );
        if let Some(csgd) = day_csgd_odds {
            if csgd.q90_in > p90_sum && blended_pop >= 25.0 {
                p90_sum = p90_sum.max(csgd.q90_in * 0.85);
            }
        }
        // Wire operational NOAA NBM v5.1 calibrated winter accumulations (snow p10/p50/p90, ice p50/p90, conditional PTYPE)
        let (nbm_snow_p50, nbm_snow_p90, nbm_ice_in, nbm_ice_p90, nbm_pt_fzra, nbm_pt_sleet, nbm_pt_snow) = nbm_s3_day
            .as_ref()
            .map(|d| {
                let ice_med = if d.ice_p50_in > 0.0 { d.ice_p50_in } else { d.ice_in };
                let ice_hi = d.ice_p90_in.max(ice_med);
                (d.snow_p50_in, d.snow_p90_in, ice_med, ice_hi, d.ptype_fzra_pct, d.ptype_sleet_pct, d.ptype_snow_pct)
            })
            .unwrap_or((0.0, 0.0, 0.0, 0.0, 0, 0, 0));
        if nbm_snow_p50 >= 0.05 {
            day_snow_in = if day_snow_in > 0.01 {
                0.55 * nbm_snow_p50 + 0.45 * day_snow_in
            } else {
                nbm_snow_p50
            };
        }
        let pop = blended_pop.round().clamp(0.0, 100.0) as u8;

        // Derive daily winter precip_type strictly from COINCIDENT wet-hour thermal profile (wet-bulb Tw)
        // + calibrated hourly slots + NBM v5.1 conditional PTYPE/winter grids + ECMWF Birk PA/NA — NEVER from morning dry low_min!
        let rep_temp = (high_min + low_max) / 2;
        let cal_hr_ice = hourly.iter().any(|h| h.time_iso.starts_with(date_str) && h.precip_type == "Freezing Rain");
        let cal_hr_mix = hourly.iter().any(|h| h.time_iso.starts_with(date_str) && matches!(h.precip_type.as_str(), "Wintry Mix" | "Sleet"));
        let cal_hr_snow = hourly.iter().any(|h| h.time_iso.starts_with(date_str) && h.precip_type == "Snow");
        let wet_t_for_ptype = if wet_min_tw_f.is_finite() {
            wet_min_tw_f.round() as i32
        } else if wet_min_t_f.is_finite() {
            wet_min_t_f.round() as i32
        } else if high_max <= 36 {
            low_min
        } else {
            rep_temp
        };
        let mut precip_type = if pop < 15 && p90_sum < 0.02 && wcode < 51 && nbm_ice_in < 0.01 && day_snow_in < 0.05 {
            "None".to_string()
        } else if cal_hr_ice || nbm_ice_in >= 0.02 || (nbm_pt_fzra >= 45 && pop >= 20 && wet_t_for_ptype <= 34) || (wet_ice_code_hours > 0 && wet_t_for_ptype <= 34) {
            "Freezing Rain".to_string()
        } else if cal_hr_mix || (nbm_pt_sleet >= 40 && pop >= 20 && wet_t_for_ptype <= 34) {
            "Wintry Mix".to_string()
        } else if cal_hr_snow || (day_snow_in >= 0.10 && wet_t_for_ptype <= 35) || (nbm_pt_snow >= 55 && pop >= 20 && wet_t_for_ptype <= 35) || (wet_snow_code_hours > 0 && wet_t_for_ptype <= 35) {
            "Snow".to_string()
        } else {
            classify_precip_type(wcode, wet_t_for_ptype, high_max, day_snow_in, p90_sum)
        };
        if (pop >= 20 || p90_sum >= 0.02) && wet_t_for_ptype <= 33 && wcode < 95 && wet_hours_cnt > 0 {
            if let Some(ec_day) = ecmwf_s3_snap
                .as_ref()
                .and_then(|s| s.lookup_day(&loc.id, loc.lat, loc.lon, date_str))
            {
                if ec_day.winter_profile == "Freezing Rain" {
                    precip_type = "Freezing Rain".to_string();
                } else if matches!(ec_day.winter_profile.as_str(), "Sleet" | "Wintry Mix") && precip_type == "Rain" {
                    precip_type = "Wintry Mix".to_string();
                } else if ec_day.winter_profile == "Snow" && precip_type == "Rain" && wet_t_for_ptype <= 32 {
                    precip_type = "Snow".to_string();
                }
            }
        }
        let (mut cond, mut icon) = wmo_code_to_label_icon(wcode, rep_temp, day_snow_in);
        // Keep daily condition/icon AND precip_type consistent with final calibrated PoP (zero 10% PoP "Heavy Rain" or "Rain"!)
        if pop < 15 && p90_sum < 0.02 && wcode >= 51 && nbm_ice_in < 0.01 && day_snow_in < 0.05 {
            precip_type = "None".into();
            cond = if cloud_est >= 75.0 { "Mostly Cloudy".into() } else if cloud_est >= 40.0 { "Partly Cloudy".into() } else { "Mostly Sunny".into() };
            icon = if cloud_est >= 75.0 { "cloudy".into() } else if cloud_est >= 40.0 { "partly-cloudy".into() } else { "clear".into() };
        } else if precip_type == "Freezing Rain" {
            cond = "Freezing Rain".into();
            icon = "ice".into();
        } else if precip_type == "Wintry Mix" || precip_type == "Sleet" {
            cond = "Wintry Mix".into();
            icon = "ice".into();
        } else if precip_type == "Snow" && wet_t_for_ptype <= 36 {
            cond = "Snow".into();
            icon = "snow".into();
        } else if precip_type == "Rain" && (icon == "snow" || icon == "ice") {
            cond = "Light Rain".into();
            icon = "rain".into();
        }

        let mut special_events = Vec::new();
        if low_min <= 32 {
            special_events.push("Sub-freezing temperatures possible".into());
        }
        if (nbm_ice_in >= 0.02 || nbm_ice_p90 >= 0.05)
            && matches!(precip_type.as_str(), "Freezing Rain" | "Wintry Mix" | "Sleet")
        {
            if nbm_ice_p90 > nbm_ice_in + 0.04 {
                special_events.push(format!("Ice accretion potential: {:.2}–{:.2}\" glaze (p50–p90)", nbm_ice_in.max(0.01), nbm_ice_p90));
            } else {
                special_events.push(format!("Ice accretion potential (~{:.2}\" glaze)", nbm_ice_in.max(nbm_ice_p90)));
            }
        }
        if (nbm_snow_p50 >= 0.3 || nbm_snow_p90 >= 1.0)
            && matches!(precip_type.as_str(), "Snow" | "Wintry Mix" | "Freezing Rain" | "Sleet")
        {
            if nbm_snow_p90 > nbm_snow_p50 + 0.3 {
                special_events.push(format!("Snow potential: {:.1}–{:.1}\" possible", nbm_snow_p50.max(0.1), nbm_snow_p90));
            } else {
                special_events.push(format!("Snow accumulation possible (~{:.1}\")", nbm_snow_p50.max(nbm_snow_p90)));
            }
        }
        // Aggregate daily freezing fog risk, minimum sub-freezing visibility, and METRo bridge/roadbed temps
        let mut day_fzfg_pct: u8 = 0;
        let mut day_min_vis: Option<f64> = None;
        let mut day_min_bridge: Option<f64> = None;
        let mut day_min_road: Option<f64> = None;
        let mut day_bridge_ice_pct: u8 = 0;
        let mut day_road_ice_pct: u8 = 0;
        let mut day_hr_count: usize = 0;
        for h in hourly.iter().filter(|h| h.time_iso.starts_with(date_str.as_str())) {
            day_hr_count += 1;
            if let Some(fp) = h.freezing_fog_pct {
                day_fzfg_pct = day_fzfg_pct.max(fp);
            }
            if let Some(bt) = h.bridge_temp_f {
                day_min_bridge = Some(day_min_bridge.map(|c| c.min(bt)).unwrap_or(bt));
            }
            if let Some(rt) = h.road_temp_f {
                day_min_road = Some(day_min_road.map(|c| c.min(rt)).unwrap_or(rt));
            }
            if let Some(bi) = h.bridge_ice_risk_pct {
                day_bridge_ice_pct = day_bridge_ice_pct.max(bi);
            }
            if let Some(ri) = h.road_ice_risk_pct {
                day_road_ice_pct = day_road_ice_pct.max(ri);
            }
            let hr_is_fzfg_candidate = h.freezing_fog_pct.unwrap_or(0) > 0
                || (h.temp_min_f <= 33 && h.precip_type == "None");
            if hr_is_fzfg_candidate {
                if let Some(v) = h.visibility_mi {
                    day_min_vis = Some(day_min_vis.map(|cur| cur.min(v)).unwrap_or(v));
                }
            }
        }
        // Only apply coarse NBM daily 6h freezing-fog fallback on future days not already fully covered by
        // hourly slots (skip Today d_idx==0 so elapsed morning fog never leaks into warm sunny afternoons!)
        // AND gate strictly on actual sub-freezing dry reduced visibility (`fzfg_min_vis_mi` <= 5.0 mi or P(<1mi) >= 15%)!
        if let Some(ref nd) = nbm_s3_day {
            let nbm_day_t = nd.tmin_f.unwrap_or(low_min as f64);
            if nbm_day_t <= 33.0 {
                if let Some(nv) = nd.fzfg_min_vis_mi.filter(|v| v.is_finite() && *v >= 0.0) {
                    if d_idx > 0 || day_hr_count == 0 {
                        day_min_vis = Some(day_min_vis.map(|cur| cur.min(nv)).unwrap_or(nv));
                    }
                }
            }
            let nbm_has_fz_vis_signal = nd.fzfg_min_vis_mi.map(|v| v <= 5.0).unwrap_or(false)
                || nd.fzfg_vis_lt1_pct >= 15;
            if d_idx > 0 && !(d_idx == 1 && day_hr_count >= 16) && nbm_has_fz_vis_signal && nbm_day_t <= 33.0 {
                // `nd.fzfg_*` is already strictly coincident with dry sub-freezing steps in nbm_worker.py;
                // never reject it due to evening rain/snow totals, and never fabricate 94% saturation!
                let (nbm_fz_p, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
                    temp_f: nbm_day_t,
                    dewpoint_f: nbm_day_t - 4.0,
                    wind_mph: (nd.gust_max_mph as f64 * 0.45).clamp(2.0, 12.0),
                    cloud_pct: 50.0,
                    precip_in: 0.0,
                    precip_type: "None",
                    wmo_code: if wcode == 48 || wcode == 45 { wcode } else { 0 },
                    hrrr_vis_mi: None,
                    nbm_vis_mi: nd.fzfg_min_vis_mi,
                    nbm_vis_lt1_pct: Some(nd.fzfg_vis_lt1_pct as f64),
                    cold_drainage_index: loc_cdi,
                    goes_fog_active: false,
                    live_fzfg_obs: false,
                    live_vis_mi: None,
                    live_has_precip_or_obstruction: false,
                    is_overnight_or_morning: true,
                });
                day_fzfg_pct = day_fzfg_pct.max(nbm_fz_p);
            }
        }
        let day_live_fzfg = d_idx == 0 && obs.map(|o| o.freezing_fog).unwrap_or(false);
        if day_live_fzfg {
            day_fzfg_pct = day_fzfg_pct.max(90);
        }
        let day_fzfg_label = freezing_fog_tier_label(day_fzfg_pct, day_live_fzfg);

        if high_max >= 95 {
            special_events.push("Elevated heat stress possible".into());
        }
        if day_fzfg_pct >= 65 || day_live_fzfg {
            special_events.push("Dense Freezing Fog — Icy Bridges & Overpasses".into());
        } else if day_fzfg_pct >= 40 {
            special_events.push("Freezing Fog Likely — Slick Bridges & Low Visibility".into());
        } else if day_fzfg_pct >= 20 {
            special_events.push("Patchy Freezing Fog Possible — Watch Elevated Bridges".into());
        } else if wcode == 45 || wcode == 48 {
            special_events.push("Patchy dense fog possible".into());
        }
        if wcode >= 95 && pop >= 20 {
            special_events.push("Thunderstorms possible".into());
        }
        if p90_sum >= 1.0 && pop >= 25 {
            special_events.push(format!("Localized heavy rain up to {:.1}\"", p90_sum));
        }
        if day_bridge_ice_pct >= 35
            && day_road_ice_pct < 25
            && day_fzfg_pct < 20
            && day_min_bridge.map(|b| b <= 32.0).unwrap_or(false)
        {
            special_events.push("Elevated bridges freeze before roadways".into());
        }

        let spread = (high_max - high_min) as f64;
        let confidence = (94.0 - spread * 2.5 - (d_idx as f64 * 3.2))
            .round()
            .clamp(55.0, 96.0) as u8;

        let uv_max = if !uvs.is_empty() {
            Some((uvs.iter().map(|(_, v)| *v).fold(0.0_f64, f64::max) * 10.0).round() / 10.0)
        } else {
            None
        };

        let day_solar = solar::sunrise_sunset_for_str(loc.lat, loc.lon, date_str);
        let day_sunrise = read_str_at(daily_obj, "sunrise", raw_d_idx)
            .map(|s| format_clock_time(&s))
            .or_else(|| day_solar.as_ref().map(|s| s.sunrise_label.clone()));
        let day_sunset = read_str_at(daily_obj, "sunset", raw_d_idx)
            .map(|s| format_clock_time(&s))
            .or_else(|| day_solar.as_ref().map(|s| s.sunset_label.clone()));

        let (day_pres_inhg, day_pres_min_inhg, day_pres_max_inhg, day_pres_trend) = if !day_press_hpa.is_empty() {
            let mean_hpa = day_press_hpa.iter().sum::<f64>() / day_press_hpa.len() as f64;
            let min_hpa = day_press_hpa.iter().copied().fold(f64::INFINITY, f64::min);
            let max_hpa = day_press_hpa.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let to_inhg = |hpa: f64| ((hpa * 0.029529983) * 100.0).round() / 100.0;
            let trend = if day_press_hpa.len() >= 4 {
                let dp = day_press_hpa[day_press_hpa.len() - 1] - day_press_hpa[0];
                if dp >= 2.0 {
                    Some("Rising".to_string())
                } else if dp <= -2.0 {
                    Some("Falling".to_string())
                } else {
                    Some("Steady".to_string())
                }
            } else {
                Some("Steady".to_string())
            };
            (Some(to_inhg(mean_hpa)), Some(to_inhg(min_hpa)), Some(to_inhg(max_hpa)), trend)
        } else {
            (None, None, None, None)
        };

        let day_precip_intensity = if pop < 15 && precip_type == "None" {
            None
        } else if wcode >= 96 {
            Some("Severe".to_string())
        } else if p90_sum >= 1.0
            || day_snow_in >= 4.0
            || nbm_ice_in >= 0.25
            || matches!(wcode, 65 | 82 | 75 | 86 | 95)
        {
            Some("Heavy".to_string())
        } else if p90_sum >= 0.35
            || day_snow_in >= 1.0
            || nbm_ice_in >= 0.10
            || matches!(wcode, 63 | 81 | 73 | 85 | 67)
        {
            Some("Moderate".to_string())
        } else {
            Some("Light".to_string())
        };

        if let Some(e_row) = ens_by_date.get(date_str) {
            if e_row.bimodal_split {
                let d_lbl = e_row
                    .bimodal_delta_f
                    .map(|d| format!("Bimodal Frontal Split (Δ{:.0}°F across centers)", d))
                    .unwrap_or_else(|| "Bimodal Frontal Split Across Global Centers".to_string());
                if !special_events.contains(&d_lbl) {
                    special_events.push(d_lbl);
                }
            }
        }

        weekly.push(DailyForecast {
            date: date_str.clone(),
            day_label: format_day_label(date_str, d_idx),
            high_min_f: high_min,
            high_max_f: high_max,
            low_min_f: low_min,
            low_max_f: low_max,
            condition: cond,
            icon,
            precip_chance_pct: pop,
            precip_type,
            humidity_min_pct,
            humidity_max_pct,
            uv_index_max: uv_max,
            sunrise: day_sunrise,
            sunset: day_sunset,
            special_events,
            confidence_pct: confidence,
            pressure_inhg: day_pres_inhg,
            pressure_min_inhg: day_pres_min_inhg,
            pressure_max_inhg: day_pres_max_inhg,
            pressure_trend: day_pres_trend,
            precip_intensity: day_precip_intensity,
            precip_arrival: None,
            freezing_fog_pct: (day_fzfg_pct >= 15).then_some(day_fzfg_pct),
            freezing_fog_label: day_fzfg_label,
            min_visibility_mi: day_min_vis.map(|v| (v * 100.0).round() / 100.0),
            csgd_rainfall: day_csgd_odds,
            min_bridge_temp_f: day_min_bridge.map(|v| (v * 10.0).round() / 10.0),
            min_road_temp_f: day_min_road.map(|v| (v * 10.0).round() / 10.0),
            bridge_ice_risk_pct: (day_bridge_ice_pct >= 15).then_some(day_bridge_ice_pct),
        });
    }

    // Reconcile Tomorrow (`weekly[1]`) gently against Hours 12–35 when >=16 calibrated hourly slots
    // exist for that exact date so the 7-day card never visibly contradicts the hourly strip above it.
    if let Some(w1) = weekly.get_mut(1) {
        let day1_hrs: Vec<&HourlyForecast> = hourly
            .iter()
            .filter(|h| h.time_iso.starts_with(&w1.date))
            .collect();
        if day1_hrs.len() >= 16 {
            let hr_hi_mid = day1_hrs
                .iter()
                .map(|h| 0.5 * (h.temp_min_f + h.temp_max_f) as f64)
                .fold(f64::NEG_INFINITY, f64::max);
            let hr_lo_mid = day1_hrs
                .iter()
                .map(|h| 0.5 * (h.temp_min_f + h.temp_max_f) as f64)
                .fold(f64::INFINITY, f64::min);
            if hr_hi_mid.is_finite() {
                let cur_hi = 0.5 * (w1.high_min_f + w1.high_max_f) as f64;
                if (hr_hi_mid - cur_hi).abs() > 2.5 {
                    let delta = ((hr_hi_mid - cur_hi) * 0.45).round() as i32;
                    w1.high_min_f += delta;
                    w1.high_max_f = (w1.high_max_f + delta).max(w1.high_min_f + 2);
                }
            }
            if hr_lo_mid.is_finite() {
                let cur_lo = 0.5 * (w1.low_min_f + w1.low_max_f) as f64;
                if (hr_lo_mid - cur_lo).abs() > 2.5 {
                    let delta = ((hr_lo_mid - cur_lo) * 0.45).round() as i32;
                    w1.low_min_f += delta;
                    w1.low_max_f = (w1.low_max_f + delta).max(w1.low_min_f + 2);
                }
            }
            if w1.low_min_f > w1.high_min_f { w1.low_min_f = w1.high_min_f; }
            if w1.low_max_f > w1.high_max_f { w1.low_max_f = w1.high_max_f; }
            let d1_hr_fzfg = day1_hrs
                .iter()
                .filter_map(|h| h.freezing_fog_pct)
                .max()
                .unwrap_or(0);
            if w1.low_min_f >= 34 && d1_hr_fzfg < 20 {
                w1.freezing_fog_pct = None;
                w1.freezing_fog_label = None;
                w1.special_events
                    .retain(|ev| !ev.to_ascii_lowercase().contains("freezing fog"));
            }
        }
    }

    let cur_hr = hourly.first();
    let w_now = weights_for(0, false);
    let ens_dew = collect_indexed_models_at(hourly_obj, "dew_point_2m", start_idx);
    let ens_wind = collect_indexed_models_at(hourly_obj, "wind_speed_10m", start_idx);
    let ens_wdir = collect_indexed_models_at(hourly_obj, "wind_direction_10m", start_idx);
    let ens_press_now_hpa = weighted_mean_indexed(
        &collect_indexed_models_at(hourly_obj, "pressure_msl", start_idx),
        &w_now,
    )
    .filter(|v| (930.0..=1067.0).contains(v));
    let cur_press_trend = ens_press_now_hpa.and_then(|p_now| {
        let dp_opt = if start_idx >= 3 {
            weighted_mean_indexed(
                &collect_indexed_models_at(hourly_obj, "pressure_msl", start_idx - 3),
                &w_now,
            )
            .filter(|v| (930.0..=1067.0).contains(v))
            .map(|p_prev| p_now - p_prev)
        } else {
            weighted_mean_indexed(
                &collect_indexed_models_at(hourly_obj, "pressure_msl", start_idx + 3),
                &w_now,
            )
            .filter(|v| (930.0..=1067.0).contains(v))
            .map(|p_next| p_next - p_now)
        };
        dp_opt.map(|dp| {
            if dp >= 0.8 {
                "Rising".to_string()
            } else if dp <= -0.8 {
                "Falling".to_string()
            } else {
                "Steady".to_string()
            }
        })
    });
    let cur_press_inhg = obs
        .and_then(|o| o.pressure_inhg)
        .filter(|v| (27.5..=31.5).contains(v))
        .or_else(|| ens_press_now_hpa.map(|hpa| hpa * 0.029529983))
        .map(|v| (v * 100.0).round() / 100.0);
    let cur_press_hpa = cur_press_inhg.map(|v| (v * 33.8638866667 * 10.0).round() / 10.0);

    let temp_f = obs_temp.unwrap_or_else(|| {
        cur_hr
            .map(|h| (h.temp_min_f + h.temp_max_f) as f64 / 2.0)
            .unwrap_or(60.0)
    });
    let dew_f = obs
        .and_then(|o| o.dewpoint_f)
        .or_else(|| weighted_mean_indexed(&ens_dew, &w_now))
        .unwrap_or(temp_f - 10.0)
        .min(temp_f);
    let rh = obs
        .and_then(|o| o.humidity_pct)
        .unwrap_or_else(|| {
            crate::services::ml_mos::magnus_rh_pct(temp_f, dew_f)
                .round()
                .clamp(5.0, 100.0) as u8
        });
    let wind_mph = obs
        .and_then(|o| o.wind_mph)
        .or_else(|| weighted_mean_indexed(&ens_wind, &w_now))
        .unwrap_or(6.0);
    let wind_dir = obs
        .and_then(|o| o.wind_dir.clone())
        .or_else(|| ens_wdir.first().map(|(_, d)| degrees_to_cardinal(*d)))
        .unwrap_or_else(|| "S".into());

    let cur_live_fzfg = obs.map(|o| o.freezing_fog).unwrap_or(false);
    let cur_fzfg_pct = if cur_live_fzfg {
        Some(90u8.max(cur_hr.and_then(|h| h.freezing_fog_pct).unwrap_or(0)))
    } else {
        cur_hr.and_then(|h| h.freezing_fog_pct).filter(|&p| p >= 15)
    };
    let cur_vis_mi = obs
        .and_then(|o| o.visibility_mi)
        .or_else(|| cur_hr.and_then(|h| h.visibility_mi))
        .map(|v| (v * 100.0).round() / 100.0);

    let current = CurrentConditions {
        temp_f: (temp_f * 10.0).round() / 10.0,
        feels_like_f: (compute_feels_like_f(temp_f, rh as f64, wind_mph) * 10.0).round() / 10.0,
        humidity_pct: rh,
        dewpoint_f: (dew_f * 10.0).round() / 10.0,
        wind_mph: (wind_mph * 10.0).round() / 10.0,
        wind_dir,
        condition: if cur_live_fzfg {
            "Freezing Fog".into()
        } else {
            obs.and_then(|o| o.description.clone()).unwrap_or_else(|| {
                cur_hr
                    .map(|h| h.condition.clone())
                    .unwrap_or_else(|| "Partly Cloudy".into())
            })
        },
        uv_index: cur_hr.map(|h| h.uv_index).unwrap_or(0.0),
        observation_station: loc.asos_station.clone(),
        observed_at: obs
            .and_then(|o| o.observed_at.clone())
            .or_else(|| Some(Utc::now().to_rfc3339())),
        heat_risk_level: None,
        heat_risk_label: None,
        wbgt_f: None,
        wbgt_source: None,
        ehf_c2: None,
        ehf_label: None,
        heat_risk_7d: None,
        pressure_inhg: cur_press_inhg,
        pressure_hpa: cur_press_hpa,
        pressure_trend: cur_press_trend,
        visibility_mi: cur_vis_mi,
        freezing_fog_pct: cur_fzfg_pct,
        freezing_fog_label: cur_fzfg_pct.and_then(|p| freezing_fog_tier_label(p, cur_live_fzfg)),
    };

    let today = weekly.first().cloned().ok_or_else(|| anyhow!("No daily data"))?;
    let subhf_city = hrrr_subhf_snap
        .as_ref()
        .and_then(|s| s.lookup_city(&loc.id, loc.lat, loc.lon));
    let storm_arrival = subhf_city
        .and_then(|c| c.storm_arrival_ct.clone())
        .or_else(|| storm_hours.first().cloned());
    let storm_end = subhf_city
        .and_then(|c| c.storm_end_ct.clone())
        .or_else(|| storm_hours.last().cloned());

    Ok(PointEnsembleResult {
        current,
        today,
        hourly,
        weekly,
        model_weights: bias_entries,
        peak_cape,
        peak_gust_mph: peak_gust,
        peak_precip_in,
        min_freezing_level_ft,
        storm_arrival,
        storm_end,
        ensemble_member_count,
        used_stale_open_meteo,
        road_weather: Some(road_summary),
        arrival_timings: Some(arrival_timings),
    })
}

/// Fetches batch multi-model spatial precipitation & severe diagnostics for all 28 cities across
/// Arkansas + 50-mile buffer in ONE fast API call.
pub async fn fetch_domain_spatial_precip(
    client: &Client,
    cache: &CacheStore,
    timeframe: &str,
    precip_type: &str,
) -> Result<(Vec<PrecipPoint>, f64, f64)> {
    let locs = domain_locations();
    let hours_window: usize = match timeframe {
        "3d" => 72,
        "7d" => 168,
        _ => 24,
    };

    // Deduplicate tight metro cluster hubs (<= 0.15° apart) before querying Open-Meteo
    // (cuts om_spatial_precip batch coordinates by ~35-40% with zero accuracy loss!)
    let mut rep_locs: Vec<&LocationSpec> = Vec::new();
    let mut loc_to_rep: Vec<usize> = Vec::with_capacity(locs.len());
    for l in &locs {
        if let Some(pos) = rep_locs
            .iter()
            .position(|r| (r.lat - l.lat).abs() <= 0.15 && (r.lon - l.lon).abs() <= 0.15)
        {
            loc_to_rep.push(pos);
        } else {
            loc_to_rep.push(rep_locs.len());
            rep_locs.push(l);
        }
    }

    let raw_key = "om_spatial_precip:v7";
    let val: Value = if let Some(cached) = cache.get_fresh::<Value>(raw_key) {
        cached
    } else if open_meteo_in_cooldown(cache) {
        if let Some(stale) = cache.get_stale::<Value>(raw_key) {
            stale
        } else {
            return Err(anyhow!("Open-Meteo circuit breaker cooldown active"));
        }
    } else {
        let lats: String = rep_locs
            .iter()
            .map(|l| format!("{:.3}", l.lat))
            .collect::<Vec<_>>()
            .join(",");
        let lons: String = rep_locs
            .iter()
            .map(|l| format!("{:.3}", l.lon))
            .collect::<Vec<_>>()
            .join(",");
        let models_param = SPATIAL_PRECIP_MODELS.join(",");
        let url = format!(
            "https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}&models={}&hourly=temperature_2m,precipitation,rain,snowfall,precipitation_probability,weather_code,wind_speed_10m&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=8",
            lats, lons, models_param
        );
        match client
            .get(&url)
            .timeout(std::time::Duration::from_secs(8))
            .send()
            .await
        {
            Ok(resp) => {
                if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
                    let cd = trip_open_meteo_cooldown_from_resp(cache, &resp);
                    if let Some(stale) = cache.get_stale::<Value>(raw_key) {
                        stale
                    } else {
                        return Err(anyhow!("Open-Meteo HTTP 429 (cooldown set for {}m)", cd / 60));
                    }
                } else {
                    match resp.error_for_status() {
                        Ok(ok_resp) => {
                            let v: Value = ok_resp.json().await?;
                            cache.set(raw_key, &v, 21600); // 6-hour synoptic cache (zero-quota S3 HRRR/RRFS/NBM/REFS overlay live high-res QPF!)
                            v
                        }
                        Err(e) => {
                            if let Some(stale) = cache.get_stale::<Value>(raw_key) {
                                stale
                            } else {
                                return Err(e.into());
                            }
                        }
                    }
                }
            }
            Err(e) => {
                if let Some(stale) = cache.get_stale::<Value>(raw_key) {
                    stale
                } else {
                    return Err(e.into());
                }
            }
        }
    };

    let entries = val
        .as_array()
        .ok_or_else(|| anyhow!("Expected batch array from Open-Meteo spatial query"))?;

    let nbm_s3_snap = crate::services::s3_nwp::get_cached_nbm_s3(cache);
    let mut points = Vec::new();
    let mut max_likely = 0.0_f64;
    let mut max_worst = 0.0_f64;

    for (loc, &rep_i) in locs.iter().zip(loc_to_rep.iter()) {
        let Some(entry) = entries.get(rep_i) else {
            continue;
        };
        let Some(h) = entry.get("hourly") else {
            continue;
        };

        let times: Vec<String> = h
            .get("time")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        let now_local_str = (Utc::now() + chrono::Duration::hours(central_utc_offset_hours(Utc::now())))
            .format("%Y-%m-%dT%H:00")
            .to_string();
        let start_idx = times
            .iter()
            .position(|t| t.as_str() >= now_local_str.as_str())
            .unwrap_or(0);

        let mut model_totals = Vec::new();
        let mut model_peak_pops: Vec<f64> = Vec::new();
        let mut rain_sum_m = 0.0;
        let mut snow_sum_m = 0.0;
        let mut snow_liq_sum_m = 0.0;
        let mut ice_sum_m = 0.0;
        let mut sleet_sum_m = 0.0;

        // Check if direct AWS S3 NBM v5.1 supplies calibrated winter totals for this window so we
        // strictly deduplicate Open-Meteo's `ncep_nbm_conus` before appending S3 NBM v5.1!
        let mut nbm_s3_win_snow = 0.0_f64;
        let mut nbm_s3_win_ice = 0.0_f64;
        let mut nbm_s3_win_slr = 10.0_f64;
        let mut has_nbm_s3_win = false;
        if matches!(precip_type, "snow" | "ice") {
            if let Some(ref nbm) = nbm_s3_snap {
                let mut span_dates: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
                let end_idx_win = (start_idx + hours_window).min(times.len());
                for ti in start_idx..end_idx_win {
                    if let Some(d_str) = times.get(ti).and_then(|s| s.get(0..10)) {
                        *span_dates.entry(d_str.to_string()).or_insert(0) += 1;
                    }
                }
                let mut slr_sum = 0.0_f64;
                let mut slr_n = 0usize;
                let mut covered_days = 0usize;
                for (d_iso, hrs_in_day) in &span_dates {
                    if let Some(nd) = nbm.lookup_day(&loc.id, loc.lat, loc.lon, d_iso) {
                        let frac = (*hrs_in_day as f64 / 24.0).clamp(0.0, 1.0);
                        nbm_s3_win_snow += nd.snow_p50_in * frac;
                        let ice_use = if nd.ice_p50_in > 0.0 { nd.ice_p50_in } else { nd.ice_in };
                        nbm_s3_win_ice += ice_use * frac;
                        if let Some(slr) = nd.snowlr_p50.filter(|v| v.is_finite() && (2.0..=30.0).contains(v)) {
                            slr_sum += slr;
                            slr_n += 1;
                        }
                        covered_days += 1;
                    }
                }
                // Only deduplicate Open-Meteo NBM across the full window when S3 NBM covers every date in the window!
                if !span_dates.is_empty() && covered_days == span_dates.len() {
                    has_nbm_s3_win = true;
                }
                if slr_n > 0 {
                    nbm_s3_win_slr = (slr_sum / slr_n as f64).clamp(4.0, 22.0);
                }
            }
        }

        for m in SPATIAL_PRECIP_MODELS {
            // Eliminate NBM double-counting when direct AWS S3 NBM v5.1 provides snow/ice for this window!
            if has_nbm_s3_win && m == "ncep_nbm_conus" {
                continue;
            }
            let p_arr = read_f64_vec(h, &format!("precipitation_{}", m));
            // Skip short-horizon 3km models (e.g. RRFS 91h / HRRR 48h) on long windows so they never bias sums low!
            if p_arr.is_empty() || (hours_window > 48 && m == "gfs_hrrr") || (hours_window > 84 && m == "ncep_rrfs_conus") {
                continue;
            }
            let r_arr = read_f64_vec(h, &format!("rain_{}", m));
            let s_opt_arr = read_opt_f64_vec(h, &format!("snowfall_{}", m));
            // Keep null temperature slots as None so missing data defaults to 50°F (never 0°F false freezing rain!)
            let t_arr = read_opt_f64_vec(h, &format!("temperature_2m_{}", m));
            let wc_arr = read_f64_vec(h, &format!("weather_code_{}", m));
            let pop_arr = read_f64_vec(h, &format!("precipitation_probability_{}", m));
            let w_arr = read_opt_f64_vec(h, &format!("wind_speed_10m_{}", m));

            let end_idx = (start_idx + hours_window).min(p_arr.len());
            let mut tot_all = 0.0;
            let mut tot_rain = 0.0;
            let mut tot_snow = 0.0;
            let mut tot_snow_liq = 0.0;
            let mut tot_ice = 0.0;
            let mut tot_sleet = 0.0;
            let mut m_max_pop = 0.0_f64;

            for i in start_idx..end_idx {
                let p = p_arr.get(i).copied().unwrap_or(0.0).max(0.0);
                let r = r_arr.get(i).copied().unwrap_or(0.0).max(0.0);
                let s_opt = s_opt_arr.get(i).copied().flatten().map(|v| v.max(0.0));
                let s = s_opt.unwrap_or(0.0);
                let t = t_arr.get(i).copied().flatten().unwrap_or(50.0);
                let w_mph = w_arr.get(i).copied().flatten().unwrap_or(9.0);
                let wc = wc_arr.get(i).copied().unwrap_or(0.0) as i32;
                let pop = pop_arr.get(i).copied().unwrap_or(0.0);
                if pop > m_max_pop {
                    m_max_pop = pop;
                }

                tot_all += p;
                if wc == 56 || wc == 57 || wc == 66 || wc == 67 {
                    tot_ice += p * fram_ice_to_liquid_ratio(t, w_mph, p);
                } else if t >= 20.0 && t <= 34.0 && s > 0.0 && r > 0.0 {
                    // Split mixed rain+snow proportionally instead of turning 0.01" snow + 1.00" rain into 1.01" sleet!
                    let snow_liq = (s / dynamic_thermal_slr(t)).min(p);
                    if snow_liq >= 0.20 * p && r >= 0.20 * p {
                        let rem = (p - snow_liq).max(0.0);
                        tot_sleet += snow_liq + 0.5 * rem;
                        tot_rain += 0.5 * rem;
                    } else {
                        tot_snow += s;
                        tot_snow_liq += snow_liq;
                        tot_rain += r;
                    }
                } else if s > 0.0 && t <= 37.0 {
                    tot_snow += s;
                    tot_snow_liq += s / dynamic_thermal_slr(t);
                } else if t <= 32.0 && p > 0.0 {
                    if s_opt.is_some() {
                        // Model explicitly reported 0.0 snow at/below 32°F with liquid precip -> physical FRAM freezing rain!
                        tot_ice += p * fram_ice_to_liquid_ratio(t, w_mph, p);
                    } else if t <= 31.0 {
                        // Model omits snowfall field (e.g. UKMO): use Cobb/Baxter dynamic thermal SLR (6:1–15:1)
                        tot_snow += p * dynamic_thermal_slr(t);
                        tot_snow_liq += p;
                    } else {
                        tot_sleet += p;
                    }
                } else {
                    tot_rain += if r > 0.0 { r } else { p };
                }
            }

            if m_max_pop > 0.0 {
                model_peak_pops.push(m_max_pop);
            }
            rain_sum_m += tot_rain;
            snow_sum_m += tot_snow;
            snow_liq_sum_m += tot_snow_liq;
            ice_sum_m += tot_ice;
            sleet_sum_m += tot_sleet;

            let selected = match precip_type {
                "rain" => tot_rain,
                "snow" => tot_snow,
                "ice" => tot_ice,
                "sleet" => tot_sleet,
                _ => tot_all,
            };
            model_totals.push(selected);
        }

        // Fuse deduplicated direct operational 2.5 km NOAA NBM v5.1 calibrated snow/ice totals
        if has_nbm_s3_win {
            snow_sum_m += nbm_s3_win_snow;
            snow_liq_sum_m += nbm_s3_win_snow / nbm_s3_win_slr;
            ice_sum_m += nbm_s3_win_ice;
            model_totals.push(if precip_type == "snow" { nbm_s3_win_snow } else { nbm_s3_win_ice });
        }

        // Consensus peak PoP (75th percentile of active models) so a single wet CAM outlier never hijacks PoP
        let max_pop = percentile(&model_peak_pops, 0.75)
            .unwrap_or(0.0)
            .round()
            .clamp(0.0, 100.0) as u8;

        let p50 = percentile(&model_totals, 0.5).unwrap_or(0.0);
        let p90 = percentile(&model_totals, 0.9)
            .unwrap_or(p50 * 1.4)
            .max(p50);
        let mut sorted_t = model_totals.clone();
        sorted_t.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pmax = sorted_t.last().copied().unwrap_or(p90).max(p90);
        // Use 2nd-highest model in worst_center blend so one rogue RRFS convective blob cannot blow up worst-case QPF
        let p_second = if sorted_t.len() >= 2 { sorted_t[sorted_t.len() - 2] } else { pmax };

        let (ml_min, ml_max, ml_label) = format_precip_range(p50);
        // Worst case = upper-tail 90th-to-2nd-highest ensemble envelope
        let worst_center = (p90 * 0.75 + p_second.max(p90) * 0.25).max(p50 * 1.25);
        let (wc_min, wc_max, wc_label) = format_precip_range(worst_center);

        if loc.in_arkansas {
            if ml_max > max_likely {
                max_likely = ml_max;
            }
            if wc_max > max_worst {
                max_worst = wc_max;
            }
        }

        // Normalize multi-model totals to per-model averages before comparing against physical thresholds
        let n_m = model_totals.len().max(1) as f64;
        let rain_avg = rain_sum_m / n_m;
        let snow_avg = snow_sum_m / n_m;
        let ice_avg = ice_sum_m / n_m;
        let sleet_avg = sleet_sum_m / n_m;
        // Compare snow in true dynamic thermal liquid-equivalent inches against liquid rain
        let snow_liq_eq = snow_liq_sum_m / n_m;
        let dominant_type = if pmax < 0.02 {
            "Dry".into()
        } else if ice_avg >= rain_avg * 0.3 && ice_avg > 0.05 {
            "Freezing Rain".into()
        } else if sleet_avg > 0.05 {
            "Sleet".into()
        } else if snow_liq_eq > rain_avg && snow_avg > 0.2 {
            "Snow".into()
        } else if snow_avg > 0.2 && rain_avg > 0.1 {
            "Mixed".into()
        } else if rain_avg >= 0.01 {
            "Rain".into()
        } else if ice_avg >= sleet_avg && ice_avg >= snow_liq_eq && ice_avg > 0.0 {
            "Freezing Rain".into()
        } else if sleet_avg >= snow_liq_eq && sleet_avg > 0.0 {
            "Sleet".into()
        } else if snow_avg > 0.0 {
            "Snow".into()
        } else {
            "Dry".into()
        };

        // Compute hazard-specific probability so Snow/Ice/Sleet tabs never display 90% warm-rain PoP on 0.00" snow!
        let type_prob_pct = if matches!(precip_type, "snow" | "ice" | "sleet") {
            let n_models = model_totals.len().max(1) as f64;
            let active_models = model_totals.iter().filter(|&&v| v >= 0.01).count() as f64;
            if active_models == 0.0 {
                0
            } else {
                let frac_pct = ((active_models / n_models) * 100.0).round() as u8;
                frac_pct.min(if max_pop > 0 { max_pop } else { 100 })
            }
        } else if pmax < 0.01 && max_pop < 15 {
            0
        } else if max_pop > 0 {
            max_pop
        } else if p90 >= 0.05 {
            60
        } else if p90 >= 0.01 {
            25
        } else {
            0
        };

        // Solve METRo 1D bridge vs. roadbed surface temperatures (with 12h thermal spin-up & multi-model fallback)
        let mut pt_min_bridge: Option<f64> = None;
        let mut pt_min_road: Option<f64> = None;
        let mut pt_bridge_ice: Option<u8> = None;
        if matches!(precip_type, "ice" | "snow" | "sleet" | "all") {
            let t_nbm = read_opt_f64_vec(h, "temperature_2m_ncep_nbm_conus");
            let t_ec = read_opt_f64_vec(h, "temperature_2m_ecmwf_ifs");
            let t_gfs = read_opt_f64_vec(h, "temperature_2m_gfs_seamless");
            let p_nbm = read_f64_vec(h, "precipitation_ncep_nbm_conus");
            let p_gfs = read_f64_vec(h, "precipitation_gfs_seamless");
            let w_nbm = read_opt_f64_vec(h, "wind_speed_10m_ncep_nbm_conus");
            let w_gfs = read_opt_f64_vec(h, "wind_speed_10m_gfs_seamless");
            let pop_nbm = read_f64_vec(h, "precipitation_probability_ncep_nbm_conus");
            let pop_gfs = read_f64_vec(h, "precipitation_probability_gfs_seamless");

            let sample_t = |idx_h: usize| -> Option<f64> {
                t_nbm
                    .get(idx_h)
                    .copied()
                    .flatten()
                    .or_else(|| t_ec.get(idx_h).copied().flatten())
                    .or_else(|| t_gfs.get(idx_h).copied().flatten())
            };
            let end_rw = (start_idx + hours_window.min(36)).min(times.len());
            let has_cold = (start_idx..end_rw).any(|i| sample_t(i).unwrap_or(50.0) <= 38.0);
            if has_cold && end_rw > start_idx {
                let spin_start = start_idx.saturating_sub(12);
                let spin_cnt = start_idx.saturating_sub(spin_start);
                let ct_off = central_utc_offset_hours(Utc::now());
                let mut r_forcings = Vec::with_capacity(end_rw - spin_start);
                for i in spin_start..end_rw {
                    let tf = sample_t(i).unwrap_or(45.0);
                    let pf = p_nbm
                        .get(i)
                        .copied()
                        .or_else(|| p_gfs.get(i).copied())
                        .unwrap_or(0.0)
                        .max(0.0);
                    let wf = w_nbm
                        .get(i)
                        .copied()
                        .flatten()
                        .or_else(|| w_gfs.get(i).copied().flatten())
                        .unwrap_or(7.0)
                        .max(0.0);
                    let popf = pop_nbm
                        .get(i)
                        .copied()
                        .or_else(|| pop_gfs.get(i).copied())
                        .unwrap_or(0.0)
                        .clamp(0.0, 100.0);
                    r_forcings.push(crate::services::road_weather::RoadForcingHour {
                        valid_utc: parse_ct_iso_to_utc(&times[i], ct_off),
                        air_temp_f: tf,
                        dewpoint_f: (tf - if pf > 0.0 { 1.5 } else { 4.0 }).min(tf),
                        wind_mph: wf,
                        cloud_pct: if popf >= 40.0 || pf > 0.0 { 90.0 } else { 35.0 },
                        precip_in: pf,
                        pop_pct: popf,
                        is_frozen_precip: tf <= 32.5 && pf >= 0.01,
                        is_freezing_fog: false,
                        snow_cover_in: 0.0,
                    });
                }
                let elev_ft = crate::services::ml_mos::estimate_arkansas_elevation_ft(loc.lat, loc.lon);
                let r_solved_all = crate::services::road_weather::solve_bridge_and_road_series(
                    loc.lat,
                    loc.lon,
                    elev_ft,
                    &r_forcings,
                );
                let f_win = r_forcings.get(spin_cnt..).unwrap_or(&[]);
                let s_win = r_solved_all.get(spin_cnt..).unwrap_or(&[]);
                let r_sum = crate::services::road_weather::summarize_road_weather(f_win, s_win);
                pt_min_bridge = Some(r_sum.min_bridge_temp_f);
                pt_min_road = Some(r_sum.min_road_temp_f);
                // Couple METRo pavement FRAM thermal efficiency multipliers into bridge/road icing severity
                let peak_pavement_fram = s_win
                    .iter()
                    .map(|r| (0.65 * r.fram_bridge_eff_mult + 0.35 * r.fram_road_eff_mult).clamp(0.0, 1.15))
                    .fold(0.0_f64, f64::max);
                let eff_bi = ((r_sum.max_bridge_ice_risk_pct as f64) * (0.85 + 0.15 * peak_pavement_fram))
                    .round()
                    .clamp(0.0, 98.0) as u8;
                pt_bridge_ice = (eff_bi >= 15).then_some(eff_bi);
            }
        }

        points.push(PrecipPoint {
            id: loc.id.clone(),
            name: loc.name.clone(),
            state: loc.state.clone(),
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
            prob_pct: type_prob_pct,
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
            min_bridge_temp_f: pt_min_bridge,
            min_road_temp_f: pt_min_road,
            bridge_ice_risk_pct: pt_bridge_ice,
        });
    }

    Ok((points, max_likely, max_worst))
}

/// Inputs for physically grounded hourly Freezing Fog & Surface Visibility fusion.
#[derive(Debug, Clone)]
pub struct FreezingFogInputs<'a> {
    pub temp_f: f64,
    pub dewpoint_f: f64,
    pub wind_mph: f64,
    pub cloud_pct: f64,
    pub precip_in: f64,
    pub precip_type: &'a str,
    pub wmo_code: i32,
    pub hrrr_vis_mi: Option<f64>,
    pub nbm_vis_mi: Option<f64>,
    pub nbm_vis_lt1_pct: Option<f64>,
    pub cold_drainage_index: f64,
    pub goes_fog_active: bool,
    pub live_fzfg_obs: bool,
    pub live_vis_mi: Option<f64>,
    pub live_has_precip_or_obstruction: bool,
    pub is_overnight_or_morning: bool,
}

/// Maps Freezing Fog probability (%) + live METAR status to a plain-English hazard tier.
pub fn freezing_fog_tier_label(pct: u8, live_active: bool) -> Option<String> {
    if live_active {
        Some("Freezing Fog Reported".into())
    } else if pct >= 65 {
        Some("Dense Freezing Fog".into())
    } else if pct >= 40 {
        Some("Freezing Fog Likely".into())
    } else if pct >= 20 {
        Some("Patchy Freezing Fog".into())
    } else {
        None
    }
}

fn vis_miles_to_fog_score(vis_mi: f64, peak: f64) -> f64 {
    let v = vis_mi.clamp(0.0, 15.0);
    if v <= 0.25 {
        peak
    } else if v <= 0.50 {
        peak * (0.85 + 0.15 * (0.50 - v) / 0.25)
    } else if v <= 1.00 {
        peak * (0.64 + 0.21 * (1.00 - v) / 0.50)
    } else if v <= 2.00 {
        peak * (0.36 + 0.28 * (2.00 - v) / 1.00)
    } else if v <= 3.00 {
        peak * (0.16 + 0.20 * (3.00 - v) / 1.00)
    } else if v <= 5.00 {
        peak * (0.16 * (5.00 - v) / 2.00)
    } else {
        0.0
    }
}

/// Pure, physically grounded Freezing Fog & Surface Visibility fusion engine:
/// - Fuses direct zero-quota AWS S3 HRRR 3 km `VIS:surface`, NBM v5.1 2.5 km `VIS:surface` &
///   official `prob < 1.0 mi`, 1 km USGS valley cold-air drainage (`cold_drainage_index`),
///   live GOES-19 Band 13-7 Fog/Stratus, and live IEM/NWS METAR `FZFG` / visibility.
/// - Enforces strict anti-false-alarm guards:
///   1. Sub-freezing gate (`T <= 32.2°F`, or `<= 33.0°F` in cold valleys for elevated bridges).
///   2. Active precipitation/blizzard exclusion (`precip >= 0.025 in/hr` or active Snow/Sleet/Freezing Rain/Rain).
///   3. Dry Arctic air & strong boundary-layer wind exclusion.
pub fn compute_hourly_freezing_fog_risk(inp: &FreezingFogInputs<'_>) -> (u8, Option<f64>) {
    let spread = (inp.temp_f - inp.dewpoint_f).max(0.0);
    let wind = inp.wind_mph.max(0.0);
    let hrrr_v = inp.hrrr_vis_mi.filter(|v| v.is_finite() && *v >= 0.0).map(|v| v.clamp(0.05, 15.0));
    let nbm_v = inp.nbm_vis_mi.filter(|v| v.is_finite() && *v >= 0.0).map(|v| v.clamp(0.05, 15.0));
    let nbm_lt1 = inp.nbm_vis_lt1_pct.filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 100.0));
    let live_v = inp.live_vis_mi.filter(|v| v.is_finite() && *v >= 0.0).map(|v| v.clamp(0.05, 15.0));

    // 1. Always compute best fused surface visibility (mi), even on warm or precipitating hours!
    let model_vis = match (hrrr_v, nbm_v) {
        (Some(hv), Some(nv)) => {
            // Preserve thermodynamically corroborated 3 km HRRR valley fog pockets without letting
            // a single uncorroborated CAM gridcell override a clear 10 mi NBM consensus completely.
            if hv <= 2.0 && nv > 4.0 && spread <= 2.5 && wind <= 6.0 {
                let w_h = if nbm_lt1.unwrap_or(0.0) >= 20.0 { 0.65 } else { 0.45 };
                Some((w_h * hv + (1.0 - w_h) * nv.min(3.5)).clamp(0.05, 15.0))
            } else {
                Some((0.55 * nv + 0.45 * hv).clamp(0.05, 15.0))
            }
        }
        (Some(hv), None) => Some(hv),
        (None, Some(nv)) => Some(nv),
        (None, None) => {
            if inp.wmo_code == 48 {
                Some(0.75)
            } else if inp.wmo_code == 45 {
                Some(1.0)
            } else if inp.temp_f <= 35.0 && spread <= 1.2 && wind <= 4.0 && inp.is_overnight_or_morning {
                Some(2.5)
            } else {
                None
            }
        }
    };
    let fused_vis = match (live_v, model_vis) {
        (Some(lv), Some(mv)) => Some((0.65 * lv + 0.35 * mv).clamp(0.05, 15.0)),
        (Some(lv), None) => Some(lv),
        (None, Some(mv)) => Some(mv),
        (None, None) => if inp.live_fzfg_obs { Some(0.5) } else { None },
    };

    // 2. HARD GUARD #1 — Sub-freezing temperature gate (warm fog is NEVER freezing fog!)
    let is_valley = inp.cold_drainage_index <= -0.25;
    if !inp.live_fzfg_obs {
        if inp.temp_f > 33.0 || (inp.temp_f > 32.2 && !is_valley) {
            return (0, fused_vis);
        }
    } else if inp.temp_f > 34.0 {
        return (0, fused_vis);
    }

    // 3. HARD GUARD #2 — Active precipitation / blizzard exclusion (blizzards are NOT freezing fog!)
    let active_precip = inp.precip_in >= 0.025
        || matches!(
            inp.precip_type,
            "Snow" | "Freezing Rain" | "Sleet" | "Wintry Mix" | "Rain" | "Mixed"
        )
        || inp.wmo_code >= 51;
    if active_precip && !inp.live_fzfg_obs {
        return (0, fused_vis);
    }

    // 4. HARD GUARD #3 — Dry Arctic air & strong boundary-layer mixing exclusion
    //    (Never bypassed by GOES-19 Band 13-7 elevated stratus decks!)
    if !inp.live_fzfg_obs {
        if spread > 6.5
            && nbm_lt1.unwrap_or(0.0) < 15.0
            && hrrr_v.unwrap_or(10.0) > 1.5
            && inp.wmo_code != 48
        {
            return (0, fused_vis);
        }
        if wind > 16.0 && nbm_lt1.unwrap_or(0.0) < 25.0 {
            return (0, fused_vis);
        }
    }

    // 5. Component A — Direct high-res model visibility & official NBM P(VIS < 1 mi)
    let has_direct_vis = hrrr_v.is_some() || nbm_v.is_some() || nbm_lt1.is_some();
    let hrrr_score = hrrr_v.map(|v| vis_miles_to_fog_score(v, 78.0));
    let nbm_vis_score = nbm_v.map(|v| vis_miles_to_fog_score(v, 85.0));
    let nbm_sig = match (nbm_lt1, nbm_vis_score) {
        (Some(p), Some(s)) => Some(p.max(s * 0.85)),
        (Some(p), None) => Some(p),
        (None, Some(s)) => Some(s * 0.85),
        (None, None) => None,
    };
    let vis_score = match (nbm_sig, hrrr_score) {
        (Some(ns), Some(hs)) => {
            if ns >= 15.0 {
                let consensus_bonus = if ns >= 50.0 && hs >= 50.0 { 8.0 } else { 0.0 };
                (0.55 * ns + 0.45 * hs + consensus_bonus).min(95.0)
            } else if hs >= 30.0 {
                // HRRR sees sharp local river-valley fog pocket not resolved by smoothed NBM
                (0.40 * hs + 0.60 * ns).min(75.0)
            } else {
                0.60 * ns + 0.40 * hs
            }
        }
        (Some(ns), None) => ns,
        (None, Some(hs)) => hs * 0.75,
        (None, None) => 0.0,
    };

    // 6. Component B — Thermodynamic radiative saturation + 1 km USGS valley cold-air drainage
    let spread_pts = if spread <= 1.0 {
        48.0
    } else if spread <= 2.5 {
        48.0 - (spread - 1.0) / 1.5 * 22.0
    } else if spread <= 4.0 {
        26.0 - (spread - 2.5) / 1.5 * 16.0
    } else if spread <= 5.5 {
        10.0 - (spread - 4.0) / 1.5 * 10.0
    } else {
        0.0
    };
    let wind_mult = if wind <= 3.0 {
        1.15
    } else if wind <= 6.0 {
        1.15 - (wind - 3.0) / 3.0 * 0.15
    } else if wind <= 9.0 {
        1.0 - (wind - 6.0) / 3.0 * 0.30
    } else if wind <= 13.0 {
        0.70 - (wind - 9.0) / 4.0 * 0.35
    } else {
        0.10
    };
    let valley_bonus = if inp.cold_drainage_index < -0.15 && wind <= 6.0 && spread <= 4.0 {
        (-inp.cold_drainage_index).min(1.0) * 14.0
    } else if inp.cold_drainage_index > 0.30 {
        -5.0
    } else {
        0.0
    };
    // Anti-false-alarm check: split `models_vis_clear` cleanly WITHOUT `&& !inp.goes_fog_active` so
    // elevated winter OVC015 stratus decks over rural towns (no FAA station within 25 mi) cannot
    // override clear 10 mi HRRR + NBM surface visibility, and stale Open-Meteo WMO 45 (crude RH
    // heuristic) cannot override direct S3 HRRR 3 km + NBM v5.1 2.5 km clear VIS:surface!
    let both_models_vis_clear = hrrr_v.map(|v| v >= 7.0).unwrap_or(false)
        && nbm_v.map(|v| v >= 7.0).unwrap_or(false)
        && nbm_lt1.unwrap_or(0.0) < 8.0;
    let single_model_vis_clear = (hrrr_v.is_some() || nbm_v.is_some())
        && hrrr_v.map(|v| v >= 7.0).unwrap_or(true)
        && nbm_v.map(|v| v >= 7.0).unwrap_or(true)
        && nbm_lt1.unwrap_or(0.0) < 8.0
        && inp.wmo_code != 48;
    let models_vis_clear = both_models_vis_clear || single_model_vis_clear;
    let wmo_bonus = if models_vis_clear {
        0.0
    } else if inp.wmo_code == 48 {
        24.0
    } else if inp.wmo_code == 45 {
        16.0
    } else {
        0.0
    };
    let strong_fog_signal = (!models_vis_clear && inp.wmo_code == 48)
        || hrrr_v.map(|v| v <= 1.0).unwrap_or(false)
        || nbm_v.map(|v| v <= 1.0).unwrap_or(false)
        || inp.goes_fog_active;
    let overcast_suppress = if inp.cloud_pct >= 85.0 && spread >= 3.5 && !strong_fog_signal && !inp.live_fzfg_obs {
        -8.0
    } else {
        0.0
    };
    let diurnal_mult = if inp.is_overnight_or_morning || strong_fog_signal {
        1.0
    } else {
        0.65
    };
    let mut thermo_score = ((spread_pts * wind_mult + valley_bonus + wmo_bonus + overcast_suppress).max(0.0) * diurnal_mult).clamp(0.0, 72.0);
    let live_fog_vis = !inp.live_has_precip_or_obstruction && live_v.map(|v| v <= 3.0).unwrap_or(false);
    if models_vis_clear && !live_fog_vis {
        thermo_score = thermo_score.min(12.0);
    }

    // 7. Combine direct visibility + thermodynamics + temperature taper + live ground/GOES confirmation
    let mut raw = if has_direct_vis {
        (0.62 * vis_score + 0.38 * thermo_score).max(vis_score * 0.90)
    } else {
        thermo_score
    };

    let t_fac = if inp.temp_f <= 31.5 {
        1.0
    } else if inp.temp_f <= 32.5 {
        1.0 - (inp.temp_f - 31.5) * 0.45
    } else {
        0.35
    };
    raw *= t_fac;

    // Gate GOES-19 Band 13-7 fog floor on near-saturated light-wind surface conditions AND require
    // either live non-precip reduced surface visibility (<= 3 mi) OR non-clear model visibility!
    if inp.goes_fog_active
        && inp.temp_f <= 32.5
        && spread <= 3.5
        && wind <= 10.0
        && live_v.map(|v| v <= 3.0).unwrap_or(true)
        && (live_fog_vis || !models_vis_clear)
    {
        raw = raw.max(45.0);
    }
    if inp.live_fzfg_obs {
        raw = raw.max(90.0);
    } else if let Some(lv) = live_v {
        // Only infer freezing fog from bare low visibility when METAR did NOT report snow/rain/smoke/haze/mist
        // AND surface air is genuinely calm & near saturation (protects sensor-less AWOS without snow false alarms!)
        if inp.temp_f <= 32.0
            && !inp.live_has_precip_or_obstruction
            && spread <= 2.5
            && wind <= 8.0
        {
            if lv <= 0.50 {
                raw = raw.max(85.0);
            } else if lv <= 1.00 {
                raw = raw.max(70.0);
            } else if lv <= 2.00 {
                raw = raw.max(45.0);
            }
        }
    }

    let pct = raw.round().clamp(0.0, 95.0) as u8;
    (if pct < 5 { 0 } else { pct }, fused_vis)
}

fn format_fzfg_window(
    hours_ct: &[(String, u8)],
    base_hour_ct_iso: &str,
    live_active: bool,
) -> Option<String> {
    let parse_ts = |s: &str| -> Option<chrono::NaiveDateTime> {
        chrono::NaiveDateTime::parse_from_str(s.get(0..16).unwrap_or(s), "%Y-%m-%dT%H:%M").ok()
    };
    let day_abbr_of = |s: &str| -> String {
        s.get(0..10)
            .and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok())
            .map(|d| d.format("%a").to_string())
            .unwrap_or_default()
    };

    // Split active hours into contiguous episodes (gap <= 2h) so two separate mornings never merge
    // into a garbled "6 AM–6 AM Thu" window!
    let mut episodes: Vec<Vec<(&String, u8)>> = Vec::new();
    for (ts, pct) in hours_ct {
        let split = match episodes.last().and_then(|ep| ep.last()) {
            Some((prev_ts, _)) => match (parse_ts(prev_ts), parse_ts(ts)) {
                (Some(a), Some(b)) => (b - a).num_hours() > 2,
                _ => false,
            },
            None => true,
        };
        if split {
            episodes.push(vec![(ts, *pct)]);
        } else if let Some(ep) = episodes.last_mut() {
            ep.push((ts, *pct));
        }
    }

    if live_active {
        if let Some(base_dt) = parse_ts(base_hour_ct_iso) {
            if let Some(ongoing) = episodes.first() {
                if let Some(first_dt) = parse_ts(ongoing[0].0) {
                    if (first_dt - base_dt).num_hours().abs() <= 2 && ongoing.len() >= 2 {
                        let last_ts = ongoing.last().unwrap().0;
                        return Some(format!("Ongoing through {}", format_hour_label(last_ts)));
                    }
                }
            }
        }
        return Some("Ongoing now".into());
    }

    // Pick the contiguous episode containing the highest freezing fog risk (true earliest tie-break!)
    let (_, best_ep) = episodes
        .iter()
        .enumerate()
        .max_by_key(|(idx, ep)| {
            let peak = ep.iter().map(|(_, p)| *p).max().unwrap_or(0);
            (peak, std::cmp::Reverse(*idx))
        })?;
    let first = best_ep.first()?.0;
    let last = best_ep.last()?.0;
    let d1 = day_abbr_of(first);
    let d2 = day_abbr_of(last);
    if first == last {
        Some(format!("Around {} {}", format_hour_label(first), d1).trim().to_string())
    } else if d1 != d2 && !d1.is_empty() && !d2.is_empty() {
        Some(format!(
            "{} {}–{} {}",
            format_hour_label(first),
            d1,
            format_hour_label(last),
            d2
        ))
    } else {
        Some(
            format!(
                "{}–{} {}",
                format_hour_label(first),
                format_hour_label(last),
                d1
            )
            .trim()
            .to_string(),
        )
    }
}

/// Zero-quota spatial Freezing Fog & Surface Visibility analysis across all 49 domain hubs.
/// Fuses direct AWS S3 HRRR 3 km `VIS:surface`, NBM v5.1 2.5 km `VIS:surface` + `P(<1 mi)`,
/// live 110+ station IEM/NWS METAR `FZFG`/visibility mesh, GOES-19 2 km Fog/Stratus, and
/// 1 km USGS DEM valley cold-air drainage (`cold_drainage_index`) — with ZERO Open-Meteo API calls.
pub fn compute_domain_spatial_freezing_fog(
    cache: &CacheStore,
    data_dir: &str,
    timeframe: &str,
) -> (Vec<PrecipPoint>, u8, Option<f64>) {
    let locs = domain_locations();
    let hours_window: usize = match timeframe {
        "3d" | "7d" => 72,
        _ => 24,
    };
    let hrrr_snap = crate::services::s3_nwp::get_cached_hrrr_s3(cache);
    let nbm_snap = crate::services::s3_nwp::get_cached_nbm_s3(cache);
    let goes_snap = crate::services::goes::get_cached_goes(cache);
    let obs_mesh = cache
        .get_fresh::<Vec<crate::services::nws::DomainStationObs>>("domain_obs_mesh:v1")
        .or_else(|| cache.get_stale::<Vec<crate::services::nws::DomainStationObs>>("domain_obs_mesh:v1"))
        .unwrap_or_default();
    // Optional cached Open-Meteo spatial payload (read-only, zero quota cost) for WMO 45/48 & Days 2–3 context
    let om_cached: Option<Value> = cache
        .get_fresh::<Value>("om_spatial_precip:v7")
        .or_else(|| cache.get_stale::<Value>("om_spatial_precip:v7"));
    let om_entries = om_cached.as_ref().and_then(|v| v.as_array());
    // Reconstruct the exact same deduplicated representative index mapping used by om_spatial_precip:v7
    let mut rep_locs: Vec<&LocationSpec> = Vec::new();
    let mut loc_to_rep: Vec<usize> = Vec::with_capacity(locs.len());
    for l in &locs {
        if let Some(pos) = rep_locs
            .iter()
            .position(|r| (r.lat - l.lat).abs() <= 0.15 && (r.lon - l.lon).abs() <= 0.15)
        {
            loc_to_rep.push(pos);
        } else {
            loc_to_rep.push(rep_locs.len());
            rep_locs.push(l);
        }
    }

    let now_utc = Utc::now();
    let base_utc = now_utc
        .date_naive()
        .and_hms_opt(chrono::Timelike::hour(&now_utc), 0, 0)
        .map(|n| n.and_utc())
        .unwrap_or(now_utc);
    let base_ct = base_utc + chrono::Duration::hours(central_utc_offset_hours(base_utc));
    let base_hour_ct_iso = base_ct.format("%Y-%m-%dT%H:00").to_string();

    let mut points = Vec::with_capacity(locs.len());
    let mut max_ar_fzfg_pct: u8 = 0;
    let mut min_ar_vis_mi: Option<f64> = None;

    for (loc, &rep_i) in locs.iter().zip(loc_to_rep.iter()) {
        let cdi = crate::services::topo::lookup_point_topo(data_dir, loc.lat, loc.lon)
            .map(|t| t.cold_drainage_index)
            .unwrap_or(0.0);
        let goes_fog = goes_snap
            .as_ref()
            .map(|g| g.local_fog_detected(loc.lat, loc.lon))
            .unwrap_or(false);

        // Find nearest live FAA ASOS/AWOS station within 25 miles (strictly <= 90 min old) for ground-truth
        // visibility & FZFG; never inherit distant FZFG when a closer airport (<= 10 mi) confirms clear (>= 5 mi)!
        let now_ts = now_utc.timestamp();
        let mut nearest_vis_st: Option<(f64, &crate::services::nws::DomainStationObs)> = None;
        let mut nearest_fzfg_st: Option<(f64, &crate::services::nws::DomainStationObs)> = None;
        for st in &obs_mesh {
            if st.kind != crate::services::nws::StationKind::FaaAsos {
                continue;
            }
            let obs_fresh = st
                .obs
                .observed_at
                .as_deref()
                .and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
                .map(|dt| {
                    let age = now_ts - dt.timestamp();
                    age <= 5400 && age >= -1800
                })
                .unwrap_or(false);
            if !obs_fresh {
                continue;
            }
            let d = crate::services::nws::haversine_miles(loc.lat, loc.lon, st.lat, st.lon);
            if d <= 25.0 && st.obs.visibility_mi.is_some() {
                if nearest_vis_st.map(|(bd, _)| d < bd).unwrap_or(true) {
                    nearest_vis_st = Some((d, st));
                }
            }
            if d <= 20.0 && st.obs.freezing_fog && st.obs.temp_f.map(|t| t <= 33.5).unwrap_or(false) {
                if nearest_fzfg_st.map(|(bd, _)| d < bd).unwrap_or(true) {
                    nearest_fzfg_st = Some((d, st));
                }
            }
        }
        let local_clear_airport = nearest_vis_st
            .map(|(d, s)| d <= 10.0 && !s.obs.freezing_fog && s.obs.visibility_mi.unwrap_or(0.0) >= 5.0)
            .unwrap_or(false);
        let live_fzfg_active = !local_clear_airport && nearest_fzfg_st.is_some();
        let active_vis_st = if live_fzfg_active {
            nearest_fzfg_st.or(nearest_vis_st)
        } else {
            nearest_vis_st
        };
        let live_vis_mi = active_vis_st.and_then(|(_, s)| s.obs.visibility_mi);
        let live_temp_f = active_vis_st.and_then(|(_, s)| s.obs.temp_f);
        let live_has_obstr = active_vis_st
            .map(|(_, s)| s.obs.has_precip_or_obstruction)
            .unwrap_or(false);

        // Build optional cached Open-Meteo hourly WMO/temp/precip map with multi-model fallback
        let mut om_by_time: HashMap<String, (Option<f64>, f64, f64, i32)> = HashMap::new();
        if let Some(entry) = om_entries.and_then(|arr| arr.get(rep_i)) {
            if let Some(h) = entry.get("hourly") {
                let times: Vec<String> = h
                    .get("time")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default();
                let models_fb = ["ncep_nbm_conus", "gfs_hrrr", "ecmwf_ifs", "gfs_seamless"];
                let t_vecs: Vec<Vec<Option<f64>>> = models_fb
                    .iter()
                    .map(|m| read_opt_f64_vec(h, &format!("temperature_2m_{}", m)))
                    .collect();
                let p_vecs: Vec<Vec<f64>> = models_fb
                    .iter()
                    .map(|m| read_f64_vec(h, &format!("precipitation_{}", m)))
                    .collect();
                let w_vecs: Vec<Vec<Option<f64>>> = models_fb
                    .iter()
                    .map(|m| read_opt_f64_vec(h, &format!("wind_speed_10m_{}", m)))
                    .collect();
                let wc_vecs: Vec<Vec<Option<f64>>> = models_fb
                    .iter()
                    .map(|m| read_opt_f64_vec(h, &format!("weather_code_{}", m)))
                    .collect();
                for (i, ts) in times.into_iter().enumerate() {
                    let tf = t_vecs.iter().find_map(|v| v.get(i).copied().flatten());
                    let pf = p_vecs
                        .iter()
                        .filter_map(|v| v.get(i).copied())
                        .fold(0.0_f64, |acc, x| acc.max(x.max(0.0)));
                    let wf = w_vecs
                        .iter()
                        .find_map(|v| v.get(i).copied().flatten())
                        .unwrap_or(5.0)
                        .max(0.0);
                    let valid_wcs: Vec<i32> = wc_vecs
                        .iter()
                        .filter_map(|v| v.get(i).copied().flatten().map(|x| x.round() as i32))
                        .filter(|&c| !(pf < 0.01 && c >= 51))
                        .collect();
                    let wc = if pf < 0.025 && valid_wcs.contains(&48) {
                        48
                    } else if pf < 0.025 && valid_wcs.contains(&45) {
                        45
                    } else {
                        valid_wcs.first().copied().unwrap_or(0)
                    };
                    om_by_time.insert(ts, (tf, pf, wf, wc));
                }
            }
        }

        let mut best_pct: u8 = 0;
        // Only seed minimum Freezing Fog visibility from live airport visibility when surface obs is
        // genuinely sub-freezing & dry (or live METAR FZFG) — never let a 55°F rainstorm paint red!
        let mut min_vis_mi: Option<f64> = if live_fzfg_active
            || (live_temp_f.map(|t| t <= 33.5).unwrap_or(false) && !live_has_obstr)
        {
            live_vis_mi
        } else {
            None
        };
        let mut active_hours: Vec<(String, u8)> = Vec::new();
        let mut fzfg_spin_forcings: Vec<crate::services::road_weather::RoadForcingHour> = Vec::with_capacity(12);
        for neg_h in (1..=12i64).rev() {
            let sp_utc = base_utc - chrono::Duration::hours(neg_h);
            let sp_dt = sp_utc + chrono::Duration::hours(central_utc_offset_hours(sp_utc));
            let sp_iso = sp_dt.format("%Y-%m-%dT%H:00").to_string();
            if let Some(om_sp) = om_by_time.get(&sp_iso).copied() {
                if let Some(stf) = om_sp.0 {
                    fzfg_spin_forcings.push(crate::services::road_weather::RoadForcingHour {
                        valid_utc: sp_utc,
                        air_temp_f: stf,
                        dewpoint_f: (stf - 4.0).min(stf),
                        wind_mph: om_sp.2.max(0.0),
                        cloud_pct: if om_sp.1 > 0.0 { 80.0 } else { 30.0 },
                        precip_in: om_sp.1.max(0.0),
                        pop_pct: if om_sp.1 >= 0.01 { 60.0 } else { 0.0 },
                        is_frozen_precip: om_sp.1 >= 0.01 && stf <= 32.5,
                        is_freezing_fog: false,
                        snow_cover_in: 0.0,
                    });
                }
            }
        }
        let mut fzfg_road_forcings: Vec<crate::services::road_weather::RoadForcingHour> =
            Vec::with_capacity(hours_window.min(36));
        let mut morning_hr_counts: HashMap<String, usize> = HashMap::new();

        // Phase 1: High-resolution 1-hour scan across HRRR 3 km + NBM v5.1 2.5 km (Hours 0..=min(36, window))
        // Compute Central Time offset per UTC hour so DST transitions never shift timestamps by 1 hour!
        let hi_res_end = hours_window.min(36);
        for h_off in 0..hi_res_end {
            let step_utc = base_utc + chrono::Duration::hours(h_off as i64);
            let step_dt = step_utc + chrono::Duration::hours(central_utc_offset_hours(step_utc));
            let t_iso = step_dt.format("%Y-%m-%dT%H:00").to_string();
            let d_iso = step_dt.format("%Y-%m-%d").to_string();
            let hr_num = chrono::Timelike::hour(&step_dt);

            let hrrr_hr = hrrr_snap
                .as_ref()
                .and_then(|s| s.lookup_hourly(&loc.id, loc.lat, loc.lon, &t_iso));
            let nbm_hr = nbm_snap
                .as_ref()
                .and_then(|s| s.lookup_hourly(&loc.id, loc.lat, loc.lon, &t_iso));
            let om_hr = om_by_time.get(&t_iso).copied();

            let temp_opt = match (
                hrrr_hr.as_deref().and_then(|h| h.temp_f),
                nbm_hr.as_deref().and_then(|n| n.temp_f),
            ) {
                (Some(ht), Some(nt)) => Some(0.50 * ht + 0.50 * nt),
                (Some(ht), None) => Some(ht),
                (None, Some(nt)) => Some(nt),
                (None, None) => om_hr.and_then(|x| x.0).or(if h_off == 0 { live_temp_f } else { None }),
            };
            let Some(temp_f) = temp_opt else {
                continue;
            };
            if hr_num <= 10 && (hrrr_hr.is_some() || nbm_hr.is_some()) {
                *morning_hr_counts.entry(d_iso).or_insert(0) += 1;
            }
            let dew_f = match (
                hrrr_hr.as_deref().and_then(|h| h.dew_f),
                nbm_hr.as_deref().and_then(|n| n.dew_f),
            ) {
                (Some(hd), Some(nd)) => (0.50 * hd + 0.50 * nd).min(temp_f),
                (Some(hd), None) => hd.min(temp_f),
                (None, Some(nd)) => nd.min(temp_f),
                (None, None) => (temp_f - 4.0).min(temp_f),
            };
            let wind_mph = match (
                hrrr_hr.as_deref().and_then(|h| h.wind_mph),
                nbm_hr.as_deref().and_then(|n| n.wind_mph),
            ) {
                (Some(hw), Some(nw)) => 0.50 * hw + 0.50 * nw,
                (Some(hw), None) => hw,
                (None, Some(nw)) => nw,
                (None, None) => om_hr.map(|x| x.2).unwrap_or(5.0),
            };
            let cloud_pct = hrrr_hr
                .as_deref()
                .and_then(|h| h.cloud_pct)
                .or_else(|| nbm_hr.as_deref().and_then(|n| n.cloud_pct))
                .unwrap_or(30.0);
            let qpf_in = hrrr_hr
                .as_deref()
                .and_then(|h| h.qpf_in)
                .unwrap_or(0.0)
                .max(nbm_hr.as_deref().and_then(|n| n.qpf_in).unwrap_or(0.0))
                .max(om_hr.map(|x| x.1).unwrap_or(0.0));
            let ptype = hrrr_hr
                .as_deref()
                .map(|h| h.winter_ptype.as_str())
                .unwrap_or("None");
            let wcode = om_hr.map(|x| x.3).unwrap_or(0);

            let (pct, vis_opt) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
                temp_f,
                dewpoint_f: dew_f,
                wind_mph,
                cloud_pct,
                precip_in: qpf_in,
                precip_type: ptype,
                wmo_code: wcode,
                hrrr_vis_mi: hrrr_hr.as_deref().and_then(|h| h.vis_mi),
                nbm_vis_mi: nbm_hr.as_deref().and_then(|n| n.vis_mi),
                nbm_vis_lt1_pct: nbm_hr.as_deref().and_then(|n| n.vis_lt1_pct),
                cold_drainage_index: cdi,
                goes_fog_active: h_off < 3 && goes_fog,
                live_fzfg_obs: h_off < 2 && live_fzfg_active,
                live_vis_mi: if h_off < 2 { live_vis_mi } else { None },
                live_has_precip_or_obstruction: h_off < 2 && live_has_obstr,
                is_overnight_or_morning: hr_num >= 21 || hr_num <= 10,
            });
            let is_valley_hr = cdi <= -0.25;
            let subfreezing_hr = temp_f <= if is_valley_hr { 33.0 } else { 32.2 };
            let active_precip_hr = qpf_in >= 0.025
                || matches!(
                    ptype,
                    "Snow" | "Freezing Rain" | "Sleet" | "Wintry Mix" | "Rain" | "Mixed"
                )
                || wcode >= 51;
            if (subfreezing_hr && !active_precip_hr) || (h_off < 2 && live_fzfg_active) || pct > 0 {
                if let Some(v) = vis_opt {
                    min_vis_mi = Some(min_vis_mi.map(|cur| cur.min(v)).unwrap_or(v));
                }
            }
            if pct > best_pct {
                best_pct = pct;
            }
            if pct >= 20 {
                active_hours.push((t_iso, pct));
            }
            fzfg_road_forcings.push(crate::services::road_weather::RoadForcingHour {
                valid_utc: step_utc,
                air_temp_f: temp_f,
                dewpoint_f: dew_f,
                wind_mph,
                cloud_pct,
                precip_in: qpf_in,
                pop_pct: if qpf_in >= 0.01 { 60.0 } else { 0.0 },
                is_frozen_precip: qpf_in >= 0.01 && temp_f <= 32.5,
                is_freezing_fog: pct >= 20,
                snow_cover_in: 0.0,
            });
        }

        // Phase 2: Extended Days 2–3 (Hours 36..=72) strictly coincident NBM v5.1 6-hour visibility guidance
        // Skip any date whose morning window (00..=10 CT) was already evaluated at 1-hour resolution in Phase 1!
        let mut phase2_won = false;
        let mut extended_day_label: Option<String> = None;
        if hours_window > 36 {
            let mut ext_dates: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
            for h_off in 36..hours_window {
                let step_utc = base_utc + chrono::Duration::hours(h_off as i64);
                let step_dt = step_utc + chrono::Duration::hours(central_utc_offset_hours(step_utc));
                let d_iso = step_dt.format("%Y-%m-%d").to_string();
                if morning_hr_counts.get(&d_iso).copied().unwrap_or(0) < 4 {
                    ext_dates.insert(d_iso);
                }
            }
            if let Some(ref nbm) = nbm_snap {
                for d_iso in ext_dates {
                    if let Some(nd) = nbm.lookup_day(&loc.id, loc.lat, loc.lon, &d_iso) {
                        let t_day = nd.tmin_f.unwrap_or(45.0);
                        // Strictly track sub-freezing dry visibility (`fzfg_min_vis_mi`), NEVER all-weather warm rain!
                        if t_day <= 33.0 {
                            if let Some(nv) = nd.fzfg_min_vis_mi.filter(|v| v.is_finite() && *v >= 0.0) {
                                min_vis_mi = Some(min_vis_mi.map(|cur| cur.min(nv)).unwrap_or(nv));
                            }
                        }
                        let has_fz_vis = nd.fzfg_min_vis_mi.map(|v| v <= 5.0).unwrap_or(false)
                            || nd.fzfg_vis_lt1_pct >= 15;
                        if has_fz_vis && t_day <= 33.0 {
                            let (ext_pct, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
                                temp_f: t_day,
                                dewpoint_f: t_day - 4.0,
                                wind_mph: (nd.gust_max_mph as f64 * 0.45).clamp(2.0, 12.0),
                                cloud_pct: 50.0,
                                precip_in: 0.0,
                                precip_type: "None",
                                wmo_code: 0,
                                hrrr_vis_mi: None,
                                nbm_vis_mi: nd.fzfg_min_vis_mi,
                                nbm_vis_lt1_pct: Some(nd.fzfg_vis_lt1_pct as f64),
                                cold_drainage_index: cdi,
                                goes_fog_active: false,
                                live_fzfg_obs: false,
                                live_vis_mi: None,
                                live_has_precip_or_obstruction: false,
                                is_overnight_or_morning: true,
                            });
                            if ext_pct > best_pct {
                                best_pct = ext_pct;
                                if ext_pct >= 20 {
                                    phase2_won = true;
                                    extended_day_label = chrono::NaiveDate::parse_from_str(&d_iso, "%Y-%m-%d")
                                        .ok()
                                        .map(|d| format!("{} Morning", d.format("%a")));
                                }
                            }
                        }
                    }
                }
            }
        }

        if live_fzfg_active {
            best_pct = best_pct.max(90);
            phase2_won = false;
        }
        // If no sub-freezing dry hour occurred in this window, report clean 10.0 mi ("10+ mi" clear)
        let min_vis_r = Some(
            min_vis_mi
                .map(|v| (v.clamp(0.05, 15.0) * 100.0).round() / 100.0)
                .unwrap_or(10.0),
        );
        let live_vis_r = live_vis_mi.map(|v| (v.clamp(0.05, 15.0) * 100.0).round() / 100.0);
        let window_lbl = if phase2_won && extended_day_label.is_some() {
            extended_day_label
        } else {
            format_fzfg_window(&active_hours, &base_hour_ct_iso, live_fzfg_active).or(extended_day_label)
        };
        let dom_label = freezing_fog_tier_label(best_pct, live_fzfg_active)
            .unwrap_or_else(|| "Clear / None".into());

        if loc.in_arkansas {
            if best_pct > max_ar_fzfg_pct {
                max_ar_fzfg_pct = best_pct;
            }
            if let Some(v) = min_vis_r {
                min_ar_vis_mi = Some(min_ar_vis_mi.map(|cur| cur.min(v)).unwrap_or(v));
            }
        }

        let vis_label = match min_vis_r {
            Some(v) if v >= 10.0 => "10+ mi".to_string(),
            Some(v) if v < 1.0 => format!("{:.2} mi", v),
            Some(v) => format!("{:.1} mi", v),
            None => "10+ mi".to_string(),
        };

        let (fz_min_bridge, fz_min_road, fz_bridge_ice) = if !fzfg_road_forcings.is_empty() {
            let fz_spin_cnt = fzfg_spin_forcings.len();
            let mut full_fz_forcings = Vec::with_capacity(fz_spin_cnt + fzfg_road_forcings.len());
            full_fz_forcings.extend_from_slice(&fzfg_spin_forcings);
            full_fz_forcings.extend_from_slice(&fzfg_road_forcings);
            let elev_ft = crate::services::ml_mos::estimate_arkansas_elevation_ft(loc.lat, loc.lon);
            let solved_all = crate::services::road_weather::solve_bridge_and_road_series(
                loc.lat,
                loc.lon,
                elev_ft,
                &full_fz_forcings,
            );
            let solved_win = solved_all.get(fz_spin_cnt..).unwrap_or(&[]);
            let r_sum = crate::services::road_weather::summarize_road_weather(&fzfg_road_forcings, solved_win);
            (
                Some(r_sum.min_bridge_temp_f),
                Some(r_sum.min_road_temp_f),
                (r_sum.max_bridge_ice_risk_pct >= 15).then_some(r_sum.max_bridge_ice_risk_pct),
            )
        } else {
            (None, None, None)
        };

        points.push(PrecipPoint {
            id: loc.id.clone(),
            name: loc.name.clone(),
            state: loc.state.clone(),
            lat: loc.lat,
            lon: loc.lon,
            in_arkansas: loc.in_arkansas,
            most_likely_min_in: 0.0,
            most_likely_max_in: 0.0,
            most_likely_label: if best_pct > 0 {
                format!("{}% risk", best_pct)
            } else {
                "None (0%)".to_string()
            },
            worst_case_min_in: 0.0,
            worst_case_max_in: 0.0,
            worst_case_label: vis_label,
            dominant_type: dom_label,
            prob_pct: best_pct,
            refs_lpmm_qpf_in: None,
            refs_ffri_pct: None,
            refs_apcp2_pct: None,
            refs_asnow1_pct: None,
            refs_asnow3_pct: None,
            freezing_fog_pct: Some(best_pct),
            min_visibility_mi: min_vis_r,
            freezing_fog_window: window_lbl,
            live_fzfg_active: Some(live_fzfg_active),
            live_visibility_mi: live_vis_r,
            csgd_rainfall: None,
            min_bridge_temp_f: fz_min_bridge,
            min_road_temp_f: fz_min_road,
            bridge_ice_risk_pct: fz_bridge_ice,
        });
    }

    (points, max_ar_fzfg_pct, min_ar_vis_mi)
}

#[cfg(test)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct UcarGfsAnchor {
    lat: f64,
    lon: f64,
    peak_cape: f64,
    peak_gust_mph: f64,
    min_frz_ft: f64,
    avg_frz_ft: f64,
}

#[cfg(test)]
fn parse_ucar_gfs_csv(csv: &str, lat: f64, lon: f64) -> Option<UcarGfsAnchor> {
    let mut peak_cape = 0.0_f64;
    let mut peak_gust_mph = 0.0_f64;
    let mut min_frz_ft = f64::INFINITY;
    let mut frz_sum = 0.0_f64;
    let mut frz_cnt = 0usize;
    let mut rows = 0usize;

    for (idx, line) in csv.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 7 {
            continue;
        }
        rows += 1;
        if let Ok(cape) = cols[4].trim().parse::<f64>() {
            if cape.is_finite() && cape >= 0.0 {
                peak_cape = peak_cape.max(cape);
            }
        }
        if let Ok(hgt_m) = cols[5].trim().parse::<f64>() {
            if hgt_m.is_finite() && (0.0..=12000.0).contains(&hgt_m) {
                let ft = hgt_m * 3.28084;
                if ft < min_frz_ft {
                    min_frz_ft = ft;
                }
                frz_sum += ft;
                frz_cnt += 1;
            }
        }
        if let Ok(gust_ms) = cols[6].trim().parse::<f64>() {
            if gust_ms.is_finite() && gust_ms >= 0.0 {
                peak_gust_mph = peak_gust_mph.max(gust_ms * 2.23694);
            }
        }
    }

    if rows == 0 {
        return None;
    }
    let avg_frz_ft = if frz_cnt > 0 { frz_sum / frz_cnt as f64 } else { 12000.0 };
    if !min_frz_ft.is_finite() {
        min_frz_ft = avg_frz_ft;
    }
    Some(UcarGfsAnchor {
        lat,
        lon,
        peak_cape,
        peak_gust_mph,
        min_frz_ft,
        avg_frz_ft,
    })
}

#[cfg(test)]
fn parse_ucar_rap_srh_csv(csv: &str) -> Option<(i32, i32)> {
    let mut max_0_1km = 0.0_f64;
    let mut max_0_3km = 0.0_f64;
    let mut rows = 0usize;
    for (idx, line) in csv.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 6 {
            continue;
        }
        let Ok(alt_m) = cols[1].trim().parse::<f64>() else {
            continue;
        };
        let Ok(srh) = cols[5].trim().parse::<f64>() else {
            continue;
        };
        if !srh.is_finite() {
            continue;
        }
        rows += 1;
        // Positive SRH favors cyclonic right-moving supercells; alt 500m = 0-1km layer, 1500m = 0-3km layer
        if (alt_m - 500.0).abs() < 200.0 {
            max_0_1km = max_0_1km.max(srh.max(0.0));
        } else if (alt_m - 1500.0).abs() < 300.0 {
            max_0_3km = max_0_3km.max(srh.max(0.0));
        }
    }
    if rows == 0 {
        return None;
    }
    Some((max_0_1km.round() as i32, max_0_3km.round() as i32))
}

/// Direct zero-quota Severe Storm Environment loader using official NOAA/NCEP GFS 0.25°
/// directly from AWS Open Data (`s3://noaa-gfs-bdp-pds` via `gfs_s3_synoptic_worker.py`).
/// Permanently replaces UCAR/NSF Unidata THREDDS (`thredds.ucar.edu`) — zero API quota, ~2s decode!
pub async fn fetch_gfs_s3_domain_severe(
    cache: &CacheStore,
    data_dir: &str,
    spc: &SpcBundle,
) -> Result<(Vec<SeverePoint>, Option<i32>)> {
    let snap = crate::services::s3_nwp::fetch_gfs_s3_severe_snapshot(cache, data_dir).await?;
    let regional_frz_ft = Some(snap.regional_frz_ft);

    let locs = domain_locations();
    let mut out = Vec::with_capacity(locs.len());
    for loc in locs {
        let spc_pt = evaluate_point(spc, loc.lat, loc.lon);
        let (peak_cape, peak_gust, min_frz_ft) = if let Some(c) = snap.cities.get(&loc.id) {
            (c.peak_cape as f64, c.peak_gust_mph as f64, c.min_frz_ft as f64)
        } else {
            (0.0, 15.0, snap.regional_frz_ft as f64)
        };
        let est_precip = if spc_pt.category != "NONE" && peak_cape >= 350.0 {
            0.10
        } else {
            0.0
        };
        let (torn_p, torn_i, torn_sig, wind_p, wind_i, wind_sig, hail_p, hail_i, hail_sig) =
            calibrate_severe_scores(&spc_pt, peak_cape, peak_gust, est_precip, min_frz_ft);
        let max_sev_i = torn_i.max(wind_i).max(hail_i);
        let thunder_p = compute_fallback_thunder_prob_pct(peak_cape, est_precip, max_sev_i, &spc_pt.category);

        out.push(SeverePoint {
            id: loc.id,
            name: loc.name,
            state: loc.state,
            lat: loc.lat,
            lon: loc.lon,
            in_arkansas: loc.in_arkansas,
            tornado_prob_pct: torn_p,
            tornado_intensity: torn_i,
            tornado_sig: torn_sig,
            wind_prob_pct: wind_p,
            wind_intensity: wind_i,
            wind_sig: wind_sig,
            hail_prob_pct: hail_p,
            hail_intensity: hail_i,
            hail_sig: hail_sig,
            thunder_prob_pct: thunder_p,
            thunder_tier: thunder_tier_label(thunder_p).to_string(),
            spc_category: spc_pt.category,
            arrival_time: None,
            arrival_t10: None,
            arrival_t50: None,
            arrival_t90: None,
            end_time: None,
            peak_cape_jkg: peak_cape.round() as i32,
            peak_gust_mph: peak_gust.round() as i32,
            refs_uh25_pct: None,
            refs_uh75_pct: None,
            refs_uh150_pct: None,
            refs_maxref50_pct: None,
            refs_cape1000_pct: None,
            refs_hlcy200_pct: None,
        });
    }

    Ok((out, regional_frz_ft))
}

/// Computes Heeler Weather Network's independent 0%-90% (5% step) Severe Weather Probabilities,
/// 0-5 Risk Level scale (aligned with NOAA SPC) + independent Sig tier, and town arrival/end times.
pub async fn fetch_domain_spatial_severe(
    client: &Client,
    cache: &CacheStore,
    spc: &SpcBundle,
) -> Result<Vec<SeverePoint>> {
    let locs = domain_locations();
    let raw_key = "om_spatial_severe:v5";
    let val: Value = if let Some(cached) = cache.get_fresh::<Value>(raw_key) {
        cached
    } else if open_meteo_in_cooldown(cache) {
        if let Some(stale) = cache.get_stale::<Value>(raw_key) {
            stale
        } else {
            return Err(anyhow!("Open-Meteo circuit breaker cooldown active"));
        }
    } else {
        let lats: String = locs
            .iter()
            .map(|l| format!("{:.3}", l.lat))
            .collect::<Vec<_>>()
            .join(",");
        let lons: String = locs
            .iter()
            .map(|l| format!("{:.3}", l.lon))
            .collect::<Vec<_>>()
            .join(",");
        let url = format!(
            "https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}&models=gfs_seamless,gfs_hrrr,ncep_rrfs_conus,ecmwf_ifs,icon_seamless&hourly=cape,convective_inhibition,wind_gusts_10m,precipitation,weather_code,freezing_level_height&wind_speed_unit=mph&precipitation_unit=inch&timezone=America%2FChicago&forecast_days=2",
            lats, lons
        );
        match client
            .get(&url)
            .timeout(std::time::Duration::from_secs(8))
            .send()
            .await
        {
            Ok(resp) => {
                if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
                    let cd = trip_open_meteo_cooldown_from_resp(cache, &resp);
                    if let Some(stale) = cache.get_stale::<Value>(raw_key) {
                        stale
                    } else {
                        return Err(anyhow!("Open-Meteo HTTP 429 (cooldown set for {}m)", cd / 60));
                    }
                } else {
                    match resp.error_for_status() {
                        Ok(ok_resp) => {
                            let v: Value = ok_resp.json().await?;
                            cache.set(raw_key, &v, 21600); // 6-hour synoptic cache (30-min Severe loop refreshes zero-quota S3 HRRR/MRMS/REFS/SPC!)
                            v
                        }
                        Err(e) => {
                            if let Some(stale) = cache.get_stale::<Value>(raw_key) {
                                stale
                            } else {
                                return Err(e.into());
                            }
                        }
                    }
                }
            }
            Err(e) => {
                if let Some(stale) = cache.get_stale::<Value>(raw_key) {
                    stale
                } else {
                    return Err(e.into());
                }
            }
        }
    };

    let entries = val
        .as_array()
        .ok_or_else(|| anyhow!("Expected batch array from severe spatial query"))?;

    let mut out = Vec::new();
    for (loc, entry) in locs.iter().zip(entries.iter()) {
        let spc_pt = evaluate_point(spc, loc.lat, loc.lon);

        let mut peak_cape = 0.0_f64;
        let mut peak_gust = 0.0_f64;
        let mut peak_precip = 0.0_f64;
        let mut min_frz_ft = 15000.0_f64;
        let mut storm_times: Vec<String> = Vec::new();
        let mut model_storm_onsets: [Option<usize>; 5] = [None; 5];
        let mut sev_times_ref: Vec<String> = Vec::new();
        let mut sev_start_idx_ref: usize = 0;

        if let Some(h) = entry.get("hourly") {
            let times: Vec<String> = h
                .get("time")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();

            let now_local_str = (Utc::now() + chrono::Duration::hours(central_utc_offset_hours(Utc::now())))
                .format("%Y-%m-%dT%H:00")
                .to_string();
            let start_idx = times
                .iter()
                .position(|t| t.as_str() >= now_local_str.as_str())
                .unwrap_or(0);
            sev_times_ref = times.clone();
            sev_start_idx_ref = start_idx;
            let end_idx = (start_idx + 24).min(times.len());
            for i in start_idx..end_idx {
                let mut hr_cape = 0.0_f64;
                let mut hr_gust = 0.0_f64;
                let hr_prec;
                let hr_tstm;

                let frz_is_m = entry
                    .pointer("/hourly_units/freezing_level_height_gfs_seamless")
                    .and_then(|v| v.as_str())
                    .map(|s| s.eq_ignore_ascii_case("m"))
                    .unwrap_or(false);
                let mut hr_prec_vals: Vec<f64> = Vec::with_capacity(5);
                let mut hr_tstm_votes = 0usize;
                for (m_idx, m) in ["gfs_seamless", "gfs_hrrr", "ncep_rrfs_conus", "ecmwf_ifs", "icon_seamless"]
                    .iter()
                    .enumerate()
                {
                    let c = read_series_at(h, &format!("cape_{}", m), i).unwrap_or(0.0);
                    // Open-Meteo reports CIN as positive magnitude (0..+300 J/kg); normalize strictly negative!
                    let cin = -read_series_at(h, &format!("convective_inhibition_{}", m), i)
                        .unwrap_or(0.0)
                        .abs();
                    let g = read_series_at(h, &format!("wind_gusts_10m_{}", m), i).unwrap_or(0.0);
                    let p = read_series_at(h, &format!("precipitation_{}", m), i).unwrap_or(0.0);
                    let wc = read_series_at(h, &format!("weather_code_{}", m), i).unwrap_or(0.0) as i32;
                    let fl_raw = read_series_at(h, &format!("freezing_level_height_{}", m), i)
                        .unwrap_or(13_000.0);
                    let fl = if frz_is_m { fl_raw * 3.28084 } else { fl_raw };
                    // Suppress capped non-precipitating CAPE when CIN < -175 J/kg
                    let eff_c = if cin < -175.0 && p < 0.04 && wc < 95 { c * 0.25 } else { c };
                    // Prevent RRFS alone from inflating CAPE/gusts/precip without a second model corroborating
                    let scale = if *m == "ncep_rrfs_conus" { 0.85 } else { 1.0 };

                    if model_storm_onsets[m_idx].is_none()
                        && (wc >= 95 || (eff_c * scale >= 550.0 && p >= 0.05) || g * scale >= 42.0)
                    {
                        model_storm_onsets[m_idx] = Some(i - start_idx);
                    }

                    hr_cape = hr_cape.max(eff_c * scale);
                    hr_gust = hr_gust.max(g * scale);
                    hr_prec_vals.push(p);
                    if fl >= 0.0 && fl < min_frz_ft {
                        min_frz_ft = fl;
                    }
                    if wc >= 95 {
                        hr_tstm_votes += 1;
                    }
                }
                // Require 2nd-highest model precipitation (prevents RRFS alone from flipping conv_active!)
                hr_prec_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                hr_prec = if hr_prec_vals.len() >= 2 {
                    hr_prec_vals[hr_prec_vals.len() - 2]
                } else {
                    hr_prec_vals.last().copied().unwrap_or(0.0)
                };
                hr_tstm = hr_tstm_votes >= 2 || (hr_tstm_votes >= 1 && hr_prec >= 0.04);

                peak_cape = peak_cape.max(hr_cape);
                peak_gust = peak_gust.max(hr_gust);
                peak_precip = peak_precip.max(hr_prec);

                if hr_tstm || (hr_cape >= 600.0 && hr_prec >= 0.08) || hr_gust >= 45.0 {
                    storm_times.push(format_hour_label(&times[i]));
                }
            }
        }

        let (torn_p, torn_i, torn_sig, wind_p, wind_i, wind_sig, hail_p, hail_i, hail_sig) = calibrate_severe_scores(
            &spc_pt,
            peak_cape,
            peak_gust,
            peak_precip,
            min_frz_ft,
        );
        let max_sev_i = torn_i.max(wind_i).max(hail_i);
        let thunder_p = compute_fallback_thunder_prob_pct(peak_cape, peak_precip, max_sev_i, &spc_pt.category);

        let (sev_t10, sev_t50, sev_t90) = {
            let weights = [1.0, 1.8, 1.4, 1.3, 1.0];
            let mut pairs: Vec<(f64, f64)> = model_storm_onsets
                .iter()
                .enumerate()
                .filter_map(|(mi, opt)| opt.map(|o| (o as f64, weights[mi])))
                .collect();
            if pairs.len() >= 2 && !sev_times_ref.is_empty() {
                pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let today_iso = sev_times_ref
                    .get(sev_start_idx_ref)
                    .and_then(|s| s.get(0..10))
                    .unwrap_or("");
                let h10 = weighted_onset_quantile(&pairs, 0.10);
                let h50 = weighted_onset_quantile(&pairs, 0.50).max(h10);
                let h90 = weighted_onset_quantile(&pairs, 0.90).max(h50);
                (
                    Some(format_arrival_offset_label(&sev_times_ref, sev_start_idx_ref, h10, today_iso)),
                    Some(format_arrival_offset_label(&sev_times_ref, sev_start_idx_ref, h50, today_iso)),
                    Some(format_arrival_offset_label(&sev_times_ref, sev_start_idx_ref, h90, today_iso)),
                )
            } else {
                (None, None, None)
            }
        };

        out.push(SeverePoint {
            id: loc.id.clone(),
            name: loc.name.clone(),
            state: loc.state.clone(),
            lat: loc.lat,
            lon: loc.lon,
            in_arkansas: loc.in_arkansas,
            tornado_prob_pct: torn_p,
            tornado_intensity: torn_i,
            tornado_sig: torn_sig,
            wind_prob_pct: wind_p,
            wind_intensity: wind_i,
            wind_sig: wind_sig,
            hail_prob_pct: hail_p,
            hail_intensity: hail_i,
            hail_sig: hail_sig,
            thunder_prob_pct: thunder_p,
            thunder_tier: thunder_tier_label(thunder_p).to_string(),
            spc_category: spc_pt.category,
            arrival_time: storm_times.first().cloned().or_else(|| sev_t50.clone()),
            arrival_t10: sev_t10,
            arrival_t50: sev_t50,
            arrival_t90: sev_t90,
            end_time: storm_times.last().cloned(),
            peak_cape_jkg: peak_cape.round() as i32,
            peak_gust_mph: peak_gust.round() as i32,
            refs_uh25_pct: None,
            refs_uh75_pct: None,
            refs_uh150_pct: None,
            refs_maxref50_pct: None,
            refs_cape1000_pct: None,
            refs_hlcy200_pct: None,
        });
    }

    Ok(out)
}

/// Calibrates independent Heeler severe probabilities onto 0%-90% (5% increments),
/// 0-5 Risk Level (aligned with NOAA SPC), and independent 0-2 Heeler Sig tiers
/// by combining multi-model CAPE/gust/convective-rate/freezing-level diagnostics with SPC outlooks.
pub fn calibrate_severe_scores(
    spc: &crate::services::spc::SpcPointRisk,
    peak_cape: f64,
    peak_gust: f64,
    peak_precip: f64,
    min_frz_ft: f64,
) -> (u8, u8, u8, u8, u8, u8, u8, u8, u8) {
    // Independent NWP convective signal
    let conv_active = peak_cape >= 350.0 && peak_precip >= 0.04;

    // Tornado probability (0..=60, 5% step; preserves 2% Marginal)
    // March 3, 2026 NOAA SPC rule: Conditional Intensity (CIG1-3) is strictly DECOUPLED from probability!
    // Never synthesize tornado probabilities from unsheared CAPE+gust alone (avoids summer pulse-storm false alarms);
    // only allow modest thermodynamic reinforcement when official SPC already indicates tornado potential (>= 2%).
    let mut torn_raw = spc.torn_prob as f64;
    if spc.torn_prob >= 2 {
        if conv_active && peak_cape >= 1500.0 && peak_gust >= 40.0 {
            torn_raw = torn_raw.max(10.0);
        } else if conv_active && peak_cape >= 900.0 && peak_gust >= 35.0 {
            torn_raw = torn_raw.max(5.0);
        }
    }
    let torn_p = quantize_tornado_pct(torn_raw.min(60.0));
    let torn_sig = if torn_p >= 2 { spc.torn_sig.min(3) } else { 0 };
    let torn_i = severe_risk_level_5(torn_p, torn_sig, true);

    // Damaging wind probability (0..=90, 5% step; supports March 2026 SPC 75%/90% wind tiers!)
    let mut wind_raw = spc.wind_prob as f64;
    if peak_gust >= 58.0 && conv_active {
        wind_raw = wind_raw.max(45.0);
    } else if peak_gust >= 48.0 && conv_active {
        wind_raw = wind_raw.max(25.0);
    } else if peak_gust >= 40.0 && conv_active {
        wind_raw = wind_raw.max(10.0);
    } else if conv_active && peak_cape >= 1000.0 {
        wind_raw = wind_raw.max(5.0);
    }
    let wind_p = quantize_5pct(wind_raw.min(90.0));
    let wind_sig = if wind_p >= 5 {
        spc.wind_sig.max(if conv_active && peak_gust >= 58.0 { 1 } else { 0 }).min(3)
    } else {
        0
    };
    let wind_i = severe_risk_level_5(wind_p, wind_sig, false);

    // Hail probability (0..=60, 5% step — official SPC hail max is 60%)
    let mut hail_raw = spc.hail_prob as f64;
    let favorable_hail_frz = min_frz_ft <= 12500.0;
    if conv_active && peak_cape >= 2000.0 && favorable_hail_frz {
        hail_raw = hail_raw.max(30.0);
    } else if conv_active && peak_cape >= 1200.0 && favorable_hail_frz {
        hail_raw = hail_raw.max(15.0);
    } else if conv_active && peak_cape >= 650.0 {
        hail_raw = hail_raw.max(5.0);
    }
    let hail_p = quantize_5pct(hail_raw.min(60.0));
    let hail_sig = if hail_p >= 5 {
        spc.hail_sig
            .max(if conv_active && peak_cape >= 2000.0 && favorable_hail_frz { 1 } else { 0 })
            .min(3)
    } else {
        0
    };
    let hail_i = severe_risk_level_5(hail_p, hail_sig, false);

    (torn_p, torn_i, torn_sig, wind_p, wind_i, wind_sig, hail_p, hail_i, hail_sig)
}

pub fn severe_summary_headline(max_i: u8) -> String {
    match max_i {
        5 => "High Severe Weather Risk (Level 5/5) — Take Immediate Precautions".into(),
        4 => "Moderate Severe Weather Risk (Level 4/5) — High-Impact Storms Likely".into(),
        3 => "Enhanced Severe Weather Risk (Level 3/5) — Stay Alert".into(),
        2 => "Slight Severe Weather Risk (Level 2/5) — Scattered Severe Storms Possible".into(),
        1 => "Marginal Severe Weather Risk (Level 1/5) — Isolated Severe Storm Potential".into(),
        _ => "No Significant Severe Weather Expected".into(),
    }
}

pub fn build_severe_summary(
    spc: &SpcBundle,
    loc: &LocationSpec,
    peak_cape: i32,
    peak_gust: i32,
    peak_precip_in: f64,
    min_freezing_level_ft: f64,
    arrival: Option<String>,
    end: Option<String>,
) -> SevereSummaryCard {
    let spc_pt = evaluate_point(spc, loc.lat, loc.lon);
    let (tp, ti, ts, wp, wi, ws, hp, hi, hs) = calibrate_severe_scores(
        &spc_pt,
        peak_cape as f64,
        peak_gust as f64,
        peak_precip_in,
        min_freezing_level_ft,
    );

    let max_i = ti.max(wi).max(hi);
    let headline = severe_summary_headline(max_i);

    SevereSummaryCard {
        tornado_prob_pct: tp,
        tornado_intensity: ti,
        tornado_sig: ts,
        wind_prob_pct: wp,
        wind_intensity: wi,
        wind_sig: ws,
        hail_prob_pct: hp,
        hail_intensity: hi,
        hail_sig: hs,
        headline,
        arrival_window: arrival,
        arrival_t10: None,
        arrival_t50: None,
        arrival_t90: None,
        end_window: end,
        spc_category: spc_pt.category,
    }
}

/// Quantizes a probability strictly onto 0%..=90% in 5% increments (standard 2.5% half-step cutoff).
pub fn quantize_5pct(raw: f64) -> u8 {
    if !raw.is_finite() || raw < 2.5 {
        return 0;
    }
    let clamped = raw.clamp(0.0, 90.0);
    let stepped = ((clamped / 5.0).round() * 5.0).clamp(5.0, 90.0);
    stepped as u8
}

/// Tornado probability quantizer preserving official SPC 2% Marginal Tornado tier (never inflates 2% -> 5%).
pub fn quantize_tornado_pct(raw: f64) -> u8 {
    if raw < 1.5 {
        return 0;
    }
    if raw < 3.5 {
        return 2;
    }
    quantize_5pct(raw)
}

/// Maps calibrated severe probability + independent Heeler Sig tier (0..=2) onto the
/// 0-5 severe risk scale aligned 1-to-1 with March 3, 2026 NOAA SPC probabilistic-to-categorical rules:
///   0 = None · 1 = Marginal · 2 = Slight · 3 = Enhanced · 4 = Moderate · 5 = High
/// Tornado: 2% = 1/5, 5% = 2/5, 10–15% (incl. 15%+CIG1) = 3/5, 30% (or 15%+CIG2) = 4/5, 45%+ (or 30%+CIG2) = 5/5.
/// Wind / Hail / Day 3: 5–10% = 1/5, 15–25% = 2/5, 30–45% (incl. 45%+CIG1) = 3/5, 60% (or 45%+CIG2) = 4/5, 70%+ (or 60%+CIG2) = 5/5.
pub fn quantize_thunder_pct(val: f64) -> u8 {
    if !val.is_finite() || val < 12.5 {
        return 0;
    }
    (((val / 5.0).round() as i32) * 5).clamp(15, 95) as u8
}

pub fn thunder_tier_label(prob_pct: u8) -> &'static str {
    if prob_pct >= 60 {
        "Widespread"
    } else if prob_pct >= 35 {
        "Scattered"
    } else if prob_pct >= 15 {
        "Isolated"
    } else {
        "None"
    }
}

pub fn compute_fallback_thunder_prob_pct(
    peak_cape_jkg: f64,
    precip_in: f64,
    max_severe_intensity: u8,
    spc_cat: &str,
) -> u8 {
    let pcp_f = (precip_in / 0.05).clamp(0.0, 1.0);
    let mut raw = if peak_cape_jkg >= 60.0 && pcp_f >= 0.10 {
        let cape_f = ((peak_cape_jkg - 50.0) / 550.0).clamp(0.0, 1.0);
        (16.0 + 58.0 * cape_f.powf(0.70)) * pcp_f.powf(0.65)
    } else {
        0.0
    };
    if max_severe_intensity >= 2 {
        raw = raw.max(60.0);
    } else if max_severe_intensity >= 1 {
        raw = raw.max(35.0);
    } else if raw < 12.5 && spc_cat.eq_ignore_ascii_case("TSTM") && peak_cape_jkg == 0.0 && precip_in == 0.0 {
        // Pure SPC-only fallback when all NWP feeds are offline
        raw = 35.0;
    }
    quantize_thunder_pct(raw)
}

pub fn severe_risk_level_5(prob: u8, sig_tier: u8, is_tornado: bool) -> u8 {
    if prob == 0 {
        return 0;
    }
    if is_tornado {
        // March 3, 2026 NOAA SPC SCN 26-11 Tornado Probability + CIG1-3 matrix
        if prob >= 45 || (sig_tier >= 2 && prob >= 30) || (sig_tier >= 3 && prob >= 15) {
            5
        } else if prob >= 30 || (sig_tier >= 2 && prob >= 15) || (sig_tier >= 3 && prob >= 10) {
            4
        } else if prob >= 10 {
            3
        } else if prob >= 5 {
            2
        } else if prob >= 2 {
            1
        } else {
            0
        }
    } else if prob >= 75 || (sig_tier >= 2 && prob >= 60) || (sig_tier >= 3 && prob >= 45) {
        // March 3, 2026 NOAA SPC SCN 26-11 Wind (incl. 75%/90% + CIG1-3) / Hail (CIG1-2) / Day 3 matrix
        5
    } else if prob >= 60 || (sig_tier >= 2 && prob >= 45) || (sig_tier >= 3 && prob >= 30) {
        4
    } else if prob >= 30 {
        3
    } else if prob >= 15 {
        2
    } else if prob >= 5 {
        1
    } else {
        0
    }
}

pub fn format_precip_range(val_in: f64) -> (f64, f64, String) {
    if val_in < 0.02 {
        return (0.0, 0.0, "0.00\"".into());
    }
    if val_in < 0.10 {
        return (0.01, 0.10, "< 0.10\"".into());
    }
    let lo = ((val_in * 0.80) * 20.0).floor() / 20.0;
    let hi = ((val_in * 1.20) * 20.0).ceil() / 20.0;
    let hi = hi.max(lo + 0.10);
    let label = if hi >= 1.0 {
        format!("{:.1}–{:.1}\"", lo, hi)
    } else {
        format!("{:.2}–{:.2}\"", lo, hi)
    };
    ((lo * 100.0).round() / 100.0, (hi * 100.0).round() / 100.0, label)
}

fn read_series_at(obj: &Value, key: &str, idx: usize) -> Option<f64> {
    obj.get(key)?.as_array()?.get(idx)?.as_f64()
}

fn read_f64_vec(obj: &Value, key: &str) -> Vec<f64> {
    obj.get(key)
        .and_then(|v| v.as_array())
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
        .unwrap_or_default()
}

fn read_opt_f64_vec(obj: &Value, key: &str) -> Vec<Option<f64>> {
    obj.get(key)
        .and_then(|v| v.as_array())
        .map(|a| a.iter().map(|x| x.as_f64().filter(|v| v.is_finite())).collect())
        .unwrap_or_default()
}

fn read_str_at(obj: &Value, key: &str, idx: usize) -> Option<String> {
    obj.get(key)?
        .as_array()?
        .get(idx)?
        .as_str()
        .map(|s| s.to_string())
}

fn collect_indexed_models_at(obj: &Value, base: &str, idx: usize) -> Vec<(usize, f64)> {
    let mut vals = Vec::new();
    for (mi, m) in ENSEMBLE_MODELS.iter().enumerate() {
        if let Some(v) = read_series_at(obj, &format!("{}_{}", base, m), idx) {
            vals.push((mi, v));
        }
    }
    if vals.is_empty() {
        if let Some(v) = read_series_at(obj, base, idx) {
            vals.push((0, v));
        }
    }
    vals
}

fn weighted_mean_indexed(vals: &[(usize, f64)], weights: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut sum = 0.0;
    let mut wsum = 0.0;
    for &(mi, v) in vals {
        let w = weights.get(mi).copied().unwrap_or(1.0);
        sum += v * w;
        wsum += w;
    }
    if wsum > 0.0 {
        Some(sum / wsum)
    } else {
        None
    }
}

fn weighted_half_spread_indexed(
    vals: &[(usize, f64)],
    weights: &[f64],
    mean: f64,
    min_half_spread: f64,
    max_half_spread: f64,
) -> f64 {
    if vals.len() <= 1 {
        return min_half_spread;
    }
    let mut var_sum = 0.0;
    let mut wsum = 0.0;
    for &(mi, v) in vals {
        if !v.is_finite() {
            continue;
        }
        let w = weights.get(mi).copied().unwrap_or(1.0).max(0.0);
        let d = v - mean;
        var_sum += w * d * d;
        wsum += w;
    }
    if wsum <= 0.0 {
        return min_half_spread;
    }
    let std = (var_sum / wsum).sqrt();
    // 1.15σ covers ~75% of weighted model consensus without letting a low-weight outlier explode the range
    (std * 1.15).clamp(min_half_spread, max_half_spread)
}

fn weighted_range_indexed(
    vals: &[(usize, f64)],
    weights: &[f64],
    min_half_spread: f64,
) -> (f64, f64) {
    if vals.is_empty() {
        return (55.0, 58.0);
    }
    let mean = weighted_mean_indexed(vals, weights).unwrap_or(vals[0].1);
    let max_half = (min_half_spread * 5.0).max(6.0);
    let half = weighted_half_spread_indexed(vals, weights, mean, min_half_spread, max_half);
    (mean - half, mean + half)
}

pub fn percentile(vals: &[f64], p: f64) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((s.len() - 1) as f64 * p).clamp(0.0, (s.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        Some(s[lo])
    } else {
        let frac = idx - lo as f64;
        Some(s[lo] * (1.0 - frac) + s[hi] * frac)
    }
}

fn weighted_circular_mean_indexed(vals: &[(usize, f64)], weights: &[f64]) -> Option<f64> {
    let mut sx = 0.0;
    let mut cx = 0.0;
    let mut wsum = 0.0;
    for &(idx, deg) in vals {
        if !deg.is_finite() {
            continue;
        }
        let w = weights.get(idx).copied().unwrap_or(1.0).max(0.05);
        let r = deg.to_radians();
        sx += w * r.sin();
        cx += w * r.cos();
        wsum += w;
    }
    if wsum > 0.0 && sx.hypot(cx) > 1e-6 {
        Some(sx.atan2(cx).to_degrees().rem_euclid(360.0))
    } else {
        None
    }
}

fn wmo_severity_rank(c: i32) -> i32 {
    match c {
        99 => 100,
        96 => 95,
        95 => 90,
        67 => 85,
        66 => 82,
        57 => 80,
        56 => 78,
        86 => 75,
        75 => 74,
        73 => 72,
        85 => 70,
        71 | 77 => 68,
        82 => 62,
        65 => 60,
        81 => 56,
        63 => 54,
        80 => 50,
        61 => 48,
        55 => 42,
        53 => 40,
        51 => 38,
        48 => 30,
        45 => 28,
        3 => 15,
        2 => 10,
        1 => 5,
        _ => 0,
    }
}

/// Severity-aware weighted consensus for WMO weather codes so light rain showers (80)
/// never erase heavy freezing rain (67) or heavy snow (75), and a single rogue model
/// never overrides 7 agreeing models.
fn dominant_wcode_weighted(codes: &[(usize, f64)], weights: &[f64]) -> i32 {
    if codes.is_empty() {
        return 0;
    }
    let total_w: f64 = codes
        .iter()
        .map(|(i, _)| weights.get(*i).copied().unwrap_or(1.0).max(0.05))
        .sum();
    if total_w <= 0.0 {
        return 0;
    }
    // Check if >=25% ensemble weight supports precipitation/storms; if so, pick the highest-ranked
    // precip/storm bucket with meaningful support (or weighted mode among wet models).
    let mut precip_w = 0.0;
    let mut wet_by_code: Vec<(i32, f64)> = Vec::new();
    let mut dry_by_code: Vec<(i32, f64)> = Vec::new();
    for &(idx, v) in codes {
        let c = v.round() as i32;
        let w = weights.get(idx).copied().unwrap_or(1.0).max(0.05);
        if c >= 51 {
            precip_w += w;
            if let Some(entry) = wet_by_code.iter_mut().find(|(k, _)| *k == c) {
                entry.1 += w;
            } else {
                wet_by_code.push((c, w));
            }
        } else if let Some(entry) = dry_by_code.iter_mut().find(|(k, _)| *k == c) {
            entry.1 += w;
        } else {
            dry_by_code.push((c, w));
        }
    }
    if precip_w / total_w >= 0.25 && !wet_by_code.is_empty() {
        // Prefer any severe/wintry/precip code backed by >=20% of total weight, ranked by severity
        wet_by_code.sort_by(|a, b| {
            wmo_severity_rank(b.0)
                .cmp(&wmo_severity_rank(a.0))
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        if let Some((best_c, _)) = wet_by_code.iter().find(|(_, w)| *w / total_w >= 0.20) {
            return *best_c;
        }
        return wet_by_code[0].0;
    }
    dry_by_code.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| wmo_severity_rank(b.0).cmp(&wmo_severity_rank(a.0)))
    });
    dry_by_code.first().map(|(c, _)| *c).unwrap_or(0)
}

#[allow(dead_code)]
fn dominant_wcode(codes: &[f64]) -> i32 {
    let indexed: Vec<(usize, f64)> = codes.iter().copied().enumerate().collect();
    dominant_wcode_weighted(&indexed, &[])
}

fn classify_precip_type(wcode: i32, t_min: i32, t_max: i32, snow_in: f64, p90: f64) -> String {
    classify_precip_type_ml(wcode, t_min, t_max, snow_in, p90, None, None)
}

fn classify_precip_type_ml(
    wcode: i32,
    t_min: i32,
    t_max: i32,
    snow_in: f64,
    p90: f64,
    ml_frozen_prob: Option<f64>,
    ml_ice_prob: Option<f64>,
) -> String {
    if p90 < 0.01 && wcode < 51 {
        return "None".into();
    }
    if matches!(wcode, 95 | 96 | 99) {
        return "Thunderstorms".into();
    }
    // Evaluate Arkansas ML-MOS v3 Winter Precip-Type classifier BEFORE raw Open-Meteo WMO snow/ice shortcuts
    // so calibrated wet-bulb / thermal physics can cleanly override false 37°F WMO Snow codes!
    if let Some(pf) = ml_frozen_prob {
        let pi = ml_ice_prob.unwrap_or(0.0);
        if pf >= 0.55 && t_min <= 38 {
            if pi >= 0.42 && t_min <= 34 {
                return "Freezing Rain".into();
            } else if pi >= 0.28 && t_min >= 28 && t_min <= 36 {
                return "Wintry Mix".into();
            } else {
                return "Snow".into();
            }
        } else if pf >= 0.35 && t_min <= 36 {
            return "Wintry Mix".into();
        } else if pf < 0.22 && t_min >= 34 && snow_in < 0.02 {
            return "Rain".into();
        }
    }
    if matches!(wcode, 56 | 57 | 66 | 67) && t_min <= 34 {
        return "Freezing Rain".into();
    }
    if matches!(wcode, 71 | 73 | 75 | 77 | 85 | 86) && t_min <= 36 {
        return "Snow".into();
    }
    match wcode {
        _ if snow_in > 0.05 && t_min <= 34 => "Snow".into(),
        // Guard against false daily Freezing Rain when daytime high warms well above freezing (e.g., 30°F dry AM + 55°F PM rain)
        _ if t_min <= 32 && t_max <= 38 && p90 > 0.02 => "Freezing Rain".into(),
        _ => "Rain".into(),
    }
}

fn classify_precip_severity(
    pop: u8,
    med_in: f64,
    p90_in: f64,
    cape: i32,
    gust: i32,
    wcode: i32,
) -> String {
    if pop < 15 && p90_in < 0.01 {
        "None".into()
    } else if wcode >= 96 || (cape >= 1500 && gust >= 50) {
        "Severe".into()
    } else if p90_in >= 0.30 || med_in >= 0.20 || wcode >= 95 {
        "Heavy".into()
    } else if p90_in >= 0.10 || med_in >= 0.06 {
        "Moderate".into()
    } else {
        "Light".into()
    }
}

fn wmo_code_to_label_icon(code: i32, temp_f: i32, snow_in: f64) -> (String, String) {
    match code {
        0 => ("Clear / Sunny".into(), "clear".into()),
        1 => ("Mostly Sunny".into(), "clear".into()),
        2 => ("Partly Cloudy".into(), "partly-cloudy".into()),
        3 => ("Overcast / Cloudy".into(), "cloudy".into()),
        48 if temp_f <= 33 => ("Freezing Fog".into(), "fog".into()),
        45 if temp_f <= 32 => ("Freezing Fog".into(), "fog".into()),
        45 | 48 => ("Foggy".into(), "fog".into()),
        51 | 53 | 55 => ("Light Drizzle".into(), "rain".into()),
        56 | 57 | 66 | 67 => ("Freezing Rain".into(), "ice".into()),
        61 | 80 => ("Light Rain".into(), "rain".into()),
        63 | 81 => ("Rain Showers".into(), "rain".into()),
        65 | 82 => ("Heavy Rain".into(), "rain".into()),
        71 | 73 | 75 | 77 | 85 | 86 => ("Snow".into(), "snow".into()),
        95 => ("Thunderstorms".into(), "storm".into()),
        96 | 99 => ("Severe Thunderstorms".into(), "storm".into()),
        _ if snow_in > 0.05 && temp_f <= 34 => ("Snow Showers".into(), "snow".into()),
        _ => ("Partly Cloudy".into(), "partly-cloudy".into()),
    }
}

/// Smooth zero-cliff Apparent Temperature ("Feels Like", °F):
/// - `T <= 50.0°F` & `wind >= 3.0 mph`: Exact official NOAA Wind Chill (100% NWS advisory parity)
/// - `50.0°F < T < 68.0°F` & `wind >= 3.0 mph`: C1-smooth cosine taper of NOAA convective wind
///   cooling down to 0°F at 68°F (eliminates the artificial 3–5°F jump at 50.1°F on crisp breezy days)
/// - `72.0°F <= T < 80.0°F` & `RH >= 55%`: Smooth quadratic ramp into NOAA Rothfusz Heat Index
/// - `T >= 80.0°F` & `RH >= 40%`: Exact official NOAA Rothfusz Heat Index
pub fn compute_feels_like_f(temp_f: f64, rh: f64, wind_mph: f64) -> f64 {
    let noaa_wc = |t: f64, w: f64| {
        let v16 = w.powf(0.16);
        35.74 + 0.6215 * t - 35.75 * v16 + 0.4275 * t * v16
    };
    let noaa_hi = |t: f64, r: f64| -> f64 {
        // Official NWS Steadman screening + Rothfusz polynomial (valid across ALL RH including <40%!)
        let simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + r * 0.094);
        if 0.5 * (simple + t) < 80.0 {
            return simple.max(t);
        }
        let mut hi = -42.379 + 2.04901523 * t + 10.14333127 * r
            - 0.22475541 * t * r
            - 0.00683783 * t * t
            - 0.05481717 * r * r
            + 0.00122874 * t * t * r
            + 0.00085282 * t * r * r
            - 0.00000199 * t * t * r * r;
        // Official NWS Rothfusz low-RH (<13%) and high-RH (>85%) boundary adjustments
        if r < 13.0 && (80.0..=112.0).contains(&t) {
            hi -= ((13.0 - r) / 4.0) * ((17.0 - (t - 95.0).abs()) / 17.0).max(0.0).sqrt();
        } else if r > 85.0 && (80.0..=87.0).contains(&t) {
            hi += ((r - 85.0) / 10.0) * ((87.0 - t) / 5.0);
        }
        hi.max(t)
    };

    if temp_f <= 50.0 && wind_mph >= 3.0 {
        noaa_wc(temp_f, wind_mph)
    } else if temp_f > 50.0 && temp_f < 68.0 && wind_mph >= 3.0 {
        let u = (temp_f - 50.0) / 18.0;
        let taper = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
        let wc_delta = (noaa_wc(temp_f, wind_mph) - temp_f).min(0.0);
        temp_f + taper * wc_delta
    } else if temp_f >= 72.0 && temp_f < 80.0 {
        let u = (temp_f - 72.0) / 8.0;
        let hi_delta = (noaa_hi(80.0, rh) - 80.0).max(0.0);
        temp_f + (u * u) * hi_delta
    } else if temp_f >= 80.0 {
        noaa_hi(temp_f, rh)
    } else {
        temp_f
    }
}

/// Exact Magnus-Tetens dewpoint (°F) from air temperature (°F) and relative humidity (%), clamped <= temp_f.
pub fn compute_dewpoint_f(temp_f: f64, rh_pct: f64) -> f64 {
    let tc = (temp_f - 32.0) * 5.0 / 9.0;
    let rh = rh_pct.clamp(1.0, 100.0);
    let a = 17.625;
    let b = 243.04;
    let gamma = (rh / 100.0).ln() + (a * tc) / (b + tc);
    let dp_c = (b * gamma) / (a - gamma);
    let dp_f = dp_c * 9.0 / 5.0 + 32.0;
    dp_f.min(temp_f)
}

fn format_hour_label(iso: &str) -> String {
    NaiveDateTime::parse_from_str(iso, "%Y-%m-%dT%H:%M")
        .map(|dt| dt.format("%-I %p").to_string())
        .unwrap_or_else(|_| iso.to_string())
}

fn format_clock_time(iso: &str) -> String {
    NaiveDateTime::parse_from_str(iso, "%Y-%m-%dT%H:%M")
        .map(|dt| dt.format("%-I:%M %p").to_string())
        .unwrap_or_else(|_| iso.to_string())
}

fn format_day_label(date_str: &str, idx: usize) -> String {
    if idx == 0 {
        return "Today".into();
    }
    if idx == 1 {
        return "Tomorrow".into();
    }
    NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .map(|d| d.format("%a %b %-d").to_string())
        .unwrap_or_else(|_| date_str.to_string())
}

fn map_met_no_symbol(sym: &str) -> (&'static str, &'static str, &'static str) {
    let s = sym.to_lowercase();
    if s.contains("thunder") {
        ("Thunderstorms", "storm", "Thunderstorm")
    } else if s.contains("snow") || s.contains("sleet") {
        ("Snow / Wintry Mix", "snow", "Snow")
    } else if s.contains("heavyrain") {
        ("Heavy Rain", "rain", "Rain")
    } else if s.contains("rain") || s.contains("drizzle") || s.contains("shower") {
        ("Rain Showers", "rain", "Rain")
    } else if s.contains("fog") {
        ("Fog", "fog", "None")
    } else if s.contains("partlycloudy") || s.contains("fair") {
        ("Partly Cloudy", "partly-cloudy", "None")
    } else if s.contains("cloudy") {
        ("Mostly Cloudy", "cloudy", "None")
    } else {
        ("Clear", "clear", "None")
    }
}

/// Tier-3 independent FOSS/Open-Data global ECMWF backup via MET Norway (api.met.no).
/// Used ONLY if both Open-Meteo (Tier 1) AND direct NOAA/NWS gridpoints (Tier 2) are unavailable.
pub async fn fetch_met_no_backup_ensemble(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    loc: &LocationSpec,
    obs: Option<&NwsObs>,
) -> Result<PointEnsembleResult> {
    let lat_snap = (loc.lat / 0.15).round() * 0.15;
    let lon_snap = (loc.lon / 0.15).round() * 0.15;
    let cache_key = format!("met_no_backup:v1:{:.2}:{:.2}", lat_snap, lon_snap);

    let val: Value = if let Some(cached) = cache.get_fresh::<Value>(&cache_key) {
        cached
    } else if rate_limit::is_cooling_down("met_no") {
        if let Some(stale) = cache.get_stale::<Value>(&cache_key) {
            stale
        } else {
            return Err(anyhow!("MET Norway HTTP 429 cooldown active"));
        }
    } else {
        let url = format!(
            "https://api.met.no/weatherapi/locationforecast/2.0/compact?lat={:.3}&lon={:.3}",
            lat_snap, lon_snap
        );
        match client
            .get(&url)
            .header("User-Agent", user_agent)
            .header("Accept", "application/json")
            .timeout(std::time::Duration::from_secs(12))
            .send()
            .await
        {
            Ok(resp) if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS => {
                let cd = rate_limit::trip_from_response("met_no", &resp, 900, 21600);
                if let Some(stale) = cache.get_stale::<Value>(&cache_key) {
                    stale
                } else {
                    return Err(anyhow!("MET Norway HTTP 429 (cooldown {}m)", (cd + 59) / 60));
                }
            }
            Ok(resp) if resp.status().is_success() => {
                let parsed: Value = resp.json().await?;
                cache.set(&cache_key, &parsed, 1800); // 30-min cache
                parsed
            }
            Ok(resp) => {
                if let Some(stale) = cache.get_stale::<Value>(&cache_key) {
                    stale
                } else {
                    return Err(anyhow!("MET Norway backup HTTP {}", resp.status()));
                }
            }
            Err(e) => {
                if let Some(stale) = cache.get_stale::<Value>(&cache_key) {
                    stale
                } else {
                    return Err(anyhow!("MET Norway backup request failed: {}", e));
                }
            }
        }
    };

    let series = val
        .pointer("/properties/timeseries")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("MET Norway response missing timeseries"))?;
    if series.is_empty() {
        return Err(anyhow!("MET Norway timeseries empty"));
    }

    let now_utc = Utc::now();
    let tz_offset = central_utc_offset_hours(now_utc);

    let mut hourly: Vec<HourlyForecast> = Vec::new();
    let mut daily_buckets: std::collections::BTreeMap<
        String,
        (Vec<f64>, Vec<f64>, Vec<f64>, Vec<String>),
    > = std::collections::BTreeMap::new();

    let mut first_temp_f: Option<f64> = None;
    let mut first_rh: Option<f64> = None;
    let mut first_wind_mph: Option<f64> = None;
    let mut first_wind_deg: Option<f64> = None;
    let mut first_press_hpa: Option<f64> = None;
    let mut press_series_hpa: Vec<f64> = Vec::new();
    let mut daily_press_buckets: std::collections::BTreeMap<String, Vec<f64>> = std::collections::BTreeMap::new();
    let mut first_cond: String = "Partly Cloudy".into();
    let mut peak_gust_mph: i32 = 0;

    for step in series {
        let Some(t_str) = step.get("time").and_then(|v| v.as_str()) else {
            continue;
        };
        let Ok(dt_utc) = chrono::DateTime::parse_from_rfc3339(t_str) else {
            continue;
        };
        let dt_local = dt_utc.with_timezone(&Utc) + chrono::Duration::hours(tz_offset);
        let date_str = dt_local.format("%Y-%m-%d").to_string();
        let iso_local = dt_local.format("%Y-%m-%dT%H:%M").to_string();

        let inst = step.pointer("/data/instant/details");
        let temp_c = inst
            .and_then(|d| d.get("air_temperature"))
            .and_then(|v| v.as_f64())
            .unwrap_or(15.0);
        let temp_f = temp_c * 9.0 / 5.0 + 32.0;
        let rh = inst
            .and_then(|d| d.get("relative_humidity"))
            .and_then(|v| v.as_f64())
            .unwrap_or(60.0)
            .clamp(5.0, 100.0);
        let wind_ms = inst
            .and_then(|d| d.get("wind_speed"))
            .and_then(|v| v.as_f64())
            .unwrap_or(3.0);
        let wind_mph = wind_ms * 2.23694;
        let wind_deg = inst
            .and_then(|d| d.get("wind_from_direction"))
            .and_then(|v| v.as_f64())
            .unwrap_or(180.0);
        let press_hpa = inst
            .and_then(|d| d.get("air_pressure_at_sea_level"))
            .and_then(|v| v.as_f64())
            .filter(|v| (930.0..=1067.0).contains(v));
        if let Some(ph) = press_hpa {
            if first_press_hpa.is_none() {
                first_press_hpa = Some(ph);
            }
            if press_series_hpa.len() < 8 {
                press_series_hpa.push(ph);
            }
            daily_press_buckets.entry(date_str.clone()).or_default().push(ph);
        }

        let precip_mm = step
            .pointer("/data/next_1_hours/details/precipitation_amount")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                step.pointer("/data/next_6_hours/details/precipitation_amount")
                    .and_then(|v| v.as_f64())
                    .map(|p| p / 6.0)
            })
            .unwrap_or(0.0);
        let sym = step
            .pointer("/data/next_1_hours/summary/symbol_code")
            .and_then(|v| v.as_str())
            .or_else(|| {
                step.pointer("/data/next_6_hours/summary/symbol_code")
                    .and_then(|v| v.as_str())
            })
            .or_else(|| {
                step.pointer("/data/next_12_hours/summary/symbol_code")
                    .and_then(|v| v.as_str())
            })
            .unwrap_or("partlycloudy_day");

        let (cond, icon, ptype_raw) = map_met_no_symbol(sym);
        let precip_chance = if precip_mm >= 2.0 {
            80u8
        } else if precip_mm >= 0.5 {
            60u8
        } else if precip_mm >= 0.1 {
            35u8
        } else if ptype_raw != "None" {
            25u8
        } else {
            0u8
        };

        if first_temp_f.is_none() {
            first_temp_f = Some(temp_f);
            first_rh = Some(rh);
            first_wind_mph = Some(wind_mph);
            first_wind_deg = Some(wind_deg);
            first_cond = cond.to_string();
        }
        peak_gust_mph = peak_gust_mph.max((wind_mph * 1.35).round() as i32);

        if hourly.len() < 36 {
            let sun = solar::sunrise_sunset_for_str(loc.lat, loc.lon, &date_str);
            let hr = dt_local.format("%H").to_string().parse::<u32>().unwrap_or(12);
            let is_sr = sun.as_ref().map(|s| s.sunrise_hour == hr).unwrap_or(false);
            let is_ss = sun.as_ref().map(|s| s.sunset_hour == hr).unwrap_or(false);

            let severity = if precip_mm >= 7.0 {
                "Heavy"
            } else if precip_mm >= 2.0 {
                "Moderate"
            } else if precip_mm >= 0.1 || precip_chance >= 20 {
                "Light"
            } else {
                "None"
            };

            hourly.push(HourlyForecast {
                time_iso: iso_local,
                hour_label: dt_local.format("%-I %p").to_string(),
                temp_min_f: (temp_f - 2.0).round() as i32,
                temp_max_f: (temp_f + 2.0).round() as i32,
                precip_chance_pct: quantize_5pct(precip_chance as f64),
                precip_severity: severity.to_string(),
                precip_type: if precip_chance >= 15 {
                    if temp_f <= 32.0 { "Snow".into() } else { ptype_raw.to_string() }
                } else {
                    "None".into()
                },
                humidity_min_pct: (rh - 5.0).clamp(5.0, 100.0).round() as u8,
                humidity_max_pct: (rh + 5.0).clamp(5.0, 100.0).round() as u8,
                condition: cond.to_string(),
                icon: icon.to_string(),
                uv_index: 0.0,
                wind_mph: wind_mph.round() as i32,
                is_sunrise_hour: is_sr,
                is_sunset_hour: is_ss,
                sunrise_time: if is_sr { sun.as_ref().map(|s| s.sunrise_label.clone()) } else { None },
                sunset_time: if is_ss { sun.as_ref().map(|s| s.sunset_label.clone()) } else { None },
                pressure_inhg: press_hpa.map(|hpa| ((hpa * 0.029529983) * 100.0).round() / 100.0),
                visibility_mi: None,
                freezing_fog_pct: None,
                bridge_temp_f: None,
                road_temp_f: None,
                bridge_ice_risk_pct: None,
                road_ice_risk_pct: None,
                pavement_state: None,
            });
        }

        let entry = daily_buckets
            .entry(date_str)
            .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
        entry.0.push(temp_f);
        entry.1.push(rh);
        entry.2.push(precip_chance as f64);
        entry.3.push(sym.to_string());
    }

    let mut weekly: Vec<DailyForecast> = Vec::new();
    for (idx, (date_str, (temps, rhs, pops, syms))) in daily_buckets.into_iter().take(7).enumerate() {
        let hi = temps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = temps.iter().copied().fold(f64::INFINITY, f64::min);
        let rh_min = rhs.iter().copied().fold(f64::INFINITY, f64::min).clamp(5.0, 100.0);
        let rh_max = rhs.iter().copied().fold(f64::NEG_INFINITY, f64::max).clamp(5.0, 100.0);
        let pop_max = pops.iter().copied().fold(0.0_f64, f64::max);
        let rep_sym = syms.get(syms.len() / 2).map(|s| s.as_str()).unwrap_or("partlycloudy_day");
        let (cond, icon, ptype_raw) = map_met_no_symbol(rep_sym);

        let sun = solar::sunrise_sunset_for_str(loc.lat, loc.lon, &date_str);

        let mut special_events = Vec::new();
        if lo <= 32.0 {
            special_events.push("Sub-Freezing Low".into());
        }
        if hi >= 95.0 {
            special_events.push("Excessive Heat".into());
        }

        let (dp_inhg, dp_min, dp_max, dp_trend) = match daily_press_buckets.get(&date_str) {
            Some(pv) if !pv.is_empty() => {
                let mean_hpa = pv.iter().sum::<f64>() / pv.len() as f64;
                let min_hpa = pv.iter().copied().fold(f64::INFINITY, f64::min);
                let max_hpa = pv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let to_inhg = |hpa: f64| ((hpa * 0.029529983) * 100.0).round() / 100.0;
                let tr = if pv.len() >= 3 {
                    let dp = pv[pv.len() - 1] - pv[0];
                    if dp >= 2.0 { "Rising" } else if dp <= -2.0 { "Falling" } else { "Steady" }
                } else {
                    "Steady"
                };
                (Some(to_inhg(mean_hpa)), Some(to_inhg(min_hpa)), Some(to_inhg(max_hpa)), Some(tr.to_string()))
            }
            _ => (None, None, None, None),
        };

        let met_pop = quantize_5pct(pop_max);
        let met_ptype = if pop_max >= 15.0 {
            if lo <= 32.0 && hi <= 40.0 { "Snow / Mix".into() } else { ptype_raw.to_string() }
        } else {
            "None".into()
        };
        let cond_lc = cond.to_ascii_lowercase();
        let met_intensity = if met_pop < 15 && met_ptype == "None" {
            None
        } else if cond_lc.contains("severe") {
            Some("Severe".to_string())
        } else if cond_lc.contains("heavy") || cond_lc.contains("thunder") {
            Some("Heavy".to_string())
        } else if cond_lc.contains("showers") || met_pop >= 65 {
            Some("Moderate".to_string())
        } else {
            Some("Light".to_string())
        };

        weekly.push(DailyForecast {
            date: date_str.clone(),
            day_label: format_day_label(&date_str, idx),
            high_min_f: (hi - 2.0).round() as i32,
            high_max_f: (hi + 2.0).round() as i32,
            low_min_f: (lo - 2.0).round() as i32,
            low_max_f: (lo + 2.0).round() as i32,
            condition: cond.to_string(),
            icon: icon.to_string(),
            precip_chance_pct: met_pop,
            precip_type: met_ptype,
            humidity_min_pct: rh_min.round() as u8,
            humidity_max_pct: rh_max.round() as u8,
            uv_index_max: None,
            sunrise: sun.as_ref().map(|s| s.sunrise_label.clone()),
            sunset: sun.as_ref().map(|s| s.sunset_label.clone()),
            special_events,
            confidence_pct: 74,
            pressure_inhg: dp_inhg,
            pressure_min_inhg: dp_min,
            pressure_max_inhg: dp_max,
            pressure_trend: dp_trend,
            precip_intensity: met_intensity,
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

    let uv = crate::services::extras::fetch_epa_uv_or_estimate(
        client,
        cache,
        &loc.name,
        &loc.state,
        loc.lat,
        loc.lon,
    )
    .await;
    if let Some(d0) = weekly.first_mut() {
        d0.uv_index_max = Some(uv.max_uv_today);
    }

    let today = weekly
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("MET Norway produced zero daily forecasts"))?;

    let model_t = first_temp_f.unwrap_or(55.0);
    let cur_temp = obs.and_then(|o| o.temp_f).unwrap_or(model_t);
    let cur_rh = obs
        .and_then(|o| o.humidity_pct)
        .unwrap_or_else(|| first_rh.unwrap_or(60.0).round() as u8);
    let cur_wind = obs
        .and_then(|o| o.wind_mph)
        .unwrap_or_else(|| first_wind_mph.unwrap_or(5.0));
    let cur_dir = obs
        .and_then(|o| o.wind_dir.clone())
        .unwrap_or_else(|| degrees_to_cardinal(first_wind_deg.unwrap_or(180.0)));
    let cur_dew = obs
        .and_then(|o| o.dewpoint_f)
        .unwrap_or_else(|| compute_dewpoint_f(cur_temp, cur_rh as f64))
        .min(cur_temp);
    let cur_feels = compute_feels_like_f(cur_temp, cur_rh as f64, cur_wind);
    let bias_f = obs.and_then(|o| o.temp_f).map(|ot| model_t - ot);

    let met_cur_pres_inhg = obs
        .and_then(|o| o.pressure_inhg)
        .filter(|v| (27.5..=31.5).contains(v))
        .or_else(|| first_press_hpa.map(|hpa| hpa * 0.029529983))
        .map(|v| (v * 100.0).round() / 100.0);
    let met_cur_pres_hpa = met_cur_pres_inhg.map(|v| (v * 33.8638866667 * 10.0).round() / 10.0);
    let met_cur_trend = if press_series_hpa.len() >= 4 {
        let dp = press_series_hpa[3] - press_series_hpa[0];
        Some(if dp >= 0.8 { "Rising" } else if dp <= -0.8 { "Falling" } else { "Steady" }.to_string())
    } else {
        None
    };

    let current = CurrentConditions {
        temp_f: (cur_temp * 10.0).round() / 10.0,
        feels_like_f: (cur_feels * 10.0).round() / 10.0,
        humidity_pct: cur_rh,
        dewpoint_f: (cur_dew * 10.0).round() / 10.0,
        wind_mph: (cur_wind * 10.0).round() / 10.0,
        wind_dir: cur_dir,
        condition: obs
            .and_then(|o| o.description.clone())
            .unwrap_or(first_cond),
        uv_index: uv.current_uv,
        observation_station: loc.asos_station.clone(),
        observed_at: obs.and_then(|o| o.observed_at.clone()),
        heat_risk_level: None,
        heat_risk_label: None,
        wbgt_f: None,
        wbgt_source: None,
        ehf_c2: None,
        ehf_label: None,
        heat_risk_7d: None,
        pressure_inhg: met_cur_pres_inhg,
        pressure_hpa: met_cur_pres_hpa,
        pressure_trend: met_cur_trend,
        visibility_mi: obs.and_then(|o| o.visibility_mi),
        freezing_fog_pct: obs.and_then(|o| o.freezing_fog.then_some(90)),
        freezing_fog_label: obs
            .and_then(|o| o.freezing_fog.then_some("Freezing Fog Reported".to_string())),
    };

    Ok(PointEnsembleResult {
        current,
        today,
        hourly,
        weekly,
        model_weights: vec![ModelBiasEntry {
            model: "MET Norway ECMWF (Euro) Global (Tier-3 Backup)".into(),
            current_temp_f: Some((model_t * 10.0).round() / 10.0),
            observed_temp_f: obs.and_then(|o| o.temp_f),
            bias_f,
            weight_pct: 100,
        }],
        peak_cape: 0,
        peak_gust_mph,
        peak_precip_in: 0.0,
        min_freezing_level_ft: 18_000.0,
        storm_arrival: None,
        storm_end: None,
        ensemble_member_count: 1,
        used_stale_open_meteo: false,
        road_weather: None,
        arrival_timings: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn met_no_symbol_maps_cleanly() {
        assert_eq!(map_met_no_symbol("heavyrainshowersandthunder_day").1, "storm");
        assert_eq!(map_met_no_symbol("lightrain").1, "rain");
        assert_eq!(map_met_no_symbol("clearsky_day").1, "clear");
    }

    #[test]
    fn wind_chill_and_dewpoint_match_noaa() {
        // 39.2°F with 10.36 mph wind -> official NOAA Wind Chill = 32.5°F
        let wc = compute_feels_like_f(39.2, 85.0, 10.36);
        assert!((wc - 32.5).abs() < 0.2, "got wind chill {}", wc);
        // Smooth breeze chill above 50°F (no artificial cliff at 50.1°F!)
        let fl_50 = compute_feels_like_f(50.0, 35.0, 8.1);
        let fl_51 = compute_feels_like_f(51.0, 35.0, 8.1);
        assert!(fl_51 < 49.0 && fl_51 > fl_50, "expected smooth breezy chill at 51F: 50F={}, 51F={}", fl_50, fl_51);
        // 95°F with 65% RH -> official NOAA Rothfusz Heat Index = 117.6°F
        let hi = compute_feels_like_f(95.0, 65.0, 5.0);
        assert!((hi - 117.6).abs() < 0.5, "got heat index {}", hi);
        // Dewpoint never exceeds air temp
        let dp = compute_dewpoint_f(39.2, 93.0);
        assert!(dp <= 39.2 && dp > 36.0, "got dewpoint {}", dp);
    }

    #[test]
    fn quantize_strictly_steps_by_5_up_to_90() {
        assert_eq!(quantize_5pct(0.0), 0);
        assert_eq!(quantize_5pct(2.4), 0);
        assert_eq!(quantize_5pct(2.5), 5);
        assert_eq!(quantize_5pct(13.0), 15);
        assert_eq!(quantize_5pct(47.6), 50);
        assert_eq!(quantize_5pct(98.0), 90);
    }

    #[test]
    fn precip_range_formats_cleanly() {
        let (_, _, l0) = format_precip_range(0.0);
        assert_eq!(l0, "0.00\"");
        let (lo, hi, l1) = format_precip_range(1.25);
        assert!(hi > lo);
        assert!(l1.contains('–'));
    }

    #[test]
    fn parses_ucar_gfs_ncss_csv() {
        let csv = "\
time,station,latitude[unit=\"degrees_north\"],longitude[unit=\"degrees_east\"],Convective_available_potential_energy_surface[unit=\"J/kg\"],Geopotential_height_zeroDegC_isotherm[unit=\"gpm\"],Wind_speed_gust_surface[unit=\"m/s\"]
2026-12-15T00:00:00Z,GridPoint,35.000,-92.000,0.0,508.32,9.40
2026-12-15T21:00:00Z,GridPoint,35.000,-92.000,420.0,1000.0,14.0";
        let a = parse_ucar_gfs_csv(csv, 35.0, -92.0).expect("parses CSV");
        assert!((a.peak_cape - 420.0).abs() < 0.1);
        assert!((a.peak_gust_mph - 31.32).abs() < 0.2);
        assert!(a.avg_frz_ft > 2400.0 && a.avg_frz_ft < 2550.0);
    }

    #[test]
    fn parses_ucar_rap_srh_csv() {
        let csv = "\
time,alt[unit=\"m\"],station,latitude[unit=\"degrees_north\"],longitude[unit=\"degrees_east\"],Storm_relative_helicity_height_above_ground_layer[unit=\"J/kg\"]
2026-12-15T00:00:00Z,500.0,Pt,35.0,-92.0,245.5
2026-12-15T00:00:00Z,1500.0,Pt,35.0,-92.0,380.2
2026-12-15T01:00:00Z,500.0,Pt,35.0,-92.0,-40.0";
        let (s1, s3) = parse_ucar_rap_srh_csv(csv).expect("parses RAP SRH");
        assert_eq!(s1, 246);
        assert_eq!(s3, 380);
    }

    #[test]
    fn dry_freeze_morning_plus_warm_afternoon_rain_is_not_freezing_rain() {
        // 30°F dry morning + 55°F warm afternoon rain (WMO 61, 0.25") MUST stay "Rain", NEVER "Freezing Rain"!
        assert_eq!(classify_precip_type(61, 30, 55, 0.0, 0.25), "Rain");
        // All-day sub-freezing rain (29°F..33°F) still flags Freezing Rain!
        assert_eq!(classify_precip_type(61, 29, 33, 0.0, 0.25), "Freezing Rain");
        // Dynamic thermal SLR decreases for wet 33°F snow and increases for 14°F Arctic fluff
        assert!((dynamic_thermal_slr(33.0) - 6.0).abs() < 0.05);
        assert!((dynamic_thermal_slr(28.0) - 10.0).abs() < 0.05);
        assert!(dynamic_thermal_slr(12.0) >= 14.5);
        // Smooth diurnal block interpolation wraps continuously around midnight
        let blocks = [1.0, 3.0, -1.0, -3.0];
        assert!((smooth_diurnal_block_bias(&blocks, 3.0) - 1.0).abs() < 0.01);
        assert!((smooth_diurnal_block_bias(&blocks, 6.0) - 2.0).abs() < 0.01);
        assert!((smooth_diurnal_block_bias(&blocks, 0.0) - (-1.0)).abs() < 0.01);

        // ML-MOS winter classifier runs BEFORE raw WMO snow shortcut so 37°F rain with pf=0.10 isn't labeled Snow!
        assert_eq!(classify_precip_type_ml(73, 37, 39, 0.0, 0.15, Some(0.10), Some(0.02)), "Rain");
        // March 3, 2026 SPC 5-level tornado CIG escalation rules
        assert_eq!(severe_risk_level_5(15, 0, true), 3);
        assert_eq!(severe_risk_level_5(15, 1, true), 3);
        assert_eq!(severe_risk_level_5(15, 2, true), 4);
        assert_eq!(severe_risk_level_5(30, 1, true), 4);
        assert_eq!(severe_risk_level_5(30, 2, true), 5);
        assert_eq!(severe_risk_level_5(45, 0, true), 5);
    }

    #[test]
    fn om_det_cache_key_snaps_to_shared_quarter_degree_grid() {
        // Ensures ensemble.rs and main.rs live FRZ extractor share the exact same prefix & 0.25° rounding!
        let k_beebe = om_det_cache_key(35.072, -91.891);
        assert!(k_beebe.starts_with(OM_DET_CACHE_PREFIX));
        assert_eq!(k_beebe, "om_det:v6:35.00:-92.00");
        let k_lr = om_det_cache_key(34.7465, -92.2896);
        assert_eq!(k_lr, "om_det:v6:34.75:-92.25");
    }

    #[test]
    fn severe_summary_headline_matches_intensity_scale() {
        assert_eq!(severe_summary_headline(0), "No Significant Severe Weather Expected");
        assert!(severe_summary_headline(1).contains("Marginal") && severe_summary_headline(1).contains("1/5"));
        assert!(severe_summary_headline(2).contains("Slight") && severe_summary_headline(2).contains("2/5"));
        assert!(severe_summary_headline(3).contains("Enhanced") && severe_summary_headline(3).contains("3/5"));
        assert!(severe_summary_headline(4).contains("Moderate") && severe_summary_headline(4).contains("4/5"));
        assert!(severe_summary_headline(5).contains("High") && severe_summary_headline(5).contains("5/5"));
    }

    #[test]
    fn freezing_fog_engine_enforces_strict_physics_and_anti_false_alarm_guards() {
        // 1. Warm dense fog (42°F, 0.25 mi vis) MUST return 0% freezing fog while preserving low visibility!
        let (warm_pct, warm_vis) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 42.0,
            dewpoint_f: 42.0,
            wind_mph: 1.5,
            cloud_pct: 100.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 45,
            hrrr_vis_mi: Some(0.25),
            nbm_vis_mi: Some(0.50),
            nbm_vis_lt1_pct: Some(85.0),
            cold_drainage_index: -0.60,
            goes_fog_active: true,
            live_fzfg_obs: false,
            live_vis_mi: None,
            live_has_precip_or_obstruction: false,
            is_overnight_or_morning: true,
        });
        assert_eq!(warm_pct, 0, "Warm fog at 42°F must NEVER trigger freezing fog");
        assert!(warm_vis.unwrap() < 0.6, "Visibility should still reflect dense warm fog");

        // 2. Blizzard / heavy snow (28°F, 0.25 mi vis, Snow, 0.15 in/hr) MUST return 0% freezing fog!
        let (blizz_pct, blizz_vis) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 28.0,
            dewpoint_f: 27.5,
            wind_mph: 18.0,
            cloud_pct: 100.0,
            precip_in: 0.15,
            precip_type: "Snow",
            wmo_code: 75,
            hrrr_vis_mi: Some(0.25),
            nbm_vis_mi: Some(0.40),
            nbm_vis_lt1_pct: Some(90.0),
            cold_drainage_index: -0.35,
            goes_fog_active: false,
            live_fzfg_obs: false,
            live_vis_mi: None,
            live_has_precip_or_obstruction: true,
            is_overnight_or_morning: true,
        });
        assert_eq!(blizz_pct, 0, "Blizzard / active snow must NEVER be mislabeled as freezing fog");
        assert!(blizz_vis.unwrap() < 0.5);

        // 3. Dry Arctic night (20°F, Td=8°F, clear 10 mi vis) MUST return 0% freezing fog!
        let (dry_pct, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 20.0,
            dewpoint_f: 8.0,
            wind_mph: 3.0,
            cloud_pct: 5.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 0,
            hrrr_vis_mi: Some(10.0),
            nbm_vis_mi: Some(10.0),
            nbm_vis_lt1_pct: Some(0.0),
            cold_drainage_index: -0.50,
            goes_fog_active: false,
            live_fzfg_obs: false,
            live_vis_mi: None,
            live_has_precip_or_obstruction: false,
            is_overnight_or_morning: true,
        });
        assert_eq!(dry_pct, 0, "Dry Arctic night must NEVER trigger freezing fog");

        // 3b. Regression Pass 1 #1: Clear sub-freezing night beyond HRRR horizon (hrrr=None, nbm=10 mi, lt1=0%) MUST stay < 10%!
        let (clear_nbm_only, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 29.0,
            dewpoint_f: 27.5,
            wind_mph: 3.0,
            cloud_pct: 10.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 0,
            hrrr_vis_mi: None,
            nbm_vis_mi: Some(10.0),
            nbm_vis_lt1_pct: Some(0.0),
            cold_drainage_index: -0.35,
            goes_fog_active: false,
            live_fzfg_obs: false,
            live_vis_mi: None,
            live_has_precip_or_obstruction: false,
            is_overnight_or_morning: true,
        });
        assert!(clear_nbm_only < 10, "Clear NBM-only night must NOT false-alarm, got {}%", clear_nbm_only);

        // 3c. Regression Pass 1 #2: Elevated winter OVC015 stratus deck (GOES fog=true, 10 mi vis, 10°F spread, 18 mph wind) MUST be 0%!
        let (elev_stratus, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 28.0,
            dewpoint_f: 18.0,
            wind_mph: 18.0,
            cloud_pct: 100.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 3,
            hrrr_vis_mi: Some(10.0),
            nbm_vis_mi: Some(10.0),
            nbm_vis_lt1_pct: Some(0.0),
            cold_drainage_index: -0.20,
            goes_fog_active: true,
            live_fzfg_obs: false,
            live_vis_mi: Some(10.0),
            live_has_precip_or_obstruction: false,
            is_overnight_or_morning: true,
        });
        assert_eq!(elev_stratus, 0, "Elevated winter stratus with 10 mi vis must NEVER trigger freezing fog");

        // 3d. Regression Pass 1 #4: Unmodeled snow/smoke METAR visibility drop (live_has_precip_or_obstruction=true) MUST NOT fire 85% FZFG!
        let (snow_obs_pct, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 29.0,
            dewpoint_f: 28.0,
            wind_mph: 5.0,
            cloud_pct: 100.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 3,
            hrrr_vis_mi: Some(10.0),
            nbm_vis_mi: Some(10.0),
            nbm_vis_lt1_pct: Some(0.0),
            cold_drainage_index: 0.0,
            goes_fog_active: false,
            live_fzfg_obs: false,
            live_vis_mi: Some(0.50),
            live_has_precip_or_obstruction: true,
            is_overnight_or_morning: true,
        });
        assert!(snow_obs_pct < 15, "METAR snow/smoke vis drop must NOT trigger freezing fog, got {}%", snow_obs_pct);

        // 4. Textbook Dense Freezing Fog (29°F/28.8°F, 2 mph, river valley, HRRR 0.25 mi, NBM 75% <1mi) -> >= 65%
        let (dense_pct, dense_vis) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 29.0,
            dewpoint_f: 28.8,
            wind_mph: 2.0,
            cloud_pct: 100.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 48,
            hrrr_vis_mi: Some(0.25),
            nbm_vis_mi: Some(0.50),
            nbm_vis_lt1_pct: Some(75.0),
            cold_drainage_index: -0.50,
            goes_fog_active: false,
            live_fzfg_obs: false,
            live_vis_mi: None,
            live_has_precip_or_obstruction: false,
            is_overnight_or_morning: true,
        });
        assert!(dense_pct >= 65, "Expected Dense Freezing Fog (>=65%), got {}%", dense_pct);
        assert!(dense_vis.unwrap() <= 0.5);

        // 5. Localized HRRR river-valley signal (Little Rock Dec 31: 30.1/29.8°F, 2 mph, HRRR 0.12 mi, NBM 10 mi / 3%)
        let (local_pct, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 30.1,
            dewpoint_f: 29.8,
            wind_mph: 2.1,
            cloud_pct: 100.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 0,
            hrrr_vis_mi: Some(0.12),
            nbm_vis_mi: Some(10.0),
            nbm_vis_lt1_pct: Some(3.0),
            cold_drainage_index: -0.35,
            goes_fog_active: false,
            live_fzfg_obs: false,
            live_vis_mi: None,
            live_has_precip_or_obstruction: false,
            is_overnight_or_morning: true,
        });
        assert!((30..=58).contains(&local_pct), "Expected moderate local valley signal 30–58%, got {}%", local_pct);

        // 6. Live METAR FZFG confirmation overrides to >= 90%
        let (live_pct, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 31.0,
            dewpoint_f: 30.5,
            wind_mph: 2.0,
            cloud_pct: 100.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 48,
            hrrr_vis_mi: Some(4.0),
            nbm_vis_mi: Some(6.0),
            nbm_vis_lt1_pct: Some(10.0),
            cold_drainage_index: 0.0,
            goes_fog_active: false,
            live_fzfg_obs: true,
            live_vis_mi: Some(0.25),
            live_has_precip_or_obstruction: false,
            is_overnight_or_morning: true,
        });
        assert!(live_pct >= 90, "Live METAR FZFG must floor >= 90%, got {}%", live_pct);

        // 3c-bis. Regression Pass 3 #1: Rural town (no live METAR) under elevated winter OVC015 stratus
        // (GOES fog=true, 30/27°F, 6 mph, HRRR=10 mi, NBM=10 mi, 0% <1mi) MUST NOT false-alarm 45%!
        let (rural_stratus, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 30.0,
            dewpoint_f: 27.0,
            wind_mph: 6.0,
            cloud_pct: 100.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 3,
            hrrr_vis_mi: Some(10.0),
            nbm_vis_mi: Some(10.0),
            nbm_vis_lt1_pct: Some(0.0),
            cold_drainage_index: -0.20,
            goes_fog_active: true,
            live_fzfg_obs: false,
            live_vis_mi: None,
            live_has_precip_or_obstruction: false,
            is_overnight_or_morning: true,
        });
        assert!(rural_stratus < 15, "Rural elevated stratus with 10 mi HRRR+NBM vis must stay <15%, got {}%", rural_stratus);

        // 3e. Live-data Regression: Stale Open-Meteo WMO 45 MUST NOT override BOTH clear direct S3 HRRR 3 km (8.2 mi) & NBM v5.1 2.5 km (10.07 mi, 1% <1mi)!
        let (batesville_clear, _) = compute_hourly_freezing_fog_risk(&FreezingFogInputs {
            temp_f: 29.4,
            dewpoint_f: 27.9,
            wind_mph: 5.9,
            cloud_pct: 20.0,
            precip_in: 0.0,
            precip_type: "None",
            wmo_code: 45,
            hrrr_vis_mi: Some(8.2),
            nbm_vis_mi: Some(10.07),
            nbm_vis_lt1_pct: Some(1.0),
            cold_drainage_index: -0.45,
            goes_fog_active: false,
            live_fzfg_obs: false,
            live_vis_mi: None,
            live_has_precip_or_obstruction: false,
            is_overnight_or_morning: true,
        });
        assert!(batesville_clear < 10, "Stale Open-Meteo WMO 45 must NOT override clear HRRR+NBM VIS:surface, got {}%", batesville_clear);

        // 7. Regression Pass 1 #6 + Pass 3 #4: Contiguous episode window formatting (earliest tie-break + cross-midnight)
        let tied_mornings = vec![
            ("2026-12-31T05:00".to_string(), 65),
            ("2026-12-31T07:00".to_string(), 60),
            ("2027-01-01T05:00".to_string(), 65),
            ("2027-01-01T07:00".to_string(), 60),
        ];
        assert_eq!(
            format_fzfg_window(&tied_mornings, "2026-12-30T22:00", false).as_deref(),
            Some("5 AM–7 AM Thu")
        );
        let two_mornings = vec![
            ("2026-12-31T06:00".to_string(), 35),
            ("2026-12-31T08:00".to_string(), 45),
            ("2027-01-01T05:00".to_string(), 65),
            ("2027-01-01T07:00".to_string(), 60),
        ];
        assert_eq!(
            format_fzfg_window(&two_mornings, "2026-12-30T22:00", false).as_deref(),
            Some("5 AM–7 AM Fri")
        );
        let cross_midnight = vec![
            ("2026-12-30T23:00".to_string(), 40),
            ("2026-12-31T01:00".to_string(), 55),
            ("2026-12-31T03:00".to_string(), 50),
        ];
        assert_eq!(
            format_fzfg_window(&cross_midnight, "2026-12-30T20:00", false).as_deref(),
            Some("11 PM Wed–3 AM Thu")
        );

        // 8. WMO 48 / 45 temperature split
        assert_eq!(wmo_code_to_label_icon(48, 30, 0.0).0, "Freezing Fog");
        assert_eq!(wmo_code_to_label_icon(45, 31, 0.0).0, "Freezing Fog");
        assert_eq!(wmo_code_to_label_icon(45, 42, 0.0).0, "Foggy");
    }

    #[test]
    fn cdf_mixture_pooling_preserves_between_center_spread_and_detects_bimodal_fronts() {
        // 1. Identical sub-ensembles reproduce exact quartiles with bimodal_split = false
        let (q25_s, q50_s, q75_s, bi_s, _) = solve_cdf_mixture_quartiles_and_bimodality(&[
            (36.0, 40.0, 44.0, 182.0),
            (36.0, 40.0, 44.0, 40.0),
            (36.0, 40.0, 44.0, 21.0),
        ]);
        assert!((q25_s - 36.0).abs() < 0.05 && (q50_s - 40.0).abs() < 0.05 && (q75_s - 44.0).abs() < 0.05);
        assert!(!bi_s);

        // 2. Divergent Arctic frontal timing across centers (182m @ 38°F vs 40m ICON-EPS @ 24°F, IQR=4°F each):
        // Linear quantile averaging ("vincentization") would falsely report IQR = 4.0°F;
        // Exact CDF mixture pooling must widen IQR > 5.5°F and flag Ashman's D > 2.0 bimodal split!
        let (q25_b, q50_b, q75_b, bi_b, del_b) = solve_cdf_mixture_quartiles_and_bimodality(&[
            (36.0, 38.0, 40.0, 182.0),
            (22.0, 24.0, 26.0, 40.0),
        ]);
        assert!(q75_b - q25_b > 5.2, "CDF mixture must preserve between-center variance, got IQR={}", q75_b - q25_b);
        assert!(q50_b > 30.0 && q50_b < 38.5);
        assert!(bi_b && del_b.unwrap_or(0.0) >= 13.9);
    }

    #[test]
    fn extremized_pop_and_corp_pav_preserve_symmetry_and_monotonicity() {
        let cal = crate::cache::AdaptiveCalibration::default();
        // Crisp dry consensus stays crisp (< 6%), crisp wet consensus stays crisp (> 88%), 50/50 split stays 50%
        let p_dry = pool_extremized_daily_pop_pct(&[(5.0, 1.85), (6.0, 1.60)], 5.5, Some(4.0), Some(5.0), Some(5.0), 1, &cal);
        let p_wet = pool_extremized_daily_pop_pct(&[(88.0, 1.85), (90.0, 1.60)], 89.0, Some(86.0), Some(88.0), Some(90.0), 1, &cal);
        let p_mid = pool_extremized_daily_pop_pct(&[(80.0, 1.0), (20.0, 1.0)], 50.0, None, None, None, 1, &cal);
        assert!(p_dry < 6.0, "expected crisp dry PoP < 6%, got {}", p_dry);
        assert!(p_wet > 88.0, "expected crisp wet PoP > 88%, got {}", p_wet);
        assert!((p_mid - 50.0).abs() < 0.25, "50/50 log-odds split must stay 50%, got {}", p_mid);

        // CORP PAV isotonic calibrator produces strictly non-decreasing knots in [0, 1]
        let mut synth_pairs = Vec::new();
        for i in 0..60 {
            let p = (i as f64) / 59.0;
            let y = if p >= 0.42 { 1.0 } else { 0.0 };
            synth_pairs.push((p, y));
        }
        let knots = crate::cache::fit_corp_pav_knots_21(&synth_pairs).expect("should fit 21 PAV knots");
        for w in knots.windows(2) {
            assert!(w[1] >= w[0] - 1e-12 && (0.0..=1.0).contains(&w[1]));
        }
    }
}
