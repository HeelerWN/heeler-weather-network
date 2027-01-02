use crate::cache::CacheStore;
use crate::services::rate_limit;
use chrono::{Duration as ChronoDuration, Timelike, Utc};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Observed upper-air weather balloon sounding diagnostics (00Z / 12Z RAOB via Iowa Mesonet).
/// Provides real measured atmospheric profiles (KLZK Little Rock, KSGF Springfield, KSHV Shreveport)
/// to catch model errors in freezing-rain warm noses, EML caps, mid-level lapse rates, and 0-6 km shear.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaobSounding {
    pub station_id: String,
    pub station_name: String,
    pub valid_utc: String,
    pub levels_count: usize,
    pub surface_temp_f: Option<f64>,
    pub t925_c: Option<f64>,
    pub t850_c: Option<f64>,
    pub t700_c: Option<f64>,
    pub t500_c: Option<f64>,
    pub warm_nose_max_c: Option<f64>,
    pub lapse_rate_700_500_c_km: Option<f64>,
    pub freezing_level_agl_ft: Option<i32>,
    /// Linearly interpolated -10°C Wet-Bulb Hail-Growth / Glaciation Isotherm AGL (ft)
    /// for 3D WSR-88D `$Z_{DR}$` column updraft penetration (`Snyder et al. 2015; Kuster et al. 2019`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wet_bulb_minus10_agl_ft: Option<i32>,
    pub shear_0_1km_kt: Option<f64>,
    #[serde(default)]
    pub shear_0_3km_kt: Option<f64>,
    pub shear_0_6km_kt: Option<f64>,
    /// Observed 0–500 m AGL Storm-Relative Helicity (m²/s², Coffer et al. 2019 #1 tornado discriminator)
    #[serde(default)]
    pub srh_0_500m: Option<i32>,
    #[serde(default)]
    pub srh_0_1km: Option<i32>,
    pub pwat_in: Option<f64>,
    pub surface_inversion_c: Option<f64>,
    #[serde(default)]
    pub bourgouin_pa_jkg: Option<f64>,
    #[serde(default)]
    pub bourgouin_na_jkg: Option<f64>,
    #[serde(default)]
    pub ice_nucleation_present: Option<bool>,
    #[serde(default)]
    pub winter_ptype_diag: Option<String>,
    pub summary: String,
}

#[derive(Debug, Clone)]
struct RaobLevel {
    pres: f64,
    hght: f64,
    tmpc: Option<f64>,
    dwpc: Option<f64>,
    drct: Option<f64>,
    sknt: Option<f64>,
}

fn wind_uv(drct_deg: f64, sknt: f64) -> (f64, f64) {
    let rad = drct_deg.to_radians();
    (-sknt * rad.sin(), -sknt * rad.cos())
}

fn vapor_pressure_hpa(td_c: f64) -> f64 {
    let clamped = td_c.clamp(-100.0, 50.0);
    6.112 * ((17.67 * clamped) / (clamped + 243.5)).exp()
}

fn mixing_ratio(pres_hpa: f64, td_c: f64) -> f64 {
    let e = vapor_pressure_hpa(td_c);
    (0.622 * e) / (pres_hpa - e).max(1.0)
}

/// Exact pressure-aware iterative psychrometric wet-bulb temperature `Tw(T, Td, P)` (°C).
/// Solves `cp * (T - Tw) = Lv * (ws(Tw, P) - w(Td, P))` via bisection in `[Td, T]` so 850/700 hPa
/// aloft levels avoid the +0.5–1.5°C sea-level Stull warm bias (Birk et al. 2021, WAF).
pub fn wet_bulb_pressure_c(t_c: f64, td_c: f64, pres_hpa: f64) -> f64 {
    let td = td_c.min(t_c);
    if (t_c - td) < 0.05 {
        return td;
    }
    let p = pres_hpa.clamp(100.0, 1080.0);
    let w_obs = mixing_ratio(p, td);
    let mut lo = td;
    let mut hi = t_c;
    // cp / Lv ≈ 1004.67 / 2.501e6 = 0.000401707 K^-1
    const CP_OVER_LV: f64 = 1004.67 / 2_501_000.0;
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        let lhs = CP_OVER_LV * (t_c - mid);
        let rhs = mixing_ratio(p, mid) - w_obs;
        if rhs > lhs {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Parses an IEM `/json/raob.py?station=...&ts=...` response into observed upper-air diagnostics.
pub fn parse_iem_raob_json(val: &Value, station_id: &str) -> Option<RaobSounding> {
    let prof = val.get("profiles")?.as_array()?.first()?;
    let valid_utc = prof
        .get("valid")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let raw_levels = prof.get("profile")?.as_array()?;
    let mut levels: Vec<RaobLevel> = Vec::with_capacity(raw_levels.len());
    for lv in raw_levels {
        let Some(pres) = lv.get("pres").and_then(|v| v.as_f64()).filter(|p| p.is_finite() && (50.0..=1100.0).contains(p)) else {
            continue;
        };
        let Some(hght) = lv.get("hght").and_then(|v| v.as_f64()).filter(|h| h.is_finite()) else {
            continue;
        };
        levels.push(RaobLevel {
            pres,
            hght,
            tmpc: lv.get("tmpc").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && (-110.0..=60.0).contains(v)),
            dwpc: lv.get("dwpc").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && (-110.0..=50.0).contains(v)),
            drct: lv.get("drct").and_then(|v| v.as_f64()).filter(|v| v.is_finite()),
            sknt: lv.get("sknt").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v >= 0.0),
        });
    }
    if levels.len() < 15 {
        return None;
    }
    // Sort by descending pressure (surface -> aloft) so surface ref, freezing level & PWAT integral are exact
    levels.sort_by(|a, b| {
        b.pres
            .partial_cmp(&a.pres)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.hght.partial_cmp(&b.hght).unwrap_or(std::cmp::Ordering::Equal))
    });

    // Surface reference: first level with a valid temperature
    let sfc = levels.iter().find(|l| l.tmpc.is_some())?;
    let sfc_hght = sfc.hght;
    let sfc_tmpc = sfc.tmpc?;
    let surface_temp_f = Some(((sfc_tmpc * 9.0 / 5.0 + 32.0) * 10.0).round() / 10.0);

    let temp_at_pres = |target_p: f64| -> Option<(f64, f64)> {
        levels
            .iter()
            .filter(|l| l.tmpc.is_some() && (l.pres - target_p).abs() <= 15.0)
            .min_by(|a, b| {
                (a.pres - target_p)
                    .abs()
                    .partial_cmp(&(b.pres - target_p).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .and_then(|l| l.tmpc.map(|t| (t, l.hght)))
    };

    let t925_c = temp_at_pres(925.0).map(|(t, _)| (t * 10.0).round() / 10.0);
    let t850_c = temp_at_pres(850.0).map(|(t, _)| (t * 10.0).round() / 10.0);
    let t700 = temp_at_pres(700.0);
    let t500 = temp_at_pres(500.0);
    let t700_c = t700.map(|(t, _)| (t * 10.0).round() / 10.0);
    let t500_c = t500.map(|(t, _)| (t * 10.0).round() / 10.0);

    // Mid-level 700-500mb lapse rate (°C/km)
    let lapse_rate_700_500_c_km = match (t700, t500) {
        (Some((t7, h7)), Some((t5, h5))) if h5 > h7 + 500.0 => {
            let lr = (t7 - t5) / ((h5 - h7) / 1000.0);
            Some((lr * 10.0).round() / 10.0)
        }
        _ => None,
    };

    // Exact pressure-aware wet-bulb `Tw(T, Td, P)` (°C) across every sounding level (Birk et al. 2021, WAF)
    let level_tw_c = |l: &RaobLevel| -> Option<f64> {
        let t_c = l.tmpc?;
        Some(match l.dwpc {
            Some(td_c) => wet_bulb_pressure_c(t_c, td_c, l.pres),
            None => t_c,
        })
    };

    // Warm nose detection between surface-relative ceiling (sfc - 15 hPa, capped <= 960mb) and 680mb
    let wn_sfc_p = levels
        .iter()
        .find(|l| l.hght >= sfc_hght && l.pres >= 400.0)
        .map(|l| l.pres)
        .unwrap_or(1000.0);
    let wn_p_hi = (wn_sfc_p - 15.0).min(960.0);
    let warm_nose_max_c = levels
        .iter()
        .filter(|l| l.pres <= wn_p_hi && l.pres >= 680.0)
        .filter_map(|l| l.tmpc)
        .fold(None::<f64>, |acc, t| {
            Some(acc.map(|p| p.max(t)).unwrap_or(t))
        })
        .map(|v| (v * 10.0).round() / 10.0);
    let warm_nose_max_tw_c = levels
        .iter()
        .filter(|l| l.pres <= wn_p_hi && l.pres >= 680.0)
        .filter_map(|l| level_tw_c(l))
        .fold(None::<f64>, |acc, tw| {
            Some(acc.map(|p| p.max(tw)).unwrap_or(tw))
        });

    // Revised Wet-Bulb Bourgouin Positive Area (PA, elevated melting energy Tw > 0°C)
    // and Negative Area (NA, sub-freezing refreezing energy Tw < 0°C below warm nose) in J/kg
    // plus Birk et al. (2021) -10°C dendritic ice-nucleation check (detects freezing drizzle!).
    let tw_prof: Vec<(f64, f64, f64, Option<f64>)> = levels
        .iter()
        .filter(|l| l.hght >= sfc_hght && l.pres >= 400.0)
        .filter_map(|l| {
            let t = l.tmpc?;
            let tw = level_tw_c(l)?;
            let rh = l.dwpc.map(|td| {
                (100.0 * ((17.625 * td) / (243.04 + td) - (17.625 * t) / (243.04 + t)).exp())
                    .clamp(1.0, 100.0)
            });
            Some((l.pres, t, tw, rh))
        })
        .collect();
    let mut pa_jkg = 0.0_f64;
    let mut na_jkg = 0.0_f64;
    let mut found_warm_top = false;
    let mut min_sat_temp_c = 10.0_f64;
    let mut low_moist = false;
    const RD: f64 = 287.05;
    for &(p, t, _tw, rh_opt) in &tw_prof {
        if let Some(rh) = rh_opt {
            if rh >= 75.0 && t < min_sat_temp_c {
                min_sat_temp_c = t;
            }
            if p >= 700.0 && rh >= 85.0 {
                low_moist = true;
            }
        }
    }
    // Birk et al. (2021 WAF) / Baumgardt ice-nucleation ProbIce(T_min_sat):
    // Supercooled stratus clouds down to -8°C remain predominantly liquid (~16% ice), rising steeply
    // through -10°C (~50%) to 100% ice by -14°C — preserving classic -6..-9°C Arkansas freezing drizzle!
    let prob_ice = if min_sat_temp_c <= -14.0 {
        1.0
    } else if min_sat_temp_c >= -4.0 {
        0.0
    } else {
        let x = (-4.0 - min_sat_temp_c) / 10.0;
        // Convex power curve: x(-6°C)=0.2 -> 0.03, x(-8°C)=0.4 -> 0.16, x(-10.5°C)=0.65 -> 0.42, x(-11°C)=0.7 -> 0.49
        x.powf(2.0).clamp(0.0, 1.0)
    };
    let ice_nuc = prob_ice >= 0.50;
    // Integrate Birk et al. (2021) Positive Area (PA) and Negative Area (NA) top-down (500 hPa -> surface)
    // with exact linear ln(p) zero-crossing interpolation at Tw = 0°C so:
    //  1. Shallow 850 hPa (+2°C) warm noses bracketed by sub-freezing 925/700 hPa levels are never averaged out to 0!
    //  2. NA integrates ONLY the sub-freezing refreezing layer physically BENEATH an elevated warm nose
    //     (preventing pure -15°C snow soundings without a warm nose from reporting bogus ~2,000 J/kg NA!).
    let sfc_p_hpa = tw_prof.first().map(|x| x.0).unwrap_or(1000.0);
    let sfc_tw_c = tw_prof.first().map(|x| x.2).unwrap_or(sfc_tmpc);
    for w in tw_prof.windows(2).rev() {
        let (p_low, _, tw_low, _) = w[0];
        let (p_high, _, tw_high, _) = w[1];
        if p_low <= p_high || p_high < 500.0 {
            continue;
        }
        let dlnp = (p_low / p_high).ln();
        // Process top-down: high-altitude end `p_high` first, then lower-altitude end `p_low`.
        if (tw_high > 0.0 && tw_low < 0.0) || (tw_high < 0.0 && tw_low > 0.0) {
            let frac_high = tw_high.abs() / (tw_high.abs() + tw_low.abs()).max(1e-6);
            let p_cross = (p_high.ln() + frac_high * dlnp).exp();
            let dlnp_upper = dlnp * frac_high;
            let dlnp_lower = dlnp * (1.0 - frac_high);
            let tw_upper_mean = 0.5 * tw_high;
            let tw_lower_mean = 0.5 * tw_low;
            let p_upper_mid = 0.5 * (p_high + p_cross);
            let p_lower_mid = 0.5 * (p_cross + p_low);

            if tw_upper_mean > 0.0 && p_upper_mid <= sfc_p_hpa - 12.0 {
                pa_jkg += RD * tw_upper_mean * dlnp_upper;
                if pa_jkg >= 1.0 {
                    found_warm_top = true;
                }
            } else if tw_upper_mean < 0.0 && found_warm_top {
                na_jkg += RD * (-tw_upper_mean) * dlnp_upper;
            }

            if tw_lower_mean > 0.0 && p_lower_mid <= sfc_p_hpa - 12.0 {
                pa_jkg += RD * tw_lower_mean * dlnp_lower;
                if pa_jkg >= 1.0 {
                    found_warm_top = true;
                }
            } else if tw_lower_mean < 0.0 && found_warm_top {
                na_jkg += RD * (-tw_lower_mean) * dlnp_lower;
            }
        } else {
            let tw_avg = 0.5 * (tw_low + tw_high);
            let p_mid = 0.5 * (p_low + p_high);
            if tw_avg > 0.0 && p_mid <= sfc_p_hpa - 12.0 {
                pa_jkg += RD * tw_avg * dlnp;
                if pa_jkg >= 1.0 {
                    found_warm_top = true;
                }
            } else if tw_avg < 0.0 && found_warm_top {
                na_jkg += RD * (-tw_avg) * dlnp;
            }
        }
    }
    let pa_rounded = (pa_jkg * 10.0).round() / 10.0;
    let na_rounded = (na_jkg * 10.0).round() / 10.0;
    // Birk et al. (2021 WAF) exact logarithmic wet-bulb refreezing probability:
    //   ProbPL(%) = clamp(2.3 * RE_Tw - 42.0 * ln(ME_Tw + 1.0) + 3.0, 0..=100) * prob_ice
    // Replaces linear Bourgouin (46 + 0.66*PA), accurately separating sleet (>=70%), wintry mix (20-70%),
    // and freezing rain (<20%) across the full Mid-South warm-nose spectrum!
    // Apply `prob_ice` consistently across all elevated warm noses (`pa_jkg >= 2.0`), preventing the
    // PA = 9.9 vs 10.1 J/kg discontinuity where zero-ice stratus previously flipped from Sleet to Freezing Rain!
    let winter_ptype_diag = if sfc_tw_c <= 1.2 {
        if pa_jkg >= 2.0 && sfc_tw_c <= 0.5 {
            let prob_pl = (2.3 * na_jkg - 42.0 * (pa_jkg + 1.0).ln() + 3.0).clamp(0.0, 100.0)
                * prob_ice.max(0.25);
            if prob_ice < 0.35 && prob_pl < 25.0 {
                Some("Freezing Rain".to_string())
            } else if prob_pl >= 70.0 {
                Some("Sleet".to_string())
            } else if prob_pl >= 20.0 {
                Some("Wintry Mix".to_string())
            } else {
                Some("Freezing Rain".to_string())
            }
        } else if prob_ice < 0.35 && low_moist && sfc_tw_c <= 0.0 {
            Some("Freezing Drizzle".to_string())
        } else if sfc_tw_c <= 0.8 {
            Some("Snow".to_string())
        } else {
            None
        }
    } else {
        None
    };

    // Lowest 1000m AGL inversion / cap strength
    let max_low_t = levels
        .iter()
        .filter(|l| l.hght >= sfc_hght && l.hght <= sfc_hght + 1200.0)
        .filter_map(|l| l.tmpc)
        .fold(sfc_tmpc, f64::max);
    let surface_inversion_c = if max_low_t > sfc_tmpc + 0.5 {
        Some(((max_low_t - sfc_tmpc) * 10.0).round() / 10.0)
    } else {
        Some(0.0)
    };

    // Linearly interpolated 0°C & -10°C Wet-Bulb levels AGL (ft) — handles evaporative cooling & elevated warm noses!
    let (freezing_level_agl_ft, wet_bulb_minus10_agl_ft) = {
        let valid_tw: Vec<(f64, f64)> = levels
            .iter()
            .filter(|l| l.hght >= sfc_hght)
            .filter_map(|l| level_tw_c(l).map(|tw| (l.hght - sfc_hght, tw)))
            .collect();
        let mut crossed_ft: Option<i32> = None;
        let mut crossed_m10_ft: Option<i32> = None;
        for pair in valid_tw.windows(2) {
            let (h0, t0) = pair[0];
            let (h1, t1) = pair[1];
            if t0 > 0.0 && t1 <= 0.0 && h1 > h0 {
                let frac = t0 / (t0 - t1);
                let h_zero = h0 + frac * (h1 - h0);
                crossed_ft = Some((h_zero * 3.28084).round().max(0.0) as i32);
            }
            if t0 > -10.0 && t1 <= -10.0 && h1 > h0 {
                let frac = (t0 - (-10.0)) / (t0 - t1);
                let h_m10 = h0 + frac * (h1 - h0);
                crossed_m10_ft = Some((h_m10 * 3.28084).round().max(0.0) as i32);
            }
        }
        let z0 = if crossed_ft.is_some() {
            crossed_ft
        } else if sfc_tw_c <= 0.0 {
            Some(0)
        } else {
            None
        };
        let zm10 = if crossed_m10_ft.is_some() {
            crossed_m10_ft
        } else if sfc_tw_c <= -10.0 {
            Some(0)
        } else {
            None
        };
        (z0, zm10)
    };

    // Observed vector wind shear: 0-1 km and 0-6 km AGL (kt)
    let wind_near_agl = |target_agl_m: f64, tol_m: f64| -> Option<(f64, f64)> {
        levels
            .iter()
            .filter(|l| l.drct.is_some() && l.sknt.is_some())
            .filter(|l| ((l.hght - sfc_hght) - target_agl_m).abs() <= tol_m)
            .min_by(|a, b| {
                ((a.hght - sfc_hght) - target_agl_m)
                    .abs()
                    .partial_cmp(&((b.hght - sfc_hght) - target_agl_m).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .and_then(|l| Some(wind_uv(l.drct?, l.sknt?)))
    };

    let sfc_uv = wind_near_agl(0.0, 250.0);
    let shear_0_1km_kt = match (sfc_uv, wind_near_agl(1000.0, 350.0)) {
        (Some((u0, v0)), Some((u1, v1))) => {
            Some((((u1 - u0).hypot(v1 - v0)) * 10.0).round() / 10.0)
        }
        _ => None,
    };
    let shear_0_3km_kt = match (sfc_uv, wind_near_agl(3000.0, 450.0)) {
        (Some((u0, v0)), Some((u3, v3))) => {
            Some((((u3 - u0).hypot(v3 - v0)) * 10.0).round() / 10.0)
        }
        _ => None,
    };
    let shear_0_6km_kt = match (sfc_uv, wind_near_agl(6000.0, 650.0)) {
        (Some((u0, v0)), Some((u6, v6))) => {
            Some((((u6 - u0).hypot(v6 - v0)) * 10.0).round() / 10.0)
        }
        _ => None,
    };

    // Observed Bunkers Right-Moving Storm Motion & 0–500 m / 0–1 km AGL SRH (Coffer et al. 2019)
    let (srh_0_500m, srh_0_1km) = {
        let mut w_pts: Vec<(f64, f64, f64)> = levels
            .iter()
            .filter_map(|l| {
                let agl = l.hght - sfc_hght;
                // Include up to 8,000 m AGL so mandatory 400 hPa (~7,000–7,400 m) always brackets 6,000 m AGL!
                if !(0.0..=8000.0).contains(&agl) {
                    return None;
                }
                let (u_kt, v_kt) = wind_uv(l.drct?, l.sknt?);
                Some((agl, u_kt * 0.514444, v_kt * 0.514444))
            })
            .collect();
        w_pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let interp_uv = |z: f64| -> Option<(f64, f64)> {
            if w_pts.len() < 2 {
                return None;
            }
            if z <= w_pts[0].0 {
                return Some((w_pts[0].1, w_pts[0].2));
            }
            for pair in w_pts.windows(2) {
                if z >= pair[0].0 && z <= pair[1].0 && pair[1].0 > pair[0].0 {
                    let f = (z - pair[0].0) / (pair[1].0 - pair[0].0);
                    return Some((
                        pair[0].1 + f * (pair[1].1 - pair[0].1),
                        pair[0].2 + f * (pair[1].2 - pair[0].2),
                    ));
                }
            }
            None
        };
        if let (Some((u0, v0)), Some((u6, v6))) = (interp_uv(0.0), interp_uv(6000.0)) {
            let mut u_mean = 0.0;
            let mut v_mean = 0.0;
            let mut n_m = 0usize;
            for step in 0..=12 {
                if let Some((u, v)) = interp_uv(step as f64 * 500.0) {
                    u_mean += u;
                    v_mean += v;
                    n_m += 1;
                }
            }
            if n_m >= 6 {
                u_mean /= n_m as f64;
                v_mean /= n_m as f64;
                let du = u6 - u0;
                let dv = v6 - v0;
                let smag = du.hypot(dv).max(1e-3);
                // Right-of-shear Bunkers ID deviation: D = 7.5 m/s perpendicular right (+dv, -du)
                let cx = u_mean + 7.5 * (dv / smag);
                let cy = v_mean - 7.5 * (du / smag);
                let integrate_srh = |top_m: f64| -> Option<i32> {
                    let n_steps = (top_m / 100.0) as usize;
                    let mut sum = 0.0_f64;
                    let mut prev = interp_uv(0.0)?;
                    for k in 1..=n_steps {
                        let cur = interp_uv(k as f64 * 100.0)?;
                        // SRH_layer = (u_k+1 - cx)(v_k - cy) - (u_k - cx)(v_k+1 - cy)
                        sum += (cur.0 - cx) * (prev.1 - cy) - (prev.0 - cx) * (cur.1 - cy);
                        prev = cur;
                    }
                    Some(sum.round() as i32)
                };
                (integrate_srh(500.0), integrate_srh(1000.0))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        }
    };

    // Integrated Precipitable Water (PWAT in inches) across valid (pres, dwpc) layers
    let moist: Vec<(f64, f64)> = levels
        .iter()
        .filter_map(|l| l.dwpc.map(|td| (l.pres, mixing_ratio(l.pres, td))))
        .filter(|(p, _)| *p >= 200.0)
        .collect();
    let pwat_in = if moist.len() >= 5 {
        let mut pwat_mm = 0.0;
        for w in moist.windows(2) {
            let dp_hpa = (w[0].0 - w[1].0).max(0.0);
            let q_avg = 0.5 * (w[0].1 + w[1].1);
            // PWAT (mm) = (1 / g) * sum(q * dp_Pa) = (100 / 9.80665) * sum(q * dp_hpa)
            pwat_mm += q_avg * dp_hpa * (100.0 / 9.80665);
        }
        Some(((pwat_mm / 25.4) * 100.0).round() / 100.0)
    } else {
        None
    };

    let station_name = match station_id {
        "KLZK" => "NWS Little Rock (KLZK) Balloon",
        "KSGF" => "NWS Springfield (KSGF) Balloon",
        "KSHV" => "NWS Shreveport (KSHV) Balloon",
        _ => "NOAA Upper-Air Balloon",
    }
    .to_string();

    let mut summary_parts = vec![format!(
        "{} ({})",
        station_id,
        valid_utc.get(0..16).unwrap_or(&valid_utc)
    )];
    if let Some(t850) = t850_c {
        summary_parts.push(format!("850mb {:.1}°C", t850));
    }
    if let Some(lr) = lapse_rate_700_500_c_km {
        summary_parts.push(format!("700-500mb LR {:.1}°C/km", lr));
    }
    if let Some(s6) = shear_0_6km_kt {
        summary_parts.push(format!("0-6km shear {:.0} kt", s6));
    }
    if let Some(s500) = srh_0_500m.filter(|&v| v >= 80) {
        summary_parts.push(format!("0-500m SRH {} m²/s²", s500));
    }
    if let Some(pw) = pwat_in {
        summary_parts.push(format!("PWAT {:.2}\"", pw));
    }
    if let Some(inv) = surface_inversion_c {
        if inv >= 1.5 {
            summary_parts.push(format!("low-level inversion/cap +{:.1}°C", inv));
        }
    }
    if let (Some(sf), Some(wn), Some(wn_tw)) = (surface_temp_f, warm_nose_max_c, warm_nose_max_tw_c) {
        // Require BOTH a true elevated warm-nose inversion AND wet-bulb Tw > 0°C (plus moisture PWAT >= 0.35")
        // so dry clear-sky radiational inversions never trigger false freezing-rain/sleet alarms!
        let has_moisture = pwat_in.unwrap_or(0.5) >= 0.35;
        if sf <= 35.0 && wn >= 0.5 && wn_tw >= 0.1 && wn > sfc_tmpc + 0.5 && has_moisture {
            summary_parts.push(format!(
                "WARM NOSE +{:.1}°C (Tw +{:.1}°C, Birk PA={:.0}/NA={:.0} J/kg — {})",
                wn,
                wn_tw,
                pa_rounded,
                na_rounded,
                winter_ptype_diag.as_deref().unwrap_or("freezing rain/sleet risk")
            ));
        } else if sf <= 33.0 && winter_ptype_diag.as_deref() == Some("Freezing Drizzle") {
            summary_parts.push("SUPERCOOLED CLOUD (no -10°C ice nucleation — freezing drizzle risk)".to_string());
        }
    }

    Some(RaobSounding {
        station_id: station_id.to_string(),
        station_name,
        valid_utc,
        levels_count: levels.len(),
        surface_temp_f,
        t925_c,
        t850_c,
        t700_c,
        t500_c,
        warm_nose_max_c,
        lapse_rate_700_500_c_km,
        freezing_level_agl_ft,
        wet_bulb_minus10_agl_ft,
        shear_0_1km_kt,
        shear_0_3km_kt,
        shear_0_6km_kt,
        srh_0_500m,
        srh_0_1km,
        pwat_in,
        surface_inversion_c,
        bourgouin_pa_jkg: Some(pa_rounded),
        bourgouin_na_jkg: Some(na_rounded),
        ice_nucleation_present: Some(ice_nuc),
        winter_ptype_diag,
        summary: summary_parts.join(" · "),
    })
}

/// Picks the closest Arkansas-domain NOAA radiosonde site for a given WFO/region.
/// Fort Smith (TSA) sits in the Arkansas River Valley closer to KLZK than across the Ozarks at KSGF.
pub fn sounding_site_for_wfo(wfo: &str) -> &'static str {
    match wfo {
        "SGF" => "KSGF",
        "SHV" => "KSHV",
        _ => "KLZK",
    }
}

/// Fetches the latest 00Z or 12Z observed NOAA weather balloon sounding from Iowa Mesonet (IEM),
/// cached 3 hours in SQLite. Automatically falls back 12h if the latest balloon is still ascending.
pub async fn fetch_latest_raob(
    client: &Client,
    cache: &CacheStore,
    station_id: &str,
) -> Option<RaobSounding> {
    let st = station_id.to_uppercase();
    let cache_key = format!("raob_sounding:v2:{}", st);
    if let Some(cached) = cache.get_fresh::<RaobSounding>(&cache_key) {
        return Some(cached);
    }
    if rate_limit::is_cooling_down("iem") {
        return cache.get_stale::<RaobSounding>(&cache_key);
    }

    // Snap current UTC down to latest 00Z or 12Z synoptic launch, then try 12h prior if still uploading
    let now = Utc::now();
    let snap_hr = if now.hour() >= 12 { 12 } else { 0 };
    let base_dt = now
        .date_naive()
        .and_hms_opt(snap_hr, 0, 0)
        .map(|n| n.and_utc())
        .unwrap_or(now);

    // Only fetch current or -12h synoptic balloon (never label a 24h-old sounding as "LIVE")
    for offset_h in [0_i64, -12] {
        let dt = base_dt + ChronoDuration::hours(offset_h);
        let ts = dt.format("%Y%m%d%H00").to_string();
        let url = format!(
            "https://mesonet.agron.iastate.edu/json/raob.py?station={}&ts={}",
            st, ts
        );
        let Ok(raw) = client
            .get(&url)
            .timeout(std::time::Duration::from_secs(8))
            .send()
            .await
        else {
            continue;
        };
        let Ok(ok) = rate_limit::check_response("iem", raw, 180, 1800) else {
            break;
        };
        let Ok(val) = ok.json::<Value>().await else {
            continue;
        };
        if let Some(parsed) = parse_iem_raob_json(&val, &st) {
            cache.set(&cache_key, &parsed, 10_800); // 3-hour cache (balloons launch every 12h)
            return Some(parsed);
        }
    }

    cache.get_stale::<RaobSounding>(&cache_key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_klzk_raob_balloon_and_detects_warm_nose_and_shear() {
        // Synthetic winter freezing-rain sounding: 30°F (-1.1°C) surface, +2.5°C 850mb warm nose, 40 kt 0-6 km shear
        let sample = json!({
            "profiles": [{
                "station": "KLZK",
                "valid": "2026-01-15T12:00:00Z",
                "profile": [
                    { "pres": 1005.0, "hght": 170.0,  "tmpc": -1.1, "dwpc": -2.0, "drct": 30.0,  "sknt": 10.0 },
                    { "pres": 975.0,  "hght": 420.0,  "tmpc": -0.5, "dwpc": -1.2, "drct": 60.0,  "sknt": 15.0 },
                    { "pres": 950.0,  "hght": 640.0,  "tmpc": 0.4,  "dwpc": -0.4, "drct": 120.0, "sknt": 20.0 },
                    { "pres": 925.0,  "hght": 860.0,  "tmpc": 1.4,  "dwpc": 0.6,  "drct": 170.0, "sknt": 25.0 },
                    { "pres": 900.0,  "hght": 1150.0, "tmpc": 2.1,  "dwpc": 1.2,  "drct": 200.0, "sknt": 32.0 },
                    { "pres": 850.0,  "hght": 1500.0, "tmpc": 2.5,  "dwpc": 1.8,  "drct": 220.0, "sknt": 38.0 },
                    { "pres": 800.0,  "hght": 2000.0, "tmpc": 0.5,  "dwpc": -0.5, "drct": 230.0, "sknt": 40.0 },
                    { "pres": 750.0,  "hght": 2550.0, "tmpc": -2.0, "dwpc": -3.5, "drct": 240.0, "sknt": 42.0 },
                    { "pres": 700.0,  "hght": 3100.0, "tmpc": -5.0, "dwpc": -7.0, "drct": 245.0, "sknt": 46.0 },
                    { "pres": 650.0,  "hght": 3700.0, "tmpc": -9.0, "dwpc": -12.0,"drct": 250.0, "sknt": 50.0 },
                    { "pres": 600.0,  "hght": 4350.0, "tmpc": -13.5,"dwpc": -17.0,"drct": 250.0, "sknt": 55.0 },
                    { "pres": 550.0,  "hght": 5050.0, "tmpc": -18.5,"dwpc": -23.0,"drct": 255.0, "sknt": 60.0 },
                    { "pres": 500.0,  "hght": 5800.0, "tmpc": -24.0,"dwpc": -30.0,"drct": 255.0, "sknt": 65.0 },
                    { "pres": 450.0,  "hght": 6400.0, "tmpc": -30.0,"dwpc": -36.0,"drct": 260.0, "sknt": 70.0 },
                    { "pres": 400.0,  "hght": 7200.0, "tmpc": -37.0,"dwpc": -44.0,"drct": 260.0, "sknt": 75.0 },
                    { "pres": 300.0,  "hght": 9100.0, "tmpc": -49.0,"dwpc": -58.0,"drct": 265.0, "sknt": 90.0 }
                ]
            }]
        });

        let s = parse_iem_raob_json(&sample, "KLZK").expect("parsed RAOB");
        assert_eq!(s.station_id, "KLZK");
        assert_eq!(s.t850_c, Some(2.5));
        assert_eq!(s.warm_nose_max_c, Some(2.5));
        assert!(s.surface_temp_f.unwrap() < 32.0);
        assert!(s.lapse_rate_700_500_c_km.unwrap() > 6.8);
        assert!(s.shear_0_6km_kt.unwrap() > 50.0);
        assert!(s.pwat_in.unwrap() > 0.3);
        assert!(s.summary.contains("WARM NOSE"));
        assert!(s.bourgouin_pa_jkg.unwrap_or(0.0) > 15.0);
        assert_eq!(s.winter_ptype_diag.as_deref(), Some("Freezing Rain"));
        // Pressure-aware wet-bulb at 850 hPa must be cooler than at 1013.25 hPa for the same T & Td
        let tw_850 = wet_bulb_pressure_c(5.0, -5.0, 850.0);
        let tw_sfc = wet_bulb_pressure_c(5.0, -5.0, 1013.25);
        assert!(tw_850 < tw_sfc && tw_850 > -5.0 && tw_sfc < 5.0);
    }
}
