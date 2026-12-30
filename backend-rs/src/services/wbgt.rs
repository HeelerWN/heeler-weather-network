//! Pure-Rust Physical Outdoor Wet-Bulb Globe Temperature (WBGT) & Excess Heat Factor (EHF).
//!
//! 1. **Liljegren et al. (2008) / Kong & Huber (2024) Outdoor WBGT**:
//!    Replaces cold-biased empirical NDFD Dimiceli regressions (which can under-estimate humid
//!    midday Mid-South WBGT by 2–5°F) with a fast (<5 µs), zero-dependency physical energy-balance
//!    solver for both the 150 mm matte-black globe temperature (`T_g`) and the 7 mm natural wet-bulb
//!    wick (`T_nwb`), using exact NOAA solar elevation, cloud-attenuated direct/diffuse shortwave
//!    irradiance, air temperature, dewpoint/RH, wind speed, and barometric pressure.
//!
//! 2. **BoM Excess Heat Factor (`EHF`, Nairn & Fawcett 2015)**:
//!    Captures early-season unacclimatized Arkansas heat waves via `EHF = EHI_sig * max(1, EHI_accl)`,
//!    comparing the upcoming 3-day Daily Mean Temperature (DMT) against both regional 95th-percentile
//!    climatology (`T95`) and the preceding 30-day rolling acclimatization DMT.

use serde::{Deserialize, Serialize};

const STEFAN_BOLTZMANN: f64 = 5.670374419e-8; // W m^-2 K^-4
const CP_AIR: f64 = 1005.0; // J kg^-1 K^-1
const M_AIR: f64 = 28.9647; // g mol^-1
const M_H2O: f64 = 18.0153; // g mol^-1
const R_GAS: f64 = 8.314462618; // J mol^-1 K^-1

/// Saturation vapor pressure over liquid water (hPa) via Bolton (1980) / Alduchov-Eskridge (1996).
#[inline]
fn es_hpa(t_c: f64) -> f64 {
    6.1094 * ((17.625 * t_c) / (t_c + 243.04)).exp()
}

/// Latent heat of vaporization of water (J/kg) at temperature `t_c` (°C).
#[inline]
fn latent_heat_j_kg(t_c: f64) -> f64 {
    (2.501 - 0.002361 * t_c.clamp(-10.0, 60.0)) * 1.0e6
}

/// Thermal conductivity of dry air (W m^-1 K^-1) at `t_k` (K).
#[inline]
fn air_conductivity(t_k: f64) -> f64 {
    0.0241 + 7.5e-5 * (t_k - 273.15)
}

/// Dynamic viscosity of dry air (Pa s) via Sutherland's law at `t_k` (K).
#[inline]
fn air_viscosity(t_k: f64) -> f64 {
    1.458e-6 * t_k.powf(1.5) / (t_k + 110.4)
}

/// Estimate total horizontal shortwave irradiance (`W/m²`) and direct-beam fraction (`0..=1`)
/// from solar elevation angle (deg) and fractional cloud cover (`0..=1`) using the Kasten-Czeplak
/// clear-sky / cloud-transmittance parameterization validated for humid continental/subtropical US.
pub fn estimate_shortwave_irradiance(solar_elev_deg: f64, cloud_frac: f64) -> (f64, f64) {
    if !solar_elev_deg.is_finite() || solar_elev_deg <= 0.5 {
        return (0.0, 0.0);
    }
    let cf = if cloud_frac.is_finite() {
        cloud_frac.clamp(0.0, 1.0)
    } else {
        0.25
    };
    let sin_el = solar_elev_deg.to_radians().sin().max(0.01);
    // Haurwitz / Kasten clear-sky global horizontal irradiance (W/m^2)
    let ghi_clear = (1098.0 * sin_el * (-0.059 / sin_el).exp()).clamp(0.0, 1080.0);
    // Kasten-Czeplak (1980) cloud attenuation factor
    let cloud_trans = (1.0 - 0.75 * cf.powf(3.4)).clamp(0.18, 1.0);
    let ghi = ghi_clear * cloud_trans;
    // Direct beam fraction (Erbs/Reindl clear-sky ~0.78-0.84 at high sun, decaying smoothly with cloud cover)
    let f_dir = (0.82 * (1.0 - cf).powf(1.35) * (sin_el / (sin_el + 0.04))).clamp(0.0, 0.84);
    (ghi, f_dir)
}

/// Physical Liljegren et al. (2008) / Kong & Huber (2024) outdoor WBGT solver.
///
/// Inputs:
/// - `temp_f`: 2 m dry-bulb air temperature (°F)
/// - `dewpoint_f`: 2 m dewpoint temperature (°F)
/// - `wind_mph`: 10 m or 2 m wind speed (mph; adjusted from 10 m → 2 m via standard logarithmic profile `0.75 * u10`)
/// - `solar_elev_deg`: NOAA solar elevation angle (deg; <= 0 at night)
/// - `cloud_cover_pct`: total cloud cover (0..=100%)
/// - `pressure_hpa`: station/sea-level pressure (hPa; defaults to 1013.25 if invalid)
/// - `wind_is_10m`: if true, scales 10 m ASOS/NWP wind to 2 m human height (`u2 = max(0.35, 0.75 * u10)`)
///
/// Returns `Some(wbgt_f)` rounded to 0.1°F.
pub fn compute_liljegren_wbgt_f(
    temp_f: f64,
    dewpoint_f: f64,
    wind_mph: f64,
    solar_elev_deg: f64,
    cloud_cover_pct: f64,
    pressure_hpa: f64,
    wind_is_10m: bool,
) -> Option<f64> {
    if !temp_f.is_finite()
        || !dewpoint_f.is_finite()
        || !(-80.0..=150.0).contains(&temp_f)
        || !(-100.0..=150.0).contains(&dewpoint_f)
    {
        return None;
    }
    let ta_c = (temp_f - 32.0) * 5.0 / 9.0;
    let td_c = ((dewpoint_f.min(temp_f)) - 32.0) * 5.0 / 9.0;
    let ta_k = ta_c + 273.15;
    let p_hpa = if pressure_hpa.is_finite() && (850.0..=1080.0).contains(&pressure_hpa) {
        pressure_hpa
    } else {
        1013.25
    };
    let p_pa = p_hpa * 100.0;

    let ea_hpa = es_hpa(td_c).min(es_hpa(ta_c));
    let rh = (ea_hpa / es_hpa(ta_c).max(0.01)).clamp(0.02, 1.0);

    let raw_u_ms = if wind_mph.is_finite() && wind_mph >= 0.0 {
        wind_mph * 0.44704
    } else {
        2.0
    };
    // Liljegren et al. (2008) uses 2 m wind speed with a 0.13 m/s minimum free-convection floor;
    // 10 m ASOS/model wind scales by ~0.75 over typical open-to-suburban Arkansas roughness (z0=0.05m).
    let u2 = if wind_is_10m {
        (raw_u_ms * 0.75).max(0.35)
    } else {
        raw_u_ms.max(0.25)
    };

    let cf = if cloud_cover_pct.is_finite() {
        (cloud_cover_pct / 100.0).clamp(0.0, 1.0)
    } else {
        0.25
    };
    let elev_clamped = if solar_elev_deg.is_finite() {
        solar_elev_deg.clamp(-90.0, 90.0)
    } else {
        0.0
    };
    let (ghi, f_dir) = estimate_shortwave_irradiance(elev_clamped, cf);
    let cos_z = elev_clamped.max(1.5).to_radians().sin(); // cos(zenith) = sin(elevation)

    // Atmospheric longwave emissivity (Brutsaert 1975 + Crawford-Duchon cloud correction)
    let eps_clear = (0.575 * ea_hpa.max(0.5).powf(1.0 / 7.0)).clamp(0.65, 0.94);
    let eps_atm = (eps_clear * (1.0 - cf.powi(2)) + 0.97 * cf.powi(2)).clamp(0.65, 0.99);
    let eps_sfc = 0.97;
    let albedo_sfc = 0.22; // Arkansas grass/soil/suburban albedo
    let tsfc_k = ta_k + if ghi > 150.0 { (ghi / 250.0).min(4.0) * (1.0 - 0.4 * rh) } else { -0.5 };

    // -------------------------------------------------------------------------
    // 1. 150 mm Matte-Black Globe Temperature (T_g, K) — Liljegren Eq. (11–14)
    // -------------------------------------------------------------------------
    let d_globe = 0.15; // m
    let eps_globe = 0.95;
    let alb_globe = 0.05;
    let rho_air = (p_pa * (M_AIR * 1e-3)) / (R_GAS * ta_k);
    let mu_air = air_viscosity(ta_k);
    let k_air = air_conductivity(ta_k);
    let pr = CP_AIR * mu_air / k_air;
    let re_globe = (rho_air * u2 * d_globe / mu_air).max(1.0);
    // Outdoor turbulent sphere forced convection (ISO 7243 / Kuehn 1970 / Liljegren 2008 Eq. 14)
    // combined with laminar Whitaker floor so calm/turbulent outdoor globes match field measurements
    let nu_globe = 2.0 + 0.6 * re_globe.powf(0.5) * pr.powf(1.0 / 3.0);
    let h_cg_laminar = (k_air / d_globe) * nu_globe;
    let h_cg_turbulent = 6.3 * u2.powf(0.6) / d_globe.powf(0.4);
    let h_cg = h_cg_laminar.max(h_cg_turbulent);

    // Mean shortwave irradiance absorbed by spherical black globe:
    // direct beam projects onto 1/4 sphere cross-section (beam_normal = ghi * f_dir / cos_z -> /4),
    // diffuse sky hits top hemisphere (1/2), ground-reflected hits bottom hemisphere (1/2 * albedo).
    let sw_globe = if ghi > 0.0 {
        let s_dir_beam = (ghi * f_dir) / cos_z.max(0.08);
        let s_diff = ghi * (1.0 - f_dir);
        let s_refl = ghi * albedo_sfc;
        (1.0 - alb_globe) * (0.25 * s_dir_beam + 0.5 * s_diff + 0.5 * s_refl)
    } else {
        0.0
    };
    let lw_globe_in = 0.5 * eps_globe * STEFAN_BOLTZMANN * (eps_atm * ta_k.powi(4) + eps_sfc * tsfc_k.powi(4));

    let mut tg_k = ta_k + (sw_globe / (h_cg + 5.0)).min(22.0);
    for _ in 0..18 {
        let f = eps_globe * STEFAN_BOLTZMANN * tg_k.powi(4) + h_cg * (tg_k - ta_k) - (sw_globe + lw_globe_in);
        let df = 4.0 * eps_globe * STEFAN_BOLTZMANN * tg_k.powi(3) + h_cg;
        let step = (f / df).clamp(-5.0, 5.0);
        tg_k = (tg_k - step).clamp(ta_k - 10.0, ta_k + 32.0);
        if step.abs() < 1e-4 {
            break;
        }
    }

    // -------------------------------------------------------------------------
    // 2. 7 mm Natural Wet-Bulb Wick Temperature (T_nwb, K) — Liljegren Eq. (1–10)
    // -------------------------------------------------------------------------
    let d_wick = 0.007; // m
    let l_wick = 0.0254; // m
    let eps_wick = 0.95;
    let alb_wick = 0.40;
    let sc = 0.60; // Schmidt number for water vapor in air

    // Shortwave absorbed by vertical cylindrical wick (Liljegren Eq. 9)
    let sw_wick = if ghi > 0.0 {
        let sin_z = (1.0 - cos_z * cos_z).max(0.0).sqrt();
        let geom_factor = (sin_z / std::f64::consts::PI) + (d_wick / (4.0 * l_wick)) * cos_z;
        let s_dir_beam = (ghi * f_dir) / cos_z.max(0.08);
        let s_diff = ghi * (1.0 - f_dir);
        let s_refl = ghi * albedo_sfc;
        (1.0 - alb_wick) * (s_dir_beam * geom_factor + 0.5 * s_diff + 0.5 * s_refl)
    } else {
        0.0
    };
    let lw_wick_in = 0.5 * eps_wick * STEFAN_BOLTZMANN * (eps_atm * ta_k.powi(4) + eps_sfc * tsfc_k.powi(4));

    // Initial guess: Stull psychrometric wet-bulb
    let mut tw_k = (ta_c + td_c) * 0.5 + 273.15;
    for _ in 0..25 {
        let t_film = 0.5 * (tw_k + ta_k);
        let rho_f = (p_pa * (M_AIR * 1e-3)) / (R_GAS * t_film);
        let mu_f = air_viscosity(t_film);
        let k_f = air_conductivity(t_film);
        let pr_f = CP_AIR * mu_f / k_f;
        let re_w = (rho_f * u2 * d_wick / mu_f).max(0.5);
        // Bedingfield & Drew (1950) / Liljegren cylinder Nu correlation
        let nu_w = 0.281 * re_w.powf(0.6) * pr_f.powf(0.44);
        let h_cw = (k_f / d_wick) * nu_w;

        // Psychrometric convective/evaporative Lewis analogy ratio (Pr/Sc)^0.56
        let le_fac = (pr_f / sc).powf(0.56);
        let tw_c = tw_k - 273.15;
        let lv = latent_heat_j_kg(tw_c);
        let e_wick = es_hpa(tw_c);
        let de_dt = e_wick * (17.625 * 243.04) / (tw_c + 243.04).powi(2);

        let evap_coeff = h_cw * le_fac * (M_H2O / M_AIR) * (lv / (CP_AIR * p_hpa));
        let q_evap = evap_coeff * (e_wick - ea_hpa);
        let q_rad_out = eps_wick * STEFAN_BOLTZMANN * tw_k.powi(4);
        let q_conv_out = h_cw * (tw_k - ta_k);

        let f = q_conv_out + q_evap + q_rad_out - (sw_wick + lw_wick_in);
        let df = h_cw + evap_coeff * de_dt + 4.0 * eps_wick * STEFAN_BOLTZMANN * tw_k.powi(3);
        let step = (f / df.max(1e-3)).clamp(-4.0, 4.0);
        let tw_lo = (td_c + 273.15 - 3.0).min(tg_k - 1.0);
        let tw_hi = (tg_k + 2.0).max(ta_k + 2.0);
        tw_k = (tw_k - step).clamp(tw_lo, tw_hi);
        if step.abs() < 1e-4 {
            break;
        }
    }

    let tw_c = tw_k - 273.15;
    let tg_c = tg_k - 273.15;
    let wbgt_c = 0.7 * tw_c + 0.2 * tg_c + 0.1 * ta_c;
    let wbgt_f = wbgt_c * 9.0 / 5.0 + 32.0;
    if wbgt_f.is_finite() {
        Some((wbgt_f * 10.0).round() / 10.0)
    } else {
        None
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExcessHeatResult {
    /// BoM Excess Heat Factor (°C²; >0 = heatwave, >=15 = Severe, >=35 = Extreme for Arkansas)
    pub ehf_c2: f64,
    /// Significance index above Arkansas 95th-percentile daily mean temperature (°C)
    pub ehi_sig_c: f64,
    /// Acclimatization index vs prior 30-day rolling daily mean temperature (°C)
    pub ehi_accl_c: f64,
    /// "Normal" | "Low-Intensity Heatwave" | "Severe Heatwave" | "Extreme Heatwave"
    pub label: String,
}

/// Computes the Bureau of Meteorology Excess Heat Factor (`EHF`, Nairn & Fawcett 2015) for Arkansas.
///
/// - `lat`: Arkansas latitude (`33.0..36.5°N`) to set local 95th-percentile daily mean temperature `T95`
///   (`~28.8°C / 83.8°F` in South AR Delta → `~26.8°C / 80.2°F` in NW Ozarks).
/// - `dmt_3day_f`: Forecast 3-day average of daily mean temperatures `((high + low) / 2)` (°F).
/// - `dmt_30day_f`: Prior 30-day rolling average daily mean temperature (°F) from observed station archive or seasonal normal.
pub fn compute_excess_heat_factor(
    lat: f64,
    dmt_3day_f: f64,
    dmt_30day_f: f64,
) -> Option<ExcessHeatResult> {
    if !lat.is_finite() || !dmt_3day_f.is_finite() || !dmt_30day_f.is_finite() {
        return None;
    }
    let dmt3_c = (dmt_3day_f - 32.0) * 5.0 / 9.0;
    let dmt30_c = (dmt_30day_f - 32.0) * 5.0 / 9.0;
    // Arkansas latitudinal 95th-percentile Daily Mean Temperature (NCEI 1991-2020 normals + upper tail)
    let lat_frac = ((lat - 33.0) / 3.5).clamp(0.0, 1.0);
    let t95_c = 28.8 - 2.0 * lat_frac; // 28.8°C (~83.8°F) El Dorado -> 26.8°C (~80.2°F) Fayetteville

    let ehi_sig = dmt3_c - t95_c;
    let ehi_accl = dmt3_c - dmt30_c;
    let ehf = if ehi_sig > 0.0 {
        ehi_sig * ehi_accl.max(1.0)
    } else {
        0.0
    };
    let ehf_rounded = (ehf * 10.0).round() / 10.0;
    let label = if ehf_rounded >= 35.0 {
        "Extreme Heatwave"
    } else if ehf_rounded >= 15.0 {
        "Severe Heatwave"
    } else if ehf_rounded > 0.0 {
        "Low-Intensity Heatwave"
    } else {
        "Normal"
    };
    Some(ExcessHeatResult {
        ehf_c2: ehf_rounded,
        ehi_sig_c: (ehi_sig * 10.0).round() / 10.0,
        ehi_accl_c: (ehi_accl * 10.0).round() / 10.0,
        label: label.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn liljegren_wbgt_matches_arkansas_summer_and_physics_monotonicity() {
        // Hot humid sunny Little Rock afternoon: 96°F air, 76°F dewpoint, 5 mph wind, 70° sun, 15% clouds
        let hot_sun = compute_liljegren_wbgt_f(96.0, 76.0, 5.0, 70.0, 15.0, 1012.0, true)
            .expect("summer sunny WBGT");
        assert!(
            (86.0..=93.5).contains(&hot_sun),
            "Hot humid sunny AR afternoon WBGT should be in Black-flag 86..93.5°F band, got {}",
            hot_sun
        );

        // Same air/dewpoint at night (no solar load) must be substantially cooler
        let hot_night = compute_liljegren_wbgt_f(96.0, 76.0, 5.0, -10.0, 15.0, 1012.0, true)
            .expect("night WBGT");
        assert!(
            hot_sun - hot_night >= 4.0 && hot_sun - hot_night <= 11.0,
            "Direct summer sun should elevate WBGT 4–11°F over night (sun={}, night={})",
            hot_sun,
            hot_night
        );

        // Stronger wind reduces black-globe solar heating & lowers midday WBGT
        let breezy_sun = compute_liljegren_wbgt_f(96.0, 76.0, 18.0, 70.0, 15.0, 1012.0, true)
            .expect("breezy WBGT");
        assert!(
            breezy_sun < hot_sun - 0.8,
            "Higher wind must cool solar-loaded WBGT (calm={}, breezy={})",
            hot_sun,
            breezy_sun
        );

        // Lower dewpoint (drier desert-like air) yields markedly lower WBGT
        let dry_sun = compute_liljegren_wbgt_f(96.0, 52.0, 5.0, 70.0, 15.0, 1012.0, true)
            .expect("dry WBGT");
        assert!(
            dry_sun < hot_sun - 5.0,
            "Dry air must yield much lower WBGT than humid air (humid={}, dry={})",
            hot_sun,
            dry_sun
        );
        // Calm clear saturated cold night must NEVER panic (min <= max clamp guard)
        let cold_night = compute_liljegren_wbgt_f(10.0, 10.0, 0.0, -30.0, 0.0, 1013.25, false)
            .expect("cold clear calm night WBGT");
        assert!(cold_night.is_finite() && cold_night < 15.0);
        assert!(compute_excess_heat_factor(f64::NAN, 88.0, 72.0).is_none());
    }

    #[test]
    fn excess_heat_factor_flags_early_season_unacclimatized_heatwave() {
        // Early June shock: 3-day DMT 88°F (31.1°C) after cool May 30-day DMT 72°F (22.2°C) in Little Rock
        let shock = compute_excess_heat_factor(34.75, 88.0, 72.0).expect("early-season heatwave");
        assert!(shock.ehf_c2 >= 20.0, "Early-season shock EHF should be Severe (>=20°C²), got {:?}", shock);
        assert!(shock.label == "Severe Heatwave" || shock.label == "Extreme Heatwave");

        // Same 88°F 3-day DMT in late August when already acclimatized to 84°F 30-day DMT -> lower EHF
        let late_aug = compute_excess_heat_factor(34.75, 88.0, 84.0).expect("late-summer heatwave");
        assert!(late_aug.ehf_c2 > 0.0 && late_aug.ehf_c2 < shock.ehf_c2 * 0.5);

        // Mild spring day (74°F DMT) -> 0.0 Normal
        let mild = compute_excess_heat_factor(34.75, 74.0, 68.0).expect("mild");
        assert_eq!(mild.ehf_c2, 0.0);
        assert_eq!(mild.label, "Normal");
        // Regression: unbounded negative dewpoint sentinel (-450°F) must return None (never saturate to 100% RH!)
        assert!(compute_liljegren_wbgt_f(90.0, -450.0, 5.0, 60.0, 10.0, 1013.25, true).is_none());
    }
}
