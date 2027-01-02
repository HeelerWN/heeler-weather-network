//! Physics-Solved 1D Bridge-Deck & Highway Asphalt Roadbed Pavement Temperature Engine (`METRo`).
//!
//! Scientific Formulation:
//! - Crevier, L.-P., & Y. Delage, 2001: METRo: A new model for road-condition forecasting in Canada.
//!   *J. Appl. Meteor.*, **40**, 2026–2037.
//! - Sass, B. H., 1992: A numerical model for prediction of road temperature and ice.
//!   *J. Appl. Meteor.*, **31**, 1499–1506.
//! - Prata, A. J., 1996: A new long-wave formula for estimating downward clear-sky radiation at the surface.
//!   *Quart. J. Roy. Meteor. Soc.*, **122**, 1127–1151.
//! - Kasten, F., & G. Czeplak, 1980: Solar and terrestrial radiation dependent on the amount and type of cloud.
//!   *Sol. Energy*, **24**, 177–189.
//!
//! Solves the 1D unsteady multi-layer heat-conduction PDE via unconditionally stable 2nd-order
//! Crank–Nicolson implicit time integration (`dt = 300s`, Thomas tridiagonal solver) across two
//! distinct physical structures at every Arkansas forecast location:
//!   1. **Elevated Reinforced Concrete Bridge Deck (`0.18 m` / 7-inch AASHTO slab, 7 vertical nodes):**
//!      Exposed to convective and radiative atmospheric boundary conditions on BOTH top and bottom
//!      faces (`Crevier & Delage 2001`, Section 2b) — physically capturing rapid sub-deck cooling
//!      during Arctic frontal passages and calm clear radiative nights (*"Bridge Freezes Before Road"*).
//!   2. **Highway Asphalt Roadbed (`0.56 m`, 9 non-uniform vertical nodes across Asphalt / Crushed
//!      Aggregate Base / Arkansas Clay-Loam Subgrade):**
//!      Darker solar absorptivity (`albedo = 0.12`) coupled at `0.56 m` depth to Arkansas's seasonal
//!      deep-soil thermal reservoir (`T_deep(lat, elev, DOY)`).

use chrono::{DateTime, Datelike, Timelike, Utc};
use serde::{Deserialize, Serialize};

const SIGMA_SB: f64 = 5.670_374_419e-8; // Stefan-Boltzmann constant (W m^-2 K^-4)
const RHO_CP_AIR: f64 = 1_245.0; // rho_air * c_p at ~995 hPa, 5°C (J m^-3 K^-1)
const LATENT_FUSION_J_KG: f64 = 333_550.0; // Latent heat of fusion of water (J/kg)
const SUBSTEPS_PER_HOUR: usize = 12; // 300s (5-minute) Crank-Nicolson substeps

#[derive(Debug, Clone, Copy)]
pub struct RoadForcingHour {
    pub valid_utc: DateTime<Utc>,
    pub air_temp_f: f64,
    pub dewpoint_f: f64,
    pub wind_mph: f64,
    pub cloud_pct: f64,
    pub precip_in: f64,
    pub pop_pct: f64,
    pub is_frozen_precip: bool,
    pub is_freezing_fog: bool,
    pub snow_cover_in: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RoadWeatherHour {
    pub bridge_temp_f: f64,
    pub road_temp_f: f64,
    pub bridge_ice_risk_pct: u8,
    pub road_ice_risk_pct: u8,
    pub bridge_frost_rime: bool,
    pub pavement_state: String,
    /// Physical thermal efficiency multiplier `[0.0..1.18]` coupling METRo pavement temperature
    /// into Sanders & Barjenbruch (2016) FRAM road/bridge glaze accretion.
    pub fram_bridge_eff_mult: f64,
    pub fram_road_eff_mult: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RoadWeatherSummary {
    pub min_bridge_temp_f: f64,
    pub min_road_temp_f: f64,
    pub min_air_temp_f: f64,
    pub max_bridge_ice_risk_pct: u8,
    pub max_road_ice_risk_pct: u8,
    pub bridge_freezes_before_road: bool,
    pub first_bridge_freeze_idx: Option<usize>,
    pub first_road_freeze_idx: Option<usize>,
    pub headline_status: String,
}

#[inline]
fn f_to_k(tf: f64) -> f64 {
    (tf - 32.0) * (5.0 / 9.0) + 273.15
}

#[inline]
fn k_to_f(tk: f64) -> f64 {
    (tk - 273.15) * (9.0 / 5.0) + 32.0
}

/// Arkansas 64-cm seasonal deep-soil temperature (`K`) anchored to USDA SCAN / Arkansas climatology:
/// Annual mean `T_ann` ranges from `~63.5°F` along the LA border (`33.0°N`) to `~57.5°F` in the
/// northern Ozarks (`36.5°N`), adjusted for elevation (`-3.2°F / 1,000 ft`), with a damped (`~13.5°F`
/// amplitude at 64 cm vs `~22°F` at surface) annual harmonic peaking ~Aug 17 (`DOY 229`, 33-day soil phase lag).
pub fn arkansas_deep_soil_temp_k(lat: f64, elev_ft: f64, doy: u32, recent_air_mean_f: Option<f64>) -> f64 {
    let lat_c = lat.clamp(31.5, 38.0);
    let elev_c = elev_ft.clamp(50.0, 2900.0);
    let t_ann_f = 63.8 - (lat_c - 33.0) * 1.72 - ((elev_c - 250.0).max(0.0) / 1000.0) * 3.1;
    let phase = 2.0 * std::f64::consts::PI * ((doy as f64 - 229.0) / 365.25);
    let climo_deep_f = t_ann_f + 13.8 * phase.cos();
    let blended_f = match recent_air_mean_f.filter(|v| v.is_finite()) {
        // 22% coupling to multi-day synoptic air anomaly captures unseasonable 5-day warm/Arctic spells at 40-64 cm
        Some(ra) => 0.78 * climo_deep_f + 0.22 * ra.clamp(t_ann_f - 28.0, t_ann_f + 28.0),
        None => climo_deep_f,
    };
    f_to_k(blended_f)
}

/// Exact NOAA solar elevation angle (`sin(alpha) >= 0`) at `(lat, lon)` and `dt_utc`.
fn solar_sin_elevation(lat_deg: f64, lon_deg: f64, dt_utc: DateTime<Utc>) -> f64 {
    let doy = dt_utc.ordinal() as f64;
    let frac_hr = dt_utc.hour() as f64 + (dt_utc.minute() as f64) / 60.0 + (dt_utc.second() as f64) / 3600.0;
    let gamma = 2.0 * std::f64::consts::PI / 365.25 * (doy - 1.0 + (frac_hr - 12.0) / 24.0);
    let decl = 0.006918 - 0.399912 * gamma.cos() + 0.070257 * gamma.sin()
        - 0.006758 * (2.0 * gamma).cos()
        + 0.000907 * (2.0 * gamma).sin()
        - 0.002697 * (3.0 * gamma).cos()
        + 0.00148 * (3.0 * gamma).sin();
    let eqtime = 229.18
        * (0.000075 + 0.001868 * gamma.cos()
            - 0.032077 * gamma.sin()
            - 0.014615 * (2.0 * gamma).cos()
            - 0.040849 * (2.0 * gamma).sin());
    let tst = frac_hr * 60.0 + eqtime + 4.0 * lon_deg;
    let ha = (tst / 4.0 - 180.0).to_radians();
    let lat_r = lat_deg.to_radians();
    (lat_r.sin() * decl.sin() + lat_r.cos() * decl.cos() * ha.cos()).clamp(-1.0, 1.0)
}

/// Downwelling shortwave (`W/m^2`) and longwave (`W/m^2`) radiation from Kasten & Czeplak (1980)
/// and Prata (1996) clear-sky vapor-emissivity + cloud infrared enhancement.
fn radiation_fluxes_wm2(
    lat: f64,
    lon: f64,
    dt_utc: DateTime<Utc>,
    air_k: f64,
    dew_k: f64,
    cloud_pct: f64,
) -> (f64, f64) {
    let cld = (cloud_pct / 100.0).clamp(0.0, 1.0);
    let sin_el = solar_sin_elevation(lat, lon, dt_utc);
    let sw_down = if sin_el > 0.015 {
        // Clear-sky atmospheric transmittance including Rayleigh/water-vapor path length
        let tau_clr = (0.77 - 0.038 / sin_el.max(0.08)).clamp(0.25, 0.80);
        let s_clr = 1_361.0 * sin_el * tau_clr;
        // Kasten & Czeplak (1980) cloud attenuation
        let tau_cld = (1.0 - 0.73 * cld.powf(3.2)).clamp(0.18, 1.0);
        s_clr * tau_cld
    } else {
        0.0
    };

    // Prata (1996) precipitable water parameter u = 46.5 * (e_hPa / T_a)
    let td_c = (dew_k - 273.15).clamp(-60.0, 40.0);
    let e_hpa = 6.112 * ((17.67 * td_c) / (td_c + 243.5)).exp();
    let w_prata = (46.5 * (e_hpa / air_k.max(200.0))).clamp(0.02, 6.0);
    let eps_clr = (1.0 - (1.0 + w_prata) * (-(1.2 + 3.0 * w_prata).sqrt()).exp()).clamp(0.64, 0.92);
    // Low/mid cloud deck boosts effective sky infrared emissivity strongly toward ~0.97
    let eps_eff = (eps_clr + (1.0 - eps_clr) * 0.88 * cld.powf(1.55)).clamp(0.64, 0.985);
    let lw_down = eps_eff * SIGMA_SB * air_k.powi(4);
    (sw_down, lw_down)
}

/// Solves `A * x = d` for an `n`-node tridiagonal system (`sub[1..n]`, `diag[0..n]`, `sup[0..n-1]`).
fn solve_tridiagonal(sub: &[f64], diag: &mut [f64], sup: &[f64], rhs: &mut [f64]) {
    let n = diag.len();
    for i in 1..n {
        let w = sub[i] / diag[i - 1];
        diag[i] -= w * sup[i - 1];
        rhs[i] -= w * rhs[i - 1];
    }
    rhs[n - 1] /= diag[n - 1];
    for i in (0..n - 1).rev() {
        rhs[i] = (rhs[i] - sup[i] * rhs[i + 1]) / diag[i];
    }
}

/// Advances a 1D multi-layer column by one Crank-Nicolson step `dt` (seconds) with linearized
/// top energy balance (`G_top = F0 - h_eff * T_0`) and either:
///   - `bottom_air_Robin`: `Some((h_bot, t_bot_env))` for an elevated bridge deck (`-k dT/dz = h_bot*(T_{N-1} - T_env)`), or
///   - `None` with fixed Dirichlet deep-soil reservoir `t_deep_k` at node `N-1` for highway roadbed.
#[allow(clippy::too_many_arguments)]
fn step_column_crank_nicolson(
    temps: &mut [f64],
    z: &[f64],
    k_cond: &[f64],
    c_vol: &[f64],
    dt: f64,
    sw_abs: f64,
    lw_down: f64,
    emissivity: f64,
    h_conv_top: f64,
    air_k: f64,
    dew_k: f64,
    rain_flux_wm2: f64,
    liquid_mm: &mut f64,
    ice_mm: &mut f64,
    wet_precip_mm_step: f64,
    is_frozen_precip: bool,
    bottom_robin: Option<(f64, f64)>,
    t_deep_k: f64,
) {
    let n = temps.len();
    let ts = temps[0].clamp(220.0, 345.0);

    // Linearize outgoing longwave around current surface temperature Ts:
    // eps * sigma * T^4 ≈ eps * sigma * Ts^4 + 4 * eps * sigma * Ts^3 * (T - Ts)
    let h_rad = 4.0 * emissivity * SIGMA_SB * ts.powi(3);
    let lw_const = emissivity * lw_down + 3.0 * emissivity * SIGMA_SB * ts.powi(4);

    // Dew/frost latent deposition heating when surface drops below dewpoint (`Ts < Td`),
    // or evaporative cooling when wet pavement is warmer than wet-bulb/dewpoint.
    let q_latent = if ts < dew_k {
        let dep_rate = (dew_k - ts).min(6.0) * 2.2;
        if ts <= 273.15 {
            *ice_mm = (*ice_mm + 0.002 * (dt / 300.0)).min(10.0);
        } else {
            *liquid_mm = (*liquid_mm + 0.002 * (dt / 300.0)).min(4.0);
        }
        dep_rate
    } else if (*liquid_mm + *ice_mm) > 0.01 || wet_precip_mm_step > 0.0 {
        -((ts - dew_k).clamp(0.0, 10.0) * 3.0 * (h_conv_top / 15.0).clamp(0.4, 2.0))
    } else {
        0.0
    };

    // Road crown drainage caps standing liquid water film at ~1.5 mm while glaze ice accumulates
    if is_frozen_precip && ts <= 273.15 {
        // Supercooled freezing rain / sleet / snow hitting sub-freezing pavement
        *liquid_mm = (*liquid_mm + wet_precip_mm_step).clamp(0.0, 1.5);
    } else {
        *liquid_mm = (*liquid_mm + wet_precip_mm_step - 0.020 * (dt / 300.0)).clamp(0.0, 1.5);
    }

    let f0_top = sw_abs + lw_const + h_conv_top * air_k + q_latent + rain_flux_wm2;
    let h_eff_top = h_conv_top + h_rad;

    let mut sub = vec![0.0_f64; n];
    let mut diag = vec![0.0_f64; n];
    let mut sup = vec![0.0_f64; n];
    let mut rhs = vec![0.0_f64; n];

    // Top surface half-cell control volume `[0, dz_0 / 2]`
    let dz0 = z[1] - z[0];
    let cap0 = 0.5 * c_vol[0] * dz0 / dt;
    let g0 = k_cond[0] / dz0;
    diag[0] = cap0 + 0.5 * (g0 + h_eff_top);
    sup[0] = -0.5 * g0;
    rhs[0] = cap0 * temps[0] - 0.5 * g0 * (temps[0] - temps[1]) + f0_top - 0.5 * h_eff_top * temps[0];

    // Interior nodes `1 .. n-1`
    for i in 1..n - 1 {
        let dz_m = z[i] - z[i - 1];
        let dz_p = z[i + 1] - z[i];
        let dz_c = 0.5 * (dz_m + dz_p);
        let cap = c_vol[i] * dz_c / dt;
        let gm = 0.5 * (k_cond[i - 1] + k_cond[i]) / dz_m;
        let gp = 0.5 * (k_cond[i] + k_cond[i + 1]) / dz_p;

        sub[i] = -0.5 * gm;
        diag[i] = cap + 0.5 * (gm + gp);
        sup[i] = -0.5 * gp;
        rhs[i] = cap * temps[i] + 0.5 * gm * (temps[i - 1] - temps[i]) + 0.5 * gp * (temps[i + 1] - temps[i]);
    }

    // Bottom node `n - 1`
    if let Some((h_bot, t_bot_env)) = bottom_robin {
        // Elevated concrete bridge underside exposed to air + ground-view infrared exchange
        let dzn = z[n - 1] - z[n - 2];
        let capn = 0.5 * c_vol[n - 1] * dzn / dt;
        let gn = k_cond[n - 1] / dzn;
        sub[n - 1] = -0.5 * gn;
        diag[n - 1] = capn + 0.5 * (gn + h_bot);
        rhs[n - 1] = capn * temps[n - 1] + 0.5 * gn * (temps[n - 2] - temps[n - 1])
            + h_bot * t_bot_env
            - 0.5 * h_bot * temps[n - 1];
    } else {
        // Highway roadbed coupled to seasonal deep-soil thermal reservoir at 0.64 m
        sub[n - 1] = 0.0;
        diag[n - 1] = 1.0;
        rhs[n - 1] = t_deep_k;
    }

    solve_tridiagonal(&sub, &mut diag, &sup, &mut rhs);

    // Strict energy-conserving Stefan phase-change buffer at 273.15 K (0°C / 32.0°F):
    //   - When surface cools below 273.15 K with liquid film > 0, freezing `dm` kg/m² (1 mm = 1 kg/m²)
    //     releases `dm * L_f` J/m² into top control volume `cap0_j` and converts `liquid_mm -> ice_mm`.
    //   - When surface warms above 273.15 K with ice > 0, melting `dm` absorbs `dm * L_f` and converts `ice_mm -> liquid_mm`.
    let cap0_j = 0.5 * c_vol[0] * dz0;
    if rhs[0] < 273.15 && *liquid_mm > 1e-4 {
        let deficit_j = (273.15 - rhs[0]) * cap0_j;
        let max_freeze_mm = (deficit_j / LATENT_FUSION_J_KG).min(*liquid_mm);
        *liquid_mm -= max_freeze_mm;
        *ice_mm = (*ice_mm + max_freeze_mm).min(25.0);
        rhs[0] += (max_freeze_mm * LATENT_FUSION_J_KG) / cap0_j;
    } else if rhs[0] > 273.15 && *ice_mm > 1e-4 {
        let surplus_j = (rhs[0] - 273.15) * cap0_j;
        let max_melt_mm = (surplus_j / LATENT_FUSION_J_KG).min(*ice_mm);
        *ice_mm -= max_melt_mm;
        *liquid_mm = (*liquid_mm + max_melt_mm).min(1.8);
        rhs[0] -= (max_melt_mm * LATENT_FUSION_J_KG) / cap0_j;
    }

    for i in 0..n {
        temps[i] = if rhs[i].is_finite() {
            rhs[i].clamp(225.0, 348.0)
        } else {
            temps[i].clamp(225.0, 348.0)
        };
    }
}

/// Solves continuous hourly Bridge-Deck and Highway Asphalt Roadbed temperature trajectories across
/// a sequence of `RoadForcingHour` steps (typically spun up from `start_idx.saturating_sub(12)` so
/// Hour 0 already carries 12 hours of thermal memory!).
pub fn solve_bridge_and_road_series(
    lat: f64,
    lon: f64,
    elev_ft: f64,
    forcings: &[RoadForcingHour],
) -> Vec<RoadWeatherHour> {
    if forcings.is_empty() {
        return Vec::new();
    }

    let first = &forcings[0];
    let safe_lat = if lat.is_finite() { lat } else { 34.75 };
    let safe_lon = if lon.is_finite() { lon } else { -92.29 };
    let safe_elev = if elev_ft.is_finite() { elev_ft } else { 300.0 };
    let first_air_f = if first.air_temp_f.is_finite() {
        first.air_temp_f.clamp(-45.0, 130.0)
    } else {
        45.0
    };
    // Anchor deep soil strictly to seasonal climatology + gentle pre-frontal initial air state
    // (never future post-frontal temperatures, which haven't penetrated 56 cm into the earth yet!).
    let pre_air_f = Some(first_air_f);
    let mut t_deep_k = arkansas_deep_soil_temp_k(safe_lat, safe_elev, first.valid_utc.ordinal(), pre_air_f);

    // 1. Elevated AASHTO 7-inch (`0.18 m`) Steel-Reinforced Concrete Bridge Deck (7 stretched nodes, 1.5 cm skin)
    let z_bridge: [f64; 7] = [0.00, 0.015, 0.040, 0.075, 0.110, 0.145, 0.180];
    let k_bridge: [f64; 7] = [2.10; 7];
    let c_bridge: [f64; 7] = [2.02e6; 7];
    let init_air_k = f_to_k(first_air_f);
    let mut bridge_k = [init_air_k; 7];

    // 2. Highway Asphalt Roadbed (`0.56 m` 3-layer composite, 9 stretched nodes matching 1.5 cm surface skin)
    let z_road: [f64; 9] = [0.00, 0.015, 0.040, 0.085, 0.14, 0.22, 0.32, 0.43, 0.56];
    // Nodes 0..=3: Compacted Highway Asphalt (`k=1.65`); Nodes 4..=5: Moist Crushed Aggregate Base (`k=2.20`);
    // Nodes 6..=8: Arkansas Clay/Loam Subgrade (`k=2.10`, `C=2.50e6` — Crevier & Delage 2001 Table 1).
    let k_road: [f64; 9] = [1.65, 1.65, 1.70, 1.80, 2.20, 2.20, 2.10, 2.10, 2.10];
    let c_road: [f64; 9] = [2.15e6, 2.15e6, 2.18e6, 2.22e6, 2.42e6, 2.45e6, 2.50e6, 2.50e6, 2.50e6];
    let mut road_k = [0.0_f64; 9];
    for i in 0..9 {
        let frac = (z_road[i] / 0.56).powf(0.48);
        road_k[i] = init_air_k * (1.0 - frac) + t_deep_k * frac;
    }

    let mut bridge_liq_mm = 0.0_f64;
    let mut bridge_ice_mm = 0.0_f64;
    let mut road_liq_mm = 0.0_f64;
    let mut road_ice_mm = 0.0_f64;
    let dt_sub = 3600.0 / SUBSTEPS_PER_HOUR as f64;
    let mut out = Vec::with_capacity(forcings.len());

    let clean_f = |f: &RoadForcingHour| -> (f64, f64, f64, f64, f64, f64, f64) {
        let tf = if f.air_temp_f.is_finite() { f.air_temp_f.clamp(-45.0, 130.0) } else { first_air_f };
        let df = if f.dewpoint_f.is_finite() { f.dewpoint_f.clamp(-55.0, tf) } else { (tf - 4.0).min(tf) };
        let wf = if f.wind_mph.is_finite() { f.wind_mph.max(0.0) } else { 5.0 };
        let cf = if f.cloud_pct.is_finite() { f.cloud_pct.clamp(0.0, 100.0) } else { 40.0 };
        let pf = if f.precip_in.is_finite() { f.precip_in.max(0.0) } else { 0.0 };
        let popf = if f.pop_pct.is_finite() { f.pop_pct.clamp(0.0, 100.0) } else { 0.0 };
        let sf = if f.snow_cover_in.is_finite() { f.snow_cover_in.max(0.0) } else { 0.0 };
        (tf, df, wf, cf, pf, popf, sf)
    };

    for (idx, h) in forcings.iter().enumerate() {
        if idx > 0 && h.valid_utc.hour() == 0 {
            t_deep_k = arkansas_deep_soil_temp_k(safe_lat, safe_elev, h.valid_utc.ordinal(), pre_air_f);
        }
        let (cur_tf, cur_df, cur_wf, cur_cf, cur_pf, cur_popf, cur_sf) = clean_f(h);
        let (prev_tf, prev_df) = if idx > 0 {
            let (ptf, pdf, _, _, _, _, _) = clean_f(&forcings[idx - 1]);
            (ptf, pdf)
        } else {
            (cur_tf, cur_df)
        };
        let prev_air_k = f_to_k(prev_tf);
        let cur_air_k = f_to_k(cur_tf);
        let prev_dew_k = f_to_k(prev_df);
        let cur_dew_k = f_to_k(cur_df);

        let wind_ms = (cur_wf * 0.44704).clamp(0.0, 40.0);
        // Bulk aerodynamic sensible transfer coefficient: grade-level road vs elevated windy overpass deck
        let v_road = 0.85 * wind_ms + 0.8;
        let v_bridge = 1.28 * wind_ms + 1.1;
        let h_conv_road = (RHO_CP_AIR * 0.0024 * v_road).clamp(3.6, 85.0);
        let h_conv_bridge_top = (RHO_CP_AIR * 0.0035 * v_bridge).clamp(4.8, 125.0);
        // Underside of elevated bridge deck: convective air flow under girders + ground-view IR exchange
        let h_conv_bridge_bot = (RHO_CP_AIR * 0.0030 * (0.92 * v_bridge + 0.6) + 3.4).clamp(6.5, 110.0);

        let precip_mm_hr = (cur_pf * 25.4).clamp(0.0, 120.0);
        let precip_mm_step = precip_mm_hr / SUBSTEPS_PER_HOUR as f64;
        let snow_frac = (cur_sf / 1.5).clamp(0.0, 1.0);
        let albedo_bridge = 0.25 * (1.0 - snow_frac) + 0.62 * snow_frac;
        let albedo_road = 0.12 * (1.0 - snow_frac) + 0.58 * snow_frac;

        for s in 0..SUBSTEPS_PER_HOUR {
            let frac = (s as f64 + 0.5) / SUBSTEPS_PER_HOUR as f64;
            let sub_air_k = prev_air_k + frac * (cur_air_k - prev_air_k);
            let sub_dew_k = prev_dew_k + frac * (cur_dew_k - prev_dew_k);
            let sub_utc = h.valid_utc - chrono::Duration::seconds(((1.0 - frac) * 3600.0) as i64);
            let (sw_down, lw_down) =
                radiation_fluxes_wm2(safe_lat, safe_lon, sub_utc, sub_air_k, sub_dew_k, cur_cf);

            // Sensible heat carried by falling hydrometeors: liquid/supercooled rain arrives >= ~31.1°F (272.65 K)
            // from the elevated warm nose (`c_w = 4,184`), whereas frozen hydrometeors carry ice heat capacity (`2,090`).
            let (rain_temp_k, cp_precip) = if h.is_frozen_precip && sub_air_k < 271.15 {
                (0.5 * (sub_air_k + sub_dew_k), 2_090.0)
            } else {
                ((0.5 * (sub_air_k + sub_dew_k)).max(272.65), 4_184.0)
            };
            let rain_c_flux = (precip_mm_hr / 3600.0) * cp_precip; // W m^-2 K^-1
            let rain_flux_bridge = rain_c_flux * (rain_temp_k - bridge_k[0]);
            let rain_flux_road = rain_c_flux * (rain_temp_k - road_k[0]);

            // Underside environment is 92% ambient air flowing beneath the overpass + 8% ground IR view
            let t_bot_env = 0.92 * sub_air_k + 0.08 * (0.5 * (sub_air_k + t_deep_k));

            step_column_crank_nicolson(
                &mut bridge_k,
                &z_bridge,
                &k_bridge,
                &c_bridge,
                dt_sub,
                (1.0 - albedo_bridge) * sw_down,
                lw_down,
                0.94,
                h_conv_bridge_top,
                sub_air_k,
                sub_dew_k,
                rain_flux_bridge,
                &mut bridge_liq_mm,
                &mut bridge_ice_mm,
                precip_mm_step,
                h.is_frozen_precip,
                Some((h_conv_bridge_bot, t_bot_env)),
                t_deep_k,
            );

            step_column_crank_nicolson(
                &mut road_k,
                &z_road,
                &k_road,
                &c_road,
                dt_sub,
                (1.0 - albedo_road) * sw_down,
                lw_down,
                0.95,
                h_conv_road,
                sub_air_k,
                sub_dew_k,
                rain_flux_road,
                &mut road_liq_mm,
                &mut road_ice_mm,
                precip_mm_step,
                h.is_frozen_precip,
                None,
                t_deep_k,
            );
        }

        let bridge_film_mm = bridge_liq_mm + bridge_ice_mm;
        let road_film_mm = road_liq_mm + road_ice_mm;

        let bridge_f = (k_to_f(bridge_k[0]) * 10.0).round() / 10.0;
        let road_f = (k_to_f(road_k[0]) * 10.0).round() / 10.0;
        let dew_f = cur_df;

        let has_moisture = cur_pf >= 0.005
            || cur_popf >= 25.0
            || bridge_film_mm >= 0.08
            || h.is_freezing_fog
            || (bridge_f <= 32.0 && (bridge_f - dew_f) <= 1.2 && cur_wf <= 10.0);

        let bridge_frost_rime = bridge_f <= 32.0
            && (h.is_freezing_fog || ((bridge_f - dew_f) <= 1.0 && cur_pf < 0.01 && cur_cf <= 55.0));

        let calc_ice_risk = |surf_f: f64, film_mm: f64| -> u8 {
            if surf_f > 33.2 {
                return 0;
            }
            let thermal_factor = ((33.2 - surf_f) / 3.2).clamp(0.0, 1.0);
            let moisture_factor = if cur_pf >= 0.03 || (h.is_frozen_precip && cur_popf >= 40.0) {
                0.95
            } else if cur_pf >= 0.005 || cur_popf >= 35.0 || film_mm >= 0.15 {
                0.78
            } else if h.is_freezing_fog {
                0.82
            } else if (surf_f - dew_f) <= 1.0 {
                0.52 // Hoarfrost / black-ice condensation risk
            } else if cur_popf >= 15.0 || film_mm >= 0.05 {
                0.35
            } else {
                0.0
            };
            (thermal_factor * moisture_factor * 100.0).round().clamp(0.0, 98.0) as u8
        };

        let bridge_ice_risk_pct = calc_ice_risk(bridge_f, bridge_film_mm);
        let road_ice_risk_pct = calc_ice_risk(road_f, road_film_mm);

        // Couple METRo pavement temperature directly into FRAM road/bridge glaze efficiency:
        //   - Surf >= 33.5°F: pavement melts falling freezing rain -> 0.0x road glaze
        //   - Surf == 32.0°F: partial latent-heat runoff -> 0.55x
        //   - Surf <= 28.5°F: cold sub-freezing deck locks 100-115% of supercooled droplets on contact!
        let fram_eff = |surf_f: f64| -> f64 {
            if surf_f >= 33.5 {
                0.0
            } else if surf_f <= 28.5 {
                1.12
            } else {
                ((33.5 - surf_f) / 5.0 * 1.12).clamp(0.0, 1.12)
            }
        };

        let pavement_state = if bridge_ice_risk_pct >= 45 && road_ice_risk_pct >= 45 {
            "Bridge & Road Icing".to_string()
        } else if bridge_ice_risk_pct >= 35 && road_ice_risk_pct < 35 {
            if bridge_frost_rime && cur_pf < 0.01 {
                "Bridge Frost/Rime".to_string()
            } else {
                "Bridge Ice Risk".to_string()
            }
        } else if bridge_frost_rime {
            "Bridge Frost/Rime".to_string()
        } else if has_moisture && (cur_pf >= 0.01 || bridge_film_mm >= 0.12) {
            "Wet".to_string()
        } else {
            "Dry".to_string()
        };

        out.push(RoadWeatherHour {
            bridge_temp_f: bridge_f,
            road_temp_f: road_f,
            bridge_ice_risk_pct,
            road_ice_risk_pct,
            bridge_frost_rime,
            pavement_state,
            fram_bridge_eff_mult: (fram_eff(bridge_f) * 100.0).round() / 100.0,
            fram_road_eff_mult: (fram_eff(road_f) * 100.0).round() / 100.0,
        });
    }

    out
}

/// Summarizes a forecast window (`0..24h` or `0..36h`) of solved bridge & roadbed temperatures.
pub fn summarize_road_weather(
    forcings: &[RoadForcingHour],
    solved: &[RoadWeatherHour],
) -> RoadWeatherSummary {
    if forcings.is_empty() || solved.is_empty() {
        return RoadWeatherSummary::default();
    }
    let n = forcings.len().min(solved.len());
    let mut min_b = f64::INFINITY;
    let mut min_r = f64::INFINITY;
    let mut min_a = f64::INFINITY;
    let mut max_bi = 0u8;
    let mut max_ri = 0u8;
    let mut first_b: Option<usize> = None;
    let mut first_r: Option<usize> = None;

    for i in 0..n {
        let s = &solved[i];
        let f = &forcings[i];
        if !s.bridge_temp_f.is_finite() || !s.road_temp_f.is_finite() {
            continue;
        }
        min_b = min_b.min(s.bridge_temp_f);
        min_r = min_r.min(s.road_temp_f);
        if f.air_temp_f.is_finite() {
            min_a = min_a.min(f.air_temp_f);
        }
        max_bi = max_bi.max(s.bridge_ice_risk_pct);
        max_ri = max_ri.max(s.road_ice_risk_pct);
        if first_b.is_none() && s.bridge_temp_f <= 32.0 && s.bridge_ice_risk_pct >= 25 {
            first_b = Some(i);
        }
        if first_r.is_none() && s.road_temp_f <= 32.0 && s.road_ice_risk_pct >= 25 {
            first_r = Some(i);
        }
    }
    if !min_b.is_finite() || !min_r.is_finite() {
        return RoadWeatherSummary::default();
    }
    if !min_a.is_finite() {
        min_a = min_b;
    }

    let bridge_freezes_before_road = match (first_b, first_r) {
        (Some(_), None) => true,
        (Some(bi), Some(ri)) => bi < ri,
        _ => min_b <= 32.0 && min_r > 32.5,
    };

    let headline_status = if max_bi >= 50 && max_ri >= 50 {
        format!(
            "Elevated bridges ({:.0}°F) & highway roadbeds ({:.0}°F) sub-freezing with active icing risk",
            min_b, min_r
        )
    } else if max_bi >= 30 && max_ri < 30 {
        format!(
            "Bridge-before-road icing window: elevated decks drop to {:.0}°F while roadbeds hold near {:.0}°F",
            min_b, min_r
        )
    } else if min_b <= 32.0 {
        format!(
            "Dry sub-freezing pavement overnight (bridge min {:.0}°F, roadbed min {:.0}°F)",
            min_b, min_r
        )
    } else {
        format!(
            "All bridges ({:.0}°F min) & roadways ({:.0}°F min) remain safely above freezing",
            min_b, min_r
        )
    };

    RoadWeatherSummary {
        min_bridge_temp_f: (min_b * 10.0).round() / 10.0,
        min_road_temp_f: (min_r * 10.0).round() / 10.0,
        min_air_temp_f: (min_a * 10.0).round() / 10.0,
        max_bridge_ice_risk_pct: max_bi,
        max_road_ice_risk_pct: max_ri,
        bridge_freezes_before_road,
        first_bridge_freeze_idx: first_b,
        first_road_freeze_idx: first_r,
        headline_status,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn metro_solver_captures_arctic_front_bridge_freezes_before_road() {
        // Historical Arkansas Arctic Cold-Front Benchmark (e.g., warm 54°F afternoon -> sharp 25°F wet frontal plunge):
        // Warm Arkansas soil reservoir (~49°F in Jan at Little Rock) keeps highway asphalt above 32°F for hours,
        // while elevated I-40 / I-30 concrete bridge decks cool rapidly from both top & bottom faces below 32°F!
        let base_utc = Utc.with_ymd_and_hms(2026, 1, 18, 18, 0, 0).unwrap(); // Noon CT
        let mut forcings = Vec::new();
        for h in 0..18 {
            let air_f = if h < 6 {
                54.0 - h as f64 * 1.0 // Mild 49..54°F pre-frontal afternoon
            } else {
                // Sharp Arctic frontal passage at 6 PM CT dropping 48°F -> 24°F with post-frontal drizzle/freezing rain
                (48.0 - (h - 5) as f64 * 3.5).max(24.0)
            };
            let is_post_front = h >= 6;
            forcings.push(RoadForcingHour {
                valid_utc: base_utc + chrono::Duration::hours(h as i64),
                air_temp_f: air_f,
                dewpoint_f: air_f - 2.0,
                wind_mph: if is_post_front { 18.0 } else { 8.0 },
                cloud_pct: if is_post_front { 95.0 } else { 65.0 },
                precip_in: if (6..=13).contains(&h) { 0.04 } else { 0.0 },
                pop_pct: if (6..=13).contains(&h) { 80.0 } else { 10.0 },
                is_frozen_precip: air_f <= 32.0,
                is_freezing_fog: false,
                snow_cover_in: 0.0,
            });
        }

        let solved = solve_bridge_and_road_series(34.7465, -92.2896, 265.0, &forcings);
        let summary = summarize_road_weather(&forcings, &solved);

        assert!(
            summary.bridge_freezes_before_road,
            "Bridge must freeze ahead of warm-subgrade highway asphalt during sharp Arkansas Arctic cold front"
        );
        let b_idx = summary.first_bridge_freeze_idx.expect("bridge freezes");
        if let Some(r_idx) = summary.first_road_freeze_idx {
            assert!(
                b_idx + 2 <= r_idx,
                "Bridge should freeze >=2 hours before highway roadbed (bridge idx={}, road idx={})",
                b_idx,
                r_idx
            );
        }
        // Check marginal hour right after air hits ~27°F (h=11): bridge <= 32°F while roadbed is still > 33°F!
        assert!(
            solved[11].bridge_temp_f <= 32.0 && solved[11].road_temp_f >= 33.0,
            "At +5h post-front (air={:.1}°F), expected bridge<=32°F & road>=33°F, got bridge={:.1}°F road={:.1}°F",
            forcings[11].air_temp_f,
            solved[11].bridge_temp_f,
            solved[11].road_temp_f
        );
    }

    #[test]
    fn metro_solver_captures_clear_radiative_night_subfreezing_bridge_at_34f_air() {
        // Classic Ozarks / River Valley clear calm night: 2m ASOS shelter air stays at 33.8°F,
        // but clear-sky longwave emission cools elevated concrete bridge deck below 31.0°F (frost/rime risk)!
        let base_utc = Utc.with_ymd_and_hms(2026, 1, 22, 0, 0, 0).unwrap(); // 6 PM CT -> 6 AM CT
        let mut forcings = Vec::new();
        for h in 0..13 {
            let air_f = (41.0 - h as f64 * 0.7).max(33.8);
            forcings.push(RoadForcingHour {
                valid_utc: base_utc + chrono::Duration::hours(h as i64),
                air_temp_f: air_f,
                dewpoint_f: 32.8_f64.min(air_f - 0.5),
                wind_mph: 2.0,
                cloud_pct: 5.0,
                precip_in: 0.0,
                pop_pct: 0.0,
                is_frozen_precip: false,
                is_freezing_fog: false,
                snow_cover_in: 0.0,
            });
        }
        let solved = solve_bridge_and_road_series(36.0626, -94.1574, 1280.0, &forcings);
        let dawn = solved.last().unwrap();
        assert!(
            dawn.bridge_temp_f <= 31.5,
            "Clear calm 33.8°F night must radiatively cool bridge deck below 31.5°F, got {:.1}°F",
            dawn.bridge_temp_f
        );
        assert!(
            dawn.bridge_frost_rime || dawn.bridge_ice_risk_pct >= 25,
            "Radiatively sub-freezing moist bridge deck must flag frost/ice risk"
        );
    }

    #[test]
    fn metro_solver_captures_daytime_solar_melting_at_29f_air() {
        // Post-storm sunny Arkansas afternoon at 29°F air temp: dark asphalt absorbs ~550 W/m² solar insolation
        // and climbs well above 38°F (melting road ice!), whereas nighttime stays frozen.
        let base_utc = Utc.with_ymd_and_hms(2026, 2, 5, 12, 0, 0).unwrap(); // 6 AM CT -> 3 PM CT
        let mut forcings = Vec::new();
        for h in 0..10 {
            let air_f = 22.0 + (h as f64) * 0.85; // 22°F at dawn -> 29.6°F at 3 PM CT
            forcings.push(RoadForcingHour {
                valid_utc: base_utc + chrono::Duration::hours(h as i64),
                air_temp_f: air_f,
                dewpoint_f: 16.0,
                wind_mph: 6.0,
                cloud_pct: 8.0,
                precip_in: 0.0,
                pop_pct: 0.0,
                is_frozen_precip: false,
                is_freezing_fog: false,
                snow_cover_in: 0.0,
            });
        }
        let solved = solve_bridge_and_road_series(34.7465, -92.2896, 265.0, &forcings);
        let peak_road_f = solved.iter().map(|s| s.road_temp_f).fold(-99.0_f64, f64::max);
        assert!(
            peak_road_f >= 38.0,
            "Sunny February afternoon at ~29°F air must warm dark Arkansas asphalt >=38°F, got {:.1}°F",
            peak_road_f
        );
        assert_eq!(solved.last().unwrap().fram_road_eff_mult, 0.0);
    }

    #[test]
    fn metro_solver_sanitizes_nan_inputs_without_poisoning_json() {
        let base_utc = Utc.with_ymd_and_hms(2026, 1, 18, 3, 0, 0).unwrap();
        let forcings = vec![
            RoadForcingHour {
                valid_utc: base_utc,
                air_temp_f: f64::NAN,
                dewpoint_f: f64::NAN,
                wind_mph: f64::NAN,
                cloud_pct: f64::NAN,
                precip_in: f64::NAN,
                pop_pct: f64::NAN,
                is_frozen_precip: false,
                is_freezing_fog: false,
                snow_cover_in: f64::NAN,
            },
            RoadForcingHour {
                valid_utc: base_utc + chrono::Duration::hours(1),
                air_temp_f: 31.0,
                dewpoint_f: 30.0,
                wind_mph: 4.0,
                cloud_pct: 10.0,
                precip_in: 0.02,
                pop_pct: 55.0,
                is_frozen_precip: true,
                is_freezing_fog: false,
                snow_cover_in: 0.0,
            },
        ];
        let solved = solve_bridge_and_road_series(f64::NAN, f64::NAN, f64::NAN, &forcings);
        assert_eq!(solved.len(), 2);
        assert!(solved.iter().all(|s| s.bridge_temp_f.is_finite() && s.road_temp_f.is_finite()));
        let summary = summarize_road_weather(&forcings, &solved);
        assert!(summary.min_bridge_temp_f.is_finite() && summary.min_road_temp_f.is_finite());
        assert!(serde_json::to_string(&summary).is_ok());
    }
}
