//! 100% Offline Topographic Elevation & Cold-Air Drainage (TPI) Engine for Arkansas microclimates.
//! Zero runtime API calls, zero quota, <1 microsecond lookup in RAM.
//!
//! Uses `backend-rs/data/ar_dem_grid.bin` — a compact 690 KB public-domain 1 km USGS 3DEP / SRTM
//! Digital Elevation Model covering all of Arkansas + 50-mile buffer (32.20°N–37.30°N, -95.60°W to -88.70°W).
//!
//! Solves two real Arkansas meteorological effects between weather stations:
//! 1. **Live Elevation Lapse Rate (`γ_live`):** Computed every 5 minutes directly from the live
//!    110+ station FAA ASOS/AWOS mesh — automatically captures daytime cooling with elevation
//!    (~ -3.5°F / 1,000 ft up the Ozarks/Ouachitas/Mount Magazine) AND nighttime/morning
//!    thermal-belt inversions (+4 to +12°F / 1,000 ft where ridges stay warmer than valleys).
//! 2. **Cold-Air Drainage / Hollow vs. Ridge Index (`CDI`):** Computed instantaneously from an 8-point
//!    ~2.2 km compass ring around every station and target town (`drain_drop_ft`, `tpi_ft`, `enclosed_sides`).
//!    During live measured inversions, prevents calm valley frost-pocket airports from artificially
//!    pulling nearby foothill ridges/terraces 5–8°F too cold while keeping enclosed Ozark hollows cold.

use crate::services::nws::DomainStationObs;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;
use tracing::{info, warn};

// 8-compass-point ring at ~2.2 km around any Arkansas coordinate (cos(34.7°) ≈ 0.822)
const RING_OFFSETS: [(f64, f64); 9] = [
    (0.0, 0.0),
    (0.020, 0.0),
    (-0.020, 0.0),
    (0.0, 0.024),
    (0.0, -0.024),
    (0.014, 0.017),
    (0.014, -0.017),
    (-0.014, 0.017),
    (-0.014, -0.017),
];

struct DemGrid {
    rows: usize,
    cols: usize,
    lat_min: f64,
    lon_min: f64,
    dlat: f64,
    dlon: f64,
    elev_ft: Vec<i16>,
}

impl DemGrid {
    fn load_from_path(path: &Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 32 || &bytes[0..4] != b"HDEM" {
            return None;
        }
        let rows = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
        let cols = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let lat_min = f32::from_le_bytes(bytes[16..20].try_into().ok()?) as f64;
        let lon_min = f32::from_le_bytes(bytes[20..24].try_into().ok()?) as f64;
        let dlat = f32::from_le_bytes(bytes[24..28].try_into().ok()?) as f64;
        let dlon = f32::from_le_bytes(bytes[28..32].try_into().ok()?) as f64;
        if rows < 2
            || cols < 2
            || !lat_min.is_finite()
            || !lon_min.is_finite()
            || !dlat.is_finite()
            || dlat <= 0.0
            || !dlon.is_finite()
            || dlon <= 0.0
        {
            return None;
        }
        let expected_cells = rows.checked_mul(cols)?;
        let expected_bytes = expected_cells.checked_mul(2)?.checked_add(32)?;
        if bytes.len() < expected_bytes {
            return None;
        }
        let mut elev_ft = Vec::with_capacity(expected_cells);
        for chunk in bytes[32..expected_bytes].chunks_exact(2) {
            elev_ft.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Some(Self {
            rows,
            cols,
            lat_min,
            lon_min,
            dlat,
            dlon,
            elev_ft,
        })
    }

    /// Bilinear interpolation of ground elevation in feet at any `(lat, lon)` inside the AR + 50mi grid.
    fn sample_ft(&self, lat: f64, lon: f64) -> Option<f64> {
        if !lat.is_finite() || !lon.is_finite() {
            return None;
        }
        let rf = (lat - self.lat_min) / self.dlat;
        let cf = (lon - self.lon_min) / self.dlon;
        if !rf.is_finite()
            || !cf.is_finite()
            || rf < 0.0
            || cf < 0.0
            || rf > (self.rows - 1) as f64
            || cf > (self.cols - 1) as f64
        {
            return None;
        }
        let r0 = (rf.floor() as usize).min(self.rows - 1);
        let c0 = (cf.floor() as usize).min(self.cols - 1);
        let r1 = (r0 + 1).min(self.rows - 1);
        let c1 = (c0 + 1).min(self.cols - 1);
        let dr = rf - r0 as f64;
        let dc = cf - c0 as f64;

        let v00 = self.elev_ft[r0 * self.cols + c0] as f64;
        let v01 = self.elev_ft[r0 * self.cols + c1] as f64;
        let v10 = self.elev_ft[r1 * self.cols + c0] as f64;
        let v11 = self.elev_ft[r1 * self.cols + c1] as f64;

        let top = v00 * (1.0 - dc) + v01 * dc;
        let bot = v10 * (1.0 - dc) + v11 * dc;
        Some(top * (1.0 - dr) + bot * dr)
    }
}

static DEM_GRID: OnceLock<Option<DemGrid>> = OnceLock::new();

/// Explicitly initializes the 1 km USGS Arkansas DEM grid at server startup from `cfg.data_dir`
/// BEFORE background station QC workers call `lookup_point_topo("data", ...)`, preventing OnceLock poisoning!
pub fn init_dem(data_dir: &str) {
    let _ = global_dem(data_dir);
}

fn global_dem(data_dir: &str) -> Option<&'static DemGrid> {
    DEM_GRID
        .get_or_init(|| {
            let candidates = [
                Path::new(data_dir).join("ar_dem_grid.bin"),
                Path::new("data/ar_dem_grid.bin").to_path_buf(),
                Path::new("backend-rs/data/ar_dem_grid.bin").to_path_buf(),
            ];
            for p in &candidates {
                if let Some(g) = DemGrid::load_from_path(p) {
                    info!(
                        "Loaded offline Arkansas 1km DEM grid ({}x{} cells) from {:?}",
                        g.rows, g.cols, p
                    );
                    return Some(g);
                }
            }
            warn!("Offline Arkansas DEM grid (ar_dem_grid.bin) not found; topographic adjustments disabled.");
            None
        })
        .as_ref()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopoProfile {
    pub elev_ft: f64,
    pub tpi_ft: f64,
    pub drain_drop_ft: f64,
    pub enclosed_sides: u8,
    pub terrain_class: String,
    /// Cold-drainage / thermal-belt index in `[-1.0, +1.0]`:
    /// `-1.0` = deep enclosed cold hollow, `0.0` = neutral plain, `+1.0` = exposed ridge/summit.
    pub cold_drainage_index: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveTopoRegime {
    /// Live measured statewide Arkansas vertical temperature gradient (°F per 1,000 ft).
    /// Negative = normal daytime cooling aloft; Positive = thermal-belt inversion (warmer higher up).
    pub lapse_f_per_1000ft: f64,
    /// Live measured temperature contrast (°F) between exposed/mixed stations and calm valley frost pools.
    /// Zero on windy or cloudy days; up to +8°F on clear, calm radiational inversion mornings.
    pub inversion_contrast_f: f64,
}

/// Pure function building a `TopoProfile` from 9 elevation readings in feet: `[center, 8 ring pts]`.
pub fn build_topo_profile_from_ring_ft(ring_ft: &[f64]) -> TopoProfile {
    let center = *ring_ft.first().unwrap_or(&300.0);
    let neighbors = if ring_ft.len() > 1 {
        &ring_ft[1..]
    } else {
        ring_ft
    };
    let n = neighbors.len().max(1) as f64;
    let ring_mean = neighbors.iter().sum::<f64>() / n;
    let ring_min = neighbors
        .iter()
        .copied()
        .fold(center, |acc, v| acc.min(v));
    let tpi_ft = center - ring_mean;
    let drain_drop_ft = center - ring_min;
    let enclosed_sides = neighbors
        .iter()
        .filter(|&&v| v >= center + 25.0)
        .count() as u8;

    let (terrain_class, cdi) = if enclosed_sides >= 6 && drain_drop_ft < 40.0 {
        ("Enclosed Hollow".to_string(), -0.85)
    } else if tpi_ft >= 35.0 && drain_drop_ft >= 75.0 {
        let bonus = ((drain_drop_ft - 75.0) / 300.0).clamp(0.0, 0.30);
        ("Ridge / Summit".to_string(), (0.70 + bonus).min(1.0))
    } else if drain_drop_ft >= 75.0 {
        let base = 0.35 + ((drain_drop_ft - 75.0) / 220.0).clamp(0.0, 0.45);
        ("Foothill Slope".to_string(), base.min(0.80))
    } else if drain_drop_ft < 45.0 && tpi_ft < 10.0 {
        ("Valley / Plain".to_string(), -0.35)
    } else {
        let gentle = (tpi_ft / 65.0).clamp(-0.30, 0.35);
        ("Upland / Terrace".to_string(), gentle)
    };

    TopoProfile {
        elev_ft: (center * 10.0).round() / 10.0,
        tpi_ft: (tpi_ft * 10.0).round() / 10.0,
        drain_drop_ft: (drain_drop_ft * 10.0).round() / 10.0,
        enclosed_sides,
        terrain_class,
        cold_drainage_index: (cdi * 100.0).round() / 100.0,
    }
}

/// Instant (< 1 microsecond) offline `TopoProfile` lookup from the in-memory Arkansas 1 km DEM grid.
pub fn lookup_point_topo(data_dir: &str, lat: f64, lon: f64) -> Option<TopoProfile> {
    let dem = global_dem(data_dir)?;
    let center = dem.sample_ft(lat, lon)?;
    let mut ring = Vec::with_capacity(9);
    ring.push(center);
    for &(dla, dlo) in &RING_OFFSETS[1..] {
        ring.push(dem.sample_ft(lat + dla, lon + dlo).unwrap_or(center));
    }
    Some(build_topo_profile_from_ring_ft(&ring))
}

/// Instant offline `TopoProfile` lookup for all stations in a mesh (zero network calls).
pub fn lookup_station_topo_map(
    data_dir: &str,
    stations: &[DomainStationObs],
) -> HashMap<String, TopoProfile> {
    let mut out = HashMap::with_capacity(stations.len());
    for st in stations {
        if out.contains_key(&st.station_id) {
            continue;
        }
        if let Some(prof) = lookup_point_topo(data_dir, st.lat, st.lon) {
            out.insert(st.station_id.clone(), prof);
        }
    }
    out
}

/// Solves a small 4×4 linear system `A x = b` via Gauss-Jordan partial pivoting.
fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        for row in (col + 1)..4 {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        if a[piv][col].abs() < 1e-9 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let diag = a[col][col];
        for j in col..4 {
            a[col][j] /= diag;
        }
        b[col] /= diag;
        for row in 0..4 {
            if row == col {
                continue;
            }
            let f = a[row][col];
            for j in col..4 {
                a[row][j] -= f * a[col][j];
            }
            b[row] -= f * b[col];
        }
    }
    if b.iter().all(|v| v.is_finite()) {
        Some(b)
    } else {
        None
    }
}

/// Empirically measures the live Arkansas vertical temperature lapse rate (`°F / 1,000 ft`) and
/// calm-hollow vs. exposed-ridge inversion contrast via 3-variable detrended OLS
/// (`T ~ β0 + β_lat·lat + β_lon·lon + γ·elev_kft`) so Arkansas's strong N-S latitude-elevation
/// correlation (`r ≈ +0.70`) NEVER confounds frontal gradients with elevation lapse!
pub fn compute_live_topo_regime(
    stations: &[DomainStationObs],
    station_topos: &HashMap<String, TopoProfile>,
) -> Option<LiveTopoRegime> {
    let mut rows: Vec<(f64, f64, f64, f64, Option<f64>, f64)> = Vec::with_capacity(stations.len());
    for st in stations {
        if st.kind != crate::services::nws::StationKind::FaaAsos {
            continue;
        }
        let Some(t) = st.obs.temp_f else { continue };
        let Some(topo) = station_topos.get(&st.station_id) else {
            continue;
        };
        rows.push((
            st.lat - 34.8,
            st.lon + 92.2,
            topo.elev_ft / 1000.0,
            t,
            st.obs.wind_mph,
            topo.cold_drainage_index,
        ));
    }

    if rows.len() < 8 {
        return None;
    }

    // Build normal equations X^T X β = X^T y for [1, dlat, dlon, elev_kft] with light ridge on slopes
    let mut xtx = [[0.0_f64; 4]; 4];
    let mut xty = [0.0_f64; 4];
    for &(dlat, dlon, elev, t, _, _) in &rows {
        let x = [1.0, dlat, dlon, elev];
        for i in 0..4 {
            xty[i] += x[i] * t;
            for j in 0..4 {
                xtx[i][j] += x[i] * x[j];
            }
        }
    }
    // Gentle Tikhonov regularization on spatial/elevation slopes for numerical stability
    xtx[1][1] += 0.05;
    xtx[2][2] += 0.05;
    xtx[3][3] += 0.10;

    let beta = solve_4x4(xtx, xty).unwrap_or([rows[0].3, 0.0, 0.0, -3.5]);
    let lapse = beta[3].clamp(-5.5, 8.0);

    // Compute elevation- and latitude-detrended residuals for calm-hollow vs exposed-ridge inversion contrast
    // (skips stations with missing wind_mph so broken anemometers never pollute calm_low_temps!)
    let mut calm_res: Vec<f64> = Vec::new();
    let mut exposed_res: Vec<f64> = Vec::new();
    for &(dlat, dlon, elev, t, wind_opt, cdi) in &rows {
        let Some(w) = wind_opt else { continue };
        let pred = beta[0] + beta[1] * dlat + beta[2] * dlon + lapse * elev;
        let resid = t - pred;
        if w <= 2.0 && cdi <= 0.05 {
            calm_res.push(resid);
        } else if w >= 4.5 || cdi >= 0.35 {
            exposed_res.push(resid);
        }
    }

    let median = |v: &mut Vec<f64>| -> Option<f64> {
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Some(v[v.len() / 2])
    };
    let inversion_contrast_f =
        if let (Some(c_med), Some(e_med)) = (median(&mut calm_res), median(&mut exposed_res)) {
            (e_med - c_med).clamp(0.0, 6.5)
        } else {
            0.0
        };

    Some(LiveTopoRegime {
        lapse_f_per_1000ft: (lapse * 100.0).round() / 100.0,
        inversion_contrast_f: (inversion_contrast_f * 10.0).round() / 10.0,
    })
}

/// Computes the maximum terrain ridge prominence (feet) along the line segment between two
/// Arkansas domain coordinates using 6 interior DEM samples. Returns `0.0` over flat Delta terrain
/// or when no intermediate point rises above both endpoints; returns positive feet when an Ozark
/// or Ouachita mountain divide blocks air-mass exchange between station and target.
pub fn ridge_barrier_prominence_ft(
    data_dir: &str,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> f64 {
    let Some(dem) = global_dem(data_dir) else {
        return 0.0;
    };
    let Some(e1) = dem.sample_ft(lat1, lon1) else {
        return 0.0;
    };
    let Some(e2) = dem.sample_ft(lat2, lon2) else {
        return 0.0;
    };
    let top_end = e1.max(e2);
    let mut max_prom = 0.0_f64;
    for step in 1..=6 {
        let f = step as f64 / 7.0;
        let lat = lat1 + (lat2 - lat1) * f;
        let lon = lon1 + (lon2 - lon1) * f;
        if let Some(em) = dem.sample_ft(lat, lon) {
            let prom = em - top_end;
            if prom > max_prom {
                max_prom = prom;
            }
        }
    }
    max_prom
}

/// Adjusts a station's observed temperature to the target location's elevation & cold-air drainage
/// position using the live measured Arkansas lapse rate & inversion contrast.
///
/// Incorporates the **Frei (2014) nonlinear cold-pool inversion profile**: during positive valley
/// inversions (`lapse > 0`), inversion warming saturates smoothly above `h_inv = 1,200 ft` via
/// `tanh(Δz / h_inv)` and reverts toward a free-atmosphere `-2.5°F/kft` lapse above the cold-pool
/// cap so high Ozark summits (e.g. Mount Magazine at 2,753 ft) never extrapolate unrealistic +10°F
/// warmth from a shallow river-valley radiation inversion.
pub fn adjust_station_temp_for_topo(
    station_temp_f: f64,
    station_wind_mph: Option<f64>,
    station_topo: &TopoProfile,
    target_topo: &TopoProfile,
    target_wind_mph: Option<f64>,
    regime: &LiveTopoRegime,
) -> f64 {
    let dz_ft = target_topo.elev_ft - station_topo.elev_ft;
    let dt_elev = if regime.lapse_f_per_1000ft > 0.0 && dz_ft.abs() > 1e-3 {
        // Frei (2014) nonlinear cold-pool inversion profile:
        // Valley inversion warms rapidly through the first ~1,200 ft above valley floor,
        // then saturates and cools gently (-2.5°F/kft) above the cold-pool top (~1,400 ft AGL).
        const H_INV_FT: f64 = 1200.0;
        let signed_eff_kft = (H_INV_FT * (dz_ft / H_INV_FT).tanh()) / 1000.0;
        let inv_part = regime.lapse_f_per_1000ft * signed_eff_kft;
        let excess_above_cap_kft = (dz_ft.abs() - 1400.0).max(0.0) / 1000.0;
        let free_atm_part = if dz_ft > 0.0 {
            -2.5 * excess_above_cap_kft
        } else {
            2.5 * excess_above_cap_kft
        };
        (inv_part + free_atm_part).clamp(-7.5, 6.5)
    } else {
        (regime.lapse_f_per_1000ft * (dz_ft / 1000.0)).clamp(-7.5, 7.5)
    };

    let dt_drain = if regime.inversion_contrast_f > 0.5 {
        let calm_factor = ((10.0 - target_wind_mph.unwrap_or(3.0)) / 7.0).clamp(0.0, 1.0);
        let stn_w = station_wind_mph.unwrap_or(3.0);
        let eff_stn_cdi = if stn_w <= 1.5 && station_topo.cold_drainage_index < 0.1 {
            station_topo.cold_drainage_index.min(-0.45)
        } else if stn_w >= 5.0 {
            station_topo.cold_drainage_index.max(0.25)
        } else {
            station_topo.cold_drainage_index
        };
        // Frei (2014): cold-air drainage contrast operates inside the valley cold pool (<= ~1,200 ft AGL);
        // smoothly damp it above 600 ft elevation climb so high Ozark summits don't double-count inversion lift.
        let cold_pool_decay = if dz_ft > 600.0 {
            (-((dz_ft - 600.0) / 1100.0).powi(2)).exp()
        } else {
            1.0
        };
        (0.55
            * regime.inversion_contrast_f
            * calm_factor
            * cold_pool_decay
            * (target_topo.cold_drainage_index - eff_stn_cdi))
            .clamp(-5.5, 5.5)
    } else {
        0.0
    };

    let delta = (dt_elev + dt_drain).clamp(-8.0, 8.0);
    station_temp_f + delta
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_dem_loads_and_matches_arkansas_landmarks() {
        let floyd = lookup_point_topo("data", 35.1950, -91.9650).expect("floyd DEM");
        let beebe = lookup_point_topo("data", 35.0726, -91.8915).expect("beebe DEM");
        let magazine = lookup_point_topo("data", 35.1670, -93.6446).expect("mount magazine DEM");
        assert!(floyd.elev_ft > beebe.elev_ft + 100.0, "Floyd ({}) must be >100 ft above Beebe ({})", floyd.elev_ft, beebe.elev_ft);
        assert!(magazine.elev_ft > 2300.0, "Mount Magazine should be >2300 ft, got {}", magazine.elev_ft);
        assert_eq!(magazine.terrain_class, "Ridge / Summit");
    }

    #[test]
    fn topo_classifies_hollows_slopes_and_summits_cleanly() {
        let hollow = build_topo_profile_from_ring_ft(&[560.0, 720.0, 690.0, 660.0, 640.0, 700.0, 680.0, 550.0, 610.0]);
        assert_eq!(hollow.terrain_class, "Enclosed Hollow");
        assert!(hollow.cold_drainage_index < -0.5);

        let slope = build_topo_profile_from_ring_ft(&[410.0, 610.0, 302.0, 340.0, 580.0, 550.0, 590.0, 310.0, 480.0]);
        assert_eq!(slope.terrain_class, "Foothill Slope");
        assert!(slope.cold_drainage_index > 0.3);

        let summit = build_topo_profile_from_ring_ft(&[2762.0, 1200.0, 900.0, 1400.0, 1500.0, 1100.0, 1000.0, 1300.0, 1250.0]);
        assert_eq!(summit.terrain_class, "Ridge / Summit");
        assert!(summit.cold_drainage_index >= 0.9);
    }

    #[test]
    fn daytime_cooling_and_morning_inversion_adjustments_are_physically_exact() {
        let valley_airport = build_topo_profile_from_ring_ft(&[253.0, 260.0, 220.0, 250.0, 270.0, 265.0, 255.0, 240.0, 245.0]);
        let floyd_slope = build_topo_profile_from_ring_ft(&[410.0, 610.0, 302.0, 340.0, 580.0, 550.0, 590.0, 310.0, 480.0]);
        let ozark_summit = build_topo_profile_from_ring_ft(&[2253.0, 1500.0, 1400.0, 1600.0, 1550.0, 1450.0, 1500.0, 1420.0, 1480.0]);

        let morning = LiveTopoRegime {
            lapse_f_per_1000ft: 4.54,
            inversion_contrast_f: 8.0,
        };
        let adj_floyd = adjust_station_temp_for_topo(23.0, Some(0.0), &valley_airport, &floyd_slope, Some(3.0), &morning);
        assert!(adj_floyd > 26.5 && adj_floyd < 29.0, "expected Floyd inversion lift ~27.5F, got {}", adj_floyd);

        let afternoon = LiveTopoRegime {
            lapse_f_per_1000ft: -3.5,
            inversion_contrast_f: 0.0,
        };
        let adj_summit = adjust_station_temp_for_topo(90.0, Some(8.0), &valley_airport, &ozark_summit, Some(8.0), &afternoon);
        assert!((adj_summit - 83.0).abs() < 0.2, "expected summit cooling ~83.0F, got {}", adj_summit);

        // Frei (2014) nonlinear cold-pool inversion cap: 2,000 ft summit climb during a strong +4.54°F/kft
        // valley inversion must saturate and NEVER linearly extrapolate +9°F+ above the valley floor!
        let adj_summit_inv = adjust_station_temp_for_topo(23.0, Some(0.0), &valley_airport, &ozark_summit, Some(5.0), &morning);
        assert!(
            adj_summit_inv < 31.0,
            "Frei cold-pool cap must limit high-summit inversion warming (<31F), got {}",
            adj_summit_inv
        );

        // Ozark ridge barrier check: valley-to-valley across Mount Magazine must detect >400 ft prominence
        let prom = ridge_barrier_prominence_ft("data", 35.29, -93.64, 35.06, -93.64);
        assert!(prom > 400.0, "Expected >400 ft ridge barrier across Mt Magazine, got {}", prom);
    }
}
