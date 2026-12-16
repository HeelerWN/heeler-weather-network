use serde::Deserialize;
use std::path::Path;
use tracing::{info, warn};

/// Compact recursive LightGBM decision tree node exported by `training/scripts/train_ml_mos.py`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum TreeNode {
    Leaf {
        v: f64,
    },
    Split {
        f: usize,
        t: f64,
        l: Box<TreeNode>,
        r: Box<TreeNode>,
    },
}

impl TreeNode {
    fn eval(&self, x: &[f64]) -> f64 {
        let mut cur = self;
        loop {
            match cur {
                TreeNode::Leaf { v } => return *v,
                TreeNode::Split { f, t, l, r } => {
                    let val = x.get(*f).copied().unwrap_or(0.0);
                    cur = if val <= *t { l } else { r };
                }
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RegModel {
    enabled: bool,
    #[serde(default)]
    base_offset: f64,
    clip_abs_f: f64,
    trees: Vec<TreeNode>,
}

#[derive(Debug, Clone, Deserialize)]
struct ProbModel {
    enabled: bool,
    base_logit: f64,
    trees: Vec<TreeNode>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct MlMosMetrics {
    pub nbm_high_mae_f: f64,
    pub base_high_mae_f: f64,
    pub ml_high_mae_f: f64,
    pub nbm_low_mae_f: f64,
    pub base_low_mae_f: f64,
    pub ml_low_mae_f: f64,
    pub base_wet_brier: f64,
    pub ml_wet_brier: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct MlMosArtifact {
    version: u32,
    train_rows: usize,
    holdout_rows: usize,
    metrics: MlMosMetrics,
    high_bias_model: RegModel,
    low_bias_model: RegModel,
    wet_prob_model: ProbModel,
}

#[derive(Debug, Clone, Default)]
pub struct MlMosEngine {
    artifact: Option<MlMosArtifact>,
}

#[derive(Debug, Clone)]
pub struct MlMosInput {
    pub ens_high_f: f64,
    pub ens_low_f: f64,
    pub model_hi_spread_f: f64,
    pub model_lo_spread_f: f64,
    pub nbm_minus_gfs_hi_f: f64,
    pub nbm_minus_gfs_lo_f: f64,
    pub dewpoint_mean_f: f64,
    pub rh_mean_pct: f64,
    pub wind_mean_mph: f64,
    pub cloud_cover_pct: f64,
    pub ens_precip_in: f64,
    pub det_pop_pct: f64,
    pub day_of_year: u32,
    pub lat: f64,
    pub lon: f64,
    pub lead_day: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MlMosAdjustment {
    pub high_delta_f: f64,
    pub low_delta_f: f64,
    pub calibrated_pop_pct: Option<f64>,
}

/// Estimates Arkansas surface elevation (ft MSL) for any `(lat, lon)` using smooth regional anchors
/// spanning the Ozarks, Boston Mountains, Ouachitas, Arkansas River Valley, Fall Line, and Delta.
pub fn estimate_arkansas_elevation_ft(lat: f64, lon: f64) -> f64 {
    const ANCHORS: [(f64, f64, f64); 12] = [
        (34.727, -92.236, 262.0),  // KLIT Little Rock
        (35.210, -91.740, 262.0),  // KSRC Searcy
        (36.282, -94.307, 1287.0), // KXNA Bentonville / Ozarks
        (35.337, -94.367, 469.0),  // KFSM Fort Smith
        (35.836, -90.644, 262.0),  // KJBR Jonesboro
        (34.478, -93.096, 540.0),  // KHOT Hot Springs
        (34.175, -91.935, 206.0),  // KPBF Pine Bluff
        (33.454, -93.991, 390.0),  // KTXK Texarkana
        (33.221, -92.813, 277.0),  // KELD El Dorado
        (36.262, -93.155, 1365.0), // KHRO Harrison / Ozarks
        (34.545, -94.203, 1080.0), // KMEZ Mena / Ouachitas
        (35.598, -92.452, 515.0),  // KCCA Clinton
    ];
    let mut w_sum = 0.0;
    let mut e_sum = 0.0;
    for (alat, alon, elev) in ANCHORS {
        let d2 = (lat - alat).powi(2) + (lon - alon).powi(2);
        if d2 < 1e-6 {
            return elev;
        }
        let w = 1.0 / d2;
        w_sum += w;
        e_sum += elev * w;
    }
    if w_sum > 0.0 {
        e_sum / w_sum
    } else {
        350.0
    }
}

impl MlMosEngine {
    pub fn load(data_dir: &str) -> Self {
        let path = Path::new(data_dir).join("ml_mos_arkansas.json");
        match std::fs::read_to_string(&path) {
            Ok(raw) => match serde_json::from_str::<MlMosArtifact>(&raw) {
                Ok(art) => {
                    info!(
                        "Loaded Arkansas ML-MOS v{} ({} train / {} holdout AR station-days; enabled: hi={}, lo={}, pop={}; holdout MAE hi {:.2}->{:.2}°F, lo {:.2}->{:.2}°F)",
                        art.version,
                        art.train_rows,
                        art.holdout_rows,
                        art.high_bias_model.enabled,
                        art.low_bias_model.enabled,
                        art.wet_prob_model.enabled,
                        art.metrics.base_high_mae_f,
                        art.metrics.ml_high_mae_f,
                        art.metrics.base_low_mae_f,
                        art.metrics.ml_low_mae_f,
                    );
                    Self {
                        artifact: Some(art),
                    }
                }
                Err(e) => {
                    warn!("Failed to parse {:?}: {}; ML-MOS disabled.", path, e);
                    Self { artifact: None }
                }
            },
            Err(_) => {
                warn!("Arkansas ML-MOS artifact {:?} not found; ML-MOS disabled.", path);
                Self { artifact: None }
            }
        }
    }

    pub fn is_active(&self) -> bool {
        self.artifact
            .as_ref()
            .map(|a| a.high_bias_model.enabled || a.low_bias_model.enabled || a.wet_prob_model.enabled)
            .unwrap_or(false)
    }

    #[allow(dead_code)]
    pub fn metrics(&self) -> Option<&MlMosMetrics> {
        self.artifact.as_ref().map(|a| &a.metrics)
    }

    pub fn predict_daily_adjustments(&self, inp: &MlMosInput) -> MlMosAdjustment {
        let Some(ref art) = self.artifact else {
            return MlMosAdjustment::default();
        };

        let angle = 2.0 * std::f64::consts::PI * (inp.day_of_year as f64 / 365.25);
        let sin_doy = angle.sin();
        let cos_doy = angle.cos();
        let elev_ft = estimate_arkansas_elevation_ft(inp.lat, inp.lon);
        let diurnal = (inp.ens_high_f - inp.ens_low_f).max(0.0);

        let calm_clear_idx = (100.0 - inp.cloud_cover_pct).max(0.0) / (inp.wind_mean_mph.max(0.0) + 2.0);
        let dewpoint_dep_f = (inp.ens_high_f - inp.dewpoint_mean_f).max(0.0);

        let x_temp = [
            inp.ens_high_f,
            inp.ens_low_f,
            diurnal,
            inp.model_hi_spread_f,
            inp.model_lo_spread_f,
            inp.nbm_minus_gfs_hi_f,
            inp.nbm_minus_gfs_lo_f,
            inp.dewpoint_mean_f,
            inp.rh_mean_pct,
            inp.wind_mean_mph,
            inp.cloud_cover_pct,
            inp.ens_precip_in,
            inp.det_pop_pct,
            sin_doy,
            cos_doy,
            inp.lat,
            inp.lon,
            elev_ft,
            calm_clear_idx,
            dewpoint_dep_f,
        ];

        // Taper Day-1 ML-MOS correction gently at longer lead days so Days 5-7 stay conservative
        let lead_scale = match inp.lead_day {
            0 | 1 => 1.0,
            2 => 0.80,
            3 => 0.60,
            _ => 0.40,
        };

        let high_delta_f = if art.high_bias_model.enabled {
            let raw: f64 = art.high_bias_model.base_offset
                + art.high_bias_model.trees.iter().map(|t| t.eval(&x_temp)).sum::<f64>();
            (raw * lead_scale).clamp(-art.high_bias_model.clip_abs_f, art.high_bias_model.clip_abs_f)
        } else {
            0.0
        };

        let low_delta_f = if art.low_bias_model.enabled {
            let raw: f64 = art.low_bias_model.base_offset
                + art.low_bias_model.trees.iter().map(|t| t.eval(&x_temp)).sum::<f64>();
            (raw * lead_scale).clamp(-art.low_bias_model.clip_abs_f, art.low_bias_model.clip_abs_f)
        } else {
            0.0
        };

        let calibrated_pop_pct = if art.wet_prob_model.enabled {
            let x_pop = [
                inp.det_pop_pct,
                inp.ens_precip_in,
                inp.ens_high_f,
                inp.ens_low_f,
                diurnal,
                inp.dewpoint_mean_f,
                inp.rh_mean_pct,
                inp.wind_mean_mph,
                inp.cloud_cover_pct,
                sin_doy,
                cos_doy,
                inp.lat,
                inp.lon,
                elev_ft,
            ];
            let z: f64 = art.wet_prob_model.base_logit
                + art.wet_prob_model.trees.iter().map(|t| t.eval(&x_pop)).sum::<f64>();
            let prob = 1.0 / (1.0 + (-z).exp());
            Some((prob * 100.0).clamp(0.0, 100.0))
        } else {
            None
        };

        MlMosAdjustment {
            high_delta_f,
            low_delta_f,
            calibrated_pop_pct,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_node_traversal_and_elevation_work() {
        let tree = TreeNode::Split {
            f: 0,
            t: 50.0,
            l: Box::new(TreeNode::Leaf { v: -1.5 }),
            r: Box::new(TreeNode::Leaf { v: 0.75 }),
        };
        assert_eq!(tree.eval(&[32.0]), -1.5);
        assert_eq!(tree.eval(&[72.0]), 0.75);
        assert!(estimate_arkansas_elevation_ft(36.282, -94.307) > 1200.0);
        assert!(estimate_arkansas_elevation_ft(34.175, -91.935) < 250.0);

        // Verify live trained Arkansas ML-MOS JSON loads cleanly and yields bounded predictions
        let eng = MlMosEngine::load("data");
        assert!(eng.is_active(), "expected verified Arkansas ML-MOS artifact to be active");
        let adj = eng.predict_daily_adjustments(&MlMosInput {
            ens_high_f: 48.0,
            ens_low_f: 30.0,
            model_hi_spread_f: 2.0,
            model_lo_spread_f: 2.5,
            nbm_minus_gfs_hi_f: 1.0,
            nbm_minus_gfs_lo_f: -1.5,
            dewpoint_mean_f: 28.0,
            rh_mean_pct: 72.0,
            wind_mean_mph: 4.0,
            cloud_cover_pct: 10.0,
            ens_precip_in: 0.0,
            det_pop_pct: 5.0,
            day_of_year: 349,
            lat: 35.086,
            lon: -91.904,
            lead_day: 0,
        });
        assert!(adj.high_delta_f.abs() <= 4.5);
        assert!(adj.low_delta_f.abs() <= 4.5);
    }
}
