//! Pure-Rust Zero-Dependency Arkansas Severe Storm Probability ML Engine (LightGBM).
//!
//! Loads bit-exact IEEE-754 decision trees trained on 5 years (2021–2025) of official NOAA SPC WCM
//! verified Arkansas Tornado / Damaging Wind / Large Hail reports paired with 12Z–12Z convective
//! environments (`backend-rs/data/severe_ml_arkansas.json`).
//!
//! Strictly holdout-gated on unseen 2025 Arkansas severe weather: any head with `enabled: false`
//! returns `None` so production seamlessly falls back to physics scoring.

use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::SystemTime;
use tracing::{info, warn};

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
    #[inline]
    fn eval(&self, x: &[f64]) -> f64 {
        let mut cur = self;
        loop {
            match cur {
                TreeNode::Leaf { v } => return *v,
                TreeNode::Split { f, t, l, r } => {
                    let raw = x.get(*f).copied().unwrap_or(0.0);
                    let val = if raw.is_finite() { raw } else { 0.0 };
                    cur = if val <= *t { l } else { r };
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct CalibratedProbHead {
    #[serde(default)]
    enabled: bool,
    #[serde(default = "default_one")]
    cal_scale: f64,
    #[serde(default)]
    cal_bias: f64,
    #[serde(default)]
    trees: Vec<TreeNode>,
}

fn default_one() -> f64 {
    1.0
}

impl CalibratedProbHead {
    fn eval_prob_pct(&self, x: &[f64]) -> Option<f64> {
        if !self.enabled || self.trees.is_empty() {
            return None;
        }
        let raw_margin: f64 = self.trees.iter().map(|t| t.eval(x)).sum();
        if !raw_margin.is_finite() {
            return None;
        }
        let z = (self.cal_scale * raw_margin + self.cal_bias).clamp(-20.0, 20.0);
        let p = (1.0 / (1.0 + (-z).exp())).clamp(0.0, 0.90);
        Some(p * 100.0)
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SevereMlBundle {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub trained_utc: String,
    #[serde(default)]
    tornado_model: CalibratedProbHead,
    #[serde(default)]
    wind_model: CalibratedProbHead,
    #[serde(default)]
    hail_model: CalibratedProbHead,
    #[serde(default)]
    combined_model: CalibratedProbHead,
    #[serde(default)]
    sig_tornado_model: CalibratedProbHead,
    #[serde(default)]
    sig_wind_model: CalibratedProbHead,
    #[serde(default)]
    sig_hail_model: CalibratedProbHead,
    #[serde(default)]
    mesocyclone_model: CalibratedProbHead,
    #[serde(default)]
    day48_combined_model: CalibratedProbHead,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GefsDay48SevereBundle {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub trained_utc: String,
    #[serde(default)]
    model: CalibratedProbHead,
}

/// Exact 31-feature input matching `training/scripts/train_severe_ml_v6.py`
/// (indices `0..22` = v4/v5 features, `23..24` = lat/lon slots, `25..30` = v6 DCAPE/QLCS/HSLC predictors).
#[derive(Debug, Clone, Copy, Default)]
pub struct SevereMlInput {
    pub physics_score: f64,
    pub coinc_cape: f64,
    pub max_cape: f64,
    pub coinc_cin: f64,
    pub coinc_shear06_kt: f64,
    pub max_shear06_kt: f64,
    pub coinc_llj850_kt: f64,
    pub coinc_shear01_kt: f64,
    pub coinc_veer_srh_proxy: f64,
    pub coinc_dew_f: f64,
    pub max_dew_f: f64,
    pub coinc_gust_mph: f64,
    pub max_gust_mph: f64,
    pub coinc_precip_in: f64,
    pub sum_precip_in: f64,
    pub min_frz_ft: f64,
    pub peak_ct_hour: usize,
    pub day_of_year: u32,
    pub lat: f64,
    pub lon: f64,
    pub tapered_precip_in: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SevereMlPrediction {
    pub tornado_pct: Option<f64>,
    pub wind_pct: Option<f64>,
    pub hail_pct: Option<f64>,
    pub combined_pct: Option<f64>,
    pub sig_tornado_pct: Option<f64>,
    pub sig_wind_pct: Option<f64>,
    pub sig_hail_pct: Option<f64>,
    pub mesocyclone_pct: Option<f64>,
    pub day48_combined_pct: Option<f64>,
}

impl SevereMlInput {
    pub fn to_feature_vec(&self) -> [f64; 31] {
        let safe = |v: f64| if v.is_finite() { v } else { 0.0 };
        let c_cin = safe(self.coinc_cin);
        let c_cape = safe(self.coinc_cape).max(0.0);
        let m_cape = safe(self.max_cape).max(0.0);
        let c_sh06 = safe(self.coinc_shear06_kt).max(0.0);
        let m_sh06 = safe(self.max_shear06_kt).max(0.0);
        let c_sh01 = safe(self.coinc_shear01_kt).max(0.0);
        let c_llj = safe(self.coinc_llj850_kt).max(0.0);
        let c_dew = safe(self.coinc_dew_f);
        let m_gust = safe(self.max_gust_mph).max(0.0);
        let sum_pcp = safe(self.sum_precip_in).max(0.0);
        let m_frz = safe(self.min_frz_ft);
        let cin_f = if c_cin <= -200.0 {
            0.0
        } else if c_cin >= -50.0 {
            1.0
        } else {
            (200.0 + c_cin) / 150.0
        };
        let stp_proxy = ((c_cape / 1500.0)
            * (c_sh06.min(60.0) / 38.0)
            * (c_sh01.min(45.0) / 20.0)
            * cin_f)
            .max(0.0);
        let hslc_proxy = (c_sh01.min(50.0) * c_llj.min(65.0) / 600.0)
            * ((c_dew - 50.0).max(0.0) / 15.0)
            * if c_cape >= 100.0 { 1.0 } else { 0.3 };
        let hail_proxy = ((c_cape / 1000.0)
            * (c_sh06.min(60.0) / 35.0)
            * ((15500.0 - m_frz).max(0.0) / 5000.0))
            .max(0.0);

        let hr_ang = 2.0 * std::f64::consts::PI * ((self.peak_ct_hour % 24) as f64 / 24.0);
        let doy_ang = 2.0 * std::f64::consts::PI * (self.day_of_year as f64 / 365.25);

        // Severe ML v6 physical damaging-wind / QLCS / Sherburn & Parker (2014) HSLC predictors (indices 25..30)
        let dcape_gust_proxy =
            m_gust * (m_cape.max(50.0) / 1000.0).sqrt() * (1.0 + (68.0 - c_dew).max(0.0) / 35.0);
        let qlcs_rijet_proxy = (m_sh06 * c_llj / 1200.0) * (m_gust / 25.0);
        let wind_momentum_excess = m_gust - 0.65 * m_sh06;
        let tapered_precip_in = self
            .tapered_precip_in
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(sum_pcp);
        let sherbs3_hslc_proxy =
            (c_sh01 / 22.0) * (m_sh06 / 45.0) * ((c_cape + 50.0) / 400.0).clamp(0.15, 2.0);
        let nocturnal_llj_ratio = c_llj / m_sh06.max(15.0);

        [
            self.physics_score,
            self.coinc_cape,
            self.max_cape,
            self.coinc_cin,
            self.coinc_shear06_kt,
            self.max_shear06_kt,
            self.coinc_llj850_kt,
            self.coinc_shear01_kt,
            self.coinc_veer_srh_proxy,
            self.coinc_dew_f,
            self.max_dew_f,
            self.coinc_gust_mph,
            self.max_gust_mph,
            self.coinc_precip_in,
            self.sum_precip_in,
            self.min_frz_ft,
            stp_proxy,
            hslc_proxy,
            hail_proxy,
            hr_ang.sin(),
            hr_ang.cos(),
            doy_ang.sin(),
            doy_ang.cos(),
            self.lat,
            self.lon,
            dcape_gust_proxy,
            qlcs_rijet_proxy,
            wind_momentum_excess,
            tapered_precip_in,
            sherbs3_hslc_proxy,
            nocturnal_llj_ratio,
        ]
    }
}

pub struct SevereMlEngine {
    bundle: Option<SevereMlBundle>,
    gefs_d48: Option<GefsDay48SevereBundle>,
}

struct SevereMlHotState {
    data_dir: String,
    bundle_path: PathBuf,
    gefs_path: PathBuf,
    last_check_epoch: AtomicI64,
    inner: RwLock<(Option<SystemTime>, Option<SystemTime>, Arc<SevereMlEngine>)>,
}

static GLOBAL_SEVERE_ML: OnceLock<SevereMlHotState> = OnceLock::new();

fn resolve_severe_paths(data_dir: &str) -> (PathBuf, PathBuf) {
    let b_candidates = [
        Path::new(data_dir).join("severe_ml_arkansas.json"),
        Path::new("data/severe_ml_arkansas.json").to_path_buf(),
        Path::new("backend-rs/data/severe_ml_arkansas.json").to_path_buf(),
    ];
    let g_candidates = [
        Path::new(data_dir).join("gefs_day48_severe_ml.json"),
        Path::new("data/gefs_day48_severe_ml.json").to_path_buf(),
        Path::new("backend-rs/data/gefs_day48_severe_ml.json").to_path_buf(),
    ];
    let bp = b_candidates
        .iter()
        .find(|p| p.exists())
        .cloned()
        .unwrap_or_else(|| b_candidates[0].clone());
    let gp = g_candidates
        .iter()
        .find(|p| p.exists())
        .cloned()
        .unwrap_or_else(|| g_candidates[0].clone());
    (bp, gp)
}

fn file_mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).ok().and_then(|m| m.modified().ok())
}

impl SevereMlEngine {
    pub fn load(data_dir: &str) -> Self {
        let mut loaded_bundle: Option<SevereMlBundle> = None;
        let candidates = [
            Path::new(data_dir).join("severe_ml_arkansas.json"),
            Path::new("data/severe_ml_arkansas.json").to_path_buf(),
            Path::new("backend-rs/data/severe_ml_arkansas.json").to_path_buf(),
        ];
        for path in candidates {
            if !path.exists() {
                continue;
            }
            match std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str::<SevereMlBundle>(&s).ok())
            {
                Some(b) if b.enabled => {
                    info!(
                        "Loaded Arkansas Severe Storm Probability ML v{} (trained {}, heads: torn={} wind={} hail={} comb={} sig_torn={} sig_wind={} sig_hail={} meso={}) from {:?}",
                        b.version,
                        b.trained_utc,
                        b.tornado_model.enabled,
                        b.wind_model.enabled,
                        b.hail_model.enabled,
                        b.combined_model.enabled,
                        b.sig_tornado_model.enabled,
                        b.sig_wind_model.enabled,
                        b.sig_hail_model.enabled,
                        b.mesocyclone_model.enabled,
                        path
                    );
                    loaded_bundle = Some(b);
                    break;
                }
                Some(_) => {
                    warn!("Found {:?} but Severe ML bundle is disabled; using physics fallback.", path);
                    break;
                }
                None => {
                    warn!("Failed to parse {:?}; ignoring.", path);
                }
            }
        }

        let mut loaded_gefs: Option<GefsDay48SevereBundle> = None;
        let gefs_candidates = [
            Path::new(data_dir).join("gefs_day48_severe_ml.json"),
            Path::new("data/gefs_day48_severe_ml.json").to_path_buf(),
            Path::new("backend-rs/data/gefs_day48_severe_ml.json").to_path_buf(),
        ];
        for path in gefs_candidates {
            if !path.exists() {
                continue;
            }
            if let Some(g) = std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str::<GefsDay48SevereBundle>(&s).ok())
                .filter(|g| g.enabled && g.model.enabled)
            {
                info!(
                    "Loaded Operational GEFS Days 4–8 Severe ML v{} (trained {}, {} trees) from {:?}",
                    g.version,
                    g.trained_utc,
                    g.model.trees.len(),
                    path
                );
                loaded_gefs = Some(g);
                break;
            }
        }

        Self {
            bundle: loaded_bundle,
            gefs_d48: loaded_gefs,
        }
    }

    pub fn is_active(&self) -> bool {
        self.bundle.as_ref().map(|b| b.enabled).unwrap_or(false)
    }

    pub fn has_gefs_d48(&self) -> bool {
        self.gefs_d48
            .as_ref()
            .map(|g| g.enabled && g.model.enabled)
            .unwrap_or(false)
    }

    /// Evaluates true operational GEFS Days 4–8 severe probability (Hill et al. 2023; Clark et al. 2025)
    /// directly on the 21-feature `geavg` + `gespr` + ~180 km neighborhood vector from `gefs_d48_worker.py`.
    pub fn predict_gefs_day48(&self, feats: &[f64]) -> Option<f64> {
        let g = self.gefs_d48.as_ref()?;
        if !g.enabled || !g.model.enabled || feats.len() < 21 {
            return None;
        }
        // Physical dry/arctic stability floor matching training (dpt_f_nb_max = index 6 < 46°F or non-finite -> 0%)
        if !feats[6].is_finite() || feats[6] < 46.0 {
            return Some(0.0);
        }
        g.model.eval_prob_pct(feats)
    }

    pub fn predict(&self, inp: &SevereMlInput) -> SevereMlPrediction {
        let Some(ref b) = self.bundle else {
            return SevereMlPrediction::default();
        };
        // Physical dry/arctic stability floor matching training (zero phantom risk when dewpoint < 46°F)
        if !inp.max_dew_f.is_finite() || inp.max_dew_f < 46.0 {
            return SevereMlPrediction {
                tornado_pct: b.tornado_model.enabled.then_some(0.0),
                wind_pct: b.wind_model.enabled.then_some(0.0),
                hail_pct: b.hail_model.enabled.then_some(0.0),
                combined_pct: b.combined_model.enabled.then_some(0.0),
                sig_tornado_pct: b.sig_tornado_model.enabled.then_some(0.0),
                sig_wind_pct: b.sig_wind_model.enabled.then_some(0.0),
                sig_hail_pct: b.sig_hail_model.enabled.then_some(0.0),
                mesocyclone_pct: b.mesocyclone_model.enabled.then_some(0.0),
                day48_combined_pct: b.day48_combined_model.enabled.then_some(0.0),
            };
        }
        let x = inp.to_feature_vec();
        SevereMlPrediction {
            tornado_pct: b.tornado_model.eval_prob_pct(&x),
            wind_pct: b.wind_model.eval_prob_pct(&x),
            hail_pct: b.hail_model.eval_prob_pct(&x),
            combined_pct: b.combined_model.eval_prob_pct(&x),
            sig_tornado_pct: b.sig_tornado_model.eval_prob_pct(&x),
            sig_wind_pct: b.sig_wind_model.eval_prob_pct(&x),
            sig_hail_pct: b.sig_hail_model.eval_prob_pct(&x),
            mesocyclone_pct: b.mesocyclone_model.eval_prob_pct(&x),
            day48_combined_pct: b.day48_combined_model.eval_prob_pct(&x),
        }
    }
}

pub fn init(data_dir: &str) {
    let (bp, gp) = resolve_severe_paths(data_dir);
    let bm = file_mtime(&bp);
    let gm = file_mtime(&gp);
    let eng = Arc::new(SevereMlEngine::load(data_dir));
    let now_ep = chrono::Utc::now().timestamp();
    let _ = GLOBAL_SEVERE_ML.set(SevereMlHotState {
        data_dir: data_dir.to_string(),
        bundle_path: bp,
        gefs_path: gp,
        last_check_epoch: AtomicI64::new(now_ep),
        inner: RwLock::new((bm, gm, eng)),
    });
}

pub fn global() -> Option<Arc<SevereMlEngine>> {
    let st = GLOBAL_SEVERE_ML.get()?;
    let now_ep = chrono::Utc::now().timestamp();
    let prev_ep = st.last_check_epoch.load(Ordering::Relaxed);
    if now_ep - prev_ep >= 60
        && st
            .last_check_epoch
            .compare_exchange(prev_ep, now_ep, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let (bp, gp) = resolve_severe_paths(&st.data_dir);
        let bm = file_mtime(&bp);
        let gm = file_mtime(&gp);
        let needs_reload = st
            .inner
            .read()
            .ok()
            .map(|g| (bm.is_some() && g.0 != bm) || (gm.is_some() && g.1 != gm))
            .unwrap_or(false);
        if needs_reload {
            let fresh = SevereMlEngine::load(&st.data_dir);
            if fresh.is_active() || fresh.has_gefs_d48() {
                if let Ok(mut w) = st.inner.write() {
                    info!(
                        "Hot-reloaded Severe ML weights from {:?} / {:?}",
                        st.bundle_path, st.gefs_path
                    );
                    *w = (bm, gm, Arc::new(fresh));
                }
            }
        }
    }
    st.inner.read().ok().map(|g| Arc::clone(&g.2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn severe_ml_tree_eval_and_dry_gate_work() {
        let raw = r#"{
            "version": 1,
            "enabled": true,
            "trained_utc": "2026-12-21T00:00:00Z",
            "tornado_model": {
                "enabled": true,
                "cal_scale": 1.0,
                "cal_bias": 0.0,
                "trees": [{"f": 1, "t": 800.0, "l": {"v": -3.0}, "r": {"v": -1.5}}]
            },
            "wind_model": {"enabled": false, "trees": []},
            "hail_model": {"enabled": false, "trees": []},
            "combined_model": {"enabled": false, "trees": []}
        }"#;
        let bundle: SevereMlBundle = serde_json::from_str(raw).expect("valid severe ml json");
        let eng = SevereMlEngine { bundle: Some(bundle), gefs_d48: None };

        // Dry Arctic day -> strict 0%
        let dry_inp = SevereMlInput {
            coinc_cape: 1500.0,
            max_dew_f: 35.0,
            ..Default::default()
        };
        assert_eq!(eng.predict(&dry_inp).tornado_pct, Some(0.0));

        // Active warm-sector supercell setup -> sigmoid(-1.5) ≈ 18.24%
        let active_inp = SevereMlInput {
            coinc_cape: 1500.0,
            max_dew_f: 66.0,
            coinc_dew_f: 65.0,
            coinc_shear06_kt: 45.0,
            coinc_shear01_kt: 24.0,
            coinc_llj850_kt: 42.0,
            min_frz_ft: 11000.0,
            ..Default::default()
        };
        let pred = eng.predict(&active_inp);
        let tp = pred.tornado_pct.expect("enabled tornado head");
        assert!((tp - 18.24).abs() < 0.2, "expected ~18.24%, got {}", tp);
        assert!(pred.wind_pct.is_none());
    }

    #[test]
    fn real_arkansas_severe_ml_artifact_loads_and_separates_quiet_vs_supercell() {
        let eng = SevereMlEngine::load("data");
        assert!(eng.is_active(), "data/severe_ml_arkansas.json must load and be enabled");

        let quiet = SevereMlInput {
            coinc_cape: 0.0,
            max_cape: 0.0,
            coinc_dew_f: 28.0,
            max_dew_f: 32.0,
            coinc_shear06_kt: 18.0,
            max_shear06_kt: 22.0,
            min_frz_ft: 4500.0,
            peak_ct_hour: 15,
            day_of_year: 15,
            lat: 34.7465,
            lon: -92.2896,
            ..Default::default()
        };
        let pq = eng.predict(&quiet);
        assert_eq!(pq.tornado_pct, Some(0.0));
        assert_eq!(pq.wind_pct, Some(0.0));
        assert_eq!(pq.hail_pct, Some(0.0));
        assert_eq!(pq.combined_pct, Some(0.0));
        assert_eq!(pq.sig_tornado_pct, Some(0.0));
        assert_eq!(pq.sig_wind_pct, Some(0.0));

        // Classic Little Rock April warm-sector supercell outbreak setup
        let outbreak = SevereMlInput {
            physics_score: 86.0,
            coinc_cape: 2600.0,
            max_cape: 3000.0,
            coinc_cin: -20.0,
            coinc_shear06_kt: 54.0,
            max_shear06_kt: 58.0,
            coinc_llj850_kt: 48.0,
            coinc_shear01_kt: 32.0,
            coinc_veer_srh_proxy: 480.0,
            coinc_dew_f: 67.0,
            max_dew_f: 69.0,
            coinc_gust_mph: 46.0,
            max_gust_mph: 52.0,
            coinc_precip_in: 0.35,
            sum_precip_in: 1.10,
            min_frz_ft: 11200.0,
            peak_ct_hour: 17,
            day_of_year: 105,
            lat: 34.7465,
            lon: -92.2896,
            tapered_precip_in: Some(0.95),
        };
        let po = eng.predict(&outbreak);
        let t = po.tornado_pct.expect("tornado head enabled");
        let w = po.wind_pct.expect("wind head enabled");
        let h = po.hail_pct.expect("hail head enabled");
        let c = po.combined_pct.expect("combined head enabled");
        let st = po.sig_tornado_pct.expect("sig_tornado head enabled");
        let sw = po.sig_wind_pct.expect("sig_wind head enabled");
        let sh = po.sig_hail_pct.expect("sig_hail v4 MRMS hybrid head enabled");
        let meso = po.mesocyclone_pct.expect("mesocyclone v4 MRMS rotation head enabled");
        assert!(t >= 5.0 && t <= 90.0, "expected elevated outbreak tornado prob >=5%, got {:.2}%", t);
        assert!(w >= 10.0 && w <= 90.0, "expected elevated outbreak wind prob >=10%, got {:.2}%", w);
        assert!(h >= 5.0 && h <= 90.0, "expected elevated outbreak hail prob >=5%, got {:.2}%", h);
        assert!(c >= 15.0 && c <= 90.0, "expected elevated outbreak combined prob >=15%, got {:.2}%", c);
        assert!(st >= 1.5 && st <= 50.0, "expected elevated EF2+ sig tornado prob >=1.5%, got {:.2}%", st);
        assert!(sw >= 4.0 && sw <= 60.0, "expected elevated >=65kt sig wind prob >=4%, got {:.2}%", sw);
        assert!(sh >= 1.5 && sh <= 55.0, "expected elevated >=2in sig hail prob >=1.5%, got {:.2}%", sh);
        assert!(meso >= 12.0 && meso <= 90.0, "expected elevated mesocyclone prob >=12%, got {:.2}%", meso);
    }

    #[test]
    fn real_operational_gefs_day48_artifact_loads_and_separates_quiet_vs_synoptic_setup() {
        let eng = SevereMlEngine::load("data");
        // 21-feature vector matching gefs_d48_worker.py & train_gefs_day48_severe.py:
        // [lead_days, cape_pt, cape_nb_max, cape_nb_mean, cape_spread, dpt_f_pt, dpt_f_nb_max,
        //  apcp_6h_in_nb_max, shear06_kt_pt, shear06_kt_nb_max, shear03_kt_pt, shear03_kt_nb_max,
        //  llj850_kt_nb_max, lapse_700_500_nb_max, hgt500_dam_pt, hgt500_spread_m,
        //  u500_spread_kt, u850_spread_kt, t2m_spread_f, sin_doy, cos_doy]
        let dry_day5 = [
            5.0, 0.0, 20.0, 5.0, 15.0, 34.0, 38.0, 0.0, 22.0, 26.0, 14.0, 18.0,
            20.0, 5.2, 578.0, 45.0, 8.0, 6.0, 4.0, 0.25, 0.96,
        ];
        assert_eq!(
            eng.predict_gefs_day48(&dry_day5),
            Some(0.0),
            "dry Day 5 GEFS setup (dpt_nb_max=38F < 46F) must gate to 0%"
        );

        // Classic April Day 5 Arkansas warm-sector synoptic severe signal on GEFS geavg/gespr
        let active_day5 = [
            5.0, 1350.0, 2100.0, 1150.0, 420.0, 64.0, 67.0, 0.65, 44.0, 52.0, 30.0, 36.0,
            46.0, 7.6, 566.0, 55.0, 11.0, 9.0, 4.5, 0.97, -0.24,
        ];
        let p = eng
            .predict_gefs_day48(&active_day5)
            .expect("data/gefs_day48_severe_ml.json must load and be enabled");
        assert!(
            p >= 10.0 && p <= 65.0,
            "expected elevated Day 5 Arkansas synoptic severe probability >=10%, got {:.2}%",
            p
        );
    }
}
