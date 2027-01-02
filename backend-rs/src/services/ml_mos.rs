use crate::services::topo;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::SystemTime;
use tracing::{info, warn};

/// Compact recursive LightGBM decision tree node exported by `training/scripts/train_ml_mos_v3.py`.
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
                    let raw = x.get(*f).copied().unwrap_or(0.0);
                    let val = if raw.is_finite() { raw } else { 0.0 };
                    cur = if val <= *t { l } else { r };
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RegModel {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    base_offset: f64,
    #[serde(default = "default_clip")]
    clip_abs_f: f64,
    #[serde(default)]
    trees: Vec<TreeNode>,
}

fn default_clip() -> f64 {
    6.0
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ProbModel {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    base_logit: f64,
    #[serde(default)]
    use_pop_init_logit: bool,
    #[serde(default = "default_one")]
    init_logit_scale: f64,
    #[serde(default)]
    trees: Vec<TreeNode>,
}

fn default_one() -> f64 {
    1.0
}

impl RegModel {
    fn eval(&self, x: &[f64]) -> f64 {
        if !self.enabled || self.trees.is_empty() {
            return 0.0;
        }
        let raw: f64 = self.base_offset + self.trees.iter().map(|t| t.eval(x)).sum::<f64>();
        let clip = if self.clip_abs_f.is_finite() { self.clip_abs_f.abs() } else { 0.0 };
        if raw.is_finite() {
            raw.clamp(-clip, clip)
        } else {
            0.0
        }
    }
}

impl ProbModel {
    fn eval_prob(&self, x: &[f64]) -> Option<f64> {
        if !self.enabled {
            return None;
        }
        if self.trees.is_empty() && !self.use_pop_init_logit {
            return None;
        }
        let mut z: f64 = self.base_logit + self.trees.iter().map(|t| t.eval(x)).sum::<f64>();
        if self.use_pop_init_logit {
            let p_raw = (x.first().copied().unwrap_or(15.0) / 100.0).clamp(0.015, 0.985);
            let l_pop = (p_raw / (1.0 - p_raw)).ln();
            z += self.init_logit_scale * l_pop;
        }
        if !z.is_finite() {
            return None;
        }
        Some((1.0 / (1.0 + (-z).exp())).clamp(0.0, 1.0))
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[allow(dead_code)]
pub struct MlMosMetrics {
    #[serde(default)]
    pub nbm_high_mae_f: f64,
    #[serde(default)]
    pub base_high_mae_f: f64,
    #[serde(default)]
    pub ml_high_mae_f: f64,
    #[serde(default)]
    pub nbm_low_mae_f: f64,
    #[serde(default)]
    pub base_low_mae_f: f64,
    #[serde(default)]
    pub ml_low_mae_f: f64,
    #[serde(default)]
    pub high_80pct_coverage_pct: f64,
    #[serde(default)]
    pub high_80pct_mean_width_f: f64,
    #[serde(default)]
    pub low_80pct_coverage_pct: f64,
    #[serde(default)]
    pub low_80pct_mean_width_f: f64,
    #[serde(default)]
    pub base_wet_brier: f64,
    #[serde(default)]
    pub ml_wet_brier: f64,
    // Phase 1 ML-MOS v3 hourly & multi-hazard holdout metrics
    #[serde(default)]
    pub nbm_hourly_temp_mae_f: f64,
    #[serde(default)]
    pub base_hourly_temp_mae_f: f64,
    #[serde(default)]
    pub ml_hourly_temp_mae_f: f64,
    #[serde(default)]
    pub nbm_hourly_dew_mae_f: f64,
    #[serde(default)]
    pub base_hourly_dew_mae_f: f64,
    #[serde(default)]
    pub ml_hourly_dew_mae_f: f64,
    #[serde(default)]
    pub base_hourly_gust_mae_mph: f64,
    #[serde(default)]
    pub ml_hourly_gust_mae_mph: f64,
    #[serde(default)]
    pub base_winter_frozen_brier: f64,
    #[serde(default)]
    pub ml_winter_frozen_brier: f64,
    #[serde(default)]
    pub base_winter_ice_brier: f64,
    #[serde(default)]
    pub ml_winter_ice_brier: f64,
    #[serde(default)]
    pub csgd_brier_01: f64,
    #[serde(default)]
    pub csgd_brier_10: f64,
    #[serde(default)]
    pub csgd_brier_25: f64,
    #[serde(default)]
    pub csgd_brier_50: f64,
    #[serde(default)]
    pub heur_brier_50: f64,
    #[serde(default)]
    pub csgd_brier_100: f64,
    #[serde(default)]
    pub heur_brier_100: f64,
    #[serde(default)]
    pub csgd_brier_200: f64,
    #[serde(default)]
    pub csgd_crps_in: f64,
}

/// Scheuerer & Hamill (2015 MWR) + Hewson & Pillosu (2021 `ecPoint`) Censored Shifted Gamma
/// Distribution (`CSGD`) sub-grid probabilistic 24h rainfall post-processor.
#[derive(Debug, Clone, Default, Deserialize)]
struct CsgdModel {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    use_for_pop01: bool,
    #[serde(default = "default_mu_clim")]
    mu_clim_in: f64,
    #[serde(default)]
    theta: Vec<f64>,
    #[serde(default)]
    pop01_residual_trees: Vec<TreeNode>,
}

fn default_mu_clim() -> f64 {
    0.42
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize, Deserialize)]
pub struct CsgdExceedance {
    pub p_01_pct: u8,
    pub p_10_pct: u8,
    pub p_25_pct: u8,
    pub p_50_pct: u8,
    pub p_100_pct: u8,
    pub p_200_pct: u8,
    pub q50_in: f64,
    pub q90_in: f64,
}

/// Lanczos 9-term `ln(Gamma(z))` for `z > 0` (accurate to `< 2e-15`).
fn ln_gamma_lanczos(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized lower incomplete gamma function `P(a, x) = gammainc(a, x)` (`a > 0, x >= 0`),
/// matching `scipy.special.gammainc` to `< 1e-11` via series (`x < a + 1`) & Lentz CF (`x >= a + 1`).
pub fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 || x <= 0.0 {
        return 0.0;
    }
    let gln = ln_gamma_lanczos(a);
    let log_pref = -x + a * x.ln() - gln;
    if log_pref < -700.0 {
        return if x < a + 1.0 { 0.0 } else { 1.0 };
    }
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..160 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-13 {
                break;
            }
        }
        (sum * log_pref.exp()).clamp(0.0, 1.0)
    } else {
        let fpmin = 1e-300_f64;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / fpmin;
        let mut d = 1.0 / b.max(fpmin);
        let mut h = d;
        for i in 1..=160 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = b + an / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-13 {
                break;
            }
        }
        let q = (h * log_pref.exp()).clamp(0.0, 1.0);
        (1.0 - q).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct PopExtremizerConfig {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    bias_logit: f64,
    #[serde(default)]
    w_det_logit: f64,
    #[serde(default)]
    w_csgd_logit: f64,
    #[serde(default)]
    w_gbdt_logit: f64,
    #[serde(default)]
    use_isotonic_knots: bool,
    #[serde(default)]
    iso_knots_y_21: Vec<f64>,
}

impl CsgdModel {
    fn params_for_input(&self, inp: &MlMosInput) -> Option<(f64, f64, f64)> {
        if !self.enabled || self.theta.len() < 19 {
            return None;
        }
        let pop = (inp.det_pop_pct / 100.0).clamp(0.005, 0.995);
        let qpf = inp.ens_precip_in.clamp(0.0, 15.0);
        let logit_p = (pop / (1.0 - pop)).ln();
        let log_q = (qpf / 0.12).ln_1p();
        let sqrt_q = qpf.sqrt();
        let dew_n = (inp.dewpoint_mean_f - 55.0) / 20.0;
        let rh_n = (inp.rh_mean_pct - 65.0) / 25.0;
        let diurn_n = ((inp.ens_high_f - inp.ens_low_f) / 20.0).clamp(0.0, 2.5);
        let cld_n = (inp.cloud_cover_pct - 50.0) / 50.0;
        let cos_d = (2.0 * std::f64::consts::PI * (inp.day_of_year as f64 / 365.25)).cos();
        let conv_i = ((-cos_d + 1.0) * 0.5 * (dew_n + 0.5).max(0.0) * diurn_n).clamp(0.0, 3.0);

        let th = &self.theta;
        let softplus = |v: f64| -> f64 {
            if v > 25.0 {
                v
            } else {
                v.clamp(-30.0, 25.0).exp().ln_1p()
            }
        };

        let lin_mu = th[0]
            + th[1] * logit_p
            + th[2] * log_q
            + th[3] * sqrt_q
            + th[4] * qpf
            + th[5] * rh_n
            + th[6] * dew_n;
        let mu = (self.mu_clim_in * (softplus(lin_mu) / std::f64::consts::LN_2)).clamp(1e-4, 25.0);

        let gamma_p = 0.35 + 0.55 / (1.0 + (-th[7].clamp(-8.0, 8.0)).exp());
        let log_sig = (th[8] + th[9] * pop + th[10] * log_q + th[11] * conv_i + th[12] * cos_d)
            .clamp(-4.0, 3.0);
        let sigma = (mu.powf(gamma_p) * log_sig.exp()).clamp(5e-4, 25.0);

        let lin_sh =
            th[13] + th[14] * logit_p + th[15] * pop + th[16] * log_q + th[17] * cld_n + th[18] * conv_i;
        let shift = -(mu * softplus(lin_sh)).clamp(0.0, 15.0);
        Some((mu, sigma, shift))
    }

    fn eval_with_raw_p01(&self, inp: &MlMosInput, x_pop: &[f64]) -> Option<(CsgdExceedance, f64)> {
        let (mu, sigma, shift) = self.params_for_input(inp)?;
        let k = ((mu / sigma).powi(2)).clamp(0.02, 250.0);
        let sc = ((sigma * sigma) / mu).clamp(1e-5, 25.0);

        let exc = |tau: f64| -> f64 {
            let x = ((tau - shift).max(0.0)) / sc;
            (1.0 - regularized_gamma_p(k, x)).clamp(0.0, 1.0)
        };

        let mut p01 = exc(0.01);
        if !self.pop01_residual_trees.is_empty() {
            let pc = p01.clamp(0.005, 0.995);
            let z0 = (pc / (1.0 - pc)).ln();
            let res: f64 = self.pop01_residual_trees.iter().map(|t| t.eval(x_pop)).sum();
            p01 = 1.0 / (1.0 + (-(z0 + res).clamp(-20.0, 20.0)).exp());
        }
        let p10 = exc(0.10).min(p01);
        let p25 = exc(0.25).min(p10);
        let p50 = exc(0.50).min(p25);
        let p100 = exc(1.00).min(p50);
        let p200 = exc(2.00).min(p100);

        let cdf_zero = regularized_gamma_p(k, (-shift).max(0.0) / sc);
        let solve_quantile = |u: f64| -> f64 {
            if cdf_zero >= u {
                return 0.0;
            }
            let mut lo = 0.0_f64;
            let mut hi = (mu + 12.0 * sigma).clamp(0.25, 25.0);
            while regularized_gamma_p(k, ((hi - shift).max(0.0)) / sc) < u && hi < 25.0 {
                hi = (hi * 1.8).min(25.0);
            }
            for _ in 0..30 {
                let mid = 0.5 * (lo + hi);
                if regularized_gamma_p(k, ((mid - shift).max(0.0)) / sc) < u {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            ((0.5 * (lo + hi)) * 100.0).round() / 100.0
        };

        let to_pct = |p: f64| -> u8 { (p * 100.0).round().clamp(0.0, 99.0) as u8 };
        Some((
            CsgdExceedance {
                p_01_pct: to_pct(p01),
                p_10_pct: to_pct(p10),
                p_25_pct: to_pct(p25),
                p_50_pct: to_pct(p50),
                p_100_pct: to_pct(p100),
                p_200_pct: to_pct(p200),
                q50_in: solve_quantile(0.50),
                q90_in: solve_quantile(0.90),
            },
            p01.clamp(0.0, 1.0),
        ))
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SeasonalMondrianPair {
    /// Scaled CQR-r lower nonconformity quantile (Sesia & Romano 2021) for this meteorological season.
    #[serde(default)]
    pub q_lo: f64,
    /// Scaled CQR-r upper nonconformity quantile (Sesia & Romano 2021) for this meteorological season.
    #[serde(default)]
    pub q_hi: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct MondrianCqrCalibration {
    #[serde(default)]
    pub enabled: bool,
    /// When true, `q_lo`/`q_hi` multiply local quantile spread `(q90 - q10)` (`CQR-r`);
    /// when false, they apply as additive seasonal °F margins.
    #[serde(default)]
    pub scaled: bool,
    #[serde(default)]
    pub djf: SeasonalMondrianPair,
    #[serde(default)]
    pub mam: SeasonalMondrianPair,
    #[serde(default)]
    pub jja: SeasonalMondrianPair,
    #[serde(default)]
    pub son: SeasonalMondrianPair,
}

impl MondrianCqrCalibration {
    fn for_doy(&self, doy: u32) -> &SeasonalMondrianPair {
        // Meteorological seasons by day-of-year:
        // DJF: Dec (335..=366) & Jan-Feb (1..=59)
        // MAM: Mar-May (60..=151)
        // JJA: Jun-Aug (152..=243)
        // SON: Sep-Nov (244..=334)
        match doy {
            60..=151 => &self.mam,
            152..=243 => &self.jja,
            244..=334 => &self.son,
            _ => &self.djf,
        }
    }
}

/// Online Clipped Conformal PID / AgACI controller (Angelopoulos et al. 2023 NeurIPS; Gibbs & Candès 2021):
/// Replaces static deadband scaling with recursive Proportional + anti-windup Integral control targeting exact
/// 80.0% (`1 - alpha = 0.80`) interval coverage over live Arkansas ASOS verification.
static ACI_HIGH_SCALE_MILLIS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1000);
static ACI_LOW_SCALE_MILLIS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1000);
static ACI_HIGH_INT_MILLIS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
static ACI_LOW_INT_MILLIS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// Updates live online Clipped Conformal PID multipliers from true closed-loop Arkansas ASOS interval coverage.
/// Target coverage `1 - alpha = 0.80`:
///   - `err_t = 0.80 - cov_t` (positive when under-covering -> widen intervals; negative -> tighten)
///   - `I_t = clamp(0.82 * I_{t-1} + err_t, -0.25, +0.25)` (leaky anti-windup integral for regime shifts)
///   - `scale = clamp(exp(1.15 * err_t + 0.65 * I_t), 0.85, 1.38)`
pub fn update_online_aci_scales(high_cov_80: Option<f64>, low_cov_80: Option<f64>) {
    use std::sync::atomic::Ordering;
    const TARGET_COV: f64 = 0.80;
    let step_pid = |cov: f64, int_atom: &std::sync::atomic::AtomicI64| -> u64 {
        let c = cov.clamp(0.0, 1.0);
        let err = TARGET_COV - c;
        let prev_i = int_atom.load(Ordering::Relaxed) as f64 / 1000.0;
        let next_i = (0.82 * prev_i + err).clamp(-0.25, 0.25);
        int_atom.store((next_i * 1000.0).round() as i64, Ordering::Relaxed);
        let log_scale = 1.15 * err + 0.65 * next_i;
        let scale = log_scale.exp().clamp(0.85, 1.38);
        (scale * 1000.0).round() as u64
    };
    match high_cov_80.filter(|v| v.is_finite()) {
        Some(hc) => ACI_HIGH_SCALE_MILLIS.store(step_pid(hc, &ACI_HIGH_INT_MILLIS), Ordering::Relaxed),
        None => {
            ACI_HIGH_INT_MILLIS.store(0, Ordering::Relaxed);
            ACI_HIGH_SCALE_MILLIS.store(1000, Ordering::Relaxed);
        }
    }
    match low_cov_80.filter(|v| v.is_finite()) {
        Some(lc) => ACI_LOW_SCALE_MILLIS.store(step_pid(lc, &ACI_LOW_INT_MILLIS), Ordering::Relaxed),
        None => {
            ACI_LOW_INT_MILLIS.store(0, Ordering::Relaxed);
            ACI_LOW_SCALE_MILLIS.store(1000, Ordering::Relaxed);
        }
    }
}

pub fn current_aci_scales() -> (f64, f64) {
    use std::sync::atomic::Ordering;
    let hs = (ACI_HIGH_SCALE_MILLIS.load(Ordering::Relaxed) as f64 / 1000.0).clamp(0.85, 1.38);
    let ls = (ACI_LOW_SCALE_MILLIS.load(Ordering::Relaxed) as f64 / 1000.0).clamp(0.85, 1.38);
    (hs, ls)
}

#[derive(Debug, Clone, Deserialize)]
struct MlMosArtifact {
    version: u32,
    train_rows: usize,
    holdout_rows: usize,
    #[serde(default)]
    hourly_train_rows: usize,
    #[serde(default)]
    hourly_holdout_rows: usize,
    metrics: MlMosMetrics,
    high_bias_model: RegModel,
    low_bias_model: RegModel,
    // ML-MOS v4/v5 calibrated 10th/90th percentile post-correction residual quantile heads (centered at 0°F)
    #[serde(default)]
    high_q10_model: RegModel,
    #[serde(default)]
    high_q90_model: RegModel,
    #[serde(default)]
    low_q10_model: RegModel,
    #[serde(default)]
    low_q90_model: RegModel,
    // ML-MOS v5.1 Seasonal Mondrian + Scaled CQR-r calibration (Sesia & Romano 2021; Romano et al. 2020)
    #[serde(default)]
    high_mondrian_cqr: MondrianCqrCalibration,
    #[serde(default)]
    low_mondrian_cqr: MondrianCqrCalibration,
    wet_prob_model: ProbModel,
    // Phase 1 ML-MOS v3 hourly & winter multi-hazard heads (backwards-compatible via #[serde(default)])
    #[serde(default)]
    hourly_temp_bias_model: RegModel,
    #[serde(default)]
    hourly_dewpoint_bias_model: RegModel,
    #[serde(default)]
    hourly_gust_bias_model: RegModel,
    #[serde(default)]
    winter_frozen_prob_model: ProbModel,
    #[serde(default)]
    winter_ice_prob_model: ProbModel,
    #[serde(default)]
    csgd_model: CsgdModel,
    // ML-MOS v9 31-feature sub-daily pre-dawn radiative-decoupling & evening-fropa Daily Low heads
    #[serde(default)]
    low_bias_subdaily_model: RegModel,
    #[serde(default)]
    low_q10_subdaily_model: RegModel,
    #[serde(default)]
    low_q90_subdaily_model: RegModel,
    #[serde(default)]
    low_mondrian_cqr_subdaily: MondrianCqrCalibration,
    // ML-MOS v9 Ranjan & Gneiting (2010) Log-Odds Extremized PoP + CSGD P(>=0.01") calibrator
    #[serde(default)]
    pop_extremizer: PopExtremizerConfig,
}

#[derive(Debug)]
struct MlMosLiveState {
    path: PathBuf,
    last_check_epoch: AtomicI64,
    inner: RwLock<(Option<SystemTime>, Option<Arc<MlMosArtifact>>)>,
}

#[derive(Debug, Clone)]
pub struct MlMosEngine {
    data_dir: String,
    state: Arc<MlMosLiveState>,
}

impl Default for MlMosEngine {
    fn default() -> Self {
        Self {
            data_dir: String::new(),
            state: Arc::new(MlMosLiveState {
                path: PathBuf::new(),
                last_check_epoch: AtomicI64::new(0),
                inner: RwLock::new((None, None)),
            }),
        }
    }
}

#[derive(Debug, Clone, Default)]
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
    /// Optional sub-daily pre-dawn (`02–07 CT`) & evening-fropa (`19–23 CT` vs `00–09 CT`) predictors (`ML-MOS v9`).
    /// When `None`, `predict_daily_adjustments` cleanly falls back to the 25-feature daily `low_bias_model`.
    pub predawn_wind_mph: Option<f64>,
    pub predawn_cloud_pct: Option<f64>,
    pub predawn_dew_f: Option<f64>,
    pub evening_fropa_drop_f: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MlMosAdjustment {
    pub high_delta_f: f64,
    pub low_delta_f: f64,
    pub calibrated_pop_pct: Option<f64>,
    /// Statistically calibrated High display half-width (°F) derived from ML-MOS v4 p10/p90 quantiles.
    pub high_half_width_f: Option<f64>,
    /// Statistically calibrated Low display half-width (°F) derived from ML-MOS v4 p10/p90 quantiles.
    pub low_half_width_f: Option<f64>,
    /// Asymmetric CQR lower/upper core tail distances (°F) around the calibrated High/Low center.
    pub high_lo_tail_f: Option<f64>,
    pub high_hi_tail_f: Option<f64>,
    pub low_lo_tail_f: Option<f64>,
    pub low_hi_tail_f: Option<f64>,
    /// Scheuerer & Hamill (2015) CSGD sub-grid 24h rainfall exceedance probabilities & quantiles.
    pub csgd: Option<CsgdExceedance>,
}

/// Exact 26-feature hourly input mirrored 1-to-1 with `training/scripts/train_ml_mos_v3.py`.
#[derive(Debug, Clone)]
pub struct MlMosHourlyInput {
    pub ens_temp_f: f64,
    pub ens_dew_f: f64,
    pub nbm_minus_gfs_temp_f: f64,
    pub nbm_minus_gfs_dew_f: f64,
    pub wind_mph: f64,
    pub gust_mph: f64,
    pub wind_dir_deg: f64,
    pub cloud_cover_pct: f64,
    pub pop_pct: f64,
    pub precip_in: f64,
    pub lead_h: f64,
    pub local_hour: u32,
    pub day_of_year: u32,
    pub lat: f64,
    pub lon: f64,
    pub eval_winter_ptype: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MlMosHourlyAdjustment {
    pub temp_delta_f: f64,
    pub dewpoint_delta_f: f64,
    pub gust_delta_mph: f64,
    /// Calibrated probability (0..1) that cold precipitation is wintry (`SN`/`PL`/`FZRA`) vs liquid `RA`.
    pub winter_frozen_prob: Option<f64>,
    /// Calibrated conditional probability (0..1) that wintry precipitation is ice/sleet (`FZRA`/`PL`) vs `SN`.
    pub winter_ice_prob: Option<f64>,
}

/// Magnus formula relative humidity (%) from air temperature and dewpoint (°F).
pub fn magnus_rh_pct(temp_f: f64, dew_f: f64) -> f64 {
    let tc = (temp_f - 32.0) * (5.0 / 9.0);
    let dc = (dew_f.min(temp_f) - 32.0) * (5.0 / 9.0);
    let es = (17.625 * tc / (243.04 + tc)).exp();
    let e = (17.625 * dc / (243.04 + dc)).exp();
    (100.0 * e / es.max(1e-6)).clamp(5.0, 100.0)
}

/// Stull (2011) analytical wet-bulb temperature (°F), bit-exact mirror of `train_ml_mos_v3.py`.
pub fn stull_wet_bulb_f(temp_f: f64, rh_pct: f64) -> f64 {
    let tc = (temp_f - 32.0) * (5.0 / 9.0);
    let rh = rh_pct.clamp(5.0, 100.0);
    let tw_c = tc * (0.151977 * (rh + 8.313659).sqrt()).atan()
        + (tc + rh).atan()
        - (rh - 1.676331).atan()
        + 0.00391838 * rh.powf(1.5) * (0.023101 * rh).atan()
        - 4.686035;
    tw_c * 1.8 + 32.0
}

/// Estimates Arkansas surface elevation (ft MSL) for any `(lat, lon)` fallback outside the 1 km DEM.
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
        let mtime = std::fs::metadata(&path).ok().and_then(|m| m.modified().ok());
        let now_ep = chrono::Utc::now().timestamp();
        match std::fs::read_to_string(&path) {
            Ok(raw) => match serde_json::from_str::<MlMosArtifact>(&raw) {
                Ok(art) => {
                    info!(
                        "Loaded Arkansas ML-MOS v{} (daily {}/{} rows, hourly {}/{} rows; active heads: hi={}, lo={}, pop={}, hr_temp={}, hr_dew={}, hr_gust={}, winter_frozen={}, winter_ice={}; holdout MAE hi {:.2}->{:.2}°F, lo {:.2}->{:.2}°F, hr_temp {:.2}->{:.2}°F, hr_dew {:.2}->{:.2}°F, gust {:.2}->{:.2} mph)",
                        art.version,
                        art.train_rows,
                        art.holdout_rows,
                        art.hourly_train_rows,
                        art.hourly_holdout_rows,
                        art.high_bias_model.enabled,
                        art.low_bias_model.enabled,
                        art.wet_prob_model.enabled,
                        art.hourly_temp_bias_model.enabled,
                        art.hourly_dewpoint_bias_model.enabled,
                        art.hourly_gust_bias_model.enabled,
                        art.winter_frozen_prob_model.enabled,
                        art.winter_ice_prob_model.enabled,
                        art.metrics.base_high_mae_f,
                        art.metrics.ml_high_mae_f,
                        art.metrics.base_low_mae_f,
                        art.metrics.ml_low_mae_f,
                        art.metrics.base_hourly_temp_mae_f,
                        art.metrics.ml_hourly_temp_mae_f,
                        art.metrics.base_hourly_dew_mae_f,
                        art.metrics.ml_hourly_dew_mae_f,
                        art.metrics.base_hourly_gust_mae_mph,
                        art.metrics.ml_hourly_gust_mae_mph,
                    );
                    Self {
                        data_dir: data_dir.to_string(),
                        state: Arc::new(MlMosLiveState {
                            path,
                            last_check_epoch: AtomicI64::new(now_ep),
                            inner: RwLock::new((mtime, Some(Arc::new(art)))),
                        }),
                    }
                }
                Err(e) => {
                    warn!("Failed to parse {:?}: {}; ML-MOS disabled.", path, e);
                    Self {
                        data_dir: data_dir.to_string(),
                        state: Arc::new(MlMosLiveState {
                            path,
                            last_check_epoch: AtomicI64::new(now_ep),
                            inner: RwLock::new((mtime, None)),
                        }),
                    }
                }
            },
            Err(_) => {
                warn!("Arkansas ML-MOS artifact {:?} not found; ML-MOS disabled.", path);
                Self {
                    data_dir: data_dir.to_string(),
                    state: Arc::new(MlMosLiveState {
                        path,
                        last_check_epoch: AtomicI64::new(now_ep),
                        inner: RwLock::new((None, None)),
                    }),
                }
            }
        }
    }

    /// Lightweight 60s `mtime` hot-reload check so weekly/biweekly retrains activate with zero restart!
    fn current_artifact(&self) -> Option<Arc<MlMosArtifact>> {
        let now_ep = chrono::Utc::now().timestamp();
        let prev_ep = self.state.last_check_epoch.load(Ordering::Relaxed);
        if now_ep - prev_ep >= 60
            && !self.state.path.as_os_str().is_empty()
            && self
                .state
                .last_check_epoch
                .compare_exchange(prev_ep, now_ep, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            if let Some(mt) = std::fs::metadata(&self.state.path)
                .ok()
                .and_then(|m| m.modified().ok())
            {
                let changed = self
                    .state
                    .inner
                    .read()
                    .ok()
                    .map(|g| g.0 != Some(mt))
                    .unwrap_or(false);
                if changed {
                    if let Ok(raw) = std::fs::read_to_string(&self.state.path) {
                        if let Ok(fresh) = serde_json::from_str::<MlMosArtifact>(&raw) {
                            info!(
                                "Hot-reloaded Arkansas ML-MOS v{} from {:?}",
                                fresh.version, self.state.path
                            );
                            if let Ok(mut w) = self.state.inner.write() {
                                *w = (Some(mt), Some(Arc::new(fresh)));
                            }
                        }
                    }
                }
            }
        }
        self.state
            .inner
            .read()
            .ok()
            .and_then(|g| g.1.as_ref().cloned())
    }

    pub fn data_dir(&self) -> &str {
        &self.data_dir
    }

    pub fn is_active(&self) -> bool {
        self.current_artifact()
            .as_deref()
            .map(|a| {
                a.high_bias_model.enabled
                    || a.low_bias_model.enabled
                    || a.wet_prob_model.enabled
                    || a.csgd_model.enabled
                    || a.hourly_temp_bias_model.enabled
                    || a.hourly_dewpoint_bias_model.enabled
                    || a.hourly_gust_bias_model.enabled
                    || a.winter_frozen_prob_model.enabled
            })
            .unwrap_or(false)
    }

    pub fn has_hourly_models(&self) -> bool {
        self.current_artifact()
            .as_deref()
            .map(|a| {
                a.hourly_temp_bias_model.enabled
                    || a.hourly_dewpoint_bias_model.enabled
                    || a.hourly_gust_bias_model.enabled
                    || a.winter_frozen_prob_model.enabled
            })
            .unwrap_or(false)
    }

    pub fn model_badge(&self) -> String {
        match self.current_artifact().as_deref() {
            Some(a) if a.version >= 9 && (a.low_bias_subdaily_model.enabled || a.pop_extremizer.enabled) => {
                format!(
                    "Arkansas ML-MOS v{} (Sub-Daily Nocturnal Low + Log-Odds CSGD PoP + Mondrian CQR-r)",
                    a.version
                )
            }
            Some(a) if a.version >= 8 && a.csgd_model.enabled => {
                format!("Arkansas ML-MOS v{} (CSGD Sub-Grid Rain + Mondrian CQR-r + PID)", a.version)
            }
            Some(a) if a.version >= 5 && self.has_hourly_models() => {
                format!("Arkansas ML-MOS v{} (Seasonal Mondrian CQR-r + Conformal PID)", a.version)
            }
            Some(a) if a.version >= 4 && self.has_hourly_models() => {
                format!("Arkansas ML-MOS v{} (Quantile + Multi-Hazard LightGBM)", a.version)
            }
            Some(a) if a.version >= 3 && self.has_hourly_models() => {
                format!("Arkansas ML-MOS v{} (Hourly + Multi-Hazard LightGBM)", a.version)
            }
            Some(a) => format!("Arkansas ML-MOS v{} (LightGBM)", a.version),
            None => "Arkansas ML-MOS (LightGBM)".to_string(),
        }
    }

    #[allow(dead_code)]
    pub fn metrics(&self) -> Option<MlMosMetrics> {
        self.current_artifact().map(|a| a.metrics.clone())
    }

    /// Instant (<1 µs) lookup of exact 1 km USGS DEM elevation & Cold-Drainage Index (`ring_mean - center`).
    fn resolve_topo(&self, lat: f64, lon: f64) -> (f64, f64) {
        if let Some(tp) = topo::lookup_point_topo(&self.data_dir, lat, lon) {
            // In topo.rs, tpi_ft = center - ring_mean, so cdi_ft (ring_mean - center) = -tpi_ft
            (tp.elev_ft, -tp.tpi_ft)
        } else {
            (estimate_arkansas_elevation_ft(lat, lon), 0.0)
        }
    }

    pub fn predict_daily_adjustments(&self, inp: &MlMosInput) -> MlMosAdjustment {
        let Some(art) = self.current_artifact() else {
            return MlMosAdjustment::default();
        };

        let angle = 2.0 * std::f64::consts::PI * (inp.day_of_year as f64 / 365.25);
        let sin_doy = angle.sin();
        let cos_doy = angle.cos();
        let (elev_ft, cdi_ft) = self.resolve_topo(inp.lat, inp.lon);
        let diurnal = (inp.ens_high_f - inp.ens_low_f).max(0.0);

        let calm_clear_idx =
            (100.0 - inp.cloud_cover_pct).max(0.0) / (inp.wind_mean_mph.max(0.0) + 2.0);
        let dewpoint_dep_f = (inp.ens_high_f - inp.dewpoint_mean_f).max(0.0);

        let cdi_x_calm_clear = cdi_ft * calm_clear_idx;
        let low_minus_dew_f = inp.ens_low_f - inp.dewpoint_mean_f;
        let wind_x_diurnal = inp.wind_mean_mph.max(0.0) * diurnal;
        let clear_x_cos_doy = (100.0 - inp.cloud_cover_pct).max(0.0) * cos_doy;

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
            cdi_ft,
            cdi_x_calm_clear,
            low_minus_dew_f,
            wind_x_diurnal,
            clear_x_cos_doy,
        ];

        // Taper Day-1 ML-MOS correction gently at longer lead days so Days 5–7 stay conservative
        let lead_scale = match inp.lead_day {
            0 | 1 => 1.0,
            2 => 0.80,
            3 => 0.60,
            _ => 0.40,
        };

        let hi_clip = if art.high_bias_model.clip_abs_f.is_finite() {
            art.high_bias_model.clip_abs_f.abs()
        } else {
            0.0
        };
        let high_delta_f = if art.high_bias_model.enabled {
            (art.high_bias_model.eval(&x_temp) * lead_scale).clamp(-hi_clip, hi_clip)
        } else {
            0.0
        };

        let has_subdaily = inp.predawn_wind_mph.is_some()
            || inp.predawn_cloud_pct.is_some()
            || inp.predawn_dew_f.is_some()
            || inp.evening_fropa_drop_f.is_some();
        let pw = inp
            .predawn_wind_mph
            .filter(|v| v.is_finite())
            .unwrap_or(inp.wind_mean_mph)
            .clamp(0.0, 60.0);
        let pc = inp
            .predawn_cloud_pct
            .filter(|v| v.is_finite())
            .unwrap_or(inp.cloud_cover_pct)
            .clamp(0.0, 100.0);
        let pcc = (100.0 - pc).max(0.0) / (pw + 2.0);
        let p_cdi_decouple = cdi_ft * pcc;
        let eve_drop = inp
            .evening_fropa_drop_f
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
            .clamp(-25.0, 15.0);
        let p_dew = inp
            .predawn_dew_f
            .filter(|v| v.is_finite())
            .unwrap_or(inp.dewpoint_mean_f);
        let p_dew_dep = (inp.ens_low_f - p_dew).clamp(-10.0, 35.0);

        let mut x_low_v9 = [0.0_f64; 31];
        x_low_v9[..25].copy_from_slice(&x_temp);
        x_low_v9[25] = pw;
        x_low_v9[26] = pc;
        x_low_v9[27] = pcc;
        x_low_v9[28] = p_cdi_decouple;
        x_low_v9[29] = eve_drop;
        x_low_v9[30] = p_dew_dep;

        let use_subdaily_lo = has_subdaily && art.low_bias_subdaily_model.enabled;
        let active_lo_mod = if use_subdaily_lo {
            &art.low_bias_subdaily_model
        } else {
            &art.low_bias_model
        };
        let lo_clip = if active_lo_mod.clip_abs_f.is_finite() {
            active_lo_mod.clip_abs_f.abs()
        } else {
            0.0
        };
        let low_delta_f = if active_lo_mod.enabled {
            let raw_eval = if use_subdaily_lo {
                active_lo_mod.eval(&x_low_v9)
            } else {
                active_lo_mod.eval(&x_temp)
            };
            (raw_eval * lead_scale).clamp(-lo_clip, lo_clip)
        } else {
            0.0
        };

        // Exact post-correction asymmetric Split-CQR / Seasonal Mondrian CQR-r [p10, p90] tails.
        // CRITICAL: `q10` & `q90` models are trained on post-correction residuals `obs - (ens + p50_delta)`
        // centered at 0.0°F (raw_q10 < 0, raw_q90 > 0) — NEVER subtract `high_delta_f`/`low_delta_f`!
        let (aci_hi_scale, aci_lo_scale) = current_aci_scales();
        let eval_cqr_tails = |q10_m: &RegModel,
                              q90_m: &RegModel,
                              mondrian: &MondrianCqrCalibration,
                              aci_scale: f64,
                              x_feat: &[f64]|
         -> (Option<f64>, Option<f64>, Option<f64>) {
            if !q10_m.enabled || !q90_m.enabled {
                return (None, None, None);
            }
            let raw_q10 = q10_m.eval(x_feat);
            let raw_q90 = q90_m.eval(x_feat);
            let (cal_q10, cal_q90) = if mondrian.enabled {
                let p = mondrian.for_doy(inp.day_of_year);
                if mondrian.scaled {
                    let w = (raw_q90 - raw_q10).max(1.5);
                    (raw_q10 - p.q_lo * w, raw_q90 + p.q_hi * w)
                } else {
                    (raw_q10 - p.q_lo, raw_q90 + p.q_hi)
                }
            } else {
                (raw_q10, raw_q90)
            };
            // Lead-day variance grows slightly past Day 1, never shrinks below calibrated Day-1 residuals
            let tail_lead_growth = match inp.lead_day {
                0 | 1 => 1.0,
                2 => 1.08,
                3 => 1.15,
                _ => 1.22,
            };
            let lo_t = ((-cal_q10).max(1.0) * tail_lead_growth * aci_scale).clamp(1.0, 7.5);
            let hi_t = (cal_q90.max(1.0) * tail_lead_growth * aci_scale).clamp(1.0, 7.5);
            let hw = (0.5 * (lo_t + hi_t)).clamp(1.0, 7.5);
            (Some(hw), Some(lo_t), Some(hi_t))
        };
        let (high_half_width_f, high_lo_tail_f, high_hi_tail_f) = eval_cqr_tails(
            &art.high_q10_model,
            &art.high_q90_model,
            &art.high_mondrian_cqr,
            aci_hi_scale,
            &x_temp,
        );
        let (low_half_width_f, low_lo_tail_f, low_hi_tail_f) =
            if use_subdaily_lo && art.low_q10_subdaily_model.enabled && art.low_q90_subdaily_model.enabled {
                eval_cqr_tails(
                    &art.low_q10_subdaily_model,
                    &art.low_q90_subdaily_model,
                    &art.low_mondrian_cqr_subdaily,
                    aci_lo_scale,
                    &x_low_v9,
                )
            } else {
                eval_cqr_tails(
                    &art.low_q10_model,
                    &art.low_q90_model,
                    &art.low_mondrian_cqr,
                    aci_lo_scale,
                    &x_temp,
                )
            };

        let p_clip = (inp.det_pop_pct / 100.0).clamp(0.015, 0.985);
        let logit_pop = (p_clip / (1.0 - p_clip)).ln();
        let log_qpf = (inp.ens_precip_in.max(0.0) * 10.0).ln_1p();
        let rh_x_pop = inp.rh_mean_pct * (inp.det_pop_pct.clamp(0.0, 100.0) / 100.0);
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
            logit_pop,
            log_qpf,
            rh_x_pop,
        ];

        let csgd_pair = art.csgd_model.eval_with_raw_p01(inp, &x_pop);
        let csgd = csgd_pair.map(|(c, _)| c);
        let csgd_p01_raw = csgd_pair.map(|(_, p)| p);
        let gbdt_prob = if art.wet_prob_model.enabled {
            art.wet_prob_model.eval_prob(&x_pop)
        } else {
            None
        };

        let calibrated_pop_pct = if art.pop_extremizer.enabled && (csgd_p01_raw.is_some() || gbdt_prob.is_some()) {
            let ext = &art.pop_extremizer;
            let p_det = (inp.det_pop_pct / 100.0).clamp(0.008, 0.992);
            let p_csgd = csgd_p01_raw.unwrap_or(p_det).clamp(0.008, 0.992);
            let p_gbdt = gbdt_prob.unwrap_or(p_det).clamp(0.008, 0.992);
            let z = ext.bias_logit
                + ext.w_det_logit * (p_det / (1.0 - p_det)).ln()
                + ext.w_csgd_logit * (p_csgd / (1.0 - p_csgd)).ln()
                + ext.w_gbdt_logit * (p_gbdt / (1.0 - p_gbdt)).ln();
            let mut p = 1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp());
            if ext.use_isotonic_knots && ext.iso_knots_y_21.len() == 21 {
                let scaled = (p * 20.0).clamp(0.0, 20.0);
                let i0 = (scaled.floor() as usize).min(19);
                let frac = scaled - (i0 as f64);
                p = ext.iso_knots_y_21[i0] * (1.0 - frac) + ext.iso_knots_y_21[i0 + 1] * frac;
            }
            Some((p * 100.0).clamp(0.0, 100.0))
        } else if art.csgd_model.enabled && art.csgd_model.use_for_pop01 {
            csgd.map(|c| c.p_01_pct as f64)
        } else if let Some(gp) = gbdt_prob {
            Some((gp * 100.0).clamp(0.0, 100.0))
        } else {
            csgd.map(|c| c.p_01_pct as f64)
        };

        MlMosAdjustment {
            high_delta_f,
            low_delta_f,
            calibrated_pop_pct,
            high_half_width_f,
            low_half_width_f,
            high_lo_tail_f,
            high_hi_tail_f,
            low_lo_tail_f,
            low_hi_tail_f,
            csgd,
        }
    }

    /// Evaluates all Phase 1 ML-MOS v3 hourly & winter multi-hazard heads in ~15 microseconds.
    pub fn predict_hourly_adjustments(&self, inp: &MlMosHourlyInput) -> MlMosHourlyAdjustment {
        let Some(art) = self.current_artifact() else {
            return MlMosHourlyAdjustment::default();
        };
        if !self.has_hourly_models() {
            return MlMosHourlyAdjustment::default();
        }

        let dew = inp.ens_dew_f.min(inp.ens_temp_f);
        let dewpoint_dep_f = (inp.ens_temp_f - dew).max(0.0);
        let rh = magnus_rh_pct(inp.ens_temp_f, dew);
        let tw = stull_wet_bulb_f(inp.ens_temp_f, rh);
        let wind = if inp.wind_mph.is_finite() {
            inp.wind_mph.clamp(0.0, 80.0)
        } else {
            0.0
        };
        let gust = if inp.gust_mph.is_finite() {
            inp.gust_mph.clamp(wind, 110.0)
        } else {
            wind
        };
        let gust_excess = (gust - wind).max(0.0);
        let wdir_rad = if inp.wind_dir_deg.is_finite() {
            inp.wind_dir_deg.to_radians()
        } else {
            std::f64::consts::PI
        };
        let sin_wdir = wdir_rad.sin();
        let cos_wdir = wdir_rad.cos();
        let sky = if inp.cloud_cover_pct.is_finite() {
            inp.cloud_cover_pct.clamp(0.0, 100.0)
        } else {
            50.0
        };
        let calm_clear_idx = (100.0 - sky).max(0.0) / (wind + 2.0);
        let hr_angle = 2.0 * std::f64::consts::PI * ((inp.local_hour % 24) as f64 / 24.0);
        let sin_hr = hr_angle.sin();
        let cos_hr = hr_angle.cos();
        let doy_angle = 2.0 * std::f64::consts::PI * (inp.day_of_year as f64 / 365.25);
        let sin_doy = doy_angle.sin();
        let cos_doy = doy_angle.cos();
        let (elev_ft, cdi_ft) = self.resolve_topo(inp.lat, inp.lon);

        let x_hr = [
            inp.ens_temp_f,
            dew,
            dewpoint_dep_f,
            rh,
            tw,
            inp.nbm_minus_gfs_temp_f,
            inp.nbm_minus_gfs_temp_f.abs(),
            inp.nbm_minus_gfs_dew_f,
            wind,
            gust,
            gust_excess,
            sin_wdir,
            cos_wdir,
            sky,
            calm_clear_idx,
            inp.pop_pct.clamp(0.0, 100.0),
            inp.precip_in.clamp(0.0, 10.0),
            inp.lead_h.clamp(1.0, 36.0),
            sin_hr,
            cos_hr,
            sin_doy,
            cos_doy,
            inp.lat,
            inp.lon,
            elev_ft,
            cdi_ft,
        ];

        let temp_delta_f = art.hourly_temp_bias_model.eval(&x_hr);
        let dewpoint_delta_f = art.hourly_dewpoint_bias_model.eval(&x_hr);
        // ASOS METARs only emit Gxx gust tokens when gusts reach ~18.5-21 mph and exceed sustained wind by >=10 kt.
        // Smoothly gate the gust head to truly gusty/breezy regimes (>=18-23 mph gust or >=12-16 mph sustained) so
        // truncated-sample selection bias never inflates calm/light afternoon winds by +5 to +9 mph.
        let gust_gate = ((gust - 18.0) / 5.0).max((wind - 12.0) / 4.0).clamp(0.0, 1.0);
        let gust_delta_mph = if gust_gate > 0.0 {
            art.hourly_gust_bias_model.eval(&x_hr) * gust_gate
        } else {
            0.0
        };

        // Gate winter p-type evaluation on either raw or bias-adjusted temperature <= 44°F so Arctic surges
        // aren't missed, while evaluating `winter_frozen_prob_model` and `winter_ice_prob_model` on RAW
        // `(ens_temp_f, dew, dep, rh, tw)` to match `train_ml_mos_v6.py:815–841` 1-to-1!
        let winter_gate_temp = inp.ens_temp_f.min(inp.ens_temp_f + temp_delta_f);
        let (winter_frozen_prob, winter_ice_prob) = if inp.eval_winter_ptype && winter_gate_temp <= 44.0 {
            let x_win = [
                inp.ens_temp_f,
                dew,
                dewpoint_dep_f,
                rh,
                tw,
                inp.nbm_minus_gfs_temp_f,
                wind,
                sin_wdir,
                cos_wdir,
                sin_hr,
                cos_hr,
                sin_doy,
                cos_doy,
                inp.lat,
                inp.lon,
                elev_ft,
                cdi_ft,
            ];
            let pf = art.winter_frozen_prob_model.eval_prob(&x_win);
            let pi = if pf.unwrap_or(0.0) >= 0.30 {
                art.winter_ice_prob_model.eval_prob(&x_win)
            } else {
                None
            };
            (pf, pi)
        } else {
            (None, None)
        };

        MlMosHourlyAdjustment {
            temp_delta_f,
            dewpoint_delta_f,
            gust_delta_mph,
            winter_frozen_prob,
            winter_ice_prob,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_node_traversal_and_v3_models_work() {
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

        // Verify live trained Arkansas ML-MOS v3 JSON loads cleanly & all heads produce bounded outputs
        let eng = MlMosEngine::load("data");
        assert!(eng.is_active(), "ML-MOS v3 should load active from backend-rs/data");
        assert!(eng.has_hourly_models(), "ML-MOS v3 hourly heads should be active");

        let adj = eng.predict_daily_adjustments(&MlMosInput {
            ens_high_f: 72.0,
            ens_low_f: 48.0,
            model_hi_spread_f: 2.0,
            model_lo_spread_f: 2.5,
            nbm_minus_gfs_hi_f: 1.0,
            nbm_minus_gfs_lo_f: -1.0,
            dewpoint_mean_f: 44.0,
            rh_mean_pct: 58.0,
            wind_mean_mph: 4.0,
            cloud_cover_pct: 15.0,
            ens_precip_in: 0.0,
            det_pop_pct: 5.0,
            day_of_year: 105,
            lat: 35.07,
            lon: -91.89,
            lead_day: 1,
            ..Default::default()
        });
        assert!(adj.high_delta_f.abs() <= 6.0);
        assert!(adj.low_delta_f.abs() <= 6.0);
        assert!(
            eng.model_badge().contains("ML-MOS v") && eng.model_badge().contains("CQR-r"),
            "Expected dynamic ML-MOS CQR-r badge, got {}",
            eng.model_badge()
        );
        let h_hw = adj.high_half_width_f.expect("ML-MOS high quantile half-width should be active");
        let l_hw = adj.low_half_width_f.expect("ML-MOS low quantile half-width should be active");
        assert!((1.0..=7.5).contains(&h_hw), "high quantile half-width out of range: {}", h_hw);
        assert!((1.0..=7.5).contains(&l_hw), "low quantile half-width out of range: {}", l_hw);

        // Regression test for CQR residual-centering fix: on a calm clear Arkansas winter freeze night
        // where ML-MOS predicts a negative low_delta_f, the cold lower tail MUST NOT be crushed to 1.0°F!
        let freeze_adj = eng.predict_daily_adjustments(&MlMosInput {
            ens_high_f: 44.0,
            ens_low_f: 24.0,
            model_hi_spread_f: 2.0,
            model_lo_spread_f: 2.5,
            nbm_minus_gfs_hi_f: 0.0,
            nbm_minus_gfs_lo_f: -2.0,
            dewpoint_mean_f: 18.0,
            rh_mean_pct: 55.0,
            wind_mean_mph: 2.0,
            cloud_cover_pct: 5.0,
            ens_precip_in: 0.0,
            det_pop_pct: 0.0,
            day_of_year: 20,
            lat: 36.06,
            lon: -94.16,
            lead_day: 1,
            predawn_wind_mph: Some(1.5),
            predawn_cloud_pct: Some(5.0),
            predawn_dew_f: Some(17.0),
            evening_fropa_drop_f: Some(6.5),
        });
        let freeze_lo_tail = freeze_adj.low_lo_tail_f.expect("freeze low CQR lower tail active");
        assert!(
            freeze_lo_tail >= 2.0,
            "Radiative-freeze cold tail must NOT be crushed by low_delta_f centering bug (got {:.2}°F, delta={:.2}°F)",
            freeze_lo_tail,
            freeze_adj.low_delta_f
        );

        // Verify hourly temp, dewpoint, wind gust & winter p-type heads
        let hr_cold = eng.predict_hourly_adjustments(&MlMosHourlyInput {
            ens_temp_f: 26.0,
            ens_dew_f: 23.0,
            nbm_minus_gfs_temp_f: -0.5,
            nbm_minus_gfs_dew_f: 0.0,
            wind_mph: 10.0,
            gust_mph: 18.0,
            wind_dir_deg: 20.0,
            cloud_cover_pct: 95.0,
            pop_pct: 80.0,
            precip_in: 0.12,
            lead_h: 12.0,
            local_hour: 4,
            day_of_year: 20,
            lat: 36.06,
            lon: -94.16,
            eval_winter_ptype: true,
        });
        assert!(hr_cold.temp_delta_f.abs() <= 6.0);
        assert!(hr_cold.dewpoint_delta_f.abs() <= 7.0);
        assert!(hr_cold.gust_delta_mph.abs() <= 14.0);
        assert!(
            hr_cold.winter_frozen_prob.unwrap_or(0.0) > 0.85,
            "26°F Fayetteville snow should have high frozen probability"
        );

        let hr_rain = eng.predict_hourly_adjustments(&MlMosHourlyInput {
            ens_temp_f: 39.0,
            ens_dew_f: 36.0,
            nbm_minus_gfs_temp_f: 0.0,
            nbm_minus_gfs_dew_f: 0.0,
            wind_mph: 8.0,
            gust_mph: 14.0,
            wind_dir_deg: 160.0,
            cloud_cover_pct: 95.0,
            pop_pct: 80.0,
            precip_in: 0.15,
            lead_h: 12.0,
            local_hour: 14,
            day_of_year: 20,
            lat: 34.73,
            lon: -92.24,
            eval_winter_ptype: true,
        });
        assert!(
            hr_rain.winter_frozen_prob.unwrap_or(1.0) < 0.15,
            "39°F Little Rock rain should have low frozen probability"
        );
    }

    #[test]
    fn clipped_conformal_pid_scales_react_to_undercoverage_and_overcoverage() {
        // Reset controller state cleanly before testing closed-loop PID reaction
        update_online_aci_scales(None, None);
        for _ in 0..8 {
            update_online_aci_scales(Some(0.55), Some(0.95));
        }
        let (s_high_under, s_low_over) = current_aci_scales();
        assert!(
            s_high_under > 1.25 && s_high_under <= 1.38,
            "persistent under-coverage (55% vs 80%) must widen conformal PID scale into (1.25, 1.38], got {}",
            s_high_under
        );
        assert!(
            s_low_over < 0.96 && s_low_over >= 0.85,
            "persistent over-coverage (95% vs 80%) must tighten conformal PID scale into [0.85, 0.96), got {}",
            s_low_over
        );
        // Reset back to neutral so no global state leaks into other tests
        update_online_aci_scales(None, None);
    }
}
