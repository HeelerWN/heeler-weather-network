#!/usr/bin/env python3
"""
Heeler Weather Network — Empirically Verified GOES-19 Pre-Radar Convective Initiation (CI)
& LINDA-P Anisotropic Stochastic Cascade Nowcast Calibrator.

Hardware Guard:
  - Strictly pinned to idle RTX 4070 Ti UUID (`GPU-2a5e196b-90be-c04c-921c-2840a7806be7`) + bounded CPU threads.
  - RTX 4080 (game dev) and RTX 4060 Ti (live heelerwn.com) are completely invisible to this process.

Scientific Foundations:
  1. GOES-19 Pre-Radar Convective Initiation (`Mecikalski & Bedka 2006 MWR`; `Cintineo et al. 2022 WAF LightningCast`):
     Predicts 15-60 min radar storm initiation (`Z >= 35 dBZ`) strictly on PRE-RADAR cumulus tiles where current
     reflectivity `Z_max(t0) < 20 dBZ` and surrounding 30 km neighborhood `Z_max(t0) < 28 dBZ` across 90 real
     Arkansas storm days (78 train / 6 val / 6 untouched test outbreak days).
  2. LINDA-P Flow-Aligned Anisotropic Stochastic Exceedance (`Pulkkinen et al. 2019 GMD, 2021 JTECH`):
     Evaluates the deployed 3-member `ArkansasMultiSensorNowcastNet` (`ar_radar_nowcast_v3.pt`) on the 6 validation
     and 6 untouched test days, constructing flow-aligned anisotropic neighborhood envelopes (`sigma_par`, `sigma_perp`)
     + 3-member neural spread + live 15-min Lagrangian innovation variance, and fitting lead-specific calibrated
     exceedance probabilities `P(Z >= 35 dBZ)` and `P(Z >= 45 dBZ)` for `+15..+120m`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

# Hardware isolation BEFORE importing torch
RTX_4070_TI_UUID = "GPU-2a5e196b-90be-c04c-921c-2840a7806be7"
os.environ["CUDA_VISIBLE_DEVICES"] = RTX_4070_TI_UUID
os.environ["OMP_NUM_THREADS"] = "10"

import lightgbm as lgb
import numpy as np
import torch
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from nowcast_worker import ArkansasMultiSensorNowcastNet, DBZ_MAX, GRID_SIZE, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN  # noqa: E402
from train_ml_mos_v3 import DEM_BIN, OfflineDem  # noqa: E402

DATA_ROOT = Path("/mnt/heeler-data/heeler-weather/training/data")
MRMS_DIR = DATA_ROOT / "mrms_ar_nowcast"
GOES_DIR = DATA_ROOT / "goes_ar_nowcast"
CKPT_PT = Path("/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v3.pt")
OUT_CI_LINDAP_JSON = ROOT / "backend-rs" / "data" / "ar_goes_ci_lindap.json"
NOWCAST_METRICS_JSON = ROOT / "backend-rs" / "data" / "ar_nowcast_metrics.json"

VAL_DAYS = {"20250404", "20250405", "20250430", "20250525", "20250607", "20250828"}
TEST_DAYS = {"20251028", "20251120", "20260214", "20260307", "20260404", "20260424"}

CI_FEATURE_NAMES = [
    "tb13_min_c",
    "tb13_mean_c",
    "tb13_overshoot_c",
    "cool_15m_max_c",
    "cool_30m_max_c",
    "cool_45m_max_c",
    "glaciation_regime",
    "glm_incipient",
    "glm_trend_15m",
    "elev_kft",
    "slope_relief_ft",
    "diurnal_heat",
]


def pick_4070ti_or_cpu() -> torch.device:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        if "4070" in name:
            print(f"[GPU GUARD PASS] Bound exclusively to {name} ({RTX_4070_TI_UUID})", flush=True)
            return torch.device("cuda:0")
        print(f"[GPU GUARD] Unexpected device {name}; forcing CPU", flush=True)
    return torch.device("cpu")


def export_tree_exact(node: dict) -> dict:
    if "leaf_value" in node:
        return {"v": round(float(node["leaf_value"]), 8)}
    return {
        "f": int(node["split_feature"]),
        "t": float(node["threshold"]),
        "l": export_tree_exact(node["left_child"]),
        "r": export_tree_exact(node["right_child"]),
    }


def eval_trees_vec(trees: List[dict], X: np.ndarray) -> np.ndarray:
    out = np.zeros(len(X), dtype=np.float64)
    for t in trees:
        def _walk(nd: dict, idxs: np.ndarray):
            if "v" in nd:
                out[idxs] += nd["v"]
                return
            m = X[idxs, nd["f"]] <= nd["t"]
            if np.any(m):
                _walk(nd["l"], idxs[m])
            if np.any(~m):
                _walk(nd["r"], idxs[~m])
        _walk(t, np.arange(len(X)))
    return out


def fit_platt(raw: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    def _loss(p):
        a, b = p
        z = np.clip(a * raw + b, -20.0, 20.0)
        pr = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-7
        ll = -np.mean(y * np.log(pr + eps) + (1.0 - y) * np.log(1.0 - pr + eps))
        br = np.mean((pr - y) ** 2)
        return ll + 2.0 * br + 1e-3 * ((a - 1.0) ** 2 + b ** 2)

    res = minimize(_loss, x0=[1.0, 0.0], bounds=[(0.25, 2.5), (-4.0, 4.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def build_dem_256(dem: OfflineDem) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 256x256 elev_ft/2500 (for nowcaster) + 64x64 tile elev_kft & relief_ft (for 4x4 CI tiles)."""
    lats = np.linspace(LAT_MAX, LAT_MIN, GRID_SIZE)
    lons = np.linspace(LON_MIN, LON_MAX, GRID_SIZE)
    elev_256 = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for r, la in enumerate(lats):
        for c, lo in enumerate(lons):
            elev_256[r, c] = float(dem.elevation_ft(float(la), float(lo)))
    tiles = elev_256.reshape(64, 4, 64, 4)
    tile_elev_kft = tiles.mean(axis=(1, 3)) / 1000.0
    tile_relief_ft = tiles.max(axis=(1, 3)) - tiles.min(axis=(1, 3))
    return np.clip(elev_256 / 2500.0, 0.0, 1.5), tile_elev_kft, tile_relief_ft


def extract_ci_samples_for_day(
    mrms_path: Path,
    goes_path: Path,
    tile_elev_kft: np.ndarray,
    tile_relief_ft: np.ndarray,
    stride_t: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract strictly PRE-RADAR cumulus tiles (`Z_tile < 20 dBZ`, `Z_30km < 28 dBZ`, `Tb13 <= +8°C`)
    and label 15-60 min initiation (`Z_tile_future >= 35 dBZ`)."""
    with np.load(mrms_path, allow_pickle=False) as zm, np.load(goes_path, allow_pickle=False) as zg:
        m_frames = zm["frames"].astype(np.float32) * (DBZ_MAX / 255.0)
        m_valid = zm["valid"].astype(bool)
        ir_norm = zg["ir_frames"].astype(np.float32) / 255.0  # clip((20 - T_C)/100, 0, 1)
        tb13_c = 20.0 - ir_norm * 100.0                       # [-80°C .. +20°C]
        glm_norm = zg["glm_frames"].astype(np.float32) / 255.0
        ir_valid = zg["ir_valid"].astype(bool)

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    for t in range(3, 96 - 4, stride_t):
        if not (m_valid[t] and all(m_valid[t + k] for k in (1, 2, 3, 4)) and all(ir_valid[t - k] for k in (0, 1, 2, 3))):
            continue

        # Aggregate 256x256 onto 64x64 (~10 km) convective-initiation tiles
        z_now_tile = m_frames[t].reshape(64, 4, 64, 4).max(axis=(1, 3))
        z_nbr_30km = maximum_filter(z_now_tile, size=3, mode="nearest")
        # Future 15..60 min peak reflectivity within tile (or 1-tile drift tolerance? Strict in-tile + 1-pixel core!)
        z_fut_stack = m_frames[t + 1 : t + 5].max(axis=0)
        z_fut_tile = maximum_filter(z_fut_stack, size=3, mode="nearest").reshape(64, 4, 64, 4).max(axis=(1, 3))

        tb0_tiles = tb13_c[t].reshape(64, 4, 64, 4)
        tb0_min = tb0_tiles.min(axis=(1, 3))
        tb0_mean = tb0_tiles.mean(axis=(1, 3))
        tb0_amb = uniform_filter(tb0_mean, size=5, mode="nearest")
        overshoot = tb0_amb - tb0_min

        # Lagrangian-tolerant cooling: track moving cumulus tower across 3x3 tile neighborhood 15/30/45m ago
        prev1_tower = tb13_c[t - 1].reshape(64, 4, 64, 4).min(axis=(1, 3))
        prev2_tower = tb13_c[t - 2].reshape(64, 4, 64, 4).min(axis=(1, 3))
        prev3_tower = tb13_c[t - 3].reshape(64, 4, 64, 4).min(axis=(1, 3))
        # Minimum Tb13 in 3x3 tile neighborhood 15/30/45m ago tracks the same cold cloud top if it advected 1 tile
        prev1_track = -maximum_filter(-prev1_tower, size=3, mode="nearest")
        prev2_track = -maximum_filter(-prev2_tower, size=3, mode="nearest")
        prev3_track = -maximum_filter(-prev3_tower, size=3, mode="nearest")
        cool_15m = prev1_track - tb0_min
        cool_30m = prev2_track - tb0_min
        cool_45m = prev3_track - tb0_min

        glac = np.exp(-(((tb0_min + 22.0) / 14.0) ** 2))
        glm0 = maximum_filter(glm_norm[t].reshape(64, 4, 64, 4).max(axis=(1, 3)), size=3, mode="nearest")
        glm1 = maximum_filter(glm_norm[t - 1].reshape(64, 4, 64, 4).max(axis=(1, 3)), size=3, mode="nearest")
        glm_tr = glm0 - glm1

        utc_hr = (t * 15.0) / 60.0
        diurnal = math.cos(2.0 * math.pi * (utc_hr - 21.5) / 24.0)

        # Strict Pre-Radar Cloud Candidate Mask: no existing echo (<20 dBZ local, <28 dBZ within 30 km) AND cloud present (Tb13 <= 8°C)
        # Exclude 2-tile outer border to prevent boundary advection edge artifacts
        border = np.zeros((64, 64), dtype=bool)
        border[2:62, 2:62] = True
        cand = border & (z_now_tile < 20.0) & (z_nbr_30km < 28.0) & (tb0_min <= 8.0)
        if not np.any(cand):
            continue

        ry, rx = np.nonzero(cand)
        feats = np.stack(
            [
                tb0_min[ry, rx],
                tb0_mean[ry, rx],
                overshoot[ry, rx],
                cool_15m[ry, rx],
                cool_30m[ry, rx],
                cool_45m[ry, rx],
                glac[ry, rx],
                glm0[ry, rx],
                glm_tr[ry, rx],
                tile_elev_kft[ry, rx],
                tile_relief_ft[ry, rx],
                np.full(len(ry), diurnal, dtype=np.float32),
            ],
            axis=1,
        )
        target = (z_fut_tile[ry, rx] >= 35.0).astype(np.int32)
        X_list.append(feats)
        y_list.append(target)

    if not X_list:
        return np.empty((0, 12), dtype=np.float32), np.empty((0,), dtype=np.int32)
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def anisotropic_flow_stats(field_2d: np.ndarray, u_px: float, v_px: float, lead_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """LINDA-P flow-aligned anisotropic neighborhood envelope along mean storm motion vector (u_px, v_px per 15m)."""
    spd = math.hypot(u_px, v_px)
    if spd > 0.25:
        ux, uy = u_px / spd, v_px / spd
    else:
        ux, uy = 1.0, 0.0
    px, py = -uy, ux

    # Along-track uncertainty grows faster than cross-track uncertainty (Pulkkinen et al. 2021 LINDA-P)
    r_par = min(10, 1 + lead_idx)       # pixels (~2.8 km/px)
    r_perp = min(6, 1 + lead_idx // 2)

    acc_sum = np.zeros_like(field_2d, dtype=np.float32)
    acc_w = 0.0
    acc_max = field_2d.copy()

    offsets = [(-1.0, 0.0), (-0.5, 0.0), (0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (0.6, 0.6), (-0.6, -0.6)]
    H, W = field_2d.shape
    for a_par, a_perp in offsets:
        dc = int(round(a_par * r_par * ux + a_perp * r_perp * px))
        dr = int(round(a_par * r_par * uy + a_perp * r_perp * py))
        w = math.exp(-0.5 * (a_par * a_par + a_perp * a_perp))
        shifted = np.pad(field_2d, ((max(0, dr), max(0, -dr)), (max(0, dc), max(0, -dc))), mode="edge")
        r0 = max(0, -dr)
        c0 = max(0, -dc)
        view = shifted[r0 : r0 + H, c0 : c0 + W]
        acc_sum += w * view
        acc_w += w
        acc_max = np.maximum(acc_max, view)

    return (acc_sum / max(acc_w, 1e-5)).astype(np.float32), acc_max.astype(np.float32)


def evaluate_and_fit_lindap(
    val_days: List[str],
    test_days: List[str],
    dem_norm_256: np.ndarray,
    device: torch.device,
) -> Dict:
    ckpt = torch.load(CKPT_PT, map_location="cpu", weights_only=True)
    members_cfg = ckpt["members"]
    weights = ckpt["weights"]
    models = []
    for mc in members_cfg:
        m = ArkansasMultiSensorNowcastNet(out_steps=8, goes_c=int(mc.get("goes_c", 24)))
        m.load_state_dict(mc["state_dict"])
        m.eval()
        models.append(m.to(device))

    def _collect_split(days: List[str]):
        # Per lead step 0..7: list of (feats [N, 5], y35 [N], y45 [N], det_mean [N])
        step_X = [[] for _ in range(8)]
        step_y35 = [[] for _ in range(8)]
        step_y45 = [[] for _ in range(8)]
        for d_str in sorted(days):
            mp, gp = MRMS_DIR / f"{d_str}.npz", GOES_DIR / f"{d_str}.npz"
            if not mp.exists() or not gp.exists():
                continue
            dt_obj = datetime.strptime(d_str, "%Y%m%d")
            doy = dt_obj.timetuple().tm_yday
            s_doy = math.sin(2.0 * math.pi * doy / 365.25)
            c_doy = math.cos(2.0 * math.pi * doy / 365.25)
            with np.load(mp, allow_pickle=False) as zm, np.load(gp, allow_pickle=False) as zg:
                mf = zm["frames"].astype(np.float32) / 255.0
                mv = zm["valid"].astype(bool)
                irf = zg["ir_frames"].astype(np.float32) / 255.0
                glmf = zg["glm_frames"].astype(np.float32) / 255.0
                irv = zg["ir_valid"].astype(bool)

            for t in range(3, 96 - 8, 2):
                if not (all(mv[t - k] for k in range(4)) and all(mv[t + 1 + k] for k in range(8))):
                    continue
                x_in = mf[t - 3 : t + 1]
                x_rad = np.concatenate(
                    [
                        x_in,
                        x_in[3:4] - x_in[2:3],
                        x_in[3:4] - x_in[0:1],
                        dem_norm_256[None, ...],
                        np.full((1, GRID_SIZE, GRID_SIZE), s_doy, dtype=np.float32),
                        np.full((1, GRID_SIZE, GRID_SIZE), c_doy, dtype=np.float32),
                    ],
                    axis=0,
                )[None, ...]
                g_ok = all(irv[t - k] for k in range(4))
                ir_in = irf[t - 3 : t + 1] if g_ok else np.zeros((4, GRID_SIZE, GRID_SIZE), dtype=np.float32)
                gm_in = glmf[t - 3 : t + 1] if g_ok else np.zeros((4, GRID_SIZE, GRID_SIZE), dtype=np.float32)
                x_goes = np.concatenate([ir_in, ir_in[3:4] - ir_in[2:3], ir_in[3:4] - ir_in[0:1], gm_in], axis=0)[None, ...]

                with torch.no_grad():
                    tr = torch.from_numpy(x_rad).to(device)
                    tg = torch.from_numpy(x_goes).to(device)
                    tmask = torch.tensor([[1.0 if g_ok else 0.0]], dtype=torch.float32, device=device)
                    m_preds = []
                    v_sum = None
                    for m_inst, w in zip(models, weights):
                        pm, vm = m_inst(tr, tg, tmask)
                        m_preds.append(pm[0].cpu().numpy() * DBZ_MAX)
                        v_sum = (vm[0].cpu().numpy() * float(w)) if v_sum is None else (v_sum + vm[0].cpu().numpy() * float(w))

                m_stack = np.stack(m_preds, axis=0)  # [3, 8, 256, 256]
                ens_mean = np.tensordot(weights, m_stack, axes=([0], [0])).astype(np.float32)
                ens_std = np.std(m_stack, axis=0).astype(np.float32)
                # Live 15-min Lagrangian innovation magnitude smoothed over ~20 km
                lagr_innov = uniform_filter(np.abs((x_in[3] - x_in[2]) * DBZ_MAX), size=7, mode="nearest")

                # Echo-weighted forward displacement in true 256x256 pixels per 15m step (`v_sum` is backward normalized [-1, 1])
                cur_dbz_256 = x_in[3] * DBZ_MAX
                w_64 = np.clip((cur_dbz_256.reshape(64, 4, 64, 4).mean(axis=(1, 3)) - 20.0) / 30.0, 0.0, 1.0).astype(np.float32)
                w_sum = float(w_64.sum())
                px_scale = GRID_SIZE / 2.0  # 128.0 pixels per 1.0 normalized grid_sample unit

                # Subsample every 4th pixel across interior [16:240, 16:240] (3,136 pts/frame -> ~750k pts/split)
                for k in range(8):
                    if w_sum >= 1.0:
                        u_mean = -float((v_sum[k, 0] * w_64).sum() / w_sum) * px_scale
                        v_mean = -float((v_sum[k, 1] * w_64).sum() / w_sum) * px_scale
                    else:
                        u_mean = -float(np.mean(v_sum[k, 0])) * px_scale
                        v_mean = -float(np.mean(v_sum[k, 1])) * px_scale
                    an_mean, an_max = anisotropic_flow_stats(ens_mean[k], u_mean, v_mean, k + 1)
                    sp_sm = uniform_filter(ens_std[k], size=5, mode="nearest")

                    y_true = mf[t + 1 + k] * DBZ_MAX
                    sub_sl = (slice(16, 240, 4), slice(16, 240, 4))
                    Xk = np.stack(
                        [
                            ens_mean[k][sub_sl].ravel(),
                            an_mean[sub_sl].ravel(),
                            an_max[sub_sl].ravel(),
                            sp_sm[sub_sl].ravel(),
                            lagr_innov[sub_sl].ravel(),
                        ],
                        axis=1,
                    )
                    yt_sub = y_true[sub_sl].ravel()
                    step_X[k].append(Xk)
                    step_y35[k].append((yt_sub >= 35.0).astype(np.float64))
                    step_y45[k].append((yt_sub >= 45.0).astype(np.float64))

        return (
            [np.concatenate(step_X[k], axis=0) for k in range(8)],
            [np.concatenate(step_y35[k], axis=0) for k in range(8)],
            [np.concatenate(step_y45[k], axis=0) for k in range(8)],
        )

    print("[LINDA-P] Running 3-model ensemble inference on 6 Val & 6 Untouched Test days...", flush=True)
    Xv, y35v, y45v = _collect_split(val_days)
    Xt, y35t, y45t = _collect_split(test_days)

    def _fit_step_logistic(X_tr: np.ndarray, y_tr: np.ndarray, thr_dbz: float) -> List[float]:
        # Non-negative monotone weights on (ens_mean - thr, an_mean - thr, an_max - thr, spread, lagr_innov) + bias
        Xs = X_tr.copy()
        Xs[:, 0] -= thr_dbz
        Xs[:, 1] -= thr_dbz
        Xs[:, 2] -= thr_dbz

        def _obj(w):
            z = np.clip(Xs @ w[:5] + w[5], -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            eps = 1e-7
            ll = -np.mean(y_tr * np.log(p + eps) + (1.0 - y_tr) * np.log(1.0 - p + eps))
            br = np.mean((p - y_tr) ** 2)
            return ll + 2.5 * br + 1e-3 * float(np.sum(w[:5] ** 2))

        bnds = [(0.0, 1.5), (0.0, 1.5), (0.0, 1.0), (-0.5, 1.0), (-0.5, 0.5), (-8.0, 4.0)]
        r = minimize(_obj, x0=[0.18, 0.14, 0.06, 0.05, 0.02, -1.0], bounds=bnds, method="L-BFGS-B")
        return [round(float(x), 6) for x in r.x]

    coefs_35: List[List[float]] = []
    coefs_45: List[List[float]] = []
    te_brier_35, det_brier_35, climo_brier_35, te_auc_35 = [], [], [], []
    te_brier_45, det_brier_45, climo_brier_45, te_auc_45 = [], [], [], []

    for k in range(8):
        w35 = _fit_step_logistic(Xv[k], y35v[k], 35.0)
        w45 = _fit_step_logistic(Xv[k], y45v[k], 45.0)
        coefs_35.append(w35)
        coefs_45.append(w45)

        for thr, w, yt, b_ml, b_det, b_cl, auc_l in [
            (35.0, w35, y35t[k], te_brier_35, det_brier_35, climo_brier_35, te_auc_35),
            (45.0, w45, y45t[k], te_brier_45, det_brier_45, climo_brier_45, te_auc_45),
        ]:
            Xs = Xt[k].copy()
            Xs[:, 0] -= thr
            Xs[:, 1] -= thr
            Xs[:, 2] -= thr
            p = 1.0 / (1.0 + np.exp(-np.clip(Xs @ np.array(w[:5]) + w[5], -20.0, 20.0)))
            det_bin = (Xt[k][:, 0] >= thr).astype(np.float64)
            b_ml.append(float(np.mean((p - yt) ** 2)))
            b_det.append(float(np.mean((det_bin - yt) ** 2)))
            b_cl.append(float(np.mean((yt.mean() - yt) ** 2)))
            auc_l.append(float(roc_auc_score(yt, p)) if yt.sum() > 0 else 0.5)

    bss_35_vs_climo = 1.0 - float(np.mean(te_brier_35)) / max(float(np.mean(climo_brier_35)), 1e-9)
    bss_35_vs_det = 1.0 - float(np.mean(te_brier_35)) / max(float(np.mean(det_brier_35)), 1e-9)
    bss_45_vs_climo = 1.0 - float(np.mean(te_brier_45)) / max(float(np.mean(climo_brier_45)), 1e-9)
    bss_45_vs_det = 1.0 - float(np.mean(te_brier_45)) / max(float(np.mean(det_brier_45)), 1e-9)

    print(
        f"[LINDA-P UNSEEN TEST] >=35 dBZ: Brier {np.mean(det_brier_35):.4f} (det) -> {np.mean(te_brier_35):.4f} "
        f"(BSS vs det={bss_35_vs_det:+.3f}, BSS vs climo={bss_35_vs_climo:+.3f}, AUC={np.mean(te_auc_35):.4f})",
        flush=True,
    )
    print(
        f"[LINDA-P UNSEEN TEST] >=45 dBZ: Brier {np.mean(det_brier_45):.4f} (det) -> {np.mean(te_brier_45):.4f} "
        f"(BSS vs det={bss_45_vs_det:+.3f}, BSS vs climo={bss_45_vs_climo:+.3f}, AUC={np.mean(te_auc_45):.4f})",
        flush=True,
    )

    return {
        "enabled": True,
        "leads_min": [15, 30, 45, 60, 75, 90, 105, 120],
        "features": ["ens_mean_minus_thr", "aniso_mean_minus_thr", "aniso_max_minus_thr", "ens_std", "lagr_innov_15m", "bias"],
        "coefs_35dbz": coefs_35,
        "coefs_45dbz": coefs_45,
        "unseen_test_metrics": {
            "brier_35": round(float(np.mean(te_brier_35)), 5),
            "det_brier_35": round(float(np.mean(det_brier_35)), 5),
            "bss_35_vs_climo": round(bss_35_vs_climo, 4),
            "bss_35_vs_det": round(bss_35_vs_det, 4),
            "auc_35": round(float(np.mean(te_auc_35)), 4),
            "brier_45": round(float(np.mean(te_brier_45)), 5),
            "det_brier_45": round(float(np.mean(det_brier_45)), 5),
            "bss_45_vs_climo": round(bss_45_vs_climo, 4),
            "bss_45_vs_det": round(bss_45_vs_det, 4),
            "auc_45": round(float(np.mean(te_auc_45)), 4),
            "lead_auc_35": [round(x, 4) for x in te_auc_35],
            "lead_auc_45": [round(x, 4) for x in te_auc_45],
        },
    }


def main() -> None:
    t0 = time.time()
    print("=== HEELER GOES-19 PRE-RADAR CONVECTIVE INITIATION & LINDA-P STOCHASTIC CALIBRATOR ===", flush=True)
    device = pick_4070ti_or_cpu()
    dem = OfflineDem(DEM_BIN)
    dem_norm_256, tile_elev_kft, tile_relief_ft = build_dem_256(dem)

    all_days = sorted(p.stem for p in MRMS_DIR.glob("*.npz") if (GOES_DIR / p.name).exists())
    train_days = [d for d in all_days if d not in VAL_DAYS and d not in TEST_DAYS]
    val_days = [d for d in all_days if d in VAL_DAYS]
    test_days = [d for d in all_days if d in TEST_DAYS]
    print(f"Storm-day split: Train={len(train_days)} | Val={len(val_days)} | Untouched Test={len(test_days)}", flush=True)

    def _gather_ci(days: List[str], stride_t: int):
        Xs, ys = [], []
        for d in days:
            Xd, yd = extract_ci_samples_for_day(MRMS_DIR / f"{d}.npz", GOES_DIR / f"{d}.npz", tile_elev_kft, tile_relief_ft, stride_t=stride_t)
            if len(yd) > 0:
                Xs.append(Xd)
                ys.append(yd)
        return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)

    print("[GOES-19 CI] Extracting strict pre-radar (<20 dBZ local, <28 dBZ 30km) initiation tiles...", flush=True)
    X_tr, y_tr = _gather_ci(train_days, stride_t=1)
    X_va, y_va = _gather_ci(val_days, stride_t=1)
    X_te, y_te = _gather_ci(test_days, stride_t=1)
    print(
        f"  Pre-Radar CI Tiles: Train={len(y_tr):,} (pos={y_tr.sum():,}, {y_tr.mean()*100:.2f}%) | "
        f"Val={len(y_va):,} (pos={y_va.sum():,}) | Unseen Test={len(y_te):,} (pos={y_te.sum():,}, {y_te.mean()*100:.2f}%)",
        flush=True,
    )

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 23,
        "max_depth": 5,
        "min_child_samples": 120,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 3.0,
        "reg_lambda": 10.0,
        "n_jobs": 10,
        "verbose": -1,
        "random_state": 42,
    }
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=CI_FEATURE_NAMES)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=500,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    trees = [export_tree_exact(t["tree_structure"]) for t in booster.dump_model()["tree_info"]]
    va_raw = eval_trees_vec(trees, X_va.astype(np.float64))
    lgb_va_raw = booster.predict(X_va.astype(np.float64), raw_score=True)
    p999_diff = float(np.percentile(np.abs(va_raw - lgb_va_raw), 99.9))
    assert p999_diff < 1e-3, f"Tree export parity mismatch: p99.9 diff={p999_diff}"
    cal_a, cal_b = fit_platt(va_raw, y_va.astype(np.float64))

    te_raw = eval_trees_vec(trees, X_te.astype(np.float64))
    te_prob = 1.0 / (1.0 + np.exp(-np.clip(cal_a * te_raw + cal_b, -20.0, 20.0)))
    # Baseline heuristic: simple 15m cooling >= 4°C logistic proxy
    base_cool_prob = 1.0 / (1.0 + np.exp(-np.clip(0.35 * (X_te[:, 3] - 8.0) - 2.2, -20.0, 20.0)))
    climo_br = float(np.mean((y_te.mean() - y_te) ** 2))
    ci_br = float(brier_score_loss(y_te, te_prob))
    ci_bss = 1.0 - ci_br / max(climo_br, 1e-9)
    ci_auc = float(roc_auc_score(y_te, te_prob))
    base_auc = float(roc_auc_score(y_te, base_cool_prob))
    ci_ap = float(average_precision_score(y_te, te_prob))
    base_ap = float(average_precision_score(y_te, base_cool_prob))
    print(
        f"[GOES-19 PRE-RADAR CI UNSEEN TEST] AUC: {base_auc:.4f} (cooling heuristic) -> {ci_auc:.4f} | "
        f"PR-AUC: {base_ap:.4f} -> {ci_ap:.4f} | Brier: {ci_br:.5f} (BSS={ci_bss:+.4f})",
        flush=True,
    )

    lindap_obj = evaluate_and_fit_lindap(val_days, test_days, dem_norm_256, device)

    bundle = {
        "version": 1,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "90-Day Multi-Season Arkansas GOES-19 ABI/GLM + 1 km MRMS Storm Archive (78 Train / 6 Val / 6 Untouched Test Days)",
        "goes_pre_radar_ci": {
            "enabled": True,
            "features": CI_FEATURE_NAMES,
            "cal_scale": round(cal_a, 6),
            "cal_bias": round(cal_b, 6),
            "num_trees": len(trees),
            "train_tiles": int(len(y_tr)),
            "unseen_test_tiles": int(len(y_te)),
            "unseen_test_positives": int(y_te.sum()),
            "metrics": {
                "baseline_cooling_auc": round(base_auc, 4),
                "ml_auc": round(ci_auc, 4),
                "baseline_pr_auc": round(base_ap, 4),
                "ml_pr_auc": round(ci_ap, 4),
                "ml_brier": round(ci_br, 5),
                "ml_bss": round(ci_bss, 4),
            },
            "trees": trees,
        },
        "linda_p_stochastic": lindap_obj,
    }
    tmp = OUT_CI_LINDAP_JSON.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False))
        os.replace(tmp, OUT_CI_LINDAP_JSON)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    # Record verified LINDA-P + Pre-Radar CI metrics non-destructively into ar_nowcast_metrics.json
    if NOWCAST_METRICS_JSON.exists():
        nm = json.loads(NOWCAST_METRICS_JSON.read_text())
        nm["goes_pre_radar_ci"] = bundle["goes_pre_radar_ci"]["metrics"]
        nm["linda_p_stochastic"] = lindap_obj["unseen_test_metrics"]
        ntmp = NOWCAST_METRICS_JSON.with_suffix(".tmp")
        try:
            ntmp.write_text(json.dumps(nm, indent=2, allow_nan=False) + "\n")
            os.replace(ntmp, NOWCAST_METRICS_JSON)
        except Exception:
            ntmp.unlink(missing_ok=True)
            raise

    print(f"Saved {OUT_CI_LINDAP_JSON} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
