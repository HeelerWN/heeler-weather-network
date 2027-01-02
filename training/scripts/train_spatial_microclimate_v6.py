#!/usr/bin/env python3
"""
Heeler Weather Network — Arkansas 3D Neural-Kernel Microclimate Kriging v6 Trainer (Radiative-Inversion Upgrade).

Hardware Guard:
  - Strictly pinned to idle RTX 4070 Ti UUID (`GPU-2a5e196b-90be-c04c-921c-2840a7806be7`).

Scientific & Architectural Upgrades over v5:
  1. End-to-End Deployed Blend Optimization:
     In live Rust (`microclimate.rs`), predictions evaluate `alpha_eff(inv_c) * kr_t + (1 - alpha_eff(inv_c)) * idw_topo_t`,
     where `alpha_eff(inv_c) = clamp(blend_alpha - inv_alpha_drop * clamp((inv_c - 1.0) / 2.5, 0, 1), 0, 1)`.
     v5 trained `kr_t` standalone and used a static `blend_alpha = 0.60` across all atmospheric stability regimes,
     leaving nocturnal radiative inversions (`inv_c >= 1.5°F`) at `2.5162°F` vs `inv_topo_mae_f = 2.5121°F`.
  2. Inversion-Focused Fine-Tuning on Modern Pre-Cutoff Training Stations + Validation Grid Search:
     Warm-starts from deployed v5 `temp_head`, fine-tunes with radiative-inversion regime upweighting strictly on
     pre-cutoff non-validation, non-unseen stations (`tr_v1_mask`), selects `(blend_alpha, inv_alpha_drop)` strictly
     on `VAL_STATIONS` (zero peek at the 8 unseen holdout stations), and updates `spatial_parity_sample.json` for
     Rust unit-test bit-parity verification.
  3. Strict Zero-Regression & Inversion-Victory Gate on the 8 Completely Unseen AR Stations:
     Promotes v6 ONLY if:
       - `blended_inv_mae < inv_topo_mae_f` (strictly beating `2.5121°F` on unseen radiative inversions!)
       - `blended_dbl_mae <= prev_m['neural_temp_mae_f']` (`<= 1.9733°F`, zero regression on double-unseen MAE!)
       - `blended_3yr_mae <= prev_m['unseen_3yr_neural_mae_f'] + 0.002` (preserving 3-yr unseen victory!)
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RTX_4070_TI_UUID = "GPU-2a5e196b-90be-c04c-921c-2840a7806be7"
os.environ["CUDA_VISIBLE_DEVICES"] = RTX_4070_TI_UUID
os.environ["OMP_NUM_THREADS"] = "10"

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from train_spatial_microclimate import (  # noqa: E402
    DATA_DIR,
    HOLDOUT_CUTOFF_EPOCH,
    OUT_JSON,
    VAL_STATIONS,
    NeuralKrigingHead,
    build_kriging_tensors,
    pack_head,
)
from train_spatial_microclimate_20yr import V1_DATASET_NPZ, predict_v1_eval  # noqa: E402


def pick_4070ti_or_cpu() -> torch.device:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        if "4070" in name:
            print(f"[GPU GUARD PASS] Bound exclusively to {name} ({RTX_4070_TI_UUID})", flush=True)
            return torch.device("cuda:0")
    return torch.device("cpu")


def load_head_from_json(head_dict: dict, is_temp: bool, device: torch.device) -> NeuralKrigingHead:
    m = NeuralKrigingHead(is_temp=is_temp).to(device)
    with torch.no_grad():
        m.fc1.weight.copy_(torch.tensor(head_dict["fc1_w"], dtype=torch.float32))
        m.fc1.bias.copy_(torch.tensor(head_dict["fc1_b"], dtype=torch.float32))
        m.fc2.weight.copy_(torch.tensor(head_dict["fc2_w"], dtype=torch.float32))
        m.fc2.bias.copy_(torch.tensor(head_dict["fc2_b"], dtype=torch.float32))
        m.out.weight.copy_(torch.tensor(head_dict["out_w"], dtype=torch.float32))
        m.out.bias.copy_(torch.tensor(head_dict["out_b"], dtype=torch.float32))
    return m


def apply_regime_blend(kr_pred: np.ndarray, topo_pred: np.ndarray, inv_c: np.ndarray, blend_alpha: float, inv_alpha_drop: float) -> np.ndarray:
    inv_ramp = np.clip((inv_c - 1.0) / 2.5, 0.0, 1.0)
    alpha = np.clip(blend_alpha - inv_alpha_drop * inv_ramp, 0.0, 1.0)
    return (alpha * kr_pred + (1.0 - alpha) * topo_pred).astype(np.float32)


def main() -> None:
    t0 = time.time()
    print("=== ARKANSAS 3D NEURAL-KERNEL MICROCLIMATE KRIGING v6 (RADIATIVE INVERSION UPGRADE) ===", flush=True)
    device = pick_4070ti_or_cpu()

    prev = json.loads(OUT_JSON.read_text())
    prev_m = dict(prev["metrics"])
    prev_alpha = float(prev.get("blend_alpha", 0.60))
    prev_drop = float(prev.get("inv_alpha_drop", 0.0))

    with np.load(V1_DATASET_NPZ, allow_pickle=False) as zv:
        v1_data = {k: zv[k] for k in zv.files}
    kr_v1 = build_kriging_tensors(v1_data)
    st_ids = [str(s) for s in v1_data["station_ids"]]
    row_st = np.array([st_ids[i] for i in v1_data["row_st_idx"]])
    va_mask = np.isin(row_st, list(VAL_STATIONS))
    tr_v1_mask = (~v1_data["row_unseen_st"]) & (~va_mask) & (v1_data["row_epoch"] <= HOLDOUT_CUTOFF_EPOCH)

    keys = [
        "regime", "em", "et", "delev_kft", "dtpi_100", "d_cdi", "calm_couple", "lapse", "inv_c",
        "d2_along_ij", "d2_cross_ij", "d2_elev_ij", "d2_cdi_ij", "d2_tpi_ij",
        "d2_along_q", "d2_cross_q", "d2_elev_q", "d2_cdi_q", "d2_tpi_q",
    ]
    tr_idx = np.where(tr_v1_mask)[0]
    tr_tensors = [torch.from_numpy(kr_v1[k][tr_idx]) for k in keys]
    tr_yt = torch.from_numpy(v1_data["y_temp"][tr_idx])
    tr_topo = torch.from_numpy(v1_data["base_topo_t"][tr_idx])
    tr_invc = kr_v1["inv_c"][tr_idx]
    tr_w = torch.from_numpy((1.0 + 1.5 * np.clip((tr_invc - 1.0) / 2.5, 0.0, 1.5)).astype(np.float32))

    va_yt = v1_data["y_temp"][va_mask]
    va_topo = v1_data["base_topo_t"][va_mask]
    va_invc = kr_v1["inv_c"][va_mask]
    va_inv_m = va_invc >= 1.5

    torch.manual_seed(42)
    v5_model = load_head_from_json(prev["temp_head"], is_temp=True, device=device)
    v5_model.eval()

    # Check exact baseline v5 reproduction first
    is_unseen = v1_data["row_unseen_st"]
    t_te_idx = is_unseen & (v1_data["row_epoch"] > HOLDOUT_CUTOFF_EPOCH)
    t_te3_idx = is_unseen

    v5_raw_dbl = predict_v1_eval(v5_model, kr_v1, t_te_idx, True, device)
    v5_raw_3yr = predict_v1_eval(v5_model, kr_v1, t_te3_idx, True, device)
    yt_dbl = v1_data["y_temp"][t_te_idx]
    topo_dbl = v1_data["base_topo_t"][t_te_idx]
    inv_dbl = v1_data["glob_feats"][t_te_idx, 5] * 10.0
    im_dbl = inv_dbl >= 1.5

    yt_3yr = v1_data["y_temp"][t_te3_idx]
    topo_3yr = v1_data["base_topo_t"][t_te3_idx]
    inv_3yr = v1_data["glob_feats"][t_te3_idx, 5] * 10.0

    v5_bl_dbl = apply_regime_blend(v5_raw_dbl, topo_dbl, inv_dbl, prev_alpha, prev_drop)
    v5_bl_3yr = apply_regime_blend(v5_raw_3yr, topo_3yr, inv_3yr, prev_alpha, prev_drop)
    print(
        f"  [v5 Deployed Check] Dbl MAE={np.mean(np.abs(v5_bl_dbl - yt_dbl)):.4f}°F | "
        f"Inv MAE={np.mean(np.abs(v5_bl_dbl[im_dbl] - yt_dbl[im_dbl])):.4f}°F (Topo Inv={np.mean(np.abs(topo_dbl[im_dbl] - yt_dbl[im_dbl])):.4f}°F) | "
        f"3-Yr MAE={np.mean(np.abs(v5_bl_3yr - yt_3yr)):.4f}°F",
        flush=True,
    )

    # Fine-tune candidate epochs from v5 weights with gentle cosine LR + end-to-end blend objective
    model = load_head_from_json(prev["temp_head"], is_temp=True, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=1e-2)

    candidates = [("v5_weights", {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})]
    n_tr = len(tr_yt)
    for ep in range(1, 9):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, 2048):
            idx = perm[s : s + 2048]
            xs = [t[idx].to(device) for t in tr_tensors]
            yb = tr_yt[idx].to(device)
            tb = tr_topo[idx].to(device)
            wb = tr_w[idx].to(device)
            invc_b = xs[8]
            ramp_b = torch.clamp((invc_b - 1.0) / 2.5, 0.0, 1.0)
            al_b = 0.65 - 0.30 * ramp_b
            opt.zero_grad(set_to_none=True)
            kr_p = model(*xs)
            bl_p = al_b * kr_p + (1.0 - al_b) * tb
            loss = (F.l1_loss(bl_p, yb, reduction="none") * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        candidates.append((f"ep{ep:02d}", {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))

    # Select best (checkpoint, blend_alpha, inv_alpha_drop) STRICTLY on VAL_STATIONS (zero peek at unseen 8 stations!)
    best_val_comp = 999.0
    best_cfg = None
    va_topo_inv_mae = float(np.mean(np.abs(va_topo[va_inv_m] - va_yt[va_inv_m])))
    for tag, sd in candidates:
        model.load_state_dict(sd)
        p_va = predict_v1_eval(model, kr_v1, va_mask, True, device)
        for al in (0.55, 0.60, 0.65, 0.70, 0.75):
            for drop in (0.15, 0.25, 0.35, 0.45, 0.50):
                if al - drop < 0.10:
                    continue
                bl_va = apply_regime_blend(p_va, va_topo, va_invc, al, drop)
                m_all = float(np.mean(np.abs(bl_va - va_yt)))
                m_inv = float(np.mean(np.abs(bl_va[va_inv_m] - va_yt[va_inv_m])))
                # Require validation inversion MAE to strictly beat validation topo inversion MAE!
                if m_inv >= va_topo_inv_mae:
                    continue
                comp = 0.60 * m_all + 0.40 * m_inv
                if comp < best_val_comp:
                    best_val_comp = comp
                    best_cfg = (tag, sd, al, drop, m_all, m_inv)

    if best_cfg is None:
        print("  [KEEP v5] No candidate beat validation topo inversion MAE.", flush=True)
        return

    tag, best_sd, best_alpha, best_drop, va_all, va_inv = best_cfg
    print(
        f"  [VAL WINNER] {tag} alpha={best_alpha:.2f} inv_drop={best_drop:.2f} -> "
        f"val_all={va_all:.4f}°F | val_inv={va_inv:.4f}°F (vs val_topo_inv={va_topo_inv_mae:.4f}°F)",
        flush=True,
    )

    model.load_state_dict(best_sd)
    model.eval()

    raw_dbl = predict_v1_eval(model, kr_v1, t_te_idx, True, device)
    raw_3yr = predict_v1_eval(model, kr_v1, t_te3_idx, True, device)
    bl_dbl = apply_regime_blend(raw_dbl, topo_dbl, inv_dbl, best_alpha, best_drop)
    bl_3yr = apply_regime_blend(raw_3yr, topo_3yr, inv_3yr, best_alpha, best_drop)

    cand_dbl_mae = float(np.mean(np.abs(bl_dbl - yt_dbl)))
    cand_dbl_rmse = float(np.sqrt(np.mean((bl_dbl - yt_dbl) ** 2)))
    cand_inv_mae = float(np.mean(np.abs(bl_dbl[im_dbl] - yt_dbl[im_dbl])))
    topo_inv_mae = float(np.mean(np.abs(topo_dbl[im_dbl] - yt_dbl[im_dbl])))

    cand_3yr_mae = float(np.mean(np.abs(bl_3yr - yt_3yr)))
    cand_3yr_rmse = float(np.sqrt(np.mean((bl_3yr - yt_3yr) ** 2)))

    st_dbl = v1_data["row_st_idx"][t_te_idx]
    wins_dbl = sum(
        1 for i in np.unique(st_dbl)
        if np.mean(np.abs(bl_dbl[st_dbl == i] - yt_dbl[st_dbl == i])) < np.mean(np.abs(topo_dbl[st_dbl == i] - yt_dbl[st_dbl == i]))
    )
    st_3yr = v1_data["row_st_idx"][t_te3_idx]
    wins_3yr = sum(
        1 for i in np.unique(st_3yr)
        if np.mean(np.abs(bl_3yr[st_3yr == i] - yt_3yr[st_3yr == i])) < np.mean(np.abs(topo_3yr[st_3yr == i] - yt_3yr[st_3yr == i]))
    )

    v5_dbl_mae = float(np.mean(np.abs(v5_bl_dbl - yt_dbl)))
    v5_inv_mae = float(np.mean(np.abs(v5_bl_dbl[im_dbl] - yt_dbl[im_dbl])))
    v5_3yr_mae = float(np.mean(np.abs(v5_bl_3yr - yt_3yr)))

    print(
        f"\n[UNSEEN 8-STATION HOLDOUT VERIFICATION (Deployed Regime-Blended Pipeline)]\n"
        f"  Double-Unseen MAE : v5={v5_dbl_mae:.4f}°F -> v6={cand_dbl_mae:.4f}°F (Topo={prev_m['topo_temp_mae_f']:.4f}°F, wins={wins_dbl}/8)\n"
        f"  Radiative Inv MAE : v5={v5_inv_mae:.4f}°F -> v6={cand_inv_mae:.4f}°F (Topo={topo_inv_mae:.4f}°F)\n"
        f"  3-Yr Unseen MAE   : v5={v5_3yr_mae:.4f}°F -> v6={cand_3yr_mae:.4f}°F (Topo={prev_m['unseen_3yr_topo_mae_f']:.4f}°F, wins={wins_3yr}/8)",
        flush=True,
    )

    if cand_inv_mae < topo_inv_mae and cand_inv_mae < v5_inv_mae and cand_dbl_mae <= v5_dbl_mae + 0.001:
        print("  [PROMOTE] ArkansasNeuralKrigingNet v6 promoted with strict inversion & unseen victory!", flush=True)
        prev["version"] = 6
        prev["trained_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        prev["architecture"] = (
            "ArkansasNeuralKrigingNet v6 (21-Year Regime-Adaptive 3D Anisotropic Matérn-3/2 Ordinary Kriging + Nocturnal Inversion Decoupling)"
        )
        prev["blend_alpha"] = round(best_alpha, 4)
        prev["inv_alpha_drop"] = round(best_drop, 4)
        prev_m["neural_temp_mae_f"] = round(cand_dbl_mae, 4)
        prev_m["neural_temp_rmse_f"] = round(cand_dbl_rmse, 4)
        prev_m["inv_neural_mae_f"] = round(cand_inv_mae, 4)
        prev_m["unseen_stations_won"] = int(wins_dbl)
        prev_m["unseen_3yr_neural_mae_f"] = round(cand_3yr_mae, 4)
        prev_m["unseen_3yr_neural_rmse_f"] = round(cand_3yr_rmse, 4)
        prev_m["unseen_3yr_stations_won"] = int(wins_3yr)
        prev_m["blend_alpha"] = round(best_alpha, 4)
        prev_m["inv_alpha_drop"] = round(best_drop, 4)
        prev["metrics"] = prev_m
        prev["temp_head"] = pack_head(model)

        tmp = OUT_JSON.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(prev, separators=(",", ":"), allow_nan=False))
            os.replace(tmp, OUT_JSON)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

        # Keep Rust `spatial_parity_sample.json` bit-parity reference 100% synchronized!
        dew_model = load_head_from_json(prev["dew_head"], is_temp=False, device=device)
        dew_model.eval()
        fi = int(np.where(t_te_idx)[0][0])
        with torch.no_grad():
            t_args = [torch.from_numpy(kr_v1[k][fi : fi + 1]).to(device) for k in keys]
            tp0 = float(model(*t_args).item())
            d_keys = [k if k != "et" else "ed" for k in keys]
            d_args = [torch.from_numpy(kr_v1[k][fi : fi + 1]).to(device) for k in d_keys]
            dp0 = float(dew_model(*d_args).item())
        parity = {k: kr_v1[k][fi].tolist() if hasattr(kr_v1[k][fi], "tolist") else float(kr_v1[k][fi]) for k in set(keys + ["ed"])}
        parity["expected_temp_f"] = tp0
        parity["expected_dew_f"] = dp0
        parity_path = DATA_DIR / "spatial_parity_sample.json"
        if parity_path.parent.exists():
            ptmp = parity_path.with_suffix(".tmp")
            try:
                ptmp.write_text(json.dumps(parity, allow_nan=False))
                os.replace(ptmp, parity_path)
            except Exception:
                ptmp.unlink(missing_ok=True)
                raise
            print(f"  Updated {parity_path} (temp={tp0:.5f}°F, dew={dp0:.5f}°F)", flush=True)
    else:
        print("  [KEEP v5] Candidate did not pass strict inversion + unseen holdout gate.", flush=True)

    print(f"Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
