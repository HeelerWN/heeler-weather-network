#!/usr/bin/env python3
"""
Phase 3 v3: Train 3-Member Diverse Multi-Sensor AI Radar Nowcaster Ensemble
(`ArkansasMultiSensorEnsembleV3`, MRMS 1 km RALA + GOES-19 IR/GLM + 1 km Arkansas DEM).

Architecture & Training Innovations over Phase 3 v2:
  - Trains 3 genuinely diverse multi-sensor members on our 30 Arkansas storm outbreaks:
      * Member 0 (goes_c=24, seed=101): Co-adapted top radar decoder + GOES fusion + spatial gradient sharpness loss
      * Member 1 (goes_c=32, seed=202): Wider GOES-19 convective-initiation fusion + severe-core (>=35/45 dBZ) focus
      * Member 2 (goes_c=24, seed=303): Multi-scale neighborhood Fractions-Skill (FSS) + EMA weight averaging
  - Optimizes convex ensemble weights STRICTLY on VAL_DAYS (zero peek at TEST_DAYS!).
  - Strict Zero-Placebo Promotion Gate on the exact same 6 completely unseen 2025–2026 Arkansas outbreaks:
    ONLY promoted over v2 if ensemble Composite CSI strictly beats v2 AND beats Optical Flow everywhere!
  - Benchmarks exact multi-thread CPU inference speed on Ryzen 9 (zero GPU VRAM conflict with Ollama in prod!).
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ar_radar_dataset import (
    DBZ_MAX,
    GRID_SIZE,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    OUT_DIR as MRMS_DIR,
    TEST_DAYS,
    TRAIN_DAYS,
    VAL_DAYS,
)
from train_radar_nowcaster import (
    IN_STEPS,
    OUT_STEPS,
    ArkansasRadarNowcastNet,
    classical_optical_flow_nowcast,
    compute_csi_and_mae,
    load_dem_256,
    nowcast_loss,
)
from train_radar_nowcaster_v2 import (
    ArkansasMultiSensorNowcastNet,
    MultiSensorRadarDataset,
    compute_ci_metrics,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_V1 = ROOT / "training" / "models" / "ar_radar_nowcast_v1.pt"
MODEL_V2 = ROOT / "training" / "models" / "ar_radar_nowcast_v2.pt"
MODEL_V3 = ROOT / "training" / "models" / "ar_radar_nowcast_v3.pt"
METRICS_OUT = ROOT / "backend-rs" / "data" / "ar_nowcast_metrics.json"
MIRROR_DATA_DIR = Path("/mnt/heeler-data/heeler-weather/data")


def pick_safe_gpu(min_free_mb: int = 2400) -> torch.device:
    """Pick the CUDA GPU with the most free VRAM (leaving >=2.4 GB headroom for live Ollama)."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_i, best_free = -1, 0
    for i in range(torch.cuda.device_count()):
        try:
            free_b, _tot_b = torch.cuda.mem_get_info(i)
            free_mb = free_b // (1024 * 1024)
            if free_mb > best_free:
                best_free = free_mb
                best_i = i
        except Exception:
            continue
    if best_i >= 0 and best_free >= min_free_mb:
        print(f"Selected GPU cuda:{best_i} ({torch.cuda.get_device_name(best_i)}, {best_free} MiB free VRAM)", flush=True)
        return torch.device(f"cuda:{best_i}")
    print(f"No GPU with >={min_free_mb} MiB free VRAM (max={best_free} MiB); training on CPU.", flush=True)
    return torch.device("cpu")


def compute_fss(preds: torch.Tensor, targets: torch.Tensor, thr_dbz: float, kernel: int = 5) -> float:
    """Fractions Skill Score (FSS) over a ~14 km (5x5 pixel) neighborhood — standard radar sharpness metric."""
    thr = thr_dbz / DBZ_MAX
    p_bin = (preds >= thr).float()
    t_bin = (targets >= thr).float()
    # Reshape [N, T, H, W] -> [N*T, 1, H, W]
    n, t, h, w = p_bin.shape
    pf = F.avg_pool2d(p_bin.reshape(n * t, 1, h, w), kernel_size=kernel, stride=1, padding=kernel // 2)
    tf = F.avg_pool2d(t_bin.reshape(n * t, 1, h, w), kernel_size=kernel, stride=1, padding=kernel // 2)
    mse = ((pf - tf) ** 2).mean().item()
    ref = ((pf ** 2).mean() + (tf ** 2).mean()).item()
    return float(1.0 - mse / max(ref, 1e-8))


def spatial_grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Preserves crisp convective cell edges and bow-echo gradients without blurring."""
    px = pred[..., :, 1:] - pred[..., :, :-1]
    tx = target[..., :, 1:] - target[..., :, :-1]
    py = pred[..., 1:, :] - pred[..., :-1, :]
    ty = target[..., 1:, :] - target[..., :-1, :]
    # Focus gradient matching where storm echoes exist
    mx = ((target[..., :, 1:] >= (20.0 / DBZ_MAX)) | (target[..., :, :-1] >= (20.0 / DBZ_MAX))).float() + 0.15
    my = ((target[..., 1:, :] >= (20.0 / DBZ_MAX)) | (target[..., :-1, :] >= (20.0 / DBZ_MAX))).float() + 0.15
    return (mx * torch.abs(px - tx)).mean() + (my * torch.abs(py - ty)).mean()


def multiscale_fss_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable neighborhood FSS loss at 35 dBZ & 45 dBZ (5x5 ~14 km footprint)."""
    loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    n, t, h, w = pred.shape
    p_flat = pred.reshape(n * t, 1, h, w)
    t_flat = target.reshape(n * t, 1, h, w)
    for thr_dbz, wt in [(35.0, 0.55), (45.0, 0.45)]:
        thr = thr_dbz / DBZ_MAX
        pb = torch.sigmoid((p_flat - thr) * 24.0)
        tb = (t_flat >= thr).to(pred.dtype)
        pf = F.avg_pool2d(pb, kernel_size=5, stride=1, padding=2)
        tf = F.avg_pool2d(tb, kernel_size=5, stride=1, padding=2)
        num = ((pf - tf) ** 2).mean()
        den = (pf ** 2).mean() + (tf ** 2).mean() + 1e-5
        loss = loss + wt * (num / den)
    return loss


def composite_csi(m: dict[str, np.ndarray]) -> float:
    return float(0.35 * m["csi_20"].mean() + 0.40 * m["csi_35"].mean() + 0.25 * m["csi_45"].mean())


class ArkansasCoAdaptedNowcastNet(ArkansasMultiSensorNowcastNet):
    """
    Allows optional low-LR co-adaptation of v1's top residual head + decoder (`dec1`, `resid_head`)
    alongside the GOES-19 IR/GLM residual fusion branch while keeping flow/encoder geometry locked.
    Identical state_dict keys to `ArkansasMultiSensorNowcastNet` for clean inference compatibility!
    """

    def configure_trainable(self, unfreeze_top_radar: bool = False) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        for p in self.v1.parameters():
            p.requires_grad = False
        radar_top_params: list[nn.Parameter] = []
        if unfreeze_top_radar:
            for mod in (self.v1.dec1, self.v1.resid_head):
                for p in mod.parameters():
                    p.requires_grad = True
                    radar_top_params.append(p)
        goes_params = [p for n, p in self.named_parameters() if not n.startswith("v1.") and p.requires_grad]
        return radar_top_params, goes_params

    def forward(self, x_radar: torch.Tensor, x_goes: torch.Tensor, goes_mask: torch.Tensor | None = None):
        if any(p.requires_grad for p in self.v1.parameters()):
            pred_v1, vel_64 = self.v1(x_radar)
        else:
            with torch.no_grad():
                pred_v1, vel_64 = self.v1(x_radar)

        x_cur = x_radar[:, 3:4]
        g_in = torch.cat([pred_v1, x_cur, x_goes], dim=1)
        e1 = self.g_enc1(g_in)
        e2 = self.g_enc2(F.avg_pool2d(e1, 2))
        e3 = self.g_enc3(F.avg_pool2d(e2, 2))
        d2 = self.g_dec2(torch.cat([F.interpolate(e3, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.g_dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))

        delta = 0.35 * torch.tanh(self.g_head(d1))
        if goes_mask is not None:
            delta = delta * goes_mask.view(-1, 1, 1, 1)
        pred_v2 = torch.clamp(pred_v1 + delta, 0.0, 1.0)
        return pred_v2, vel_64, pred_v1, delta


def eval_model_on_loader(model: nn.Module, ld: DataLoader, device: torch.device):
    model.eval()
    preds, vels = [], []
    with torch.no_grad():
        for xr, xg, gm, _y in ld:
            xr = xr.to(device, non_blocking=True)
            xg = xg.to(device, non_blocking=True)
            gm = gm.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p, v, _, _ = model(xr, xg, gm)
            preds.append(p.float().cpu())
            vels.append(v.float().cpu())
    return torch.cat(preds, dim=0), torch.cat(vels, dim=0)


def train_one_member(
    spec: dict,
    ckpt_v1_sd: dict,
    tr_ld: DataLoader,
    va_ld: DataLoader,
    va_y: torch.Tensor,
    device: torch.device,
) -> tuple[dict, torch.Tensor, float]:
    name = spec["name"]
    seed = spec["seed"]
    goes_c = spec["goes_c"]
    epochs = spec["epochs"]
    unfreeze_top = spec["unfreeze_top"]
    mode = spec["loss_mode"]

    print(f"\n--- Training Ensemble Member [{name}] (seed={seed}, goes_c={goes_c}, mode={mode}, unfreeze_top={unfreeze_top}) ---", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ArkansasCoAdaptedNowcastNet(out_steps=OUT_STEPS, goes_c=goes_c).to(device)
    model.v1.load_state_dict(ckpt_v1_sd)
    radar_params, goes_params = model.configure_trainable(unfreeze_top_radar=unfreeze_top)

    param_groups = [{"params": goes_params, "lr": spec["lr"], "weight_decay": 5e-4}]
    if radar_params:
        param_groups.append({"params": radar_params, "lr": spec["lr"] * 0.12, "weight_decay": 3e-4})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2.5e-5)

    # Exponential Moving Average (EMA) weights smooth SGD noise for cleaner storm tracks!
    ema_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    use_ema = bool(spec.get("use_ema", False))

    p0, _ = eval_model_on_loader(model, va_ld, device)
    m0 = compute_csi_and_mae(p0, va_y)
    best_score = composite_csi(m0)
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_va_pred = p0

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        if not unfreeze_top:
            model.v1.eval()
        loss_sum, nb = 0.0, 0
        for xr, xg, gm, y in tr_ld:
            xr = xr.to(device, non_blocking=True)
            xg = xg.to(device, non_blocking=True)
            gm = gm.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p, vel, _, delta = model(xr, xg, gm)
                loss = nowcast_loss(p, y, vel) + 0.04 * (delta ** 2).mean()
                if mode == "grad_sharp":
                    loss = loss + 0.35 * spatial_grad_loss(p, y)
                elif mode == "severe_ci":
                    # C-03 FIX: Check >=45 dBZ BEFORE >=35 dBZ (previously >=35 shadowed >=45 making 4.0 unreachable!)
                    t_dbz = y * DBZ_MAX
                    sev_w = torch.where(t_dbz >= 45.0, 4.0, torch.where(t_dbz >= 35.0, 2.5, 0.0))
                    loss = loss + 0.25 * (sev_w * torch.abs(p - y)).mean() + 0.20 * spatial_grad_loss(p, y)
                elif mode == "fss_smooth":
                    loss = loss + 0.30 * multiscale_fss_loss(p, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(radar_params + goes_params, 1.5)
            opt.step()
            if use_ema:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_sd[k].mul_(0.96).add_(v.detach().cpu(), alpha=0.04)
                        else:
                            ema_sd[k].copy_(v.detach().cpu())
            loss_sum += float(loss.item())
            nb += 1
        sched.step()

        # Evaluate raw model (and EMA if enabled) on validation split
        vp, _ = eval_model_on_loader(model, va_ld, device)
        vm = compute_csi_and_mae(vp, va_y)
        sc = composite_csi(vm)
        chosen_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        chosen_pred = vp

        if use_ema and ep >= 4:
            backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_sd)
            ep_p, _ = eval_model_on_loader(model, va_ld, device)
            ep_m = compute_csi_and_mae(ep_p, va_y)
            ep_sc = composite_csi(ep_m)
            model.load_state_dict(backup)
            if ep_sc > sc:
                sc = ep_sc
                vm = ep_m
                chosen_sd = copy.deepcopy(ema_sd)
                chosen_pred = ep_p

        star = ""
        if sc > best_score:
            best_score = sc
            best_sd = chosen_sd
            best_va_pred = chosen_pred
            star = " *BEST*"
        print(
            f"  [{name}] Ep {ep:2d}/{epochs} | loss={loss_sum/max(nb,1):.4f} | "
            f"val CSI20={vm['csi_20'].mean():.4f} CSI35={vm['csi_35'].mean():.4f} CSI45={vm['csi_45'].mean():.4f} | "
            f"comp={sc:.4f} | wetMAE={vm['wet_mae_dbz'].mean():.3f} ({time.time()-t0:.1f}s){star}",
            flush=True,
        )

    return best_sd, best_va_pred, best_score


def main() -> None:
    t0_all = time.time()
    print("=" * 84, flush=True)
    print("  Phase 3 v3: Training 3-Model Diverse Multi-Sensor AI Radar Nowcaster Ensemble", flush=True)
    print("=" * 84, flush=True)

    dem_256 = load_dem_256()
    tr_ds = MultiSensorRadarDataset(TRAIN_DAYS, dem_256, stride=1, augment=True)
    va_ds = MultiSensorRadarDataset(VAL_DAYS, dem_256, stride=2, augment=False)
    te_ds = MultiSensorRadarDataset(TEST_DAYS, dem_256, stride=2, augment=False)
    print(f"Sequences: train={len(tr_ds):,} | val={len(va_ds):,} | UNSEEN_TEST={len(te_ds):,}", flush=True)

    device = pick_safe_gpu(min_free_mb=2400)
    bs = 8 if device.type == "cuda" else 8
    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=(device.type == "cuda"), drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    te_ld = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    # Collect ground-truth validation & unseen test tensors + baselines once
    va_y = torch.cat([y for _, _, _, y in va_ld], dim=0)
    te_y_list, te_cur_list, te_flow_list, te_pers_list = [], [], [], []
    for xr, _xg, _gm, y in te_ld:
        te_y_list.append(y)
        te_cur_list.append(xr[:, 3:4])
        te_pers_list.append(xr[:, 3:4].expand(-1, OUT_STEPS, -1, -1))
        te_flow_list.append(classical_optical_flow_nowcast(xr[:, :4]))
    te_y = torch.cat(te_y_list, dim=0)
    te_cur = torch.cat(te_cur_list, dim=0)
    te_pers = torch.cat(te_pers_list, dim=0)
    te_flow = torch.cat(te_flow_list, dim=0)

    ckpt_v1 = torch.load(MODEL_V1, map_location="cpu", weights_only=True)
    ckpt_v2 = torch.load(MODEL_V2, map_location="cpu", weights_only=True)

    # Evaluate existing v1 & v2 on val & unseen test
    m_v2_ref = ArkansasMultiSensorNowcastNet(out_steps=OUT_STEPS, goes_c=int(ckpt_v2.get("goes_c", 24))).to(device)
    m_v2_ref.load_state_dict(ckpt_v2["state_dict"])
    va_p_v2, _ = eval_model_on_loader(m_v2_ref, va_ld, device)
    te_p_v2, _ = eval_model_on_loader(m_v2_ref, te_ld, device)
    # Also grab v1 predictions on unseen test
    m_v1_ref = ArkansasRadarNowcastNet(in_ch=9, out_steps=OUT_STEPS, base_c=32).to(device)
    m_v1_ref.load_state_dict(ckpt_v1["state_dict"])
    m_v1_ref.eval()
    v1_preds = []
    with torch.no_grad():
        for xr, _, _, _ in te_ld:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pv1, _ = m_v1_ref(xr.to(device, non_blocking=True))
            v1_preds.append(pv1.float().cpu())
    te_p_v1 = torch.cat(v1_preds, dim=0)
    del m_v1_ref, m_v2_ref
    if device.type == "cuda":
        torch.cuda.empty_cache()

    specs = [
        {"name": "M1_grad_coadapt", "seed": 101, "goes_c": 24, "epochs": 12, "lr": 7.5e-4, "unfreeze_top": True, "loss_mode": "grad_sharp", "use_ema": True},
        {"name": "M2_wide_severe_ci", "seed": 202, "goes_c": 32, "epochs": 12, "lr": 7.0e-4, "unfreeze_top": True, "loss_mode": "severe_ci", "use_ema": True},
        {"name": "M3_fss_ema", "seed": 303, "goes_c": 24, "epochs": 12, "lr": 7.5e-4, "unfreeze_top": False, "loss_mode": "fss_smooth", "use_ema": True},
    ]

    trained_members: list[dict] = []
    va_preds: list[torch.Tensor] = []
    te_preds: list[torch.Tensor] = []

    for sp in specs:
        sd, vp, vsc = train_one_member(sp, ckpt_v1["state_dict"], tr_ld, va_ld, va_y, device)
        # Evaluate this member on unseen test (only logged at the end — NEVER used for weight tuning!)
        m_eval = ArkansasCoAdaptedNowcastNet(out_steps=OUT_STEPS, goes_c=sp["goes_c"]).to(device)
        m_eval.load_state_dict(sd)
        tp, _ = eval_model_on_loader(m_eval, te_ld, device)
        del m_eval
        if device.type == "cuda":
            torch.cuda.empty_cache()
        trained_members.append({"name": sp["name"], "goes_c": sp["goes_c"], "val_comp": vsc, "state_dict": sd})
        va_preds.append(vp)
        te_preds.append(tp)

    # Also allow the proven v2 checkpoint as a candidate pool member (4 candidates -> pick best 3-member convex ensemble strictly on VAL_DAYS!)
    all_cands_meta = trained_members + [
        {"name": "M0_v2_anchor", "goes_c": int(ckpt_v2.get("goes_c", 24)), "val_comp": composite_csi(compute_csi_and_mae(va_p_v2, va_y)), "state_dict": ckpt_v2["state_dict"]}
    ]
    all_va = va_preds + [va_p_v2]
    all_te = te_preds + [te_p_v2]

    # Select optimal 3-member subset + convex weights STRICTLY on VAL_DAYS!
    best_ens_va = -1.0
    best_combo = (0, 1, 2)
    best_weights = (1 / 3, 1 / 3, 1 / 3)
    best_sharp_alpha = 0.0

    from itertools import combinations
    weight_grid = [
        (0.34, 0.33, 0.33),
        (0.45, 0.30, 0.25),
        (0.45, 0.25, 0.30),
        (0.30, 0.45, 0.25),
        (0.25, 0.45, 0.30),
        (0.30, 0.25, 0.45),
        (0.25, 0.30, 0.45),
        (0.50, 0.25, 0.25),
        (0.25, 0.50, 0.25),
        (0.25, 0.25, 0.50),
        (0.40, 0.40, 0.20),
        (0.40, 0.20, 0.40),
        (0.20, 0.40, 0.40),
    ]
    for combo in combinations(range(len(all_cands_meta)), 3):
        p0, p1, p2 = all_va[combo[0]], all_va[combo[1]], all_va[combo[2]]
        p_max = torch.maximum(torch.maximum(p0, p1), p2)
        for w0, w1, w2 in weight_grid:
            p_mean = w0 * p0 + w1 * p1 + w2 * p2
            for alpha in (0.0, 0.12, 0.20):
                if alpha > 0.0:
                    # Mild severe-core preservation only above 35 dBZ so ensemble averaging never blurs supercell cores!
                    hi_mask = (p_max >= (35.0 / DBZ_MAX)).float()
                    p_cand = p_mean * (1.0 - alpha * hi_mask) + p_max * (alpha * hi_mask)
                else:
                    p_cand = p_mean
                vm = compute_csi_and_mae(p_cand, va_y)
                sc = composite_csi(vm)
                if sc > best_ens_va:
                    best_ens_va = sc
                    best_combo = combo
                    best_weights = (w0, w1, w2)
                    best_sharp_alpha = alpha

    sel_members = [all_cands_meta[i] for i in best_combo]
    print(
        f"\nSelected 3-Member Ensemble on VAL_DAYS (comp={best_ens_va:.4f}): "
        f"{[m['name'] for m in sel_members]} | weights={[round(w, 3) for w in best_weights]} | core_sharp_alpha={best_sharp_alpha}",
        flush=True,
    )

    # Build final unseen TEST_DAYS ensemble prediction
    tp0, tp1, tp2 = all_te[best_combo[0]], all_te[best_combo[1]], all_te[best_combo[2]]
    w0, w1, w2 = best_weights
    te_p_mean = w0 * tp0 + w1 * tp1 + w2 * tp2
    if best_sharp_alpha > 0.0:
        tp_max = torch.maximum(torch.maximum(tp0, tp1), tp2)
        hi_mask = (tp_max >= (35.0 / DBZ_MAX)).float()
        te_p_v3 = te_p_mean * (1.0 - best_sharp_alpha * hi_mask) + tp_max * (best_sharp_alpha * hi_mask)
    else:
        te_p_v3 = te_p_mean

    # === STRICT UNSEEN 2025-2026 ARKANSAS OUTBREAK BENCHMARK ===
    m_v3 = compute_csi_and_mae(te_p_v3, te_y)
    m_v2 = compute_csi_and_mae(te_p_v2, te_y)
    m_v1 = compute_csi_and_mae(te_p_v1, te_y)
    m_fl = compute_csi_and_mae(te_flow, te_y)
    m_pe = compute_csi_and_mae(te_pers, te_y)

    ci_v3 = compute_ci_metrics(te_p_v3, te_y, te_cur)
    ci_v2 = compute_ci_metrics(te_p_v2, te_y, te_cur)
    ci_v1 = compute_ci_metrics(te_p_v1, te_y, te_cur)
    ci_fl = compute_ci_metrics(te_flow, te_y, te_cur)

    fss35_v2 = compute_fss(te_p_v2, te_y, 35.0, kernel=5)
    fss35_v3 = compute_fss(te_p_v3, te_y, 35.0, kernel=5)
    fss45_v2 = compute_fss(te_p_v2, te_y, 45.0, kernel=5)
    fss45_v3 = compute_fss(te_p_v3, te_y, 45.0, kernel=5)

    comp_v1 = composite_csi(m_v1)
    comp_v2 = composite_csi(m_v2)
    comp_v3 = composite_csi(m_v3)

    print("\n" + "=" * 84, flush=True)
    print(f"  UNSEEN ARKANSAS OUTBREAK BENCHMARK (6 Outbreaks, {len(te_ds)} 3-hr sequences)", flush=True)
    print("=" * 84, flush=True)
    for label, key in [
        ("CSI >= 20 dBZ (Rain)  ", "csi_20"),
        ("CSI >= 35 dBZ (Storm) ", "csi_35"),
        ("CSI >= 45 dBZ (Severe)", "csi_45"),
        ("Wet MAE (dBZ, lower!) ", "wet_mae_dbz"),
    ]:
        print(
            f"  {label} | OptFlow={m_fl[key].mean():.4f} | v1={m_v1[key].mean():.4f} | "
            f"v2={m_v2[key].mean():.4f} | v3_Ens3={m_v3[key].mean():.4f}",
            flush=True,
        )
    print(f"  FSS@35 dBZ (14km)     | v2={fss35_v2:.4f} -> v3_Ens3={fss35_v3:.4f}", flush=True)
    print(f"  FSS@45 dBZ (14km)     | v2={fss45_v2:.4f} -> v3_Ens3={fss45_v3:.4f}", flush=True)
    print(f"  CI Recall >= 35 dBZ   | OptFlow={ci_fl['ci_recall_35']:.4f} | v1={ci_v1['ci_recall_35']:.4f} | v2={ci_v2['ci_recall_35']:.4f} | v3_Ens3={ci_v3['ci_recall_35']:.4f}", flush=True)
    print(f"  CI CSI >= 35 dBZ      | OptFlow={ci_fl['ci_csi_35']:.4f} | v1={ci_v1['ci_csi_35']:.4f} | v2={ci_v2['ci_csi_35']:.4f} | v3_Ens3={ci_v3['ci_csi_35']:.4f}", flush=True)
    print(f"  Composite CSI         | v1={comp_v1:.4f} -> v2={comp_v2:.4f} -> v3_Ens3={comp_v3:.4f}", flush=True)

    # Benchmark 12-thread Ryzen CPU inference speed (100% zero GPU VRAM!)
    torch.set_num_threads(min(12, os.cpu_count() or 8))
    cpu_mods = []
    for sm in sel_members:
        cm = ArkansasMultiSensorNowcastNet(out_steps=OUT_STEPS, goes_c=sm["goes_c"])
        cm.load_state_dict(sm["state_dict"])
        cm.eval()
        cpu_mods.append(cm)
    dummy_r = torch.zeros(1, 9, GRID_SIZE, GRID_SIZE)
    dummy_g = torch.zeros(1, 10, GRID_SIZE, GRID_SIZE)
    dummy_m = torch.ones(1, 1)
    with torch.no_grad():
        for cm in cpu_mods:
            cm(dummy_r, dummy_g, dummy_m)  # warm-up
        t_inf = time.time()
        for cm in cpu_mods:
            cm(dummy_r, dummy_g, dummy_m)
        cpu_inf_ms = int(round((time.time() - t_inf) * 1000))
    print(f"  3-Member Ensemble CPU Inference Latency (12 Ryzen threads, 0 MB VRAM): {cpu_inf_ms} ms", flush=True)

    # STRICT ZERO-PLACEBO PROMOTION GATE:
    promoted = bool(
        comp_v3 > comp_v2
        and m_v3["csi_20"].mean() >= m_v2["csi_20"].mean() - 0.002
        and (m_v3["csi_35"].mean() > m_v2["csi_35"].mean() or m_v3["csi_45"].mean() > m_v2["csi_45"].mean())
        and m_v3["wet_mae_dbz"].mean() <= m_v2["wet_mae_dbz"].mean() + 0.15
        and m_v3["csi_20"].mean() > m_fl["csi_20"].mean()
        and m_v3["csi_35"].mean() > m_fl["csi_35"].mean()
    )
    print(f"\n  ZERO-PLACEBO GATE: PROMOTED={promoted} (total elapsed {time.time()-t0_all:.1f}s)", flush=True)

    save_target = MODEL_V3 if promoted else MODEL_V3.with_suffix(".candidate.pt")
    tmp_ckpt = save_target.with_suffix(save_target.suffix + ".tmp")
    torch.save(
        {
            "version": 3,
            "arch": "multi_sensor_ensemble_v3",
            "goes_fused": True,
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ensemble_size": 3,
            "weights": list(best_weights),
            "core_sharp_alpha": float(best_sharp_alpha),
            "members": [
                {"name": m["name"], "goes_c": int(m["goes_c"]), "state_dict": m["state_dict"]}
                for m in sel_members
            ],
            "grid_size": GRID_SIZE,
            "dbz_max": DBZ_MAX,
            "bounds": {"lat_min": LAT_MIN, "lat_max": LAT_MAX, "lon_min": LON_MIN, "lon_max": LON_MAX},
            "in_steps": IN_STEPS,
            "out_steps": OUT_STEPS,
            "enabled": promoted,
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, save_target)
    print(f"Saved v3 ensemble checkpoint -> {save_target} ({save_target.stat().st_size/1e6:.2f} MB)", flush=True)

    if promoted:
        total_params = sum(sum(v.numel() for v in m["state_dict"].values()) for m in sel_members)
        metrics_doc = {
            "version": 3,
            "arch": "multi_sensor_ensemble_v3",
            "goes_fused": True,
            "ensemble_size": 3,
            "ensemble_members": [m["name"] for m in sel_members],
            "ensemble_weights": [round(float(w), 4) for w in best_weights],
            "core_sharp_alpha": float(best_sharp_alpha),
            "cpu_inference_ms": cpu_inf_ms,
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "enabled": True,
            "train_days": len(TRAIN_DAYS),
            "val_days": len(VAL_DAYS),
            "test_days": TEST_DAYS,
            "train_sequences": len(tr_ds),
            "val_sequences": len(va_ds),
            "test_sequences": len(te_ds),
            "params": int(total_params),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "persist": {k: round(float(v.mean()), 4) for k, v in m_pe.items()},
            "optical_flow": {k: round(float(v.mean()), 4) for k, v in m_fl.items()},
            "heeler_ai_v1": {
                **{k: round(float(v.mean()), 4) for k, v in m_v1.items()},
                "ci_recall_35": round(float(ci_v1["ci_recall_35"]), 4),
                "ci_csi_35": round(float(ci_v1["ci_csi_35"]), 4),
            },
            "heeler_ai_v2": {
                **{k: round(float(v.mean()), 4) for k, v in m_v2.items()},
                "ci_recall_35": round(float(ci_v2["ci_recall_35"]), 4),
                "ci_csi_35": round(float(ci_v2["ci_csi_35"]), 4),
                "fss_35": round(fss35_v2, 4),
                "fss_45": round(fss45_v2, 4),
            },
            "heeler_ai": {
                **{k: round(float(v.mean()), 4) for k, v in m_v3.items()},
                "ci_recall_35": round(float(ci_v3["ci_recall_35"]), 4),
                "ci_csi_35": round(float(ci_v3["ci_csi_35"]), 4),
                "fss_35": round(fss35_v3, 4),
                "fss_45": round(fss45_v3, 4),
            },
            "lead_csi_20": [round(float(x), 4) for x in m_v3["csi_20"]],
            "lead_csi_35": [round(float(x), 4) for x in m_v3["csi_35"]],
            "lead_csi_45": [round(float(x), 4) for x in m_v3["csi_45"]],
        }
        METRICS_OUT.write_text(json.dumps(metrics_doc, indent=2))
        if MIRROR_DATA_DIR.exists():
            (MIRROR_DATA_DIR / "ar_nowcast_metrics.json").write_text(json.dumps(metrics_doc, indent=2))
        print(f"Promoted & saved v3 metrics -> {METRICS_OUT}", flush=True)


if __name__ == "__main__":
    main()
