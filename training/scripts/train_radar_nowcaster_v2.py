#!/usr/bin/env python3
"""
Phase 3 v2: Train `ArkansasMultiSensorNowcastNet` — Proven Phase 3 v1 Radar Backbone +
Lightweight Multi-Scale GOES-16/19 IR & GLM Lightning Residual Fusion Branch (~145K trainable params).

Why Residual Fusion over Frozen v1?
  1. Preserves 100% of v1's converged 2.77M-param semi-Lagrangian radar advection without overfitting
     the radar backbone on 30 training outbreak days.
  2. Dedicated multi-scale GOES branch sees `[pred_v1 (8), x_cur (1), ir_4 (4), ir_trends (2), glm_4 (4)]`
     and outputs a bounded residual growth/decay/convective-initiation adjustment (`0.35 * tanh(...)`).
  3. Explicitly gated by `goes_mask`: if GOES-19 S3 is ever unavailable at runtime, output reduces
     mathematically bit-for-bit to v1 with zero degradation!
  4. Strict Zero-Placebo Gate on the exact same 6 completely unseen 2025–2026 Arkansas outbreaks!
"""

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
from torch.utils.data import DataLoader, Dataset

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
    ResBlock,
    classical_optical_flow_nowcast,
    compute_csi_and_mae,
    load_dem_256,
    nowcast_loss,
    pick_idle_gpu,
)

ROOT = Path(__file__).resolve().parents[2]
GOES_DIR = MRMS_DIR.parent / "goes_ar_nowcast"
MODEL_V1 = ROOT / "training" / "models" / "ar_radar_nowcast_v1.pt"
MODEL_V2 = ROOT / "training" / "models" / "ar_radar_nowcast_v2.pt"
METRICS_OUT = ROOT / "backend-rs" / "data" / "ar_nowcast_metrics.json"


class MultiSensorRadarDataset(Dataset):
    """Exact same 3-hour Arkansas storm windows as v1, paired with aligned GOES-16/19 IR + GLM."""

    def __init__(self, days: list[str], dem_256: np.ndarray, stride: int = 1, augment: bool = False):
        self.dem = dem_256
        self.augment = augment
        self.day_mrms: list[np.ndarray] = []
        self.day_ir: list[np.ndarray] = []
        self.day_glm: list[np.ndarray] = []
        self.day_ir_ok: list[np.ndarray] = []
        self.day_glm_ok: list[np.ndarray] = []
        self.samples: list[tuple[int, int, float, float]] = []

        for day in days:
            mp = MRMS_DIR / f"{day}.npz"
            gp = GOES_DIR / f"{day}.npz"
            if not mp.exists():
                continue
            dm = np.load(mp, allow_pickle=False)
            frames = dm["frames"]
            valid = dm["valid"]

            if gp.exists():
                dg = np.load(gp, allow_pickle=False)
                ir_f = dg["ir_frames"]
                glm_f = dg["glm_frames"]
                ir_v = dg["ir_valid"]
                glm_v = dg["glm_valid"]
            else:
                ir_f = np.zeros_like(frames)
                glm_f = np.zeros_like(frames)
                ir_v = np.zeros(96, dtype=bool)
                glm_v = np.zeros(96, dtype=bool)

            day_idx = len(self.day_mrms)
            self.day_mrms.append(frames)
            self.day_ir.append(ir_f)
            self.day_glm.append(glm_f)
            self.day_ir_ok.append(ir_v)
            self.day_glm_ok.append(glm_v)

            dt = datetime.strptime(day, "%Y%m%d")
            ang = 2.0 * math.pi * (dt.timetuple().tm_yday / 365.25)
            sin_doy, cos_doy = math.sin(ang), math.cos(ang)

            thr20 = int(20.0 * 255.0 / DBZ_MAX)
            for s in range(0, 96 - (IN_STEPS + OUT_STEPS) + 1, stride):
                if not valid[s : s + IN_STEPS + OUT_STEPS].all():
                    continue
                cur_wet = (frames[s + IN_STEPS - 1] >= thr20).mean()
                fut_wet = (frames[s + IN_STEPS : s + IN_STEPS + OUT_STEPS] >= thr20).mean()
                if cur_wet >= 0.008 or fut_wet >= 0.008:
                    self.samples.append((day_idx, s, sin_doy, cos_doy))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        day_idx, s, sin_doy, cos_doy = self.samples[idx]
        seq = self.day_mrms[day_idx][s : s + IN_STEPS + OUT_STEPS].astype(np.float32) * (1.0 / 255.0)
        x_in = seq[:IN_STEPS]
        y_out = seq[IN_STEPS:]
        dem = self.dem

        ir_ok = bool(self.day_ir_ok[day_idx][s : s + IN_STEPS].all())
        glm_ok = bool(self.day_glm_ok[day_idx][s : s + IN_STEPS].all())
        ir_in = (
            self.day_ir[day_idx][s : s + IN_STEPS].astype(np.float32) * (1.0 / 255.0)
            if ir_ok
            else np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        )
        glm_in = (
            self.day_glm[day_idx][s : s + IN_STEPS].astype(np.float32) * (1.0 / 255.0)
            if glm_ok
            else np.zeros((IN_STEPS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        )
        goes_present = 1.0 if ir_ok else 0.0

        # C-03 FIX: Border/zero-padded spatial shift augmentation (±20 px) instead of periodic np.roll
        # (never wrap Arkansas storms or Ozark/Ouachita DEM terrain across opposite domain edges!)
        if self.augment and np.random.rand() < 0.7:
            sy = int(np.random.randint(-20, 21))
            sx = int(np.random.randint(-20, 21))
            def _shift3d(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
                out = np.zeros_like(arr)
                h, w = arr.shape[1], arr.shape[2]
                y0_s, y1_s = max(0, -dy), min(h, h - dy)
                x0_s, x1_s = max(0, -dx), min(w, w - dx)
                y0_d, y1_d = max(0, dy), min(h, h + dy)
                x0_d, x1_d = max(0, dx), min(w, w + dx)
                out[:, y0_d:y1_d, x0_d:x1_d] = arr[:, y0_s:y1_s, x0_s:x1_s]
                return out
            def _shift2d_edge(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
                pad_y, pad_x = abs(dy), abs(dx)
                p = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
                h, w = arr.shape
                return p[pad_y - dy : pad_y - dy + h, pad_x - dx : pad_x - dx + w]
            x_in = _shift3d(x_in, sy, sx)
            y_out = _shift3d(y_out, sy, sx)
            ir_in = _shift3d(ir_in, sy, sx)
            glm_in = _shift3d(glm_in, sy, sx)
            dem = _shift2d_edge(dem, sy, sx)

        trend15 = x_in[3:4] - x_in[2:3]
        trend45 = x_in[3:4] - x_in[0:1]
        ir_t15 = ir_in[3:4] - ir_in[2:3]
        ir_t45 = ir_in[3:4] - ir_in[0:1]
        sd = np.full((1, GRID_SIZE, GRID_SIZE), sin_doy, dtype=np.float32)
        cd = np.full((1, GRID_SIZE, GRID_SIZE), cos_doy, dtype=np.float32)

        x_radar = np.concatenate([x_in, trend15, trend45, dem[None, :, :], sd, cd], axis=0)  # [9, 256, 256]
        x_goes = np.concatenate([ir_in, ir_t15, ir_t45, glm_in], axis=0)                     # [10, 256, 256]
        return (
            torch.from_numpy(x_radar),
            torch.from_numpy(x_goes),
            torch.tensor([goes_present], dtype=torch.float32),
            torch.from_numpy(y_out),
        )


class ArkansasMultiSensorNowcastNet(nn.Module):
    """
    Frozen Phase 3 v1 Radar Backbone + Compact Multi-Scale GOES-19 IR/GLM Residual Fusion Branch.
    Zero-initialized output head starts bit-for-bit equal to v1 and learns pure GOES IR cooling +
    GLM lightning convective initiation, intensification, and decay refinements (~145K params).
    """

    def __init__(self, out_steps: int = OUT_STEPS, goes_c: int = 24):
        super().__init__()
        self.v1 = ArkansasRadarNowcastNet(in_ch=9, out_steps=out_steps, base_c=32)
        # Compact 3-scale GOES fusion UNet: input = [pred_v1 (8), x_cur (1), x_goes (10)] = 19 ch
        self.g_enc1 = ResBlock(out_steps + 1 + 10, goes_c)         # 256
        self.g_enc2 = ResBlock(goes_c, goes_c * 2)                 # 128
        self.g_enc3 = ResBlock(goes_c * 2, goes_c * 3)             # 64
        self.g_dec2 = ResBlock(goes_c * 5, goes_c * 2)             # 128
        self.g_dec1 = ResBlock(goes_c * 3, goes_c)                 # 256
        self.g_head = nn.Sequential(
            nn.Conv2d(goes_c, goes_c, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(goes_c, out_steps, 3, padding=1),
        )
        nn.init.zeros_(self.g_head[-1].weight)
        nn.init.zeros_(self.g_head[-1].bias)

    def freeze_v1(self) -> None:
        for p in self.v1.parameters():
            p.requires_grad = False
        self.v1.eval()

    def forward(self, x_radar: torch.Tensor, x_goes: torch.Tensor, goes_mask: torch.Tensor | None = None):
        with torch.no_grad():
            pred_v1, vel_64 = self.v1(x_radar)

        x_cur = x_radar[:, 3:4]
        g_in = torch.cat([pred_v1, x_cur, x_goes], dim=1)  # [B, 19, 256, 256]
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


def compute_ci_metrics(preds: torch.Tensor, targets: torch.Tensor, x_cur: torch.Tensor) -> dict[str, float]:
    cur_dbz = x_cur * DBZ_MAX
    cur_near = F.max_pool2d(cur_dbz, kernel_size=5, stride=1, padding=2)
    was_clear = (cur_near < 15.0).expand(-1, OUT_STEPS - 1, -1, -1)

    p_fut = preds[:, 1:] * DBZ_MAX
    t_fut = targets[:, 1:] * DBZ_MAX
    ci_true = was_clear & (t_fut >= 35.0)
    ci_pred = was_clear & (p_fut >= 35.0)
    hits = (ci_true & ci_pred).sum().float().item()
    tot_true = ci_true.sum().float().item()
    tot_pred = ci_pred.sum().float().item()
    return {
        "ci_recall_35": hits / max(tot_true, 1.0),
        "ci_csi_35": hits / max(tot_true + tot_pred - hits, 1.0),
    }


def main():
    print("=" * 80, flush=True)
    print("  Phase 3 v2: Training GOES-19 IR + GLM Residual Fusion (Frozen v1 Radar Backbone)", flush=True)
    print("=" * 80, flush=True)
    torch.manual_seed(42)
    np.random.seed(42)

    dem_256 = load_dem_256()
    tr_ds = MultiSensorRadarDataset(TRAIN_DAYS, dem_256, stride=1, augment=True)
    va_ds = MultiSensorRadarDataset(VAL_DAYS, dem_256, stride=2, augment=False)
    te_ds = MultiSensorRadarDataset(TEST_DAYS, dem_256, stride=2, augment=False)
    print(f"Sequences: train={len(tr_ds):,} | val={len(va_ds):,} | UNSEEN_TEST={len(te_ds):,}", flush=True)

    device = pick_idle_gpu()
    tr_ld = DataLoader(tr_ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    te_ld = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model = ArkansasMultiSensorNowcastNet(out_steps=OUT_STEPS, goes_c=24).to(device)
    ckpt1 = torch.load(MODEL_V1, map_location=device, weights_only=True)
    model.v1.load_state_dict(ckpt1["state_dict"])
    model.freeze_v1()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in trainable)
    print(f"Total params: {n_total:,} | Trainable GOES fusion params: {n_train:,}", flush=True)

    epochs = 12
    opt = torch.optim.AdamW(trainable, lr=8.0e-4, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    def eval_split(ld, include_baselines: bool = False):
        model.eval()
        all_p2, all_p1, all_y, all_cur, all_pers, all_flow = [], [], [], [], [], []
        with torch.no_grad():
            for xr, xg, gm, y in ld:
                xr = xr.to(device, non_blocking=True)
                xg = xg.to(device, non_blocking=True)
                gm = gm.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    p2, _, p1, _ = model(xr, xg, gm)
                all_p2.append(p2.float().cpu())
                all_p1.append(p1.float().cpu())
                all_y.append(y)
                all_cur.append(xr[:, 3:4].cpu())
                if include_baselines:
                    all_pers.append(xr[:, 3:4].expand(-1, OUT_STEPS, -1, -1).cpu())
                    all_flow.append(classical_optical_flow_nowcast(xr[:, :4]).cpu())
        out = {
            "p2": torch.cat(all_p2, dim=0),
            "p1": torch.cat(all_p1, dim=0),
            "y": torch.cat(all_y, dim=0),
            "cur": torch.cat(all_cur, dim=0),
        }
        if include_baselines:
            out["pers"] = torch.cat(all_pers, dim=0)
            out["flow"] = torch.cat(all_flow, dim=0)
        return out

    v0 = eval_split(va_ld)
    m0 = compute_csi_and_mae(v0["p2"], v0["y"])
    ci0 = compute_ci_metrics(v0["p2"], v0["y"], v0["cur"])
    best_va_score = float(0.35 * m0["csi_20"].mean() + 0.40 * m0["csi_35"].mean() + 0.25 * m0["csi_45"].mean())
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        f"  Epoch  0/{epochs} (v1 exact) | val CSI@20={m0['csi_20'].mean():.4f} | "
        f"CSI@35={m0['csi_35'].mean():.4f} | CSI@45={m0['csi_45'].mean():.4f} | "
        f"CI@35={ci0['ci_recall_35']:.4f} | wetMAE={m0['wet_mae_dbz'].mean():.3f}",
        flush=True,
    )

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        model.v1.eval()  # Keep v1 GroupNorm/backbone strictly deterministic
        loss_sum, nb = 0.0, 0
        for xr, xg, gm, y in tr_ld:
            xr = xr.to(device, non_blocking=True)
            xg = xg.to(device, non_blocking=True)
            gm = gm.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p2, vel, _, delta = model(xr, xg, gm)
                # Standard severe nowcast loss + tiny L2 anchor on delta so GOES only moves pixels with real signal!
                loss = nowcast_loss(p2, y, vel) + 0.05 * (delta ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.5)
            opt.step()
            loss_sum += float(loss.item())
            nb += 1
        sched.step()

        ve = eval_split(va_ld)
        vm = compute_csi_and_mae(ve["p2"], ve["y"])
        vci = compute_ci_metrics(ve["p2"], ve["y"], ve["cur"])
        score = float(0.35 * vm["csi_20"].mean() + 0.40 * vm["csi_35"].mean() + 0.25 * vm["csi_45"].mean())
        star = ""
        if score > best_va_score:
            best_va_score = score
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = " *BEST*"
        print(
            f"  Epoch {ep:2d}/{epochs} | loss={loss_sum/nb:.4f} | "
            f"val CSI@20={vm['csi_20'].mean():.4f} | CSI@35={vm['csi_35'].mean():.4f} | "
            f"CSI@45={vm['csi_45'].mean():.4f} | CI@35={vci['ci_recall_35']:.4f} | "
            f"wetMAE={vm['wet_mae_dbz'].mean():.3f} ({time.time()-t0:.1f}s){star}",
            flush=True,
        )

    model.load_state_dict(best_sd)
    model.to(device)

    # === STRICT UNSEEN-OUTBREAK HEAD-TO-HEAD BENCHMARK (6 Unseen 2025-2026 AR Outbreaks!) ===
    te = eval_split(te_ld, include_baselines=True)
    m_v2 = compute_csi_and_mae(te["p2"], te["y"])
    m_v1 = compute_csi_and_mae(te["p1"], te["y"])
    m_fl = compute_csi_and_mae(te["flow"], te["y"])
    m_pe = compute_csi_and_mae(te["pers"], te["y"])

    ci_v2 = compute_ci_metrics(te["p2"], te["y"], te["cur"])
    ci_v1 = compute_ci_metrics(te["p1"], te["y"], te["cur"])
    ci_fl = compute_ci_metrics(te["flow"], te["y"], te["cur"])

    print("\n" + "=" * 80, flush=True)
    print(f"  UNSEEN ARKANSAS OUTBREAK BENCHMARK (6 Outbreaks, {len(te_ds)} 3-hr sequences)", flush=True)
    print("=" * 80, flush=True)
    for label, key in [
        ("CSI >= 20 dBZ (Rain)  ", "csi_20"),
        ("CSI >= 35 dBZ (Storm) ", "csi_35"),
        ("CSI >= 45 dBZ (Severe)", "csi_45"),
        ("Wet MAE (dBZ, lower!) ", "wet_mae_dbz"),
    ]:
        print(
            f"  {label} | OptFlow={m_fl[key].mean():.4f} | v1(MRMS)={m_v1[key].mean():.4f} | "
            f"v2(MRMS+GOES)={m_v2[key].mean():.4f}",
            flush=True,
        )
    print(
        f"  CI Recall >= 35 dBZ   | OptFlow={ci_fl['ci_recall_35']:.4f} | "
        f"v1(MRMS)={ci_v1['ci_recall_35']:.4f} | v2(MRMS+GOES)={ci_v2['ci_recall_35']:.4f}",
        flush=True,
    )
    print(
        f"  CI CSI >= 35 dBZ      | OptFlow={ci_fl['ci_csi_35']:.4f} | "
        f"v1(MRMS)={ci_v1['ci_csi_35']:.4f} | v2(MRMS+GOES)={ci_v2['ci_csi_35']:.4f}",
        flush=True,
    )

    comp_v1 = float(0.35 * m_v1["csi_20"].mean() + 0.40 * m_v1["csi_35"].mean() + 0.25 * m_v1["csi_45"].mean())
    comp_v2 = float(0.35 * m_v2["csi_20"].mean() + 0.40 * m_v2["csi_35"].mean() + 0.25 * m_v2["csi_45"].mean())
    promoted = bool(
        (comp_v2 > comp_v1 or (comp_v2 >= comp_v1 - 0.001 and m_v2["wet_mae_dbz"].mean() < m_v1["wet_mae_dbz"].mean() and ci_v2["ci_csi_35"] > ci_v1["ci_csi_35"]))
        and m_v2["csi_20"].mean() > m_fl["csi_20"].mean()
        and m_v2["csi_35"].mean() > m_fl["csi_35"].mean()
        and m_v2["wet_mae_dbz"].mean() < m_fl["wet_mae_dbz"].mean()
    )
    print(f"\n  Composite CSI: v1={comp_v1:.4f} -> v2={comp_v2:.4f} | PROMOTED={promoted}", flush=True)

    MODEL_V2.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite the production v2 checkpoint if the candidate failed promotion gates
    save_target = MODEL_V2 if promoted else MODEL_V2.with_suffix(".candidate.pt")
    tmp_ckpt = save_target.with_suffix(save_target.suffix + ".tmp")
    torch.save(
        {
            "version": 2,
            "arch": "multi_sensor_residual_v2",
            "goes_c": 24,
            "goes_fused": True,
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "state_dict": best_sd,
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
    print(f"Saved v2 checkpoint -> {save_target} ({save_target.stat().st_size/1e6:.2f} MB)", flush=True)

    if promoted:
        metrics_doc = {
            "version": 2,
            "arch": "multi_sensor_residual_v2",
            "goes_fused": True,
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "enabled": True,
            "train_days": len(TRAIN_DAYS),
            "val_days": len(VAL_DAYS),
            "test_days": TEST_DAYS,
            "train_sequences": len(tr_ds),
            "val_sequences": len(va_ds),
            "test_sequences": len(te_ds),
            "params": int(n_total),
            "goes_fusion_params": int(n_train),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "persist": {k: round(float(v.mean()), 4) for k, v in m_pe.items()},
            "optical_flow": {k: round(float(v.mean()), 4) for k, v in m_fl.items()},
            "heeler_ai_v1": {
                **{k: round(float(v.mean()), 4) for k, v in m_v1.items()},
                "ci_recall_35": round(float(ci_v1["ci_recall_35"]), 4),
                "ci_csi_35": round(float(ci_v1["ci_csi_35"]), 4),
            },
            "heeler_ai": {
                **{k: round(float(v.mean()), 4) for k, v in m_v2.items()},
                "ci_recall_35": round(float(ci_v2["ci_recall_35"]), 4),
                "ci_csi_35": round(float(ci_v2["ci_csi_35"]), 4),
            },
            "lead_csi_20": [round(float(x), 4) for x in m_v2["csi_20"]],
            "lead_csi_35": [round(float(x), 4) for x in m_v2["csi_35"]],
            "lead_csi_45": [round(float(x), 4) for x in m_v2["csi_45"]],
        }
        METRICS_OUT.write_text(json.dumps(metrics_doc, indent=2))
        print(f"Promoted & saved v2 metrics -> {METRICS_OUT}", flush=True)
    else:
        print("ZERO-PLACEBO GATE: v2 did not beat v1 on unseen holdout — keeping v1 metrics untouched.", flush=True)


if __name__ == "__main__":
    main()
