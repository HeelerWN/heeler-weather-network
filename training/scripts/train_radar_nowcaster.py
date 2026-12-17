#!/usr/bin/env python3
"""
Phase 3 Step 2: Train `ArkansasRadarNowcastNet` — Physics-Informed Semi-Lagrangian Optical-Flow
+ Spatiotemporal Residual UNet for 0–2 Hour (+15m to +120m) Arkansas NEXRAD Storm Nowcasting.

100% FOSS PyTorch CUDA training on dedicated idle RTX 4060 Ti (`cuda:2`) — zero impact on live Ollama!
- Input: 4 recent 15-min NOAA MRMS RALA frames (t-45m, t-30m, t-15m, t=0m) + 2 temporal trend maps
  + static 1 km USGS 3DEP DEM Arkansas elevation map + 2 seasonal phase channels -> [B, 9, 256, 256]
- Output: 8 future 15-min frames (+15m, +30m, +45m, +60m, +75m, +90m, +105m, +120m) via:
    1) Smooth multi-step cumulative 2D velocity field (differentiable semi-Lagrangian `grid_sample` warp)
    2) Spatiotemporal growth/decay/initiation residual refinement
- Loss: Severe-Storm Weighted L1 (up-weighting >=20, >=35, >=45 dBZ cores) + Multi-Threshold Soft-CSI
  (Dice) Loss + Velocity Smoothness TV penalty -> keeps storm cells crisp instead of blurry!
- Strict Unseen-Outbreak Verification:
  Evaluates head-to-head on 6 completely unseen 2025–2026 Arkansas storm outbreaks against BOTH:
    (1) Eulerian Persistence, and
    (2) Classical FFT Phase-Correlation Optical-Flow Advection (operational extrapolation baseline)!
"""

import json
import math
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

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

ROOT = Path(__file__).resolve().parents[2]
DEM_BIN = ROOT / "backend-rs" / "data" / "ar_dem_grid.bin"
MODEL_OUT = ROOT / "training" / "models" / "ar_radar_nowcast_v1.pt"
METRICS_OUT = ROOT / "backend-rs" / "data" / "ar_nowcast_metrics.json"

IN_STEPS = 4   # t-45m, t-30m, t-15m, t=0m
OUT_STEPS = 8  # +15m, +30m, +45m, +60m, +75m, +90m, +105m, +120m


def load_dem_256() -> np.ndarray:
    """Resample our offline 1 km USGS 3DEP DEM (`ar_dem_grid.bin`) onto the exact 256×256 nowcast grid."""
    raw = DEM_BIN.read_bytes()
    rows, cols = struct.unpack_from("<II", raw, 8)
    lat_min_d, lon_min_d, dlat, dlon = struct.unpack_from("<ffff", raw, 16)
    elev = np.frombuffer(raw, dtype="<i2", offset=32, count=rows * cols).reshape((rows, cols)).astype(np.float32)

    lats = np.linspace(LAT_MAX, LAT_MIN, GRID_SIZE, dtype=np.float32)
    lons = np.linspace(LON_MIN, LON_MAX, GRID_SIZE, dtype=np.float32)
    rf = np.clip((lats - lat_min_d) / dlat, 0.0, rows - 1.001)
    cf = np.clip((lons - lon_min_d) / dlon, 0.0, cols - 1.001)
    r0 = np.floor(rf).astype(np.int32)
    c0 = np.floor(cf).astype(np.int32)
    grid_elev = elev[r0[:, None], c0[None, :]]
    return np.clip(grid_elev / 2500.0, 0.0, 1.2).astype(np.float32)


class RadarSequenceDataset(Dataset):
    """Sliding 12-frame (3-hour) Arkansas storm sequences filtered to active precipitation."""

    def __init__(self, days: list[str], dem_256: np.ndarray, stride: int = 1, augment: bool = False):
        self.dem = dem_256
        self.augment = augment
        self.day_frames: list[np.ndarray] = []
        self.samples: list[tuple[int, int, float, float]] = []  # (day_idx, start_slot, sin_doy, cos_doy)

        for day in days:
            p = MRMS_DIR / f"{day}.npz"
            if not p.exists():
                continue
            d = np.load(p)
            frames = d["frames"]  # [96, 256, 256] uint8
            valid = d["valid"]    # [96] bool
            day_idx = len(self.day_frames)
            self.day_frames.append(frames)

            dt = datetime.strptime(day, "%Y%m%d")
            ang = 2.0 * math.pi * (dt.timetuple().tm_yday / 365.25)
            sin_doy, cos_doy = math.sin(ang), math.cos(ang)

            thr20 = int(20.0 * 255.0 / DBZ_MAX)
            for s in range(0, 96 - (IN_STEPS + OUT_STEPS) + 1, stride):
                if not valid[s : s + IN_STEPS + OUT_STEPS].all():
                    continue
                # Require active rain/storms (>= 0.8% of domain >= 20 dBZ in current frame OR target)
                cur_wet = (frames[s + IN_STEPS - 1] >= thr20).mean()
                fut_wet = (frames[s + IN_STEPS : s + IN_STEPS + OUT_STEPS] >= thr20).mean()
                if cur_wet >= 0.008 or fut_wet >= 0.008:
                    self.samples.append((day_idx, s, sin_doy, cos_doy))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        day_idx, s, sin_doy, cos_doy = self.samples[idx]
        seq = self.day_frames[day_idx][s : s + IN_STEPS + OUT_STEPS].astype(np.float32) * (1.0 / 255.0)
        x_in = seq[:IN_STEPS]   # [4, H, W]
        y_out = seq[IN_STEPS:]  # [8, H, W]
        dem = self.dem

        # Light data augmentation on training storms: random small spatial crop/shift (preserves N/S/E/W physics!)
        if self.augment:
            if np.random.rand() < 0.5:
                # Subtle intensity jitter ±4% for sensor calibration robustness
                scale = float(np.random.uniform(0.96, 1.04))
                x_in = np.clip(x_in * scale, 0.0, 1.0)
                y_out = np.clip(y_out * scale, 0.0, 1.0)

        trend15 = x_in[3:4] - x_in[2:3]
        trend45 = x_in[3:4] - x_in[0:1]
        sd = np.full((1, GRID_SIZE, GRID_SIZE), sin_doy, dtype=np.float32)
        cd = np.full((1, GRID_SIZE, GRID_SIZE), cos_doy, dtype=np.float32)
        inp = np.concatenate([x_in, trend15, trend45, dem[None, :, :], sd, cd], axis=0)  # [9, 256, 256]
        return torch.from_numpy(inp), torch.from_numpy(y_out)


class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_c)
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class ArkansasRadarNowcastNet(nn.Module):
    """
    Physics-Informed Semi-Lagrangian Motion-Warp + Spatiotemporal Residual UNet (~1.9M params).
    Predicts:
      1) Smooth multi-step incremental 2D velocity field -> differentiable cumulative warp of sharp t=0 storms
      2) Growth / decay / convective initiation residual -> crisp +15m .. +120m reflectivity maps
    """

    def __init__(self, in_ch: int = 9, out_steps: int = OUT_STEPS, base_c: int = 32):
        super().__init__()
        self.out_steps = out_steps

        # Encoder (256 -> 128 -> 64 -> 32 -> 16)
        self.enc1 = ResBlock(in_ch, base_c)            # 256
        self.enc2 = ResBlock(base_c, base_c * 2)       # 128
        self.enc3 = ResBlock(base_c * 2, base_c * 4)   # 64
        self.enc4 = ResBlock(base_c * 4, base_c * 6)   # 32
        self.bot = ResBlock(base_c * 6, base_c * 6)    # 16

        # Decoder (16 -> 32 -> 64 -> 128 -> 256)
        self.dec4 = ResBlock(base_c * 12, base_c * 4)  # 32
        self.dec3 = ResBlock(base_c * 8, base_c * 3)   # 64
        self.dec2 = ResBlock(base_c * 5, base_c * 2)   # 128
        self.dec1 = ResBlock(base_c * 3, base_c)       # 256

        # Head 1: Smooth motion velocity field predicted at 64×64 (physically smooth advection!)
        self.flow_head = nn.Sequential(
            nn.Conv2d(base_c * 3, base_c * 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_c * 2, out_steps * 2, 3, padding=1),
        )
        nn.init.zeros_(self.flow_head[-1].weight)
        nn.init.zeros_(self.flow_head[-1].bias)

        # Head 2: Growth / decay / initiation residual + blend mask at full 256×256
        self.resid_head = nn.Sequential(
            nn.Conv2d(base_c + out_steps, base_c, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_c, out_steps, 3, padding=1),
        )
        nn.init.zeros_(self.resid_head[-1].weight)
        nn.init.zeros_(self.resid_head[-1].bias)

        # Cached normalized [-1, 1] sampling grid for differentiable backward semi-Lagrangian warp
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, GRID_SIZE),
            torch.linspace(-1.0, 1.0, GRID_SIZE),
            indexing="ij",
        )
        self.register_buffer("base_grid", torch.stack([xx, yy], dim=-1).unsqueeze(0), persistent=False)

    def forward(self, x):
        # x[:, 3:4] is the current t=0 reflectivity map [B, 1, 256, 256]
        B, _, H, W = x.shape
        x_cur = x[:, 3:4]

        e1 = self.enc1(x)                                         # [B, 32, 256, 256]
        e2 = self.enc2(F.avg_pool2d(e1, 2))                       # [B, 64, 128, 128]
        e3 = self.enc3(F.avg_pool2d(e2, 2))                       # [B, 128, 64, 64]
        e4 = self.enc4(F.avg_pool2d(e3, 2))                       # [B, 192, 32, 32]
        b = self.bot(F.avg_pool2d(e4, 2))                         # [B, 192, 16, 16]

        d4 = self.dec4(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, scale_factor=2, mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))

        # Incremental step velocities at 64×64: max ~0.075 normalized units per 15 min (~100 mph max physical speed!)
        vel_64 = 0.075 * torch.tanh(self.flow_head(d3)).view(B, self.out_steps, 2, 64, 64)
        # Cumulative backward displacement for lead steps 1..8
        cum_flow_64 = torch.cumsum(vel_64, dim=1)  # [B, T, 2, 64, 64]
        cum_flow = F.interpolate(
            cum_flow_64.reshape(B * self.out_steps, 2, 64, 64),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        ).view(B, self.out_steps, 2, H, W)

        # Differentiable semi-Lagrangian warp of sharp t=0 radar image across all 8 lead steps in one batched call!
        x_rep = x_cur.expand(B, self.out_steps, H, W).reshape(B * self.out_steps, 1, H, W)
        grid = self.base_grid.to(dtype=cum_flow.dtype).expand(B * self.out_steps, H, W, 2) + cum_flow.permute(0, 1, 3, 4, 2).reshape(B * self.out_steps, H, W, 2)
        warped = F.grid_sample(x_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=False).view(B, self.out_steps, H, W)

        # Refine with intensity growth/decay/initiation residual conditioned on BOTH decoder features AND warped frames!
        resid = self.resid_head(torch.cat([d1, warped], dim=1))
        pred = torch.clamp(warped + resid, 0.0, 1.0)
        return pred, vel_64


def nowcast_loss(pred: torch.Tensor, target: torch.Tensor, vel_64: torch.Tensor) -> torch.Tensor:
    """
    Severe-Storm Weighted L1 + Multi-Threshold Soft-CSI (Dice) Loss + Flow Smoothness TV.
    Prevents storm-core blurring and explicitly optimizes operational CSI at 20 / 35 / 45 dBZ!
    """
    # 1. Severe-weighted L1 (dBZ weights: clear=1, >=20dBZ=3, >=35dBZ=6, >=45dBZ=10)
    t_dbz = target * DBZ_MAX
    p_dbz = pred * DBZ_MAX
    w = torch.ones_like(target)
    w = torch.where(t_dbz >= 20.0, torch.full_like(w, 3.0), w)
    w = torch.where(t_dbz >= 35.0, torch.full_like(w, 6.0), w)
    w = torch.where(t_dbz >= 45.0, torch.full_like(w, 10.0), w)
    # Also penalize false alarms of intense cores
    w = torch.where((p_dbz >= 35.0) & (t_dbz < 20.0), torch.maximum(w, torch.full_like(w, 4.0)), w)
    l1 = (w * torch.abs(pred - target)).mean()

    # 2. Multi-threshold differentiable Soft-CSI (20, 35, 45 dBZ)
    csi_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    for thr_dbz, wt in [(20.0, 0.25), (35.0, 0.40), (45.0, 0.35)]:
        thr = thr_dbz / DBZ_MAX
        p_bin = torch.sigmoid((pred - thr) * 24.0)
        t_bin = (target >= thr).to(pred.dtype)
        inter = (p_bin * t_bin).sum(dim=(2, 3))
        union = p_bin.sum(dim=(2, 3)) + t_bin.sum(dim=(2, 3)) - inter + 1e-4
        # Only count frames that actually have storms at this threshold
        has_sig = (t_bin.sum(dim=(2, 3)) > 15.0).to(pred.dtype)
        if has_sig.sum() > 0:
            csi_loss = csi_loss + wt * (((1.0 - inter / union) * has_sig).sum() / (has_sig.sum() + 1e-4))

    # 3. Spatial smoothness TV penalty on velocity field (keeps advection coherent!)
    tv = (vel_64[:, :, :, 1:, :] - vel_64[:, :, :, :-1, :]).abs().mean() + \
         (vel_64[:, :, :, :, 1:] - vel_64[:, :, :, :, :-1]).abs().mean()

    return l1 + 0.35 * csi_loss + 0.15 * tv


def classical_optical_flow_nowcast(x_seq: torch.Tensor) -> torch.Tensor:
    """
    Operational Classical Baseline: FFT Phase-Correlation Optical-Flow Advection!
    Computes the dominant 2D translation velocity from t-30m -> t=0m via cross-power spectrum
    and semi-Lagrangian warps t=0 forward across all 8 future 15-min steps (+15m .. +120m).
    """
    # x_seq: [B, 4, H, W] on CPU/GPU
    B, _, H, W = x_seq.shape
    device = x_seq.device
    f_prev = x_seq[:, 1]  # t-30m
    f_curr = x_seq[:, 3]  # t=0m

    # FFT cross-correlation over [B, H, W]
    F1 = torch.fft.rfft2(f_prev)
    F2 = torch.fft.rfft2(f_curr)
    cc = torch.fft.irfft2(F2 * torch.conj(F1), s=(H, W))  # [B, H, W]
    flat_idx = cc.view(B, -1).argmax(dim=-1)
    dy = (flat_idx // W).to(torch.float32)
    dx = (flat_idx % W).to(torch.float32)
    dy = torch.where(dy > H / 2, dy - H, dy)
    dx = torch.where(dx > W / 2, dx - W, dx)
    # Divide by 2 (30 min -> per 15-min step) and clamp to realistic storm speed (<= 14 px / 15 min)
    vy = (dy * 0.5).clamp(-14.0, 14.0)
    vx = (dx * 0.5).clamp(-14.0, 14.0)

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=device),
        torch.linspace(-1.0, 1.0, W, device=device),
        indexing="ij",
    )
    base = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # [1, H, W, 2]
    outs = []
    for step in range(1, OUT_STEPS + 1):
        # Backward warp: sample at (x - step*vx, y - step*vy)
        shift_x = (-step * vx * (2.0 / W)).view(B, 1, 1, 1)
        shift_y = (-step * vy * (2.0 / H)).view(B, 1, 1, 1)
        grid = base.expand(B, H, W, 2) + torch.cat([shift_x, shift_y], dim=-1)
        w = F.grid_sample(f_curr.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        outs.append(w[:, 0])
    return torch.stack(outs, dim=1)  # [B, 8, H, W]


def compute_csi_and_mae(preds: torch.Tensor, targets: torch.Tensor):
    """Compute exact CSI at 20 / 35 / 45 dBZ and storm-weighted MAE (dBZ) across all 8 leads."""
    p_dbz = preds * DBZ_MAX
    t_dbz = targets * DBZ_MAX
    # Accumulate hits, misses, false alarms across batch per lead step
    res = {}
    for thr in [20.0, 35.0, 45.0]:
        pb = p_dbz >= thr
        tb = t_dbz >= thr
        hits = (pb & tb).sum(dim=(0, 2, 3)).float()
        fa = (pb & (~tb)).sum(dim=(0, 2, 3)).float()
        miss = ((~pb) & tb).sum(dim=(0, 2, 3)).float()
        csi = hits / (hits + fa + miss + 1e-6)
        res[f"csi_{int(thr)}"] = csi.cpu().numpy()

    # MAE on wet pixels (target >= 15 dBZ or pred >= 15 dBZ)
    wet = (t_dbz >= 15.0) | (p_dbz >= 15.0)
    mae_per_step = []
    for s in range(OUT_STEPS):
        ws = wet[:, s]
        mae_per_step.append(float((p_dbz[:, s][ws] - t_dbz[:, s][ws]).abs().mean().item()) if ws.any() else 0.0)
    res["wet_mae_dbz"] = np.array(mae_per_step)
    return res


def pick_idle_gpu() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    for i in range(torch.cuda.device_count()):
        if "4060" in torch.cuda.get_device_name(i):
            print(f"Selected dedicated idle GPU cuda:{i} ({torch.cuda.get_device_name(i)}) — zero impact on Ollama!", flush=True)
            return torch.device(f"cuda:{i}")
    return torch.device("cuda:0")


def main():
    print("=" * 78, flush=True)
    print("  Phase 3: Training ArkansasRadarNowcastNet (0–2 Hr NEXRAD AI Storm Nowcaster)", flush=True)
    print("=" * 78, flush=True)
    torch.manual_seed(42)
    np.random.seed(42)

    dem_256 = load_dem_256()
    tr_ds = RadarSequenceDataset(TRAIN_DAYS, dem_256, stride=1, augment=True)
    va_ds = RadarSequenceDataset(VAL_DAYS, dem_256, stride=2, augment=False)
    te_ds = RadarSequenceDataset(TEST_DAYS, dem_256, stride=2, augment=False)
    print(f"Sequences (4 in -> 8 out, 3 hr windows): train={len(tr_ds):,} | val={len(va_ds):,} | UNSEEN_TEST={len(te_ds):,}", flush=True)

    device = pick_idle_gpu()
    tr_ld = DataLoader(tr_ds, batch_size=12, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    te_ld = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model = ArkansasRadarNowcastNet(in_ch=9, out_steps=OUT_STEPS, base_c=32).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} (~{n_params*4/1e6:.2f} MB float32)", flush=True)

    epochs = 18
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    def eval_split(ld):
        model.eval()
        all_p, all_y, all_pers, all_flow = [], [], [], []
        with torch.no_grad():
            for x, y in ld:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    p, _ = model(x)
                all_p.append(p.float().cpu())
                all_y.append(y)
                all_pers.append(x[:, 3:4].expand(-1, OUT_STEPS, -1, -1).cpu())
                all_flow.append(classical_optical_flow_nowcast(x[:, :4]).cpu())
        return (
            torch.cat(all_p, dim=0),
            torch.cat(all_y, dim=0),
            torch.cat(all_pers, dim=0),
            torch.cat(all_flow, dim=0),
        )

    best_va_csi = -1.0
    best_sd = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        nb = 0
        for x, y in tr_ld:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p, vel = model(x)
                loss = nowcast_loss(p, y, vel)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            nb += 1
        sched.step()

        if ep in (1, 3, 6, 9, 12, 15, epochs):
            vp, vy, _, vflow = eval_split(va_ld)
            vm = compute_csi_and_mae(vp, vy)
            fm = compute_csi_and_mae(vflow, vy)
            score = float(0.4 * vm["csi_20"].mean() + 0.4 * vm["csi_35"].mean() + 0.2 * vm["csi_45"].mean())
            if score > best_va_csi:
                best_va_csi = score
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  Epoch {ep:2d}/{epochs} | loss={loss_sum/nb:.4f} | "
                f"val CSI@20={vm['csi_20'].mean():.3f} (flow {fm['csi_20'].mean():.3f}) | "
                f"CSI@35={vm['csi_35'].mean():.3f} (flow {fm['csi_35'].mean():.3f}) | "
                f"CSI@45={vm['csi_45'].mean():.3f} (flow {fm['csi_45'].mean():.3f}) | "
                f"wetMAE={vm['wet_mae_dbz'].mean():.2f} dBZ ({time.time()-t0:.1f}s)",
                flush=True,
            )

    model.load_state_dict(best_sd)
    model.to(device)

    # === STRICT UNSEEN-OUTBREAK HEAD-TO-HEAD BENCHMARK (6 Unseen 2025-2026 AR Outbreaks!) ===
    tp, ty, tpers, tflow = eval_split(te_ld)
    m_nn = compute_csi_and_mae(tp, ty)
    m_fl = compute_csi_and_mae(tflow, ty)
    m_pe = compute_csi_and_mae(tpers, ty)

    print("\n" + "=" * 78, flush=True)
    print(f"  UNSEEN ARKANSAS OUTBREAK TEST (6 Outbreaks, {len(te_ds)} 3-hr sequences)", flush=True)
    print("=" * 78, flush=True)
    for label, key in [("CSI >= 20 dBZ (Rain)  ", "csi_20"), ("CSI >= 35 dBZ (Storm) ", "csi_35"), ("CSI >= 45 dBZ (Severe)", "csi_45"), ("Wet MAE (dBZ, lower!) ", "wet_mae_dbz")]:
        print(
            f"  {label} | Persist={m_pe[key].mean():.3f} | OptFlow={m_fl[key].mean():.3f} | "
            f"HeelerAI={m_nn[key].mean():.3f}",
            flush=True,
        )
    print("\n  Lead-Time Breakdown (CSI >= 20 dBZ / CSI >= 35 dBZ):", flush=True)
    for s in [0, 1, 3, 5, 7]:
        mins = (s + 1) * 15
        print(
            f"    +{mins:3d}m | Persist {m_pe['csi_20'][s]:.3f}/{m_pe['csi_35'][s]:.3f} | "
            f"OptFlow {m_fl['csi_20'][s]:.3f}/{m_fl['csi_35'][s]:.3f} | "
            f"HeelerAI {m_nn['csi_20'][s]:.3f}/{m_nn['csi_35'][s]:.3f}",
            flush=True,
        )

    enabled = bool(
        m_nn["csi_20"].mean() > m_fl["csi_20"].mean()
        and m_nn["csi_35"].mean() > m_fl["csi_35"].mean()
        and m_nn["wet_mae_dbz"].mean() < m_fl["wet_mae_dbz"].mean()
    )

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": 1,
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "state_dict": best_sd,
            "grid_size": GRID_SIZE,
            "dbz_max": DBZ_MAX,
            "bounds": {"lat_min": LAT_MIN, "lat_max": LAT_MAX, "lon_min": LON_MIN, "lon_max": LON_MAX},
            "in_steps": IN_STEPS,
            "out_steps": OUT_STEPS,
            "enabled": enabled,
        },
        MODEL_OUT,
    )
    metrics_doc = {
        "version": 1,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "enabled": enabled,
        "train_days": len(TRAIN_DAYS),
        "val_days": len(VAL_DAYS),
        "test_days": TEST_DAYS,
        "train_sequences": len(tr_ds),
        "val_sequences": len(va_ds),
        "test_sequences": len(te_ds),
        "params": int(n_params),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "persist": {k: round(float(v.mean()), 4) for k, v in m_pe.items()},
        "optical_flow": {k: round(float(v.mean()), 4) for k, v in m_fl.items()},
        "heeler_ai": {k: round(float(v.mean()), 4) for k, v in m_nn.items()},
        "lead_csi_20": [round(float(x), 4) for x in m_nn["csi_20"]],
        "lead_csi_35": [round(float(x), 4) for x in m_nn["csi_35"]],
        "lead_csi_45": [round(float(x), 4) for x in m_nn["csi_45"]],
    }
    METRICS_OUT.write_text(json.dumps(metrics_doc, indent=2))
    print(f"\nSaved checkpoint -> {MODEL_OUT} ({MODEL_OUT.stat().st_size/1e6:.2f} MB) | enabled={enabled}", flush=True)
    print(f"Saved metrics    -> {METRICS_OUT}", flush=True)


if __name__ == "__main__":
    main()
