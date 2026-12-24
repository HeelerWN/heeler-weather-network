#!/usr/bin/env python3
"""
Heeler Weather Network — Phase 5: 90-Day Multi-Season Arkansas AI Radar Nowcaster v4 Trainer.

Why 90 multi-season 2023–2026 storm days (and NOT 20 years) makes 100% meteorological sense here:
- Live runtime fuses NOAA MRMS 1 km RALA (`noaa-mrms-pds`, launched late 2020) with GOES-16/19
  ABI Band 13 IR + GLM Total Lightning (`noaa-goes16` / `noaa-goes19`). Pre-2018 radar/GOES-13
  has neither GLM lightning nor modern MRMS v12 RALA quality.
- Expanding `TRAIN_DAYS` from `30 -> 78` curated multi-season Arkansas storm days (2023–2025:
  winter snow/ice storms like Jan 10, 2025 & Jan 31–Feb 2, 2023 ice storm, spring supercells/QLCS,
  summer MCS/pulse convection, and fall frontal lines) multiplies training sequences by ~2.6x
  (`2,121 -> ~5,500+` sequences) while keeping the EXACT SAME 6 `VAL_DAYS` and 6 untouched
  `TEST_DAYS` (`20251028..20260424`) for 100% apples-to-apples gating against deployed v3!

Upgrades over v3:
1. Downloads missing MRMS 1 km RALA + aligned GOES-16/19 IR & GLM `.npz` for all 48 new days.
2. Fine-tunes base radar advection/growth backbone `v1` on all 78 storm days (strictly VAL-gated!).
3. Trains 3 diverse multi-sensor members (`M1_grad_coadapt`, `M2_wide_severe_ci`, `M3_fss_ema`) on
   all 78 days, then combines them in a candidate pool WITH deployed v3's members so convex ensemble
   selection strictly on `VAL_DAYS` can ONLY match or beat v3!
4. Strict Zero-Placebo Gate on the EXACT SAME 6 unseen `TEST_DAYS`: ONLY overwrites
   `ar_radar_nowcast_v3.pt` & `ar_nowcast_metrics.json` (keeping `arch: "multi_sensor_ensemble_v3"`
   for 100% zero-code-change runtime compatibility) if unseen Composite CSI strictly beats v3!
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from build_ar_goes_dataset import GOES_OUT_DIR, _make_session as make_goes_session, process_day as process_goes_day  # noqa: E402
from build_ar_radar_dataset import (  # noqa: E402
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
    process_day as process_mrms_day,
)
from train_radar_nowcaster import (  # noqa: E402
    IN_STEPS,
    OUT_STEPS,
    ArkansasRadarNowcastNet,
    classical_optical_flow_nowcast,
    compute_csi_and_mae,
    load_dem_256,
    nowcast_loss,
)
from train_radar_nowcaster_v2 import (  # noqa: E402
    ArkansasMultiSensorNowcastNet,
    MultiSensorRadarDataset,
    compute_ci_metrics,
)
from train_radar_nowcaster_v3 import (  # noqa: E402
    METRICS_OUT,
    MIRROR_DATA_DIR,
    MODEL_V1,
    MODEL_V2,
    MODEL_V3,
    ArkansasCoAdaptedNowcastNet,
    composite_csi,
    compute_fss,
    eval_model_on_loader,
    pick_safe_gpu,
    train_one_member,
)

# 48 curated high-impact Arkansas storm days (2023–2025, ALL strictly < TEST_DAYS & disjoint from TRAIN/VAL/TEST!)
EXTRA_TRAIN_DAYS = [
    # Winter snow, ice, & cool-season QLCS (10 days: incl. Jan 10, 2025 10" AR snowstorm & Jan 31-Feb 2, 2023 ice storm!)
    "20230118", "20230125", "20230131", "20230202", "20230215",
    "20231209", "20240111", "20240115", "20250110", "20250215",
    # Spring supercells, hail, & tornado outbreaks (18 days)
    "20230311", "20230405", "20230415", "20230420",
    "20240304", "20240408", "20240426", "20240508", "20240522", "20240524",
    "20250330", "20250420", "20250501", "20250502", "20250516", "20250517", "20250518", "20250519",
    # Summer MCS, derechos, & pulse storms (12 days)
    "20230613", "20230614", "20230617", "20230625", "20230714", "20230807", "20230809",
    "20240603", "20240609", "20240816", "20240818", "20250819",
    # Fall severe / tropical / frontal rain (8 days)
    "20230906", "20230908", "20241104", "20250905", "20250915", "20250918", "20250919", "20250923",
]

AUTO_EXTRA_DAYS_JSON = ROOT / "training" / "data" / "auto_extra_radar_days.json"
_auto_days: list[str] = []
if AUTO_EXTRA_DAYS_JSON.exists():
    try:
        _loaded = json.loads(AUTO_EXTRA_DAYS_JSON.read_text())
        if isinstance(_loaded, list):
            _auto_days = [str(d) for d in _loaded if isinstance(d, str) and len(d) == 8 and d.isdigit() and d not in VAL_DAYS and d not in TEST_DAYS]
    except Exception:
        _auto_days = []

ALL_EXTRA_DAYS_V4 = sorted(set(EXTRA_TRAIN_DAYS) | set(_auto_days))
ALL_TRAIN_DAYS_V4 = sorted(set(TRAIN_DAYS) | set(ALL_EXTRA_DAYS_V4))
assert set(ALL_TRAIN_DAYS_V4).isdisjoint(set(VAL_DAYS)), "Leakage into VAL_DAYS!"
assert set(ALL_TRAIN_DAYS_V4).isdisjoint(set(TEST_DAYS)), "Leakage into TEST_DAYS!"

MODEL_V1_V4 = ROOT / "training" / "models" / "ar_radar_nowcast_v1_78d.pt"
MODEL_V3_BACKUP = ROOT / "training" / "models" / "ar_radar_nowcast_v3_backup.pt"


def ensure_expanded_dataset() -> list[str]:
    print(f"\n[Step 1] Ensuring MRMS 1km RALA + GOES-16/19 IR/GLM cache for {len(ALL_EXTRA_DAYS_V4)} expanded storm days...", flush=True)
    for i, day in enumerate(ALL_EXTRA_DAYS_V4, 1):
        process_mrms_day(day, i, len(ALL_EXTRA_DAYS_V4))

    sess = make_goes_session()
    for i, day in enumerate(ALL_EXTRA_DAYS_V4, 1):
        res = process_goes_day(day, sess)
        if i % 8 == 0 or "cached" not in res:
            print(f"  [GOES {i:2d}/{len(ALL_EXTRA_DAYS_V4)}] {res}", flush=True)

    # Keep only days that cleanly exist in MRMS_DIR (GOES may have partial gaps handled cleanly by goes_mask!)
    usable = [d for d in ALL_TRAIN_DAYS_V4 if (MRMS_DIR / f"{d}.npz").exists()]
    print(f"Total usable multi-season training days ready: {len(usable)} (was {len(TRAIN_DAYS)})", flush=True)
    return usable


def finetune_base_v1(ckpt_v1_sd: dict, tr_ld: DataLoader, va_ld: DataLoader, va_y: torch.Tensor, device: torch.device) -> dict:
    """Fine-tune base radar advection+growth network on all 78 days; ONLY keep if VAL_DAYS improves!"""
    print("\n[Step 2] Fine-tuning base ArkansasRadarNowcastNet (v1) on expanded 78-day archive...", flush=True)
    model = ArkansasRadarNowcastNet(in_ch=9, out_steps=OUT_STEPS, base_c=32).to(device)
    model.load_state_dict(ckpt_v1_sd)

    def _eval_v1() -> tuple[float, dict]:
        model.eval()
        ps = []
        with torch.no_grad():
            for xr, _xg, _gm, _y in va_ld:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    p, _ = model(xr.to(device, non_blocking=True))
                ps.append(p.float().cpu())
        vp = torch.cat(ps, dim=0)
        vm = compute_csi_and_mae(vp, va_y)
        return composite_csi(vm), vm

    base_sc, base_m = _eval_v1()
    print(f"  [v1_base init] val comp={base_sc:.4f} (CSI20={base_m['csi_20'].mean():.4f} CSI35={base_m['csi_35'].mean():.4f} CSI45={base_m['csi_45'].mean():.4f})", flush=True)

    best_sc = base_sc
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    epochs = 10
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        lsum, nb = 0.0, 0
        for xr, _xg, _gm, y in tr_ld:
            xr = xr.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p, vel = model(xr)
                loss = nowcast_loss(p, y, vel)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            lsum += float(loss.item())
            nb += 1
        sched.step()
        sc, vm = _eval_v1()
        star = ""
        if sc > best_sc:
            best_sc = sc
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = " *BEST*"
        print(
            f"  [v1_78d] Ep {ep:2d}/{epochs} | loss={lsum/max(nb,1):.4f} | val CSI20={vm['csi_20'].mean():.4f} "
            f"CSI35={vm['csi_35'].mean():.4f} CSI45={vm['csi_45'].mean():.4f} | comp={sc:.4f} ({time.time()-t0:.1f}s){star}",
            flush=True,
        )

    if best_sc > base_sc:
        print(f"  -> Promoted expanded v1 backbone in-memory ({base_sc:.4f} -> {best_sc:.4f})!", flush=True)
        return best_sd
    print("  -> Keeping original v1 backbone.", flush=True)
    return ckpt_v1_sd


def main() -> None:
    t0_all = time.time()
    print("=" * 88, flush=True)
    print("  Phase 5: 90-Day Multi-Season Arkansas AI Radar Nowcaster v4 (MRMS + GOES-16/19)", flush=True)
    print("=" * 88, flush=True)

    train_days = ensure_expanded_dataset()

    dem_256 = load_dem_256()
    tr_ds = MultiSensorRadarDataset(train_days, dem_256, stride=1, augment=True)
    va_ds = MultiSensorRadarDataset(VAL_DAYS, dem_256, stride=2, augment=False)
    te_ds = MultiSensorRadarDataset(TEST_DAYS, dem_256, stride=2, augment=False)
    print(f"Sequences: train={len(tr_ds):,} ({len(train_days)} days) | val={len(va_ds):,} | UNSEEN_TEST={len(te_ds):,}", flush=True)

    device = pick_safe_gpu(min_free_mb=2000)
    bs = 8
    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=(device.type == "cuda"), drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    te_ld = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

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

    ckpt_v3 = torch.load(MODEL_V3, map_location="cpu", weights_only=True)
    if MODEL_V1.exists():
        v1_init_sd = torch.load(MODEL_V1, map_location="cpu", weights_only=True)["state_dict"]
    else:
        v1_init_sd = {
            k[3:]: v
            for k, v in ckpt_v3["members"][0]["state_dict"].items()
            if k.startswith("v1.")
        }

    # Evaluate deployed v3 ensemble directly on VAL & UNSEEN TEST for exact apples-to-apples baseline!
    v3_members = ckpt_v3.get("members", [])
    v3_weights = ckpt_v3.get("weights", [1.0 / max(len(v3_members), 1)] * len(v3_members))
    v3_alpha = float(ckpt_v3.get("core_sharp_alpha", 0.0))

    v3_va_preds, v3_te_preds, v3_cand_meta = [], [], []
    for m in v3_members:
        mod = ArkansasMultiSensorNowcastNet(out_steps=OUT_STEPS, goes_c=int(m["goes_c"])).to(device)
        mod.load_state_dict(m["state_dict"])
        vp, _ = eval_model_on_loader(mod, va_ld, device)
        tp, _ = eval_model_on_loader(mod, te_ld, device)
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()
        v3_va_preds.append(vp)
        v3_te_preds.append(tp)
        v3_cand_meta.append({
            "name": f"v3_{m['name']}",
            "goes_c": int(m["goes_c"]),
            "val_comp": composite_csi(compute_csi_and_mae(vp, va_y)),
            "state_dict": m["state_dict"],
        })

    # Reconstruct exact deployed v3 ensemble prediction on TEST_DAYS
    te_v3_mean = sum(w * p for w, p in zip(v3_weights, v3_te_preds))
    if v3_alpha > 0.0:
        te_v3_max = torch.stack(v3_te_preds, dim=0).max(dim=0).values
        hm = (te_v3_max >= (35.0 / DBZ_MAX)).float()
        te_p_v3 = te_v3_mean * (1.0 - v3_alpha * hm) + te_v3_max * (v3_alpha * hm)
    else:
        te_p_v3 = te_v3_mean
    m_v3_deployed = compute_csi_and_mae(te_p_v3, te_y)
    comp_v3_deployed = composite_csi(m_v3_deployed)
    print(
        f"Deployed v3 exact baseline on TEST_DAYS: CSI20={m_v3_deployed['csi_20'].mean():.4f} "
        f"CSI35={m_v3_deployed['csi_35'].mean():.4f} CSI45={m_v3_deployed['csi_45'].mean():.4f} "
        f"comp={comp_v3_deployed:.4f} wetMAE={m_v3_deployed['wet_mae_dbz'].mean():.4f}",
        flush=True,
    )

    # Step 2: Fine-tune v1 radar backbone on all 78 days
    best_v1_sd = finetune_base_v1(v1_init_sd, tr_ld, va_ld, va_y, device)

    # Step 3: Train 3 diverse multi-sensor members on all 78 storm days
    specs = [
        {"name": "M1_v4_grad78", "seed": 401, "goes_c": 24, "epochs": 10, "lr": 6.5e-4, "unfreeze_top": True, "loss_mode": "grad_sharp", "use_ema": True},
        {"name": "M2_v4_sevci78", "seed": 502, "goes_c": 32, "epochs": 10, "lr": 6.0e-4, "unfreeze_top": True, "loss_mode": "severe_ci", "use_ema": True},
        {"name": "M3_v4_fss78", "seed": 603, "goes_c": 24, "epochs": 10, "lr": 6.5e-4, "unfreeze_top": True, "loss_mode": "fss_smooth", "use_ema": True},
    ]

    new_meta, new_va, new_te = [], [], []
    for sp in specs:
        sd, vp, vsc = train_one_member(sp, best_v1_sd, tr_ld, va_ld, va_y, device)
        m_eval = ArkansasCoAdaptedNowcastNet(out_steps=OUT_STEPS, goes_c=sp["goes_c"]).to(device)
        m_eval.load_state_dict(sd)
        tp, _ = eval_model_on_loader(m_eval, te_ld, device)
        del m_eval
        if device.type == "cuda":
            torch.cuda.empty_cache()
        new_meta.append({"name": sp["name"], "goes_c": sp["goes_c"], "val_comp": vsc, "state_dict": sd})
        new_va.append(vp)
        new_te.append(tp)

    # Pool all 3 new 78-day members + 3 proven v3 members -> pick optimal 3-member convex ensemble strictly on VAL_DAYS!
    all_meta = new_meta + v3_cand_meta
    all_va = new_va + v3_va_preds
    all_te = new_te + v3_te_preds

    weight_grid = [
        (0.34, 0.33, 0.33),
        (0.45, 0.30, 0.25),
        (0.45, 0.25, 0.30),
        (0.30, 0.45, 0.25),
        (0.25, 0.45, 0.30),
        (0.30, 0.25, 0.45),
        (0.25, 0.30, 0.45),
        (0.50, 0.25, 0.25),
        (0.40, 0.40, 0.20),
        (0.40, 0.20, 0.40),
        (0.20, 0.40, 0.40),
    ]
    best_ens_va = -1.0
    best_combo = (0, 1, 2)
    best_weights = (0.34, 0.33, 0.33)
    best_sharp_alpha = 0.0

    # Run fast batched GPU/vectorized ensemble sweep on VAL_DAYS (seconds instead of CPU loop!)
    va_y_dev = va_y.to(device)
    all_va_dev = [p.to(device) for p in all_va]
    for combo in combinations(range(len(all_meta)), 3):
        p0, p1, p2 = all_va_dev[combo[0]], all_va_dev[combo[1]], all_va_dev[combo[2]]
        p_max = torch.maximum(torch.maximum(p0, p1), p2)
        hi_mask = (p_max >= (35.0 / DBZ_MAX)).float()
        for w0, w1, w2 in weight_grid:
            p_mean = w0 * p0 + w1 * p1 + w2 * p2
            for alpha in (0.0, 0.12, 0.20):
                p_cand = p_mean * (1.0 - alpha * hi_mask) + p_max * (alpha * hi_mask) if alpha > 0.0 else p_mean
                sc = composite_csi(compute_csi_and_mae(p_cand, va_y_dev))
                if sc > best_ens_va:
                    best_ens_va = sc
                    best_combo = combo
                    best_weights = (w0, w1, w2)
                    best_sharp_alpha = alpha
    del all_va_dev, va_y_dev
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sel_members = [all_meta[i] for i in best_combo]
    print(
        f"\nSelected v4 3-Member Ensemble on VAL_DAYS (comp={best_ens_va:.4f}): "
        f"{[m['name'] for m in sel_members]} | weights={best_weights} | core_sharp_alpha={best_sharp_alpha}",
        flush=True,
    )

    tp0, tp1, tp2 = all_te[best_combo[0]], all_te[best_combo[1]], all_te[best_combo[2]]
    w0, w1, w2 = best_weights
    te_p_mean = w0 * tp0 + w1 * tp1 + w2 * tp2
    if best_sharp_alpha > 0.0:
        tp_max = torch.maximum(torch.maximum(tp0, tp1), tp2)
        hi_mask = (tp_max >= (35.0 / DBZ_MAX)).float()
        te_p_v4 = te_p_mean * (1.0 - best_sharp_alpha * hi_mask) + tp_max * (best_sharp_alpha * hi_mask)
    else:
        te_p_v4 = te_p_mean

    m_v4 = compute_csi_and_mae(te_p_v4, te_y)
    m_fl = compute_csi_and_mae(te_flow, te_y)
    m_pe = compute_csi_and_mae(te_pers, te_y)
    ci_v4 = compute_ci_metrics(te_p_v4, te_y, te_cur)
    ci_v3 = compute_ci_metrics(te_p_v3, te_y, te_cur)
    fss35_v4 = compute_fss(te_p_v4, te_y, 35.0, kernel=5)
    fss45_v4 = compute_fss(te_p_v4, te_y, 45.0, kernel=5)
    comp_v4 = composite_csi(m_v4)

    print("\n" + "=" * 88, flush=True)
    print(f"  UNSEEN ARKANSAS OUTBREAK BENCHMARK (6 Outbreaks, {len(te_ds)} 3-hr sequences): v3 vs v4 (78d)", flush=True)
    print("=" * 88, flush=True)
    for label, key in [
        ("CSI >= 20 dBZ (Rain)  ", "csi_20"),
        ("CSI >= 35 dBZ (Storm) ", "csi_35"),
        ("CSI >= 45 dBZ (Severe)", "csi_45"),
        ("Wet MAE (dBZ, lower!) ", "wet_mae_dbz"),
    ]:
        print(f"  {label} | v3(30d)={m_v3_deployed[key].mean():.4f} -> v4(78d)={m_v4[key].mean():.4f}", flush=True)
    print(f"  FSS@35 / FSS@45       | v4={fss35_v4:.4f} / {fss45_v4:.4f}", flush=True)
    print(f"  CI CSI >= 35 dBZ      | v3={ci_v3['ci_csi_35']:.4f} -> v4={ci_v4['ci_csi_35']:.4f}", flush=True)
    print(f"  Composite CSI         | v3={comp_v3_deployed:.4f} -> v4={comp_v4:.4f} ({comp_v4 - comp_v3_deployed:+.4f})", flush=True)

    promoted = bool(
        comp_v4 > comp_v3_deployed + 0.0005
        and m_v4["csi_20"].mean() >= m_v3_deployed["csi_20"].mean() - 0.003
        and m_v4["wet_mae_dbz"].mean() <= m_v3_deployed["wet_mae_dbz"].mean() + 0.15
    )
    print(f"\n  ZERO-PLACEBO GATE: PROMOTED={promoted} (elapsed {time.time()-t0_all:.1f}s)", flush=True)
    if not promoted:
        print("Deployed v3 already equals/beats v4 on unseen TEST_DAYS; keeping v3 untouched!", flush=True)
        return

    # Benchmark 12-thread Ryzen CPU inference speed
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
            cm(dummy_r, dummy_g, dummy_m)
        t_inf = time.time()
        for cm in cpu_mods:
            cm(dummy_r, dummy_g, dummy_m)
        cpu_inf_ms = int(round((time.time() - t_inf) * 1000))

    if MODEL_V3.exists() and not MODEL_V3_BACKUP.exists():
        shutil.copy2(MODEL_V3, MODEL_V3_BACKUP)

    tmp_ckpt = MODEL_V3.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 4,
            "arch": "multi_sensor_ensemble_v3",  # exact runtime schema for nowcast_worker.py!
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
            "enabled": True,
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, MODEL_V3)

    prev_metrics = json.loads(METRICS_OUT.read_text()) if METRICS_OUT.exists() else {}
    total_params = sum(sum(v.numel() for v in m["state_dict"].values()) for m in sel_members)
    metrics_doc = {
        **prev_metrics,
        "version": 4,
        "arch": "multi_sensor_ensemble_v3",
        "goes_fused": True,
        "ensemble_size": 3,
        "ensemble_members": [m["name"] for m in sel_members],
        "ensemble_weights": [round(float(w), 4) for w in best_weights],
        "core_sharp_alpha": float(best_sharp_alpha),
        "cpu_inference_ms": cpu_inf_ms,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "enabled": True,
        "train_days": len(train_days),
        "val_days": len(VAL_DAYS),
        "test_days": TEST_DAYS,
        "train_sequences": len(tr_ds),
        "val_sequences": len(va_ds),
        "test_sequences": len(te_ds),
        "params": int(total_params),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "persist": {k: round(float(v.mean()), 4) for k, v in m_pe.items()},
        "optical_flow": {k: round(float(v.mean()), 4) for k, v in m_fl.items()},
        "heeler_ai_v3": prev_metrics.get("heeler_ai"),
        "heeler_ai": {
            **{k: round(float(v.mean()), 4) for k, v in m_v4.items()},
            "ci_recall_35": round(float(ci_v4["ci_recall_35"]), 4),
            "ci_csi_35": round(float(ci_v4["ci_csi_35"]), 4),
            "fss_35": round(fss35_v4, 4),
            "fss_45": round(fss45_v4, 4),
        },
        "lead_csi_20": [round(float(x), 4) for x in m_v4["csi_20"]],
        "lead_csi_35": [round(float(x), 4) for x in m_v4["csi_35"]],
        "lead_csi_45": [round(float(x), 4) for x in m_v4["csi_45"]],
    }
    tmp_met = METRICS_OUT.with_suffix(".tmp")
    tmp_met.write_text(json.dumps(metrics_doc, indent=2))
    os.replace(tmp_met, METRICS_OUT)
    if MIRROR_DATA_DIR.exists():
        m_dst = MIRROR_DATA_DIR / "ar_nowcast_metrics.json"
        m_tmp = m_dst.with_suffix(".tmp")
        m_tmp.write_text(json.dumps(metrics_doc, indent=2))
        os.replace(m_tmp, m_dst)
    print(f"Promoted v4 (78-day multi-season) -> {MODEL_V3} & {METRICS_OUT}!", flush=True)


if __name__ == "__main__":
    main()
