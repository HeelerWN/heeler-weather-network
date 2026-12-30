#!/usr/bin/env python3
"""
Heeler Weather Network — Automated Multi-Horizon ML Suite Update Orchestrator.

Runs cleanly under systemd user timers (`heeler-ml-update@.service`) on scientifically matched
intervals without ever disturbing the live website (`heeler-weather.service`) or Ollama GPUs:

  Target           | Cadence     | Calendar Schedule              | Why This Cadence
  -----------------|-------------|--------------------------------|-----------------------------------------
  ml_mos_6m        | Semi-Annual | May 15 & Nov 15 @ 03:00 CT     | Refreshes 4-yr modern 28-st + 20+ yr winter archive
  severe_ml        | Annual      | July 15 @ 02:30 CT             | Adds completed spring/year HRRR v4 + MRMS + SPC
  radar_nowcast    | Annual      | August 15 @ 02:30 CT           | Curates top new AR storm days (MRMS + GOES-19)
  gefs_d48         | Biennial    | Jan 20 (2028, 2030...) @ 02:00 | Reuses 20-yr GEFS v12 reforecast + adds new op yrs
  microclimate     | Biennial    | Oct 15 (2028, 2030...) @ 02:30 | Refreshes 40-station 20+ yr AR_ASOS terrain mesh

Safety Guarantees:
1. Exclusive `fcntl.flock` lock (`$HEELER_DATA_DIR/.ml_auto_update.lock`) — two retrains NEVER collide.
2. Timestamped backup of current deployed artifact to `$HEELER_DATA_DIR/ml_auto_backups/` before running.
3. Strict zero-regression unseen-holdout promotion gate inside every trainer (never deploys worse weights).
4. SHA-256 verification before & after — restarts `heeler-weather.service` ONLY if an artifact actually
   improved and changed!
5. Persists full audit trail to `$HEELER_DATA_DIR/ml_suite_auto_status.json` for local AI Monitor visibility.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
PYTHON_BIN = ROOT / "training" / "venv_missing"
for cand in (ROOT / "training" / ".venv" / "bin" / "python", Path(sys.executable)):
    if cand.exists():
        PYTHON_BIN = cand
        break

RUNTIME_DATA_DIR = Path(os.environ.get("HEELER_DATA_DIR", "/mnt/heeler-data/heeler-weather/data"))
REPO_DATA_DIR = ROOT / "backend-rs" / "data"
TRAINING_DATA_DIR = ROOT / "training" / "data"
TRAINING_MODELS_DIR = ROOT / "training" / "models"
BACKUP_DIR = RUNTIME_DATA_DIR / "ml_auto_backups"
STATUS_JSON = RUNTIME_DATA_DIR / "ml_suite_auto_status.json"
LOCK_FILE = RUNTIME_DATA_DIR / ".ml_auto_update.lock"

TARGET_CONFIG: Dict[str, dict] = {
    "ml_mos_6m": {
        "label": "Hybrid ML-MOS (20-Yr Winter + 28-St Modern)",
        "cadence": "Semi-Annual (May 15 & Nov 15, 03:00 CT)",
        "script": ROOT / "training" / "scripts" / "train_ml_mos_v6.py",
        "artifacts": [REPO_DATA_DIR / "ml_mos_arkansas.json"],
        "mirror_names": ["ml_mos_arkansas.json"],
        "restart_backend": False,
    },
    "severe_ml": {
        "label": "5-Yr+ HRRR-v4 Severe ML (Day 1–3)",
        "cadence": "Annual (July 15, 02:30 CT)",
        "script": ROOT / "training" / "scripts" / "train_severe_ml_v5.py",
        "artifacts": [REPO_DATA_DIR / "severe_ml_arkansas.json"],
        "mirror_names": ["severe_ml_arkansas.json"],
        "restart_backend": False,
    },
    "radar_nowcast": {
        "label": "Multi-Season AI Radar Nowcaster (0–2 Hr)",
        "cadence": "Annual (August 15, 02:30 CT)",
        "script": ROOT / "training" / "scripts" / "expand_radar_nowcast_v4.py",
        "artifacts": [
            TRAINING_MODELS_DIR / "ar_radar_nowcast_v3.pt",
            REPO_DATA_DIR / "ar_nowcast_metrics.json",
        ],
        "mirror_names": ["ar_nowcast_metrics.json"],
        "restart_backend": False,
    },
    "gefs_d48": {
        "label": "26-Yr+ Frozen-Physics GEFS v12 Days 4–8 Severe ML",
        "cadence": "Biennial (Jan 20 every 2 yrs, 02:00 CT)",
        "script": ROOT / "training" / "scripts" / "train_gefs_day48_severe_25yr.py",
        "artifacts": [REPO_DATA_DIR / "gefs_day48_severe_ml.json"],
        "mirror_names": ["gefs_day48_severe_ml.json"],
        "restart_backend": False,
    },
    "microclimate": {
        "label": "21-Yr+ 3D Neural Terrain Kriging Microclimate",
        "cadence": "Biennial (Oct 15 every 2 yrs, 02:30 CT)",
        "script": ROOT / "training" / "scripts" / "train_spatial_microclimate_20yr.py",
        "artifacts": [REPO_DATA_DIR / "ar_microclimate_net.json"],
        "mirror_names": ["ar_microclimate_net.json"],
        "restart_backend": False,
    },
}


def sha256_file(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_status_doc() -> dict:
    if STATUS_JSON.exists():
        try:
            return json.loads(STATUS_JSON.read_text())
        except Exception:
            pass
    return {"targets": {}}


def save_status_doc(doc: dict) -> None:
    STATUS_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    os.replace(tmp, STATUS_JSON)


def backup_artifacts(target: str, paths: List[Path]) -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    for p in paths:
        if p.exists():
            dst = BACKUP_DIR / f"{target}_{p.stem}_{ts}{p.suffix}"
            shutil.copy2(p, dst)


def sync_mirrors(mirror_names: List[str]) -> None:
    """Keep standalone mirror files in $HEELER_DATA_DIR bit-identical to backend-rs/data."""
    if not RUNTIME_DATA_DIR.exists():
        return
    for name in mirror_names:
        src = REPO_DATA_DIR / name
        dst = RUNTIME_DATA_DIR / name
        if not src.exists():
            continue
        if dst.is_symlink():
            continue
        try:
            if dst.exists() and os.path.samefile(src, dst):
                continue
        except OSError:
            pass
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)


def validate_artifacts(paths: List[Path]) -> None:
    """Verify every promoted artifact parses cleanly (valid JSON / PyTorch checkpoint) before restart."""
    for p in paths:
        if not p.exists():
            raise RuntimeError(f"Expected artifact missing: {p}")
        if p.suffix == ".json":
            doc = json.loads(p.read_text())
            if not isinstance(doc, dict) or "version" not in doc:
                raise RuntimeError(f"Malformed JSON artifact: {p}")
        elif p.suffix == ".pt":
            import torch  # noqa: WPS433

            ckpt = torch.load(p, map_location="cpu", weights_only=True)
            if not isinstance(ckpt, dict) or not ckpt.get("members"):
                raise RuntimeError(f"Malformed PyTorch nowcast checkpoint: {p}")


def _pre_refresh_radar_days(dry_run: bool) -> str:
    """
    Curates up to 16 new high-impact Arkansas storm days from the past 12 months (strictly disjoint
    from existing TRAIN/VAL/TEST days) using AWS S3 MRMS 24h MESH archives and saves them to
    `training/data/auto_extra_radar_days.json` so `expand_radar_nowcast_v4.py` trains on them automatically!
    """
    sys.path.insert(0, str(ROOT / "training" / "scripts"))
    from build_ar_radar_dataset import ALL_DAYS, TEST_DAYS, VAL_DAYS  # noqa: E402
    from expand_radar_nowcast_v4 import AUTO_EXTRA_DAYS_JSON, EXTRA_TRAIN_DAYS  # noqa: E402

    existing = set(ALL_DAYS) | set(EXTRA_TRAIN_DAYS) | set(VAL_DAYS) | set(TEST_DAYS)
    prev_auto: List[str] = []
    if AUTO_EXTRA_DAYS_JSON.exists():
        try:
            prev_auto = [str(x) for x in json.loads(AUTO_EXTRA_DAYS_JSON.read_text())]
        except Exception:
            prev_auto = []
    existing |= set(prev_auto)

    # Scan cached MRMS daily parquets for any new high-impact storm days after 2025-10-15 (and != TEST_DAYS)
    sev_cache = TRAINING_DATA_DIR / "severe_ml_cache"
    mrms_pqs = sorted(sev_cache.glob("mrms_ar43_*.parquet"))
    cand_rows = []
    for pq in mrms_pqs:
        try:
            df = pd.read_parquet(pq, columns=["date", "mrms_mesh_mm", "mrms_rot02_e3"])
            cand_rows.append(df)
        except Exception:
            continue

    if not cand_rows:
        return "No new MRMS daily parquets found; reusing existing 90-day storm archive."

    all_m = pd.concat(cand_rows, ignore_index=True)
    all_m["ymd"] = all_m["date"].str.replace("-", "", regex=False)
    cutoff_recent = (date.today() - timedelta(days=14)).strftime("%Y%m%d")
    sub = all_m[(all_m["ymd"] >= "20250501") & (all_m["ymd"] <= cutoff_recent) & (~all_m["ymd"].isin(existing))]
    if sub.empty:
        return f"Archive already up to date ({len(existing)} storm days)."

    daily = sub.groupby("ymd").agg(
        n_hail=("mrms_mesh_mm", lambda s: int((s >= 22.0).sum())),
        n_rot=("mrms_rot02_e3", lambda s: int((s >= 10.0).sum())),
        max_mesh=("mrms_mesh_mm", "max"),
    ).reset_index()
    daily["score"] = daily["n_hail"] * 2.0 + daily["n_rot"] * 2.5 + daily["max_mesh"] * 0.15
    top_new = daily[daily["score"] >= 10.0].sort_values("score", ascending=False).head(16)["ymd"].tolist()
    if not top_new:
        return "No new severe days above threshold since last refresh."

    if dry_run:
        return f"[dry-run] Would append {len(top_new)} new AR storm days: {top_new[:5]}..."

    merged = sorted(set(prev_auto) | set(top_new))
    AUTO_EXTRA_DAYS_JSON.write_text(json.dumps(merged, indent=2))
    return f"Appended {len(top_new)} new AR storm days -> {AUTO_EXTRA_DAYS_JSON} (total auto={len(merged)})."


def _pre_refresh_asos_20yr(dry_run: bool) -> str:
    """Marks older 21-yr ASOS station parquets (>150 days old) for refresh before microclimate/ML-MOS retrain."""
    cache_dir = TRAINING_DATA_DIR / "spatial_20yr_cache"
    if not cache_dir.exists():
        return "No spatial_20yr_cache yet."
    now_ts = time.time()
    stale = [p for p in cache_dir.glob("asos_21yr_*.parquet") if (now_ts - p.stat().st_mtime) > 150 * 86400]
    if dry_run:
        return f"[dry-run] {len(stale)} ASOS 21-yr station parquets older than 150 days."
    for p in stale:
        p.unlink(missing_ok=True)
    # Also remove derived npz if ASOS cache refreshed so tensors rebuild cleanly
    npz = TRAINING_DATA_DIR / "ar_spatial_microclimate_20yr.npz"
    if stale and npz.exists():
        npz.unlink(missing_ok=True)
    return f"Marked {len(stale)} stale ASOS parquets for fresh IEM sync."


def _pre_refresh_ml_mos_6m(dry_run: bool) -> str:
    """
    Every 6 months, clears only the merged MOS/winter parquets (>150 days old) so `train_ml_mos_v6.py`
    picks up the latest 6 months of Arkansas ASOS + NBS/GFS guidance and newly completed winter obs.
    """
    v6_dir = TRAINING_DATA_DIR / "ml_mos_v6_cache"
    if not v6_dir.exists():
        return "No ml_mos_v6_cache yet."
    now_ts = time.time()
    # Keep historical 2006–2022 winter parquets cached permanently; only refresh modern merged tables if >150d old
    candidates = [
        v6_dir / "extra16_daily_2022_2026.parquet",
        v6_dir / "extra16_hourly_2022_2026.parquet",
    ]
    stale = [p for p in candidates if p.exists() and (now_ts - p.stat().st_mtime) > 150 * 86400]
    if dry_run:
        return f"[dry-run] {len(stale)} modern ML-MOS merged tables due for 6-month refresh."
    for p in stale:
        p.unlink(missing_ok=True)
    return f"Cleared {len(stale)} stale ML-MOS merged tables for 6-month refresh."


def _pre_refresh_annual_spc_cache(dry_run: bool) -> str:
    """Invalidates cached SPC WCM & merged severe feature parquets once per year (>300 days old)
    so finalized annual reports and newly completed years rebuild cleanly."""
    sev_cache = TRAINING_DATA_DIR / "severe_ml_cache"
    now_ts = time.time()
    stale = []
    for pat in (
        "spc_*_ar_*.parquet",
        "spc_26yr/spc_*_ar_*.parquet",
        "ar_severe_hrrr_v5_*.parquet",
        "ar_severe_hrrr_v4_*.parquet",
        "ar_gefs_d48_dataset_*.parquet",
    ):
        for p in sev_cache.glob(pat):
            if (now_ts - p.stat().st_mtime) > 300 * 86400:
                stale.append(p)
    if dry_run:
        return f"[dry-run] {len(stale)} SPC/merged severe archive files older than 300 days."
    for p in stale:
        p.unlink(missing_ok=True)
    return f"Refreshed {len(stale)} annual SPC/merged severe archive caches."


def run_target(target: str, dry_run: bool = False) -> int:
    cfg = TARGET_CONFIG[target]
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.time()
    print("=" * 84, flush=True)
    print(f"  Heeler Automated ML Update | Target: {target} ({cfg['label']})", flush=True)
    print(f"  Cadence: {cfg['cadence']} | UTC: {now_iso} | dry_run={dry_run}", flush=True)
    print("=" * 84, flush=True)

    # Acquire exclusive lock so concurrent timers wait cleanly instead of colliding on GPU/CPU
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = open(LOCK_FILE, "w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
    except Exception as exc:
        print(f"[ERROR] Failed to acquire update lock {LOCK_FILE}: {exc}", file=sys.stderr, flush=True)
        return 1

    try:
        # Step 1: Target-specific pre-refresh hygiene
        pre_note = ""
        if target == "ml_mos_6m":
            pre_note = _pre_refresh_ml_mos_6m(dry_run)
        elif target == "radar_nowcast":
            pre_note = _pre_refresh_radar_days(dry_run)
        elif target in ("severe_ml", "gefs_d48"):
            pre_note = _pre_refresh_annual_spc_cache(dry_run)
        elif target == "microclimate":
            pre_note = _pre_refresh_asos_20yr(dry_run)
        print(f"[Pre-Refresh] {pre_note}", flush=True)

        artifacts: List[Path] = cfg["artifacts"]
        before_hashes = {str(p): sha256_file(p) for p in artifacts}

        if dry_run:
            # Verify trainer script compiles cleanly & existing artifacts pass schema validation
            validate_artifacts(artifacts)
            subprocess.run([str(PYTHON_BIN), "-m", "py_compile", str(cfg["script"])], check=True)
            print(f"[DRY-RUN OK] Script compiles cleanly & {len(artifacts)} deployed artifact(s) valid.", flush=True)
            doc = load_status_doc()
            doc.setdefault("targets", {})[target] = {
                "label": cfg["label"],
                "cadence": cfg["cadence"],
                "last_check_utc": now_iso,
                "status": "dry_run_ok",
                "pre_note": pre_note,
            }
            save_status_doc(doc)
            return 0

        # Step 2: Back up deployed artifacts before training
        backup_artifacts(target, artifacts)

        # Step 3: Run the zero-regression gated trainer script
        cmd = [str(PYTHON_BIN), str(cfg["script"])]
        print(f"[Exec] {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        elapsed = round(time.time() - t0, 1)

        if proc.returncode != 0:
            msg = f"Trainer exited with code {proc.returncode} after {elapsed}s; deployed artifacts preserved."
            print(f"[ERROR] {msg}", file=sys.stderr, flush=True)
            doc = load_status_doc()
            doc.setdefault("targets", {})[target] = {
                "label": cfg["label"],
                "cadence": cfg["cadence"],
                "last_run_utc": now_iso,
                "status": "failed",
                "promoted": False,
                "duration_s": elapsed,
                "message": msg,
            }
            save_status_doc(doc)
            return proc.returncode

        # Step 4: Validate artifacts & check SHA-256 diff to see if anything was promoted
        validate_artifacts(artifacts)
        after_hashes = {str(p): sha256_file(p) for p in artifacts}
        changed = [p.name for p in artifacts if before_hashes.get(str(p)) != after_hashes.get(str(p))]
        promoted = len(changed) > 0

        if promoted:
            sync_mirrors(cfg["mirror_names"])
            if cfg.get("restart_backend"):
                print(f"[PROMOTED] Updated {', '.join(changed)} -> restarting heeler-weather.service...", flush=True)
                subprocess.run(["systemctl", "--user", "restart", "heeler-weather.service"], check=False)
                action_msg = "live service restarted"
            else:
                action_msg = "live service hot-reloaded via mtime watcher"
            status_lbl = "promoted"
            summary = f"Promoted improved {', '.join(changed)} in {elapsed}s; {action_msg}."
        else:
            status_lbl = "kept_current"
            summary = f"Completed holdout check in {elapsed}s; deployed artifact remained best (zero regression)."
            print(f"[KEPT CURRENT] {summary}", flush=True)

        # Extract version from primary JSON artifact if present
        cur_ver = None
        for p in artifacts:
            if p.suffix == ".json" and p.exists():
                cur_ver = json.loads(p.read_text()).get("version")
                break

        doc = load_status_doc()
        doc.setdefault("targets", {})[target] = {
            "label": cfg["label"],
            "cadence": cfg["cadence"],
            "last_run_utc": now_iso,
            "status": status_lbl,
            "promoted": promoted,
            "changed_files": changed,
            "current_version": cur_ver,
            "duration_s": elapsed,
            "pre_note": pre_note,
            "message": summary,
        }
        save_status_doc(doc)
        return 0
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_fh.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Heeler Weather Automated Multi-Horizon ML Suite Updater")
    parser.add_argument(
        "--target",
        required=True,
        choices=list(TARGET_CONFIG.keys()) + ["all"],
        help="Which ML model target to update (or 'all' for dry-run verification).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate scripts, artifacts & pre-refresh checks without training.")
    args = parser.parse_args()

    if args.target == "all":
        rc = 0
        for t in TARGET_CONFIG:
            rc |= run_target(t, dry_run=args.dry_run)
        return rc
    return run_target(args.target, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
