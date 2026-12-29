#!/usr/bin/env python3
r"""Heeler Weather Network — Node 1 Automatic K1 -> Node 3 Davis WLL Backfill Sync.

Strictly preserves One-Way Admin SSH (Node 1 -> K1 and Node 1 -> Node 3; zero reverse SSH,
zero unauthenticated LAN write endpoints, zero reading of weather-hub.toml).
- Checks Node 2 (K1) ~/heeler-data/wll-failover-spool/ for pending JSONL records.
- If none exist: exits cleanly in ~0.2s without touching Node 3.
- If pending records exist AND Node 3 (:8091/healthz) is online:
  1. Atomically rotates wll_spool.jsonl on K1 to pending_<ts>.jsonl (zero data loss).
  2. Copies JSONL to Node 3 data\wll_backfill_pending.jsonl via private 0700 runtime dir.
  3. Runs `weather-hub.exe --config weather-hub.toml import-wll-spool` inside try/finally
     so HeelerWeatherHub restarts cleanly and merges missed records with zero duplicates.
  4. Archives imported spool files on K1 under ~/heeler-data/wll-failover-spool/imported/.
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=8",
    "-o", "ServerAliveInterval=5",
    "-o", "ServerAliveCountMax=2",
]
NODE3_WORKSPACE = r"C:\Users\ex325\OneDrive\Desktop\weather station"


def run_cap(argv: list[str], timeout: int = 30, stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(argv, input=stdin_bytes, capture_output=True, timeout=timeout)


def run_k1(cmd: str, timeout: int = 25) -> tuple[bool, str, str]:
    r = run_cap(["ssh", *SSH_OPTS, "k1", cmd], timeout=timeout)
    return r.returncode == 0, r.stdout.decode("utf-8", errors="replace"), r.stderr.decode("utf-8", errors="replace")


def run_n3_ps(script: str, timeout: int = 60) -> tuple[bool, str, str]:
    prelude = (
        "$ProgressPreference='SilentlyContinue'\n"
        "$ErrorActionPreference='Continue'\n"
        "try { [Console]::InputEncoding=[System.Text.Encoding]::UTF8; "
        "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8 } catch {}\n"
        "$OutputEncoding=[System.Text.Encoding]::UTF8\n"
    )
    enc = base64.b64encode((prelude + script).encode("utf-16le")).decode("ascii")
    r = run_cap(
        ["ssh", *SSH_OPTS, "weather-station", f"powershell -NoProfile -NonInteractive -EncodedCommand {enc}"],
        timeout=timeout,
    )
    return r.returncode == 0, r.stdout.decode("utf-8", errors="replace"), r.stderr.decode("utf-8", errors="replace")


def get_lock_fd() -> int:
    rt = os.environ.get("XDG_RUNTIME_DIR") or str(Path.home() / ".cache")
    lock_dir = Path(rt) / "heeler-wll-backfill"
    lock_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(lock_dir, 0o700)
    fd = os.open(str(lock_dir / "sync.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def get_status() -> dict[str, Any]:
    ok_k1, out_k1, err_k1 = run_k1(
        "python3 ~/heeler-weather-network/infra/k1-failover/wll-failover-logger.py --status",
        timeout=12,
    )
    k1_status: Any = {}
    if ok_k1 and out_k1.strip():
        try:
            k1_status = json.loads(out_k1)
        except Exception:
            k1_status = {"raw": out_k1.strip()}
    else:
        k1_status = {"error": (err_k1 or out_k1).strip()[:200]}

    ok_n3, out_n3, _ = run_n3_ps(
        "try { $h = Invoke-RestMethod 'http://127.0.0.1:8091/api/v1/health' -TimeoutSec 4; "
        "Write-Output (@{online=$true; status=$h.status; obs=$h.storage.observation_count; wll=$h.wll.reachable; wu_en=$h.wunderground.enabled} | ConvertTo-Json -Compress) } "
        "catch { Write-Output '{\"online\":false}' }\nexit 0\n",
        timeout=15,
    )
    n3_status: Any = {"online": False}
    if ok_n3 and out_n3.strip():
        try:
            n3_status = json.loads(out_n3.strip().splitlines()[-1])
        except Exception:
            pass

    return {"k1_wll_failover": k1_status, "node3": n3_status}


def sync_now(dry_run: bool = False) -> dict[str, Any]:
    st = get_status()
    k1_st = st["k1_wll_failover"]
    spooled = int(k1_st.get("spooled_records", 0)) if isinstance(k1_st, dict) else 0
    if spooled == 0:
        return {"ok": True, "action": "noop", "message": "0 pending K1 WLL failover records to sync.", "status": st}

    if not st["node3"].get("online"):
        return {
            "ok": True,
            "action": "deferred",
            "message": f"{spooled} records spooled on K1, waiting for Node 3 (:8091) to come back online.",
            "status": st,
        }

    if dry_run:
        return {
            "ok": True,
            "action": "dry_run",
            "message": f"Would sync {spooled} spooled K1 WLL records into Node 3 weather-hub.redb.",
            "status": st,
        }

    # 1. Atomically rotate active wll_spool.jsonl on K1 and collect all pending_*.jsonl files
    ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    prep_py = (
        "import json, os, pathlib\n"
        "d = pathlib.Path.home() / 'heeler-data' / 'wll-failover-spool'\n"
        "d.mkdir(parents=True, exist_ok=True)\n"
        "active = d / 'wll_spool.jsonl'\n"
        f"if active.exists() and active.stat().st_size > 0:\n"
        f"    active.rename(d / 'pending_{ts_tag}.jsonl')\n"
        "files = sorted(p.name for p in d.glob('pending_*.jsonl') if p.stat().st_size > 0)\n"
        "print(json.dumps(files))\n"
    )
    b64_prep = base64.b64encode(prep_py.encode("utf-8")).decode("ascii")
    ok_p, out_p, err_p = run_k1(f"python3 -c \"import base64; exec(base64.b64decode('{b64_prep}'))\"", timeout=15)
    if not ok_p:
        return {"ok": False, "error": f"Failed preparing K1 spool: {err_p.strip()}"}
    pending_files: list[str] = json.loads(out_p.strip() or "[]")
    if not pending_files:
        return {"ok": True, "action": "noop", "message": "No non-empty pending spool files after rotation."}

    # 2. Concatenate pending spool files from K1 into private temp file on Node 1
    cat_args = " ".join(f"$HOME/heeler-data/wll-failover-spool/{f}" for f in pending_files)
    r_cat = run_cap(["ssh", *SSH_OPTS, "k1", f"cat {cat_args}"], timeout=30)
    if r_cat.returncode != 0 or not r_cat.stdout.strip():
        return {"ok": False, "error": f"Failed reading K1 spool bytes: {r_cat.stderr.decode('utf-8', 'replace')}"}

    rt = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    stage_dir = Path(rt) / "heeler-wll-backfill"
    stage_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(stage_dir, 0o700)
    stage_file = stage_dir / "wll_backfill_pending.jsonl"
    stage_file.write_bytes(r_cat.stdout)
    os.chmod(stage_file, 0o600)

    try:
        # 3. Transfer JSONL cleanly to Node 3 data\wll_backfill_pending.jsonl via tar|ssh
        tar_proc = subprocess.run(
            ["tar", "-C", str(stage_dir), "-cf", "-", "wll_backfill_pending.jsonl"],
            capture_output=True,
            timeout=20,
        )
        if tar_proc.returncode != 0:
            return {"ok": False, "error": "Failed creating tar stream for Node 3"}
        push_proc = run_cap(
            ["ssh", *SSH_OPTS, "weather-station", f'tar.exe -xf - -C "{NODE3_WORKSPACE}\\data"'],
            timeout=30,
            stdin_bytes=tar_proc.stdout,
        )
        if push_proc.returncode != 0:
            return {"ok": False, "error": f"Failed pushing spool to Node 3: {push_proc.stderr.decode('utf-8', 'replace')}"}

        # 4. Pause weather-hub briefly (~2s), run import-wll-spool, delete staging file, restart inside finally!
        ps_import = (
            f"Set-Location '{NODE3_WORKSPACE}'\n"
            "$code = 1\n"
            "$spool = Join-Path (Get-Location) 'data\\wll_backfill_pending.jsonl'\n"
            "try {\n"
            "  Stop-Process -Name 'weather-hub' -Force -ErrorAction SilentlyContinue\n"
            "  Start-Sleep -Seconds 2\n"
            "  $impOut = & '.\\target\\release\\weather-hub.exe' --config weather-hub.toml import-wll-spool --spool-file $spool 2>&1\n"
            "  $code = $LASTEXITCODE\n"
            "  $impOut | ForEach-Object { Write-Output $_ }\n"
            "  Write-Output \"IMPORT_EXIT=$code\"\n"
            "  if ($code -eq 0 -and (Test-Path $spool)) { Remove-Item -Force $spool -ErrorAction SilentlyContinue }\n"
            "} finally {\n"
            "  Start-ScheduledTask -TaskName 'HeelerWeatherHub'\n"
            "  Start-Sleep -Seconds 3\n"
            "  try {\n"
            "    $h = Invoke-RestMethod 'http://127.0.0.1:8091/api/v1/health' -TimeoutSec 5\n"
            "    Write-Output ('HUB_AFTER=' + $h.status + ' OBS=' + $h.storage.observation_count + ' WLL=' + $h.wll.reachable)\n"
            "  } catch { Write-Output ('HUB_AFTER_ERR=' + $_.Exception.Message) }\n"
            "}\n"
            "exit $code\n"
        )
        ok_imp, out_imp, err_imp = run_n3_ps(ps_import, timeout=90)
        if not ok_imp or "IMPORT_EXIT=0" not in out_imp:
            return {"ok": False, "error": f"Node 3 import failed: {out_imp}\n{err_imp}"}

        # 5. Archive imported files on K1 under imported/ (keeping 30-day archive history)
        arch_py = (
            "import pathlib, time\n"
            "d = pathlib.Path.home() / 'heeler-data' / 'wll-failover-spool'\n"
            "imp = d / 'imported'\n"
            "imp.mkdir(parents=True, exist_ok=True)\n"
            f"for name in {pending_files!r}:\n"
            "    p = d / name\n"
            "    if p.exists(): p.rename(imp / name)\n"
            "cutoff = time.time() - 30 * 86400\n"
            "for old in imp.glob('*.jsonl'):\n"
            "    if old.stat().st_mtime < cutoff: old.unlink(missing_ok=True)\n"
            "print('ARCHIVED_OK')\n"
        )
        b64_arch = base64.b64encode(arch_py.encode("utf-8")).decode("ascii")
        run_k1(f"python3 -c \"import base64; exec(base64.b64decode('{b64_arch}'))\"", timeout=15)

        return {
            "ok": True,
            "action": "imported",
            "files_archived": pending_files,
            "node3_output": out_imp.strip(),
        }
    finally:
        stage_file.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Node 1 -> K1 -> Node 3 Davis WLL Failover Backfill Sync")
    ap.add_argument("--status", action="store_true", help="Show K1 failover logger & Node 3 status")
    ap.add_argument("--dry-run", action="store_true", help="Preview backfill without modifying Node 3 or K1")
    args = ap.parse_args()

    if args.status:
        print(json.dumps(get_status(), indent=2))
        return 0

    try:
        lock_fd = get_lock_fd()
    except BlockingIOError:
        print(json.dumps({"ok": True, "action": "locked", "message": "Another backfill sync is already running."}))
        return 0

    try:
        res = sync_now(dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


if __name__ == "__main__":
    raise SystemExit(main())
