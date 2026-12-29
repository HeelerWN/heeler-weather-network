#!/usr/bin/env python3
"""Heeler Weather Network — Node 2 (GMKtec K1) Standby Davis WLL Failover Logger.

Runs ultra-lightweight (~12 MB RAM, 0% GPU, 0 listening ports) 24/7 on Node 2 (K1):
- Probes Node 3 (WTF-WEATHER-SERVER, http://192.168.1.47:8091/healthz) every 30s.
- While Node 3 is healthy: sits silently in STANDBY (0 WLL polling, 0 disk writes).
- If Node 3 fails 3 consecutive checks (~90s): activates LOGGING mode, polls Davis
  WeatherLink Live (http://192.168.1.243/v1/current_conditions) every 60s, and appends
  exact raw WLL JSON snapshots to ~/heeler-data/wll-failover-spool/wll_spool.jsonl (0600).
- When Node 3 recovers for 2 consecutive checks: immediately returns to STANDBY.
- Node 1's heeler-wll-backfill.timer automatically transfers & imports any spooled
  observations cleanly into Node 3's weather-hub.redb with zero duplicates.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

NODE3_HEALTH_URL = os.environ.get("HEELER_NODE3_HEALTH_URL", "http://192.168.1.47:8091/healthz").strip()
WLL_CURRENT_URL = os.environ.get("HEELER_WLL_URL", "http://192.168.1.243/v1/current_conditions").strip()
CHECK_INTERVAL_SEC = max(10, int(os.environ.get("HEELER_WLL_CHECK_SEC", "30")))
POLL_INTERVAL_SEC = max(15, int(os.environ.get("HEELER_WLL_POLL_SEC", "60")))
FAILOVER_AFTER_FAILS = max(2, int(os.environ.get("HEELER_WLL_FAIL_THRESHOLD", "3")))
RECOVER_AFTER_OK = max(1, int(os.environ.get("HEELER_WLL_RECOVER_THRESHOLD", "2")))

DATA_DIR = Path(os.environ.get("HEELER_K1_DATA_DIR", str(Path.home() / "heeler-data")))
SPOOL_DIR = DATA_DIR / "wll-failover-spool"
SPOOL_FILE = SPOOL_DIR / "wll_spool.jsonl"
STATUS_FILE = DATA_DIR / "wll_failover_status.json"

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def http_get_json(url: str, timeout: float = 4.0) -> tuple[bool, Any]:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "HeelerWllFailover/1.0"})
    try:
        with _DIRECT_OPENER.open(req, timeout=timeout) as resp:
            if not (200 <= getattr(resp, "status", 200) < 300):
                return False, f"HTTP {getattr(resp, 'status', 0)}"
            raw = resp.read(256 * 1024).decode("utf-8", errors="replace")
            return True, json.loads(raw)
    except Exception as exc:
        return False, str(exc)[:180]


def count_spooled_records() -> tuple[int, int]:
    total_lines = 0
    total_bytes = 0
    if not SPOOL_DIR.exists():
        return 0, 0
    for p in sorted(SPOOL_DIR.glob("*.jsonl")):
        try:
            st = p.stat()
            total_bytes += st.st_size
            with p.open("rb") as fp:
                total_lines += sum(1 for ln in fp if ln.strip())
        except OSError:
            continue
    return total_lines, total_bytes


def write_status_atomic(payload: dict[str, Any]) -> None:
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(STATUS_FILE.parent), prefix=".wll_failover_status.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
            fp.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, STATUS_FILE)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def append_wll_record(wll_payload: dict[str, Any], target_file: Path = SPOOL_FILE) -> None:
    target_file.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(target_file.parent, 0o700)
    line = json.dumps({"fetched_at_utc": utc_now_iso(), "payload": wll_payload}, separators=(",", ":")) + "\n"
    fd = os.open(str(target_file), os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def fetch_wll_with_retry() -> tuple[bool, Any]:
    ok, data = http_get_json(WLL_CURRENT_URL, timeout=5.0)
    if not ok:
        time.sleep(0.8)
        ok, data = http_get_json(WLL_CURRENT_URL, timeout=5.0)
    if ok and isinstance(data, dict) and isinstance(data.get("data"), dict):
        return True, data
    return False, (data if not ok else "Unexpected Davis WLL payload structure")


def main() -> int:
    ap = argparse.ArgumentParser(description="Heeler K1 Standby Davis WLL Failover Logger")
    ap.add_argument("--status", action="store_true", help="Print current failover status JSON and exit")
    ap.add_argument("--test-capture", action="store_true", help="Capture one live WLL snapshot into a temp test file and print summary")
    args = ap.parse_args()

    if args.status:
        spooled, sbytes = count_spooled_records()
        if STATUS_FILE.exists():
            try:
                d = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
                d["spooled_records"] = spooled
                d["spool_bytes"] = sbytes
                print(json.dumps(d, indent=2))
                return 0
            except Exception:
                pass
        print(json.dumps({"mode": "UNKNOWN", "spooled_records": spooled, "spool_bytes": sbytes}, indent=2))
        return 0

    if args.test_capture:
        ok_n3, _ = http_get_json(NODE3_HEALTH_URL, timeout=3.0)
        ok_wll, wll = fetch_wll_with_retry()
        out = {
            "node3_reachable": ok_n3,
            "wll_reachable": ok_wll,
            "did": (wll.get("data", {}).get("did") if ok_wll and isinstance(wll, dict) else None),
            "ts": (wll.get("data", {}).get("ts") if ok_wll and isinstance(wll, dict) else None),
            "error": None if ok_wll else str(wll),
        }
        print(json.dumps(out, indent=2))
        return 0 if ok_wll else 1

    stop_evt = threading.Event()

    def _sig(_signum: int, _frame: Any) -> None:
        stop_evt.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    mode = "STANDBY"
    consecutive_fails = 0
    consecutive_ok = 0
    last_wll_utc: str | None = None
    last_wll_mono = 0.0
    last_error = ""
    failover_since_utc: str | None = None

    print(
        f"[wll-failover] Started in STANDBY (node3={NODE3_HEALTH_URL}, wll={WLL_CURRENT_URL}, "
        f"check={CHECK_INTERVAL_SEC}s, poll={POLL_INTERVAL_SEC}s)",
        flush=True,
    )

    while not stop_evt.is_set():
        ok_n3, n3_res = http_get_json(NODE3_HEALTH_URL, timeout=3.5)
        n3_healthy = bool(ok_n3 and isinstance(n3_res, dict) and n3_res.get("ok") is True)

        if n3_healthy:
            consecutive_fails = 0
            consecutive_ok += 1
            if mode == "LOGGING" and consecutive_ok >= RECOVER_AFTER_OK:
                mode = "STANDBY"
                failover_since_utc = None
                last_error = ""
                print("[wll-failover] Node 3 recovered -> returning to STANDBY (Node 1 backfill will sync spooled records).", flush=True)
        else:
            consecutive_ok = 0
            consecutive_fails += 1
            last_error = f"Node 3 unreachable: {n3_res}"
            if mode == "STANDBY" and consecutive_fails >= FAILOVER_AFTER_FAILS:
                mode = "LOGGING"
                failover_since_utc = utc_now_iso()
                last_wll_mono = 0.0  # Capture immediately!
                print(f"[wll-failover] Node 3 down ({consecutive_fails} checks) -> ACTIVATING K1 WLL FAILOVER LOGGING!", flush=True)

        if mode == "LOGGING":
            now_mono = time.monotonic()
            if (now_mono - last_wll_mono) >= (POLL_INTERVAL_SEC - 2):
                ok_wll, wll_data = fetch_wll_with_retry()
                if ok_wll:
                    append_wll_record(wll_data)
                    last_wll_utc = utc_now_iso()
                    last_wll_mono = now_mono
                    last_error = ""
                else:
                    last_error = f"Davis WLL poll failed: {wll_data}"
                    print(f"[wll-failover] WARNING: {last_error}", flush=True)

        spooled, sbytes = count_spooled_records()
        write_status_atomic({
            "service": "heeler-wll-failover",
            "mode": mode,
            "node3_healthy": n3_healthy,
            "consecutive_fails": consecutive_fails,
            "consecutive_ok": consecutive_ok,
            "failover_since_utc": failover_since_utc,
            "last_check_utc": utc_now_iso(),
            "last_wll_utc": last_wll_utc,
            "spooled_records": spooled,
            "spool_bytes": sbytes,
            "last_error": last_error,
        })

        wait_sec = min(CHECK_INTERVAL_SEC, POLL_INTERVAL_SEC) if mode == "LOGGING" else CHECK_INTERVAL_SEC
        stop_evt.wait(wait_sec)

    print("[wll-failover] Shutdown cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
