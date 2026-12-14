#!/usr/bin/env python3
"""
Heeler Weather Network — Local-Only AI & System Process Monitor
100% FOSS (Python 3 stdlib only, zero external dependencies).
Binds strictly to 127.0.0.1:8787 (NOT routed through Cloudflare or exposed publicly).
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

BIND_HOST = "127.0.0.1"
BIND_PORT = int(os.environ.get("HEELER_MONITOR_PORT", "8787"))

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DB = REPO_ROOT / "backend-rs" / "data" / "heeler_cache.db"
OLLAMA_URL = os.environ.get("HEELER_OLLAMA_URL", "http://127.0.0.1:11434")
BACKEND_URL = os.environ.get("HEELER_BACKEND_URL", "http://127.0.0.1:8000")

SERVICES = [
    ("ollama.service", "Ollama AI Engine"),
    ("heeler-weather.service", "Heeler Weather Backend"),
    ("cloudflared.service", "Cloudflare Tunnel"),
]

_SHUTDOWN_EVENT = threading.Event()
_HTTPD_REF: list[ThreadingHTTPServer] = []
_CPU_LOCK = threading.Lock()
_PREV_CPU_TICKS: dict[str, tuple[int, int]] = {}
_CPU_MODEL_CACHE: str | None = None
_CPU_PHYS_CORES_CACHE: int | None = None


def _run(cmd: list[str], timeout: float = 3.0) -> str:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.stdout or ""
    except Exception:
        return ""


def _http_json(url: str, timeout: float = 1.5) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _float(val: str, default: float = 0.0) -> float:
    m = re.search(r"-?\d+(?:\.\d+)?", val or "")
    return float(m.group(0)) if m else default


def _int(val: str, default: int = 0) -> int:
    return int(round(_float(val, float(default))))


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _sample_cpu_usage() -> tuple[float, list[float]]:
    global _PREV_CPU_TICKS
    cur: dict[str, tuple[int, int]] = {}
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            for line in f:
                if not line.startswith("cpu"):
                    break
                parts = line.split()
                name = parts[0]
                nums = [int(x) for x in parts[1:]]
                idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
                total = sum(nums)
                cur[name] = (idle, total)
    except OSError:
        return 0.0, []

    with _CPU_LOCK:
        prev = _PREV_CPU_TICKS
        _PREV_CPU_TICKS = cur

    if not prev:
        # First sample: short 120ms delta so initial render already has real %
        time.sleep(0.12)
        return _sample_cpu_usage()

    def _pct(key: str) -> float:
        if key not in cur or key not in prev:
            return 0.0
        di = cur[key][0] - prev[key][0]
        dt = cur[key][1] - prev[key][1]
        if dt <= 0:
            return 0.0
        return round(max(0.0, min(100.0, (1.0 - di / dt) * 100.0)), 1)

    total_pct = _pct("cpu")
    core_keys = sorted(
        [k for k in cur if k != "cpu" and k[3:].isdigit()],
        key=lambda k: int(k[3:]),
    )
    per_thread = [_pct(k) for k in core_keys]
    return total_pct, per_thread


def _get_cpu_identity() -> tuple[str, int]:
    global _CPU_MODEL_CACHE, _CPU_PHYS_CORES_CACHE
    if _CPU_MODEL_CACHE is not None and _CPU_PHYS_CORES_CACHE is not None:
        return _CPU_MODEL_CACHE, _CPU_PHYS_CORES_CACHE

    model = "Linux CPU"
    phys_cores = 0
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name") and model == "Linux CPU":
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("cpu cores") and phys_cores == 0:
                    phys_cores = _int(line.split(":", 1)[1])
                if model != "Linux CPU" and phys_cores > 0:
                    break
    except OSError:
        pass

    if phys_cores == 0:
        phys_cores = max(1, (os.cpu_count() or 1) // 2)

    _CPU_MODEL_CACHE = model
    _CPU_PHYS_CORES_CACHE = phys_cores
    return model, phys_cores


def _get_cpu_freqs() -> tuple[int, int, int]:
    freqs_mhz: list[int] = []
    cpu_root = Path("/sys/devices/system/cpu")
    for p in cpu_root.glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        txt = _read_text(p)
        if txt.isdigit():
            freqs_mhz.append(int(txt) // 1000)
    if not freqs_mhz:
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("cpu MHz"):
                        freqs_mhz.append(_int(line.split(":", 1)[1]))
        except OSError:
            pass
    if not freqs_mhz:
        return 0, 0, 0
    return int(round(sum(freqs_mhz) / len(freqs_mhz))), max(freqs_mhz), min(freqs_mhz)


def _get_hwmon_sensors() -> tuple[dict[str, float | None], dict[str, Any] | None]:
    cpu_temps: dict[str, float | None] = {"tctl_c": None, "ccd1_c": None, "ccd2_c": None}
    psu_info: dict[str, Any] | None = None

    hwmon_root = Path("/sys/class/hwmon")
    if not hwmon_root.exists():
        return cpu_temps, psu_info

    for h in sorted(hwmon_root.glob("hwmon*")):
        name = _read_text(h / "name").lower()
        if name in ("k10temp", "coretemp", "zenpower"):
            for tf in sorted(h.glob("temp*_input")):
                val_txt = _read_text(tf)
                if not val_txt.lstrip("-").isdigit():
                    continue
                c_val = round(int(val_txt) / 1000.0, 1)
                lbl = _read_text(Path(str(tf).replace("_input", "_label"))).lower()
                if "tctl" in lbl or "package" in lbl or (cpu_temps["tctl_c"] is None and not lbl):
                    cpu_temps["tctl_c"] = c_val
                elif "tccd1" in lbl:
                    cpu_temps["ccd1_c"] = c_val
                elif "tccd2" in lbl:
                    cpu_temps["ccd2_c"] = c_val
        elif name == "corsairpsu":
            psu: dict[str, Any] = {}
            for pf in sorted(h.glob("power*_input")):
                val_txt = _read_text(pf)
                if not val_txt.isdigit():
                    continue
                watts = round(int(val_txt) / 1_000_000.0, 1)
                lbl = _read_text(Path(str(pf).replace("_input", "_label"))).lower()
                if "total" in lbl:
                    psu["total_w"] = watts
                elif "+12v" in lbl:
                    psu["rail_12v_w"] = watts
            for tf in sorted(h.glob("temp*_input")):
                val_txt = _read_text(tf)
                if not val_txt.lstrip("-").isdigit():
                    continue
                lbl = _read_text(Path(str(tf).replace("_input", "_label"))).lower()
                if "vrm" in lbl:
                    psu["vrm_temp_c"] = round(int(val_txt) / 1000.0, 1)
                elif "case" in lbl:
                    psu["case_temp_c"] = round(int(val_txt) / 1000.0, 1)
            fan_txt = _read_text(h / "fan1_input")
            if fan_txt.isdigit():
                psu["fan_rpm"] = int(fan_txt)
            if psu:
                psu_info = psu

    return cpu_temps, psu_info


def get_system_stats() -> dict[str, Any]:
    load1, load5, load15 = (0.0, 0.0, 0.0)
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        pass

    mem_total_kb = 0
    mem_avail_kb = 0
    swap_total_kb = 0
    swap_free_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
                elif line.startswith("SwapTotal:"):
                    swap_total_kb = int(line.split()[1])
                elif line.startswith("SwapFree:"):
                    swap_free_kb = int(line.split()[1])
    except OSError:
        pass

    mem_used_kb = max(0, mem_total_kb - mem_avail_kb)
    swap_used_kb = max(0, swap_total_kb - swap_free_kb)
    uptime_s = 0.0
    try:
        with open("/proc/uptime", "r", encoding="utf-8") as f:
            uptime_s = float(f.read().split()[0])
    except Exception:
        pass

    cpu_model, phys_cores = _get_cpu_identity()
    cpu_pct, per_thread_pct = _sample_cpu_usage()
    avg_mhz, max_mhz, min_mhz = _get_cpu_freqs()
    cpu_temps, psu_info = _get_hwmon_sensors()
    governor = _read_text(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")) or "unknown"
    epp = _read_text(Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")) or ""

    return {
        "cpu_model": cpu_model,
        "cpu_phys_cores": phys_cores,
        "cpu_count": os.cpu_count() or 1,
        "cpu_pct": cpu_pct,
        "cpu_per_thread": per_thread_pct,
        "cpu_avg_mhz": avg_mhz,
        "cpu_max_mhz": max_mhz,
        "cpu_min_mhz": min_mhz,
        "cpu_governor": governor,
        "cpu_epp": epp,
        "cpu_temps": cpu_temps,
        "psu": psu_info,
        "load_1m": round(load1, 2),
        "load_5m": round(load5, 2),
        "load_15m": round(load15, 2),
        "ram_used_gb": round(mem_used_kb / (1024 * 1024), 1),
        "ram_total_gb": round(mem_total_kb / (1024 * 1024), 1),
        "ram_pct": round((mem_used_kb / mem_total_kb) * 100, 1) if mem_total_kb else 0.0,
        "swap_used_gb": round(swap_used_kb / (1024 * 1024), 1),
        "swap_total_gb": round(swap_total_kb / (1024 * 1024), 1),
        "uptime_seconds": int(uptime_s),
    }


def get_services_status() -> list[dict[str, Any]]:
    out = []
    for unit, label in SERVICES:
        raw = _run(
            [
                "systemctl",
                "--user",
                "show",
                unit,
                "--property=ActiveState,SubState,MainPID,MemoryCurrent,ActiveEnterTimestamp",
            ],
            timeout=2.0,
        )
        props: dict[str, str] = {}
        for line in raw.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                props[k.strip()] = v.strip()

        mem_raw = props.get("MemoryCurrent", "")
        mem_mb = None
        if mem_raw.isdigit():
            val = int(mem_raw)
            if val < (1 << 60):
                mem_mb = round(val / (1024 * 1024), 1)

        out.append(
            {
                "unit": unit,
                "label": label,
                "active": props.get("ActiveState", "unknown") == "active",
                "state": props.get("ActiveState", "unknown"),
                "substate": props.get("SubState", ""),
                "pid": int(props.get("MainPID", "0") or 0),
                "memory_mb": mem_mb,
                "started_at": props.get("ActiveEnterTimestamp", ""),
            }
        )
    return out


def get_gpus() -> list[dict[str, Any]]:
    gpu_raw = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,pstate,fan.speed,clocks.gr,clocks.mem,display_active",
            "--format=csv,noheader",
        ],
        timeout=3.0,
    )
    apps_raw = _run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        timeout=3.0,
    )

    apps_by_uuid: dict[str, list[dict[str, Any]]] = {}
    if apps_raw.strip():
        reader = csv.reader(io.StringIO(apps_raw.strip()))
        for row in reader:
            if len(row) < 4:
                continue
            uuid = row[0].strip()
            pid = _int(row[1])
            proc_full = row[2].strip()
            # Keep executable basename + concise role instead of 1000-char Chromium flags
            proc_token = proc_full.split()[0] if proc_full else "process"
            proc_short = os.path.basename(proc_token)
            if "llama-server" in proc_full or "ollama" in proc_full:
                proc_short = "ollama / llama-server"
            elif "antigravity" in proc_full:
                proc_short = "antigravity (UI)"
            used_mib = _int(row[3])
            apps_by_uuid.setdefault(uuid, []).append(
                {
                    "pid": pid,
                    "name": proc_short,
                    "used_mib": used_mib,
                }
            )

    gpus = []
    if gpu_raw.strip():
        reader = csv.reader(io.StringIO(gpu_raw.strip()))
        for row in reader:
            if len(row) < 15:
                continue
            uuid = row[1].strip()
            mem_used = _int(row[5])
            mem_total = max(1, _int(row[6], 1))
            gpus.append(
                {
                    "index": _int(row[0]),
                    "uuid": uuid,
                    "name": row[2].strip().replace("NVIDIA GeForce ", ""),
                    "util_gpu": _int(row[3]),
                    "util_mem": _int(row[4]),
                    "mem_used_mib": mem_used,
                    "mem_total_mib": mem_total,
                    "mem_pct": round((mem_used / mem_total) * 100, 1),
                    "temp_c": round(_float(row[7]), 1),
                    "power_w": round(_float(row[8]), 1),
                    "power_limit_w": round(_float(row[9]), 0),
                    "pstate": row[10].strip(),
                    "fan_pct": _int(row[11]),
                    "clock_gr_mhz": _int(row[12]),
                    "clock_mem_mhz": _int(row[13]),
                    "display_active": row[14].strip().lower() == "enabled",
                    "processes": apps_by_uuid.get(uuid, []),
                }
            )
    return gpus


def get_ollama_state() -> dict[str, Any]:
    ps_data = _http_json(f"{OLLAMA_URL}/api/ps", timeout=1.5)
    tags_data = _http_json(f"{OLLAMA_URL}/api/tags", timeout=1.5)

    loaded = []
    if ps_data and isinstance(ps_data.get("models"), list):
        for m in ps_data["models"]:
            details = m.get("details") or {}
            loaded.append(
                {
                    "name": m.get("name", "unknown"),
                    "param_size": details.get("parameter_size", ""),
                    "quant": details.get("quantization_level", ""),
                    "family": details.get("family", ""),
                    "context_length": m.get("context_length", 0),
                    "runner": m.get("runner", ""),
                    "size_vram_gb": round((m.get("size_vram") or 0) / (1024**3), 2),
                    "expires_at": m.get("expires_at", ""),
                }
            )

    installed = []
    if tags_data and isinstance(tags_data.get("models"), list):
        for m in tags_data["models"]:
            details = m.get("details") or {}
            installed.append(
                {
                    "name": m.get("name", "unknown"),
                    "param_size": details.get("parameter_size", ""),
                    "quant": details.get("quantization_level", ""),
                    "size_gb": round((m.get("size") or 0) / (1024**3), 2),
                }
            )

    return {
        "online": ps_data is not None or tags_data is not None,
        "loaded_models": loaded,
        "installed_models": installed,
    }


def get_weather_db_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {
        "exists": CACHE_DB.exists(),
        "size_mb": round(CACHE_DB.stat().st_size / (1024 * 1024), 2) if CACHE_DB.exists() else 0.0,
        "kv_cache": 0,
        "forecast_archive": 0,
        "verification_observations": 0,
        "verification_forecasts": 0,
        "push_subscriptions": 0,
        "push_sent_log": 0,
        "feedback_submissions": 0,
        "om_cooldown_active": False,
        "recent_cache_keys": [],
    }
    if not CACHE_DB.exists():
        return stats
    try:
        conn = sqlite3.connect(f"file:{CACHE_DB}?mode=ro", uri=True, timeout=1.0)
        cur = conn.cursor()
        for tbl in (
            "kv_cache",
            "forecast_archive",
            "verification_observations",
            "verification_forecasts",
            "push_subscriptions",
            "push_sent_log",
            "feedback_submissions",
        ):
            try:
                stats[tbl] = cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            except sqlite3.Error:
                pass

        try:
            now_ts = int(time.time())
            row = cur.execute(
                "SELECT expires_at FROM kv_cache WHERE key = 'om_rate_limit_cooldown:v1'"
            ).fetchone()
            if row and row[0] and int(row[0]) > now_ts:
                stats["om_cooldown_active"] = True
                stats["om_cooldown_remaining_s"] = int(row[0]) - now_ts
        except sqlite3.Error:
            pass

        try:
            rows = cur.execute(
                "SELECT key, updated_at FROM kv_cache ORDER BY updated_at DESC LIMIT 8"
            ).fetchall()
            stats["recent_cache_keys"] = [
                {"key": r[0], "updated_at": r[1]} for r in rows
            ]
        except sqlite3.Error:
            pass
        conn.close()
    except sqlite3.Error:
        pass
    return stats


def get_relevant_processes() -> list[dict[str, Any]]:
    raw = _run(
        ["ps", "-eo", "pid,pcpu,pmem,rss,stat,comm,args", "--sort=-pcpu"],
        timeout=2.0,
    )
    needles = (
        "heeler-weather",
        "llama-server",
        "ollama",
        "cloudflared",
        "radar_worker",
    )
    procs = []
    for line in raw.splitlines()[1:]:
        parts = line.split(None, 6)
        if len(parts) < 7:
            continue
        pid, pcpu, pmem, rss, stat, comm, args = parts
        low = args.lower()
        if "ai-monitor.py" in low:
            continue
        if any(n in low for n in needles):
            # Clean long command strings
            display_cmd = args if len(args) <= 120 else args[:117] + "..."
            procs.append(
                {
                    "pid": _int(pid),
                    "cpu_pct": round(_float(pcpu), 1),
                    "mem_pct": round(_float(pmem), 1),
                    "rss_mb": round(_int(rss) / 1024.0, 1),
                    "state": stat,
                    "comm": comm,
                    "cmd": display_cmd,
                }
            )
    return procs[:20]


def get_logs(source: str = "all", hide_health: bool = True, limit: int = 120) -> list[dict[str, Any]]:
    unit_map = {
        "ollama": ["ollama.service"],
        "weather": ["heeler-weather.service"],
        "tunnel": ["cloudflared.service"],
        "all": ["ollama.service", "heeler-weather.service", "cloudflared.service"],
        "warn": ["ollama.service", "heeler-weather.service", "cloudflared.service"],
    }
    units = unit_map.get(source, unit_map["all"])
    cmd = ["journalctl", "--user", "--no-pager", "-o", "json", "-n", str(min(limit * 3, 400))]
    for u in units:
        cmd.extend(["-u", u])

    raw = _run(cmd, timeout=3.0)
    entries = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        msg = obj.get("MESSAGE", "")
        if isinstance(msg, list):
            msg = bytes(msg).decode("utf-8", errors="replace")
        msg = str(msg).strip()
        if not msg:
            continue

        unit = obj.get("_SYSTEMD_USER_UNIT", "")
        if "ollama" in unit:
            svc = "ollama"
        elif "heeler-weather" in unit:
            svc = "weather"
        elif "cloudflared" in unit:
            svc = "tunnel"
        else:
            svc = "system"

        # Filter repetitive Podman healthcheck pings when requested
        if hide_health and svc == "ollama":
            if (
                'HEAD     "/"' in msg
                or 'GET      "/api/tags"' in msg
                or 'GET      "/api/ps"' in msg
            ):
                continue

        low = msg.lower()
        prio = int(obj.get("PRIORITY", 6)) if str(obj.get("PRIORITY", "")).isdigit() else 6
        if prio <= 3 or " error " in low or "failed" in low or "panic" in low:
            level = "error"
        elif prio == 4 or " warn " in low or "cooldown" in low or "failover" in low:
            level = "warn"
        elif "post     \"/api/chat\"" in low or "post     \"/api/generate\"" in low or "scheduler cycle" in low or "verification cycle" in low or "push" in low:
            level = "highlight"
        else:
            level = "info"

        if source == "warn" and level not in ("warn", "error"):
            continue

        ts_us = obj.get("__REALTIME_TIMESTAMP")
        ts_str = ""
        if ts_us and str(ts_us).isdigit():
            dt = datetime.fromtimestamp(int(ts_us) / 1_000_000).astimezone()
            ts_str = dt.strftime("%H:%M:%S")

        entries.append(
            {
                "ts": ts_str,
                "service": svc,
                "level": level,
                "message": msg,
            }
        )

    return entries[-limit:]


def collect_snapshot(log_source: str, hide_health: bool) -> dict[str, Any]:
    gpus = get_gpus()
    ollama = get_ollama_state()
    backend_health = _http_json(f"{BACKEND_URL}/api/health", timeout=1.2)
    total_gpu_power = round(sum(g["power_w"] for g in gpus), 1)
    max_gpu_util = max((g["util_gpu"] for g in gpus), default=0)

    # Infer whether AI model is actively running inference right now
    ai_gpu_busy = any(
        g["util_gpu"] >= 15 and any("ollama" in p["name"].lower() for p in g["processes"])
        for g in gpus
    )

    return {
        "timestamp": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "system": get_system_stats(),
        "services": get_services_status(),
        "backend_health": backend_health,
        "ollama": ollama,
        "ai_inferencing": ai_gpu_busy,
        "gpus": gpus,
        "total_gpu_power_w": total_gpu_power,
        "max_gpu_util_pct": max_gpu_util,
        "db": get_weather_db_stats(),
        "processes": get_relevant_processes(),
        "logs": get_logs(source=log_source, hide_health=hide_health, limit=120),
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Heeler AI &amp; System Process Monitor (Local Only)</title>
<style>
  :root {
    --bg: #070b14;
    --panel: #0f172a;
    --panel-2: #111c33;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #22d3ee;
    --emerald: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --indigo: #818cf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .mono { font-family: ui-monospace, "JetBrains Mono", Menlo, Consolas, monospace; }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(7, 11, 20, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--emerald);
    box-shadow: 0 0 10px var(--emerald);
  }
  .dot.busy {
    background: var(--cyan);
    box-shadow: 0 0 12px var(--cyan);
    animation: pulse 1s infinite;
  }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  .title { font-weight: 800; font-size: 16px; letter-spacing: -0.01em; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700;
    border: 1px solid var(--border); background: var(--panel);
  }
  .pill.local { color: var(--emerald); border-color: rgba(52,211,153,0.35); background: rgba(16,185,129,0.1); }
  .pill.busy { color: var(--cyan); border-color: rgba(34,211,238,0.45); background: rgba(6,182,212,0.15); }
  .pill.warn { color: var(--amber); border-color: rgba(251,191,36,0.4); background: rgba(245,158,11,0.12); }
  .pill.err { color: var(--red); border-color: rgba(248,113,113,0.45); background: rgba(239,68,68,0.12); }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  button, select, input {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 12px; font-weight: 600;
  }
  button { cursor: pointer; transition: 0.15s; }
  button:hover { border-color: var(--cyan); color: #fff; }
  button.active { background: #0891b2; border-color: #06b6d4; color: #fff; }
  button.danger:hover { border-color: var(--red); color: var(--red); }

  main { max-width: 1520px; margin: 0 auto; padding: 16px 20px 36px; display: grid; gap: 16px; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }
  .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 14px; }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
  }
  .card h2 {
    margin: 0 0 10px;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .big-val { font-size: 22px; font-weight: 800; color: #fff; }
  .sub { font-size: 12px; color: var(--muted); }
  .bar-track {
    width: 100%; height: 8px; border-radius: 999px; background: #1e293b; overflow: hidden; margin-top: 4px;
  }
  .bar-fill { height: 100%; border-radius: 999px; transition: width 0.35s ease; }
  .bar-cyan { background: linear-gradient(90deg, #0284c7, #22d3ee); }
  .bar-emerald { background: linear-gradient(90deg, #059669, #34d399); }
  .bar-amber { background: linear-gradient(90deg, #d97706, #fbbf24); }
  .bar-red { background: linear-gradient(90deg, #dc2626, #f87171); }

  .kv-row { display: flex; justify-content: space-between; gap: 10px; font-size: 12px; padding: 3px 0; }
  .proc-chip {
    display: flex; justify-content: space-between; gap: 8px;
    padding: 5px 8px; border-radius: 8px; background: #091020; border: 1px solid #1e293b;
    font-size: 11px; margin-top: 6px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #1e293b; }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }

  .log-toolbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px;
  }
  .log-box {
    background: #04070e;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 10px;
    height: 360px;
    overflow-y: auto;
    font-size: 11.5px;
  }
  .log-line {
    display: grid;
    grid-template-columns: 64px 72px 1fr;
    gap: 8px;
    padding: 3px 4px;
    border-bottom: 1px solid rgba(30,41,59,0.45);
    word-break: break-word;
  }
  .log-line.warn { background: rgba(245,158,11,0.08); color: #fde68a; }
  .log-line.error { background: rgba(239,68,68,0.12); color: #fecaca; }
  .log-line.highlight { background: rgba(34,211,238,0.09); color: #cffafe; }
  .tag {
    display: inline-block; text-align: center; padding: 1px 5px; border-radius: 4px;
    font-size: 10px; font-weight: 800; text-transform: uppercase;
  }
  .tag.ollama { background: rgba(129,140,248,0.2); color: #a5b4fc; }
  .tag.weather { background: rgba(34,211,238,0.18); color: #67e8f9; }
  .tag.tunnel { background: rgba(251,191,36,0.18); color: #fcd34d; }
  .tag.system { background: rgba(148,163,184,0.18); color: #cbd5e1; }
  .thread-grid {
    display: grid;
    grid-template-columns: repeat(16, minmax(0, 1fr));
    gap: 4px;
    margin-top: 8px;
  }
  .thread-cell {
    background: #091020;
    border: 1px solid #1e293b;
    border-radius: 5px;
    padding: 3px 2px;
    text-align: center;
    font-size: 9.5px;
  }
  .thread-bar {
    height: 16px;
    display: flex;
    align-items: flex-end;
    justify-content: center;
    background: #0f172a;
    border-radius: 3px;
    overflow: hidden;
    margin-bottom: 2px;
  }
  .thread-bar > span { width: 100%; display: block; transition: height 0.3s ease; }
  @media (max-width: 720px) {
    .grid-2 { grid-template-columns: 1fr; }
    .log-line { grid-template-columns: 58px 66px 1fr; }
    .thread-grid { grid-template-columns: repeat(8, minmax(0, 1fr)); }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div id="statusDot" class="dot"></div>
    <div>
      <div class="title">Heeler AI &amp; System Process Monitor</div>
      <div class="sub mono" id="lastUpdated">Connecting to local monitor...</div>
    </div>
    <span class="pill local">LOCAL ONLY · 127.0.0.1</span>
    <span id="inferencePill" class="pill">CHECKING AI...</span>
  </div>
  <div class="controls">
    <span class="pill mono" id="gpuPowerPill">GPU: -- W</span>
    <span class="pill mono" id="cpuRamPill">CPU/RAM: --</span>
    <select id="refreshRate" title="Refresh interval">
      <option value="1500">Refresh: 1.5s</option>
      <option value="2500" selected>Refresh: 2.5s</option>
      <option value="5000">Refresh: 5s</option>
    </select>
    <button id="pauseBtn" type="button">Pause</button>
    <button id="refreshNowBtn" type="button">Refresh Now</button>
    <button id="quitBtn" type="button" class="danger" title="Stop local monitor process">Stop Monitor</button>
  </div>
</header>

<main>
  <!-- Row 1: Core Services & Weather Engine -->
  <section class="grid-4" id="servicesGrid"></section>

  <!-- Row 2: Loaded Ollama Models + Weather Cache / Push Engine -->
  <section class="grid-2">
    <div class="card">
      <h2>
        <span>Loaded AI Models (Ollama Live)</span>
        <span id="ollamaBadge" class="pill">--</span>
      </h2>
      <div id="loadedModels"></div>
      <div style="margin-top:12px; border-top:1px solid #1e293b; padding-top:10px;">
        <div class="sub" style="margin-bottom:6px; font-weight:700;">Installed Local Models on Disk</div>
        <div id="installedModels" class="sub mono"></div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Weather Engine, Cache &amp; Alerts</span>
        <span id="modeBadge" class="pill">--</span>
      </h2>
      <div id="weatherEngineStats"></div>
    </div>
  </section>

  <!-- Row 3: CPU & System Hardware Telemetry -->
  <section class="grid-2" id="cpuHardwareGrid"></section>

  <!-- Row 4: All 3 GPUs Live Telemetry -->
  <section>
    <div class="grid-3" id="gpuGrid"></div>
  </section>

  <!-- Row 4: Live Process & Model Activity Logs -->
  <section class="card">
    <h2>
      <span>Live Model &amp; Service Process Feed</span>
      <span class="sub mono" id="logCount">0 lines</span>
    </h2>
    <div class="log-toolbar">
      <div class="controls" id="logFilterBtns">
        <button type="button" data-src="all" class="active">All Services</button>
        <button type="button" data-src="ollama">Ollama AI</button>
        <button type="button" data-src="weather">Weather Backend</button>
        <button type="button" data-src="tunnel">Cloudflare</button>
        <button type="button" data-src="warn">Warnings &amp; Errors</button>
      </div>
      <div class="controls">
        <label style="font-size:12px; display:flex; align-items:center; gap:5px; cursor:pointer; color:#cbd5e1;">
          <input type="checkbox" id="hideHealthChk" checked /> Hide 30s health pings
        </label>
        <input id="logSearch" type="search" placeholder="Filter logs (e.g. chat, radar, push)..." style="width:220px;" />
      </div>
    </div>
    <div id="logBox" class="log-box mono"></div>
  </section>

  <!-- Row 5: Active Local OS Processes -->
  <section class="card">
    <h2>
      <span>Active Weather &amp; AI Processes</span>
      <span class="sub mono" id="procCount">0 processes</span>
    </h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>PID</th>
            <th>Process</th>
            <th>CPU %</th>
            <th>RAM</th>
            <th>State</th>
            <th>Command</th>
          </tr>
        </thead>
        <tbody id="procTable" class="mono"></tbody>
      </table>
    </div>
  </section>
</main>

<script>
let paused = false;
let timer = null;
let logSource = 'all';
let latestData = null;

function esc(s) {
  return String(s ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function fmtUptime(sec) {
  const d = Math.floor(sec / 86400);
  const h = Math.floor((sec % 86400) / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return d > 0 ? `${d}d ${h}h ${m}m` : `${h}h ${m}m`;
}

function barColor(pct) {
  if (pct >= 88) return 'bar-red';
  if (pct >= 65) return 'bar-amber';
  return 'bar-cyan';
}

function render(data) {
  latestData = data;
  document.getElementById('lastUpdated').textContent = `Updated ${data.timestamp} · Host uptime ${fmtUptime(data.system.uptime_seconds)}`;
  const psuTotal = data.system.psu && data.system.psu.total_w != null ? ` · PC PSU: ${data.system.psu.total_w} W` : '';
  document.getElementById('gpuPowerPill').textContent = `3-GPU: ${data.total_gpu_power_w.toFixed(1)} W${psuTotal}`;
  const tctl = data.system.cpu_temps && data.system.cpu_temps.tctl_c != null ? ` · ${data.system.cpu_temps.tctl_c}°C` : '';
  document.getElementById('cpuRamPill').textContent = `CPU ${data.system.cpu_pct}%${tctl} · RAM ${data.system.ram_used_gb}/${data.system.ram_total_gb} GB`;

  const dot = document.getElementById('statusDot');
  const infPill = document.getElementById('inferencePill');
  if (data.ai_inferencing) {
    dot.className = 'dot busy';
    infPill.className = 'pill busy';
    infPill.textContent = 'AI MODEL ACTIVELY INFERENCING';
  } else if (data.ollama.loaded_models.length > 0) {
    dot.className = 'dot';
    infPill.className = 'pill local';
    infPill.textContent = `MODEL WARM & READY (${data.ollama.loaded_models[0].name})`;
  } else {
    dot.className = 'dot';
    infPill.className = 'pill warn';
    infPill.textContent = 'OLLAMA IDLE (NO MODEL IN VRAM)';
  }

  // Services + System card
  const servicesHtml = data.services.map(s => `
    <div class="card">
      <h2>
        <span>${esc(s.label)}</span>
        <span class="pill ${s.active ? 'local' : 'err'}">${esc(s.state.toUpperCase())}</span>
      </h2>
      <div class="big-val mono">${esc(s.substate || s.state)}</div>
      <div class="sub mono" style="margin-top:4px;">
        PID ${s.pid || '—'} · ${s.memory_mb !== null ? s.memory_mb + ' MB RAM' : 'Container/Systemd'}
      </div>
      <div class="sub" style="margin-top:4px; font-size:11px;">${esc(s.unit)}</div>
    </div>
  `).join('') + `
    <div class="card">
      <h2>
        <span>CPU Utilization &amp; Temp</span>
        <span class="pill ${data.system.cpu_pct >= 65 ? 'warn' : 'local'}">${data.system.cpu_pct}% CPU</span>
      </h2>
      <div class="big-val mono">${data.system.cpu_temps && data.system.cpu_temps.tctl_c != null ? data.system.cpu_temps.tctl_c + '°C' : data.system.cpu_pct + '%'}</div>
      <div class="bar-track"><div class="bar-fill ${barColor(data.system.cpu_pct)}" style="width:${data.system.cpu_pct}%"></div></div>
      <div class="sub mono" style="margin-top:6px;">Avg ${data.system.cpu_avg_mhz} MHz · Peak ${data.system.cpu_max_mhz} MHz · Load ${data.system.load_1m}</div>
    </div>
  `;
  document.getElementById('servicesGrid').innerHTML = servicesHtml;

  // CPU & System Hardware detail cards
  const sys = data.system;
  const temps = sys.cpu_temps || {};
  const tempParts = [];
  if (temps.tctl_c != null) tempParts.push(`Tctl ${temps.tctl_c}°C`);
  if (temps.ccd1_c != null) tempParts.push(`CCD1 ${temps.ccd1_c}°C`);
  if (temps.ccd2_c != null) tempParts.push(`CCD2 ${temps.ccd2_c}°C`);
  const threadsHtml = (sys.cpu_per_thread || []).map((pct, i) => {
    const color = pct >= 80 ? '#f87171' : pct >= 45 ? '#fbbf24' : '#22d3ee';
    return `<div class="thread-cell mono" title="Thread ${i}: ${pct}%"><div class="thread-bar"><span style="height:${Math.max(6, pct)}%; background:${color};"></span></div><div style="color:#94a3b8;">T${i}</div></div>`;
  }).join('');

  const psu = sys.psu || null;
  const psuHtml = psu ? `
    <div style="margin-top:10px; border-top:1px solid #1e293b; padding-top:8px;">
      <div class="sub" style="font-weight:700; margin-bottom:4px;">Corsair PSU Live Power Telemetry</div>
      <div class="kv-row"><span class="sub">Total PC Output Power</span><span class="mono" style="font-weight:700; color:#fff;">${psu.total_w ?? '—'} W ${psu.rail_12v_w != null ? `(+12V rail: ${psu.rail_12v_w} W)` : ''}</span></div>
      <div class="kv-row"><span class="sub">PSU Temps / Fan</span><span class="mono">VRM ${psu.vrm_temp_c ?? '—'}°C · Case ${psu.case_temp_c ?? '—'}°C · Fan ${psu.fan_rpm ?? 0} RPM</span></div>
    </div>
  ` : '';

  document.getElementById('cpuHardwareGrid').innerHTML = `
    <div class="card">
      <h2>
        <span>CPU · ${esc(sys.cpu_model)}</span>
        <span class="pill ${sys.cpu_pct >= 65 ? 'warn' : 'local'}">${sys.cpu_phys_cores}C / ${sys.cpu_count}T</span>
      </h2>
      <div class="kv-row">
        <span class="sub">Total CPU Usage</span>
        <span class="mono" style="font-weight:700; color:#fff;">${sys.cpu_pct}% (Load: ${sys.load_1m} / ${sys.load_5m} / ${sys.load_15m})</span>
      </div>
      <div class="bar-track"><div class="bar-fill ${barColor(sys.cpu_pct)}" style="width:${sys.cpu_pct}%"></div></div>
      <div class="kv-row" style="margin-top:8px;">
        <span class="sub">Live Clocks (Avg / Peak / Min)</span>
        <span class="mono">${sys.cpu_avg_mhz} MHz / ${sys.cpu_max_mhz} MHz / ${sys.cpu_min_mhz} MHz</span>
      </div>
      <div class="kv-row">
        <span class="sub">Temperatures (k10temp)</span>
        <span class="mono">${tempParts.length ? tempParts.join(' · ') : 'N/A'}</span>
      </div>
      <div class="kv-row">
        <span class="sub">Governor / Power Profile</span>
        <span class="mono">${esc(sys.cpu_governor)}${sys.cpu_epp ? ' · ' + esc(sys.cpu_epp) : ''}</span>
      </div>
      <div class="thread-grid">${threadsHtml}</div>
    </div>

    <div class="card">
      <h2>
        <span>System RAM, Swap &amp; Power</span>
        <span class="pill">${sys.ram_pct}% RAM</span>
      </h2>
      <div class="kv-row">
        <span class="sub">Physical Memory (RAM)</span>
        <span class="mono" style="font-weight:700; color:#fff;">${sys.ram_used_gb} / ${sys.ram_total_gb} GB (${sys.ram_pct}%)</span>
      </div>
      <div class="bar-track"><div class="bar-fill ${barColor(sys.ram_pct)}" style="width:${sys.ram_pct}%"></div></div>
      <div class="kv-row" style="margin-top:8px;">
        <span class="sub">ZRAM / Swap Usage</span>
        <span class="mono">${sys.swap_used_gb} / ${sys.swap_total_gb} GB</span>
      </div>
      <div class="kv-row">
        <span class="sub">3-GPU Combined Draw</span>
        <span class="mono">${data.total_gpu_power_w.toFixed(1)} W (Peak GPU Util ${data.max_gpu_util_pct}%)</span>
      </div>
      <div class="kv-row">
        <span class="sub">System Uptime</span>
        <span class="mono">${fmtUptime(sys.uptime_seconds)}</span>
      </div>
      ${psuHtml}
    </div>
  `;

  // Ollama loaded models
  const ob = document.getElementById('ollamaBadge');
  ob.className = 'pill ' + (data.ollama.online ? 'local' : 'err');
  ob.textContent = data.ollama.online ? 'ONLINE · 127.0.0.1:11434' : 'OFFLINE';

  if (data.ollama.loaded_models.length === 0) {
    document.getElementById('loadedModels').innerHTML = `<div class="sub">No model is currently loaded into GPU VRAM. The next forecast request will load <span class="mono">gemma4:26b</span> automatically.</div>`;
  } else {
    document.getElementById('loadedModels').innerHTML = data.ollama.loaded_models.map(m => `
      <div style="padding:10px 12px; border-radius:10px; background:#091020; border:1px solid #1e293b; margin-bottom:8px;">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
          <strong class="mono" style="font-size:15px; color:#fff;">${esc(m.name)}</strong>
          <span class="pill ${data.ai_inferencing ? 'busy' : 'local'}">${data.ai_inferencing ? 'RUNNING INFERENCE' : 'LOADED IN VRAM'}</span>
        </div>
        <div class="kv-row" style="margin-top:6px;">
          <span class="sub">Parameters / Quant</span>
          <span class="mono">${esc(m.param_size || '?')} · ${esc(m.quant || '?')} (${esc(m.runner || 'llamacpp')})</span>
        </div>
        <div class="kv-row">
          <span class="sub">Context Window</span>
          <span class="mono">${Number(m.context_length || 0).toLocaleString()} tokens</span>
        </div>
        <div class="kv-row">
          <span class="sub">Keep-Alive Until</span>
          <span class="mono">${esc((m.expires_at || '').replace('T', ' ').slice(0, 19))} UTC</span>
        </div>
      </div>
    `).join('');
  }

  document.getElementById('installedModels').innerHTML = data.ollama.installed_models.map(m =>
    `<span class="pill" style="margin:2px 4px 2px 0;">${esc(m.name)} · ${m.size_gb} GB</span>`
  ).join('') || 'None found';

  // Weather engine & DB stats
  const bh = data.backend_health || {};
  const mb = document.getElementById('modeBadge');
  const isAi = bh.failover_mode === 'heeler_ai';
  mb.className = 'pill ' + (isAi ? 'local' : 'warn');
  mb.textContent = isAi ? 'MODE: HEELER AI' : ('MODE: ' + (bh.failover_mode || 'OFFLINE').toUpperCase());

  const db = data.db;
  const cooldownBadge = db.om_cooldown_active
    ? `<span class="pill warn">Open-Meteo 429 Cooldown (${Math.ceil((db.om_cooldown_remaining_s || 0)/60)}m left · Using NOAA Backup)</span>`
    : `<span class="pill local">Open-Meteo &amp; NOAA Active</span>`;

  document.getElementById('weatherEngineStats').innerHTML = `
    <div style="margin-bottom:8px;">${cooldownBadge}</div>
    <div class="kv-row"><span class="sub">Autonomous Scheduler</span><span class="mono">${bh.autonomous_scheduler ? 'ACTIVE (Running 24/7)' : 'Unknown'}</span></div>
    <div class="kv-row"><span class="sub">Last Auto Refresh</span><span class="mono">${esc((bh.last_auto_refresh || '—').replace('T', ' ').slice(0, 19))} UTC</span></div>
    <div class="kv-row"><span class="sub">SQLite Cache Size / Keys</span><span class="mono">${db.size_mb} MB · ${db.kv_cache} cached entries</span></div>
    <div class="kv-row"><span class="sub">Archived Forecasts / Verification</span><span class="mono">${db.forecast_archive} archived · ${db.verification_observations} ASOS obs · ${db.verification_forecasts} scored</span></div>
    <div class="kv-row"><span class="sub">Web Push Subscribers / Alerts Sent</span><span class="mono">${db.push_subscriptions} devices · ${db.push_sent_log} sent</span></div>
    <div class="kv-row"><span class="sub">User Feedback Submissions</span><span class="mono">${db.feedback_submissions}</span></div>
  `;

  // GPUs
  document.getElementById('gpuGrid').innerHTML = data.gpus.map(g => {
    const procs = g.processes.length
      ? g.processes.map(p => `<div class="proc-chip mono"><span>${esc(p.name)} <span style="color:#64748b;">(PID ${p.pid})</span></span><strong>${p.used_mib.toLocaleString()} MiB</strong></div>`).join('')
      : `<div class="sub" style="margin-top:8px;">No active GPU compute processes</div>`;
    return `
      <div class="card">
        <h2>
          <span>GPU ${g.index} · ${esc(g.name)}</span>
          <span class="pill ${g.util_gpu >= 15 ? 'busy' : ''}">${esc(g.pstate)} · ${g.power_w} W / ${g.power_limit_w} W</span>
        </h2>
        <div class="kv-row">
          <span class="sub">Compute Utilization</span>
          <span class="mono" style="font-weight:700;">${g.util_gpu}% (Mem I/O ${g.util_mem}%)</span>
        </div>
        <div class="bar-track"><div class="bar-fill ${barColor(g.util_gpu)}" style="width:${g.util_gpu}%"></div></div>

        <div class="kv-row" style="margin-top:8px;">
          <span class="sub">VRAM Usage</span>
          <span class="mono" style="font-weight:700;">${(g.mem_used_mib/1024).toFixed(2)} / ${(g.mem_total_mib/1024).toFixed(2)} GB (${g.mem_pct}%)</span>
        </div>
        <div class="bar-track"><div class="bar-fill ${g.mem_pct > 85 ? 'bar-amber' : 'bar-emerald'}" style="width:${g.mem_pct}%"></div></div>

        <div class="kv-row" style="margin-top:8px;">
          <span class="sub">Temp / Fan / Clocks</span>
          <span class="mono">${g.temp_c}°C · Fan ${g.fan_pct}% · ${g.clock_gr_mhz}/${g.clock_mem_mhz} MHz</span>
        </div>
        <div class="kv-row">
          <span class="sub">Display Output</span>
          <span class="mono">${g.display_active ? 'HDMI/DP Connected' : 'Headless Compute'}</span>
        </div>
        ${procs}
      </div>
    `;
  }).join('');

  // Logs
  renderLogs(data.logs);

  // Processes
  document.getElementById('procCount').textContent = `${data.processes.length} active processes`;
  document.getElementById('procTable').innerHTML = data.processes.map(p => `
    <tr>
      <td>${p.pid}</td>
      <td style="font-weight:700; color:#fff;">${esc(p.comm)}</td>
      <td style="color:${p.cpu_pct >= 20 ? '#22d3ee' : '#e2e8f0'}">${p.cpu_pct.toFixed(1)}%</td>
      <td>${p.rss_mb.toFixed(1)} MB</td>
      <td>${esc(p.state)}</td>
      <td style="color:#94a3b8;">${esc(p.cmd)}</td>
    </tr>
  `).join('') || '<tr><td colspan="6" class="sub">No matching processes found.</td></tr>';
}

function renderLogs(logs) {
  const q = (document.getElementById('logSearch').value || '').trim().toLowerCase();
  const filtered = q ? logs.filter(l => l.message.toLowerCase().includes(q) || l.service.includes(q)) : logs;
  document.getElementById('logCount').textContent = `${filtered.length} lines`;
  const box = document.getElementById('logBox');
  const atBottom = (box.scrollHeight - box.scrollTop - box.clientHeight) < 40;
  box.innerHTML = filtered.map(l => `
    <div class="log-line ${esc(l.level)}">
      <span style="color:#64748b;">${esc(l.ts)}</span>
      <span><span class="tag ${esc(l.service)}">${esc(l.service)}</span></span>
      <span>${esc(l.message)}</span>
    </div>
  `).join('') || '<div class="sub">No log lines match the current filter.</div>';
  if (atBottom) box.scrollTop = box.scrollHeight;
}

async function poll() {
  if (paused) return;
  try {
    const hideHealth = document.getElementById('hideHealthChk').checked ? '1' : '0';
    const res = await fetch(`/api/monitor?source=${encodeURIComponent(logSource)}&hide_health=${hideHealth}`, { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    render(data);
  } catch (err) {
    document.getElementById('lastUpdated').textContent = 'Monitor server offline or restarting...';
  }
}

function schedule() {
  if (timer) clearInterval(timer);
  const ms = Number(document.getElementById('refreshRate').value) || 2500;
  timer = setInterval(poll, ms);
}

document.getElementById('pauseBtn').addEventListener('click', (e) => {
  paused = !paused;
  e.target.textContent = paused ? 'Resume' : 'Pause';
  e.target.classList.toggle('active', paused);
  if (!paused) poll();
});
document.getElementById('refreshNowBtn').addEventListener('click', () => {
  const wasPaused = paused;
  paused = false;
  poll().finally(() => { paused = wasPaused; });
});
document.getElementById('refreshRate').addEventListener('change', schedule);
document.getElementById('hideHealthChk').addEventListener('change', poll);
document.getElementById('logSearch').addEventListener('input', () => {
  if (latestData) renderLogs(latestData.logs);
});
document.getElementById('logFilterBtns').addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-src]');
  if (!btn) return;
  logSource = btn.dataset.src;
  document.querySelectorAll('#logFilterBtns button').forEach(b => b.classList.toggle('active', b === btn));
  poll();
});
document.getElementById('quitBtn').addEventListener('click', async () => {
  if (!confirm('Stop the local Heeler AI Monitor server? (Your weather website & AI models will keep running!)')) return;
  try {
    await fetch('/api/shutdown', { method: 'POST' });
    document.body.innerHTML = '<div style="padding:40px; text-align:center; font-family:system-ui; color:#94a3b8;"><h2 style="color:#fff;">Heeler AI Monitor Stopped</h2><p>Your weather website, Ollama AI models, and Cloudflare Tunnel are still running normally.<br/>You can close this window and reopen anytime from your Desktop icon.</p></div>';
  } catch {}
});

poll();
schedule();
</script>
</body>
</html>
"""


class MonitorHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        # Suppress stdout access log spam
        return

    def _check_loopback(self) -> bool:
        if self.client_address[0] not in ("127.0.0.1", "::1"):
            self.send_error(403, "Localhost only")
            return False
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        if host not in ("127.0.0.1", "localhost", ""):
            self.send_error(403, "Localhost only")
            return False
        return True

    def do_GET(self) -> None:
        if not self._check_loopback():
            return
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/monitor":
            qs = parse_qs(parsed.query)
            src = (qs.get("source") or ["all"])[0]
            hide_health = (qs.get("hide_health") or ["1"])[0] != "0"
            payload = json.dumps(collect_snapshot(src, hide_health)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        if not self._check_loopback():
            return
        parsed = urlparse(self.path)
        if parsed.path == "/api/shutdown":
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

            def _stop() -> None:
                time.sleep(0.15)
                if _HTTPD_REF:
                    _HTTPD_REF[0].shutdown()
                _SHUTDOWN_EVENT.set()

            threading.Thread(target=_stop, daemon=True).start()
            return
        self.send_error(404)


def main() -> None:
    server = ThreadingHTTPServer((BIND_HOST, BIND_PORT), MonitorHandler)
    _HTTPD_REF.append(server)
    print(f"Heeler AI & System Process Monitor listening strictly on http://{BIND_HOST}:{BIND_PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
