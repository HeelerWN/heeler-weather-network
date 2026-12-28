#!/usr/bin/env python3
"""
Heeler Weather Network — Automated Weekly Security Updater & Posture Monitor.

Runs weekly (Sunday 03:30 CT) via `heeler-security-update.timer` using ONLY Python 3
standard library modules so it never breaks while patching application virtualenvs.

Layers covered:
  1. Rust crates (`backend-rs/Cargo.lock`, `desktop/src-tauri/Cargo.lock`) via `cargo audit`
  2. JS dependencies (`frontend/`, `desktop/`) via `pnpm audit`
  3. Python virtualenvs (`backend/.venv`, `training/.venv`) via `uv pip freeze` + `pip-audit`
  4. Ollama container image (`docker.io/ollama/ollama:latest`) via `podman pull`
  5. Host Fedora 45 OS & `cloudflared` RPM security advisories via `dnf`
  6. Live security posture self-check (HTTP headers, origin exposure, secret file modes)

Safety guarantees:
  - Non-blocking `flock` on user-owned `0600` lockfile inside `$HEELER_DATA_DIR` (never `/tmp`).
  - Storm-aware: checks `http://127.0.0.1:8000/api/alerts` and defers all service restarts
    during active Arkansas Tornado/Severe Thunderstorm/Flash Flood Warnings or Tornado Watches.
  - Rollback-safe: tests/builds every patched Rust/JS/Python change and restores lockfiles or
    previous package versions on any failure.
  - GPU-stack safe: never auto-upgrades `torch`, `torchvision`, `torchaudio`, `triton`, or
    `nvidia-*` wheels, and only allows same-major Python security patches.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/HeelerWN/Desktop/HeelerWN AI systm")
DATA_DIR = Path(os.environ.get("HEELER_DATA_DIR", "/mnt/heeler-data/heeler-weather/data"))
LOCK_FILE = DATA_DIR / ".security_update.lock"
STATUS_OUT = DATA_DIR / "security_update_status.json"
HISTORY_OUT = DATA_DIR / "security_update_history.jsonl"
BACKEND_BIN = REPO_ROOT / "backend-rs" / "target" / "release" / "heeler-weather-backend"
PUSH_SUBS_FILE = Path.home() / ".config" / "heeler-weather" / "monitor_push_subs.json"

HOME = Path.home()
EXTRA_PATH = [
    str(HOME / ".local" / "bin"),
    str(HOME / ".cargo" / "bin"),
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
]

SEVERE_EVENT_KEYWORDS = (
    "tornado warning",
    "severe thunderstorm warning",
    "flash flood warning",
    "tornado watch",
)

GPU_SKIP_PREFIXES = (
    "torch",
    "nvidia-",
    "triton",
    "cuda-",
    "cudnn",
)


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = [p for p in env.get("PATH", "").split(":") if p]
    merged: list[str] = []
    for p in EXTRA_PATH + existing:
        if p and p not in merged:
            merged.append(p)
    env["PATH"] = ":".join(merged)
    env["PYTHONUNBUFFERED"] = "1"
    return env


ENV = build_env()


def which_tool(name: str) -> str | None:
    return shutil.which(name, path=ENV["PATH"])


def run_cmd(
    args: list[str],
    cwd: Path | None = None,
    timeout: int = 120,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        env=ENV,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def write_atomic_json_0600(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def append_history_jsonl(path: Path, entry: dict[str, Any], keep: int = 52) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if path.exists():
        try:
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except OSError:
            lines = []
    lines.append(json.dumps(entry, separators=(",", ":")))
    lines = lines[-keep:]
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class _GracefulTerminate(Exception):
    """Raised on SIGTERM/SIGINT so active patch blocks run rollback before exiting."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOCAL_NO_REDIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())


def http_get_json(url: str, timeout: float = 8.0) -> Any | None:
    req = urllib.request.Request(url, headers={"User-Agent": "HeelerSecurityUpdater/1.0"})
    is_local = url.startswith(("http://127.0.0.1", "http://localhost"))
    open_fn = _LOCAL_OPENER.open if is_local else urllib.request.urlopen
    try:
        with open_fn(req, timeout=timeout) as resp:
            if 200 <= resp.status < 300:
                return json.loads(resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace"))
    except Exception:
        return None
    return None


def http_probe_headers(
    url: str,
    timeout: float = 8.0,
    follow_redirects: bool = True,
) -> tuple[int | None, dict[str, str], str | None]:
    is_local = url.startswith(("http://127.0.0.1", "http://localhost"))
    if is_local:
        open_fn = _LOCAL_OPENER.open if follow_redirects else _LOCAL_NO_REDIRECT_OPENER.open
    else:
        open_fn = urllib.request.urlopen if follow_redirects else _NO_REDIRECT_OPENER.open
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "HeelerSecurityUpdater/1.0"})
    head_err: Exception | None = None
    try:
        with open_fn(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, None
    except urllib.error.HTTPError as e:
        if e.code not in (405, 501):
            hdrs = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
            return e.code, hdrs, None
        head_err = e
    except Exception as e:
        head_err = e

    # Fallback to GET if HEAD is disallowed (405/501) or closed at transport layer
    try:
        req_g = urllib.request.Request(url, method="GET", headers={"User-Agent": "HeelerSecurityUpdater/1.0"})
        with open_fn(req_g, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, None
    except urllib.error.HTTPError as ge:
        hdrs = {k.lower(): v for k, v in (ge.headers.items() if ge.headers else [])}
        return ge.code, hdrs, None
    except Exception as ge:
        return None, {}, f"{type(head_err).__name__}: {ge}"


def is_severe_weather_active() -> tuple[bool, list[str]]:
    data = http_get_json("http://127.0.0.1:8000/api/alerts", timeout=8.0)
    if data is None:
        return False, []
    alerts = data if isinstance(data, list) else data.get("alerts") or data.get("features") or []
    matched: list[str] = []
    for item in alerts:
        if not isinstance(item, dict):
            continue
        props = item.get("properties") if isinstance(item.get("properties"), dict) else item
        event = str(props.get("event") or "").strip()
        event_lc = event.lower()
        if not any(kw in event_lc for kw in SEVERE_EVENT_KEYWORDS):
            continue
        area = str(props.get("area_desc") or props.get("areaDesc") or "").lower()
        in_ar = bool(
            props.get("in_arkansas")
            or ", ar" in area
            or area.endswith(" ar")
            or "arkansas" in area
            or not area
        )
        if in_ar:
            matched.append(event)
    unique_matched = sorted(set(matched))
    return bool(unique_matched), unique_matched


def _parse_ver_tuple(ver: str) -> tuple[int, ...] | None:
    s = str(ver).strip().lstrip("vV")
    # Reject prerelease/dev/post tags so automated patching only chooses stable releases
    if not s or not re.fullmatch(r"\d+(?:\.\d+)*", s):
        return None
    return tuple(int(part) for part in s.split("."))


def _parse_ver_prefix(ver: str) -> tuple[int, ...] | None:
    m = re.match(r"^\s*v?(\d+(?:\.\d+)*)", str(ver).strip())
    if not m:
        return None
    return tuple(int(part) for part in m.group(1).split("."))


def parse_major(ver: str) -> str | None:
    m = re.match(r"^\s*v?(\d+)", str(ver).strip())
    return m.group(1) if m else None


def pick_same_major_fix(old_ver: str, fix_versions: list[str]) -> str | None:
    old_t = _parse_ver_tuple(old_ver)
    old_prefix = old_t or _parse_ver_prefix(old_ver)
    if not old_prefix:
        return None
    old_maj = old_prefix[0]
    old_lc = str(old_ver).strip().lower()
    is_prerelease = old_t is None and bool(re.search(r"(?:a|b|rc|dev)\d*", old_lc)) and ".post" not in old_lc
    candidates: list[tuple[tuple[int, ...], str]] = []
    for fv in fix_versions:
        fv_s = str(fv).strip()
        fv_t = _parse_ver_tuple(fv_s)
        if not fv_t or fv_t[0] != old_maj:
            continue
        if old_t is not None:
            if fv_t <= old_t:
                continue
        elif is_prerelease:
            if fv_t < old_prefix:
                continue
        else:
            if fv_t <= old_prefix:
                continue
        candidates.append((fv_t, fv_s))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def wait_for_http_ok(url: str, timeout_sec: int = 30) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        code, _, _ = http_probe_headers(url, timeout=4.0)
        if code is not None and 200 <= code < 300:
            return True
        time.sleep(1.5)
    return False


# ---------------------------------------------------------------------------
# Layer 1: Rust crates (cargo audit)
# ---------------------------------------------------------------------------
def _parse_cargo_audit_json(raw: str) -> tuple[list[dict[str, Any]], int]:
    if not raw.strip():
        return [], 0
    doc = json.loads(raw)
    vulns_out: list[dict[str, Any]] = []
    vuln_list = ((doc.get("vulnerabilities") or {}).get("list")) or []
    for item in vuln_list:
        adv = item.get("advisory") or {}
        pkg = item.get("package") or {}
        patched = ((item.get("versions") or {}).get("patched")) or []
        vulns_out.append(
            {
                "id": adv.get("id", "unknown"),
                "title": adv.get("title", ""),
                "package": pkg.get("name", ""),
                "version": pkg.get("version", ""),
                "patched": patched,
                "cvss": adv.get("cvss"),
            }
        )
    warnings_obj = doc.get("warnings") or {}
    warning_count = 0
    if isinstance(warnings_obj, dict):
        for v in warnings_obj.values():
            if isinstance(v, list):
                warning_count += len(v)
    return vulns_out, warning_count


def audit_and_patch_rust(apply: bool, restarts_deferred: bool) -> dict[str, Any]:
    cargo = which_tool("cargo")
    cargo_audit = which_tool("cargo-audit")
    if not cargo or not cargo_audit:
        return {
            "status": "error",
            "error": "cargo or cargo-audit missing",
            "projects": {},
        }

    projects = [
        ("backend-rs", REPO_ROOT / "backend-rs", True),
        ("desktop-tauri", REPO_ROOT / "desktop" / "src-tauri", False),
    ]
    results: dict[str, Any] = {}
    any_vulns = 0
    any_patched = 0
    any_rollback = False
    any_error = False
    desktop_rebuild_recommended = False

    for label, proj_dir, is_service in projects:
        lock_path = proj_dir / "Cargo.lock"
        if not lock_path.exists():
            results[label] = {"status": "skipped", "reason": "Cargo.lock missing"}
            continue
        try:
            proc = run_cmd([cargo_audit, "audit", "--file", str(lock_path), "--json"], cwd=proj_dir, timeout=180)
        except (subprocess.TimeoutExpired, OSError) as e:
            results[label] = {"status": "error", "error": f"cargo-audit execution failed: {e}"}
            any_error = True
            continue
        if proc.returncode != 0 and not proc.stdout.strip():
            results[label] = {
                "status": "error",
                "error": f"cargo-audit exited {proc.returncode} with empty stdout",
                "stderr_tail": (proc.stderr or "")[-400:],
            }
            any_error = True
            continue
        try:
            vulns, warnings = _parse_cargo_audit_json(proc.stdout)
        except Exception as e:
            results[label] = {
                "status": "error",
                "error": f"Failed to parse cargo-audit JSON: {e}",
                "stderr_tail": (proc.stderr or "")[-400:],
            }
            any_error = True
            continue

        entry: dict[str, Any] = {
            "status": "ok" if not vulns else "vulnerable",
            "vuln_count": len(vulns),
            "warning_count": warnings,
            "vulnerabilities": vulns[:25],
            "patched_packages": [],
            "rollback": False,
            "restarted": False,
        }

        patchable_specs = sorted(
            {(v["package"], str(v.get("version") or "").strip()) for v in vulns if v.get("package") and v.get("patched")}
        )
        if apply and patchable_specs:
            orig_lock = lock_path.read_bytes()
            updated_pkgs: list[str] = []
            try:
                for pkg, ver in patchable_specs:
                    spec = f"{pkg}@{ver}" if ver else pkg
                    up = run_cmd([cargo, "update", "-p", spec], cwd=proj_dir, timeout=240)
                    if up.returncode != 0 and ver:
                        up = run_cmd([cargo, "update", "-p", pkg], cwd=proj_dir, timeout=240)
                    if up.returncode == 0:
                        updated_pkgs.append(spec)
                if lock_path.read_bytes() != orig_lock:
                    if is_service:
                        t_proc = run_cmd([cargo, "test"], cwd=proj_dir, timeout=600)
                        b_proc = run_cmd([cargo, "build", "--release"], cwd=proj_dir, timeout=900) if t_proc.returncode == 0 else None
                        ok = t_proc.returncode == 0 and b_proc is not None and b_proc.returncode == 0
                    else:
                        c_proc = run_cmd([cargo, "check"], cwd=proj_dir, timeout=600)
                        ok = c_proc.returncode == 0

                    if not ok:
                        lock_path.write_bytes(orig_lock)
                        entry["rollback"] = True
                        entry["status"] = "rollback"
                        any_rollback = True
                    else:
                        re_proc = run_cmd([cargo_audit, "audit", "--file", str(lock_path), "--json"], cwd=proj_dir, timeout=180)
                        try:
                            after_vulns, after_warn = _parse_cargo_audit_json(re_proc.stdout)
                        except Exception:
                            after_vulns, after_warn = vulns, warnings
                        entry["patched_packages"] = updated_pkgs
                        entry["after_vuln_count"] = len(after_vulns)
                        entry["warning_count"] = after_warn
                        entry["status"] = "patched" if len(after_vulns) < len(vulns) else "vulnerable"
                        if len(after_vulns) < len(vulns):
                            any_patched += len(vulns) - len(after_vulns)
                        vulns = after_vulns
                        if is_service:
                            if not restarts_deferred:
                                r_proc = run_cmd(["systemctl", "--user", "restart", "heeler-weather.service"], timeout=45)
                                entry["restarted"] = r_proc.returncode == 0 and wait_for_http_ok("http://127.0.0.1:8000/api/health", 25)
                                if not entry["restarted"]:
                                    entry["restart_failed"] = True
                            else:
                                entry["restart_deferred_for_storm"] = True
                        else:
                            desktop_rebuild_recommended = True
            except (subprocess.TimeoutExpired, OSError, _GracefulTerminate) as exc:
                lock_path.write_bytes(orig_lock)
                entry["rollback"] = True
                entry["status"] = "rollback"
                entry["error"] = f"Rust patch/test timed out or failed: {exc}"
                any_rollback = True
                if isinstance(exc, _GracefulTerminate):
                    raise

        any_vulns += len(vulns)
        results[label] = entry

    return {
        "status": "rollback" if any_rollback else ("error" if any_error else ("vulnerable" if any_vulns else "ok")),
        "total_vulns": any_vulns,
        "patched_count": any_patched,
        "desktop_rebuild_recommended": desktop_rebuild_recommended,
        "projects": results,
    }


# ---------------------------------------------------------------------------
# Layer 2: JS dependencies (pnpm audit)
# ---------------------------------------------------------------------------
def _parse_pnpm_audit_json(raw: str) -> tuple[dict[str, int], list[dict[str, Any]]]:
    counts = {"critical": 0, "high": 0, "moderate": 0, "low": 0, "info": 0}
    items: list[dict[str, Any]] = []
    if not raw.strip():
        return counts, items
    doc = json.loads(raw)
    meta_v = ((doc.get("metadata") or {}).get("vulnerabilities")) or {}
    if isinstance(meta_v, dict):
        for sev in counts:
            val = meta_v.get(sev, 0)
            if isinstance(val, int):
                counts[sev] = val

    advisories = doc.get("advisories") or {}
    if isinstance(advisories, dict):
        for adv_id, adv in advisories.items():
            if not isinstance(adv, dict):
                continue
            sev = str(adv.get("severity") or "low").lower()
            items.append(
                {
                    "id": str(adv.get("github_advisory_id") or adv_id),
                    "module": str(adv.get("module_name") or ""),
                    "severity": sev,
                    "title": str(adv.get("title") or ""),
                    "patched_versions": str(adv.get("patched_versions") or ""),
                }
            )
    return counts, items


def audit_and_patch_js(apply: bool, restarts_deferred: bool = False) -> dict[str, Any]:
    pnpm = which_tool("pnpm")
    if not pnpm:
        return {"status": "error", "error": "pnpm missing", "projects": {}}

    projects = [
        ("frontend", REPO_ROOT / "frontend", True),
        ("desktop", REPO_ROOT / "desktop", False),
    ]
    results: dict[str, Any] = {}
    total_vulns = 0
    total_high_crit = 0
    patched_count = 0
    any_rollback = False
    any_error = False
    git_push_recommended = False

    for label, proj_dir, build_check in projects:
        lock_file = proj_dir / "pnpm-lock.yaml"
        pkg_file = proj_dir / "package.json"
        if not lock_file.exists():
            results[label] = {"status": "skipped", "reason": "pnpm-lock.yaml missing"}
            continue
        try:
            proc = run_cmd([pnpm, "audit", "--json"], cwd=proj_dir, timeout=180)
        except (subprocess.TimeoutExpired, OSError) as e:
            results[label] = {"status": "error", "error": f"pnpm audit execution failed: {e}"}
            any_error = True
            continue
        if proc.returncode != 0 and not proc.stdout.strip():
            results[label] = {
                "status": "error",
                "error": f"pnpm audit exited {proc.returncode} with empty stdout",
                "stderr_tail": (proc.stderr or "")[-400:],
            }
            any_error = True
            continue
        try:
            counts, items = _parse_pnpm_audit_json(proc.stdout)
        except Exception as e:
            results[label] = {
                "status": "error",
                "error": f"Failed to parse pnpm audit JSON: {e}",
                "stderr_tail": (proc.stderr or "")[-400:],
            }
            any_error = True
            continue

        high_crit = counts["critical"] + counts["high"]
        entry: dict[str, Any] = {
            "status": "ok" if sum(counts.values()) == 0 else "vulnerable",
            "counts": counts,
            "vulnerabilities": items[:25],
            "rollback": False,
            "patched": False,
        }

        if apply and high_crit > 0 and build_check:
            if restarts_deferred:
                entry["deferred_for_storm"] = True
                entry["status"] = "deferred_for_storm"
            else:
                ws_file = proj_dir / "pnpm-workspace.yaml"
                ws_existed = ws_file.exists()
                orig_ws = ws_file.read_bytes() if ws_existed else None
                orig_lock = lock_file.read_bytes()
                orig_pkg = pkg_file.read_bytes()
                tsc = proj_dir / "node_modules" / ".bin" / "tsc"
                vite = proj_dir / "node_modules" / ".bin" / "vite"

                def _restore_js_files() -> None:
                    lock_file.write_bytes(orig_lock)
                    pkg_file.write_bytes(orig_pkg)
                    if ws_existed and orig_ws is not None:
                        ws_file.write_bytes(orig_ws)
                    elif not ws_existed and ws_file.exists():
                        try:
                            ws_file.unlink()
                        except OSError:
                            pass

                try:
                    # Prefer pnpm audit --fix update so pnpm 12 doesn't unnecessarily mutate pnpm-workspace.yaml overrides
                    fix_proc = run_cmd([pnpm, "audit", "--fix", "update"], cwd=proj_dir, timeout=240)
                    if fix_proc.returncode != 0:
                        fix_proc = run_cmd([pnpm, "audit", "--fix"], cwd=proj_dir, timeout=240)
                    if fix_proc.returncode != 0:
                        run_cmd([pnpm, "update"], cwd=proj_dir, timeout=240)
                    tsc_ok = (run_cmd([str(tsc), "--noEmit"], cwd=proj_dir, timeout=180).returncode == 0) if tsc.exists() else True
                    vite_ok = (run_cmd([str(vite), "build"], cwd=proj_dir, timeout=240).returncode == 0) if (tsc_ok and vite.exists()) else False
                    if not (tsc_ok and vite_ok):
                        _restore_js_files()
                        run_cmd([pnpm, "install", "--frozen-lockfile"], cwd=proj_dir, timeout=180)
                        if vite.exists():
                            run_cmd([str(vite), "build"], cwd=proj_dir, timeout=240)
                        entry["rollback"] = True
                        entry["status"] = "rollback"
                        any_rollback = True
                    else:
                        re_proc = run_cmd([pnpm, "audit", "--json"], cwd=proj_dir, timeout=180)
                        try:
                            new_counts, new_items = _parse_pnpm_audit_json(re_proc.stdout)
                        except Exception:
                            new_counts, new_items = counts, items
                        new_hc = new_counts["critical"] + new_counts["high"]
                        if new_hc < high_crit:
                            patched_count += high_crit - new_hc
                            entry["patched"] = True
                            git_push_recommended = True
                        counts, items = new_counts, new_items
                        high_crit = new_hc
                        entry["counts"] = counts
                        entry["vulnerabilities"] = items[:25]
                        entry["status"] = "ok" if sum(counts.values()) == 0 else "patched" if entry["patched"] else "vulnerable"
                except (subprocess.TimeoutExpired, OSError, _GracefulTerminate) as exc:
                    _restore_js_files()
                    try:
                        run_cmd([pnpm, "install", "--frozen-lockfile"], cwd=proj_dir, timeout=180)
                        if vite.exists():
                            run_cmd([str(vite), "build"], cwd=proj_dir, timeout=240)
                    except Exception:
                        pass
                    entry["rollback"] = True
                    entry["status"] = "rollback"
                    entry["error"] = f"JS patch/build timed out or failed: {exc}"
                    any_rollback = True
                    if isinstance(exc, _GracefulTerminate):
                        raise

        total_vulns += sum(counts.values())
        total_high_crit += high_crit
        results[label] = entry

    return {
        "status": "rollback" if any_rollback else ("error" if any_error else ("vulnerable" if total_vulns else "ok")),
        "total_vulns": total_vulns,
        "high_critical_vulns": total_high_crit,
        "patched_count": patched_count,
        "git_push_recommended": git_push_recommended,
        "projects": results,
    }


# ---------------------------------------------------------------------------
# Layer 3: Python virtualenvs (uv + pip-audit)
# ---------------------------------------------------------------------------
def _py_compile_dirs(py_bin: Path, dirs: list[Path]) -> bool:
    files: list[str] = []
    for d in dirs:
        if d.exists():
            for p in sorted(d.glob("*.py")):
                files.append(str(p))
    if not files:
        return True
    proc = run_cmd([str(py_bin), "-m", "py_compile", *files], timeout=120)
    return proc.returncode == 0


def _freeze_clean_requirements(uv_bin: str, py_bin: Path) -> str:
    proc = run_cmd([uv_bin, "pip", "freeze", "--python", str(py_bin)], timeout=90)
    if proc.returncode != 0:
        raise RuntimeError(f"uv pip freeze failed: {(proc.stderr or '')[-300:]}")
    clean_lines: list[str] = []
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-e ") or " @ " in line:
            continue
        # Strip PEP 440 local build tags (e.g. torch==2.6.0+cu124 -> torch==2.6.0) so pip-audit resolves PyPI cleanly
        if "==" in line and "+" in line:
            pkg_part, ver_part = line.split("==", 1)
            ver_part = ver_part.split("+", 1)[0].strip()
            if ver_part:
                line = f"{pkg_part}=={ver_part}"
        clean_lines.append(line)
    return "\n".join(clean_lines) + "\n"


def _parse_pip_audit_json(raw: str) -> list[dict[str, Any]]:
    if not raw.strip():
        return []
    doc = json.loads(raw)
    deps = doc.get("dependencies") if isinstance(doc, dict) else doc
    vulns: list[dict[str, Any]] = []
    if not isinstance(deps, list):
        return vulns
    for dep in deps:
        if not isinstance(dep, dict):
            continue
        dv = dep.get("vulns") or []
        if not dv:
            continue
        name = str(dep.get("name") or "")
        ver = str(dep.get("version") or "")
        for v in dv:
            if not isinstance(v, dict):
                continue
            vulns.append(
                {
                    "package": name,
                    "version": ver,
                    "id": str(v.get("id") or "unknown"),
                    "fix_versions": [str(fv) for fv in (v.get("fix_versions") or [])],
                    "description": str(v.get("description") or "")[:200],
                }
            )
    return vulns


def _py_import_smoke_test(py_bin: Path, label: str) -> bool:
    code = (
        "import numpy, PIL; import requests"
        if label == "backend"
        else "import numpy"
    )
    proc = run_cmd([str(py_bin), "-c", code], timeout=45)
    return proc.returncode == 0


def _freeze_raw_non_gpu_map(uv_bin: str, py_bin: Path) -> dict[str, str]:
    """Snapshot exact raw pinned non-GPU package specs (never touches torch/nvidia/triton/+cu124 wheels)."""
    proc = run_cmd([uv_bin, "pip", "freeze", "--python", str(py_bin)], timeout=90)
    if proc.returncode != 0:
        raise RuntimeError(f"uv pip freeze failed: {(proc.stderr or '')[-300:]}")
    snap: dict[str, str] = {}
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-e ") or " @ " in line or "==" not in line:
            continue
        pkg_name = line.split("==", 1)[0].strip().lower()
        if any(pkg_name.startswith(pfx) for pfx in GPU_SKIP_PREFIXES):
            continue
        snap[pkg_name] = line
    return snap


def _rollback_non_gpu_diff(uv_bin: str, py_bin: Path, before_map: dict[str, str], fallback_spec: str) -> None:
    """Restore ONLY non-GPU packages that changed during a single failed patch iteration."""
    try:
        after_map = _freeze_raw_non_gpu_map(uv_bin, py_bin)
        restore_specs = [spec for pkg_k, spec in before_map.items() if after_map.get(pkg_k) != spec]
        remove_pkgs = [pkg_k for pkg_k in after_map if pkg_k not in before_map]
        if restore_specs:
            run_cmd([uv_bin, "pip", "install", "--python", str(py_bin), "--no-deps", *restore_specs], timeout=240)
        if remove_pkgs:
            run_cmd([uv_bin, "pip", "uninstall", "--python", str(py_bin), *remove_pkgs], timeout=120)
        if not restore_specs and not remove_pkgs:
            run_cmd([uv_bin, "pip", "install", "--python", str(py_bin), "--no-deps", fallback_spec], timeout=180)
    except Exception:
        try:
            run_cmd([uv_bin, "pip", "install", "--python", str(py_bin), "--no-deps", fallback_spec], timeout=180)
        except Exception:
            pass


def audit_and_patch_python(apply: bool, restarts_deferred: bool = False) -> dict[str, Any]:
    uv_bin = which_tool("uv")
    pip_audit = which_tool("pip-audit")
    if not uv_bin or not pip_audit:
        return {"status": "error", "error": "uv or pip-audit missing", "venvs": {}}

    venvs = [
        ("backend", REPO_ROOT / "backend" / ".venv" / "bin" / "python", [REPO_ROOT / "backend", REPO_ROOT / "infra" / "scripts"]),
        ("training", REPO_ROOT / "training" / ".venv" / "bin" / "python", [REPO_ROOT / "training" / "scripts"]),
    ]
    results: dict[str, Any] = {}
    total_vulns = 0
    total_patched = 0
    any_rollback = False
    any_error = False

    for label, py_bin, check_dirs in venvs:
        if not py_bin.exists():
            results[label] = {"status": "skipped", "reason": "venv python missing"}
            continue
        tmp_req: Path | None = None
        req_text = ""
        try:
            req_text = _freeze_clean_requirements(uv_bin, py_bin)
            fd, tmp_name = tempfile.mkstemp(prefix=f"heeler_req_{label}_", suffix=".txt", dir=str(DATA_DIR))
            os.fchmod(fd, 0o600)
            tmp_req = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(req_text)
            proc = run_cmd([pip_audit, "-r", str(tmp_req), "--no-deps", "--format", "json"], timeout=240)
            if proc.returncode != 0 and not proc.stdout.strip():
                raise RuntimeError(f"pip-audit exited {proc.returncode} with empty stdout: {(proc.stderr or '')[-300:]}")
            vulns = _parse_pip_audit_json(proc.stdout)
        except Exception as e:
            results[label] = {"status": "error", "error": str(e)}
            any_error = True
            if tmp_req and tmp_req.exists():
                try:
                    tmp_req.unlink()
                except OSError:
                    pass
            continue

        patched_pkgs: list[dict[str, str]] = []
        skipped_gpu_or_major: list[str] = []
        rolled_back: list[str] = []
        deferred_for_storm = False

        try:
            if apply and vulns and restarts_deferred:
                deferred_for_storm = True
            elif apply and vulns:
                by_pkg: dict[str, dict[str, Any]] = {}
                for v in vulns:
                    k = v["package"].lower()
                    if k not in by_pkg:
                        by_pkg[k] = {"name": v["package"], "version": v["version"], "fixes": []}
                    by_pkg[k]["fixes"].extend(v["fix_versions"])

                for k, info in sorted(by_pkg.items()):
                    if any(k.startswith(pfx) for pfx in GPU_SKIP_PREFIXES):
                        skipped_gpu_or_major.append(f"{info['name']}=={info['version']} (GPU-protected)")
                        continue
                    target_fix = pick_same_major_fix(info["version"], sorted(set(info["fixes"])))
                    if not target_fix:
                        skipped_gpu_or_major.append(f"{info['name']}=={info['version']} (no same-major fix)")
                        continue
                    before_map = _freeze_raw_non_gpu_map(uv_bin, py_bin)
                    fallback_spec = before_map.get(k, f"{info['name']}=={info['version']}")
                    try:
                        inst = run_cmd(
                            [uv_bin, "pip", "install", "--python", str(py_bin), f"{info['name']}=={target_fix}"],
                            timeout=180,
                        )
                        if inst.returncode != 0:
                            _rollback_non_gpu_diff(uv_bin, py_bin, before_map, fallback_spec)
                            rolled_back.append(f"{info['name']} (install failed)")
                            any_rollback = True
                            continue
                        compile_ok = _py_compile_dirs(py_bin, check_dirs)
                        smoke_ok = compile_ok and _py_import_smoke_test(py_bin, label)
                        if not smoke_ok:
                            _rollback_non_gpu_diff(uv_bin, py_bin, before_map, fallback_spec)
                            rolled_back.append(f"{info['name']} ({'smoke' if compile_ok else 'py_compile'} rollback)")
                            any_rollback = True
                        else:
                            patched_pkgs.append({"package": info["name"], "from": info["version"], "to": target_fix})
                    except (subprocess.TimeoutExpired, OSError, _GracefulTerminate) as exc:
                        _rollback_non_gpu_diff(uv_bin, py_bin, before_map, fallback_spec)
                        rolled_back.append(f"{info['name']} (timeout/error rollback: {exc})")
                        any_rollback = True
                        if isinstance(exc, _GracefulTerminate):
                            raise

                if patched_pkgs:
                    total_patched += len(patched_pkgs)
                    # Re-audit after patching
                    tmp_req2: Path | None = None
                    try:
                        req_text2 = _freeze_clean_requirements(uv_bin, py_bin)
                        fd2, tmp_name2 = tempfile.mkstemp(prefix=f"heeler_req_{label}_post_", suffix=".txt", dir=str(DATA_DIR))
                        os.fchmod(fd2, 0o600)
                        tmp_req2 = Path(tmp_name2)
                        with os.fdopen(fd2, "w", encoding="utf-8") as fh:
                            fh.write(req_text2)
                        re_proc = run_cmd([pip_audit, "-r", str(tmp_req2), "--no-deps", "--format", "json"], timeout=240)
                        if re_proc.returncode == 0 or re_proc.stdout.strip():
                            vulns = _parse_pip_audit_json(re_proc.stdout)
                    except Exception:
                        pass
                    finally:
                        if tmp_req2 and tmp_req2.exists():
                            try:
                                tmp_req2.unlink()
                            except OSError:
                                pass
        finally:
            if tmp_req and tmp_req.exists():
                try:
                    tmp_req.unlink()
                except OSError:
                    pass

        total_vulns += len(vulns)
        results[label] = {
            "status": "deferred_for_storm" if deferred_for_storm else ("rollback" if rolled_back else ("vulnerable" if vulns else "ok")),
            "vuln_count": len(vulns),
            "vulnerabilities": vulns[:30],
            "patched": patched_pkgs,
            "skipped": skipped_gpu_or_major,
            "rolled_back": rolled_back,
            "deferred_for_storm": deferred_for_storm,
        }

    return {
        "status": "rollback" if any_rollback else ("error" if any_error else ("vulnerable" if total_vulns else "ok")),
        "total_vulns": total_vulns,
        "patched_count": total_patched,
        "venvs": results,
    }


# ---------------------------------------------------------------------------
# Layer 4: Ollama container images (podman)
# ---------------------------------------------------------------------------
def check_and_update_ollama(apply: bool, skip: bool, restarts_deferred: bool) -> dict[str, Any]:
    if skip:
        return {"status": "skipped"}
    podman = which_tool("podman")
    if not podman:
        return {"status": "error", "error": "podman missing"}

    image_ref = "docker.io/ollama/ollama:latest"
    cur_proc = run_cmd([podman, "images", "--noheading", "--format", "{{.ID}}", image_ref], timeout=30)
    old_id = cur_proc.stdout.strip().splitlines()[0] if cur_proc.stdout.strip() else ""
    result: dict[str, Any] = {
        "status": "ok",
        "image": image_ref,
        "image_id": old_id,
        "updated": False,
        "restarted_services": [],
    }
    if not apply:
        return result
    if restarts_deferred:
        result["status"] = "deferred_for_storm"
        return result

    try:
        pull_proc = run_cmd([podman, "pull", "--quiet", image_ref], timeout=300)
        if pull_proc.returncode != 0:
            result["status"] = "error"
            result["error"] = (pull_proc.stderr or "podman pull failed")[-300:]
            return result

        new_proc = run_cmd([podman, "images", "--noheading", "--format", "{{.ID}}", image_ref], timeout=30)
        new_id = new_proc.stdout.strip().splitlines()[0] if new_proc.stdout.strip() else ""
        result["new_image_id"] = new_id
        if new_id and new_id != old_id:
            svc_ports = [("ollama.service", 11434), ("ollama-aux.service", 11435)]
            restarted_ports: list[tuple[str, int]] = []
            for svc, port in svc_ports:
                active_chk = run_cmd(["systemctl", "--user", "is-active", svc], timeout=15)
                if active_chk.stdout.strip() == "active":
                    run_cmd(["systemctl", "--user", "restart", svc], timeout=60)
                    result["restarted_services"].append(svc)
                    restarted_ports.append((svc, port))
            failed_ports = [
                f"{svc}(:{port})"
                for svc, port in restarted_ports
                if not wait_for_http_ok(f"http://127.0.0.1:{port}/api/tags", 45)
            ]
            ok = not failed_ports
            result["health_ok"] = ok
            result["updated"] = ok
            result["image_id"] = new_id if ok else old_id
            if ok:
                run_cmd([podman, "image", "prune", "-f"], timeout=60)
            else:
                # Roll back tag to previous working Ollama image and restart affected services
                if old_id:
                    run_cmd([podman, "tag", old_id, image_ref], timeout=30)
                    for svc, _port in restarted_ports:
                        run_cmd(["systemctl", "--user", "restart", svc], timeout=60)
                    result["rollback"] = True
                result["status"] = "error"
                result["error"] = f"Ollama failed /api/tags health check after restart ({', '.join(failed_ports)})"
    except (subprocess.TimeoutExpired, OSError) as exc:
        result["status"] = "error"
        result["error"] = f"Ollama pull/restart timed out or failed: {exc}"
    return result


# ---------------------------------------------------------------------------
# Layer 5: Host Fedora 45 OS & cloudflared RPM security advisories
# ---------------------------------------------------------------------------
def check_host_os() -> dict[str, Any]:
    dnf = which_tool("dnf")
    pending_pkgs: list[str] = []
    source = "none"
    def _parse_dnf_upgrades(p: subprocess.CompletedProcess[str] | None) -> list[str]:
        # dnf check-upgrade exits 100 ONLY when upgrades exist; exit 0 means 0 updates
        # (even if dnf5 prints "No security updates needed...").
        if not p or p.returncode != 100:
            return []
        pkgs: list[str] = []
        for ln in p.stdout.splitlines():
            ln_s = ln.strip()
            if not ln_s or ln_s.startswith(("Last metadata", "Obsoleting", "Security:", "No ")):
                continue
            parts = ln_s.split()
            if len(parts) >= 3 and re.match(r"^[A-Za-z0-9._+-]+\.(?:x86_64|noarch|i686|aarch64)$", parts[0]):
                pkgs.append(parts[0])
        return pkgs

    if dnf:
        proc = None
        try:
            proc = run_cmd([dnf, "check-upgrade", "--security", "-q"], timeout=30)
            source = "live"
        except subprocess.TimeoutExpired:
            proc = run_cmd([dnf, "check-upgrade", "--security", "-q", "--cacheonly"], timeout=30)
            source = "cacheonly"
        if proc and proc.returncode in (0, 100):
            pending_pkgs = _parse_dnf_upgrades(proc)
        elif proc:
            # Fallback to cacheonly if network/mirror errored
            c_proc = run_cmd([dnf, "check-upgrade", "--security", "-q", "--cacheonly"], timeout=30)
            source = "cacheonly_fallback"
            pending_pkgs = _parse_dnf_upgrades(c_proc)

    kernel_pending = any(p.startswith("kernel") for p in pending_pkgs)
    running_kernel = os.uname().release
    rpm_k = run_cmd(["rpm", "-q", "--last", "kernel-core"], timeout=15)
    newest_kernel = ""
    if rpm_k.returncode == 0 and rpm_k.stdout.strip():
        first_tok = rpm_k.stdout.strip().splitlines()[0].split()[0]
        newest_kernel = first_tok.removeprefix("kernel-core-")
    reboot_required = bool(newest_kernel and newest_kernel != running_kernel)

    auto_timer_enabled = False
    for timer_name in ("dnf5-automatic.timer", "dnf-automatic.timer"):
        chk = run_cmd(["systemctl", "is-enabled", timer_name], timeout=10)
        if chk.stdout.strip() == "enabled":
            auto_timer_enabled = True
            break

    cf_bin = which_tool("cloudflared")
    cf_ver = ""
    if cf_bin:
        cf_p = run_cmd([cf_bin, "--version"], timeout=10)
        cf_ver = (cf_p.stdout or cf_p.stderr).strip().splitlines()[0] if (cf_p.stdout or cf_p.stderr).strip() else ""

    return {
        "source": source,
        "pending_security_count": len(pending_pkgs),
        "pending_security_packages": pending_pkgs[:25],
        "kernel_update_pending": kernel_pending,
        "running_kernel": running_kernel,
        "newest_installed_kernel": newest_kernel,
        "reboot_required": reboot_required,
        "dnf_automatic_enabled": auto_timer_enabled,
        "cloudflared_version": cf_ver,
    }


# ---------------------------------------------------------------------------
# Layer 6: Live security posture self-check
# ---------------------------------------------------------------------------
REQUIRED_WEB_HEADERS = (
    "strict-transport-security",
    "content-security-policy",
    "x-frame-options",
    "x-content-type-options",
    "referrer-policy",
)


def check_live_posture() -> dict[str, Any]:
    web_code, web_hdrs, web_err = http_probe_headers("https://heelerwn.com/", timeout=8.0)
    missing_web = [h for h in REQUIRED_WEB_HEADERS if h not in web_hdrs] if web_code else list(REQUIRED_WEB_HEADERS)

    local_code, local_hdrs, local_err = http_probe_headers("http://127.0.0.1:8000/", timeout=6.0)
    local_required = ("x-frame-options", "x-content-type-options", "referrer-policy")
    missing_local = [h for h in local_required if h not in local_hdrs] if local_code else list(local_required)

    origin_code, _, origin_err = http_probe_headers("https://origin.heelerwn.com/api/health", timeout=6.0, follow_redirects=False)
    origin_publicly_exposed = bool(origin_code is not None and 200 <= origin_code < 300)

    failover_code, _, failover_err = http_probe_headers("https://failover.heelerwn.com/api/health", timeout=6.0, follow_redirects=False)
    failover_publicly_exposed = bool(failover_code is not None and 200 <= failover_code < 300)

    monitor_origin_code, _, mon_orig_err = http_probe_headers("https://monitor-origin.heelerwn.com/", timeout=6.0, follow_redirects=False)
    monitor_origin_publicly_exposed = bool(monitor_origin_code is not None and 200 <= monitor_origin_code < 300)

    monitor_k1_code, _, mon_k1_err = http_probe_headers("https://monitor-k1.heelerwn.com/", timeout=6.0, follow_redirects=False)
    monitor_k1_publicly_exposed = bool(monitor_k1_code is not None and 200 <= monitor_k1_code < 300)

    origin_probe_errors = [
        f"{name}: {err}"
        for name, code, err in (
            ("origin.heelerwn.com", origin_code, origin_err),
            ("failover.heelerwn.com", failover_code, failover_err),
            ("monitor-origin.heelerwn.com", monitor_origin_code, mon_orig_err),
            ("monitor-k1.heelerwn.com", monitor_k1_code, mon_k1_err),
        )
        if code is None
    ]
    origin_waf_unexpected = [
        f"{name}: HTTP {code}"
        for name, code in (
            ("origin.heelerwn.com", origin_code),
            ("failover.heelerwn.com", failover_code),
            ("monitor-origin.heelerwn.com", monitor_origin_code),
            ("monitor-k1.heelerwn.com", monitor_k1_code),
        )
        if code is not None and code != 403
    ]

    cfg_dir = HOME / ".config" / "heeler-weather"
    perm_paths = [
        cfg_dir,
        DATA_DIR,
        cfg_dir / "origin-secret.env",
        cfg_dir / "admin.token",
        cfg_dir / "facebook.env",
        cfg_dir / "cloudflared.env",
        cfg_dir / "monitor-cf.env",
        cfg_dir / "monitor_push_subs.json",
        DATA_DIR / "vapid_keys.json",
        DATA_DIR / "heeler_cache.db",
        DATA_DIR / "heeler_cache.db-wal",
        DATA_DIR / "heeler_cache.db-shm",
    ]
    perm_failures: list[str] = []
    for p in perm_paths:
        if not p.exists():
            continue
        mode = stat.S_IMODE(p.lstat().st_mode)
        if mode & 0o077 != 0:
            perm_failures.append(f"{p} (mode {oct(mode)})")

    return {
        "public_web_status": web_code,
        "public_web_error": web_err,
        "public_web_missing_headers": missing_web,
        "local_root_status": local_code,
        "local_root_error": local_err,
        "local_root_missing_headers": missing_local,
        "origin_health_status": origin_code,
        "origin_publicly_exposed": origin_publicly_exposed,
        "failover_origin_health_status": failover_code,
        "failover_origin_publicly_exposed": failover_publicly_exposed,
        "monitor_origin_status": monitor_origin_code,
        "monitor_origin_publicly_exposed": monitor_origin_publicly_exposed,
        "monitor_k1_status": monitor_k1_code,
        "monitor_k1_publicly_exposed": monitor_k1_publicly_exposed,
        "origin_probe_errors": origin_probe_errors,
        "origin_waf_unexpected": origin_waf_unexpected,
        "permission_failures": perm_failures,
    }


def send_monitor_push(title: str, body: str, tag: str, critical: bool) -> dict[str, int]:
    if not PUSH_SUBS_FILE.exists() or not BACKEND_BIN.exists():
        return {"delivered": 0, "failed": 0, "gone": 0}
    try:
        subs = json.loads(PUSH_SUBS_FILE.read_text(encoding="utf-8"))
        if not isinstance(subs, list):
            return {"delivered": 0, "failed": 0, "gone": 0}
    except Exception:
        return {"delivered": 0, "failed": 0, "gone": 0}

    payload = {
        "title": title,
        "body": body,
        "tag": tag,
        "critical": critical,
        "url": "https://monitor.heelerwn.com/",
        "timestamp": datetime.now().astimezone().strftime("%I:%M %p %Z"),
    }
    delivered = 0
    failed = 0
    gone = 0
    for sub in subs:
        ep = str((sub or {}).get("endpoint") or "")
        if not ep:
            continue
        req_json = json.dumps(
            {
                "endpoint": ep,
                "p256dh": sub.get("p256dh", ""),
                "auth": sub.get("auth", ""),
                "payload": payload,
                "urgency": "high" if critical else "normal",
                "data_dir": str(DATA_DIR),
            }
        )
        try:
            proc = run_cmd([str(BACKEND_BIN), "--send-push"], timeout=20, input_text=req_json)
            outcome = "failed"
            if proc.returncode == 0 and proc.stdout.strip():
                outcome = json.loads(proc.stdout.strip().splitlines()[-1]).get("outcome", "failed")
            if outcome == "delivered":
                delivered += 1
            elif outcome == "gone":
                gone += 1
            else:
                failed += 1
        except Exception:
            failed += 1
    return {"delivered": delivered, "failed": failed, "gone": gone}


def main() -> int:
    ap = argparse.ArgumentParser(description="Heeler Weather Network weekly security updater")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Audit and report only (no updates or restarts)")
    mode.add_argument("--apply", action="store_true", help="Apply safe updates with rollback guards (default)")
    ap.add_argument("--skip-containers", action="store_true", help="Skip Ollama container image pull/restart")
    ap.add_argument("--no-push", action="store_true", help="Do not send Monitor Web Push notifications")
    ap.add_argument("--always-notify", action="store_true", help="Send summary push even when healthy")
    args = ap.parse_args()

    apply_mode = not args.dry_run
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Non-blocking exclusive lock inside user-owned 0700 DATA_DIR (refuse symlinks)
    lock_fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    os.fchmod(lock_fd, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another weekly-security-update run is already in progress; exiting.")
        os.close(lock_fd)
        return 0

    def _on_term(signum: int, _frame: Any) -> None:
        raise _GracefulTerminate(f"received signal {signum}")

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    t0 = time.monotonic()
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        storm_active, active_events = is_severe_weather_active()
        restarts_deferred = storm_active

        print(f"=== Heeler Weekly Security Update ({'APPLY' if apply_mode else 'DRY-RUN'}) @ {started_utc} ===", flush=True)
        if storm_active:
            print(f"[STORM-GUARD] Active AR severe alerts detected ({', '.join(active_events)}); deferring mutations & restarts.", flush=True)

        print("[1/6] Auditing Rust crates (cargo-audit)...", flush=True)
        rust_res = audit_and_patch_rust(apply=apply_mode, restarts_deferred=restarts_deferred)

        print("[2/6] Auditing JS dependencies (pnpm audit)...", flush=True)
        js_res = audit_and_patch_js(apply=apply_mode, restarts_deferred=restarts_deferred)

        print("[3/6] Auditing Python virtualenvs (pip-audit)...", flush=True)
        py_res = audit_and_patch_python(apply=apply_mode, restarts_deferred=restarts_deferred)

        print("[4/6] Checking Ollama container image...", flush=True)
        ollama_res = check_and_update_ollama(apply=apply_mode, skip=args.skip_containers, restarts_deferred=restarts_deferred)

        print("[5/6] Checking Fedora 45 OS & cloudflared advisories...", flush=True)
        os_res = check_host_os()

        print("[6/6] Running live security posture self-check...", flush=True)
        posture_res = check_live_posture()

        unpatched_total = (
            int(rust_res.get("total_vulns", 0))
            + int(js_res.get("total_vulns", 0))
            + int(py_res.get("total_vulns", 0))
        )
        patched_total = (
            int(rust_res.get("patched_count", 0))
            + int(js_res.get("patched_count", 0))
            + int(py_res.get("patched_count", 0))
            + (1 if ollama_res.get("updated") else 0)
        )

        action_required_reasons: list[str] = []
        warning_reasons: list[str] = []

        if rust_res.get("total_vulns", 0) > 0:
            action_required_reasons.append(f"{rust_res['total_vulns']} Rust advisories")
        if js_res.get("high_critical_vulns", 0) > 0:
            action_required_reasons.append(f"{js_res['high_critical_vulns']} high/critical JS advisories")
        elif js_res.get("total_vulns", 0) > 0:
            warning_reasons.append(f"{js_res['total_vulns']} moderate/low JS advisories")
        if py_res.get("total_vulns", 0) > 0:
            action_required_reasons.append(f"{py_res['total_vulns']} Python advisories")
        if rust_res.get("status") == "rollback" or js_res.get("status") == "rollback" or py_res.get("status") == "rollback":
            action_required_reasons.append("patch rollback occurred")
        if any(
            isinstance(p, dict) and p.get("restart_failed")
            for p in (rust_res.get("projects") or {}).values()
        ):
            action_required_reasons.append("heeler-weather.service restart/health check failed after Rust patch")
        if ollama_res.get("status") == "error":
            action_required_reasons.append(f"ollama update error: {ollama_res.get('error', 'unknown')}")
        if posture_res.get("permission_failures"):
            action_required_reasons.append(f"{len(posture_res['permission_failures'])} secret permission issue(s)")
        if os_res.get("reboot_required"):
            action_required_reasons.append("kernel reboot required")

        if os_res.get("pending_security_count", 0) > 0:
            warning_reasons.append(f"{os_res['pending_security_count']} Fedora security RPMs pending")
        if not os_res.get("dnf_automatic_enabled"):
            warning_reasons.append("dnf5-automatic timer not enabled")
        if posture_res.get("public_web_missing_headers"):
            warning_reasons.append(f"public web missing headers: {posture_res['public_web_missing_headers']}")
        if posture_res.get("local_root_missing_headers"):
            warning_reasons.append(f"local root missing headers: {posture_res['local_root_missing_headers']}")
        if posture_res.get("origin_probe_errors"):
            warning_reasons.append(f"origin WAF probe error(s): {len(posture_res['origin_probe_errors'])}")
        if posture_res.get("origin_waf_unexpected"):
            warning_reasons.append(f"unexpected non-403 WAF status: {', '.join(posture_res['origin_waf_unexpected'])}")
        if posture_res.get("origin_publicly_exposed"):
            action_required_reasons.append("origin.heelerwn.com publicly reachable without auth")
        if posture_res.get("failover_origin_publicly_exposed"):
            action_required_reasons.append("failover.heelerwn.com publicly reachable without auth")
        if posture_res.get("monitor_origin_publicly_exposed"):
            action_required_reasons.append("monitor-origin.heelerwn.com publicly reachable without auth")
        if posture_res.get("monitor_k1_publicly_exposed"):
            action_required_reasons.append("monitor-k1.heelerwn.com publicly reachable without auth")
        if rust_res.get("status") == "error" or js_res.get("status") == "error" or py_res.get("status") == "error":
            warning_reasons.append("one or more audit scanners returned an error")

        overall_status = "action_required" if action_required_reasons else ("warnings" if warning_reasons else "healthy")
        finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        duration_sec = round(time.monotonic() - t0, 1)

        report = {
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "duration_sec": duration_sec,
            "mode": "apply" if apply_mode else "dry-run",
            "status": overall_status,
            "action_required_reasons": action_required_reasons,
            "warning_reasons": warning_reasons,
            "storm_restarts_deferred": restarts_deferred,
            "active_severe_events": active_events,
            "unpatched_vulns_total": unpatched_total,
            "patched_total": patched_total,
            "rust": rust_res,
            "js": js_res,
            "python": py_res,
            "ollama": ollama_res,
            "host_os": os_res,
            "live_posture": posture_res,
        }
        write_atomic_json_0600(STATUS_OUT, report)
        append_history_jsonl(
            HISTORY_OUT,
            {
                "ts_utc": finished_utc,
                "mode": report["mode"],
                "status": overall_status,
                "rust_vulns": rust_res.get("total_vulns", 0),
                "js_vulns": js_res.get("total_vulns", 0),
                "py_vulns": py_res.get("total_vulns", 0),
                "os_pending": os_res.get("pending_security_count", 0),
                "patched": patched_total,
                "reboot_req": os_res.get("reboot_required", False),
                "origin_exposed": posture_res.get("origin_publicly_exposed", False),
                "failover_exposed": posture_res.get("failover_origin_publicly_exposed", False),
                "monitor_origin_exposed": posture_res.get("monitor_origin_publicly_exposed", False),
                "monitor_k1_exposed": posture_res.get("monitor_k1_publicly_exposed", False),
            },
        )

        print(
            f"Summary: status={overall_status} | rust={rust_res.get('total_vulns', 0)} "
            f"js={js_res.get('total_vulns', 0)} py={py_res.get('total_vulns', 0)} "
            f"os_pending={os_res.get('pending_security_count', 0)} patched={patched_total} "
            f"({duration_sec}s) -> {STATUS_OUT}",
            flush=True,
        )

        if apply_mode and not args.no_push and (overall_status == "action_required" or patched_total > 0 or args.always_notify):
            if overall_status == "action_required":
                title = "Heeler Security Audit: Action Needed"
                body = "; ".join(action_required_reasons)[:220]
                critical = True
            else:
                title = "Heeler Weekly Security Update Complete"
                body = f"Patched {patched_total} item(s). Status: {overall_status}."
                critical = False
            send_monitor_push(title, body, tag="heeler-security-update", critical=critical)
        return 0
    except _GracefulTerminate as exc:
        print(f"[security-update] Aborted cleanly ({exc}); active rollbacks completed.", file=sys.stderr, flush=True)
        return 143
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


if __name__ == "__main__":
    sys.exit(main())
