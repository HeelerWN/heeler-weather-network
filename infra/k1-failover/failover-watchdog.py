#!/usr/bin/env python3
"""
Heeler Weather Network — GMKtec K1 Automatic Failover & Failback Watchdog

Runs lightweight (~15 MB RAM, 0% GPU) 24/7 on the K1 alongside Home Assistant.
- While Primary (origin.heelerwn.com) is healthy: keeps all Heeler services STOPPED
  (0% GPU, 0 Open-Meteo API calls, 0 duplicate Facebook posts).
- If Primary fails `FAILOVER_AFTER_FAILS` consecutive checks (~90s) while internet is up:
  automatically starts ollama-k1 -> heeler-weather-k1 -> cloudflared-failover ->
  optional heeler-fb-poster-k1.timer so heelerwn.com seamlessly shifts to K1 (Tier 2).
- When Primary recovers for `FAILBACK_AFTER_OK` consecutive checks (~3 min):
  cleanly stops fb-poster -> cloudflared-failover -> heeler-weather-k1 -> ollama-k1
  and returns K1 to STANDBY.
- Writes atomic status JSON + serves a read-only local endpoint on 127.0.0.1:8790/status
  for Home Assistant REST sensor monitoring & mobile alerts.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import http.server
import json
import os
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

CONF_DIR = Path.home() / ".config" / "heeler-weather"
K1_ENV_FILE = CONF_DIR / "k1-failover.env"
ORIGIN_SECRET_FILE = CONF_DIR / "origin-secret.env"
FB_ENV_FILE = CONF_DIR / "facebook.env"
DEFAULT_DATA_DIR = Path.home() / "heeler-data"

UNIT_OLLAMA = "ollama-k1.service"
UNIT_BACKEND = "heeler-weather-k1.service"
UNIT_TUNNEL = "cloudflared-failover.service"
UNIT_FB_TIMER = "heeler-fb-poster-k1.timer"
UNIT_FB_SERVICE = "heeler-fb-poster-k1.service"


def load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    try:
        mode = path.lstat().st_mode
        if mode & 0o077 != 0:
            print(f"[watchdog] WARNING: {path} has permissive permissions; run chmod 600!", flush=True)
    except OSError:
        pass
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def run_systemctl(action: str, unit: str, timeout: int = 30) -> bool:
    try:
        res = subprocess.run(
            ["systemctl", "--user", action, unit],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0
    except Exception as e:
        print(f"[watchdog] systemctl --user {action} {unit} error: {e}", flush=True)
        return False


def unit_is_active(unit: str) -> bool:
    try:
        res = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", unit],
            capture_output=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def unit_exists(unit: str) -> bool:
    unit_dir = Path.home() / ".config" / "systemd" / "user"
    return (unit_dir / unit).exists()


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def http_check(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 8,
    follow_redirects: bool = False,
) -> tuple[bool, int, str]:
    req_hdrs = {"Accept-Encoding": "identity"}
    if headers:
        req_hdrs.update(headers)
    req = urllib.request.Request(url, headers=req_hdrs, method="GET")
    is_local = url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
    if is_local:
        local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if follow_redirects else urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
        opener = local_opener.open
    else:
        opener = urllib.request.urlopen if follow_redirects else _NO_REDIRECT_OPENER.open
    try:
        with opener(req, timeout=timeout) as resp:
            code = getattr(resp, "status", 200)
            body = resp.read(4096).decode("utf-8", errors="replace")
            return (200 <= code < 300), code, body
    except urllib.error.HTTPError as he:
        return False, he.code, f"HTTP {he.code}"
    except Exception as e:
        return False, 0, str(e)[:120]


def check_internet_online() -> bool:
    for probe in ("https://1.1.1.1/cdn-cgi/trace", "https://api.weather.gov/"):
        ok, code, _ = http_check(
            probe,
            headers={"User-Agent": "HeelerK1Watchdog/1.0 (admin@heelerwn.com)"},
            timeout=6,
        )
        if ok or (code and code < 500):
            return True
    return False


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 15) -> tuple[bool, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    is_local = url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
    open_fn = _LOCAL_OPENER.open if is_local else urllib.request.urlopen
    try:
        with open_fn(req, timeout=timeout) as resp:
            raw = resp.read(1024 * 1024).decode("utf-8", errors="replace")
            return True, (json.loads(raw) if raw.strip() else {})
    except Exception as e:
        return False, str(e)[:160]


class FailoverController:
    def __init__(self, cfg: dict[str, str], origin_secret: str) -> None:
        self.primary_url = cfg.get("PRIMARY_HEALTH_URL", "https://origin.heelerwn.com/api/health").strip()
        self.origin_secret = origin_secret
        self.check_interval = max(10, int(cfg.get("CHECK_INTERVAL_SEC", "30")))
        self.failover_after = max(2, int(cfg.get("FAILOVER_AFTER_FAILS", "3")))
        self.failback_after = max(2, int(cfg.get("FAILBACK_AFTER_OK", "6")))
        self.enable_fb = cfg.get("ENABLE_FB_POSTER_ON_FAILOVER", "1").strip() in ("1", "true", "yes", "on")
        self.fb_failover_delay_sec = max(0, int(cfg.get("FB_FAILOVER_DELAY_SEC", "300")))
        self.keep_tunnel_always_on = cfg.get("KEEP_TUNNEL_ALWAYS_ON", "1").strip() in ("1", "true", "yes", "on")
        self.warm_llm_model = cfg.get("WARM_LLM_MODEL", "heeler-met-surge:7b-v4").strip()
        self.cohost_ollama_url = cfg.get("COHOST_OLLAMA_URL", "http://127.0.0.1:11435").strip().rstrip("/")
        self.cohost_reload_on_standby = cfg.get("COHOST_RELOAD_ON_STANDBY", "1").strip() in ("1", "true", "yes", "on")
        raw_bind = cfg.get("STATUS_HTTP_BIND", "127.0.0.1").strip() or "127.0.0.1"
        allow_non_loopback = cfg.get("ALLOW_NON_LOOPBACK_STATUS", "0").strip() in ("1", "true", "yes", "on")
        if raw_bind in ("0.0.0.0", "::", "*") and not allow_non_loopback:
            print(
                f"[watchdog] WARNING: Refusing wildcard STATUS_HTTP_BIND='{raw_bind}' (prevents LAN exposure). "
                "Using 127.0.0.1 (or bind to your specific Podman bridge IP).",
                flush=True,
            )
            raw_bind = "127.0.0.1"
        self.status_bind = raw_bind
        self.status_port = int(cfg.get("STATUS_HTTP_PORT", "8790"))
        self.status_file = Path(cfg.get("HA_STATUS_FILE", str(DEFAULT_DATA_DIR / "failover_status.json")))
        self.cohost_state_file = self.status_file.parent / ".cohost_unloaded_models.json"
        self.lock_file = self.status_file.parent / ".k1_failover.lock"
        self.override_file = self.status_file.parent / ".k1_manual_override.json"

        self.lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._reconcile_lock = threading.Lock()
        self._gpu_gen = 0
        self._cached_services = self._probe_services()
        backend_active = self._cached_services["backend"]
        self.failover_started_mono: float | None = time.monotonic() if backend_active else None
        self.mode = "FAILOVER_ACTIVE" if backend_active else "STANDBY"
        self.manual_override: str | None = self._load_manual_override()
        self.consecutive_fails = 0
        self.consecutive_ok = 0
        self.primary_healthy = True
        self.internet_online = True
        self.last_check_utc: str | None = None
        self.last_primary_http = 0
        self.last_primary_error = ""
        self.failover_since_utc: str | None = utc_now_iso() if self.mode == "FAILOVER_ACTIVE" else None
        self.last_transition_utc: str | None = None
        self.cohost_unloaded_models: list[dict[str, Any]] = self._load_cohost_state()
        self._last_state_mtimes: tuple[int, int] = self._external_state_mtimes()
        self._last_ollama_heal_mono: float = 0.0
        self._ollama_journal_since_epoch: int = int(time.time())

    def _external_state_mtimes(self) -> tuple[int, int]:
        def _mt(p: Path) -> int:
            try:
                return p.stat().st_mtime_ns
            except OSError:
                return 0
        return (_mt(self.override_file), _mt(self.status_file))

    def reconcile_if_external_changed(self) -> None:
        """Instantly reconcile in-memory state if a one-shot CLI (--force-failover/--force-standby) updated disk files."""
        cur = self._external_state_mtimes()
        if cur == self._last_state_mtimes:
            return
        with self._reconcile_lock:
            cur = self._external_state_mtimes()
            if cur == self._last_state_mtimes:
                return
            self._reconcile_external_state()
            self._last_state_mtimes = self._external_state_mtimes()

    @staticmethod
    def _probe_services() -> dict[str, bool]:
        return {
            "ollama": unit_is_active(UNIT_OLLAMA),
            "backend": unit_is_active(UNIT_BACKEND),
            "tunnel": unit_is_active(UNIT_TUNNEL),
            "monitor": unit_is_active("heeler-ai-monitor-k1.service"),
            "fb_poster_timer": unit_is_active(UNIT_FB_TIMER),
        }

    def refresh_services_cache(self) -> dict[str, bool]:
        svcs = self._probe_services()
        with self.lock:
            self._cached_services = svcs
        return svcs

    @contextlib.contextmanager
    def _transition_flock(self) -> Iterator[None]:
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_file), os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _load_manual_override(self) -> str | None:
        try:
            if self.override_file.exists():
                raw = json.loads(self.override_file.read_text(encoding="utf-8"))
                val = raw.get("override") if isinstance(raw, dict) else None
                if val in ("failover", "standby"):
                    return str(val)
        except Exception:
            pass
        return None

    def _save_manual_override(self, override: str | None) -> None:
        self.override_file.parent.mkdir(parents=True, exist_ok=True)
        if override is None:
            try:
                self.override_file.unlink(missing_ok=True)
            except OSError:
                pass
            return
        fd, tmp = tempfile.mkstemp(dir=str(self.override_file.parent), prefix=".override.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump({"override": override, "updated_utc": utc_now_iso()}, fp)
                fp.write("\n")
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.override_file)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def _load_cohost_state(self) -> list[dict[str, Any]]:
        try:
            if self.cohost_state_file.exists():
                raw = json.loads(self.cohost_state_file.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    return [m for m in raw if isinstance(m, dict) and m.get("name")]
        except Exception:
            pass
        return []

    def _save_cohost_state(self, models: list[dict[str, Any]]) -> None:
        self.cohost_state_file.parent.mkdir(parents=True, exist_ok=True)
        if not models:
            try:
                self.cohost_state_file.unlink(missing_ok=True)
            except OSError:
                pass
            return
        fd, tmp = tempfile.mkstemp(dir=str(self.cohost_state_file.parent), prefix=".cohost_state.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(models, fp, indent=2)
                fp.write("\n")
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.cohost_state_file)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def _unload_cohost_gpu_models(self) -> None:
        """Gracefully unload models from co-hosted Home Assistant/Cortana Ollama (e.g. :11435)
        to free Radeon 680M GPU/GTT memory during failover — WITHOUT stopping Home Assistant or Podman!"""
        if not self.cohost_ollama_url:
            return
        ok, data = http_json(f"{self.cohost_ollama_url}/api/ps", timeout=5)
        if not ok or not isinstance(data, dict):
            return
        running = data.get("models") or []
        if not running:
            return
        recorded: list[dict[str, Any]] = []
        for entry in running:
            name = str(entry.get("name") or entry.get("model") or "").strip()
            if not name:
                continue
            exp_str = str(entry.get("expires_at") or "")
            # Ollama uses a far-future year (e.g. 2317/2922 or >2100) for keep_alive=-1 ("Forever")
            is_forever = False
            try:
                if exp_str and int(exp_str[:4]) >= 2100:
                    is_forever = True
            except Exception:
                pass
            ctx_len = int(entry.get("context_length") or 0)
            u_ok, u_err = http_json(
                f"{self.cohost_ollama_url}/api/generate",
                {"model": name, "prompt": "", "keep_alive": 0},
                timeout=15,
            )
            if u_ok:
                recorded.append({
                    "name": name,
                    "keep_alive": -1 if is_forever else "30m",
                    "context_length": ctx_len,
                })
                print(f"[watchdog] GPU handoff: unloaded co-host model '{name}' from {self.cohost_ollama_url}", flush=True)
            else:
                print(f"[watchdog] WARNING: failed to unload co-host model '{name}': {u_err}", flush=True)
        if recorded:
            with self.lock:
                self.cohost_unloaded_models = recorded
            self._save_cohost_state(recorded)
            # Give amdgpu/Vulkan up to 4s to reclaim GTT/VRAM before loading Heeler model
            for _ in range(4):
                ok_ps, ps_now = http_json(f"{self.cohost_ollama_url}/api/ps", timeout=3)
                if ok_ps and isinstance(ps_now, dict) and not (ps_now.get("models") or []):
                    break
                time.sleep(1)

    def _is_transition_locked(self) -> bool:
        """Non-blocking cross-process check to detect an active CLI/daemon failover transition."""
        try:
            self.lock_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.lock_file), os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
        finally:
            os.close(fd)

    def _reload_cohost_gpu_models(self, wait: bool = False, expected_gen: int | None = None) -> None:
        """Reload any co-host Ollama model(s) we unloaded when returning to STANDBY without ever blocking failover."""
        if not self.cohost_ollama_url or not self.cohost_reload_on_standby:
            return
        models = self._load_cohost_state()
        if not models:
            with self.lock:
                models = list(self.cohost_unloaded_models)
        if not models:
            return

        def _reload_should_abort() -> bool:
            if expected_gen is not None:
                with self.lock:
                    if self._gpu_gen != expected_gen:
                        return True
            if self._is_transition_locked():
                return True
            if unit_is_active(UNIT_BACKEND) or unit_is_active(UNIT_OLLAMA):
                return True
            return False

        def _do_reload() -> None:
            # Brief pause so ollama-k1 fully releases Vulkan memory before co-host reloads
            time.sleep(2)
            if _reload_should_abort():
                print("[watchdog] GPU handoff: cancelled stale co-host reload (failover or newer transition active).", flush=True)
                return
            # If co-host Ollama (:11435) is intentionally offline/stopped, clear stale handoff state gracefully
            cohost_up, _ = http_json(f"{self.cohost_ollama_url}/api/tags", timeout=3)
            if not cohost_up:
                print(
                    f"[watchdog] GPU handoff: co-host {self.cohost_ollama_url} is offline — clearing stale handoff state.",
                    flush=True,
                )
                with self.lock:
                    self.cohost_unloaded_models = []
                self._save_cohost_state([])
                self.write_status_file()
                return
            reloaded_all = True
            for m in models:
                if _reload_should_abort():
                    print("[watchdog] GPU handoff: aborted co-host reload before next model (failover active).", flush=True)
                    return
                name = str(m.get("name") or "").strip()
                if not name:
                    continue
                payload: dict[str, Any] = {
                    "model": name,
                    "prompt": "",
                    "keep_alive": m.get("keep_alive", -1),
                }
                ctx_len = int(m.get("context_length") or 0)
                if ctx_len > 0:
                    payload["options"] = {"num_ctx": ctx_len}
                print(f"[watchdog] GPU handoff: reloading co-host model '{name}' into {self.cohost_ollama_url}...", flush=True)
                ok, err = http_json(f"{self.cohost_ollama_url}/api/generate", payload, timeout=120)
                # If a failover started while the long reload HTTP call was in flight, immediately release GPU again!
                if _reload_should_abort():
                    print(f"[watchdog] GPU handoff: failover started during reload of '{name}' — immediately re-unloading co-host.", flush=True)
                    http_json(
                        f"{self.cohost_ollama_url}/api/generate",
                        {"model": name, "prompt": "", "keep_alive": 0},
                        timeout=10,
                    )
                    return
                if ok:
                    print(f"[watchdog] GPU handoff: restored '{name}' on {self.cohost_ollama_url}", flush=True)
                else:
                    reloaded_all = False
                    print(f"[watchdog] WARNING: failed to reload co-host model '{name}': {err}", flush=True)
            if reloaded_all and not _reload_should_abort():
                with self.lock:
                    self.cohost_unloaded_models = []
                self._save_cohost_state([])
                self.write_status_file()

        if wait:
            _do_reload()
        else:
            threading.Thread(target=_do_reload, daemon=True).start()

    def _prewarm_heeler_llm(self) -> None:
        """Pre-load the failover meteorology model into Radeon 680M Vulkan VRAM right on failover activation
        so the very first visitor gets an instant AI forecast with zero cold-start delay."""
        if not self.warm_llm_model:
            return
        ollama_ready = False
        for _ in range(12):
            ok_tags, _ = http_json("http://127.0.0.1:11434/api/tags", timeout=2)
            if ok_tags:
                ollama_ready = True
                break
            time.sleep(0.5)
        if not ollama_ready:
            print("[watchdog] WARNING: ollama-k1 (:11434) not ready for pre-warm within 6s.", flush=True)
            return
        t0 = time.monotonic()
        ok, err = http_json(
            "http://127.0.0.1:11434/api/generate",
            {"model": self.warm_llm_model, "prompt": "", "keep_alive": "30m"},
            timeout=25,
        )
        elapsed = time.monotonic() - t0
        if ok:
            print(f"[watchdog] Pre-warmed '{self.warm_llm_model}' on Radeon 680M in {elapsed:.1f}s.", flush=True)
        else:
            print(f"[watchdog] WARNING: LLM pre-warm failed for '{self.warm_llm_model}': {err}", flush=True)

    def snapshot(self, refresh_services: bool = False) -> dict[str, Any]:
        if refresh_services:
            self.refresh_services_cache()
        with self.lock:
            return {
                "node": "heeler-k1-failover",
                "mode": self.mode,
                "failover_active": self.mode == "FAILOVER_ACTIVE",
                "manual_override": self.manual_override,
                "primary_healthy": self.primary_healthy,
                "internet_online": self.internet_online,
                "consecutive_fails": self.consecutive_fails,
                "consecutive_ok": self.consecutive_ok,
                "failover_threshold": self.failover_after,
                "failback_threshold": self.failback_after,
                "last_primary_http": self.last_primary_http,
                "last_primary_error": self.last_primary_error,
                "last_check_utc": self.last_check_utc,
                "failover_since_utc": self.failover_since_utc,
                "last_transition_utc": self.last_transition_utc,
                "cohost_gpu_handed_off": bool(self.cohost_unloaded_models),
                "cohost_unloaded_models": [m.get("name") for m in self.cohost_unloaded_models],
                "keep_tunnel_always_on": self.keep_tunnel_always_on,
                "services": dict(self._cached_services),
            }

    def write_status_file(self) -> None:
        snap = self.snapshot(refresh_services=False)
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.status_file.parent), prefix=".failover_status.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(snap, fp, indent=2)
                fp.write("\n")
            os.chmod(tmp, 0o644)
            os.replace(tmp, self.status_file)
            self._last_state_mtimes = self._external_state_mtimes()
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def activate_failover(
        self,
        reason: str,
        immediate_fb: bool = False,
        set_manual_override: bool = False,
        require_auto_eligible: bool = False,
    ) -> bool:
        cleanup_reload_gen: int | None = None
        is_live = False
        with self._transition_flock():
            if require_auto_eligible:
                persisted_ov = self._load_manual_override()
                if persisted_ov == "standby" or unit_is_active(UNIT_BACKEND):
                    with self.lock:
                        self.manual_override = persisted_ov
                    return unit_is_active(UNIT_BACKEND)
            print(f"[watchdog] ACTIVATING K1 FAILOVER ({reason})", flush=True)
            # Bump GPU generation immediately under self.lock so any background co-host reload aborts without waiting
            with self.lock:
                self._gpu_gen += 1
            with self._gpu_lock:
                self._unload_cohost_gpu_models()
                if unit_exists(UNIT_OLLAMA):
                    if not run_systemctl("start", UNIT_OLLAMA):
                        print(f"[watchdog] WARNING: failed to start {UNIT_OLLAMA}", flush=True)
                    else:
                        self._ollama_journal_since_epoch = int(time.time())
                        # Pre-warm Radeon 680M LLM BEFORE starting :8000 so live traffic never hits cold VRAM
                        # under KEEP_TUNNEL_ALWAYS_ON=1 (typically takes ~3.5s)
                        self._prewarm_heeler_llm()
            backend_started = True
            if unit_exists(UNIT_BACKEND):
                backend_started = run_systemctl("start", UNIT_BACKEND)
                if not backend_started:
                    print(f"[watchdog] ERROR: failed to start {UNIT_BACKEND}", flush=True)
            # Wait briefly (up to 15s) for local Rust API to answer before opening public tunnel
            health_ok = False
            for _ in range(15):
                ok_local, _, _ = http_check("http://127.0.0.1:8000/api/health", timeout=2)
                if ok_local:
                    health_ok = True
                    break
                time.sleep(1)
            if unit_exists(UNIT_TUNNEL) and (CONF_DIR / "cloudflared-failover.env").exists():
                if not run_systemctl("start", UNIT_TUNNEL):
                    print(f"[watchdog] WARNING: failed to start {UNIT_TUNNEL}", flush=True)
            # Delay starting K1 FB poster during automatic failover (default 5 min) so brief primary tunnel flaps
            # never cause duplicate Facebook posts while primary is still online.
            if (
                backend_started
                and self.enable_fb
                and (immediate_fb or self.fb_failover_delay_sec <= 0)
                and unit_exists(UNIT_FB_TIMER)
                and FB_ENV_FILE.exists()
            ):
                run_systemctl("start", UNIT_FB_TIMER)
            elif backend_started and self.enable_fb and unit_exists(UNIT_FB_TIMER) and FB_ENV_FILE.exists():
                print(
                    f"[watchdog] Deferring K1 Facebook poster for {self.fb_failover_delay_sec}s to prevent split-brain posts on short tunnel flaps.",
                    flush=True,
                )
            svcs = self.refresh_services_cache()
            is_live = bool(svcs["backend"] or health_ok)
            if not is_live:
                # Reclaim Radeon 680M VRAM cleanly if backend failed to start
                if unit_exists(UNIT_OLLAMA):
                    run_systemctl("stop", UNIT_OLLAMA)
                svcs = self.refresh_services_cache()
                with self.lock:
                    self._gpu_gen += 1
                    cleanup_reload_gen = self._gpu_gen
            now = utc_now_iso()
            if set_manual_override and is_live:
                self._save_manual_override("failover")
            with self.lock:
                self.mode = "FAILOVER_ACTIVE" if is_live else "STANDBY"
                if set_manual_override and is_live:
                    self.manual_override = "failover"
                if is_live:
                    self.failover_since_utc = self.failover_since_utc or now
                    self.failover_started_mono = self.failover_started_mono or time.monotonic()
                self.last_transition_utc = now
            self.write_status_file()
            if is_live:
                print("[watchdog] K1 FAILOVER ACTIVE — serving backup-k1-ai via failover.heelerwn.com", flush=True)
            else:
                print("[watchdog] ERROR: K1 failover activation failed — stopped ollama-k1 and restoring co-host GPU!", flush=True)
        if not is_live and cleanup_reload_gen is not None:
            self._reload_cohost_gpu_models(wait=False, expected_gen=cleanup_reload_gen)
        return is_live

    def _heal_ollama_vulkan_if_poisoned(self) -> bool:
        """Detect AMD Radeon 680M Vulkan `device lost` / `Compute error` after an amdgpu MODE2 reset.
        Ollama's llama-server does not recreate a lost Vulkan0 device on its own and otherwise stays
        alive returning HTTP 500 forever while /api/tags still returns 200 OK."""
        with self.lock:
            if self.mode != "FAILOVER_ACTIVE":
                return False
            since_epoch = self._ollama_journal_since_epoch
            last_heal = self._last_ollama_heal_mono
        if not unit_is_active(UNIT_OLLAMA) or not unit_exists(UNIT_OLLAMA):
            return False
        now_mono = time.monotonic()
        if last_heal > 0.0 and (now_mono - last_heal) < 120.0:
            return False
        try:
            res = subprocess.run(
                [
                    "journalctl",
                    "--user",
                    "-u",
                    UNIT_OLLAMA,
                    "--since",
                    f"@{since_epoch}",
                    "--no-pager",
                    "-n",
                    "120",
                ],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            out = res.stdout or ""
        except Exception:
            return False
        poison_markers = (
            "ggml_vulkan: device lost",
            "context is lost",
            "failed to compute graph",
            "decode() failed: Compute error",
        )
        if not any(m in out for m in poison_markers):
            with self.lock:
                self._ollama_journal_since_epoch = max(self._ollama_journal_since_epoch, int(time.time()) - 5)
            return False

        print(
            "[watchdog] SELF-HEAL: Detected Radeon 680M Vulkan device-lost / Compute error in ollama-k1 — restarting ollama-k1 & backend!",
            flush=True,
        )
        with self.lock:
            self._last_ollama_heal_mono = now_mono
            self._ollama_journal_since_epoch = int(time.time()) + 2
        with self._transition_flock():
            if not unit_is_active(UNIT_BACKEND):
                return False
            with self._gpu_lock:
                if run_systemctl("restart", UNIT_OLLAMA):
                    time.sleep(2)
                    self._prewarm_heeler_llm()
                else:
                    print(f"[watchdog] WARNING: self-heal restart failed for {UNIT_OLLAMA}", flush=True)
                    return False
            # Restart backend to immediately clear its 180s in-memory Ollama failure cooldown
            if unit_exists(UNIT_BACKEND):
                run_systemctl("restart", UNIT_BACKEND)
            with self.lock:
                self._ollama_journal_since_epoch = int(time.time()) + 1
            self.refresh_services_cache()
        print("[watchdog] SELF-HEAL complete: ollama-k1 recovered with fresh Vulkan0 context.", flush=True)
        return True

    def _maybe_enable_deferred_fb_poster(self) -> None:
        if not self.enable_fb or not unit_exists(UNIT_FB_TIMER) or not FB_ENV_FILE.exists():
            return
        with self.lock:
            is_active = self.mode == "FAILOVER_ACTIVE"
            started = self.failover_started_mono
            primary_ok = self.primary_healthy
            manual_fo = self.manual_override == "failover"
        # Never start K1 FB timer if Primary is already responding (unless explicitly pinned to manual failover)
        if not is_active or started is None or (primary_ok and not manual_fo):
            return
        if not unit_is_active(UNIT_BACKEND):
            return
        if (time.monotonic() - started) >= self.fb_failover_delay_sec and not unit_is_active(UNIT_FB_TIMER):
            print(
                f"[watchdog] Failover active >= {self.fb_failover_delay_sec}s — enabling K1 Facebook poster timer.",
                flush=True,
            )
            run_systemctl("start", UNIT_FB_TIMER)

    def return_to_standby(
        self,
        reason: str,
        wait_cohost_reload: bool = False,
        clear_manual_override: bool = False,
        require_auto_eligible: bool = False,
    ) -> bool:
        reload_gen: int | None = None
        stopped_ok = True
        with self._transition_flock():
            if require_auto_eligible:
                persisted_ov = self._load_manual_override()
                if persisted_ov == "failover" or not unit_is_active(UNIT_BACKEND):
                    with self.lock:
                        self.manual_override = persisted_ov
                    return not unit_is_active(UNIT_BACKEND)
            print(f"[watchdog] RETURNING K1 TO STANDBY ({reason})", flush=True)
            # Stop Facebook poster FIRST so there is zero overlap with Primary
            if unit_exists(UNIT_FB_TIMER):
                run_systemctl("stop", UNIT_FB_TIMER)
            if unit_exists(UNIT_FB_SERVICE):
                run_systemctl("stop", UNIT_FB_SERVICE)
            if unit_exists(UNIT_TUNNEL) and not self.keep_tunnel_always_on:
                run_systemctl("stop", UNIT_TUNNEL)
            if unit_exists(UNIT_BACKEND):
                if not run_systemctl("stop", UNIT_BACKEND):
                    print(f"[watchdog] WARNING: failed to stop {UNIT_BACKEND}", flush=True)
            if unit_exists(UNIT_OLLAMA):
                if not run_systemctl("stop", UNIT_OLLAMA):
                    print(f"[watchdog] WARNING: failed to stop {UNIT_OLLAMA}", flush=True)
            svcs = self.refresh_services_cache()
            stopped_ok = not svcs["backend"]
            now = utc_now_iso()
            if clear_manual_override:
                self._save_manual_override(None)
            with self.lock:
                self._gpu_gen += 1
                reload_gen = self._gpu_gen
                self.mode = "STANDBY" if stopped_ok else "FAILOVER_ACTIVE"
                if clear_manual_override:
                    self.manual_override = None
                if stopped_ok:
                    self.failover_since_utc = None
                    self.failover_started_mono = None
                self.last_transition_utc = now
            self.write_status_file()
            if stopped_ok:
                if self.keep_tunnel_always_on:
                    print(
                        "[watchdog] K1 STANDBY RESTORED — Weather/Ollama stopped (0% GPU/API usage; tunnel kept up for instant monitor failover)",
                        flush=True,
                    )
                else:
                    print("[watchdog] K1 STANDBY RESTORED — Heeler services stopped (0% GPU/API usage)", flush=True)
        if stopped_ok:
            self._reload_cohost_gpu_models(wait=wait_cohost_reload, expected_gen=reload_gen)
        return stopped_ok

    def _reconcile_external_state(self) -> None:
        """Reconcile in-memory daemon state with live systemd units & persisted CLI overrides."""
        svcs = self.refresh_services_cache()
        persisted_override = self._load_manual_override()
        actual_active = svcs["backend"]
        with self.lock:
            self.manual_override = persisted_override
            if actual_active and self.mode != "FAILOVER_ACTIVE":
                print("[watchdog] Reconciled state: backend is active externally -> FAILOVER_ACTIVE", flush=True)
                self.mode = "FAILOVER_ACTIVE"
                self.failover_since_utc = self.failover_since_utc or utc_now_iso()
                self.failover_started_mono = self.failover_started_mono or time.monotonic()
            elif not actual_active and self.mode == "FAILOVER_ACTIVE":
                print("[watchdog] Reconciled state: backend stopped externally -> STANDBY", flush=True)
                self.mode = "STANDBY"
                self.failover_since_utc = None
                self.failover_started_mono = None
        # Ensure standby tunnel stays up when KEEP_TUNNEL_ALWAYS_ON=1
        if (
            self.keep_tunnel_always_on
            and not svcs["tunnel"]
            and unit_exists(UNIT_TUNNEL)
            and (CONF_DIR / "cloudflared-failover.env").exists()
        ):
            print("[watchdog] Standby tunnel inactive with KEEP_TUNNEL_ALWAYS_ON=1 — starting tunnel.", flush=True)
            if run_systemctl("start", UNIT_TUNNEL):
                self.refresh_services_cache()

    def check_once(self) -> None:
        now = utc_now_iso()
        self._reconcile_external_state()
        if not self.origin_secret:
            # Fail-safe: never trigger a split-brain failover if local origin-secret.env is missing!
            with self.lock:
                self.last_check_utc = now
                self.last_primary_http = 0
                self.last_primary_error = "CONFIG ERROR: missing HEELER_ORIGIN_SHARED_SECRET in origin-secret.env"
                self.consecutive_fails = 0
            print(f"[watchdog] {self.last_primary_error}", flush=True)
            self.write_status_file()
            return

        hdrs: dict[str, str] = {
            "User-Agent": "HeelerK1Watchdog/1.0",
            "X-Heeler-Origin-Secret": self.origin_secret,
        }

        ok, code, detail = http_check(self.primary_url, headers=hdrs, timeout=10, follow_redirects=False)
        auth_mismatch = False
        primary_ok = False
        err_msg = ""
        if ok:
            try:
                parsed = json.loads(detail)
                if isinstance(parsed, dict) and str(parsed.get("status", "")).lower() == "ok":
                    primary_ok = True
                else:
                    err_msg = f"Unexpected health JSON payload (HTTP {code})"
            except Exception:
                # Fallback if response exceeded 512 bytes and JSON was truncated, still require valid JSON prefix
                if detail.lstrip().startswith("{") and '"status"' in detail and '"ok"' in detail:
                    primary_ok = True
                else:
                    err_msg = f"Non-JSON HTTP {code} from primary health probe"
        elif code in (401, 403):
            # WAF/secret mismatch is a local config issue, NOT a primary outage — do NOT trigger split-brain failover!
            auth_mismatch = True
            err_msg = f"Primary WAF rejected origin secret (HTTP {code}) — check ~/.config/heeler-weather/origin-secret.env"
        else:
            err_msg = detail

        wan_ok = True if (primary_ok or auth_mismatch) else check_internet_online()

        trigger_failover = False
        trigger_failback = False
        stop_fb_immediately = False
        with self.lock:
            self.last_check_utc = now
            self.last_primary_http = code
            self.last_primary_error = err_msg
            self.primary_healthy = primary_ok
            self.internet_online = wan_ok

            if auth_mismatch:
                self.consecutive_fails = 0
                self.consecutive_ok = 0
                print(f"[watchdog] WARNING: {err_msg}", flush=True)
            elif primary_ok:
                self.consecutive_fails = 0
                self.consecutive_ok += 1
                if self.mode == "FAILOVER_ACTIVE" and self.manual_override != "failover":
                    # Stop K1 FB poster on the VERY FIRST healthy Primary probe to eliminate split-brain posting!
                    if self.consecutive_ok >= 1 and self._cached_services.get("fb_poster_timer"):
                        stop_fb_immediately = True
                    if self.consecutive_ok >= self.failback_after:
                        trigger_failback = True
            else:
                self.consecutive_ok = 0
                if wan_ok:
                    self.consecutive_fails += 1
                    if self.mode == "STANDBY" and self.manual_override != "standby":
                        if self.consecutive_fails >= self.failover_after:
                            trigger_failover = True
                else:
                    # Local WAN/ISP is down; do not falsely spin up weather workers until WAN recovers
                    self.last_primary_error = f"Local WAN offline ({err_msg})"

        if stop_fb_immediately and not trigger_failback:
            print("[watchdog] Primary answered healthy — stopping K1 Facebook poster immediately to prevent split-brain posts.", flush=True)
            if unit_exists(UNIT_FB_TIMER):
                run_systemctl("stop", UNIT_FB_TIMER)
            if unit_exists(UNIT_FB_SERVICE):
                run_systemctl("stop", UNIT_FB_SERVICE)
            self.refresh_services_cache()

        if trigger_failover:
            self.activate_failover(
                f"primary failed {self.failover_after} consecutive checks: {err_msg}",
                require_auto_eligible=True,
            )
        elif trigger_failback:
            self.return_to_standby(
                f"primary healthy for {self.failback_after} consecutive checks",
                clear_manual_override=True,
                require_auto_eligible=True,
            )
        else:
            self._heal_ollama_vulkan_if_poisoned()
            self._maybe_enable_deferred_fb_poster()
            self.refresh_services_cache()
            self.write_status_file()


def start_status_http_server(ctrl: FailoverController) -> socketserver.TCPServer | None:
    if ctrl.status_port <= 0:
        return None

    conn_sem = threading.BoundedSemaphore(8)

    class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True
        request_queue_size = 16

    class Handler(http.server.BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(3.0)
            super().setup()

        def log_message(self, format: str, *args: Any) -> None:
            return  # Quiet status server

        def _serve_status(self, send_body: bool) -> None:
            if not conn_sem.acquire(blocking=False):
                self.send_response(503)
                self.end_headers()
                return
            try:
                if self.path not in ("/", "/status", "/health"):
                    self.send_response(404)
                    self.end_headers()
                    return
                ctrl.reconcile_if_external_changed()
                payload = json.dumps(ctrl.snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if send_body:
                    self.wfile.write(payload)
            finally:
                conn_sem.release()

        def do_HEAD(self) -> None:
            self._serve_status(send_body=False)

        def do_GET(self) -> None:
            self._serve_status(send_body=True)

    try:
        srv = ReusableTCPServer((ctrl.status_bind, ctrl.status_port), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        print(f"[watchdog] Home Assistant status endpoint listening on http://{ctrl.status_bind}:{ctrl.status_port}/status", flush=True)
        return srv
    except Exception as e:
        print(f"[watchdog] WARNING: Could not bind status server on {ctrl.status_bind}:{ctrl.status_port}: {e}", flush=True)
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Heeler Weather Network K1 Failover Watchdog")
    ap.add_argument("--once", action="store_true", help="Run one health check and exit")
    ap.add_argument("--status", action="store_true", help="Print current JSON status and exit")
    ap.add_argument("--force-failover", action="store_true", help="Manually start K1 failover stack now")
    ap.add_argument("--force-standby", action="store_true", help="Manually stop K1 failover stack and return to standby")
    args = ap.parse_args()

    cfg = load_env_file(K1_ENV_FILE)
    origin_env = load_env_file(ORIGIN_SECRET_FILE)
    origin_secret = origin_env.get("HEELER_ORIGIN_SHARED_SECRET", "").strip()

    ctrl = FailoverController(cfg, origin_secret)

    if args.status:
        # Query live running daemon over loopback first so --status reports real probe counters
        if ctrl.status_port > 0:
            bind_host = f"[{ctrl.status_bind}]" if ":" in ctrl.status_bind else ctrl.status_bind
            ok_live, live_data = http_json(f"http://{bind_host}:{ctrl.status_port}/status", timeout=2)
            if ok_live and isinstance(live_data, dict):
                print(json.dumps(live_data, indent=2))
                return 0
        if ctrl.status_file.exists():
            try:
                disk_data = json.loads(ctrl.status_file.read_text(encoding="utf-8"))
                if isinstance(disk_data, dict):
                    disk_data["services"] = ctrl._probe_services()
                    print(json.dumps(disk_data, indent=2))
                    return 0
            except Exception:
                pass
        print(json.dumps(ctrl.snapshot(refresh_services=True), indent=2))
        return 0
    if args.force_failover:
        ok_fo = ctrl.activate_failover("manual --force-failover", set_manual_override=True)
        return 0 if ok_fo else 1
    if args.force_standby:
        ok_sb = ctrl.return_to_standby(
            "manual --force-standby",
            wait_cohost_reload=True,
            clear_manual_override=True,
        )
        return 0 if ok_sb else 1
    if args.once:
        ctrl.check_once()
        print(json.dumps(ctrl.snapshot(refresh_services=False), indent=2))
        return 0

    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    srv = start_status_http_server(ctrl)
    # Keep lightweight Cloudflare failover tunnel connected in STANDBY so monitor.heelerwn.com
    # fails over to K1 with 0-second delay (weather backend :8000 stays stopped -> HTTP 502 until failover).
    if ctrl.keep_tunnel_always_on and unit_exists(UNIT_TUNNEL) and (CONF_DIR / "cloudflared-failover.env").exists():
        if not unit_is_active(UNIT_TUNNEL):
            run_systemctl("start", UNIT_TUNNEL)
    ctrl.write_status_file()
    print(
        f"[watchdog] Started in {ctrl.mode} mode (polling {ctrl.primary_url} every {ctrl.check_interval}s; "
        f"failover={ctrl.failover_after} fails, failback={ctrl.failback_after} OKs)",
        flush=True,
    )

    try:
        while not stop_event.is_set():
            try:
                ctrl.check_once()
            except Exception as e:
                print(f"[watchdog] Check loop error: {e}", flush=True)
            stop_event.wait(ctrl.check_interval)
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
