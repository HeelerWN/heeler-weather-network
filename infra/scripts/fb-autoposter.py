#!/usr/bin/env python3
"""
Heeler Weather Network — Autonomous AI Facebook Page Poster

Runs locally on the Fedora 45 workstation via systemd user timer (every 5 min).
Uses 100% FOSS Python + Pillow + NumPy + local Ollama (`heeler-met:14b-v6` with
`heeler-met-surge:7b-v4` overflow) + official Meta Graph API (free, $0/month).

Credentials are read strictly from ~/.config/heeler-weather/facebook.env (chmod 600,
never committed to git).

Post types (all automatic with smart anti-spam cooldowns):
  1. morning          — Daily morning Arkansas forecast briefing (~6:30–8:30 AM Central)
  2. severe           — Severe weather outlook (SPC Day 1–3 Slight+, Heeler 2/5+ or Sig, or Days 4–8)
  3. overnight_severe — Dedicated evening bedtime severe briefing (~7:00–9:30 PM CT on active nights)
  4. winter           — Arkansas snow, freezing rain / glaze ice & NOAA WSSI winter weather outlook
  5. holiday          — Night-before Arkansas Holiday Outlook (~5:30–8:30 PM CT before major US holidays)
  6. weekend          — Friday afternoon Arkansas Weekend Outlook (~3:30–5:30 PM CT Fridays for Sat & Sun)
  7. alert            — High-impact NWS alerts (Tornado/PDS Watch, Tornado Warning,
                        Destructive/Considerable SVR, Flash Flood Emergency, Ice/Winter Storm)
  8. longrange        — Days 6–10 & 8–14 CPC-matched pattern shifts, holidays & winter snow potential
  9. space            — Major Arkansas night-sky & space events (major meteor showers 2 days before &
                        day of peak, G3+/G4+ aurora watches/storms, AR-visible eclipses, supermoons, R3+/S3+ flares)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import io
import json
import math
import mimetypes
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

# Prevent OpenBLAS / OpenMP from spawning 32-64 threads on 16C/32T Ryzen CPUs
# (which previously exhausted systemd TasksMax=64 and broke ThreadPoolExecutor in Morning posts).
for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "2")

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

try:
    from scipy.ndimage import distance_transform_edt as _distance_transform_edt
except ImportError:  # pragma: no cover
    _distance_transform_edt = None

# ---------------------------------------------------------------------------
# Paths & Environment
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_GEO_DIR = REPO_ROOT / "backend-rs" / "data"
RUNTIME_DATA_DIR = Path(
    os.environ.get("HEELER_DATA_DIR", "/mnt/heeler-data/heeler-weather/data")
)
if not RUNTIME_DATA_DIR.exists():
    RUNTIME_DATA_DIR = DATA_GEO_DIR

ENV_FILE = Path.home() / ".config" / "heeler-weather" / "facebook.env"
STATE_FILE = RUNTIME_DATA_DIR / "fb_autoposter_state.json"
PREVIEW_DIR = RUNTIME_DATA_DIR / "fb_previews"

CT = ZoneInfo("America/Chicago")

API_BASE = os.environ.get("HEELER_LOCAL_API", "http://127.0.0.1:8000").rstrip("/")
OLLAMA_PRIMARY = os.environ.get("HEELER_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_SURGE = os.environ.get("HEELER_OLLAMA_SURGE_URL", "http://127.0.0.1:11435").rstrip("/")
PRIMARY_MODEL = os.environ.get("HEELER_PRIMARY_MODEL", "heeler-met:14b-v6")
SURGE_MODEL = os.environ.get("HEELER_SURGE_MODEL", "heeler-met-surge:7b-v4")

REGIONAL_HUBS = [
    ("little-rock-ar", "Little Rock", 34.7465, -92.2896),
    ("fayetteville-ar", "Fayetteville", 36.0626, -94.1574),
    ("fort-smith-ar", "Fort Smith", 35.3859, -94.3985),
    ("jonesboro-ar", "Jonesboro", 35.8423, -90.7043),
    ("harrison-ar", "Harrison", 36.2298, -93.1077),
    ("hot-springs-ar", "Hot Springs", 34.5037, -93.0552),
    ("russellville-ar", "Russellville", 35.2784, -93.1338),
    ("pine-bluff-ar", "Pine Bluff", 34.2284, -92.0032),
    ("texarkana-ar", "Texarkana", 33.4418, -94.0377),
    ("el-dorado-ar", "El Dorado", 33.2076, -92.6663),
    ("beebe-ar", "Beebe", 35.0726, -91.8915),
]

# Exact 12 Arkansas map reference cities matching website ArkansasBaseMap.tsx
AR_MAP_CITIES = [
    ("Little Rock", 34.7465, -92.2896),
    ("Beebe", 35.0864, -91.9043),
    ("Pine Bluff", 34.2284, -92.0032),
    ("Hot Springs", 34.5037, -93.0552),
    ("Russellville", 35.2784, -93.1338),
    ("Fort Smith", 35.3859, -94.3985),
    ("Fayetteville", 36.0626, -94.1574),
    ("Harrison", 36.2298, -93.1077),
    ("Jonesboro", 35.8423, -90.7043),
    ("Monticello", 33.6290, -91.7910),
    ("El Dorado", 33.2076, -92.6663),
    ("Texarkana", 33.4418, -94.0377),
]

SPC_RANK = {
    "NONE": 0,
    "TSTM": 0,
    "MRGL": 1,
    "SLGT": 2,
    "ENH": 3,
    "MDT": 4,
    "HIGH": 5,
}
SPC_LABELS = {
    "NONE": "Level 0/5 — None",
    "TSTM": "General Thunderstorms",
    "MRGL": "Level 1/5 — Marginal Risk",
    "SLGT": "Level 2/5 — Slight Risk",
    "ENH": "Level 3/5 — Enhanced Risk",
    "MDT": "Level 4/5 — Moderate Risk",
    "HIGH": "Level 5/5 — High Risk",
}
SPC_SHORT_LABELS = {
    "NONE": "0/5 None",
    "TSTM": "T-Storms",
    "MRGL": "1/5 Marginal",
    "SLGT": "2/5 Slight",
    "ENH": "3/5 Enhanced",
    "MDT": "4/5 Moderate",
    "HIGH": "5/5 High",
}
SPC_COLORS = {
    "TSTM": (134, 239, 172, 165),
    "MRGL": (74, 222, 128, 225),
    "SLGT": (250, 204, 21, 240),
    "ENH": (249, 115, 22, 245),
    "MDT": (239, 68, 68, 245),
    "HIGH": (217, 70, 239, 250),
}
HEELER_LEVEL_NAMES = {
    0: "None",
    1: "Marginal",
    2: "Slight",
    3: "Enhanced",
    4: "Moderate",
    5: "High",
}


def heeler_level_label(level: int, sig: int = 0, short: bool = False) -> str:
    lvl = max(0, min(5, int(level or 0)))
    sig_n = int(sig or 0)
    name = HEELER_LEVEL_NAMES.get(lvl, "None")
    sig_short = "High Sig" if sig_n >= 2 else "Sig"
    sig_long = "Heeler High Sig" if sig_n >= 2 else "Heeler Sig"
    if short:
        base = f"{lvl}/5 {name}"
        return f"{base} · {sig_short}" if sig_n >= 1 else base
    base = f"Level {lvl}/5 — {name} Risk" if lvl >= 1 else f"Level {lvl}/5 — {name}"
    return f"{base} ({sig_long})" if sig_n >= 1 else base


def confidence_from_spread(spread_level: Any, avg_spread_f: Any = None) -> tuple[str, tuple[int, int, int]]:
    sl = str(spread_level or "").strip().lower()
    if "low" in sl:
        lbl, col = "High Confidence", (74, 222, 128)
    elif "moderate" in sl or "med" in sl:
        lbl, col = "Medium Confidence", (250, 204, 21)
    else:
        lbl, col = "Low Confidence", (251, 146, 60)
    if avg_spread_f is not None:
        try:
            half = max(2, round(float(avg_spread_f) / 2.0))
            lbl = f"{lbl} (+/-{half}°F)"
        except Exception:
            pass
    return lbl, col


def format_alert_detection(raw: Any) -> str:
    s = str(raw or "").strip()
    u = s.upper()
    if u == "OBSERVED":
        return "Tornado Confirmed on Ground"
    if u == "RADAR INDICATED":
        return "Radar-Detected Rotation"
    if u == "POSSIBLE":
        return "Tornado Possible"
    return s


def format_alert_threat(raw: Any) -> str:
    s = str(raw or "").strip()
    u = s.upper()
    if u == "CATASTROPHIC":
        return "Catastrophic (Life-Threatening)"
    if u == "DESTRUCTIVE":
        return "Destructive (Life-Threatening)"
    if u == "CONSIDERABLE":
        return "Considerable (High Damage)"
    return s


def sanitize_public_weather_text(text: str) -> str:
    """Translate any residual meteorology shorthand into plain Arkansas English."""
    t = text or ""
    t = re.sub(r"\bMRGL(?:\s+risk)?\b", "Marginal Risk", t, flags=re.IGNORECASE)
    t = re.sub(r"\bSLGT(?:\s+risk)?\b", "Slight Risk", t, flags=re.IGNORECASE)
    t = re.sub(r"\bENH(?:\s+risk)?\b", "Enhanced Risk", t, flags=re.IGNORECASE)
    t = re.sub(r"\bMDT(?:\s+risk)?\b", "Moderate Risk", t, flags=re.IGNORECASE)
    t = re.sub(r"\bHatched\s*/\s*CIG\s*Significant\s+Severe\b", "Stronger-Storm Zone", t, flags=re.IGNORECASE)
    t = re.sub(r"\bHatched\s*/\s*CIG\b", "Stronger-Storm Zone", t, flags=re.IGNORECASE)
    t = re.sub(r"\bCIG3\b", "NWS Extreme Intensity Zone (Tier 3)", t, flags=re.IGNORECASE)
    t = re.sub(r"\bCIG2\b", "NWS High-End Intensity Zone (Tier 2)", t, flags=re.IGNORECASE)
    t = re.sub(r"\bCIG1\b", "NWS Stronger-Storm Zone (Tier 1)", t, flags=re.IGNORECASE)
    t = re.sub(r"(?:/|\s)\bCIG\b\s*", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bHSLC\b", "fast-moving low-instability storms", t)
    t = re.sub(r"\b(?:live\s+)?NEXRAD(?:\s+radar)?\b", "live radar", t, flags=re.IGNORECASE)
    t = re.sub(r"\bLIVE\s+METAR\s+FZFG\b", "live airport freezing fog", t, flags=re.IGNORECASE)
    t = re.sub(r"\bMETAR\s+FZFG\b", "airport freezing fog", t, flags=re.IGNORECASE)
    t = re.sub(r"\bFZFG\b", "freezing fog", t, flags=re.IGNORECASE)
    t = re.sub(r"\bMETARs?\b", "airport weather stations", t, flags=re.IGNORECASE)
    t = re.sub(r"\blive\s+live\b", "live", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*\bHatched\b\s*", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"\s+([.,;:!?)])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    # Scrub raw internal model names & storm-scale physics jargon from public Facebook captions
    t = re.sub(r"\bHeeler\s+Severe\s+ML\s+v\d+(?:\.\d+)?\b", "Heeler Model", t, flags=re.IGNORECASE)
    t = re.sub(r"\bML-MOS\s+v\d+(?:\.\d+)?\b", "Arkansas AI calibration", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:Active\s+)?NOAA\s+ProbSevere(?:\s+v\d+)?(?:\s*/\s*MRMS)?(?:\s+radar)?\s+storm\s+cells\b", "Active strong thunderstorms on live radar", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:NOAA\s+)?ProbSevere(?:\s+v\d+)?(?:\s*/\s*MRMS)?\b", "live radar storm tracking", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:NSSL\s+)?MRMS(?:\s+1\s*km)?(?:\s+MESH(?:/AzShear)?)?\b", "live radar", t, flags=re.IGNORECASE)
    t = re.sub(r"\bAzShear\b", "low-level storm rotation", t, flags=re.IGNORECASE)
    t = re.sub(r"\bprobabilities\s+have\s+been\s+fused\s+onto\s+the\s+map\b", "risks are active locally", t, flags=re.IGNORECASE)

    def _cape_plain(m: re.Match[str]) -> str:
        try:
            v = int(m.group(1))
        except Exception:
            return "moderate storm energy"
        if v >= 2500:
            return "high storm energy"
        if v >= 1200:
            return "strong storm energy"
        if v >= 500:
            return "moderate storm energy"
        if v >= 150:
            return "modest storm energy"
        return "limited storm energy"

    t = re.sub(
        r"\bCAPE(?:\s+values)?(?:\s+(?:up\s+to|of|near|around|reaching))?\s*(\d{3,4})\s*(?:J/kg|storm\s+energy)\b",
        _cape_plain,
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\b(\d{3,4})\s*J/kg\b", _cape_plain, t, flags=re.IGNORECASE)
    t = re.sub(r"\b0[-–]1\s*km\s*SRH\s*(?:of\s*)?\d+\s*m[²2]/s[²2]\b", "strong low-level wind spin", t, flags=re.IGNORECASE)
    t = re.sub(r"\bSRH\s*(?:of\s*)?\d+\s*m[²2]/s[²2]\b", "low-level wind spin", t, flags=re.IGNORECASE)
    t = re.sub(r"\bexceed\s+UH\s*[>≥]?\s*25\b", "show rotating storms", t, flags=re.IGNORECASE)
    t = re.sub(r"\bexceed\s+UH\s*[>≥]?\s*75\b", "show strong supercells", t, flags=re.IGNORECASE)
    t = re.sub(r"\bUH\s*[>≥]?\s*150\b", "intense supercell rotation", t, flags=re.IGNORECASE)
    t = re.sub(r"\bUH\s*[>≥]?\s*75\b", "strong supercell rotation", t, flags=re.IGNORECASE)
    t = re.sub(r"\bUH\s*[>≥]?\s*25\b", "rotating storm tracks", t, flags=re.IGNORECASE)
    # Convert raw "XX kt" wind shear mentions to mph
    def _kt_repl(m: re.Match[str]) -> str:
        try:
            mph = round(float(m.group(1)) * 1.15078)
            return f"{mph} mph"
        except Exception:
            return m.group(0)
    t = re.sub(r"\b(\d{2,3})\s*kt\b", _kt_repl, t, flags=re.IGNORECASE)
    # Ensure bullets never glue inline onto the end of a headline ("... — • Bullet") or leave dangling trailing dashes
    t = re.sub(r"[ \t]*[—–-][ \t]*•[ \t]*", "\n\n• ", t)
    t = re.sub(r"[ \t]*[—–-][ \t]*(?=\n+[ \t]*•)", "", t)
    t = re.sub(r"(?<=[:.!?])[ \t]+•[ \t]*", "\n• ", t)
    # Clean stray double spaces and glued em-dashes (preserving newlines)
    t = re.sub(r"[ \t]*—[ \t]*", " — ", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t


def load_env_file(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    if not path.exists():
        return cfg
    try:
        st_mode = path.lstat().st_mode
        if st_mode & 0o077 != 0:
            print(f"[SECURITY WARNING] {path} has permissive mode {oct(st_mode & 0o777)}; run chmod 600!", flush=True)
    except OSError:
        pass
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        cfg[k] = v
    return cfg


_ALLOWED_POST_URL_HOSTS = ("heelerwn.com", ".heelerwn.com", ".weather.gov", ".noaa.gov")


def _scrub_untrusted_urls(text: str) -> str:
    """Allow only official Heeler/NOAA/NWS links in auto-published public Facebook captions."""
    def _repl(match: re.Match[str]) -> str:
        raw_u = match.group(0)
        try:
            host = (urllib.parse.urlparse(raw_u).hostname or "").lower()
            if any(host == h or (h.startswith(".") and host.endswith(h)) for h in _ALLOWED_POST_URL_HOSTS):
                return raw_u
        except Exception:
            pass
        return "[link removed]"
    cleaned = re.sub(r"https?://[^\s<>\"')]+", _repl, text or "")
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)


def _validate_fb_target(page_id: str, version: str) -> None:
    if not str(page_id).isdigit():
        raise ValueError("FB_PAGE_ID must be numeric digits only")
    if not re.fullmatch(r"v\d+\.\d+", str(version)):
        raise ValueError("FB_GRAPH_VERSION must match v<major>.<minor>")


def load_state() -> dict[str, Any]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "last_morning_date": "",
        "last_severe_ts": 0,
        "last_severe_rank": 0,
        "last_severe_sig": "",
        "last_overnight_severe_date": "",
        "last_overnight_severe_ts": 0,
        "last_winter_ts": 0,
        "last_winter_rank": 0,
        "last_winter_sig": "",
        "last_holiday_date": "",
        "last_holiday_ts": 0,
        "last_weekend_sat_date": "",
        "last_weekend_ts": 0,
        "last_longrange_ts": 0,
        "last_longrange_snow_pct": 0,
        "last_space_ts": 0,
        "last_aurora_ts": 0,
        "last_space_aurora_g": 0,
        "posted_space_events": {},
        "posted_alert_ids": {},
        "posted_tornado_watches": [],
        "last_alert_county_ts": {},
        "recent_posts": [],
    }


def save_state(state: dict[str, Any]) -> None:
    import tempfile
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Prune posted_alert_ids older than 72h
    now_ts = dt.datetime.now(dt.timezone.utc).timestamp()
    state["posted_alert_ids"] = {
        k: v for k, v in state.get("posted_alert_ids", {}).items() if now_ts - float(v) < 72 * 3600
    }
    state["posted_tornado_watches"] = [
        w
        for w in state.get("posted_tornado_watches", [])
        if isinstance(w, dict) and now_ts - float(w.get("posted_ts", 0)) < 18 * 3600
    ]
    state["last_alert_county_ts"] = {
        k: v for k, v in state.get("last_alert_county_ts", {}).items() if now_ts - float(v) < 12 * 3600
    }
    state["posted_space_events"] = {
        k: v for k, v in (state.get("posted_space_events") or {}).items() if now_ts - float(v) < 400 * 86400
    }
    state["recent_posts"] = state.get("recent_posts", [])[-30:]
    fd, tmp_name = tempfile.mkstemp(dir=str(STATE_FILE.parent), prefix=".fb_state.")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(state, indent=2))
        os.replace(tmp_name, STATE_FILE)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def http_get_json(url: str, timeout: int = 25, max_bytes: int = 16 * 1024 * 1024) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "HeelerFBPoster/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"Response exceeded {max_bytes} bytes")
    return json.loads(raw.decode("utf-8"))


# ---------------------------------------------------------------------------
# Anti-Repetition Memory & Natural Phrasing Variety Helpers
# ---------------------------------------------------------------------------
_REPETITIVE_CLICHES = (
    "on tap",
    "in store",
    "quiet sunshine",
    "grab the umbrella",
    "bundle up",
    "stay weather aware",
)

_OPENING_STOP_WORDS = {
    "good", "morning", "evening", "hello", "happy", "arkansas", "natural", "state",
    "for", "the", "and", "with", "from", "across", "into", "this", "that", "your",
    "today", "tonight", "tomorrow", "day", "week", "weekend", "weather", "forecast",
    "outlook", "briefing", "heads", "up", "is", "are", "be", "will", "of", "in",
    "on", "to", "a", "an", "as", "at", "by",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "wed", "thu", "fri", "sat", "sun",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
}


def _extract_first_line(text: str) -> str:
    for ln in (text or "").splitlines():
        s = ln.strip()
        if s:
            return s[:200]
    return ""


def _load_recent_post_openings(post_kind: str, limit: int = 4) -> list[tuple[str, str]]:
    """Read recently published opening lines from fb_autoposter_state.json to prevent daily repetition."""
    if not STATE_FILE.exists():
        return []
    try:
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []
    posts = list(reversed(st.get("recent_posts") or []))
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    # Prioritize the most recent posts of the SAME kind first, then fill with latest overall posts
    ordered = [p for p in posts if post_kind and p.get("kind") == post_kind][:3]
    ordered += [p for p in posts if p not in ordered][:2]
    for p in ordered:
        line = _extract_first_line(str(p.get("headline") or p.get("preview") or ""))
        if not line:
            continue
        norm = line.lower()
        if norm in seen:
            continue
        seen.add(norm)
        ts_label = str(p.get("ts") or "")[:10] or "recent"
        out.append((ts_label, line))
        if len(out) >= limit:
            break
    return out


def _opening_content_words(line: str) -> set[str]:
    words = re.findall(r"[a-z]+", (line or "").lower())
    return {w for w in words if len(w) >= 3 and w not in _OPENING_STOP_WORDS}


def _check_repetitive_opening(candidate_text: str, recent_openings: list[tuple[str, str]]) -> str | None:
    """Return a human-readable reason if candidate_text repeats a recent opening line or cliché."""
    if not recent_openings:
        return None
    cand_line = _extract_first_line(candidate_text)
    if not cand_line:
        return None
    cand_lc = cand_line.lower()
    cand_words = _opening_content_words(cand_line)
    cand_prefix = re.findall(r"[a-z]+", cand_lc)[:6]

    # If the last 2 consecutive posts opened with the exact same 3-word greeting (e.g. "Good morning Arkansas"),
    # nudge the model to vary its opener too so it doesn't feel robotic day after day.
    if len(recent_openings) >= 2 and len(cand_prefix) >= 3:
        p0 = re.findall(r"[a-z]+", recent_openings[0][1].lower())[:3]
        p1 = re.findall(r"[a-z]+", recent_openings[1][1].lower())[:3]
        if p0 == p1 == cand_prefix[:3]:
            return f"repeated 3-word opener '{' '.join(cand_prefix[:3])}' used two posts in a row"

    for ts_lbl, prev_line in recent_openings[:3]:
        prev_lc = prev_line.lower()
        prev_words = _opening_content_words(prev_line)
        prev_prefix = re.findall(r"[a-z]+", prev_lc)[:6]

        # 1. Identical or near-identical opening start (first 5+ words)
        if len(cand_prefix) >= 5 and cand_prefix[:5] == prev_prefix[:5]:
            return f"same 5-word opening as {ts_lbl} ('{prev_line[:70]}')"

        # 2. Repeated weather cliché from a recent post
        for cliche in _REPETITIVE_CLICHES:
            if cliche in cand_lc and cliche in prev_lc:
                return f"repeated cliché '{cliche}' already used on {ts_lbl}"

        # 3. High content-word overlap on the headline sentence (Jaccard >= 0.50)
        if cand_words and prev_words:
            overlap = len(cand_words & prev_words)
            union = len(cand_words | prev_words)
            if union > 0 and (overlap / union) >= 0.50:
                return f"headline too similar ({overlap}/{union} shared keywords) to {ts_lbl} ('{prev_line[:70]}')"
    return None


def _daily_variety_hint(post_kind: str) -> str:
    """Deterministic daily angle rotation so multi-day stretches of similar weather still read fresh."""
    day_idx = dt.datetime.now(CT).toordinal()
    if post_kind == "morning":
        angles = (
            "Lead with how the morning feels stepping outside (cold/crisp/mild) and how the afternoon rebounds.",
            "Lead with the sky & travel picture across Arkansas (bright/dry roads, clouds, or rain timing) using active verbs—skip 'Good morning Arkansas!' as the opener.",
            "Lead with the statewide temperature spread from the Ozarks to South Arkansas right up front.",
            "Open with a warm, neighborly Arkansas greeting tailored to the day of the week (e.g., Monday kickoff, midweek check-in, Friday feel) without using 'on tap' or 'in store'.",
            "Lead with practical day-planning advice (jacket layers, sunglasses, umbrella timing, or breeze) straight from today's highs and lows.",
            "Lead with the standout weather headline for today in one crisp sentence, then jump cleanly into the regional breakdown.",
        )
        return angles[day_idx % len(angles)]
    if post_kind == "weekend":
        angles = (
            "Lead by comparing Saturday vs. Sunday at a glance for outdoor plans.",
            "Lead with the best outdoor window of the weekend and any rain or temperature swings to plan around.",
            "Lead with the weekend temperature range from North to South Arkansas and travel comfort.",
        )
        return angles[(day_idx // 7) % len(angles)]
    if post_kind == "longrange":
        angles = (
            "Lead with the main pattern shift heading into next week and week two.",
            "Lead with how temperatures and storm chances trend across the 6–14 day window.",
            "Lead with forecast confidence and the biggest weather signal to watch next week.",
        )
        return angles[day_idx % len(angles)]
    return ""


# ---------------------------------------------------------------------------
# Local Ollama Meteorologist AI Writer (heeler-met:14b-v6 -> surge fallback)
# ---------------------------------------------------------------------------
def call_local_meteorologist_ai(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 440,
    post_kind: str = "",
) -> str | None:
    targets: list[tuple[str, str, int]] = []
    seen_targets: set[tuple[str, str]] = set()
    for base_u, mdl, to_s in (
        (OLLAMA_PRIMARY, PRIMARY_MODEL, 45),
        (OLLAMA_SURGE, SURGE_MODEL, 35),
    ):
        base_clean = (base_u or "").strip().rstrip("/")
        mdl_clean = (mdl or "").strip()
        if not base_clean or not mdl_clean or (base_clean, mdl_clean) in seen_targets:
            continue
        seen_targets.add((base_clean, mdl_clean))
        targets.append((base_clean, mdl_clean, to_s))
    # Keep life-safety alerts tight & deterministic; allow natural phrasing variety on routine forecasts
    if post_kind == "alert":
        base_temp = 0.12
        recent_openings: list[tuple[str, str]] = []
    elif post_kind in ("severe", "overnight_severe", "winter"):
        base_temp = 0.24
        recent_openings = _load_recent_post_openings(post_kind, limit=3)
    else:
        base_temp = 0.38
        recent_openings = _load_recent_post_openings(post_kind, limit=4)

    freshness_lines: list[str] = []
    if recent_openings:
        freshness_lines.append("RECENTLY PUBLISHED POST OPENINGS (DO NOT REUSE these openings, wording, or clichés):")
        for ts_lbl, prev_line in recent_openings:
            freshness_lines.append(f"- [{ts_lbl}] {prev_line}")
        freshness_lines.append(
            "FRESHNESS & FORMAT RULE: Write a genuinely fresh opening sentence (different wording & opener than above — NEVER use 'on tap' or 'in store'). "
            "Still keep the exact 1-line headline + 3–4 short regional '•' bullet lines (natural English, never raw 'High X / Low Y range' shorthand) + the required heelerwn.com link. "
            "Every number, city, and risk level must stay 100% exact from the facts."
        )
    angle_hint = _daily_variety_hint(post_kind)
    if angle_hint:
        freshness_lines.append(f"Today's preferred framing angle: {angle_hint}")

    enriched_prompt = (
        user_prompt.rstrip() + "\n\n" + "\n".join(freshness_lines)
        if freshness_lines
        else user_prompt
    )

    for base, model, timeout in targets:
        attempt_prompt = enriched_prompt
        for attempt in range(2 if (recent_openings or post_kind == "morning") else 1):
            temp = min(0.60, base_temp + (0.20 * attempt))
            payload = json.dumps(
                {
                    "model": model,
                    "stream": False,
                    "think": False,
                    "options": {
                        "temperature": temp,
                        "top_p": 0.90 if temp >= 0.30 else 0.85,
                        "top_k": 40 if temp >= 0.30 else 30,
                        "min_p": 0.05,
                        "repeat_penalty": 1.08,
                        "num_predict": max_tokens,
                    },
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": attempt_prompt},
                    ],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw_chat = resp.read(4 * 1024 * 1024 + 1)
                    if len(raw_chat) > 4 * 1024 * 1024:
                        raise ValueError("Ollama chat response exceeded 4 MiB")
                    data = json.loads(raw_chat.decode("utf-8"))
                    txt = (data.get("message", {}).get("content") or "").strip()
                    # Strip any leaked <think>...</think> reasoning blocks (including unclosed <think>)
                    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL)
                    txt = re.sub(r"<think>.*$", "", txt, flags=re.DOTALL).strip()
                    if not txt or len(txt) < 40 or re.search(r"[\u3000-\u30ff\u4e00-\u9fff\uff00-\uffef]", txt):
                        break
                    # Reject truncated mid-sentence outputs when num_predict was exhausted
                    if data.get("done_reason") == "length":
                        # Trim back to last clean sentence boundary if mostly complete, else reject
                        last_end = max(txt.rfind("."), txt.rfind("!"), txt.rfind("?"))
                        if last_end >= int(len(txt) * 0.65):
                            txt = txt[: last_end + 1].strip()
                        else:
                            print(f"[fb-poster] Ollama {model} truncated mid-sentence (done_reason=length); retrying fallback.", file=sys.stderr)
                            break
                    # Clean accidental markdown headings/code fences and raw SPC acronyms for Facebook readability
                    txt = re.sub(r"^```[a-zA-Z]*\n?|```$", "", txt).strip()
                    txt = re.sub(r"\*\*(.+?)\*\*", r"\1", txt)
                    txt = re.sub(r"^#+\s*", "", txt, flags=re.MULTILINE)
                    txt = sanitize_public_weather_text(txt)
                    # Put trailing heelerwn.com link on its own clean paragraph line if attached to a bullet
                    txt = re.sub(r"([.!?])\s+(https://heelerwn\.com\S*)\s*$", r"\1\n\n\2", txt)
                    if re.search(r"\bPDS\b", txt) and "Particularly Dangerous Situation" not in txt:
                        txt = re.sub(r"\bPDS\b", "Particularly Dangerous Situation (PDS)", txt, count=1)
                    # Verify final non-URL prose line ends cleanly without chopping URLs like heelerwn.com/severe or emojis
                    raw_lines = txt.splitlines()
                    url_tail: list[str] = []
                    while raw_lines and (not raw_lines[-1].strip() or "http" in raw_lines[-1] or "heelerwn.com" in raw_lines[-1]):
                        url_tail.insert(0, raw_lines.pop())
                    prose = "\n".join(raw_lines).strip()
                    if prose:
                        last_ch = prose[-1]
                        if last_ch not in ".!?)°\"'%" and ord(last_ch) < 128:
                            last_end = max(prose.rfind("."), prose.rfind("!"), prose.rfind("?"))
                            if last_end >= 40:
                                prose = prose[: last_end + 1].strip()
                    txt = "\n".join([p for p in [prose, "\n".join(url_tail).strip()] if p]).strip()
                    # Active numeric/tier sanity guard before publishing: reject ungrounded SPC tiers
                    # or emergency/warning phrases not present anywhere in the structured prompt facts!
                    prompt_lc = (user_prompt or "").lower()
                    txt_lc = txt.lower()
                    hallucinated_tier = False
                    for tier_phrase in (
                        "high risk",
                        "moderate risk",
                        "enhanced risk",
                        "slight risk",
                        "tornado emergency",
                        "tornado warning",
                        "tornado watch",
                        "flash flood emergency",
                        "ice storm",
                    ):
                        negated = (
                            f"no {tier_phrase}" in txt_lc
                            or f"not under a {tier_phrase}" in txt_lc
                            or f"without a {tier_phrase}" in txt_lc
                        )
                        if tier_phrase in txt_lc and not negated and tier_phrase not in prompt_lc:
                            hallucinated_tier = True
                            break
                    if hallucinated_tier:
                        print(f"[fb-poster] Rejected ungrounded tier in Ollama {model} caption; falling back.", file=sys.stderr)
                        break
                    # E-02 Life-Safety Downward False-Reassurance Gate (Fadurudeen 2026):
                    # Never allow calming/reassurance prose when an urgent NWS Warning/Emergency is in the prompt facts!
                    urgent_in_prompt = any(
                        uw in prompt_lc
                        for uw in (
                            "tornado warning",
                            "tornado emergency",
                            "flash flood warning",
                            "flash flood emergency",
                            "severe thunderstorm warning",
                            "ice storm warning",
                            "blizzard warning",
                            "winter storm warning",
                        )
                    )
                    false_reassurance = urgent_in_prompt and any(
                        fr in txt_lc
                        for fr in (
                            "quiet weather",
                            "quiet conditions",
                            "calm conditions",
                            "no severe",
                            "no significant weather",
                            "all clear",
                            "benign weather",
                            "limited storm energy",
                            "safe to ignore",
                        )
                    )
                    if false_reassurance:
                        print(f"[fb-poster] Rejected false-reassurance phrasing during active NWS warning in {model}; falling back.", file=sys.stderr)
                        break
                    # Reject hallucinated features Heeler Weather Network does not offer (e.g., "daily video updates")
                    phantom_features = ("video update", "daily video", "livestream", "live stream", "podcast", "tv broadcast")
                    if any(pf in txt_lc and pf not in prompt_lc for pf in phantom_features):
                        print(f"[fb-poster] Rejected hallucinated feature in Ollama {model} caption; falling back.", file=sys.stderr)
                        break
                    # Anti-repetition & format gate: if the opening repeats yesterday's headline/cliché (or drops bullets on morning posts), rewrite once!
                    rep_reason = _check_repetitive_opening(txt, recent_openings)
                    if not rep_reason and post_kind == "morning" and txt.count("•") < 2:
                        rep_reason = "missing regional '•' bullet points"
                    if rep_reason and attempt == 0:
                        print(f"[fb-poster] Repetitive/unformatted draft ({rep_reason}); rewriting cleanly...", file=sys.stderr)
                        attempt_prompt = (
                            enriched_prompt
                            + f"\n\nREWRITE REQUIRED: Your draft opened with '{_extract_first_line(txt)}' and failed check ({rep_reason}). "
                            "Write a completely fresh, original opening sentence (do NOT start with the same greeting or clichés) followed by 3–4 crisp '•' regional bullet points and the link."
                        )
                        continue
                    return txt
            except Exception as exc:
                print(f"[fb-poster] Ollama {model} at {base} skipped: {exc}", file=sys.stderr)
                break
    return None


# ---------------------------------------------------------------------------
# Crisp 1200x630 Broadcast Graphic Renderer (PIL + Exact AR County GeoJSON)
# ---------------------------------------------------------------------------
FONT_CANDIDATES_BOLD = [
    "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
]
FONT_CANDIDATES_REG = [
    "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (FONT_CANDIDATES_BOLD if bold else FONT_CANDIDATES_REG):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def clean_glyphs(text: str) -> str:
    return text.replace("≥", ">=").replace("≤", "<=").replace("–", "-").replace("—", "-")


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int, max_lines: int = 4) -> list[str]:
    words = clean_glyphs(text or "").split()
    lines: list[str] = []
    cur = ""
    truncated = False
    for idx, w in enumerate(words):
        test = (cur + " " + w).strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width or not cur:
            cur = test
        else:
            lines.append(cur)
            if len(lines) >= max_lines:
                truncated = True
                cur = ""
                break
            cur = w
    if cur and len(lines) < max_lines:
        lines.append(cur)
    elif cur and len(lines) >= max_lines:
        truncated = True
    if truncated and lines:
        # Cleanly finish the final line on a full word boundary with an ellipsis (never mid-word!)
        last = lines[-1].rstrip(".,;:—- ")
        while last:
            cand = last + "..."
            bbox = draw.textbbox((0, 0), cand, font=font)
            if bbox[2] - bbox[0] <= max_width or " " not in last:
                lines[-1] = cand
                break
            last = last.rsplit(" ", 1)[0].rstrip(".,;:—- ")
    return lines


def fit_single_line(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> str:
    lines = wrap_text(draw, (text or "").replace("\n", " "), font, max_width, max_lines=1)
    return lines[0] if lines else ""


def format_ct_timestamp(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    try:
        parsed = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=CT)
        else:
            parsed = parsed.astimezone(CT)
        return parsed.strftime("%a, %b %-d · %-I:%M %p %Z")
    except Exception:
        return s[:19].replace("T", " ")


def load_geojson(name: str) -> dict[str, Any]:
    p = DATA_GEO_DIR / name
    if not p.exists():
        return {"type": "FeatureCollection", "features": []}
    return json.loads(p.read_text(encoding="utf-8"))


class MapProjector:
    """Web Mercator projector mapping Arkansas + tight border into a target pixel box."""

    def __init__(
        self,
        box: tuple[int, int, int, int],
        lat_min: float = 32.85,
        lat_max: float = 36.65,
        lon_min: float = -94.85,
        lon_max: float = -89.45,
    ):
        self.x0, self.y0, self.x1, self.y1 = box
        self.w = self.x1 - self.x0
        self.h = self.y1 - self.y0
        self.mx0 = self._merc_x(lon_min)
        self.mx1 = self._merc_x(lon_max)
        self.my0 = self._merc_y(lat_max)  # top
        self.my1 = self._merc_y(lat_min)  # bottom
        scale_x = self.w / (self.mx1 - self.mx0)
        scale_y = self.h / (self.my1 - self.my0)
        self.scale = min(scale_x, scale_y)
        used_w = (self.mx1 - self.mx0) * self.scale
        used_h = (self.my1 - self.my0) * self.scale
        self.pad_x = self.x0 + (self.w - used_w) / 2.0
        self.pad_y = self.y0 + (self.h - used_h) / 2.0

    @staticmethod
    def _merc_x(lon: float) -> float:
        return math.radians(lon)

    @staticmethod
    def _merc_y(lat: float) -> float:
        lat_c = max(-85.0, min(85.0, lat))
        return -math.log(math.tan(math.pi / 4.0 + math.radians(lat_c) / 2.0))

    def pt(self, lon: float, lat: float) -> tuple[float, float]:
        x = self.pad_x + (self._merc_x(lon) - self.mx0) * self.scale
        y = self.pad_y + (self._merc_y(lat) - self.my0) * self.scale
        return (x, y)


def iter_geojson_rings(geom: dict[str, Any]) -> list[list[tuple[float, float]]]:
    if not geom:
        return []
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    rings: list[list[tuple[float, float]]] = []
    if gtype == "Polygon":
        if coords:
            rings.append([(c[0], c[1]) for c in coords[0]])
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly:
                rings.append([(c[0], c[1]) for c in poly[0]])
    return rings


def composite_clipped(
    canvas: Image.Image,
    overlay: Image.Image,
    map_box: tuple[int, int, int, int],
    radius: int = 18,
    round_bottom: bool = True,
) -> None:
    """Alpha-composite overlay onto canvas clipped cleanly to map_box (optionally flat-bottom for docked legend)."""
    mask = Image.new("L", canvas.size, 0)
    md = ImageDraw.Draw(mask)
    if round_bottom or radius <= 0:
        md.rounded_rectangle(map_box, radius=radius, fill=255)
    else:
        x0, y0, x1, y1 = map_box
        md.rounded_rectangle(map_box, radius=radius, fill=255)
        md.rectangle((x0, max(y0, y1 - radius), x1, y1), fill=255)
    clipped_alpha = ImageChops.multiply(overlay.getchannel("A"), mask)
    clipped = overlay.copy()
    clipped.putalpha(clipped_alpha)
    canvas.alpha_composite(clipped)


_OSM_Z = 7
_OSM_TX0, _OSM_TX1 = 29, 32  # 4 cols covering lon -98.44..-87.19
_OSM_TY0, _OSM_TY1 = 49, 51  # 3 rows covering lat 38.82..31.95 (12 tiles total, cached once!)


def _load_or_cache_osm_mosaic() -> Image.Image | None:
    """Fetch & stitch 12 static OpenStreetMap z=7 tiles covering Arkansas ONCE and cache permanently on disk."""
    cache_path = RUNTIME_DATA_DIR / f"fb_osm_raw_z{_OSM_Z}.png"
    if cache_path.exists():
        try:
            return Image.open(cache_path).convert("RGB")
        except Exception:
            pass
    cols = _OSM_TX1 - _OSM_TX0 + 1
    rows = _OSM_TY1 - _OSM_TY0 + 1
    mosaic = Image.new("RGB", (cols * 256, rows * 256), (22, 28, 38))
    ok = 0
    for ty in range(_OSM_TY0, _OSM_TY1 + 1):
        for tx in range(_OSM_TX0, _OSM_TX1 + 1):
            url = f"https://tile.openstreetmap.org/{_OSM_Z}/{tx}/{ty}.png"
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "HeelerWeatherNetwork-MapCache/1.0 (https://heelerwn.com)"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    raw_tile = resp.read(2 * 1024 * 1024 + 1)
                    if len(raw_tile) > 2 * 1024 * 1024:
                        return None
                    tile = Image.open(io.BytesIO(raw_tile)).convert("RGB")
                mosaic.paste(tile, ((tx - _OSM_TX0) * 256, (ty - _OSM_TY0) * 256))
                ok += 1
            except Exception:
                return None
    if ok == cols * rows:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            mosaic.save(cache_path, "PNG", optimize=True)
        except Exception:
            pass
        return mosaic
    return None


def _style_osm_tile_image(rgb_img: Image.Image, monochrome: bool = True) -> Image.Image:
    """Replicate website CSS filters `.heeler-osm-dark-mono` / `.heeler-osm-dark` from index.css."""
    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    # CSS invert(100%)
    inv = 1.0 - arr
    if monochrome:
        # CSS grayscale(100%) brightness(78%) contrast(102%) + subtle cool dark slate cast matching heelerwn.com
        lum = 0.2126 * inv[:, :, 0] + 0.7152 * inv[:, :, 1] + 0.0722 * inv[:, :, 2]
        lum = np.clip((lum * 0.78 - 0.5) * 1.08 + 0.5, 0.0, 1.0)
        # Subtle website cool slate tint (keeps basemap strictly neutral dark grey-slate)
        r = np.clip(lum * 0.90 + 0.012, 0.0, 1.0)
        g = np.clip(lum * 0.97 + 0.018, 0.0, 1.0)
        b = np.clip(lum * 1.04 + 0.028, 0.0, 1.0)
        out = np.stack([r, g, b], axis=-1)
    else:
        # CSS invert(100%) hue-rotate(180deg) brightness(86%) contrast(94%) saturate(22%)
        # Exact 180-deg hue rotation matrix (W3C Filter Effects spec)
        r0, g0, b0 = inv[:, :, 0], inv[:, :, 1], inv[:, :, 2]
        rh = -0.574 * r0 + 1.430 * g0 + 0.144 * b0
        gh = 0.426 * r0 + 0.430 * g0 + 0.144 * b0
        bh = 0.426 * r0 + 1.430 * g0 - 0.856 * b0
        lum = 0.2126 * rh + 0.7152 * gh + 0.0722 * bh
        sat = 0.24
        r = lum + sat * (rh - lum)
        g = lum + sat * (gh - lum)
        b = lum + sat * (bh - lum)
        out = np.stack([r, g, b], axis=-1)
        out = np.clip((out * 0.84 - 0.5) * 0.98 + 0.5, 0.0, 1.0)
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")


def _render_osm_basemap_crop(
    proj: MapProjector,
    map_box: tuple[int, int, int, int],
    monochrome: bool = True,
) -> Image.Image | None:
    """Crop & project the cached z=7 OSM mosaic to align sub-pixel with MapProjector(map_box)."""
    mosaic = _load_or_cache_osm_mosaic()
    if mosaic is None:
        return None
    x0, y0, x1, y1 = map_box
    W = max(1, int(x1 - x0))
    H = max(1, int(y1 - y0))

    # Inverse-project map_box corners to Web Mercator radians (exact match to MapProjector.pt)
    mx_left = proj.mx0 + (x0 - proj.pad_x) / proj.scale
    mx_right = proj.mx0 + (x1 - proj.pad_x) / proj.scale
    my_top = proj.my0 + (y0 - proj.pad_y) / proj.scale
    my_bot = proj.my0 + (y1 - proj.pad_y) / proj.scale

    world_px = 256.0 * (2**_OSM_Z)
    # OSM Web Mercator world pixels: wx = ((mx + pi) / (2*pi)) * world_px, wy = ((my + pi) / (2*pi)) * world_px
    wx0 = ((mx_left + math.pi) / (2.0 * math.pi)) * world_px - _OSM_TX0 * 256.0
    wx1 = ((mx_right + math.pi) / (2.0 * math.pi)) * world_px - _OSM_TX0 * 256.0
    wy0 = ((my_top + math.pi) / (2.0 * math.pi)) * world_px - _OSM_TY0 * 256.0
    wy1 = ((my_bot + math.pi) / (2.0 * math.pi)) * world_px - _OSM_TY0 * 256.0

    if wx0 < 0 or wy0 < 0 or wx1 > mosaic.width or wy1 > mosaic.height:
        return None

    # Sub-pixel affine transform crop so highways/rivers/towns align 100% with GeoJSON counties & state border!
    sx = (wx1 - wx0) / float(W)
    sy = (wy1 - wy0) / float(H)
    cropped = mosaic.transform(
        (W, H),
        Image.Transform.AFFINE,
        (sx, 0.0, wx0, 0.0, sy, wy0),
        resample=Image.Resampling.BICUBIC,
    )
    return _style_osm_tile_image(cropped, monochrome=monochrome)


def draw_arkansas_base(
    canvas: Image.Image,
    map_box: tuple[int, int, int, int],
    round_bottom: bool = True,
    radius: int = 16,
    monochrome: bool = True,
) -> MapProjector:
    """Website-matched real OpenStreetMap dark basemap + Arkansas/border counties + crisp white AR border."""
    proj = MapProjector(map_box)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    x0, y0, x1, y1 = map_box

    osm_crop = _render_osm_basemap_crop(proj, map_box, monochrome=monochrome)
    states = load_geojson("us_states.geojson")
    counties = load_geojson("ar_counties.geojson")
    buf_counties = load_geojson("ar_buffer_counties.geojson")

    if osm_crop is not None:
        overlay.paste(osm_crop, (x0, y0))
        # Subtle surrounding state & border-county lines matching website ArkansasBaseMap.tsx
        for feat in buf_counties.get("features", []):
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    d.line(pts + [pts[0]], fill=(100, 116, 139, 95), width=1)
        for feat in counties.get("features", []):
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    d.line(pts + [pts[0]], fill=(118, 136, 158, 125), width=1)
        for feat in states.get("features", []):
            name = (feat.get("properties", {}).get("name") or feat.get("properties", {}).get("NAME") or "").lower()
            if name != "arkansas":
                for ring in iter_geojson_rings(feat.get("geometry") or {}):
                    pts = [proj.pt(lon, lat) for lon, lat in ring]
                    if len(pts) >= 3:
                        d.line(pts + [pts[0]], fill=(148, 163, 184, 125), width=1)
    else:
        # Clean offline vector fallback
        d.rectangle(map_box, fill=(17, 23, 31, 255))
        for feat in states.get("features", []):
            name = (feat.get("properties", {}).get("name") or feat.get("properties", {}).get("NAME") or "").lower()
            fill = (27, 35, 46, 255) if name == "arkansas" else (20, 27, 36, 255)
            outline = (74, 88, 108, 190) if name == "arkansas" else (52, 65, 82, 175)
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    d.polygon(pts, fill=fill, outline=outline)
        for feat in buf_counties.get("features", []):
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    d.line(pts + [pts[0]], fill=(48, 60, 76, 130), width=1)
        for feat in counties.get("features", []):
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    d.polygon(pts, fill=(28, 37, 49, 255), outline=(66, 80, 99, 165))

    # Crisp white Arkansas state border (also reinforced above fills via draw_arkansas_borders_top)
    for feat in states.get("features", []):
        name = (feat.get("properties", {}).get("name") or feat.get("properties", {}).get("NAME") or "").lower()
        if name == "arkansas":
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    d.line(pts + [pts[0]], fill=(9, 13, 22, 185), width=5)
                    d.line(pts + [pts[0]], fill=(248, 250, 252, 240), width=3)

    composite_clipped(canvas, overlay, map_box, radius=radius, round_bottom=round_bottom)
    return proj


def draw_map_attribution(d: ImageDraw.ImageDraw, map_box: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    """Subtle bottom-right OpenStreetMap ODbL attribution pill matching Leaflet on heelerwn.com."""
    x0, y0, x1, y1 = map_box
    f = load_font(10, bold=False)
    txt = "© OpenStreetMap (ODbL) · Heeler Weather Network"
    bb = d.textbbox((0, 0), txt, font=f)
    tw = (bb[2] - bb[0]) + 10
    th = 16
    ax0 = x1 - tw - 4
    ay0 = y1 - th - 4
    d.rounded_rectangle((ax0, ay0, x1 - 4, y1 - 4), radius=4, fill=(9, 13, 22, 185))
    d.text((ax0 + 5, ay0 + 2), txt, fill=(186, 198, 214, 230), font=f)
    return (float(ax0), float(ay0), float(x1 - 4), float(y1 - 4))


def draw_map_status_pill(
    d: ImageDraw.ImageDraw,
    map_box: tuple[int, int, int, int],
    text: str,
) -> tuple[float, float, float, float]:
    """Website-matched bottom-left dark status pill inside map viewport (`AR Max · Heeler 10% (Sig) · NWS 2/5 (T1)`)."""
    x0, y0, x1, y1 = map_box
    f = load_font(11, bold=True)
    clean_t = clean_glyphs(text)
    bb = d.textbbox((0, 0), clean_t, font=f)
    pw = (bb[2] - bb[0]) + 16
    ph = 22
    px0 = x0 + 8
    py0 = y1 - ph - 8
    d.rounded_rectangle((px0, py0, px0 + pw, py0 + ph), radius=6, fill=(9, 13, 22, 232), outline=(71, 85, 105, 190), width=1)
    d.text((px0 + 8, py0 + 4), clean_t, fill=(241, 245, 249, 255), font=f)
    return (float(px0), float(py0), float(px0 + pw), float(py0 + ph))


def draw_arkansas_borders_top(overlay: Image.Image, proj: MapProjector) -> None:
    """Re-stroke subtle AR county lines + crisp bright white Arkansas border ABOVE translucent fills
    (exact Leaflet overlayPane z-order used on heelerwn.com)."""
    od = ImageDraw.Draw(overlay)
    counties = load_geojson("ar_counties.geojson")
    for feat in counties.get("features", []):
        for ring in iter_geojson_rings(feat.get("geometry") or {}):
            pts = [proj.pt(lon, lat) for lon, lat in ring]
            if len(pts) >= 3:
                od.line(pts + [pts[0]], fill=(186, 200, 220, 44), width=1)

    states = load_geojson("us_states.geojson")
    for feat in states.get("features", []):
        name = (feat.get("properties", {}).get("name") or feat.get("properties", {}).get("NAME") or "").lower()
        if name == "arkansas":
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    od.line(pts + [pts[0]], fill=(9, 13, 22, 180), width=5)
                    od.line(pts + [pts[0]], fill=(248, 250, 252, 242), width=3)


def _arkansas_pixel_mask(proj: MapProjector, map_box: tuple[int, int, int, int]) -> np.ndarray:
    """Boolean mask (H, W) of pixels strictly inside Arkansas (used for clean pill placement)."""
    x0, y0, x1, y1 = map_box
    W = max(1, int(x1 - x0))
    H = max(1, int(y1 - y0))
    mask_img = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask_img)
    states = load_geojson("us_states.geojson")
    for feat in states.get("features", []):
        name = (feat.get("properties", {}).get("name") or feat.get("properties", {}).get("NAME") or "").lower()
        if name == "arkansas":
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts_local = [(px - x0, py - y0) for px, py in (proj.pt(lon, lat) for lon, lat in ring)]
                if len(pts_local) >= 3:
                    md.polygon(pts_local, fill=255)
    return np.array(mask_img, dtype=np.uint8) > 0


def draw_website_city_pins(
    d: ImageDraw.ImageDraw,
    proj: MapProjector,
    map_box: tuple[int, int, int, int],
    cities: list[tuple[str, float, float]] | None = None,
) -> list[tuple[float, float, float, float]]:
    """Website-style crisp white-ringed city pins + dark-haloed white city names (zero giant covering boxes).
    Returns exact AABB pixel boxes of every pin + label for collision-free floating zone pill placement."""
    x0, y0, x1, y1 = map_box
    f_city = load_font(13, bold=True)
    boxes: list[tuple[float, float, float, float]] = []
    for name, lat, lon in (cities or AR_MAP_CITIES):
        px, py = proj.pt(lon, lat)
        if not (x0 + 6 <= px <= x1 - 6 and y0 + 6 <= py <= y1 - 6):
            continue
        r = 4.2
        d.ellipse(
            (px - r, py - r, px + r, py + r),
            fill=(15, 23, 42, 240),
            outline=(255, 255, 255, 248),
            width=2,
        )
        bb = d.textbbox((0, 0), name, font=f_city)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        tx = px + 8
        ty = py - th / 2 - 2
        if tx + tw > x1 - 10:
            tx = px - 8 - tw
        d.text(
            (tx, ty),
            name,
            fill=(248, 250, 252, 252),
            font=f_city,
            stroke_width=3,
            stroke_fill=(9, 13, 22, 238),
        )
        boxes.append((min(px - r, tx) - 2, min(py - r, ty) - 2, max(px + r, tx + tw) + 3, max(py + r, ty + th + 2) + 2))
    return boxes


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 4.0) -> float:
    ox = min(a[2] + pad, b[2]) - max(a[0] - pad, b[0])
    oy = min(a[3] + pad, b[3]) - max(a[1] - pad, b[1])
    return (ox * oy) if (ox > 0 and oy > 0) else 0.0


def _pick_clean_pill_anchor(
    candidates_px: list[tuple[float, float]],
    pill_w: float,
    pill_h: float,
    map_box: tuple[int, int, int, int],
    used_boxes: list[tuple[float, float, float, float]],
) -> tuple[tuple[float, float], tuple[float, float, float, float]] | None:
    """Pick the cleanest interior pixel anchor for a floating zone pill without touching city names or other pills."""
    if not candidates_px:
        return None
    x0, y0, x1, y1 = map_box
    hw, hh = pill_w / 2.0, pill_h / 2.0
    avg_x = sum(p[0] for p in candidates_px) / len(candidates_px)
    avg_y = sum(p[1] for p in candidates_px) / len(candidates_px)

    best: tuple[tuple[float, float], tuple[float, float, float, float]] | None = None
    best_score = -1e18
    for px, py in candidates_px:
        box = (px - hw, py - hh, px + hw, py + hh)
        if box[0] < x0 + 10 or box[2] > x1 - 10 or box[1] < y0 + 10 or box[3] > y1 - 10:
            continue
        hit = False
        for ub in used_boxes:
            if _boxes_overlap(box, ub, pad=5.0) > 0:
                hit = True
                break
        if hit:
            continue
        dist = math.hypot(px - avg_x, py - avg_y)
        score = -dist
        if score > best_score:
            best_score = score
            best = ((px, py), box)
    return best


def measure_zone_pill(d: ImageDraw.ImageDraw, tag: str) -> tuple[float, float]:
    f = load_font(12, bold=True)
    bb = d.textbbox((0, 0), clean_glyphs(tag), font=f)
    return (float((bb[2] - bb[0]) + 26), 22.0)


def draw_zone_pill(
    d: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    tag: str,
    accent_rgb: tuple[int, int, int],
    border_style: str = "solid",
    hatched: bool = False,
    text_rgb: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw a website-matched floating zone pill (`• NWS 2/5`, `• NWS Tier 1`, `■ Heeler 10-15%`, `/// Heeler Sig`)."""
    f = load_font(12, bold=True)
    clean_tag = clean_glyphs(tag)
    pw, ph = measure_zone_pill(d, clean_tag)
    x0 = int(round(cx - pw / 2))
    y0 = int(round(cy - ph / 2))
    x1 = int(round(x0 + pw))
    y1 = int(round(y0 + ph))

    # Crisp subtle drop shadow
    d.rounded_rectangle((x0 + 1, y0 + 2, x1 + 1, y1 + 2), radius=6, fill=(0, 0, 0, 140))
    # Dark badge fill
    d.rounded_rectangle((x0, y0, x1, y1), radius=6, fill=(9, 13, 22, 238))
    if border_style == "solid":
        d.rounded_rectangle((x0, y0, x1, y1), radius=6, outline=(*accent_rgb, 240), width=2)
    else:
        # Subtle inner tint border + dashed/dotted perimeter accent matching website pills
        d.rounded_rectangle((x0, y0, x1, y1), radius=6, outline=(*accent_rgb, 110), width=1)
        perim = [(x0 + 4, y0), (x1 - 4, y0), (x1, y0 + 4), (x1, y1 - 4), (x1 - 4, y1), (x0 + 4, y1), (x0, y1 - 4), (x0, y0 + 4), (x0 + 4, y0)]
        pat = [3.0, 3.0] if border_style == "dotted" else [6.0, 4.0]
        draw_styled_polyline(d, perim, color=(*accent_rgb, 245), width=2, pattern=pat, halo_color=None)

    mid_y = (y0 + y1) / 2.0
    if hatched:
        sx0, sy0, sx1, sy1 = x0 + 6, int(mid_y - 5), x0 + 17, int(mid_y + 5)
        d.rounded_rectangle((sx0, sy0, sx1, sy1), radius=2, fill=(14, 116, 144, 165), outline=(186, 230, 253, 240), width=1)
        d.line([(sx0 + 1, sy1 - 1), (sx0 + 6, sy0 + 1)], fill=(205, 238, 255, 255), width=1)
        d.line([(sx0 + 5, sy1 - 1), (sx1 - 1, sy0 + 1)], fill=(205, 238, 255, 255), width=1)
        tx = x0 + 21
    elif border_style == "solid":
        d.rounded_rectangle((x0 + 7, int(mid_y - 4), x0 + 15, int(mid_y + 4)), radius=2, fill=(*accent_rgb, 255))
        tx = x0 + 19
    else:
        d.ellipse((x0 + 7, int(mid_y - 3.5), x0 + 14, int(mid_y + 3.5)), fill=(*accent_rgb, 255))
        tx = x0 + 19
    d.text((tx, y0 + 3), clean_tag, fill=(*text_rgb, 255), font=f)


def draw_header_footer(
    canvas: Image.Image,
    badge_text: str,
    badge_color: tuple[int, int, int],
    title: str,
    subtitle: str,
    footer_right: str,
    badge_text_color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    d = ImageDraw.Draw(canvas)
    # Top bar accent strip
    d.rectangle((0, 0, 1200, 6), fill=badge_color)

    # Badge pill
    f_badge = load_font(15, bold=True)
    bb = d.textbbox((0, 0), badge_text, font=f_badge)
    bw = (bb[2] - bb[0]) + 24
    d.rounded_rectangle((36, 22, 36 + bw, 50), radius=14, fill=badge_color)
    d.text((48, 26), badge_text, fill=badge_text_color, font=f_badge)

    # Timestamp top-right
    now_str = dt.datetime.now(CT).strftime("%a, %b %-d · %-I:%M %p %Z")
    f_time = load_font(16, bold=False)
    tb = d.textbbox((0, 0), now_str, font=f_time)
    d.text((1164 - (tb[2] - tb[0]), 26), now_str, fill=(148, 163, 184), font=f_time)

    # Main Title & Subtitle (auto-step title size 31->28->25->22 so long headlines fit cleanly without "...")
    clean_title = clean_glyphs((title or "").replace("\n", " ").strip())
    f_title = load_font(31, bold=True)
    title_y = 58
    for sz, ty in ((31, 58), (28, 60), (25, 62), (22, 64)):
        cand_font = load_font(sz, bold=True)
        tb_t = d.textbbox((0, 0), clean_title, font=cand_font)
        f_title = cand_font
        title_y = ty
        if (tb_t[2] - tb_t[0]) <= 1128:
            break
    f_sub = load_font(17, bold=False)
    safe_title = fit_single_line(d, clean_title, f_title, 1128)
    safe_sub = fit_single_line(d, subtitle, f_sub, 1128)
    d.text((36, title_y), safe_title, fill=(248, 250, 252), font=f_title)
    d.text((36, 98), safe_sub, fill=(148, 163, 184), font=f_sub)

    # Footer bar (dynamic to canvas height so 1200x630 & 1200x750 both align cleanly)
    ch = canvas.height
    line_y = ch - 46
    d.line((36, line_y, 1164, line_y), fill=(40, 56, 82), width=1)
    f_brand = load_font(17, bold=True)
    f_url = load_font(16, bold=False)
    logo_path = REPO_ROOT / "frontend" / "public" / "logo-heelerwn.png"
    text_x = 36
    if logo_path.exists():
        try:
            badge = Image.open(logo_path).convert("RGBA").resize((34, 34), Image.Resampling.LANCZOS)
            canvas.alpha_composite(badge, dest=(36, line_y + 6))
            text_x = 78
        except Exception:
            pass
    d.text((text_x, line_y + 13), "HEELER WEATHER NETWORK", fill=(56, 189, 248), font=f_brand)
    d.text((text_x + 248, line_y + 14), "100% Free · Zero Trackers · Independent Arkansas AI Weather", fill=(148, 163, 184), font=f_url)
    rb = d.textbbox((0, 0), footer_right, font=f_brand)
    d.text((1164 - (rb[2] - rb[0]), line_y + 13), footer_right, fill=(226, 232, 240), font=f_brand)


def draw_city_pill(
    d: ImageDraw.ImageDraw,
    x: float,
    y: float,
    city: str,
    value: str,
    pill_bg: tuple[int, int, int, int] = (15, 23, 42, 230),
    val_color: tuple[int, int, int] = (248, 250, 252),
    border_color: tuple[int, int, int, int] = (56, 189, 248, 210),
) -> None:
    f_val = load_font(16, bold=True)
    f_city = load_font(13, bold=True)
    vb = d.textbbox((0, 0), value, font=f_val)
    cb = d.textbbox((0, 0), city, font=f_city)
    pw = max(vb[2] - vb[0], cb[2] - cb[0]) + 18
    ph = 38
    x0 = int(x - pw / 2)
    y0 = int(y - ph / 2)
    d.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), radius=9, fill=pill_bg, outline=border_color, width=2)
    d.text((x0 + (pw - (cb[2] - cb[0])) / 2, y0 + 2), city, fill=(203, 213, 225), font=f_city)
    d.text((x0 + (pw - (vb[2] - vb[0])) / 2, y0 + 17), value, fill=val_color, font=f_val)


def render_morning_graphic(hub_data: dict[str, dict[str, Any]], out_path: Path) -> Path:
    canvas = Image.new("RGBA", (1200, 750), (10, 15, 28, 255))
    today_label = dt.datetime.now(CT).strftime("%A, %B %-d")
    draw_header_footer(
        canvas,
        badge_text="ARKANSAS MORNING BRIEFING",
        badge_color=(14, 116, 144),
        title=f"Arkansas Forecast — {today_label}",
        subtitle="10 Weather Models · 7 Custom Arkansas AI Models · 160+ Live Stations",
        footer_right="heelerwn.com",
    )

    map_box = (32, 128, 756, 694)
    d_bg = ImageDraw.Draw(canvas)
    d_bg.rounded_rectangle((30, 126, 758, 696), radius=18, fill=(14, 20, 29, 255), outline=(48, 64, 88, 255), width=2)
    proj = draw_arkansas_base(canvas, map_box, round_bottom=True, radius=16, monochrome=False)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Plot 11 key Arkansas hubs with exact city dots + clean attached temp cards
    plot_hubs = [
        ("fayetteville-ar", "Fayetteville", 36.0626, -94.1574, -4, -26),
        ("harrison-ar", "Harrison", 36.2298, -93.1077, 14, 28),
        ("jonesboro-ar", "Jonesboro", 35.8423, -90.7043, -4, -26),
        ("fort-smith-ar", "Fort Smith", 35.3859, -94.3985, -8, 28),
        ("russellville-ar", "Russellville", 35.2784, -93.1338, 2, -28),
        ("beebe-ar", "Beebe", 35.0726, -91.8915, 38, -24),
        ("little-rock-ar", "Little Rock", 34.7465, -92.2896, 12, 26),
        ("hot-springs-ar", "Hot Springs", 34.5037, -93.0552, -32, 28),
        ("pine-bluff-ar", "Pine Bluff", 34.2284, -92.0032, 34, 26),
        ("texarkana-ar", "Texarkana", 33.4418, -94.0377, 18, -26),
        ("el-dorado-ar", "El Dorado", 33.2076, -92.6663, 24, -26),
    ]
    highs, lows, pops = [], [], []
    for hid, name, lat, lon, dx, dy in plot_hubs:
        h = hub_data.get(hid)
        if not h:
            continue
        td = h.get("today") or {}
        if td.get("high_min_f") is None or td.get("low_min_f") is None:
            continue
        hi = round((float(td["high_min_f"]) + float(td.get("high_max_f", td["high_min_f"]))) / 2)
        lo = round((float(td["low_min_f"]) + float(td.get("low_max_f", td["low_min_f"]))) / 2)
        pop = int(td.get("precip_chance_pct") or 0)
        highs.append(hi)
        lows.append(lo)
        pops.append(pop)
        px, py = proj.pt(lon, lat)
        color = (251, 191, 36) if hi >= 70 else ((56, 189, 248) if hi <= 45 else (248, 250, 252))
        od.line([(px, py), (px + dx, py + dy)], fill=(148, 163, 184, 165), width=2)
        od.ellipse((px - 4.5, py - 4.5, px + 4.5, py + 4.5), fill=(15, 23, 42, 245), outline=(255, 255, 255, 250), width=2)
        draw_city_pill(od, px + dx, py + dy, name, f"{hi}° / {lo}°", pill_bg=(11, 17, 29, 236), val_color=color, border_color=(56, 189, 248, 215))
    draw_map_attribution(od, map_box)
    composite_clipped(canvas, overlay, map_box, radius=16, round_bottom=True)

    # Right summary card
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((774, 128, 1168, 694), radius=18, fill=(16, 24, 39), outline=(48, 64, 88), width=2)

    lr_home = hub_data.get("little-rock-ar") or next(iter(hub_data.values()), {})
    lr_td = lr_home.get("today") or {}

    # Aggregate statewide MAX Official NWS SPC AND Heeler 0-5 severe risk across ALL hubs
    best_spc_cat = "NONE"
    best_hlr_lvl = 0
    best_hlr_sig = 0
    for h_val in hub_data.values():
        ss = h_val.get("severe_summary") or {}
        cat = str(ss.get("spc_category") or "NONE").upper()
        if SPC_RANK.get(cat, 0) > SPC_RANK.get(best_spc_cat, 0):
            best_spc_cat = cat
        hlr_l = max(
            int(ss.get("tornado_intensity") or 0),
            int(ss.get("wind_intensity") or 0),
            int(ss.get("hail_intensity") or 0),
        )
        hlr_s = max(
            int(ss.get("tornado_sig") or 0),
            int(ss.get("wind_sig") or 0),
            int(ss.get("hail_sig") or 0),
        )
        if hlr_l > best_hlr_lvl:
            best_hlr_lvl = hlr_l
        if hlr_s > best_hlr_sig:
            best_hlr_sig = hlr_s

    f_sec = load_font(15, bold=True)
    f_big = load_font(28, bold=True)
    f_body = load_font(16, bold=False)
    f_small = load_font(15, bold=False)

    d.text((798, 150), "STATEWIDE SNAPSHOT", fill=(56, 189, 248), font=f_sec)
    if highs and lows:
        hi_txt = f"Highs {min(highs)}°F" if min(highs) == max(highs) else f"Highs {min(highs)}°–{max(highs)}°F"
        lo_txt = f"Lows {min(lows)}°F" if min(lows) == max(lows) else f"Lows {min(lows)}°–{max(lows)}°F"
        d.text((798, 180), hi_txt, fill=(251, 191, 36), font=f_big)
        d.text((798, 218), lo_txt, fill=(125, 211, 252), font=f_big)

    max_pop = max(pops) if pops else int(lr_td.get("precip_chance_pct") or 0)
    wettest_home = max(hub_data.values(), key=lambda hv: int(((hv.get("today") or {}).get("precip_chance_pct")) or 0), default=lr_home)
    cond = (wettest_home.get("today") or {}).get("condition") if max_pop >= 50 else (lr_td.get("condition") or "Variable Sky")
    d.line((798, 266, 1144, 266), fill=(40, 56, 82), width=1)
    d.text((798, 282), fit_single_line(d, f"Sky / Precip: {cond}", f_body, 346), fill=(226, 232, 240), font=f_body)
    d.text((798, 310), fit_single_line(d, f"Peak Rain/Precip Odds: {max_pop}%", f_body, 346), fill=(148, 163, 184), font=f_body)
    d.text((798, 338), fit_single_line(d, f"Sunrise {lr_td.get('sunrise', '--')} · Sunset {lr_td.get('sunset', '--')}", f_body, 346), fill=(148, 163, 184), font=f_body)

    # Severe status chip (statewide max across Official NWS SPC & Heeler 0-5 scale)
    spc_r = SPC_RANK.get(best_spc_cat, 0)
    sev_ok = spc_r == 0 and best_hlr_lvl == 0
    if sev_ok:
        chip_bg = (20, 83, 45)
        chip_txt = "SEVERE TODAY: NONE EXPECTED (0/5)"
    else:
        chip_bg = (153, 27, 27) if (max(spc_r, best_hlr_lvl) >= 2 or best_hlr_sig >= 1) else (146, 64, 14)
        nws_part = f"NWS {SPC_SHORT_LABELS.get(best_spc_cat, '0/5')}" if spc_r > 0 else "NWS 0/5"
        hlr_part = f"Heeler {heeler_level_label(best_hlr_lvl, best_hlr_sig, short=True)}"
        chip_txt = f"SEVERE: {nws_part} · {hlr_part}".upper()
    f_chip = load_font(13, bold=True)
    d.rounded_rectangle((798, 378, 1144, 416), radius=10, fill=chip_bg)
    d.text((810, 389), fit_single_line(d, chip_txt, f_chip, 324), fill=(248, 250, 252), font=f_chip)

    # Key bullets from AI briefing or special events
    d.text((798, 438), "KEY TAKEAWAYS", fill=(56, 189, 248), font=f_sec)
    ab = lr_home.get("ai_briefing")
    y_txt = 464
    if isinstance(ab, dict) and str(ab.get("headline") or "").strip():
        hd_clean = sanitize_public_weather_text(str(ab.get("headline") or "").strip())
        f_hd = load_font(15, bold=True)
        for hsz in (15, 14, 13):
            cand_hd = load_font(hsz, bold=True)
            hb = d.textbbox((0, 0), clean_glyphs(hd_clean), font=cand_hd)
            f_hd = cand_hd
            if (hb[2] - hb[0]) <= 346:
                break
        d.text((798, y_txt), fit_single_line(d, hd_clean, f_hd, 346), fill=(241, 245, 249), font=f_hd)
        y_txt += 24
        body_raw = sanitize_public_weather_text(str(ab.get("summary") or "").replace("\n", " ").strip())
        max_body_lines = 7
    else:
        body_raw = sanitize_public_weather_text(str(ab or "").replace("\n", " ").strip()) if ab else ""
        max_body_lines = 8
    if not body_raw:
        body_raw = "Check your exact town hourly & 7-day forecast plus live radar on heelerwn.com."
    wrapped_lines = wrap_text(d, body_raw, f_small, 346, max_lines=max_body_lines)
    if wrapped_lines and wrapped_lines[-1].endswith("..."):
        joined = " ".join(wrapped_lines)
        last_sent = max(joined.rfind(". "), joined.rfind("! "), joined.rfind("? "))
        if last_sent >= 60:
            wrapped_lines = wrap_text(d, joined[: last_sent + 1], f_small, 346, max_lines=max_body_lines)
    for line in wrapped_lines:
        d.text((798, y_txt), line, fill=(203, 213, 225), font=f_small)
        y_txt += 22

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def draw_ensemble_idw_layer(
    overlay: Image.Image,
    proj: MapProjector,
    map_box: tuple[int, int, int, int],
    samples: list[tuple[float, float, float]],
    min_threshold: float = 5.0,
    color_low: tuple[int, int, int] = (6, 182, 212),
    color_high: tuple[int, int, int] = (147, 51, 234),
    cool_severe_ramp: bool = False,
    thunder_ramp: bool = False,
    ar_mask: np.ndarray | None = None,
    out_bands: list[dict[str, Any]] | None = None,
) -> bool:
    """Render shader-grade anti-aliased IDW contour polygons + crisp uniform-width SDF borders."""
    valid = [(lon, lat, val) for lon, lat, val in samples if val is not None]
    if not valid or max(v for _, _, v in valid) < min_threshold:
        return False

    x0, y0, x1, y1 = map_box
    W = max(1, int(x1 - x0))
    H = max(1, int(y1 - y0))

    # Compute smooth IDW field at half-res, then bicubic-upsample to native 1:1 float32 grid
    step = 2
    gw = max(2, W // step)
    gh = max(2, H // step)

    px_pts = np.array([proj.pt(lon, lat) for lon, lat, _ in valid], dtype=np.float32)
    vals = np.array([val for _, _, val in valid], dtype=np.float32)

    xs = np.linspace(x0 + 0.5, x1 - 0.5, gw, dtype=np.float32)
    ys = np.linspace(y0 + 0.5, y1 - 0.5, gh, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    dx = gx[:, :, None] - px_pts[None, None, :, 0]
    dy = gy[:, :, None] - px_pts[None, None, :, 1]
    d2_raw = dx * dx + dy * dy
    n_pts = px_pts.shape[0]
    k_nn = 7
    if n_pts > k_nn:
        # C1 compact-support Modified Shepard on K=7 nearest stations (R = 8th-nearest distance)
        # Prevents distant Arkansas cities from wrapping fake contours behind border 0% zones!
        part_idx = np.argpartition(d2_raw, k_nn, axis=2)[:, :, : k_nn + 1]
        part_d2 = np.take_along_axis(d2_raw, part_idx, axis=2)
        order = np.argsort(part_d2, axis=2)
        top_idx = np.take_along_axis(part_idx, order, axis=2)
        top_d2 = np.take_along_axis(part_d2, order, axis=2)
        r_cut = np.sqrt(np.maximum(top_d2[:, :, k_nn : k_nn + 1], 1e-6))
        knn_d2 = top_d2[:, :, :k_nn]
        knn_vals = vals[top_idx[:, :, :k_nn]]
        t_tap = np.maximum(0.0, 1.0 - np.sqrt(knn_d2) / r_cut)
        w = (t_tap * t_tap) / ((knn_d2 + 160.0) ** 1.45)
        w_sum = np.sum(w, axis=2)
        grid_lo = np.where(
            w_sum > 1e-12,
            np.sum(w * knn_vals, axis=2) / np.maximum(w_sum, 1e-12),
            knn_vals[:, :, 0],
        ).astype(np.float32)
    else:
        w = 1.0 / ((d2_raw + 160.0) ** 1.45)
        grid_lo = (np.sum(w * vals[None, None, :], axis=2) / np.sum(w, axis=2)).astype(np.float32)

    # Convex IDW of quantized 5% points beside 0% border points always peaks slightly below 5.0 (e.g. 4.85),
    # so use the exact midpoint cutoff (2.6% for 5% steps, 12.5% for 15% Thunder steps, matching SeverePage.tsx).
    if thunder_ramp:
        render_threshold = 12.5
    else:
        render_threshold = (min_threshold - 2.4) if min_threshold <= 5.0 else (min_threshold * 0.85)
    if float(np.max(grid_lo)) < render_threshold:
        return False

    # Bicubic upsample scalar field to exact pixel resolution for sub-pixel anti-aliased edges
    grid = np.array(
        Image.fromarray(grid_lo, mode="F").resize((W, H), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    grad_y, grad_x = np.gradient(grid)
    grad_mag = np.hypot(grad_x, grad_y)
    # Guard against flat plateaus (clamp minimum gradient so borders never bloat)
    safe_grad = np.maximum(grad_mag, 0.025)

    # 1. Anti-aliased translucent polygon fill (sub-pixel smooth edge at render_threshold)
    sdf_min = (grid - render_threshold) / safe_grad
    fill_cov = np.clip(0.5 + sdf_min, 0.0, 1.0)
    if float(np.max(fill_cov)) <= 0.01:
        return False

    if cool_severe_ramp:
        # Exact stepped SeverePage.tsx::severeProbRgb cool-spectrum bands
        # (luminous electric cyan -> royal blue -> indigo -> violet -> purple -> orchid)
        is_tor_2 = min_threshold <= 2.5
        out_r = np.full(grid.shape, 6.0, dtype=np.float32)
        out_g = np.full(grid.shape, 182.0, dtype=np.float32)
        out_b = np.full(grid.shape, 212.0, dtype=np.float32)
        out_a_base = np.full(grid.shape, 96.0, dtype=np.float32)
        if is_tor_2:
            m2 = grid < 3.5
            out_r = np.where(m2, 103.0, out_r)
            out_g = np.where(m2, 232.0, out_g)
            out_b = np.where(m2, 249.0, out_b)
            out_a_base = np.where(m2, 72.0, out_a_base)
        for thr, br, bg, bb, ba in (
            (7.5, 59.0, 130.0, 246.0, 110.0),
            (17.5, 99.0, 102.0, 241.0, 118.0),
            (32.5, 147.0, 51.0, 234.0, 126.0),
            (47.5, 192.0, 38.0, 211.0, 134.0),
            (62.5, 232.0, 121.0, 249.0, 142.0),
        ):
            # Smooth 1.2px sub-pixel anti-aliased transition between discrete website bands
            blend = np.clip(0.5 + (grid - thr) / (safe_grad * 1.2), 0.0, 1.0)
            out_r = out_r * (1.0 - blend) + br * blend
            out_g = out_g * (1.0 - blend) + bg * blend
            out_b = out_b * (1.0 - blend) + bb * blend
            out_a_base = out_a_base * (1.0 - blend) + ba * blend
        out_a = out_a_base * fill_cov
    elif thunder_ramp:
        # Exact stepped SeverePage.tsx::thunderProbRgb sky-blue 3-tier non-severe thunder bands:
        # 15-30% Isolated -> 35-55% Scattered -> 60%+ Widespread
        out_r = np.full(grid.shape, 56.0, dtype=np.float32)
        out_g = np.full(grid.shape, 189.0, dtype=np.float32)
        out_b = np.full(grid.shape, 248.0, dtype=np.float32)
        out_a_base = np.full(grid.shape, 68.0, dtype=np.float32)
        for thr, br, bg, bb, ba in (
            (32.5, 14.0, 165.0, 233.0, 96.0),
            (57.5, 2.0, 132.0, 199.0, 122.0),
        ):
            blend = np.clip(0.5 + (grid - thr) / (safe_grad * 1.2), 0.0, 1.0)
            out_r = out_r * (1.0 - blend) + br * blend
            out_g = out_g * (1.0 - blend) + bg * blend
            out_b = out_b * (1.0 - blend) + bb * blend
            out_a_base = out_a_base * (1.0 - blend) + ba * blend
        out_a = out_a_base * fill_cov
    else:
        t = np.clip((grid - render_threshold) / max(15.0, 35.0 - render_threshold), 0.0, 1.0)
        out_r = color_low[0] * (1.0 - t) + color_high[0] * t
        out_g = color_low[1] * (1.0 - t) + color_high[1] * t
        out_b = color_low[2] * (1.0 - t) + color_high[2] * t
        out_a = (74.0 + 78.0 * t) * fill_cov

    # 2. Translucent polygon fill (bicubic smooth + sub-pixel anti-aliased boundary)
    rgba = np.stack(
        [
            np.clip(out_r, 0, 255).astype(np.uint8),
            np.clip(out_g, 0, 255).astype(np.uint8),
            np.clip(out_b, 0, 255).astype(np.uint8),
            np.clip(out_a, 0, 255).astype(np.uint8),
        ],
        axis=-1,
    )
    field_img = Image.fromarray(rgba, mode="RGBA")
    overlay.alpha_composite(field_img, dest=(x0, y0))

    # 3. Uniform-width vector Marching Squares contour borders (2x supersampled + LANCZOS anti-aliased)
    ss = 2
    stroke_hi = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stroke_hi)
    c_step = 4
    cg = grid[::c_step, ::c_step]
    ch, cw = cg.shape
    scale_x = (W * ss) / max(1, cw - 1)
    scale_y = (H * ss) / max(1, ch - 1)

    contour_levels = (
        (
            (render_threshold, (103, 232, 249, 235) if min_threshold <= 2.5 else (34, 211, 238, 235), 2.0),
            (7.5, (59, 130, 246, 245), 2.3),
            (17.5, (129, 140, 248, 245), 2.5),
            (32.5, (168, 85, 247, 250), 2.7),
            (47.5, (217, 70, 239, 250), 2.9),
        )
        if cool_severe_ramp
        else (
            (12.5, (125, 211, 252, 220), 1.8),
            (32.5, (56, 189, 248, 235), 2.1),
            (57.5, (14, 165, 233, 245), 2.4),
        )
        if thunder_ramp
        else (
            (render_threshold, (96, 165, 250, 240), 2.2),
            (20.0, (191, 219, 254, 250), 2.4),
        )
    )
    for lvl, edge_col, width_px in contour_levels:
        if float(np.max(cg)) < lvl:
            continue
        segs = _marching_squares_segments(cg, lvl, scale_x, scale_y)
        if segs:
            halo_w = max(2, int(round((width_px + 1.8) * ss)))
            line_w = max(2, int(round(width_px * ss)))
            for p1, p2 in segs:
                sd.line([p1, p2], fill=(10, 16, 30, 195), width=halo_w)
            for p1, p2 in segs:
                sd.line([p1, p2], fill=edge_col, width=line_w)

    stroke_img = stroke_hi.resize((W, H), Image.Resampling.LANCZOS)
    overlay.alpha_composite(stroke_img, dest=(x0, y0))

    if out_bands is not None and (cool_severe_ramp or thunder_ramp):
        if thunder_ramp:
            band_specs = [
                (12.5, 32.5, "Heeler T-Storm 15-30%", (125, 211, 252)),
                (32.5, 57.5, "Heeler T-Storm 35-55%", (56, 189, 248)),
                (57.5, 999.0, "Heeler T-Storm 60%+", (14, 165, 233)),
            ]
        else:
            band_specs = (
                [
                    (1.4, 3.5, "Heeler 2%", (103, 232, 249)),
                    (3.5, 7.5, "Heeler 5%", (6, 182, 212)),
                    (7.5, 17.5, "Heeler 10-15%", (59, 130, 246)),
                    (17.5, 32.5, "Heeler 20-30%", (129, 140, 248)),
                    (32.5, 47.5, "Heeler 35-45%", (168, 85, 247)),
                    (47.5, 999.0, "Heeler 50%+", (217, 70, 239)),
                ]
                if min_threshold <= 2.5
                else [
                    (2.6, 7.5, "Heeler 5%", (34, 211, 238)),
                    (7.5, 17.5, "Heeler 10-15%", (59, 130, 246)),
                    (17.5, 32.5, "Heeler 20-30%", (129, 140, 248)),
                    (32.5, 47.5, "Heeler 35-45%", (168, 85, 247)),
                    (47.5, 999.0, "Heeler 50%+", (217, 70, 239)),
                ]
            )
        sample_step = 10
        sub_g = grid[::sample_step, ::sample_step]
        sub_ar = ar_mask[::sample_step, ::sample_step] if ar_mask is not None else np.ones(sub_g.shape, dtype=bool)
        for lo_v, hi_v, btag, brgb in band_specs:
            ys_i, xs_i = np.where((sub_g >= lo_v) & (sub_g < hi_v) & sub_ar)
            if len(xs_i) >= 4:
                cands = [(float(x0 + xi * sample_step), float(y0 + yi * sample_step)) for xi, yi in zip(xs_i, ys_i)]
                out_bands.append({"tag": btag, "rgb": brgb, "lo": lo_v, "candidates": cands})
    return True


def _marching_squares_segments(
    cg: np.ndarray,
    lvl: float,
    scale_x: float,
    scale_y: float,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    ch, cw = cg.shape
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for j in range(ch - 1):
        row0 = cg[j]
        row1 = cg[j + 1]
        y_a = j * scale_y
        y_b = (j + 1) * scale_y
        for i in range(cw - 1):
            vTL = float(row0[i])
            vTR = float(row0[i + 1])
            vBR = float(row1[i + 1])
            vBL = float(row1[i])
            if (vTL < lvl and vTR < lvl and vBR < lvl and vBL < lvl) or (
                vTL >= lvl and vTR >= lvl and vBR >= lvl and vBL >= lvl
            ):
                continue
            x_a = i * scale_x
            x_b = (i + 1) * scale_x
            pts: list[tuple[float, float]] = []
            if (vTL < lvl) != (vTR < lvl):
                pts.append((x_a + ((lvl - vTL) / (vTR - vTL)) * (x_b - x_a), y_a))
            if (vTR < lvl) != (vBR < lvl):
                pts.append((x_b, y_a + ((lvl - vTR) / (vBR - vTR)) * (y_b - y_a)))
            if (vBL < lvl) != (vBR < lvl):
                pts.append((x_a + ((lvl - vBL) / (vBR - vBL)) * (x_b - x_a), y_b))
            if (vTL < lvl) != (vBL < lvl):
                pts.append((x_a, y_a + ((lvl - vTL) / (vBL - vTL)) * (y_b - y_a)))
            if len(pts) >= 2:
                segs.append((pts[0], pts[1]))
                if len(pts) == 4:
                    segs.append((pts[2], pts[3]))
    return segs


def _stitch_segments_to_polylines(
    segs: list[tuple[tuple[float, float], tuple[float, float]]],
) -> list[list[tuple[float, float]]]:
    """Chain unordered marching-squares segments into smooth ordered polylines."""
    if not segs:
        return []

    def _k(p: tuple[float, float]) -> tuple[int, int]:
        return (int(round(p[0] * 2)), int(round(p[1] * 2)))

    adj: dict[tuple[int, int], list[int]] = {}
    for idx, (a, b) in enumerate(segs):
        adj.setdefault(_k(a), []).append(idx)
        adj.setdefault(_k(b), []).append(idx)

    used = [False] * len(segs)
    chains: list[list[tuple[float, float]]] = []
    for start_idx in range(len(segs)):
        if used[start_idx]:
            continue
        used[start_idx] = True
        a, b = segs[start_idx]
        chain = [a, b]
        # Extend forward
        while True:
            cur_k = _k(chain[-1])
            nxt_idx = next((i for i in adj.get(cur_k, ()) if not used[i]), None)
            if nxt_idx is None:
                break
            used[nxt_idx] = True
            sa, sb = segs[nxt_idx]
            chain.append(sb if _k(sa) == cur_k else sa)
        # Extend backward
        while True:
            cur_k = _k(chain[0])
            nxt_idx = next((i for i in adj.get(cur_k, ()) if not used[i]), None)
            if nxt_idx is None:
                break
            used[nxt_idx] = True
            sa, sb = segs[nxt_idx]
            chain.insert(0, sb if _k(sa) == cur_k else sa)
        chains.append(chain)
    return chains


def draw_styled_polyline(
    d: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int, int],
    width: int,
    pattern: list[float],
    halo_color: tuple[int, int, int, int] | None = (10, 16, 30, 225),
    halo_extra: int = 4,
    continuous_casing: bool = False,
) -> None:
    """Draw a clean uniform-dash / dash-dot / dotted polyline with optional dark contrast halo.
    When `continuous_casing=True`, draws a crisp continuous dark backing line under the dashes (matching heelerwn.com)."""
    if len(pts) < 2:
        return
    pat_total = sum(pattern)
    if pat_total <= 0:
        return

    # Pre-collect drawn dashes as short polylines so we can stroke dark halo first, then crisp color
    drawn_runs: list[list[tuple[float, float]]] = []
    phase = 0.0
    pat_idx = 0
    cur_run: list[tuple[float, float]] = []

    def _is_draw(idx: int) -> bool:
        return (idx % 2) == 0

    for s_idx in range(len(pts) - 1):
        x0, y0 = pts[s_idx]
        x1, y1 = pts[s_idx + 1]
        dx = x1 - x0
        dy = y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-4:
            continue
        pos = 0.0
        while pos < seg_len - 1e-4:
            rem_pat = pattern[pat_idx] - phase
            step = min(rem_pat, seg_len - pos)
            t0 = pos / seg_len
            t1 = (pos + step) / seg_len
            p0 = (x0 + dx * t0, y0 + dy * t0)
            p1 = (x0 + dx * t1, y0 + dy * t1)
            if _is_draw(pat_idx):
                if not cur_run:
                    cur_run = [p0, p1]
                else:
                    cur_run.append(p1)
            else:
                if len(cur_run) >= 2:
                    drawn_runs.append(cur_run)
                cur_run = []
            pos += step
            phase += step
            if phase >= pattern[pat_idx] - 1e-4:
                phase = 0.0
                pat_idx = (pat_idx + 1) % len(pattern)
                if not _is_draw(pat_idx) and len(cur_run) >= 2:
                    drawn_runs.append(cur_run)
                    cur_run = []
    if len(cur_run) >= 2:
        drawn_runs.append(cur_run)

    if halo_color is not None:
        hw = width + halo_extra
        if continuous_casing:
            d.line(pts, fill=halo_color, width=hw, joint="curve")
        else:
            for run in drawn_runs:
                d.line(run, fill=halo_color, width=hw, joint="curve")
    for run in drawn_runs:
        d.line(run, fill=color, width=width, joint="curve")


def draw_heeler_sig_contour(
    overlay: Image.Image,
    proj: MapProjector,
    map_box: tuple[int, int, int, int],
    sig_samples: list[tuple[float, float, float]],
    threshold: float = 0.55,
    ar_mask: np.ndarray | None = None,
    out_sig_pts: list[tuple[float, float]] | None = None,
) -> bool:
    """Render Heeler Sig stronger-storm zone as cool ice-cyan diagonal hatching (///)
    clipped strictly inside the Heeler fill (plus XXX cross-hatch for High Sig >= 2),
    keeping zero competing outlines against Official NWS SPC dashed/dotted borders."""
    valid = [(lon, lat, float(val or 0.0)) for lon, lat, val in sig_samples if val is not None]
    if not valid or max(v for _, _, v in valid) < 1.0:
        return False

    x0, y0, x1, y1 = map_box
    W = max(1, int(x1 - x0))
    H = max(1, int(y1 - y0))
    step = 3
    gw = max(2, W // step)
    gh = max(2, H // step)

    px_pts = np.array([proj.pt(lon, lat) for lon, lat, _ in valid], dtype=np.float32)
    vals = np.array([val for _, _, val in valid], dtype=np.float32)
    xs = np.linspace(x0 + 0.5, x1 - 0.5, gw, dtype=np.float32)
    ys = np.linspace(y0 + 0.5, y1 - 0.5, gh, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    dx = gx[:, :, None] - px_pts[None, None, :, 0]
    dy = gy[:, :, None] - px_pts[None, None, :, 1]
    d2_raw = dx * dx + dy * dy
    n_pts = px_pts.shape[0]
    k_nn = 7
    if n_pts > k_nn:
        # C1 compact-support Modified Shepard on K=7 nearest stations (R = 8th-nearest distance)
        # Prevents distant Arkansas cities from wrapping fake contours behind border 0% zones!
        part_idx = np.argpartition(d2_raw, k_nn, axis=2)[:, :, : k_nn + 1]
        part_d2 = np.take_along_axis(d2_raw, part_idx, axis=2)
        order = np.argsort(part_d2, axis=2)
        top_idx = np.take_along_axis(part_idx, order, axis=2)
        top_d2 = np.take_along_axis(part_d2, order, axis=2)
        r_cut = np.sqrt(np.maximum(top_d2[:, :, k_nn : k_nn + 1], 1e-6))
        knn_d2 = top_d2[:, :, :k_nn]
        knn_vals = vals[top_idx[:, :, :k_nn]]
        t_tap = np.maximum(0.0, 1.0 - np.sqrt(knn_d2) / r_cut)
        w = (t_tap * t_tap) / ((knn_d2 + 160.0) ** 1.45)
        w_sum = np.sum(w, axis=2)
        grid_lo = np.where(
            w_sum > 1e-12,
            np.sum(w * knn_vals, axis=2) / np.maximum(w_sum, 1e-12),
            knn_vals[:, :, 0],
        ).astype(np.float32)
    else:
        w = 1.0 / ((d2_raw + 160.0) ** 1.45)
        grid_lo = (np.sum(w * vals[None, None, :], axis=2) / np.sum(w, axis=2)).astype(np.float32)
    if float(np.max(grid_lo)) < 0.48:
        return False

    # Upsample sig field to exact pixel resolution for smooth anti-aliased hatched zone edges
    grid = np.array(
        Image.fromarray(grid_lo, mode="F").resize((W, H), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    mask = np.clip((grid - 0.48) / 0.14, 0.0, 1.0)
    if float(np.max(mask)) <= 0.01:
        return False

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    period = 14.0
    half_p = period * 0.5
    d1 = np.abs(np.mod(xx + yy, period) - half_p)
    stripe = np.clip((1.65 - d1) / 0.75, 0.0, 1.0)
    halo = np.clip((2.70 - d1) / 0.90, 0.0, 1.0) * (1.0 - stripe)

    # High Sig (>= 1.45) adds perpendicular cross-hatch (\\\)
    m2 = np.clip((grid - 1.38) / 0.14, 0.0, 1.0)
    if float(np.max(m2)) > 0.01:
        d2 = np.abs(np.mod(xx - yy, period) - half_p)
        s2 = np.clip((1.55 - d2) / 0.75, 0.0, 1.0) * m2
        h2 = np.clip((2.60 - d2) / 0.90, 0.0, 1.0) * m2 * (1.0 - s2)
        stripe = np.maximum(stripe, s2)
        halo = np.maximum(halo, h2) * (1.0 - stripe)

    out_r = np.where(stripe > 0.02, 205.0, np.where(halo > 0.02, 12.0, 186.0))
    out_g = np.where(stripe > 0.02, 238.0, np.where(halo > 0.02, 20.0, 230.0))
    out_b = np.where(stripe > 0.02, 255.0, np.where(halo > 0.02, 36.0, 253.0))
    out_a = mask * np.where(stripe > 0.02, 22.0 + 178.0 * stripe, np.where(halo > 0.02, 18.0 + 68.0 * halo, 22.0))

    rgba = np.stack(
        [
            np.clip(out_r, 0, 255).astype(np.uint8),
            np.clip(out_g, 0, 255).astype(np.uint8),
            np.clip(out_b, 0, 255).astype(np.uint8),
            np.clip(out_a, 0, 255).astype(np.uint8),
        ],
        axis=-1,
    )
    hatch_img = Image.fromarray(rgba, mode="RGBA")
    overlay.alpha_composite(hatch_img, dest=(x0, y0))
    if out_sig_pts is not None:
        sample_step = 10
        sub_g = grid[::sample_step, ::sample_step]
        sub_ar = ar_mask[::sample_step, ::sample_step] if ar_mask is not None else np.ones(sub_g.shape, dtype=bool)
        ys_i, xs_i = np.where((sub_g >= threshold) & sub_ar)
        for xi, yi in zip(xs_i, ys_i):
            out_sig_pts.append((float(x0 + xi * sample_step), float(y0 + yi * sample_step)))
    return True


def _draw_inward_ribbon(
    overlay: Image.Image,
    x0: int,
    y0: int,
    W: int,
    H: int,
    mask_full: Image.Image,
    base_rgb: tuple[int, int, int],
    outer_px: float = 13.0,
    outer_alpha: float = 0.24,
    inner_px: float = 5.2,
    inner_alpha: float = 0.56,
) -> None:
    """Website-matched two-layer smooth inward-only semi-transparent edge ribbon strictly inside a polygon."""
    inside = np.array(mask_full, dtype=np.uint8) > 0
    if not np.any(inside):
        return
    if _distance_transform_edt is not None:
        dist = _distance_transform_edt(inside).astype(np.float32)
        outer_cov = np.where(inside, np.clip((outer_px - dist) / 2.2, 0.0, 1.0), 0.0)
        inner_cov = np.where(inside, np.clip((inner_px - dist) / 1.5, 0.0, 1.0), 0.0)
        # Alpha-over combination of outer soft glow + inner crisp edge ribbon (matching Canvas 2D double stroke!)
        a_out = outer_alpha * outer_cov
        a_in = inner_alpha * inner_cov
        alpha_f = a_in + a_out * (1.0 - a_in)
        alpha_u8 = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
        ribbon_alpha_band = Image.fromarray(alpha_u8, mode="L")
    else:
        eroded_out = mask_full.filter(ImageFilter.MinFilter(25))
        eroded_in = mask_full.filter(ImageFilter.MinFilter(11))
        m_out = np.array(ImageChops.subtract(mask_full, eroded_out), dtype=np.float32) / 255.0
        m_in = np.array(ImageChops.subtract(mask_full, eroded_in), dtype=np.float32) / 255.0
        a_out = outer_alpha * m_out
        a_in = inner_alpha * m_in
        alpha_u8 = np.clip((a_in + a_out * (1.0 - a_in)) * 255.0, 0, 255).astype(np.uint8)
        ribbon_alpha_band = Image.fromarray(alpha_u8, mode="L")

    ribbon_img = Image.new("RGBA", (W, H), (*base_rgb, 255))
    ribbon_img.putalpha(ribbon_alpha_band)
    overlay.alpha_composite(ribbon_img, dest=(x0, y0))


def draw_nws_spc_clean_overlay(
    overlay: Image.Image,
    proj: MapProjector,
    map_box: tuple[int, int, int, int],
    spc_geo: dict[str, Any] | None,
    is_extended: bool,
    cig_features: list[dict[str, Any]] | None = None,
    draw_borders_between: bool = False,
    ar_mask: np.ndarray | None = None,
    out_zone_pills: list[dict[str, Any]] | None = None,
) -> tuple[bool, bool]:
    """Render Official NWS SPC polygons matching heelerwn.com pixel-for-pixel:
    1) Two-layer smooth inward-only colored edge ribbons for BOTH SPC risk zones AND CIG1-3 stronger-storm tiers!
    2) Optional AR county/white-border reinforcement right between ribbons and dashed outlines (exact Leaflet z-order)
    3) Continuous-dark-backed crisp colored dashed outlines on top + clean Arkansas zone pill candidates!
    Returns (drew_spc, drew_cig)."""
    x0, y0, x1, y1 = map_box
    W = max(1, int(x1 - x0))
    H = max(1, int(y1 - y0))
    ss = 2
    stroke_hi = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stroke_hi)
    drew_spc = False
    drew_cig = False

    spc_entries: list[dict[str, Any]] = []
    if isinstance(spc_geo, dict):
        feats = spc_geo.get("features") or []
        has_severe_cat = any(
            SPC_RANK.get(str((f.get("properties") or {}).get("LABEL") or "").upper(), 0) >= 1
            for f in feats
        )
        for feat in feats:
            props = feat.get("properties") or {}
            label = str(props.get("LABEL") or props.get("label") or props.get("LABEL2") or "").upper()
            dn = int(props.get("DN") or 0)
            if not is_extended and label == "TSTM" and has_severe_cat:
                continue
            if is_extended:
                base_rgb = (249, 115, 22) if dn >= 30 else (250, 204, 21)
                outer_a, inner_a = 0.24, 0.56
                stroke_w = 2.8
                rank_v = dn
                pill_tag = f"NWS {dn}%" if dn > 0 else "NWS 15%"
            else:
                sc = SPC_COLORS.get(label, (250, 204, 21, 240))
                base_rgb = (sc[0], sc[1], sc[2])
                outer_a, inner_a = (0.14, 0.34) if label == "TSTM" else (0.24, 0.56)
                stroke_w = 2.2 if label == "TSTM" else 2.8
                rank_v = SPC_RANK.get(label, 0)
                pill_tag = f"NWS {rank_v}/5" if rank_v >= 1 else "NWS T-Storm"

            rings = iter_geojson_rings(feat.get("geometry") or {})
            if not rings:
                continue
            mask_full = Image.new("L", (W, H), 0)
            md = ImageDraw.Draw(mask_full)
            drew_ring = False
            for ring in rings:
                pts_local = [(px - x0, py - y0) for px, py in (proj.pt(lon, lat) for lon, lat in ring)]
                if len(pts_local) >= 3:
                    md.polygon(pts_local, fill=255)
                    drew_ring = True
            if not drew_ring:
                continue
            drew_spc = True
            _draw_inward_ribbon(
                overlay,
                x0,
                y0,
                W,
                H,
                mask_full,
                base_rgb,
                outer_px=15.0,
                outer_alpha=outer_a,
                inner_px=5.8,
                inner_alpha=inner_a,
            )
            spc_entries.append(
                {
                    "tag": pill_tag,
                    "rgb": base_rgb,
                    "rank": rank_v,
                    "stroke_w": stroke_w,
                    "rings": rings,
                    "mask": np.array(mask_full, dtype=np.uint8) > 0,
                    "border_style": "dashed",
                }
            )

    # Official NWS SPC Stronger-Storm Intensity Tiers (CIG1 White / CIG2 Yellow / CIG3 Pink)
    # NOW WITH MATCHING INWARD-ONLY SEMI-TRANSPARENT RIBBON (just like SeverePage.tsx)!
    cig_entries: list[dict[str, Any]] = []
    for cfeat in cig_features or []:
        cprops = cfeat.get("properties") or {}
        tier_n = _parse_spc_cig_tier(cprops)
        if tier_n <= 0:
            continue
        if tier_n >= 3:
            tier_n, base_rgb, cw, cpat = 3, (244, 114, 182), 3.0, [8.5 * ss, 3.5 * ss, 2.5 * ss, 3.5 * ss]
            outer_a, inner_a = 0.24, 0.54
        elif tier_n == 2:
            tier_n, base_rgb, cw, cpat = 2, (253, 224, 71), 2.7, [6.5 * ss, 4.5 * ss, 2.5 * ss, 4.5 * ss]
            outer_a, inner_a = 0.24, 0.54
        else:
            tier_n, base_rgb, cw, cpat = 1, (248, 250, 252), 2.5, [5.5 * ss, 6.0 * ss]
            outer_a, inner_a = 0.24, 0.54
        rings = iter_geojson_rings(cfeat.get("geometry") or {})
        if not rings:
            continue
        mask_full = Image.new("L", (W, H), 0)
        md = ImageDraw.Draw(mask_full)
        drew_ring = False
        for ring in rings:
            pts_local = [(px - x0, py - y0) for px, py in (proj.pt(lon, lat) for lon, lat in ring)]
            if len(pts_local) >= 3:
                md.polygon(pts_local, fill=255)
                drew_ring = True
        if not drew_ring:
            continue
        drew_cig = True
        _draw_inward_ribbon(
            overlay,
            x0,
            y0,
            W,
            H,
            mask_full,
            base_rgb,
            outer_px=15.0,
            outer_alpha=outer_a,
            inner_px=5.8,
            inner_alpha=inner_a,
        )
        cig_entries.append(
            {
                "tag": f"NWS Tier {tier_n}",
                "rgb": base_rgb,
                "rank": tier_n,
                "stroke_w": cw,
                "pattern": cpat,
                "rings": rings,
                "mask": np.array(mask_full, dtype=np.uint8) > 0,
                "border_style": "dotted",
            }
        )

    # Re-stroke Arkansas county lines + bright white state outline ABOVE ribbons & fills, BELOW dashed NWS borders!
    if draw_borders_between:
        draw_arkansas_borders_top(overlay, proj)

    # Crisp continuous-dark-backed colored dashed borders (exact website spcBorderPane styling)
    spc_entries.sort(key=lambda e: e["rank"])
    for ent in spc_entries:
        for ring in ent["rings"]:
            pts_hi = [((px - x0) * ss, (py - y0) * ss) for px, py in (proj.pt(lon, lat) for lon, lat in ring)]
            if len(pts_hi) >= 3:
                pts_hi.append(pts_hi[0])
                draw_styled_polyline(
                    sd,
                    pts_hi,
                    color=(*ent["rgb"], 255),
                    width=int(round(ent["stroke_w"] * ss)),
                    pattern=[10.5 * ss, 6.0 * ss],
                    halo_color=(9, 13, 22, 240),
                    halo_extra=int(round(2.4 * ss)),
                    continuous_casing=True,
                )

    cig_entries.sort(key=lambda e: e["rank"])
    for ent in cig_entries:
        for ring in ent["rings"]:
            pts_hi = [((px - x0) * ss, (py - y0) * ss) for px, py in (proj.pt(lon, lat) for lon, lat in ring)]
            if len(pts_hi) >= 3:
                pts_hi.append(pts_hi[0])
                draw_styled_polyline(
                    sd,
                    pts_hi,
                    color=(*ent["rgb"], 255),
                    width=int(round(ent["stroke_w"] * ss)),
                    pattern=ent["pattern"],
                    halo_color=(9, 13, 22, 238),
                    halo_extra=int(round(2.2 * ss)),
                    continuous_casing=True,
                )

    if drew_spc or drew_cig:
        stroke_img = stroke_hi.resize((W, H), Image.Resampling.LANCZOS)
        overlay.alpha_composite(stroke_img, dest=(x0, y0))

    # Build clean Arkansas interior anchor candidates for floating website-style pills
    if out_zone_pills is not None:
        sample_step = 10
        sub_ar = ar_mask[::sample_step, ::sample_step] if ar_mask is not None else np.ones((max(1, H // sample_step), max(1, W // sample_step)), dtype=bool)
        for group_entries, is_cig_grp in ((spc_entries, False), (cig_entries, True)):
            for idx, ent in enumerate(group_entries):
                m_sub = ent["mask"][::sample_step, ::sample_step]
                sh = min(m_sub.shape[0], sub_ar.shape[0])
                sw = min(m_sub.shape[1], sub_ar.shape[1])
                valid_m = m_sub[:sh, :sw] & sub_ar[:sh, :sw]
                # Exclude higher nested tiers in same group so NWS 1/5 badge sits strictly in the 1/5-only ring
                for higher in group_entries[idx + 1 :]:
                    hm = higher["mask"][::sample_step, ::sample_step][:sh, :sw]
                    valid_m = valid_m & (~hm)
                ys_i, xs_i = np.where(valid_m)
                if len(xs_i) >= 3:
                    cands = [(float(x0 + xi * sample_step), float(y0 + yi * sample_step)) for xi, yi in zip(xs_i, ys_i)]
                    out_zone_pills.append(
                        {
                            "tag": ent["tag"],
                            "rgb": ent["rgb"],
                            "border_style": ent["border_style"],
                            "text_rgb": ent["rgb"] if is_cig_grp else (255, 255, 255),
                            "candidates": cands,
                        }
                    )
    return drew_spc, drew_cig


def fetch_noaa_cpc_overlay(
    proj: MapProjector,
    map_box: tuple[int, int, int, int],
    layer_id: int = 0,
    timeout: int = 12,
) -> tuple[Image.Image, tuple[int, int]] | None:
    """Fetch official NWS / NOAA CPC 8-14 Day transparent PNG filling the full map_box edge-to-edge."""
    x0, y0, x1, y1 = map_box
    w = max(64, int(x1 - x0))
    h = max(64, int(y1 - y0))
    # Inverse-project map_box corners to exact EPSG:4326 bounds so there are zero left/right seams
    lon_min = math.degrees(proj.mx0 + (x0 - proj.pad_x) / proj.scale)
    lon_max = math.degrees(proj.mx0 + (x1 - proj.pad_x) / proj.scale)
    my_top = proj.my0 + (y0 - proj.pad_y) / proj.scale
    my_bot = proj.my0 + (y1 - proj.pad_y) / proj.scale
    lat_max = math.degrees(2.0 * math.atan(math.exp(-my_top)) - math.pi / 2.0)
    lat_min = math.degrees(2.0 * math.atan(math.exp(-my_bot)) - math.pi / 2.0)
    url = (
        "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/cpc_8_14_day_outlk/MapServer/export?"
        f"bbox={lon_min:.4f},{lat_min:.4f},{lon_max:.4f},{lat_max:.4f}&bboxSR=4326&imageSR=3857"
        f"&size={w},{h}&layers=show:{layer_id}&transparent=true&format=png32&f=image"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "HeelerFBPoster/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("NOAA CPC overlay exceeded 8 MiB")
        img = Image.open(io.BytesIO(raw)).convert("RGBA")
        # Soften opacity so 75 Arkansas counties & city pills stay ultra-readable
        alpha = img.getchannel("A").point(lambda a: int(a * 0.42))
        img.putalpha(alpha)
        return img, (x0, y0)
    except Exception as exc:
        print(f"[fb-poster] NOAA CPC overlay fetch skipped: {exc}", file=sys.stderr)
        return None


def draw_map_legend(
    d: ImageDraw.ImageDraw,
    map_box: tuple[int, int, int, int],
    items: list[tuple[Any, ...]],
) -> None:
    """Compact translucent legend bar pinned cleanly at the bottom-left of the map panel.
    Each item is (rgb, label) or (rgb, label, style) where style is 'fill'|'dashed'|'dashdot'|'dotted'."""
    x0, _, x1, y1 = map_box
    f = load_font(12, bold=True)
    max_bar_w = (x1 - x0) - 16

    # Measure items and split across 1 or 2 clean rows so nothing ever overflows
    norm_items: list[tuple[tuple[int, int, int], str, str, int]] = []
    for it in items:
        col = it[0]
        label = clean_glyphs(str(it[1]))
        style = str(it[2]) if len(it) >= 3 else "fill"
        sw = 16 if style == "hatch" else (22 if style != "fill" else 14)
        bb = d.textbbox((0, 0), label, font=f)
        item_w = sw + 5 + (bb[2] - bb[0]) + 14
        norm_items.append((col, label, style, item_w))

    rows: list[list[tuple[tuple[int, int, int], str, str, int]]] = [[]]
    row_w = 14
    for ni in norm_items:
        if rows[-1] and row_w + ni[3] > max_bar_w:
            rows.append([ni])
            row_w = 14 + ni[3]
        else:
            rows[-1].append(ni)
            row_w += ni[3]

    row_h = 22
    bar_h = len(rows) * row_h + 6
    bar_w = min(max_bar_w, max(sum(ni[3] for ni in r) + 12 for r in rows))
    ly1 = y1 - 8
    ly0 = ly1 - bar_h
    d.rounded_rectangle(
        (x0 + 8, ly0, x0 + 8 + bar_w, ly1),
        radius=8,
        fill=(9, 14, 26, 232),
        outline=(71, 85, 105, 225),
        width=1,
    )

    for r_idx, row in enumerate(rows):
        cur_x = x0 + 16
        cy = ly0 + 4 + r_idx * row_h
        mid_y = cy + 9
        for col, label, style, item_w in row:
            if style == "dashed":
                d.line([(cur_x, mid_y), (cur_x + 8, mid_y)], fill=(*col, 255), width=3)
                d.line([(cur_x + 12, mid_y), (cur_x + 20, mid_y)], fill=(*col, 255), width=3)
                tx = cur_x + 25
            elif style == "dashdot":
                d.line([(cur_x, mid_y), (cur_x + 10, mid_y)], fill=(*col, 255), width=3)
                d.ellipse((cur_x + 14, mid_y - 2, cur_x + 18, mid_y + 2), fill=(*col, 255))
                tx = cur_x + 24
            elif style == "hatch":
                d.rounded_rectangle((cur_x, cy + 3, cur_x + 14, cy + 15), radius=3, fill=(14, 116, 144, 150), outline=(*col, 235), width=1)
                d.line([(cur_x + 2, cy + 13), (cur_x + 8, cy + 5)], fill=(*col, 255), width=2)
                d.line([(cur_x + 7, cy + 13), (cur_x + 13, cy + 5)], fill=(*col, 255), width=2)
                tx = cur_x + 19
            elif style == "dotted":
                for ox in (2, 9, 16):
                    d.ellipse((cur_x + ox - 2, mid_y - 2, cur_x + ox + 2, mid_y + 2), fill=(*col, 255))
                tx = cur_x + 24
            else:
                d.rounded_rectangle((cur_x, cy + 3, cur_x + 12, cy + 15), radius=3, fill=(*col, 235), outline=(255, 255, 255, 190), width=1)
                tx = cur_x + 17
            d.text((tx, cy + 1), label, fill=(226, 232, 240, 255), font=f)
            cur_x += item_w


def _parse_spc_cig_tier(props: dict[str, Any], hazard_key: str = "") -> int:
    """Parse Official NOAA SPC SCN 26-11 Conditional Intensity Group tier (0..3).
    Matches compact/spaced 'CIG 1/2/3', 'Group 1/2/3', 'Level 1/2/3', legacy 'SIGN', rejects CIG0,
    and enforces the operational Hail CIG2 cap (matching SeverePage.tsx & spc.rs)."""
    pre = props.get("_cig_tier")
    if isinstance(pre, int) and 0 <= pre <= 3:
        return min(pre, 2) if hazard_key == "hail" else pre
    lbl = str(props.get("LABEL") or props.get("label") or "").strip().upper()
    lbl2 = str(props.get("LABEL2") or props.get("label2") or "").strip().upper()
    combined = f"{lbl} {lbl2}"
    # Explicitly reject CIG0 / Level 0 / Group 0
    if re.search(r"\b(?:CIG\s*|GROUP\s*|LEVEL\s*)0\b", combined):
        return 0
    m = re.search(r"\b(?:CIG\s*|GROUP\s*|LEVEL\s*)([123])\b", combined)
    if m:
        tier = int(m.group(1))
    elif lbl == "SIGN" or "CONDITIONAL INTENSITY" in combined or "SIGNIFICANT" in combined:
        tier = 1
    else:
        return 0
    if hazard_key == "hail":
        tier = min(tier, 2)
    return tier


def _extract_spc_cig_features(severe_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect Official NWS SPC CIG1/CIG2/CIG3/SIGN stronger-storm contour features across tornado/wind/hail."""
    overlays = severe_payload.get("spc_overlays") or {}
    out: list[dict[str, Any]] = []
    seen_geom: dict[str, int] = {}
    for key in ("tornado", "wind", "hail"):
        layer = overlays.get(key)
        if not isinstance(layer, dict):
            continue
        for feat in layer.get("features") or []:
            props = feat.get("properties") or {}
            tier = _parse_spc_cig_tier(props, hazard_key=key)
            if tier <= 0:
                continue
            geom = feat.get("geometry") or {}
            sig_key = hashlib.sha256(json.dumps(geom, sort_keys=True).encode()).hexdigest()
            prev_idx = seen_geom.get(sig_key)
            norm_feat = {**feat, "properties": {**props, "_cig_tier": tier}}
            if prev_idx is None:
                seen_geom[sig_key] = len(out)
                out.append(norm_feat)
            elif tier > int((out[prev_idx].get("properties") or {}).get("_cig_tier") or 0):
                out[prev_idx] = norm_feat
    return out


def _draw_legend_ribbon_dash(
    d: ImageDraw.ImageDraw,
    x: int,
    mid_y: int,
    col: tuple[int, int, int],
    pattern: str = "dashed",
) -> None:
    """Draw a mini website-style dashed line + translucent inward ribbon swatch for the docked legend."""
    # Mini soft translucent inner edge ribbon underneath the dash
    d.rectangle((x, mid_y + 1, x + 22, mid_y + 6), fill=(*col, 95))
    d.line([(x, mid_y), (x + 22, mid_y)], fill=(9, 13, 22, 235), width=4)
    if pattern == "dotted":
        for ox in (2, 9, 16):
            d.line([(x + ox, mid_y), (x + ox + 3, mid_y)], fill=(*col, 255), width=2)
    else:
        d.line([(x + 1, mid_y), (x + 9, mid_y)], fill=(*col, 255), width=2)
        d.line([(x + 13, mid_y), (x + 21, mid_y)], fill=(*col, 255), width=2)


def _thunder_tier_label(prob: int) -> str:
    if prob >= 60:
        return "Widespread"
    if prob >= 35:
        return "Scattered"
    if prob >= 15:
        return "Isolated"
    return "None"


def draw_severe_docked_legend(
    canvas: Image.Image,
    legend_box: tuple[int, int, int, int],
    is_extended: bool,
    has_2pct_tor: bool,
    drew_heeler_sig: bool,
    drew_cig: bool,
    drew_thunder: bool = False,
) -> None:
    """Website-matched docked 3-row color legend cleanly below the map (zero overlap with Arkansas)."""
    x0, y0, x1, y1 = legend_box
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Bottom-rounded dark footer panel matching SeverePage.tsx legend card
    r = 16
    d.rounded_rectangle((x0, y0 - r, x1, y1), radius=r, fill=(11, 17, 29, 255))
    d.rectangle((x0, y0 - r, x1, y0), fill=(0, 0, 0, 0))
    d.line([(x0, y0), (x1, y0)], fill=(45, 62, 86, 255), width=1)

    f_lbl = load_font(12, bold=True)
    f_val = load_font(12, bold=False)
    f_note = load_font(11, bold=False)

    # Row 1: Heeler Model Cool-Spectrum Fill + Heeler Sig Hatching
    r1_y = y0 + 10
    cx = x0 + 14
    hdr1 = "Heeler Model (Cool Fill):"
    d.text((cx, r1_y), hdr1, fill=(226, 232, 240, 255), font=f_lbl)
    cx += int(d.textbbox((0, 0), hdr1, font=f_lbl)[2]) + 10
    heeler_stops = (
        [
            ((103, 232, 249), "2%"),
            ((6, 182, 212), "5%"),
            ((59, 130, 246), "10-15%"),
            ((129, 140, 248), "20-30%"),
            ((168, 85, 247), "35-45%"),
            ((217, 70, 239), "50%+"),
        ]
        if has_2pct_tor
        else [
            ((34, 211, 238), "5%"),
            ((59, 130, 246), "10-15%"),
            ((129, 140, 248), "20-30%"),
            ((168, 85, 247), "35-45%"),
            ((217, 70, 239), "50%+"),
        ]
    )
    for rgb, lbl in heeler_stops:
        d.ellipse((cx, r1_y + 2, cx + 11, r1_y + 13), fill=(*rgb, 240), outline=(255, 255, 255, 160), width=1)
        cx += 15
        d.text((cx, r1_y), lbl, fill=(203, 213, 225, 255), font=f_val)
        cx += int(d.textbbox((0, 0), lbl, font=f_val)[2]) + 10
    if drew_heeler_sig or not is_extended:
        # Cool ice-cyan hatched swatch matching SeverePage.tsx
        d.rounded_rectangle((cx, r1_y + 1, cx + 16, r1_y + 13), radius=3, fill=(14, 116, 144, 160), outline=(186, 230, 253, 240), width=1)
        d.line([(cx + 2, r1_y + 11), (cx + 8, r1_y + 3)], fill=(205, 238, 255, 255), width=2)
        d.line([(cx + 7, r1_y + 11), (cx + 13, r1_y + 3)], fill=(205, 238, 255, 255), width=2)
        cx += 21
        d.text((cx, r1_y), "Heeler Sig (Stronger)", fill=(186, 230, 253, 255), font=f_lbl)

    # Row 2: Official NWS SPC (Dashed Outline + Inner Edge Ribbon)
    r2_y = y0 + 38
    cx = x0 + 14
    hdr2 = "Official NWS SPC (Dashed + Inner Edge):"
    d.text((cx, r2_y), hdr2, fill=(248, 250, 252, 255), font=f_lbl)
    cx += int(d.textbbox((0, 0), hdr2, font=f_lbl)[2]) + 10
    nws_stops = (
        [((250, 204, 21), "15%"), ((249, 115, 22), "30%+")]
        if is_extended
        else [
            ((74, 222, 128), "1/5"),
            ((250, 204, 21), "2/5"),
            ((249, 115, 22), "3/5"),
            ((239, 68, 68), "4/5"),
            ((217, 70, 239), "5/5"),
        ]
    )
    for rgb, lbl in nws_stops:
        _draw_legend_ribbon_dash(d, cx, r2_y + 6, rgb, pattern="dashed")
        cx += 26
        d.text((cx, r2_y), lbl, fill=(226, 232, 240, 255), font=f_val)
        cx += int(d.textbbox((0, 0), lbl, font=f_val)[2]) + 11

    # Row 3: Official NWS Stronger-Storm Tiers (White/Yellow/Pink Dashed + Inner Edge) + % explanation
    r3_y = y0 + 66
    cx = x0 + 14
    if not is_extended:
        hdr3 = "NWS Stronger-Storm Tiers (Inner Edge):"
        d.text((cx, r3_y), hdr3, fill=(226, 232, 240, 255), font=f_lbl)
        cx += int(d.textbbox((0, 0), hdr3, font=f_lbl)[2]) + 10
        for rgb, lbl in [
            ((248, 250, 252), "Tier 1"),
            ((253, 224, 71), "Tier 2"),
            ((244, 114, 182), "Tier 3"),
        ]:
            _draw_legend_ribbon_dash(d, cx, r3_y + 6, rgb, pattern="dotted")
            cx += 26
            d.text((cx, r3_y), lbl, fill=(*rgb, 245), font=f_val)
            cx += int(d.textbbox((0, 0), lbl, font=f_val)[2]) + 10
        if drew_thunder:
            cx += 6
            d.rounded_rectangle((cx, r3_y + 1, cx + 11, r3_y + 12), radius=3, fill=(56, 189, 248, 170), outline=(125, 211, 252, 240), width=1)
            cx += 15
            th_leg = "Heeler T-Storm"
            d.text((cx, r3_y), th_leg, fill=(125, 211, 252, 255), font=f_lbl)
            cx += int(d.textbbox((0, 0), th_leg, font=f_lbl)[2]) + 6
            d.text((cx, r3_y + 1), "· % = within 25 mi", fill=(148, 163, 184, 255), font=f_note)
        else:
            d.text((cx + 4, r3_y + 1), "· % = within 25 mi", fill=(148, 163, 184, 255), font=f_note)
    else:
        d.text(
            (cx, r3_y + 1),
            "Percentages = chance of severe weather within 25 miles of any point · Solid cool fill = Heeler 3-Center Ensemble.",
            fill=(148, 163, 184, 255),
            font=f_note,
        )

    composite_clipped(canvas, ov, (x0, y0, x1, y1), radius=16, round_bottom=True)


def draw_longrange_docked_legend(
    canvas: Image.Image,
    legend_box: tuple[int, int, int, int],
    mem_cnt: int,
    drew_snow_idw: bool,
) -> None:
    """Clean website-matched docked legend footer for Long-Range & Snow maps."""
    x0, y0, x1, y1 = legend_box
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle((x0, y0, x1, y1), fill=(11, 17, 29, 255))
    d.line([(x0, y0), (x1, y0)], fill=(45, 62, 86, 255), width=1)
    f_lbl = load_font(12, bold=True)
    f_note = load_font(11, bold=False)

    r1_y = y0 + 12
    cx = x0 + 16
    items: list[tuple[tuple[int, int, int], str]] = [
        ((249, 115, 22), "Official NOAA CPC 8-14 Day Temp Outlook (Warm/Cool Fill)"),
    ]
    if drew_snow_idw:
        items.append(((96, 165, 250), f"Heeler Snow Odds ({mem_cnt} Runs)"))
    else:
        items.append(((96, 165, 250), f"Heeler {mem_cnt}-Run Guidance"))
    for rgb, lbl in items:
        d.rounded_rectangle((cx, r1_y + 2, cx + 12, r1_y + 14), radius=3, fill=(*rgb, 230), outline=(255, 255, 255, 180), width=1)
        cx += 18
        d.text((cx, r1_y), lbl, fill=(226, 232, 240, 255), font=f_lbl)
        cx += int(d.textbbox((0, 0), lbl, font=f_lbl)[2]) + 18

    d.text(
        (x0 + 16, y0 + 38),
        "Shading compares 6-14 day pattern odds against normal seasonal weather · City circles mark exact Arkansas reference hubs.",
        fill=(148, 163, 184, 255),
        font=f_note,
    )
    composite_clipped(canvas, ov, (x0, y0, x1, y1), radius=16, round_bottom=True)


def _parse_ct_hour_24(label: Any) -> int | None:
    """Parses '8 PM CT', '12 AM CT', '11 PM' into 0..23 hour."""
    s = str(label or "").strip().upper()
    m = re.search(r"\b(\d{1,2})\s*(AM|PM)\b", s)
    if not m:
        return None
    hr = int(m.group(1)) % 12
    if m.group(2) == "PM":
        hr += 12
    return hr


def _is_overnight_window(arrival: Any, end: Any) -> bool:
    """True when a town's Day 1 storm window overlaps after-dark / overnight hours (7 PM – 6 AM CT)."""
    sh = _parse_ct_hour_24(arrival)
    eh = _parse_ct_hour_24(end)
    if sh is None and eh is None:
        return False
    # Overnight hours in 24h clock: 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6
    overnight_set = {19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6}
    if sh in overnight_set or eh in overnight_set:
        return True
    if sh is not None and eh is not None:
        # Check intermediate hours (e.g., 5 PM -> 9 PM spans 7–9 PM!)
        cur = sh
        for _ in range(8):
            if cur in overnight_set:
                return True
            if cur == eh:
                break
            cur = (cur + 1) % 24
    return False


def _short_time_window(arrival: Any, end: Any) -> str:
    a = str(arrival or "").replace(" CT", "").replace(" CST", "").replace(" CDT", "").strip()
    e = str(end or "").replace(" CT", "").replace(" CST", "").replace(" CDT", "").strip()
    if a.lower() == "now":
        return "Active Now"
    if a and e:
        return f"{a}-{e}"
    return a or "Tonight"


def _summarize_overnight_regional_timing(ar_pts: list[dict[str, Any]]) -> list[str]:
    """Builds clean West -> Central -> East Arkansas overnight arrival timing bullets from live Day 1 points."""
    active = [
        p
        for p in ar_pts
        if (
            max(
                int(p.get("tornado_intensity") or 0),
                int(p.get("wind_intensity") or 0),
                int(p.get("hail_intensity") or 0),
                SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0),
            )
            >= 1
        )
        and p.get("arrival_time")
        and p.get("end_time")
        and _is_overnight_window(p.get("arrival_time"), p.get("end_time"))
    ]
    if not active:
        return []

    def _conv_ord(hr24: int) -> int:
        # Linear convective-day hour starting at 6 AM = 0 .. 5 AM = 23
        return (hr24 - 6) % 24

    def _fmt_hr(conv_h: int) -> str:
        h24 = (conv_h + 6) % 24
        if h24 == 0:
            return "12 AM CT"
        if h24 == 12:
            return "12 PM CT"
        return f"{h24 - 12} PM CT" if h24 > 12 else f"{h24} AM CT"

    bands = [
        ("West AR", lambda lo: lo <= -93.18, ["Fayetteville", "Fort Smith", "Texarkana", "Mena", "Magnolia"]),
        ("Central / South-Central AR", lambda lo: -93.18 < lo <= -92.15, ["Little Rock", "Conway", "Hot Springs", "Russellville", "El Dorado"]),
        ("Central-East / North-Central AR", lambda lo: -92.15 < lo <= -91.25, ["Beebe", "Searcy", "Pine Bluff", "Monticello", "Batesville", "Heber Springs"]),
        ("East AR / Delta", lambda lo: lo > -91.25, ["Jonesboro", "Forrest City", "Helena-West Helena", "West Memphis", "Blytheville"]),
    ]
    out: list[str] = []
    for label, pred, pref_cities in bands:
        sub = [p for p in active if p.get("lon") is not None and pred(float(p["lon"]))]
        if not sub:
            continue
        starts = [_conv_ord(h) for h in (_parse_ct_hour_24(p.get("arrival_time")) for p in sub) if h is not None]
        ends = [_conv_ord(h) for h in (_parse_ct_hour_24(p.get("end_time")) for p in sub) if h is not None]
        if not starts or not ends:
            continue
        # Ensure end >= start in convective coordinates (e.g., 6 AM wraps to 24)
        adj_ends = [e if e >= s else e + 24 for s, e in zip(starts, ends)]
        win_s = _fmt_hr(min(starts))
        win_e = _fmt_hr(max(adj_ends) % 24)
        names_avail = {str(p.get("name") or "") for p in sub}
        picked = [c for c in pref_cities if c in names_avail][:4]
        if not picked:
            picked = [str(p.get("name") or "") for p in sub[:3] if p.get("name")]
        city_str = ", ".join(picked)
        out.append(f"{label} ({city_str}): {win_s} to {win_e}")
    return out


def render_severe_graphic(
    severe_payload: dict[str, Any],
    mode_label: str,
    headline: str,
    is_extended: bool,
    out_path: Path,
    is_overnight: bool = False,
) -> Path:
    bg_rgba = (12, 16, 30, 255) if is_overnight else (15, 22, 33, 255)
    canvas = Image.new("RGBA", (1200, 750), bg_rgba)
    if is_overnight:
        badge_txt = "OVERNIGHT SEVERE OUTLOOK · TONIGHT"
        badge_col = (159, 18, 57)
        sub_txt = "Shaded Area = Heeler Model · Dashed Outline + Inner Edge = Official NWS SPC · Overnight Timing (CT)"
    elif is_extended:
        badge_txt = "EXTENDED SEVERE (DAYS 4-8)"
        badge_col = (180, 83, 9)
        sub_txt = "Shaded Area = Heeler 3-Center Model · Dashed Outline + Inner Edge = Official NWS SPC"
    else:
        badge_txt = f"ARKANSAS SEVERE OUTLOOK · {mode_label.upper()}"
        badge_col = (185, 28, 28)
        sub_txt = "Shaded Area = Heeler Model · Dashed Outline + Inner Edge = Official NWS SPC"
    draw_header_footer(
        canvas,
        badge_text=badge_txt,
        badge_color=badge_col,
        title=headline,
        subtitle=sub_txt,
        footer_right="heelerwn.com/severe",
    )

    # Left Map Card (website-matched: clean unobstructed map viewport + docked 3-row legend below!)
    card_box = (32, 128, 756, 694)
    map_box = (34, 130, 754, 594)
    legend_box = (34, 594, 754, 692)
    d_bg = ImageDraw.Draw(canvas)
    d_bg.rounded_rectangle(card_box, radius=18, fill=(17, 24, 36, 255), outline=(51, 65, 85, 255), width=2)

    proj = draw_arkansas_base(canvas, map_box, round_bottom=False, radius=16, monochrome=True)
    ar_mask = _arkansas_pixel_mask(proj, map_box)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))

    all_pts = severe_payload.get("points") or []
    pts_list = [p for p in all_pts if p.get("in_arkansas", True)]
    is_day3 = (not is_extended) and (int(severe_payload.get("outlook_day") or 0) == 3 or "day 3" in mode_label.lower())

    # Layer 0.5 (Subtle Non-Severe Thunder Wash): Independent Heeler General Thunder (15%+) underneath severe layers
    drew_thunder_wash = False
    ar_max_thunder = 0
    thunder_bands: list[dict[str, Any]] = []
    if not is_extended:
        ar_max_thunder = max((int(p.get("thunder_prob_pct") or 0) for p in pts_list), default=0)
        if ar_max_thunder >= 15:
            th_samples = [
                (float(p["lon"]), float(p["lat"]), float(int(p.get("thunder_prob_pct") or 0)))
                for p in all_pts
                if p.get("lon") is not None and p.get("lat") is not None
            ]
            th_ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            drew_thunder_wash = bool(
                draw_ensemble_idw_layer(
                    th_ov,
                    proj,
                    map_box,
                    th_samples,
                    min_threshold=15.0,
                    thunder_ramp=True,
                    ar_mask=ar_mask,
                    out_bands=thunder_bands,
                )
            )
            if drew_thunder_wash:
                # Keep non-severe thunder wash soft (~55% alpha) so severe polygons stay crisp on top
                th_arr = np.array(th_ov)
                th_arr[:, :, 3] = (th_arr[:, :, 3].astype(np.float32) * 0.55).astype(np.uint8)
                overlay.alpha_composite(Image.fromarray(th_arr, mode="RGBA"))

    # Layer 1 (Clean Overlay): Heeler Cool-Spectrum Model Fill + Contours FIRST (zero mud!)
    if is_extended:
        ens_samples = [
            (
                float(p["lon"]),
                float(p["lat"]),
                float(
                    max(
                        int(p.get("model_consensus_prob_pct") or 0),
                        int(p.get("euro_prob_pct") or 0),
                        int(p.get("gfs_prob_pct") or 0),
                        int(p.get("gem_prob_pct") or 0),
                    )
                ),
            )
            for p in all_pts
            if p.get("lon") is not None and p.get("lat") is not None
        ]
    else:
        ens_samples = [
            (
                float(p["lon"]),
                float(p["lat"]),
                float(
                    max(
                        int(p.get("tornado_prob_pct") or 0),
                        int(p.get("wind_prob_pct") or 0),
                        int(p.get("hail_prob_pct") or 0),
                    )
                ),
            )
            for p in all_pts
            if p.get("lon") is not None and p.get("lat") is not None
        ]
    has_2pct_tor_zone = (
        (not is_extended)
        and (not is_day3)
        and any(
            int(p.get("tornado_prob_pct") or 0) == 2
            and max(int(p.get("wind_prob_pct") or 0), int(p.get("hail_prob_pct") or 0)) < 5
            for p in all_pts
        )
    )
    heeler_bands: list[dict[str, Any]] = []
    drew_idw = bool(
        draw_ensemble_idw_layer(
            overlay,
            proj,
            map_box,
            ens_samples,
            min_threshold=2.0 if has_2pct_tor_zone else 5.0,
            cool_severe_ramp=True,
            ar_mask=ar_mask,
            out_bands=heeler_bands,
        )
    )

    # Layer 2: Heeler Sig Stronger-Storm Diagonal Hatching (cool ice-cyan ///, Days 1-3)
    drew_heeler_sig = False
    heeler_sig_pts: list[tuple[float, float]] = []
    ar_max_sig = 0
    if not is_extended:
        ar_max_sig = max(
            (max(int(p.get("tornado_sig") or 0), int(p.get("wind_sig") or 0), int(p.get("hail_sig") or 0)) for p in pts_list),
            default=0,
        )
        sig_samples = [
            (
                float(p["lon"]),
                float(p["lat"]),
                float(
                    max(
                        int(p.get("tornado_sig") or 0),
                        int(p.get("wind_sig") or 0),
                        int(p.get("hail_sig") or 0),
                    )
                ),
            )
            for p in all_pts
            if p.get("lon") is not None and p.get("lat") is not None
        ]
        drew_heeler_sig = draw_heeler_sig_contour(
            overlay,
            proj,
            map_box,
            sig_samples,
            threshold=0.55,
            ar_mask=ar_mask,
            out_sig_pts=heeler_sig_pts,
        )

    # Layers 3, 4 & 5: Official NWS SPC Two-Layer Inward Ribbons (SPC + CIG1-3)
    # -> Crisp AR County Lines + Bright White AR State Border ON TOP of fills/ribbons
    # -> Razor-Sharp Continuous-Dark-Backed Colored Dashed Outlines ON TOP!
    spc_geo = severe_payload.get("spc_geojson") if is_extended else (severe_payload.get("spc_overlays") or {}).get("categorical")
    cig_feats = [] if is_extended else _extract_spc_cig_features(severe_payload)
    spc_zone_pills: list[dict[str, Any]] = []
    drew_spc, drew_cig = draw_nws_spc_clean_overlay(
        overlay,
        proj,
        map_box,
        spc_geo,
        is_extended,
        cig_features=cig_feats,
        draw_borders_between=True,
        ar_mask=ar_mask,
        out_zone_pills=spc_zone_pills,
    )

    # Layer 6: Website-Style Clean City Circle Pins + Crisp White Haloed Names (12 AR Hubs)
    od = ImageDraw.Draw(overlay)
    used_boxes = draw_website_city_pins(od, proj, map_box)

    # Website-matched bottom-left AR Max status pill & bottom-right OSM attribution (protected from floating pills!)
    if is_extended:
        hlr_max_e = max(
            int(severe_payload.get("heeler_max_prob_pct") or 0),
            int(severe_payload.get("euro_max_prob_pct") or 0),
            int(severe_payload.get("gfs_max_prob_pct") or 0),
            int(severe_payload.get("gem_max_prob_pct") or 0),
        )
        spc_st = str(severe_payload.get("spc_status") or "Monitoring")
        status_txt = f"AR Max · Heeler {hlr_max_e}% · NWS {spc_st}"
    else:
        ar_peak_p = max(
            (max(int(p.get("tornado_prob_pct") or 0), int(p.get("wind_prob_pct") or 0), int(p.get("hail_prob_pct") or 0)) for p in pts_list),
            default=0,
        )
        ar_top_cat = max(pts_list, key=lambda p: SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0), default={}).get("spc_category", "NONE")
        ar_top_spc_lvl = SPC_RANK.get(str(ar_top_cat).upper(), 0)
        sig_suf = " (High Sig)" if ar_max_sig >= 2 else (" (Sig)" if ar_max_sig >= 1 else "")
        cig_suf = ""
        if drew_cig and cig_feats:
            max_t = max((_parse_spc_cig_tier(cf.get("properties") or {}) for cf in cig_feats), default=1)
            if max_t >= 1:
                cig_suf = f" (T{max_t})"
        nws_pill_lbl = f"{ar_top_spc_lvl}/5{cig_suf}" if ar_top_spc_lvl >= 1 else ("TSTM" if str(ar_top_cat).upper() == "TSTM" else "0/5")
        if ar_peak_p > 0:
            th_suf = f" · T {ar_max_thunder}%" if ar_max_thunder >= 15 else ""
            status_txt = f"AR Max · Heeler {ar_peak_p}%{sig_suf}{th_suf} · NWS {nws_pill_lbl}"
        elif ar_max_thunder >= 15:
            status_txt = f"AR Max · Heeler Thunder {ar_max_thunder}% · NWS {nws_pill_lbl}"
        else:
            status_txt = f"AR Max · Heeler 0% · NWS {nws_pill_lbl}"
    used_boxes.append(draw_map_status_pill(od, map_box, status_txt))
    used_boxes.append(draw_map_attribution(od, map_box))

    # Layer 7: Website-Style Collision-Free Floating Zone Pills (`• NWS 2/5`, `• NWS Tier 1`, `■ Heeler 10-15%`, `/// Heeler Sig`)
    # Place NWS pills first, then Heeler Sig, then Heeler bands (highest band first, up to 2 Heeler bands to stay ultra-clean!)
    for zp in spc_zone_pills:
        pw, ph = measure_zone_pill(od, zp["tag"])
        placed = _pick_clean_pill_anchor(zp["candidates"], pw, ph, map_box, used_boxes)
        if placed:
            (cx, cy), box = placed
            used_boxes.append(box)
            draw_zone_pill(
                od,
                cx,
                cy,
                zp["tag"],
                accent_rgb=zp["rgb"],
                border_style=zp["border_style"],
                text_rgb=zp["text_rgb"],
            )

    if drew_heeler_sig and heeler_sig_pts:
        sig_tag = "Heeler High Sig" if ar_max_sig >= 2 else "Heeler Sig"
        pw, ph = measure_zone_pill(od, sig_tag)
        placed = _pick_clean_pill_anchor(heeler_sig_pts, pw, ph, map_box, used_boxes)
        if placed:
            (cx, cy), box = placed
            used_boxes.append(box)
            draw_zone_pill(od, cx, cy, sig_tag, accent_rgb=(186, 230, 253), border_style="solid", hatched=True)

    for hb in sorted(heeler_bands, key=lambda b: b["lo"], reverse=True)[:3]:
        pw, ph = measure_zone_pill(od, hb["tag"])
        placed = _pick_clean_pill_anchor(hb["candidates"], pw, ph, map_box, used_boxes)
        if placed:
            (cx, cy), box = placed
            used_boxes.append(box)
            draw_zone_pill(od, cx, cy, hb["tag"], accent_rgb=hb["rgb"], border_style="solid")

    # Also place up to 2 crisp sky-blue floating pills for Heeler Thunder bands so NO shaded Heeler zone goes unlabeled!
    if drew_thunder_wash and thunder_bands:
        # Prefer the highest Thunder tier AND the broadest outer Thunder tier if distinct
        tb_sorted = sorted(thunder_bands, key=lambda b: b["lo"], reverse=True)
        tb_to_place = tb_sorted[:2] if len(tb_sorted) <= 2 else [tb_sorted[0], tb_sorted[-1]]
        for tb in tb_to_place:
            pw, ph = measure_zone_pill(od, tb["tag"])
            placed = _pick_clean_pill_anchor(tb["candidates"], pw, ph, map_box, used_boxes)
            if placed:
                (cx, cy), box = placed
                used_boxes.append(box)
                draw_zone_pill(od, cx, cy, tb["tag"], accent_rgb=tb["rgb"], border_style="solid")

    composite_clipped(canvas, overlay, map_box, radius=16, round_bottom=False)
    draw_severe_docked_legend(canvas, legend_box, is_extended, has_2pct_tor_zone, drew_heeler_sig, drew_cig, drew_thunder=drew_thunder_wash)

    # Re-stroke clean card border on top so seam between map & legend is crisp
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle(card_box, radius=18, outline=(56, 74, 100, 255), width=2)

    # Right panel — website-matched sleek dark slate card (Official NWS SPC vs. Heeler + Key Cities/Timing + Briefing)
    rp_fill = (20, 22, 42) if is_overnight else (22, 30, 44)
    rp_outline = (136, 19, 55) if is_overnight else (51, 65, 85)
    d.rounded_rectangle((774, 128, 1168, 694), radius=18, fill=rp_fill, outline=rp_outline, width=2)
    f_sec = load_font(13, bold=True)
    f_small = load_font(14, bold=False)

    d.text(
        (796, 144),
        "OVERNIGHT RISK & TIMING (TONIGHT)" if is_overnight else "OFFICIAL NWS VS. HEELER (0-5 SCALE)",
        fill=(251, 113, 133) if is_overnight else (248, 113, 113),
        font=f_sec,
    )
    by_name = {str(p.get("name") or ""): p for p in pts_list}
    if is_extended:
        d.text((796, 168), f"Window: {severe_payload.get('day_label', mode_label)}", fill=(248, 250, 252), font=load_font(20, bold=True))
        d.rounded_rectangle((796, 200, 1146, 238), radius=8, fill=(66, 48, 18), outline=(250, 204, 21), width=1)
        d.text((808, 210), fit_single_line(d, f"Official NWS SPC: {severe_payload.get('spc_status', 'Monitoring')}", load_font(14, bold=True), 326), fill=(254, 240, 138), font=load_font(14, bold=True))

        euro_p = int(severe_payload.get("euro_max_prob_pct") or 0)
        gfs_p = int(severe_payload.get("gfs_max_prob_pct") or 0)
        gem_p = int(severe_payload.get("gem_max_prob_pct") or 0)
        hlr_p = int(severe_payload.get("heeler_max_prob_pct") or 0)
        ens_peak_p = max(euro_p, gfs_p, gem_p)
        d.rounded_rectangle((796, 248, 1146, 320), radius=8, fill=(18, 32, 58), outline=(99, 102, 241), width=1)
        d.text((808, 256), f"Heeler 3-Center Peak: {ens_peak_p}% (Blend {hlr_p}%)", fill=(165, 180, 252), font=load_font(14, bold=True))
        d.text((808, 279), f"Euro {euro_p}% · U.S. GFS {gfs_p}% · Canadian {gem_p}%", fill=(203, 213, 225), font=load_font(13, bold=False))
        d.text((808, 299), f"Model Agreement: {severe_payload.get('model_agreement', 'Low')} · % = within 25 mi", fill=(148, 163, 184), font=load_font(12, bold=False))
        disc = sanitize_public_weather_text(str(severe_payload.get("summary") or "Extended severe signal detected; track daily updates as higher-resolution models come into range."))
        div_y = 334
    else:
        max_tor = max((int(p.get("tornado_prob_pct") or 0) for p in pts_list), default=0)
        max_wnd = max((int(p.get("wind_prob_pct") or 0) for p in pts_list), default=0)
        max_hil = max((int(p.get("hail_prob_pct") or 0) for p in pts_list), default=0)
        max_hlr_lvl = max(
            (max(int(p.get("tornado_intensity") or 0), int(p.get("wind_intensity") or 0), int(p.get("hail_intensity") or 0)) for p in pts_list),
            default=0,
        )
        max_hlr_sig = ar_max_sig
        top_cat = max(pts_list, key=lambda p: SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0), default={}).get("spc_category", "NONE")
        storm_env = severe_payload.get("storm_environment") or {}
        sig_haz = [str(h) for h in (storm_env.get("significant_hazards") or []) if h]
        refs = severe_payload.get("refs_3km") or {}
        uh75_peak = int(refs.get("uh75_peak_pct") or 0)

        # Box 1: Official NWS SPC
        nws_h = 58 if (drew_cig or sig_haz) else 38
        d.rounded_rectangle((796, 168, 1146, 168 + nws_h), radius=8, fill=(66, 48, 18), outline=(250, 204, 21), width=1)
        d.text(
            (808, 177),
            fit_single_line(d, f"Official NWS SPC: {SPC_LABELS.get(str(top_cat).upper(), str(top_cat))}", load_font(14, bold=True), 326),
            fill=(254, 240, 138),
            font=load_font(14, bold=True),
        )
        if drew_cig or sig_haz:
            compact_haz = [re.sub(r"^Stronger\s+", "", h, flags=re.IGNORECASE).replace(" Potential", "") for h in sig_haz[:2]]
            cig_note = f"Stronger-Storm Zone: {', '.join(compact_haz)}" if compact_haz else "Includes NWS Stronger-Storm Zone (White Dashed)"
            d.text((808, 200), fit_single_line(d, clean_glyphs(sanitize_public_weather_text(cig_note)), load_font(12, bold=False), 326), fill=(254, 249, 195), font=load_font(12, bold=False))

        # Box 2: Heeler Model (0-5 Level + Sig + Peaks + General Thunder / 3km Storm Sim)
        top_spc_rank = SPC_RANK.get(str(top_cat).upper(), 0)
        show_refs_sim = (not is_day3) and uh75_peak >= 15 and (max_hlr_lvl >= 2 or top_spc_rank >= 1)
        show_thunder_row = (not show_refs_sim) and ar_max_thunder >= 15
        th_tier_lbl = _thunder_tier_label(ar_max_thunder)
        h_y0 = 168 + nws_h + 10
        h_h = 88 if (show_refs_sim or show_thunder_row) else 70
        h_outline = (56, 189, 248) if (max_hlr_sig >= 1 or (max_hlr_lvl == 0 and ar_max_thunder >= 15)) else (99, 102, 241)
        d.rounded_rectangle((796, h_y0, 1146, h_y0 + h_h), radius=8, fill=(20, 26, 52), outline=h_outline, width=1)
        if max_hlr_lvl == 0 and ar_max_thunder >= 15:
            hlr_title = f"Heeler: General Thunder ({th_tier_lbl})"
            hlr_title_col = (125, 211, 252)
        else:
            hlr_title = f"Heeler: {heeler_level_label(max_hlr_lvl, max_hlr_sig, short=False)}"
            hlr_title_col = (186, 230, 253) if max_hlr_sig >= 1 else (165, 180, 252)
        f_ht = load_font(14, bold=True)
        for hsz in (14, 13, 12):
            cand_f = load_font(hsz, bold=True)
            f_ht = cand_f
            if d.textbbox((0, 0), clean_glyphs(hlr_title), font=cand_f)[2] <= 326:
                break
        d.text((808, h_y0 + 8), fit_single_line(d, hlr_title, f_ht, 326), fill=hlr_title_col, font=f_ht)
        if is_day3:
            d.text((808, h_y0 + 30), f"Combined Severe Peak: {max_wnd}%", fill=(248, 250, 252), font=load_font(15, bold=True))
            if show_thunder_row:
                d.text((808, h_y0 + 52), fit_single_line(d, f"Heeler Thunder: {ar_max_thunder}% ({th_tier_lbl})", load_font(12, bold=True), 326), fill=(125, 211, 252), font=load_font(12, bold=True))
                d.text((808, h_y0 + 69), "% = chance within 25 miles", fill=(148, 163, 184), font=load_font(11, bold=False))
            else:
                d.text((808, h_y0 + 51), "% = chance of severe weather within 25 miles", fill=(148, 163, 184), font=load_font(12, bold=False))
        else:
            d.text((808, h_y0 + 30), f"Tornado {max_tor}% · Wind {max_wnd}% · Hail {max_hil}%", fill=(248, 250, 252), font=load_font(15, bold=True))
            if show_refs_sim:
                top_c = refs.get("top_city")
                refs_txt = f"3 km Storm Sim: {uh75_peak}% rotating" + (f" ({top_c})" if top_c else " storms")
                f_rf = load_font(12, bold=True)
                if d.textbbox((0, 0), clean_glyphs(refs_txt), font=f_rf)[2] > 326:
                    f_rf = load_font(11, bold=True)
                d.text((808, h_y0 + 52), fit_single_line(d, refs_txt, f_rf, 326), fill=(125, 211, 252), font=f_rf)
                d.text((808, h_y0 + 69), "% = chance within 25 miles · Hatched = Heeler Sig", fill=(148, 163, 184), font=load_font(11, bold=False))
            elif show_thunder_row:
                d.text((808, h_y0 + 52), fit_single_line(d, f"Heeler Thunder: up to {ar_max_thunder}% ({th_tier_lbl})", load_font(12, bold=True), 326), fill=(125, 211, 252), font=load_font(12, bold=True))
                d.text((808, h_y0 + 69), "% = chance within 25 miles · Non-severe thunder separate", fill=(148, 163, 184), font=load_font(11, bold=False))
            else:
                d.text((808, h_y0 + 51), "% = chance of severe weather within 25 miles", fill=(148, 163, 184), font=load_font(12, bold=False))

        # Box 3: Compact 6-City Quick Glance (Overnight Arrival Timing for overnight_severe, 0-5 Risk Levels otherwise!)
        c_y0 = h_y0 + h_h + 12
        d.text(
            (796, c_y0),
            "OVERNIGHT ARRIVAL TIMING (CT)" if is_overnight else "KEY CITIES (NWS / HEELER)",
            fill=(251, 182, 206) if is_overnight else (148, 163, 184),
            font=load_font(12, bold=True),
        )
        c_grid_y = c_y0 + 18
        if is_overnight:
            # Prefer a West -> Central -> East mix of active Arkansas cities so Arkansans see tonight's progression!
            base_night_cities = ["Fort Smith", "Fayetteville", "Little Rock", "Beebe", "El Dorado", "Forrest City"]
            quick_cities = []
            for cn in base_night_cities:
                pt_c = by_name.get(cn)
                if pt_c and pt_c.get("arrival_time"):
                    quick_cities.append(cn)
            for fallback_cn in ("Hot Springs", "Conway", "Searcy", "Pine Bluff", "Monticello", "Jonesboro", "Texarkana"):
                if len(quick_cities) >= 6:
                    break
                pt_f = by_name.get(fallback_cn)
                if fallback_cn not in quick_cities and pt_f and pt_f.get("arrival_time"):
                    quick_cities.append(fallback_cn)
            for pad_cn in base_night_cities:
                if len(quick_cities) >= 6:
                    break
                if pad_cn not in quick_cities:
                    quick_cities.append(pad_cn)
            quick_cities = quick_cities[:6]
        else:
            # Dynamically prioritize highest-risk Arkansas cities first so localized threats (e.g., Texarkana / SW AR)
            # ALWAYS appear in KEY CITIES instead of showing six 0/5 · 0/5 hubs under an active severe headline!
            default_hubs = ["Little Rock", "Fayetteville", "Fort Smith", "Jonesboro", "Hot Springs", "El Dorado", "Texarkana", "Pine Bluff"]
            hub_bonus = {n: len(default_hubs) - i for i, n in enumerate(default_hubs)}
            ar_ranked = []
            for p_c in pts_list:
                if not p_c.get("in_arkansas", True):
                    continue
                cname = str(p_c.get("name") or "")
                if not cname:
                    continue
                spc_l = SPC_RANK.get(str(p_c.get("spc_category") or "NONE").upper(), 0)
                hlr_l = max(int(p_c.get("tornado_intensity") or 0), int(p_c.get("wind_intensity") or 0), int(p_c.get("hail_intensity") or 0))
                hlr_s = max(int(p_c.get("tornado_sig") or 0), int(p_c.get("wind_sig") or 0), int(p_c.get("hail_sig") or 0))
                peak_p = max(int(p_c.get("tornado_prob_pct") or 0), int(p_c.get("wind_prob_pct") or 0), int(p_c.get("hail_prob_pct") or 0))
                if max(spc_l, hlr_l) >= 1 or hlr_s >= 1 or peak_p >= 2:
                    ar_ranked.append(((max(spc_l, hlr_l), hlr_s, int(p_c.get("tornado_prob_pct") or 0), peak_p, hub_bonus.get(cname, 0)), cname))
            ar_ranked.sort(key=lambda x: x[0], reverse=True)
            quick_cities = []
            # Keep up to 4 highest-risk active cities so statewide anchor hubs (Little Rock / Fayetteville) still give context
            max_active_slots = 6 if len(ar_ranked) >= 6 else min(4, len(ar_ranked))
            for _, cn in ar_ranked[:max_active_slots]:
                if cn not in quick_cities:
                    quick_cities.append(cn)
            for fallback_cn in default_hubs:
                if len(quick_cities) >= 6:
                    break
                if fallback_cn not in quick_cities and fallback_cn in by_name:
                    quick_cities.append(fallback_cn)
            quick_cities = quick_cities[:6]
        f_cn = load_font(12, bold=True)
        f_cv = load_font(11 if is_overnight else 12, bold=is_overnight)
        for idx, cname in enumerate(quick_cities):
            pt = by_name.get(cname)
            col_i = idx % 2
            row_i = idx // 2
            bx0 = 796 + col_i * 178
            by0 = c_grid_y + row_i * 29
            bx1 = bx0 + 170
            by1 = by0 + 25
            d.rounded_rectangle((bx0, by0, bx1, by1), radius=6, fill=(28, 28, 44), outline=(58, 66, 88), width=1)
            if pt:
                spc_cat_u = str(pt.get("spc_category") or "NONE").upper()
                spc_l = SPC_RANK.get(spc_cat_u, 0)
                hlr_l = max(int(pt.get("tornado_intensity") or 0), int(pt.get("wind_intensity") or 0), int(pt.get("hail_intensity") or 0))
                hlr_s = max(int(pt.get("tornado_sig") or 0), int(pt.get("wind_sig") or 0), int(pt.get("hail_sig") or 0))
                th_p = int(pt.get("thunder_prob_pct") or 0)
                if is_overnight:
                    val_s = _short_time_window(pt.get("arrival_time"), pt.get("end_time")) if pt.get("arrival_time") else "Low Risk"
                else:
                    nws_c = f"{spc_l}/5" if spc_l >= 1 else ("TSTM" if spc_cat_u == "TSTM" else "0/5")
                    hlr_c = (f"{hlr_l}/5" + (" Sig" if hlr_s >= 1 else "")) if hlr_l >= 1 else (f"T {th_p}%" if th_p >= 15 else "0/5")
                    val_s = f"{nws_c} · {hlr_c}"
                vcol = (
                    (186, 230, 253)
                    if hlr_s >= 1
                    else (
                        (254, 240, 138)
                        if max(spc_l, hlr_l) >= 2
                        else (
                            (134, 239, 172)
                            if max(spc_l, hlr_l) >= 1
                            else ((125, 211, 252) if (th_p >= 15 or spc_cat_u == "TSTM") else (148, 163, 184))
                        )
                    )
                )
            else:
                val_s = "Low Risk" if is_overnight else "0/5 · 0/5"
                vcol = (148, 163, 184)
            f_city_row = load_font(11 if (is_overnight and len(cname) >= 11) else 12, bold=True)
            d.text((bx0 + 7, by0 + 6 if (is_overnight and len(cname) >= 11) else by0 + 5), cname, fill=(226, 232, 240), font=f_city_row)
            vb = d.textbbox((0, 0), val_s, font=f_cv)
            d.text((bx1 - 7 - (vb[2] - vb[0]), by0 + 6 if is_overnight else by0 + 5), val_s, fill=vcol, font=f_cv)

        disc = sanitize_public_weather_text(str(severe_payload.get("ai_discussion") or "Review live radar, county alerts, and town timing breakdown at heelerwn.com/severe."))
        # Reconcile any stale cached 0% text when live radar / NWS warnings escalated Day 1 probabilities above 0%
        if not is_day3:
            if max_tor > 0:
                disc = re.sub(r"\b0%\s*tornado\b", f"{max_tor}% tornado", disc, flags=re.IGNORECASE)
            if max_wnd > 0:
                disc = re.sub(r"\b0%\s*wind\b", f"{max_wnd}% wind", disc, flags=re.IGNORECASE)
            if max_hil > 0:
                disc = re.sub(r"\b0%\s*hail\b", f"{max_hil}% hail", disc, flags=re.IGNORECASE)
        # If an active NWS severe/tornado warning is in effect on Day 1, never show stale "remain quiet" text on the graphic!
        active_alert_banner = str(severe_payload.get("_active_ar_warning_summary") or "").strip()
        if active_alert_banner:
            disc = active_alert_banner
        div_y = c_grid_y + 3 * 29 + 8

    d.line((796, div_y, 1146, div_y), fill=(51, 65, 85), width=1)
    d.text((796, div_y + 10), "OVERNIGHT BRIEFING" if is_overnight else "FORECASTER BRIEFING", fill=(251, 191, 36), font=f_sec)
    y_txt = div_y + 30
    avail_lines = max(3, (634 - y_txt) // 20)
    max_brief_lines = min(9, avail_lines)
    brief_lines = wrap_text(d, disc.replace("\n", " "), f_small, 350, max_lines=max_brief_lines)
    if brief_lines and brief_lines[-1].endswith("..."):
        joined_b = " ".join(brief_lines)
        last_sent = max(joined_b.rfind(". "), joined_b.rfind("! "), joined_b.rfind("? "))
        if last_sent >= 80:
            brief_lines = wrap_text(d, joined_b[: last_sent + 1], f_small, 350, max_lines=max_brief_lines)
    for line in brief_lines:
        d.text((796, y_txt), line, fill=(226, 232, 240), font=f_small)
        y_txt += 20

    foot_bg = (159, 18, 57) if is_overnight else (127, 29, 29)
    foot_txt = "Keep NOAA Weather Radio & phone alerts LOUD tonight" if is_overnight else "Follow official NWS warnings for life safety"
    f_foot_b = load_font(13 if is_overnight else 14, bold=True)
    fb_w = d.textbbox((0, 0), foot_txt, font=f_foot_b)
    d.rounded_rectangle((796, 642, 1146, 678), radius=10, fill=foot_bg)
    d.text((796 + (350 - (fb_w[2] - fb_w[0])) / 2, 652), foot_txt, fill=(254, 226, 226), font=f_foot_b)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


_STATE_ABBR_TO_FIPS = {
    "AR": "05",
    "LA": "22",
    "MS": "28",
    "MO": "29",
    "OK": "40",
    "TN": "47",
    "TX": "48",
}

# Exact 36 out-of-state counties physically touching the Arkansas state border (mirrors backend-rs/src/services/nws.rs)
_BORDER_TOUCHING_UGCS: set[str] = {
    # Louisiana parishes touching AR
    "LAC015", "LAC017", "LAC027", "LAC035", "LAC067", "LAC111", "LAC119", "LAC123",
    # Missouri counties touching AR
    "MOC009", "MOC023", "MOC069", "MOC091", "MOC119", "MOC149", "MOC153", "MOC155", "MOC181", "MOC209", "MOC213",
    # Mississippi counties touching AR
    "MSC011", "MSC027", "MSC033", "MSC055", "MSC143", "MSC151",
    # Oklahoma counties touching AR
    "OKC001", "OKC041", "OKC079", "OKC089", "OKC135",
    # Tennessee counties touching AR
    "TNC045", "TNC097", "TNC157", "TNC167",
    # Texas counties touching AR
    "TXC037", "TXC067",
}

_BORDER_TOUCHING_FIPS: set[tuple[str, str]] = {
    (_STATE_ABBR_TO_FIPS[u[:2]], u[3:])
    for u in _BORDER_TOUCHING_UGCS
    if u[:2] in _STATE_ABBR_TO_FIPS and len(u) == 6
}

_BORDER_TOUCHING_NAMES: set[tuple[str, str]] = {
    ("Bossier", "LA"), ("Caddo", "LA"), ("Claiborne", "LA"), ("East Carroll", "LA"),
    ("Morehouse", "LA"), ("Union", "LA"), ("Webster", "LA"), ("West Carroll", "LA"),
    ("Barry", "MO"), ("Butler", "MO"), ("Dunklin", "MO"), ("Howell", "MO"),
    ("McDonald", "MO"), ("Oregon", "MO"), ("Ozark", "MO"), ("Pemiscot", "MO"),
    ("Ripley", "MO"), ("Stone", "MO"), ("Taney", "MO"),
    ("Bolivar", "MS"), ("Coahoma", "MS"), ("DeSoto", "MS"), ("Issaquena", "MS"),
    ("Tunica", "MS"), ("Washington", "MS"),
    ("Adair", "OK"), ("Delaware", "OK"), ("Le Flore", "OK"), ("McCurtain", "OK"), ("Sequoyah", "OK"),
    ("Dyer", "TN"), ("Lauderdale", "TN"), ("Shelby", "TN"), ("Tipton", "TN"),
    ("Bowie", "TX"), ("Cass", "TX"),
}


def _norm_county_name(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"\b(county|parish)\b", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _compact_county_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _norm_county_name(raw))


_BORDER_TOUCHING_NAME_KEYS: set[tuple[str, str]] = {
    (_compact_county_key(nm), st) for nm, st in _BORDER_TOUCHING_NAMES
}


def _filter_watch_to_ar_and_border(alert: dict[str, Any]) -> dict[str, Any]:
    """Filters a cross-border Tornado Watch strictly to Arkansas + the 36 directly border-touching
    out-of-state counties, returning a filtered copy plus dynamic graphic & Facebook caption disclaimers."""
    raw_ugcs = list(alert.get("ugc_codes") or [])
    kept_ugcs: list[str] = []
    ugc_trimmed_states: set[str] = set()
    ugc_trimmed_cnt = 0
    for code in raw_ugcs:
        c = str(code or "").strip().upper()
        if not c:
            continue
        if c.startswith("AR") or c in _BORDER_TOUCHING_UGCS:
            kept_ugcs.append(c)
        else:
            m = re.match(r"^([A-Z]{2})[CZ]\d{3}$", c)
            if m and m.group(1) != "AR":
                ugc_trimmed_states.add(m.group(1))
                ugc_trimmed_cnt += 1

    raw_area = str(alert.get("area_desc") or "").strip()
    ar_segs: list[str] = []
    border_segs: list[str] = []
    area_trimmed_states: set[str] = set()
    area_trimmed_cnt = 0
    for seg in raw_area.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        seg_clean = re.sub(r"\([^)]*\)", "", seg).strip()
        parts = [p.strip() for p in seg_clean.split(",") if p.strip()]
        if len(parts) >= 2:
            st_code = parts[-1].upper()[:2]
            if st_code == "AR":
                ar_segs.append(seg)
            elif st_code in _STATE_ABBR_TO_FIPS:
                if (_compact_county_key(parts[0]), st_code) in _BORDER_TOUCHING_NAME_KEYS:
                    border_segs.append(seg)
                else:
                    area_trimmed_states.add(st_code)
                    area_trimmed_cnt += 1
            else:
                area_trimmed_states.add(st_code)
                area_trimmed_cnt += 1
        else:
            ar_segs.append(seg)

    kept_segs = ar_segs + border_segs
    filtered_area_desc = "; ".join(kept_segs) if kept_segs else (raw_area or "Arkansas")
    trimmed_states = sorted((ugc_trimmed_states | area_trimmed_states) - {"AR"})
    trimmed_cnt = max(ugc_trimmed_cnt, area_trimmed_cnt)

    if trimmed_states:
        if len(trimmed_states) == 1:
            st_list = trimmed_states[0]
        elif len(trimmed_states) == 2:
            st_list = f"{trimmed_states[0]} & {trimmed_states[1]}"
        else:
            st_list = ", ".join(trimmed_states[:-1]) + f" & {trimmed_states[-1]}"
        disclaimer_graphic = (
            f"Coverage Note: Map & county list show Arkansas and directly bordering counties only. "
            f"This official NWS watch extends further into {st_list} - see weather.gov for full out-of-state boundaries."
        )
        disclaimer_caption = (
            f"Coverage Note: Our map and county list show Arkansas and directly bordering counties only. "
            f"This official NWS watch extends further into {st_list} — check weather.gov for full out-of-state boundaries."
        )
    else:
        disclaimer_graphic = (
            "Coverage Note: Map & county list focus on Arkansas and directly bordering counties only - "
            "see weather.gov for full official NWS watch boundaries."
        )
        disclaimer_caption = (
            "Coverage Note: Our map and county list focus on Arkansas and directly bordering counties only — "
            "check weather.gov for full official NWS watch boundaries."
        )

    filtered_alert = dict(alert)
    filtered_alert["ugc_codes"] = kept_ugcs
    filtered_alert["area_desc"] = filtered_area_desc
    return {
        "filtered_alert": filtered_alert,
        "filtered_area_desc": filtered_area_desc,
        "trimmed_states": trimmed_states,
        "trimmed_count": trimmed_cnt,
        "disclaimer_graphic": disclaimer_graphic,
        "disclaimer_caption": disclaimer_caption,
    }


def _extract_alert_county_features(
    alert: dict[str, Any],
    ar_and_border_only: bool = False,
) -> tuple[list[dict[str, Any]], int, int]:
    """Matches exact county polygons from ar_buffer_counties.geojson via NWS UGC FIPS codes (+ area_desc fallback)."""
    fips_targets: set[tuple[str, str]] = set()
    for code in alert.get("ugc_codes") or []:
        c = str(code or "").strip().upper()
        m = re.match(r"^([A-Z]{2})C(\d{3})$", c)
        if m:
            st_fips = _STATE_ABBR_TO_FIPS.get(m.group(1))
            if st_fips:
                fips_targets.add((st_fips, m.group(2)))

    name_targets: set[tuple[str, str]] = set()
    area_desc = str(alert.get("area_desc") or "")
    for seg in area_desc.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        # Remove parenthetical city list like "White County, AR (Beebe, Searcy)"
        seg_clean = re.sub(r"\([^)]*\)", "", seg).strip()
        parts = [p.strip() for p in seg_clean.split(",") if p.strip()]
        if len(parts) >= 2:
            st_code = parts[-1].upper()[:2]
            st_fips = _STATE_ABBR_TO_FIPS.get(st_code)
            if st_fips:
                cname = _norm_county_name(parts[0])
                if cname:
                    name_targets.add((st_fips, cname))
        elif len(parts) == 1 and not fips_targets:
            cname = _norm_county_name(parts[0])
            if cname:
                name_targets.add(("05", cname))

    geo = load_geojson("ar_buffer_counties.geojson")
    feats = geo.get("features") or []
    matched: list[dict[str, Any]] = []
    seen_geoids: set[str] = set()
    ar_cnt = 0
    border_cnt = 0
    for feat in feats:
        props = feat.get("properties") or {}
        st = str(props.get("STATE") or "").zfill(2)
        cty = str(props.get("COUNTY") or "").zfill(3)
        if ar_and_border_only and st != "05" and (st, cty) not in _BORDER_TOUCHING_FIPS:
            continue
        nm = _norm_county_name(str(props.get("NAME") or ""))
        geoid = f"{st}{cty}"
        hit = (st, cty) in fips_targets or (not fips_targets and (st, nm) in name_targets)
        if not hit and fips_targets and (st, nm) in name_targets:
            # Also match if area_desc names an Arkansas county whose UGC used zone format (e.g., ARZ...)
            hit = True
        if hit and geoid not in seen_geoids:
            seen_geoids.add(geoid)
            matched.append(feat)
            if st == "05":
                ar_cnt += 1
            else:
                border_cnt += 1
    return matched, ar_cnt, border_cnt


def render_alert_graphic(alert: dict[str, Any], out_path: Path) -> Path:
    event = str(alert.get("event") or "Severe Weather Alert")
    ev_lower = event.lower()
    is_tor_watch = "tornado watch" in ev_lower
    is_tor_warn = ("tornado" in ev_lower) and not is_tor_watch
    is_ffw = "flash flood" in ev_lower
    is_win = any(k in ev_lower for k in ("winter", "ice", "blizzard"))

    # Official NWS color coding: Tornado Watch = NWS Yellow; Tornado Warning = NWS Red
    if is_tor_watch:
        accent = (250, 204, 21)          # Official NWS Tornado Watch Yellow (#FACC15)
        badge_text_col = (15, 23, 42)    # High-contrast dark slate text on yellow badge
        canvas_bg = (20, 18, 10, 255)
        rp_fill = (30, 26, 14)
        sec_hdr_col = (254, 240, 138)
        action_bg = (64, 50, 14)
        action_hdr_col = (254, 249, 195)
    elif is_tor_warn:
        accent = (220, 38, 38)
        badge_text_col = (255, 255, 255)
        canvas_bg = (18, 10, 14, 255)
        rp_fill = (30, 16, 22)
        sec_hdr_col = (252, 165, 165)
        action_bg = (68, 18, 28)
        action_hdr_col = (254, 202, 202)
    elif is_ffw:
        accent = (16, 185, 129)
        badge_text_col = (255, 255, 255)
        canvas_bg = (10, 18, 16, 255)
        rp_fill = (14, 28, 24)
        sec_hdr_col = (110, 231, 183)
        action_bg = (12, 54, 42)
        action_hdr_col = (167, 243, 208)
    elif is_win:
        accent = (59, 130, 246)
        badge_text_col = (255, 255, 255)
        canvas_bg = (10, 16, 28, 255)
        rp_fill = (16, 24, 42)
        sec_hdr_col = (147, 197, 253)
        action_bg = (22, 42, 78)
        action_hdr_col = (191, 219, 254)
    else:
        accent = (234, 88, 12)
        badge_text_col = (255, 255, 255)
        canvas_bg = (18, 12, 10, 255)
        rp_fill = (32, 20, 14)
        sec_hdr_col = (253, 186, 116)
        action_bg = (74, 32, 14)
        action_hdr_col = (254, 215, 170)

    canvas = Image.new("RGBA", (1200, 750), canvas_bg)
    dmg_u = str(alert.get("damage_threat") or "").upper()
    if alert.get("is_emergency"):
        tag = "EMERGENCY WARNING"
    elif alert.get("is_pds"):
        tag = "DANGEROUS WARNING (PDS)" if "warning" in ev_lower else "DANGEROUS TORNADO WATCH (PDS)"
    elif is_tor_watch:
        tag = "OFFICIAL NWS TORNADO WATCH"
    elif dmg_u in ("DESTRUCTIVE", "CATASTROPHIC"):
        tag = f"{dmg_u} WARNING"
    elif dmg_u == "CONSIDERABLE":
        tag = "CONSIDERABLE WARNING"
    else:
        tag = "OFFICIAL NWS ALERT"
    draw_header_footer(
        canvas,
        badge_text=tag,
        badge_color=accent,
        title=event.upper(),
        subtitle=str(alert.get("headline") or alert.get("area_desc") or "Active Arkansas Alert"),
        footer_right="heelerwn.com",
        badge_text_color=badge_text_col,
    )

    map_box = (32, 128, 756, 694)
    d_bg = ImageDraw.Draw(canvas)
    d_bg.rounded_rectangle((30, 126, 758, 696), radius=18, fill=(14, 20, 29, 255), outline=accent, width=2)
    proj = draw_arkansas_base(canvas, map_box, round_bottom=True, radius=16, monochrome=is_tor_watch)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    watch_scope = _filter_watch_to_ar_and_border(alert) if is_tor_watch else None
    render_alert = watch_scope["filtered_alert"] if watch_scope is not None else alert

    geom = render_alert.get("geometry")
    has_geom = isinstance(geom, dict)
    county_feats, ar_cty_cnt, border_cty_cnt = _extract_alert_county_features(
        render_alert, ar_and_border_only=is_tor_watch
    )

    # Always highlight exact counties in NWS Yellow for Tornado Watches (and fallback for any county/zone alert without polygon geometry)
    if county_feats and (is_tor_watch or not has_geom):
        c_fill = (255, 225, 20, 192) if is_tor_watch else (accent[0], accent[1], accent[2], 155)
        c_outline = (255, 250, 170, 250) if is_tor_watch else (255, 255, 255, 235)
        for cfeat in county_feats:
            cgeom = cfeat.get("geometry")
            if not isinstance(cgeom, dict):
                continue
            for ring in iter_geojson_rings(cgeom):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    od.polygon(pts, fill=c_fill)
                    od.line(pts + [pts[0]], fill=c_outline, width=2)

    if has_geom and not is_tor_watch:
        for ring in iter_geojson_rings(geom):
            pts = [proj.pt(lon, lat) for lon, lat in ring]
            if len(pts) >= 3:
                od.polygon(pts, fill=(accent[0], accent[1], accent[2], 165), outline=(255, 255, 255, 255))
                od.line(pts + [pts[0]], fill=(255, 255, 255, 255), width=4)

    draw_arkansas_borders_top(overlay, proj)
    draw_website_city_pins(od, proj, map_box)
    if is_tor_watch and (ar_cty_cnt > 0 or border_cty_cnt > 0):
        b_word = "County" if border_cty_cnt == 1 else "Counties"
        if ar_cty_cnt > 0 and border_cty_cnt > 0:
            pill_lbl = f"NWS Tornado Watch · {ar_cty_cnt} AR + {border_cty_cnt} Border {b_word} (Yellow)"
        elif ar_cty_cnt > 0:
            pill_lbl = f"NWS Tornado Watch · {ar_cty_cnt} Arkansas {'County' if ar_cty_cnt == 1 else 'Counties'} (Yellow)"
        else:
            pill_lbl = f"NWS Tornado Watch · {border_cty_cnt} Border {b_word} (Yellow)"
        draw_map_status_pill(od, map_box, pill_lbl)
    draw_map_attribution(od, map_box)
    composite_clipped(canvas, overlay, map_box, radius=16, round_bottom=True)

    # Right panel
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((774, 128, 1168, 694), radius=18, fill=rp_fill, outline=accent, width=2)
    f_sec = load_font(14, bold=True)
    f_body = load_font(15 if is_tor_watch else 16, bold=True)
    f_small = load_font(15, bold=False)

    d.text((796, 148), "WATCH COUNTIES (AR & BORDER)" if is_tor_watch else "AFFECTED AREAS", fill=sec_hdr_col, font=f_sec)
    area_lines_max = 6 if is_tor_watch else 4
    area_line_h = 20 if is_tor_watch else 24
    y_txt = 174
    area_display = watch_scope["filtered_area_desc"] if watch_scope is not None else str(alert.get("area_desc") or "Arkansas")
    for line in wrap_text(d, area_display, f_body, 350, max_lines=area_lines_max):
        d.text((796, y_txt), line, fill=(248, 250, 252), font=f_body)
        y_txt += area_line_h

    y_txt = (y_txt + 10) if is_tor_watch else max(y_txt + 12, 268)
    details = []
    if is_tor_watch:
        details.append("Yellow shaded counties = NWS Watch area")
    if alert.get("is_pds"):
        details.append("PDS = Particularly Dangerous Situation")
    if alert.get("tornado_detection"):
        details.append(f"Tornado: {format_alert_detection(alert['tornado_detection'])}")
    if alert.get("damage_threat"):
        details.append(f"Damage Tier: {format_alert_threat(alert['damage_threat'])}")
    if alert.get("max_wind_gust"):
        details.append(f"Max Wind: {alert['max_wind_gust']}")
    if alert.get("max_hail_size"):
        details.append(f"Max Hail: {alert['max_hail_size']}")
    if alert.get("storm_motion"):
        details.append(f"Moving {alert['storm_motion']}")
    if alert.get("expires"):
        details.append(f"Until: {format_ct_timestamp(alert['expires'])}")

    detail_y_limit = 368 if is_tor_watch else 456
    detail_step = 22 if is_tor_watch else 24
    for item in details[:7]:
        if y_txt > detail_y_limit:
            break
        d.text((796, y_txt), fit_single_line(d, f"• {item}", f_small, 350), fill=(253, 224, 71), font=f_small)
        y_txt += detail_step

    disc_y1 = y_txt
    if is_tor_watch and watch_scope is not None:
        f_disc = load_font(13, bold=False)
        disc_lines = wrap_text(d, watch_scope["disclaimer_graphic"], f_disc, 334, max_lines=4)
        disc_h = 16 + len(disc_lines) * 17
        disc_y0 = max(y_txt + 10, 344)
        disc_y1 = disc_y0 + disc_h
        d.rounded_rectangle(
            (790, disc_y0, 1150, disc_y1),
            radius=10,
            fill=(42, 34, 16),
            outline=(180, 148, 42),
            width=1,
        )
        yd = disc_y0 + 8
        for dline in disc_lines:
            d.text((802, yd), dline, fill=(235, 224, 182), font=f_disc)
            yd += 17

    default_instr = (
        "A Tornado WATCH means conditions are favorable for tornadoes. Stay weather-aware, keep NOAA Weather Radio & phone alerts loud, and know your lowest-floor interior shelter."
        if is_tor_watch
        else "Move to an interior room on the lowest floor away from windows immediately. Monitor live radar on heelerwn.com."
    )
    instr = sanitize_public_weather_text(str(alert.get("instruction") or default_instr))
    box_y0 = max(disc_y1 + 14, 470) if is_tor_watch else max(y_txt + 14, 476)
    d.rounded_rectangle((790, box_y0, 1150, 676), radius=12, fill=action_bg, outline=accent, width=2)
    d.text((804, box_y0 + 12), "WHAT TO DO NOW", fill=action_hdr_col, font=f_sec)
    yi = box_y0 + 36
    max_instr_lines = max(3, (666 - yi) // 22)
    for line in wrap_text(d, instr.replace("\n", " "), f_small, 334, max_lines=min(7, max_instr_lines)):
        d.text((804, yi), line, fill=(248, 250, 252), font=f_small)
        yi += 22

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def _short_cpc_verdict(v: Any) -> str:
    if not isinstance(v, dict) or not v.get("category"):
        return "n/a"
    raw_cat = str(v["category"]).strip()
    short_map = {
        "Above Normal": "Above",
        "Below Normal": "Below",
        "Near Normal": "Near",
        "Equal Chances": "Equal",
    }
    cat = short_map.get(raw_cat, raw_cat)
    pct = int(v.get("probability_pct") or 0)
    return cat if (cat == "Equal" or pct == 0) else f"{cat} {pct}%"


def render_longrange_graphic(lr: dict[str, Any], out_path: Path) -> Path:
    snow = lr.get("snow_potential") or {}
    snow_pts = snow.get("points") or []
    has_snow = int(snow.get("max_dusting_prob_pct") or 0) >= 20
    accent = (37, 99, 235) if has_snow else (79, 70, 229)
    conf_label, conf_col = confidence_from_spread(lr.get("spread_level"), lr.get("avg_spread_deg_f"))
    mem_cnt = int(lr.get("ensemble_member_count") or 203)
    lr_family = "U.S., Euro, Canadian & U.K." if mem_cnt >= 100 else "Euro AIFS-ENS & NOAA AI-GEFS"

    canvas = Image.new("RGBA", (1200, 750), (10, 16, 30, 255))
    draw_header_footer(
        canvas,
        badge_text="DAYS 6-14 SNOW & PATTERN OUTLOOK" if has_snow else "DAYS 6-14 EXTENDED PATTERN",
        badge_color=accent,
        title=str(snow.get("headline") if has_snow else lr.get("pattern_headline") or "Arkansas Days 6-14 Pattern Outlook"),
        subtitle=f"{lr.get('window_label', 'Days 6-14')} · {mem_cnt} Global Forecast Runs ({lr_family}) · {conf_label}",
        footer_right="heelerwn.com/long-range",
    )

    card_box = (32, 128, 756, 694)
    map_box = (34, 130, 754, 622)
    legend_box = (34, 622, 754, 692)
    d_bg = ImageDraw.Draw(canvas)
    d_bg.rounded_rectangle(card_box, radius=18, fill=(11, 17, 29, 255), outline=(52, 68, 92, 255), width=2)

    proj = draw_arkansas_base(canvas, map_box, round_bottom=False, radius=16, monochrome=False)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))

    # Layer 1: Official NWS / NOAA CPC 8-14 Day Outlook transparent overlay
    cpc_layer = fetch_noaa_cpc_overlay(proj, map_box, layer_id=0)
    if cpc_layer is not None:
        cpc_img, cpc_xy = cpc_layer
        overlay.alpha_composite(cpc_img, dest=cpc_xy)

    # Layer 2: Heeler 203-run ensemble snow contour shading (if any >=10% snow odds)
    drew_snow_idw = False
    if snow_pts:
        snow_samples = [
            (float(p["lon"]), float(p["lat"]), float(p.get("prob_dusting_pct") or 0))
            for p in snow_pts
            if p.get("lon") is not None and p.get("lat") is not None
        ]
        drew_snow_idw = draw_ensemble_idw_layer(
            overlay,
            proj,
            map_box,
            snow_samples,
            min_threshold=10.0,
            color_low=(96, 165, 250),
            color_high=(191, 219, 254),
        )

    # Layer 3: Crisp Arkansas county lines + bright white state outline ABOVE CPC/snow shading!
    draw_arkansas_borders_top(overlay, proj)

    # Layer 4: Clean website-style city pins + compact snow badges only when active (zero giant boxes!)
    od = ImageDraw.Draw(overlay)
    show_snow_tags = bool(snow_pts and (has_snow or int(snow.get("max_dusting_prob_pct") or 0) >= 10))
    by_name = {pt.get("name"): pt for pt in snow_pts}
    f_city = load_font(13, bold=True)
    f_snow_tag = load_font(11, bold=True)
    for name, lat, lon in AR_MAP_CITIES:
        px, py = proj.pt(lon, lat)
        od.ellipse((px - 4.2, py - 4.2, px + 4.2, py + 4.2), fill=(15, 23, 42, 240), outline=(255, 255, 255, 248), width=2)
        bb = od.textbbox((0, 0), name, font=f_city)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        tx = px + 8
        ty = py - th / 2 - 2
        od.text((tx, ty), name, fill=(248, 250, 252, 252), font=f_city, stroke_width=3, stroke_fill=(9, 13, 22, 238))
        if show_snow_tags and name in by_name:
            pt = by_name[name]
            dust = int(pt.get("prob_dusting_pct") or 0)
            one_in = int(pt.get("prob_1in_pct") or 0)
            if dust >= 10:
                stag = f"{dust}% ({one_in}% 1\")" if one_in >= 5 else f"{dust}%"
                sb = od.textbbox((0, 0), stag, font=f_snow_tag)
                sw = (sb[2] - sb[0]) + 10
                sx0 = int(tx)
                sy0 = int(ty + th + 3)
                od.rounded_rectangle((sx0, sy0, sx0 + sw, sy0 + 17), radius=4, fill=(15, 23, 42, 232), outline=(96, 165, 250, 225), width=1)
                od.text((sx0 + 5, sy0 + 2), stag, fill=(191, 219, 254, 255), font=f_snow_tag)

    draw_map_attribution(od, map_box)
    composite_clipped(canvas, overlay, map_box, radius=16, round_bottom=False)
    draw_longrange_docked_legend(canvas, legend_box, mem_cnt, drew_snow_idw)

    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle(card_box, radius=18, outline=(56, 74, 100, 255), width=2)

    # Right panel — CPC-matched 6-10d & 8-14d Heeler vs. Official NOAA comparison
    d.rounded_rectangle((774, 128, 1168, 694), radius=18, fill=(16, 25, 44), outline=(59, 130, 246), width=2)
    f_sec = load_font(13, bold=True)
    f_row_lbl = load_font(13, bold=True)
    f_row_val = load_font(14, bold=False)
    f_small = load_font(14, bold=False)

    d.text((796, 146), "HEELER VS. NOAA", fill=(96, 165, 250), font=f_sec)
    f_conf = load_font(11, bold=True)
    cb = d.textbbox((0, 0), conf_label, font=f_conf)
    cw = (cb[2] - cb[0]) + 14
    d.rounded_rectangle((1146 - cw, 142, 1146, 164), radius=8, fill=(30, 41, 59), outline=conf_col, width=1)
    d.text((1146 - cw + 7, 147), conf_label, fill=conf_col, font=f_conf)

    # Card 1: Days 6-10
    h6t = _short_cpc_verdict(lr.get("heeler_6_10_temp"))
    c6t = _short_cpc_verdict(lr.get("cpc_6_10_temp"))
    h6p = _short_cpc_verdict(lr.get("heeler_6_10_precip"))
    c6p = _short_cpc_verdict(lr.get("cpc_6_10_precip"))
    v6_lbl = str((lr.get("heeler_6_10_temp") or {}).get("valid_label") or "Days 6-10")
    d.rounded_rectangle((796, 174, 1146, 242), radius=8, fill=(22, 34, 58), outline=(71, 85, 105), width=1)
    d.text((808, 181), clean_glyphs(f"6-10 DAY OUTLOOK ({v6_lbl})"), fill=(147, 197, 253), font=f_row_lbl)
    d.text((808, 200), fit_single_line(d, f"Temp:   Heeler {h6t}  ·  NOAA {c6t}", f_row_val, 326), fill=(248, 250, 252), font=f_row_val)
    d.text((808, 219), fit_single_line(d, f"Precip: Heeler {h6p}  ·  NOAA {c6p}", f_row_val, 326), fill=(186, 230, 253), font=f_row_val)

    # Card 2: Days 8-14
    h8t = _short_cpc_verdict(lr.get("heeler_8_14_temp"))
    c8t = _short_cpc_verdict(lr.get("cpc_8_14_temp"))
    h8p = _short_cpc_verdict(lr.get("heeler_8_14_precip"))
    c8p = _short_cpc_verdict(lr.get("cpc_8_14_precip"))
    v8_lbl = str((lr.get("heeler_8_14_temp") or {}).get("valid_label") or "Days 8-14")
    d.rounded_rectangle((796, 250, 1146, 318), radius=8, fill=(22, 34, 58), outline=(71, 85, 105), width=1)
    d.text((808, 257), clean_glyphs(f"8-14 DAY OUTLOOK ({v8_lbl})"), fill=(165, 180, 252), font=f_row_lbl)
    d.text((808, 276), fit_single_line(d, f"Temp:   Heeler {h8t}  ·  NOAA {c8t}", f_row_val, 326), fill=(248, 250, 252), font=f_row_val)
    d.text((808, 295), fit_single_line(d, f"Precip: Heeler {h8p}  ·  NOAA {c8p}", f_row_val, 326), fill=(186, 230, 253), font=f_row_val)

    next_y = 328
    if has_snow:
        peak_day_txt = snow.get("peak_day_label") or "Window"
        max_p90 = max((float(p.get("p90_in") or 0.0) for p in snow_pts), default=0.0)
        d.rounded_rectangle((796, next_y, 1146, next_y + 52), radius=8, fill=(23, 37, 84), outline=(96, 165, 250), width=1)
        d.text(
            (808, next_y + 8),
            fit_single_line(d, f"Snow Odds: {snow.get('max_dusting_prob_pct', 0)}% Dusting · {snow.get('max_1in_prob_pct', 0)}% >=1\"", load_font(14, bold=True), 326),
            fill=(191, 219, 254),
            font=load_font(14, bold=True),
        )
        d.text(
            (808, next_y + 29),
            fit_single_line(d, f"High-End (1-in-10): {max_p90:.1f}\" · Peak {peak_day_txt}", load_font(13, bold=False), 326),
            fill=(253, 224, 71),
            font=load_font(13, bold=False),
        )
        next_y += 62

    split = lr.get("regional_split") or {}
    d.line((796, next_y, 1146, next_y), fill=(40, 58, 92), width=1)
    d.text((796, next_y + 10), "NORTH VS. SOUTH ARKANSAS", fill=(96, 165, 250), font=f_sec)
    y_txt = next_y + 32
    max_y = 632
    for key in ("ozarks_note", "central_note", "south_delta_note"):
        note = split.get(key)
        if not note:
            continue
        remaining_lines = max(0, (max_y - y_txt) // 20)
        if remaining_lines <= 0:
            break
        for line in wrap_text(d, f"• {note}", f_small, 350, max_lines=min(3, remaining_lines)):
            d.text((796, y_txt), line, fill=(226, 232, 240), font=f_small)
            y_txt += 20
        y_txt += 6

    d.rounded_rectangle((796, 642, 1146, 678), radius=10, fill=(120, 53, 15))
    f_lr_foot = load_font(13, bold=True)
    lr_foot_txt = "% = Odds vs. Typical Weather (Not Rain Chance)"
    fb = d.textbbox((0, 0), lr_foot_txt, font=f_lr_foot)
    d.text((796 + (350 - (fb[2] - fb[0])) / 2, 652), lr_foot_txt, fill=(254, 243, 199), font=f_lr_foot)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


_WINTER_SNOW_BANDS: list[tuple[float, str, tuple[int, int, int, int]]] = [
    (0.10, '0.1-0.5"', (186, 230, 253, 155)),
    (0.50, '0.5-1"', (125, 211, 252, 172)),
    (1.00, '1-2"', (56, 189, 248, 188)),
    (2.00, '2-4"', (59, 130, 246, 198)),
    (4.00, '4-6"', (99, 102, 241, 208)),
    (6.00, '6-8"', (139, 92, 246, 216)),
    (8.00, '8-12"', (192, 38, 211, 224)),
    (12.0, '12"+', (236, 72, 153, 232)),
]

_WINTER_ICE_BANDS: list[tuple[float, str, tuple[int, int, int, int]]] = [
    (0.01, '0.01-0.05"', (125, 211, 252, 160)),
    (0.05, '0.05-0.10"', (250, 204, 21, 188)),
    (0.10, '0.10-0.25"', (251, 146, 60, 206)),
    (0.25, '0.25-0.50"', (239, 68, 68, 220)),
    (0.50, '0.50"+', (217, 70, 239, 234)),
]

_WSSI_RANK_MAP = {
    "none": 0,
    "winter weather area": 1,
    "limited": 1,
    "minor": 2,
    "moderate": 3,
    "major": 4,
    "extreme": 5,
}

_WSSI_STYLE: dict[str, tuple[str, tuple[int, int, int]]] = {
    "extreme": ("Level 4/4 — Extreme", (168, 85, 247)),
    "major": ("Level 3/4 — Major", (239, 68, 68)),
    "moderate": ("Level 2/4 — Moderate", (249, 115, 22)),
    "minor": ("Level 1/4 — Minor", (250, 204, 21)),
    "winter weather area": ("Level 0/4 — Winter Area", (56, 189, 248)),
}


def _fmt_in_range(lo: float, hi: float, is_ice: bool = False) -> str:
    if hi < (0.01 if is_ice else 0.1):
        return "None"
    if is_ice:
        if lo < 0.01 or abs(hi - lo) < 0.02:
            return f'{hi:.2f}"'
        return f'{lo:.2f}-{hi:.2f}"'
    if hi < 0.5:
        return f'{hi:.1f}"'
    if lo < 0.1 or abs(hi - lo) < 0.25:
        return f'{hi:.1f}"'
    return f'{lo:.1f}-{hi:.1f}"'


def draw_winter_accum_surface(
    overlay: Image.Image,
    proj: MapProjector,
    map_box: tuple[int, int, int, int],
    samples: list[tuple[float, float, float]],
    bands: list[tuple[float, str, tuple[int, int, int, int]]],
) -> bool:
    """Render smooth Modified Shepard KNN (K=7) stepped accumulation contours matching heelerwn.com/precip."""
    valid = [(lon, lat, float(v or 0.0)) for lon, lat, v in samples if lon is not None and lat is not None]
    if not valid or max(v for _, _, v in valid) < bands[0][0]:
        return False

    x0, y0, x1, y1 = map_box
    W = max(1, int(x1 - x0))
    H = max(1, int(y1 - y0))
    step = 3
    gw = max(2, W // step)
    gh = max(2, H // step)

    px_pts = np.array([proj.pt(lon, lat) for lon, lat, _ in valid], dtype=np.float32)
    vals = np.array([v for _, _, v in valid], dtype=np.float32)
    xs = np.linspace(x0 + 0.5, x1 - 0.5, gw, dtype=np.float32)
    ys = np.linspace(y0 + 0.5, y1 - 0.5, gh, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    dx = gx[:, :, None] - px_pts[None, None, :, 0]
    dy = gy[:, :, None] - px_pts[None, None, :, 1]
    d2_raw = dx * dx + dy * dy
    n_pts = px_pts.shape[0]
    k_nn = 7
    if n_pts > k_nn:
        part_idx = np.argpartition(d2_raw, k_nn, axis=2)[:, :, : k_nn + 1]
        part_d2 = np.take_along_axis(d2_raw, part_idx, axis=2)
        order = np.argsort(part_d2, axis=2)
        top_idx = np.take_along_axis(part_idx, order, axis=2)
        top_d2 = np.take_along_axis(part_d2, order, axis=2)
        r_cut = np.sqrt(np.maximum(top_d2[:, :, k_nn : k_nn + 1], 1e-6))
        knn_d2 = top_d2[:, :, :k_nn]
        knn_vals = vals[top_idx[:, :, :k_nn]]
        t_tap = np.maximum(0.0, 1.0 - np.sqrt(knn_d2) / r_cut)
        w = (t_tap * t_tap) / ((knn_d2 + 160.0) ** 1.45)
        w_sum = np.sum(w, axis=2)
        grid_lo = np.where(
            w_sum > 1e-12,
            np.sum(w * knn_vals, axis=2) / np.maximum(w_sum, 1e-12),
            knn_vals[:, :, 0],
        ).astype(np.float32)
    else:
        w = 1.0 / ((d2_raw + 160.0) ** 1.45)
        grid_lo = (np.sum(w * vals[None, None, :], axis=2) / np.sum(w, axis=2)).astype(np.float32)

    if float(np.max(grid_lo)) < bands[0][0]:
        return False

    grid = np.array(
        Image.fromarray(grid_lo, mode="F").resize((W, H), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    for b_min, _lbl, b_rgba in bands:
        m = grid >= b_min
        if np.any(m):
            rgba[m] = b_rgba

    surf = Image.fromarray(rgba, mode="RGBA")
    overlay.alpha_composite(surf, dest=(x0, y0))
    return True


def draw_wssi_overlay(
    overlay: Image.Image,
    proj: MapProjector,
    map_box: tuple[int, int, int, int],
    wssi_geo: dict[str, Any] | None,
    out_wssi_pills: list[dict[str, Any]] | None = None,
) -> bool:
    """Draw Official NOAA WPC WSSI polygons with inward-only semi-transparent ribbon + dashed border
    and optionally collect candidate boundary points for color-matched floating `NOAA WSSI: <Level>` pills."""
    if not isinstance(wssi_geo, dict):
        return False
    feats = wssi_geo.get("features") or []
    if not feats:
        return False

    x0, y0, x1, y1 = map_box
    W = max(1, int(x1 - x0))
    H = max(1, int(y1 - y0))
    ss = 2
    stroke_hi = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stroke_hi)
    drew = False

    def _feat_rank(f: dict[str, Any]) -> int:
        imp = str((f.get("properties") or {}).get("impact") or "").strip().lower()
        return _WSSI_RANK_MAP.get(imp, 0)

    seen_levels: dict[str, dict[str, Any]] = {}
    for feat in sorted(feats, key=_feat_rank):
        imp = str((feat.get("properties") or {}).get("impact") or "").strip().lower()
        rank_v = _WSSI_RANK_MAP.get(imp, 0)
        if rank_v < 2:
            continue
        _lbl, rgb = _WSSI_STYLE.get(imp, ("Minor", (250, 204, 21)))
        short_lvl = imp.title()
        rings = iter_geojson_rings(feat.get("geometry") or {})
        if not rings:
            continue
        mask_full = Image.new("L", (W, H), 0)
        md = ImageDraw.Draw(mask_full)
        drew_ring = False
        cand_pts: list[tuple[float, float]] = []
        for ring in rings:
            pts_abs = [proj.pt(lon, lat) for lon, lat in ring]
            pts_local = [(px - x0, py - y0) for px, py in pts_abs]
            if len(pts_local) >= 3:
                md.polygon(pts_local, fill=255)
                drew_ring = True
                # Sample points evenly along perimeter edges so the pill sits cleanly on the dashed boundary
                closed = pts_abs + [pts_abs[0]]
                for (ax, ay), (bx, by) in zip(closed[:-1], closed[1:]):
                    seg_len = math.hypot(bx - ax, by - ay)
                    n_sub = max(1, int(seg_len // 28))
                    for k in range(n_sub):
                        t = k / n_sub
                        cx, cy = ax + (bx - ax) * t, ay + (by - ay) * t
                        if (x0 + 78) <= cx <= (x1 - 78) and (y0 + 28) <= cy <= (y1 - 54):
                            cand_pts.append((cx, cy))
        if not drew_ring:
            continue
        drew = True
        _draw_inward_ribbon(overlay, x0, y0, W, H, mask_full, rgb, outer_px=13.0, outer_alpha=0.22, inner_px=4.8, inner_alpha=0.52)
        for ring in rings:
            pts_hi = [((px - x0) * ss, (py - y0) * ss) for px, py in (proj.pt(lon, lat) for lon, lat in ring)]
            if len(pts_hi) >= 3:
                draw_styled_polyline(
                    sd,
                    pts_hi + [pts_hi[0]],
                    (*rgb, 248),
                    width=int(round(2.4 * ss)),
                    pattern=[10.0 * ss, 6.0 * ss],
                    halo_color=(10, 14, 24, 230),
                    halo_extra=int(round(2.2 * ss)),
                    continuous_casing=True,
                )
        if cand_pts:
            entry = seen_levels.setdefault(
                imp,
                {"tag": f"NOAA WSSI: {short_lvl}", "rgb": rgb, "rank": rank_v, "pts": []},
            )
            entry["pts"].extend(cand_pts)

    if drew:
        stroke_sm = stroke_hi.resize((W, H), Image.Resampling.LANCZOS)
        overlay.alpha_composite(stroke_sm, dest=(x0, y0))
        if out_wssi_pills is not None:
            for item in sorted(seen_levels.values(), key=lambda x: int(x["rank"]), reverse=True):
                out_wssi_pills.append(item)
    return drew


def draw_wssi_map_pills(
    od: ImageDraw.ImageDraw,
    map_box: tuple[int, int, int, int],
    wssi_pills: list[dict[str, Any]],
    occupied: list[tuple[float, float, float, float]],
) -> None:
    """Place collision-free color-matched `• NOAA WSSI: <Level>` pills right along active WSSI dashed lines."""
    if not wssi_pills:
        return
    x0, y0, x1, y1 = map_box
    f_pill = load_font(11, bold=True)
    placed_boxes = list(occupied)

    def _box_clearance(bx0: float, by0: float, bx1: float, by1: float) -> float:
        best_min = 1e9
        for ox0, oy0, ox1, oy1 in placed_boxes:
            dx = max(0.0, ox0 - bx1, bx0 - ox1)
            dy = max(0.0, oy0 - by1, by0 - oy1)
            d = math.hypot(dx, dy)
            if d == 0.0:
                return -1000.0
            if d < best_min:
                best_min = d
        return best_min

    for item in wssi_pills[:3]:
        tag = str(item["tag"])
        rgb = item["rgb"]
        pts = item["pts"]
        if not pts:
            continue
        tb = od.textbbox((0, 0), tag, font=f_pill)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        pw = tw + 24
        ph = max(20, th + 9)

        best_pt = None
        best_score = -1e9
        for cx, cy in pts:
            bx0 = max(x0 + 10, min(x1 - pw - 10, cx - pw / 2))
            by0 = max(y0 + 10, min(y1 - ph - 38, cy - ph / 2))
            bx1, by1 = bx0 + pw, by0 + ph
            clr = _box_clearance(bx0 - 4, by0 - 4, bx1 + 4, by1 + 4)
            # Slightly prefer clean interior placement away from top/left/right map border edges
            edge_bonus = min(bx0 - x0, x1 - bx1, by0 - y0, (y1 - 38) - by1) * 0.15
            score = clr + edge_bonus
            if score > best_score:
                best_score = score
                best_pt = (bx0, by0, bx1, by1)

        if best_pt is None:
            continue
        bx0, by0, bx1, by1 = best_pt
        od.rounded_rectangle((bx0, by0, bx1, by1), radius=6, fill=(10, 15, 28, 240), outline=(*rgb, 250), width=2)
        dot_y = (by0 + by1) / 2
        od.ellipse((bx0 + 7, dot_y - 3.5, bx0 + 14, dot_y + 3.5), fill=(*rgb, 255))
        od.text((bx0 + 18, by0 + (ph - th) / 2 - 1), tag, fill=(248, 250, 252, 255), font=f_pill)
        placed_boxes.append((bx0, by0, bx1, by1))


def draw_winter_docked_legend(
    canvas: Image.Image,
    legend_box: tuple[int, int, int, int],
    is_ice_map: bool,
    drew_wssi: bool,
) -> None:
    d = ImageDraw.Draw(canvas)
    lx0, ly0, lx1, ly1 = legend_box
    d.rounded_rectangle((lx0, ly0, lx1, ly1), radius=16, fill=(15, 22, 36, 255))
    d.rectangle((lx0, ly0, lx1, ly0 + 18), fill=(15, 22, 36, 255))
    d.line((lx0 + 1, ly0, lx1 - 1, ly0), fill=(52, 68, 92, 255), width=1)

    f_lbl = load_font(12, bold=True)
    f_item = load_font(11, bold=True)
    f_note = load_font(11, bold=False)

    bands = _WINTER_ICE_BANDS if is_ice_map else _WINTER_SNOW_BANDS
    title_txt = "Freezing Rain / Ice (Most Likely):" if is_ice_map else "Snowfall (Most Likely):"
    d.text((lx0 + 14, ly0 + 10), title_txt, fill=(244, 114, 182) if is_ice_map else (125, 211, 252), font=f_lbl)
    cx = lx0 + 14 + (d.textbbox((0, 0), title_txt, font=f_lbl)[2]) + 10
    for _min_v, lbl, rgba in bands:
        sw_col = (rgba[0], rgba[1], rgba[2])
        d.rounded_rectangle((cx, ly0 + 11, cx + 11, ly0 + 22), radius=3, fill=sw_col, outline=(226, 232, 240), width=1)
        cx += 15
        d.text((cx, ly0 + 10), lbl, fill=(226, 232, 240), font=f_item)
        cx += (d.textbbox((0, 0), lbl, font=f_item)[2]) + 9
        if cx > lx1 - 50:
            break

    row2_y = ly0 + 38
    if drew_wssi:
        w_hdr = "NOAA WSSI (Dashed):"
        d.text((lx0 + 14, row2_y), w_hdr, fill=(203, 213, 225), font=f_lbl)
        wx = lx0 + 14 + d.textbbox((0, 0), w_hdr, font=f_lbl)[2] + 9
        wssi_legend_items = [
            ("Minor", (250, 204, 21)),
            ("Mod", (249, 115, 22)),
            ("Major", (239, 68, 68)),
            ("Extreme", (168, 85, 247)),
        ]
        for w_lbl, w_rgb in wssi_legend_items:
            ly_mid = row2_y + 7
            d.line((wx, ly_mid, wx + 6, ly_mid), fill=w_rgb, width=3)
            d.line((wx + 9, ly_mid, wx + 15, ly_mid), fill=w_rgb, width=3)
            wx += 19
            d.text((wx, row2_y), w_lbl, fill=(226, 232, 240), font=f_item)
            wx += d.textbbox((0, 0), w_lbl, font=f_item)[2] + 10
        rem = (lx1 - 14) - wx
        if rem > 110:
            d.text((wx, row2_y + 1), fit_single_line(d, "·  Heeler 10-Model + 20-Yr Ice AI", f_note, rem), fill=(148, 163, 184), font=f_note)
    else:
        foot_txt = "Shading = Heeler 10-Model + 20-Yr Arkansas Winter Ice AI  ·  Ice >=0.25\" = Power Outage Risk"
        d.text((lx0 + 14, row2_y), fit_single_line(d, foot_txt, f_note, (lx1 - lx0) - 28), fill=(148, 163, 184), font=f_note)


def render_winter_graphic(winter: dict[str, Any], out_path: Path) -> Path:
    """Render website-matched 1200×750 Arkansas Winter Weather (Snow & Ice) Broadcast Map."""
    tf = str(winter.get("timeframe") or "3d")
    tf_short = "24-HR" if tf == "1d" else ("72-HR" if tf == "3d" else "7-DAY")
    tf_title = "24-Hour" if tf == "1d" else ("72-Hour" if tf == "3d" else "7-Day")
    ar_snow_lo = float(winter.get("ar_snow_likely_min") or 0.0)
    ar_snow_hi = float(winter.get("ar_snow_likely_max") or 0.0)
    ar_snow_wc = float(winter.get("ar_snow_worst_max") or 0.0)
    ar_ice_lo = float(winter.get("ar_ice_likely_min") or 0.0)
    ar_ice_hi = float(winter.get("ar_ice_likely_max") or 0.0)
    ar_ice_wc = float(winter.get("ar_ice_worst_max") or 0.0)
    wssi_impact = str(winter.get("wssi_max_impact") or "NONE")
    wssi_rank = int(winter.get("wssi_rank") or 0)
    is_ice_map = bool(winter.get("is_ice_map"))
    ice_danger = ar_ice_hi >= 0.25 or ar_ice_wc >= 0.35

    if ice_danger:
        accent = (239, 68, 68)
        badge_txt = "ICE & FREEZING RAIN OUTLOOK"
        canvas_bg = (20, 12, 22, 255)
        rp_fill = (28, 18, 32)
        sec_col = (249, 168, 212)
        title_txt = f"Arkansas {tf_title} Ice & Winter Storm Forecast"
    elif is_ice_map:
        accent = (217, 70, 239)
        badge_txt = "FREEZING RAIN & ICE OUTLOOK"
        canvas_bg = (18, 12, 26, 255)
        rp_fill = (26, 18, 38)
        sec_col = (240, 171, 252)
        title_txt = f"Arkansas {tf_title} Freezing Rain & Winter Outlook"
    elif ar_ice_hi >= 0.05 and ar_snow_hi >= 1.0:
        accent = (99, 102, 241)
        badge_txt = "WINTER STORM OUTLOOK · SNOW & ICE"
        canvas_bg = (12, 16, 30, 255)
        rp_fill = (18, 24, 44)
        sec_col = (165, 180, 252)
        title_txt = f"Arkansas {tf_title} Snow & Ice Forecast"
    else:
        accent = (2, 132, 199)
        badge_txt = "ARKANSAS WINTER WEATHER OUTLOOK"
        canvas_bg = (10, 17, 30, 255)
        rp_fill = (15, 25, 44)
        sec_col = (125, 211, 252)
        title_txt = f"Arkansas {tf_title} Winter Weather Forecast"

    canvas = Image.new("RGBA", (1200, 750), canvas_bg)
    wssi_lbl_sub = _WSSI_STYLE.get(wssi_impact.lower(), ("None", (148, 163, 184)))[0] if wssi_rank >= 2 else "None Active"
    draw_header_footer(
        canvas,
        badge_text=badge_txt,
        badge_color=accent,
        title=title_txt,
        subtitle=f"{tf_title} Window · 10-Model + 20-Yr Winter Ice AI · Official NOAA WSSI: {wssi_lbl_sub}",
        footer_right="heelerwn.com/precip",
    )

    card_box = (32, 128, 756, 694)
    map_box = (34, 130, 754, 622)
    legend_box = (34, 622, 754, 692)
    d_bg = ImageDraw.Draw(canvas)
    d_bg.rounded_rectangle(card_box, radius=18, fill=(11, 17, 29, 255), outline=(52, 68, 92, 255), width=2)

    proj = draw_arkansas_base(canvas, map_box, round_bottom=False, radius=16, monochrome=True)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))

    # Layer 1: Smooth website-matched Snow or Ice accumulation contours (Most Likely Max)
    primary_pts = (winter.get("ice_data") if is_ice_map else winter.get("snow_data")) or {}
    samples = [
        (float(p["lon"]), float(p["lat"]), float(p.get("most_likely_max_in") or 0.0))
        for p in (primary_pts.get("points") or [])
        if p.get("lon") is not None and p.get("lat") is not None
    ]
    bands = _WINTER_ICE_BANDS if is_ice_map else _WINTER_SNOW_BANDS
    draw_winter_accum_surface(overlay, proj, map_box, samples, bands)

    # Layer 1b: Mixed-Storm Ice Glaze Hatching Overlay when primary map is Snow (`not is_ice_map`)
    # so Central/South Arkansas freezing rain (>= 0.05") is NEVER hidden on Ozark snow-dominant maps!
    if not is_ice_map and ar_ice_hi >= 0.04:
        ice_pts_raw = (winter.get("ice_data") or {}).get("points") or []
        ice_samples = [
            (float(p["lon"]), float(p["lat"]), float(p.get("most_likely_max_in") or 0.0))
            for p in ice_pts_raw
            if p.get("lon") is not None and p.get("lat") is not None
        ]
        valid_ice = [(lon, lat, v) for lon, lat, v in ice_samples if v >= 0.0]
        if len(valid_ice) >= 4:
            ix0, iy0, ix1, iy1 = map_box
            iW, iH = max(1, int(ix1 - ix0)), max(1, int(iy1 - iy0))
            igw, igh = max(2, iW // 3), max(2, iH // 3)
            ipx = np.array([proj.pt(lon, lat) for lon, lat, _ in valid_ice], dtype=np.float32)
            ivals = np.array([v for _, _, v in valid_ice], dtype=np.float32)
            ixs = np.linspace(ix0 + 0.5, ix1 - 0.5, igw, dtype=np.float32)
            iys = np.linspace(iy0 + 0.5, iy1 - 0.5, igh, dtype=np.float32)
            igx, igy = np.meshgrid(ixs, iys)
            idx2 = (igx[:, :, None] - ipx[None, None, :, 0]) ** 2 + (igy[:, :, None] - ipx[None, None, :, 1]) ** 2
            in_pts = ipx.shape[0]
            ik_nn = 7
            if in_pts > ik_nn:
                # C1 compact-support Modified Shepard on K=7 nearest hubs so dry border cities never get circular cutout holes
                ipart_idx = np.argpartition(idx2, ik_nn, axis=2)[:, :, : ik_nn + 1]
                ipart_d2 = np.take_along_axis(idx2, ipart_idx, axis=2)
                iorder = np.argsort(ipart_d2, axis=2)
                itop_idx = np.take_along_axis(ipart_idx, iorder, axis=2)
                itop_d2 = np.take_along_axis(ipart_d2, iorder, axis=2)
                ir_cut = np.sqrt(np.maximum(itop_d2[:, :, ik_nn : ik_nn + 1], 1e-6))
                iknn_d2 = itop_d2[:, :, :ik_nn]
                iknn_vals = ivals[itop_idx[:, :, :ik_nn]]
                it_tap = np.maximum(0.0, 1.0 - np.sqrt(iknn_d2) / ir_cut)
                iw = (it_tap * it_tap) / ((iknn_d2 + 160.0) ** 1.45)
                iw_sum = np.sum(iw, axis=2)
                igrid_lo = np.where(
                    iw_sum > 1e-12,
                    np.sum(iw * iknn_vals, axis=2) / np.maximum(iw_sum, 1e-12),
                    iknn_vals[:, :, 0],
                ).astype(np.float32)
            else:
                iw = 1.0 / ((idx2 + 160.0) ** 1.45)
                igrid_lo = (np.sum(iw * ivals[None, None, :], axis=2) / np.sum(iw, axis=2)).astype(np.float32)
            if float(np.max(igrid_lo)) >= 0.04:
                igrid = np.array(
                    Image.fromarray(igrid_lo, mode="F").resize((iW, iH), Image.Resampling.BICUBIC),
                    dtype=np.float32,
                )
                yy, xx = np.indices((iH, iW))
                diag_stripe = ((xx + yy) % 14) < 3
                irgba = np.zeros((iH, iW, 4), dtype=np.uint8)
                glaze_m = igrid >= 0.05
                heavy_m = igrid >= 0.20
                irgba[glaze_m] = (232, 121, 249, 44)
                irgba[glaze_m & diag_stripe] = (240, 171, 252, 175)
                irgba[heavy_m & diag_stripe] = (244, 63, 94, 215)
                overlay.alpha_composite(Image.fromarray(irgba, mode="RGBA"), dest=(ix0, iy0))

    # Layer 2: Official NOAA WPC WSSI overlay when Minor+ impacts exist
    wssi_pills: list[dict[str, Any]] = []
    drew_wssi = draw_wssi_overlay(overlay, proj, map_box, (winter.get("wssi_data") or {}).get("geojson"), out_wssi_pills=wssi_pills)

    # Layer 3: Crisp Arkansas county lines + bright white state outline ABOVE shading
    draw_arkansas_borders_top(overlay, proj)

    # Layer 4: Clean website-style city pins + compact accumulation tags where non-zero
    od = ImageDraw.Draw(overlay)
    snow_by_name = {str(p.get("name") or ""): p for p in ((winter.get("snow_data") or {}).get("points") or [])}
    ice_by_name = {str(p.get("name") or ""): p for p in ((winter.get("ice_data") or {}).get("points") or [])}
    f_city = load_font(13, bold=True)
    f_tag = load_font(11, bold=True)
    occupied_boxes: list[tuple[float, float, float, float]] = []
    for name, lat, lon in AR_MAP_CITIES:
        px, py = proj.pt(lon, lat)
        od.ellipse((px - 4.2, py - 4.2, px + 4.2, py + 4.2), fill=(15, 23, 42, 240), outline=(255, 255, 255, 248), width=2)
        bb = od.textbbox((0, 0), name, font=f_city)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        tx = px + 8
        ty = py - th / 2 - 2
        od.text((tx, ty), name, fill=(248, 250, 252, 252), font=f_city, stroke_width=3, stroke_fill=(9, 13, 22, 238))
        occupied_boxes.append((px - 6, ty - 2, tx + tw + 4, ty + th + 4))

        sp = snow_by_name.get(name) or {}
        ip = ice_by_name.get(name) or {}
        s_lo, s_hi = float(sp.get("most_likely_min_in") or 0.0), float(sp.get("most_likely_max_in") or 0.0)
        i_lo, i_hi = float(ip.get("most_likely_min_in") or 0.0), float(ip.get("most_likely_max_in") or 0.0)
        tag = ""
        tag_col = (186, 230, 253)
        tag_out = (56, 189, 248, 225)
        if is_ice_map and i_hi >= 0.02:
            tag = f"{_fmt_in_range(i_lo, i_hi, True)} ice"
            tag_col = (254, 202, 202) if i_hi >= 0.25 else (253, 224, 71)
            tag_out = (239, 68, 68, 235) if i_hi >= 0.25 else (250, 204, 21, 225)
        elif s_hi >= 0.2:
            tag = f"{_fmt_in_range(s_lo, s_hi, False)} snow"
        elif i_hi >= 0.02:
            tag = f"{_fmt_in_range(i_lo, i_hi, True)} ice"
            tag_col = (253, 224, 71)
            tag_out = (250, 204, 21, 225)
        if tag:
            sb = od.textbbox((0, 0), tag, font=f_tag)
            sw = (sb[2] - sb[0]) + 10
            sx0 = int(tx)
            sy0 = int(ty + th + 3)
            od.rounded_rectangle((sx0, sy0, sx0 + sw, sy0 + 17), radius=4, fill=(15, 23, 42, 234), outline=tag_out, width=1)
            od.text((sx0 + 5, sy0 + 2), tag, fill=(*tag_col, 255), font=f_tag)
            occupied_boxes.append((sx0 - 2, sy0 - 2, sx0 + sw + 2, sy0 + 19))

    # Layer 5: Collision-free floating color-matched `• NOAA WSSI: <Level>` pills on active WSSI borders
    if drew_wssi and wssi_pills:
        draw_wssi_map_pills(od, map_box, wssi_pills, occupied_boxes)

    # Bottom-left AR peak status pill
    if ar_snow_hi >= 0.1 or ar_ice_hi >= 0.01:
        parts_pill = []
        if ar_snow_hi >= 0.1:
            parts_pill.append(f"Snow {_fmt_in_range(ar_snow_lo, ar_snow_hi, False)}")
        if ar_ice_hi >= 0.01:
            parts_pill.append(f"Ice {_fmt_in_range(ar_ice_lo, ar_ice_hi, True)}")
        pill_txt = f"AR Peak ({tf_short}) · " + " · ".join(parts_pill)
    else:
        pill_txt = f"AR Peak ({tf_short}) · No Significant Winter Precip Forecast"
    draw_map_status_pill(od, map_box, pill_txt)
    draw_map_attribution(od, map_box)
    composite_clipped(canvas, overlay, map_box, radius=16, round_bottom=False)
    draw_winter_docked_legend(canvas, legend_box, is_ice_map, drew_wssi)

    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle(card_box, radius=18, outline=(56, 74, 100, 255), width=2)

    # Right panel
    d.rounded_rectangle((774, 128, 1168, 694), radius=18, fill=rp_fill, outline=accent, width=2)
    f_sec = load_font(13, bold=True)
    f_val = load_font(14, bold=True)
    f_sub = load_font(13, bold=False)
    f_city_c = load_font(13, bold=True)
    f_city_v = load_font(12, bold=False)

    # Box 1: Snow & Ice Summary Card
    d.text((796, 146), f"ARKANSAS SNOW & ICE SUMMARY ({tf_short})", fill=sec_col, font=f_sec)
    d.rounded_rectangle((796, 170, 1146, 266), radius=10, fill=(20, 30, 52), outline=(71, 85, 105), width=1)

    snow_line = (
        f"Snowfall: {_fmt_in_range(ar_snow_lo, ar_snow_hi, False)}  (High-End {ar_snow_wc:.1f}\")"
        if ar_snow_hi >= 0.1 or ar_snow_wc >= 0.2
        else "Snowfall: None / Trace (<0.1\")"
    )
    ice_line = (
        f"Freezing Rain: {_fmt_in_range(ar_ice_lo, ar_ice_hi, True)}  (High-End {ar_ice_wc:.2f}\")"
        if ar_ice_hi >= 0.01 or ar_ice_wc >= 0.02
        else "Freezing Rain / Ice: None"
    )
    wssi_line = f"Official NOAA WSSI: {wssi_lbl_sub}"
    d.text((808, 181), fit_single_line(d, snow_line, f_val, 326), fill=(186, 230, 253), font=f_val)
    d.text(
        (808, 209),
        fit_single_line(d, ice_line, f_val, 326),
        fill=(252, 165, 165) if ice_danger else ((253, 224, 71) if ar_ice_hi >= 0.05 else (226, 232, 240)),
        font=f_val,
    )
    d.text((808, 237), fit_single_line(d, wssi_line, f_sub, 326), fill=(203, 213, 225), font=f_sub)

    # Box 2: 6-City Arkansas Quick Glance Grid (North -> South)
    d.text((796, 282), f"6-CITY QUICK GLANCE ({tf_short})", fill=sec_col, font=f_sec)
    glance_cities = ["Fayetteville", "Harrison", "Jonesboro", "Fort Smith", "Little Rock", "El Dorado"]
    gx0, gy0 = 796, 304
    card_w, card_h = 169, 54
    gap_x, gap_y = 12, 9
    for idx_c, cname in enumerate(glance_cities):
        col = idx_c % 2
        row = idx_c // 2
        cx0 = gx0 + col * (card_w + gap_x)
        cy0 = gy0 + row * (card_h + gap_y)
        sp = snow_by_name.get(cname) or {}
        ip = ice_by_name.get(cname) or {}
        s_lo, s_hi = float(sp.get("most_likely_min_in") or 0.0), float(sp.get("most_likely_max_in") or 0.0)
        i_lo, i_hi = float(ip.get("most_likely_min_in") or 0.0), float(ip.get("most_likely_max_in") or 0.0)
        c_out = (239, 68, 68) if i_hi >= 0.25 else ((250, 204, 21) if i_hi >= 0.05 else ((56, 189, 248) if s_hi >= 0.5 else (60, 74, 98)))
        d.rounded_rectangle((cx0, cy0, cx0 + card_w, cy0 + card_h), radius=8, fill=(20, 30, 52), outline=c_out, width=1)
        d.text((cx0 + 10, cy0 + 8), cname, fill=(248, 250, 252), font=f_city_c)
        if i_hi >= 0.02 and s_hi >= 0.2:
            val_txt = f"Snow {_fmt_in_range(s_lo, s_hi)} · Ice {_fmt_in_range(i_lo, i_hi, True)}"
            val_font = f_city_v
            if d.textbbox((0, 0), val_txt, font=val_font)[2] > card_w - 18:
                val_txt = f"{_fmt_in_range(s_lo, s_hi)} Sn · {_fmt_in_range(i_lo, i_hi, True)} Ice"
                val_font = load_font(11, bold=False)
            val_col = (254, 202, 202) if i_hi >= 0.25 else (253, 224, 71)
        elif i_hi >= 0.02:
            val_txt = f"Ice: {_fmt_in_range(i_lo, i_hi, True)}"
            val_font = f_city_v
            val_col = (254, 202, 202) if i_hi >= 0.25 else (253, 224, 71)
        elif s_hi >= 0.1:
            val_txt = f"Snow: {_fmt_in_range(s_lo, s_hi)}"
            val_font = f_city_v
            val_col = (186, 230, 253)
        else:
            val_txt = "No Winter Accum"
            val_font = f_city_v
            val_col = (148, 163, 184)
        d.text((cx0 + 10, cy0 + 29), fit_single_line(d, val_txt, val_font, card_w - 18), fill=val_col, font=val_font)

    # Box 3: Road & Power Impact Box
    imp_y0 = 500
    imp_bg = (68, 18, 28) if ice_danger else ((48, 36, 14) if (ar_ice_hi >= 0.05 or ar_snow_hi >= 2.0) else (20, 34, 56))
    imp_out = (239, 68, 68) if ice_danger else ((250, 204, 21) if (ar_ice_hi >= 0.05 or ar_snow_hi >= 2.0) else (56, 189, 248))
    d.rounded_rectangle((796, imp_y0, 1146, 632), radius=10, fill=imp_bg, outline=imp_out, width=2)
    d.text((808, imp_y0 + 10), "TRAVEL & POWER IMPACTS", fill=(254, 202, 202) if ice_danger else sec_col, font=f_sec)
    if ice_danger:
        imp_body = (
            "Glaze ice near or above 0.25\" brings dangerous travel, downed tree limbs, and possible power outages. "
            "Charge phones & power banks early, avoid unnecessary driving, and monitor official NWS warnings."
        )
    elif ar_ice_hi >= 0.05:
        imp_body = (
            "Even a light glaze of freezing rain turns bridges, overpasses, and untreated Ozark/Ouachita hills slick quickly. "
            "Plan extra travel time and watch for localized tree/limb weighting."
        )
    elif ar_snow_hi >= 2.0:
        imp_body = (
            "Accumulating snow will create slick roadways — especially across bridges, secondary roads, and higher Ozark elevations. "
            "Check live conditions and watch for overnight refreeze."
        )
    elif ar_snow_hi >= 0.1:
        imp_body = (
            "Light snow or a brief dusting may stick mainly to grassy surfaces, elevated bridges, and northern Arkansas ridge tops. "
            "Watch for isolated slick spots overnight if temperatures drop below freezing."
        )
    else:
        imp_body = (
            "No significant snow or freezing rain accumulation is currently forecast across Arkansas in this window. "
            "Check heelerwn.com/precip anytime for live 10-model rain, snow & ice updates."
        )
    yi = imp_y0 + 32
    for line in wrap_text(d, imp_body, f_sub, 326, max_lines=5):
        d.text((808, yi), line, fill=(248, 250, 252), font=f_sub)
        yi += 19

    # Bottom CTA bar
    d.rounded_rectangle((796, 642, 1146, 678), radius=10, fill=(23, 37, 84))
    f_cta = load_font(13, bold=True)
    cta_txt = "Interactive Snow & Ice Maps: heelerwn.com/precip"
    cb = d.textbbox((0, 0), cta_txt, font=f_cta)
    d.text((796 + (350 - (cb[2] - cb[0])) / 2, 652), cta_txt, fill=(191, 219, 254), font=f_cta)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def _load_world_osm_basemap(box_w: int, box_h: int) -> tuple[Image.Image | None, float, float]:
    """One-time cached OpenStreetMap z=2 world mosaic (100% FOSS ODbL) styled in deep Christmas
    midnight-blue/slate night tones. Returns (cropped_rgba_image, merc_y_north, merc_y_south)."""
    cache_path = RUNTIME_DATA_DIR / "fb_osm_world_z2.png"
    lat_n, lat_s = 76.0, -54.0

    def _merc_y(lat_deg: float) -> float:
        r = math.radians(max(-85.0511, min(85.0511, lat_deg)))
        return math.log(math.tan(math.pi / 4.0 + r / 2.0))

    def _lat_to_tile_y(lat_deg: float, z: int) -> float:
        n = 2 ** z
        r = math.radians(max(-85.0511, min(85.0511, lat_deg)))
        return (1.0 - math.log(math.tan(r) + 1.0 / math.cos(r)) / math.pi) / 2.0 * n

    z = 2
    n_tiles = 2 ** z  # 4x4 = 16 tiles (1024x1024)
    raw_world: Image.Image | None = None
    if cache_path.exists():
        try:
            raw_world = Image.open(cache_path).convert("RGB")
        except Exception:
            raw_world = None

    if raw_world is None:
        try:
            mosaic = Image.new("RGB", (n_tiles * 256, n_tiles * 256), (170, 211, 223))
            ok = 0
            for tx in range(n_tiles):
                for ty in range(n_tiles):
                    url = f"https://tile.openstreetmap.org/{z}/{tx}/{ty}.png"
                    req = urllib.request.Request(url, headers={"User-Agent": "HeelerWeatherNetwork/1.0 (+https://heelerwn.com)"})
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        raw_tile = resp.read(2 * 1024 * 1024 + 1)
                        if len(raw_tile) > 2 * 1024 * 1024:
                            raise ValueError("OSM tile exceeded 2 MiB")
                        tile = Image.open(io.BytesIO(raw_tile)).convert("RGB")
                    mosaic.paste(tile, (tx * 256, ty * 256))
                    ok += 1
            if ok == n_tiles * n_tiles:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".tmp.png")
                mosaic.save(tmp, format="PNG")
                os.replace(tmp, cache_path)
                raw_world = mosaic
        except Exception as exc:
            print(f"[fb-poster] World OSM z=2 cache skipped ({exc})", file=sys.stderr)
            raw_world = None

    yn = _merc_y(lat_n)
    ys = _merc_y(lat_s)
    if raw_world is None:
        return None, yn, ys

    # Crop exact lat_n..lat_s band from 1024x1024 Web Mercator world mosaic
    py_n = int(round(_lat_to_tile_y(lat_n, z) * 256.0))
    py_s = int(round(_lat_to_tile_y(lat_s, z) * 256.0))
    py_n = max(0, min(raw_world.height - 2, py_n))
    py_s = max(py_n + 2, min(raw_world.height, py_s))
    cropped = raw_world.crop((0, py_n, raw_world.width, py_s)).resize((box_w, box_h), Image.Resampling.LANCZOS)

    # Style OSM world map into rich Christmas midnight-navy oceans & illuminated slate-emerald land!
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    r_c, g_c, b_c = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    # Standard OSM water has noticeably higher blue than red (b - r > 0.08 and b > 0.68)
    is_water = (b_c - r_c > 0.07) & (b_c > 0.64)
    lum = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
    # Soft dark-night ocean (deep midnight blue) vs richer pine-slate landmasses so continents pop on mobile
    out_r = np.where(is_water, 8.0 + lum * 7.0, 26.0 + (1.0 - lum) * 32.0)
    out_g = np.where(is_water, 15.0 + lum * 12.0, 48.0 + (1.0 - lum) * 42.0)
    out_b = np.where(is_water, 32.0 + lum * 18.0, 72.0 + (1.0 - lum) * 46.0)

    # Subtle coastal edge highlight using simple neighbor water/land transition
    w_f = is_water.astype(np.float32)
    coast = np.zeros_like(w_f)
    coast[1:, :] = np.maximum(coast[1:, :], np.abs(w_f[1:, :] - w_f[:-1, :]))
    coast[:, 1:] = np.maximum(coast[:, 1:], np.abs(w_f[:, 1:] - w_f[:, :-1]))
    out_r = np.where(coast > 0.5, 92.0, out_r)
    out_g = np.where(coast > 0.5, 148.0, out_g)
    out_b = np.where(coast > 0.5, 188.0, out_b)

    styled = np.stack(
        [
            np.clip(out_r, 0, 255).astype(np.uint8),
            np.clip(out_g, 0, 255).astype(np.uint8),
            np.clip(out_b, 0, 255).astype(np.uint8),
            np.full((box_h, box_w), 255, dtype=np.uint8),
        ],
        axis=-1,
    )
    return Image.fromarray(styled, mode="RGBA"), yn, ys


def _fetch_ar_christmas_eve_weather() -> dict[str, Any]:
    """Fetch live Arkansas Dec 24 (Christmas Eve) forecast from local backend for Little Rock & Fayetteville."""
    year = dt.datetime.now(CT).year
    eve_iso = f"{year}-12-24"
    out: dict[str, Any] = {
        "date_iso": eve_iso,
        "found": False,
        "lr_hi": None,
        "lr_lo": None,
        "lr_cond": "Clear & Cool",
        "lr_pop": 0,
        "nw_lo": None,
        "sleigh_rating": "Smooth Sleigh Flying!",
    }
    try:
        lr = http_get_json(f"{API_BASE}/api/home?location=little-rock-ar", 15)
        for day in lr.get("weekly") or []:
            if str(day.get("date") or "") == eve_iso:
                hi_lo = int(day.get("high_min_f") or 0)
                hi_hi = int(day.get("high_max_f") or hi_lo)
                lo_lo = int(day.get("low_min_f") or 0)
                lo_hi = int(day.get("low_max_f") or lo_lo)
                pop = int(day.get("precip_chance_pct") or 0)
                cond = str(day.get("condition") or "Clear").strip()
                out["found"] = True
                out["lr_hi"] = f"{hi_lo}-{hi_hi}°F" if hi_hi > hi_lo else f"{hi_hi}°F"
                out["lr_lo"] = f"{lo_lo}-{lo_hi}°F" if lo_hi > lo_lo else f"{lo_lo}°F"
                out["lr_cond"] = cond
                out["lr_pop"] = pop
                c_l = cond.lower()
                if "snow" in c_l or "ice" in c_l or "wint" in c_l:
                    out["sleigh_rating"] = "Winter Wonderland — Rudolph Ready!"
                elif "storm" in c_l or "thunder" in c_l or pop >= 50:
                    out["sleigh_rating"] = "Rudolph's Nose On (Wet Sky)"
                elif pop >= 25 or "cloud" in c_l or "overcast" in c_l:
                    out["sleigh_rating"] = "Good Flying — Light Clouds"
                elif lo_hi <= 32:
                    out["sleigh_rating"] = "Clear & Crisp — Ideal Sleigh Night!"
                else:
                    out["sleigh_rating"] = "Clear Skies for Midnight Flyover!"
                break
    except Exception:
        pass
    try:
        nw = http_get_json(f"{API_BASE}/api/home?location=fayetteville-ar", 15)
        for day in nw.get("weekly") or []:
            if str(day.get("date") or "") == eve_iso:
                lo_lo = int(day.get("low_min_f") or 0)
                lo_hi = int(day.get("low_max_f") or lo_lo)
                out["nw_lo"] = f"{lo_lo}-{lo_hi}°F" if lo_hi > lo_lo else f"{lo_lo}°F"
                break
    except Exception:
        pass
    return out


def _catmull_rom_chain(pts: list[tuple[float, float]], steps_per_seg: int = 18) -> list[tuple[float, float]]:
    if len(pts) < 2:
        return pts
    ext = [pts[0]] + list(pts) + [pts[-1]]
    out: list[tuple[float, float]] = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(steps_per_seg):
            t = s / float(steps_per_seg)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(pts[-1])
    return out


def _draw_star(d: ImageDraw.ImageDraw, cx: float, cy: float, r_out: float, r_in: float, fill: tuple[int, int, int, int], outline: tuple[int, int, int, int] | None = None) -> None:
    pts = []
    for k in range(10):
        ang = -math.pi / 2.0 + k * (math.pi / 5.0)
        r = r_out if k % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    d.polygon(pts, fill=fill, outline=outline)


def _draw_snowflake(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, color: tuple[int, int, int, int]) -> None:
    for k in range(3):
        ang = k * (math.pi / 3.0)
        dx, dy = r * math.cos(ang), r * math.sin(ang)
        d.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=color, width=1)
    d.ellipse((cx - 1.5, cy - 1.5, cx + 1.5, cy + 1.5), fill=color)


def render_santa_graphic(day_num: int, out_path: Path, eve_wx: dict[str, Any] | None = None) -> Path:
    """Festive 1200x750 Broadcast Worldwide Santa Tracker graphic (Dec 23 & Dec 24)
    featuring a real dark-midnight OpenStreetMap world map, smooth glowing golden sleigh arc,
    Arkansas midnight star pin, and live Arkansas Christmas Eve sleigh-flying forecast."""
    is_eve = day_num >= 24
    wx = eve_wx if eve_wx is not None else _fetch_ar_christmas_eve_weather()

    canvas = Image.new("RGBA", (1200, 750), (11, 14, 28, 255))
    # Subtle warm Christmas twilight top glow across header
    hdr_glow = Image.new("RGBA", (1200, 140), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hdr_glow)
    for gy in range(140):
        a = int(max(0, 42 * (1.0 - gy / 140.0)))
        hd.line([(0, gy), (1200, gy)], fill=(185, 28, 28, a) if is_eve else (16, 110, 62, a))
    canvas.alpha_composite(hdr_glow, dest=(0, 0))

    draw_header_footer(
        canvas,
        badge_text="CHRISTMAS EVE · LIVE TRACKING NOW" if is_eve else "ANNUAL HOLIDAY SPECIAL · DEC 23–26",
        badge_color=(185, 28, 28) if is_eve else (21, 128, 61),
        title=(
            "Santa Is Flying! Track Him Live Worldwide"
            if is_eve
            else "Track Santa Around the World on HeelerWN!"
        ),
        subtitle="Real-Time Global Christmas Eve Route · 150+ World Cities · Live Arkansas Midnight Countdown",
        footer_right="heelerwn.com/santa",
    )

    # Subtle golden accent strip directly beneath the top bar
    d_top = ImageDraw.Draw(canvas)
    d_top.line([(0, 4), (1200, 4)], fill=(250, 204, 21, 220), width=2)

    card_box = (32, 128, 756, 694)
    map_box = (34, 130, 754, 624)
    legend_box = (34, 624, 754, 692)
    x0, y0, x1, y1 = map_box
    mw, mh = x1 - x0, y1 - y0

    d_bg = ImageDraw.Draw(canvas)
    d_bg.rounded_rectangle(card_box, radius=18, fill=(10, 16, 30, 255), outline=(217, 155, 38, 235), width=2)

    # Layer 0: Real cached OpenStreetMap z=2 dark-midnight world map (100% FOSS ODbL)
    world_img, yn, ys = _load_world_osm_basemap(mw, mh)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    if world_img is not None:
        overlay.alpha_composite(world_img, dest=(x0, y0))
    else:
        od_fb = ImageDraw.Draw(overlay)
        od_fb.rectangle(map_box, fill=(10, 19, 36, 255))

    od = ImageDraw.Draw(overlay)

    def wpt(lon: float, lat: float) -> tuple[float, float]:
        r = math.radians(max(-54.0, min(76.0, lat)))
        my = math.log(math.tan(math.pi / 4.0 + r / 2.0))
        px = x0 + ((lon + 180.0) / 360.0) * mw
        py = y0 + ((yn - my) / max(yn - ys, 1e-6)) * mh
        return (px, py)

    # Delicate midnight graticule + soft northern aurora glow near the Arctic
    aurora = Image.new("RGBA", (mw, 96), (0, 0, 0, 0))
    ad = ImageDraw.Draw(aurora)
    for ay in range(96):
        a = int(max(0, 34 * (1.0 - ay / 96.0)))
        ad.line([(0, ay), (mw, ay)], fill=(52, 211, 153, a))
    overlay.alpha_composite(aurora, dest=(x0, y0))

    for lon in range(-120, 180, 60):
        od.line([wpt(lon, 75), wpt(lon, -53)], fill=(148, 163, 184, 28), width=1)
    for lat in (-30, 0, 30, 60):
        od.line([wpt(-179.9, lat), wpt(179.9, lat)], fill=(148, 163, 184, 28), width=1)

    # Smooth sweeping golden Christmas Eve flight arc (east-to-west around the globe, zero overlap loops)
    route_waypoints = [
        (174.0, 68.0),   # North Pacific / Arctic takeoff
        (174.0, 6.0),    # South Pacific islands
        (151.2, -33.9),  # Sydney
        (124.0, -4.0),   # Indonesia swing up to East Asia
        (139.7, 35.7),   # Tokyo
        (106.0, 36.0),   # East Asia
        (72.0, 22.0),    # India
        (37.6, 52.0),    # Eastern Europe
        (2.35, 48.9),    # Paris
        (-22.0, 12.0),   # Atlantic crossing
        (-43.2, -22.9),  # Rio
        (-68.0, 8.0),    # Caribbean
        (-74.0, 40.7),   # New York
        (-92.3, 34.8),   # Arkansas!
        (-118.2, 34.0),  # West Coast
        (-157.8, 21.3),  # Hawaii
    ]
    raw_px = [wpt(lo, la) for lo, la in route_waypoints]
    smooth_arc = _catmull_rom_chain(raw_px, steps_per_seg=22)

    # 3-layer soft golden sleigh trail glow (outer warm halo -> mid gold -> bright core + stardust sparkles)
    glow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    gd.line(smooth_arc, fill=(245, 158, 11, 68), width=11, joint="curve")
    gd.line(smooth_arc, fill=(251, 191, 36, 140), width=6, joint="curve")
    gd.line(smooth_arc, fill=(254, 240, 138, 245), width=2, joint="curve")
    for idx_s in range(0, len(smooth_arc), 11):
        sx, sy = smooth_arc[idx_s]
        gd.ellipse((sx - 2.3, sy - 2.3, sx + 2.3, sy + 2.3), fill=(255, 251, 235, 210))
    overlay.alpha_composite(glow_layer)

    # Twinkling snowflakes & stars in midnight sky
    rng_snow = [
        (78, 158, 6), (195, 174, 5), (342, 156, 7), (470, 168, 5), (618, 154, 6),
        (706, 184, 5), (112, 242, 4), (540, 218, 4), (275, 206, 4), (668, 265, 4),
    ]
    for sx, sy, sr in rng_snow:
        _draw_snowflake(od, sx, sy, sr, (226, 240, 255, 165))

    # North Pole glowing star
    npx, npy = wpt(12.0, 74.2)
    od.ellipse((npx - 14, npy - 14, npx + 14, npy + 14), fill=(250, 204, 21, 55))
    _draw_star(od, npx, npy, 9.5, 4.2, fill=(254, 240, 138, 255), outline=(185, 28, 28, 240))
    f_lbl = load_font(12, bold=True)
    od.text((npx + 13, npy - 7), "North Pole", fill=(254, 240, 138, 255), font=f_lbl, stroke_width=3, stroke_fill=(9, 13, 22, 240))

    # Iconic global stops (clean placement offsets so zero text ever collides)
    world_stops = [
        ("Sydney", 151.2, -33.9, -56, -7),
        ("Tokyo", 139.7, 35.7, 8, -7),
        ("Paris", 2.35, 48.9, 9, -9),
        ("Rio", -43.2, -22.9, 9, -7),
        ("New York", -74.0, 40.7, 9, -12),
        ("Hawaii", -157.8, 21.3, 9, -7),
    ]
    for cname, lo, la, dx_l, dy_l in world_stops:
        px, py = wpt(lo, la)
        od.ellipse((px - 7, py - 7, px + 7, py + 7), fill=(250, 204, 21, 65))
        od.ellipse((px - 4.2, py - 4.2, px + 4.2, py + 4.2), fill=(250, 204, 21, 255), outline=(255, 255, 255, 250), width=2)
        od.text((px + dx_l, py + dy_l), cname, fill=(241, 245, 249, 248), font=f_lbl, stroke_width=3, stroke_fill=(9, 13, 22, 238))

    # Bright crimson-and-gold ARKANSAS midnight star pin + sleek floating badge
    ax, ay = wpt(-92.3, 34.8)
    od.ellipse((ax - 22, ay - 22, ax + 22, ay + 22), fill=(220, 38, 38, 60), outline=(250, 204, 21, 140), width=1)
    od.ellipse((ax - 13, ay - 13, ax + 13, ay + 13), fill=(220, 38, 38, 120), outline=(254, 240, 138, 220), width=2)
    _draw_star(od, ax, ay, 8.5, 3.8, fill=(254, 240, 138, 255), outline=(185, 28, 28, 255))

    ar_pill_x0, ar_pill_y0 = int(ax - 76), int(ay + 22)
    ar_pill_x1, ar_pill_y1 = ar_pill_x0 + 158, ar_pill_y0 + 38
    od.rounded_rectangle(
        (ar_pill_x0, ar_pill_y0, ar_pill_x1, ar_pill_y1),
        radius=10,
        fill=(127, 29, 29, 244),
        outline=(250, 204, 21, 250),
        width=2,
    )
    f_ar_t = load_font(12, bold=True)
    f_ar_s = load_font(12, bold=True)
    t1 = "ARKANSAS FLYOVER"
    t2 = "Midnight CST!"
    w1 = od.textbbox((0, 0), t1, font=f_ar_t)[2]
    w2 = od.textbbox((0, 0), t2, font=f_ar_s)[2]
    od.text((ar_pill_x0 + (158 - w1) / 2, ar_pill_y0 + 4), t1, fill=(255, 255, 255, 255), font=f_ar_t)
    od.text((ar_pill_x0 + (158 - w2) / 2, ar_pill_y0 + 19), t2, fill=(254, 240, 138, 255), font=f_ar_s)

    draw_map_attribution(od, map_box)
    composite_clipped(canvas, overlay, map_box, radius=16, round_bottom=False)

    # Docked bottom holiday legend bar
    d = ImageDraw.Draw(canvas)
    lx0, ly0, lx1, ly1 = legend_box
    d.rounded_rectangle((lx0, ly0, lx1, ly1), radius=16, fill=(16, 22, 38, 255))
    d.rectangle((lx0, ly0, lx1, ly0 + 16), fill=(16, 22, 38, 255))
    d.line((lx0 + 1, ly0, lx1 - 1, ly0), fill=(180, 128, 36, 180), width=1)
    f_leg_b = load_font(12, bold=True)
    f_leg = load_font(11, bold=False)
    d.line([(lx0 + 16, ly0 + 19), (lx0 + 42, ly0 + 19)], fill=(250, 204, 21), width=4)
    d.text((lx0 + 50, ly0 + 12), "Santa's Worldwide Sleigh Route (Starts Dec 24 · 2:20 AM CST)", fill=(254, 240, 138), font=f_leg_b)
    d.text(
        (lx0 + 16, ly0 + 38),
        "150+ Worldwide Stops · Live Presents Delivered Counter · Arkansas Arrival Countdown · 100% Free & Kid-Safe",
        fill=(186, 204, 226),
        font=f_leg,
    )
    d.rounded_rectangle(card_box, radius=18, outline=(217, 155, 38, 235), width=2)

    # Right Festive Broadcast Panel (774, 128, 1168, 694)
    d.rounded_rectangle((774, 128, 1168, 694), radius=18, fill=(28, 15, 24), outline=(220, 38, 38), width=2)
    # Subtle inner gold border highlight at top of right card
    d.line([(796, 130), (1146, 130)], fill=(250, 204, 21), width=2)

    f_sec = load_font(13, bold=True)
    f_big = load_font(20, bold=True)
    f_wx_b = load_font(14, bold=True)
    f_wx = load_font(13, bold=False)
    f_feat_b = load_font(14, bold=True)
    f_feat = load_font(13, bold=False)

    d.text((796, 146), "LIVE SANTA TRACKER TAB", fill=(252, 165, 165), font=f_sec)
    d.text((796, 167), "Open Now · Dec 23 – Dec 26", fill=(254, 240, 138), font=f_big)

    # Card 1: LIVE Arkansas Christmas Eve Sleigh-Flying Weather!
    d.rounded_rectangle((796, 204, 1146, 336), radius=12, fill=(18, 34, 48), outline=(56, 189, 248), width=1)
    d.text((810, 214), "ARKANSAS CHRISTMAS EVE SLEIGH WEATHER", fill=(125, 211, 252), font=load_font(12, bold=True))
    if wx.get("found"):
        sky_line = f"Dec 24 Sky: {wx['lr_cond']} ({wx['lr_pop']}% precip)"
        temp_line = f"Central AR: High {wx['lr_hi']} · Night {wx['lr_lo']}"
        nw_line = f"NW AR / Ozarks Night: {wx['nw_lo']}" if wx.get("nw_lo") else "Watch for crisp midnight sleigh air!"
    else:
        sky_line = "Dec 24 Sky: Check live AR radar & hourly outlook"
        temp_line = "Live temperatures across all 75 Arkansas counties"
        nw_line = "Updated every 5 minutes on heelerwn.com"
    d.text((810, 236), fit_single_line(d, sky_line, f_wx_b, 322), fill=(248, 250, 252), font=f_wx_b)
    d.text((810, 259), fit_single_line(d, temp_line, f_wx, 322), fill=(203, 213, 225), font=f_wx)
    d.text((810, 280), fit_single_line(d, nw_line, f_wx, 322), fill=(186, 230, 253), font=f_wx)
    # Sleigh Visibility badge inside weather card
    d.rounded_rectangle((810, 303, 1132, 327), radius=6, fill=(15, 62, 46), outline=(52, 211, 153), width=1)
    d.text(
        (820, 308),
        fit_single_line(d, f"Sleigh Check: {wx.get('sleigh_rating', 'Ready for Takeoff!')}", load_font(12, bold=True), 304),
        fill=(167, 243, 208),
        font=load_font(12, bold=True),
    )

    # Card 2: Warm Family Highlights
    d.text((796, 352), "WHAT FAMILIES CAN WATCH LIVE", fill=(252, 165, 165), font=f_sec)
    highlights = [
        ("150+ Worldwide Stops", "Watch Santa fly across every continent & ocean"),
        ("Arkansas Midnight ETA", "Live Central Time countdown to his AR flyover"),
        ("Live Presents Counter", "Billions of gifts delivered in real time"),
        ("100% Free & Kid-Safe", "Zero ads, zero pop-ups, zero trackers — ever"),
    ]
    yh = 376
    for h_title, h_desc in highlights:
        d.rounded_rectangle((796, yh, 1146, yh + 46), radius=9, fill=(42, 22, 34), outline=(120, 48, 66), width=1)
        _draw_star(d, 813, yh + 23, 6.0, 2.7, fill=(250, 204, 21, 255))
        d.text((828, yh + 6), h_title, fill=(254, 240, 138), font=f_feat_b)
        d.text((828, yh + 25), fit_single_line(d, h_desc, f_feat, 308), fill=(226, 232, 240), font=f_feat)
        yh += 53

    # Festive CTA Button + NORAD note
    d.rounded_rectangle((796, 598, 1146, 648), radius=12, fill=(185, 28, 28), outline=(250, 204, 21), width=2)
    f_cta = load_font(17, bold=True)
    cta_txt = "Track Santa Live: heelerwn.com/santa"
    cb = d.textbbox((0, 0), cta_txt, font=f_cta)
    d.text((796 + (350 - (cb[2] - cb[0])) / 2, 613), cta_txt, fill=(255, 255, 255), font=f_cta)

    f_norad = load_font(12, bold=False)
    n_txt = "Official NORAD military tracker: noradsanta.org"
    nb = d.textbbox((0, 0), n_txt, font=f_norad)
    d.text((796 + (350 - (nb[2] - nb[0])) / 2, 660), n_txt, fill=(186, 170, 182), font=f_norad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def build_santa_post(day_num: int) -> tuple[str, Path]:
    is_eve = day_num >= 24
    year = dt.datetime.now(CT).year
    eve_wx = _fetch_ar_christmas_eve_weather()
    wx_line = (
        f"Live Arkansas Christmas Eve (Dec 24) Forecast: {eve_wx['lr_cond']}, Central AR High {eve_wx['lr_hi']} / Night {eve_wx['lr_lo']}"
        + (f", NW AR Night {eve_wx['nw_lo']}" if eve_wx.get("nw_lo") else "")
        + f" ({eve_wx['lr_pop']}% precip) — {eve_wx['sleigh_rating']}.\n"
        if eve_wx.get("found")
        else ""
    )
    facts = (
        f"Event: Annual Heeler Weather Network Worldwide Santa Tracker ({year})\n"
        f"Day: {'December 24 (Christmas Eve — SANTA IS FLYING LIVE TODAY!)' if is_eve else 'December 23 (Santa Tracker tab is ALREADY OPEN today for countdown fun; Santa takes off tomorrow morning, Dec 24 at 2:20 AM CST!)'}\n"
        f"{wx_line}"
        "Features: Interactive worldwide map tracking Santa across 130+ cities & every continent starting Dec 24 at 2:20 AM CST, live presents delivered counter, Central Time countdown to Santa's late-night Arkansas flyover, and live Arkansas Christmas Eve weather.\n"
        "Brand vibe: Independent Arkansas weather built by a neighbor and inspired by two Heelers — 100% free, kid-safe, zero ads, zero trackers.\n"
        "Required link at end: https://heelerwn.com/santa"
    )
    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write a warm, joyful, neighborly Facebook post for ALL Arkansas families (statewide — say 'Arkansas families', not just one region) inviting parents and kids to track Santa around the world on Heeler Weather Network. Be crystal clear that the Santa Tracker tab is open right now and Santa's sleigh takes off Dec 24 at 2:20 AM CST (or is flying live today if Dec 24). Include the real Arkansas Christmas Eve forecast naturally (3 short scannable bullets, natural everyday English, no snow emoji when precip is 0%):\n"
        + facts,
        max_tokens=260,
        post_kind="santa",
    )
    if not ai_text:
        wx_fallback = (
            f"• Arkansas Christmas Eve Sleigh Forecast: {eve_wx['lr_cond']} with night lows {eve_wx['lr_lo']} ({eve_wx['lr_pop']}% precip) — {eve_wx['sleigh_rating']}\n"
            if eve_wx.get("found")
            else ""
        )
        if is_eve:
            ai_text = (
                "🎅 Merry Christmas Eve, Arkansas! Grab the hot cocoa — Santa is flying and you can track him live around the world!\n\n"
                "• Follow Santa's sleigh across 130+ world cities on our interactive global map\n"
                "• Watch the live presents counter and countdown to his Arkansas Christmas Eve flyover\n"
                f"{wx_fallback}"
                "• 100% free, kid-safe, zero ads & zero trackers — from our two Heelers to your family 🐾\n\n"
                "Track Santa live right now: https://heelerwn.com/santa"
            )
        else:
            ai_text = (
                "🎅 Christmas Eve is TOMORROW, Arkansas — and our Worldwide Santa Tracker is now open!\n\n"
                "• Follow Santa's sleigh across 130+ global cities starting Christmas Eve at 2:20 AM CST\n"
                "• Watch the live presents counter and Central Time countdown to his Christmas Eve Arkansas visit\n"
                f"{wx_fallback}"
                "• 100% free, kid-safe, zero ads & zero trackers — from our two Heelers to your family 🐾\n\n"
                "Bookmark & check the countdown tonight: https://heelerwn.com/santa"
            )
    elif "heelerwn.com/santa" not in ai_text:
        ai_text += "\n\nTrack Santa live worldwide: https://heelerwn.com/santa"

    img_path = render_santa_graphic(day_num, PREVIEW_DIR / "fb_santa_latest.png", eve_wx=eve_wx)
    return ai_text, img_path


# ---------------------------------------------------------------------------
# Post Builders (Facts + AI Copy + Graphic)
# ---------------------------------------------------------------------------
FB_SYSTEM_PROMPT = (
    "You are the Lead Meteorologist for Heeler Weather Network writing an official Facebook Page post for Arkansas families. "
    "Write in a clear, calm, neighborly plain-English Arkansas tone that anyone can understand at a glance. "
    "STRICT RULES: "
    "1) ONLY state temperatures, probabilities, risk levels, dates, cities, counties, and hazards present in the provided data — NEVER invent numbers, future rain days, towns, or storms. "
    "2) Keep posts scannable with 1 short headline line + 3–4 short bullet lines (~80–145 words max). "
    "3) Plain text only (no markdown **bold** or # headers; modest weather emojis are fine). "
    "4) Use plain English — NEVER dump raw meteorology codes like MRGL, SLGT, ENH, MDT, CIG1, HSLC, UH>75, CAPE J/kg, kt, NEXRAD, or unexplained PDS. "
    "5) On severe outlooks, frame risk on the 0–5 scale (e.g., Level 2/5 Slight Risk), clearly separate Official NWS SPC from our Heeler model (including Heeler Sig stronger-storm zones when active), and note that severe percentages mean the chance within 25 miles. "
    "6) On warnings, say 'NOAA Weather Radio' and official National Weather Service warnings (never misspell), and put shelter action first. "
    "7) Always end with the exact heelerwn.com link provided (do not add hashtags — the publisher appends standardized Arkansas tags automatically). "
    "8) NEVER mention features we do not offer (such as video updates, livestreams, podcasts, or TV broadcasts) and NEVER output internal build tags like 'Severe ML v4' or 'ML-MOS' — simply call it 'Heeler Model'. "
    "9) Keep wording fresh from day to day — NEVER recycle yesterday's opening sentence or lean on repetitive clichés like 'is on tap' or 'in store'. Vary how you open and frame the day while keeping every number strictly accurate."
)


def build_morning_post() -> tuple[str, Path]:
    def _fetch_hub(hid: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                return http_get_json(f"{API_BASE}/api/home?location={hid}", 50)
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(1.0)
        assert last_exc is not None
        raise last_exc

    hub_data: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {
            ex.submit(_fetch_hub, hid): hid
            for hid, _, _, _ in REGIONAL_HUBS
        }
        for fut, hid in futs.items():
            try:
                hub_data[hid] = fut.result()
            except Exception as exc:
                print(f"[fb-poster] hub {hid} fetch failed: {exc}", file=sys.stderr)

    if not hub_data:
        raise RuntimeError("No local /api/home hub data available")

    now_ct = dt.datetime.now(CT)
    today_iso = now_ct.strftime("%Y-%m-%d")
    facts_lines = [f"Date: {now_ct.strftime('%A, %B %-d, %Y')} (Central Time)"]
    best_spc_cat = "NONE"
    best_hlr_lvl = 0
    best_hlr_sig = 0
    best_sev_headline = "No significant severe weather expected"
    valid_hubs = 0
    valid_hub_data: dict[str, dict[str, Any]] = {}
    hub_regions = {
        "little-rock-ar": "Central AR",
        "beebe-ar": "Central AR",
        "fayetteville-ar": "Northwest AR",
        "harrison-ar": "North Central AR / Ozarks",
        "jonesboro-ar": "Northeast AR",
        "fort-smith-ar": "River Valley",
        "russellville-ar": "River Valley",
        "hot-springs-ar": "Ouachitas / West-Central AR",
        "pine-bluff-ar": "Southeast AR",
        "texarkana-ar": "Southwest AR",
        "el-dorado-ar": "South AR",
    }
    for hid, name, _, _ in REGIONAL_HUBS:
        h = hub_data.get(hid)
        if not h:
            continue
        td = h.get("today") or {}
        if td.get("date") and str(td.get("date")) != today_iso:
            continue  # Never publish stale yesterday SWR numbers under today's date!
        if td.get("high_min_f") is None or td.get("low_min_f") is None:
            continue
        valid_hubs += 1
        valid_hub_data[hid] = h
        cur = h.get("current") or {}
        hi = round((float(td["high_min_f"]) + float(td.get("high_max_f", td["high_min_f"]))) / 2)
        lo = round((float(td["low_min_f"]) + float(td.get("low_max_f", td["low_min_f"]))) / 2)
        cur_t = cur.get("temp_f")
        cur_t_str = f"{round(float(cur_t))}°F" if cur_t is not None else f"{hi}°F"
        reg = hub_regions.get(hid, "Arkansas")
        facts_lines.append(
            f"- {name} ({reg}): Current {cur_t_str} ({cur.get('condition', '')}), "
            f"Today High {hi}°F / Low {lo}°F, {td.get('condition', '')}, Rain/Precip Odds {td.get('precip_chance_pct', 0)}%"
        )
        sev_h = h.get("severe_summary") or {}
        cat_h = str(sev_h.get("spc_category") or "NONE").upper()
        if SPC_RANK.get(cat_h, 0) > SPC_RANK.get(best_spc_cat, 0):
            best_spc_cat = cat_h
            best_sev_headline = str(sev_h.get("headline") or SPC_LABELS.get(cat_h, cat_h))
        hlr_l = max(
            int(sev_h.get("tornado_intensity") or 0),
            int(sev_h.get("wind_intensity") or 0),
            int(sev_h.get("hail_intensity") or 0),
        )
        hlr_s = max(
            int(sev_h.get("tornado_sig") or 0),
            int(sev_h.get("wind_sig") or 0),
            int(sev_h.get("hail_sig") or 0),
        )
        if hlr_l > best_hlr_lvl:
            best_hlr_lvl = hlr_l
        if hlr_s > best_hlr_sig:
            best_hlr_sig = hlr_s

    if valid_hubs < 7:
        raise RuntimeError(
            f"Insufficient fresh /api/home hub payloads for {today_iso} ({valid_hubs}/{len(REGIONAL_HUBS)}); retrying next timer tick"
        )

    lr_home = valid_hub_data.get("little-rock-ar") or next(iter(valid_hub_data.values()))
    # Include direct 24-hour Arkansas Freezing Fog & Surface Visibility outlook when >= 30% chance or live freezing fog is observed
    fzfg_fallback_bullet = ""
    try:
        fzfg_d = http_get_json(f"{API_BASE}/api/precip?timeframe=1d&precip_type=fzfg", 12)
        fzfg_peak = int(fzfg_d.get("max_freezing_fog_pct") or 0)
        fzfg_ar = [p for p in (fzfg_d.get("points") or []) if p.get("in_arkansas", True)]
        fzfg_live = [str(p.get("name")) for p in fzfg_ar if p.get("live_fzfg_active") and p.get("name")]
        fzfg_top = sorted(
            [p for p in fzfg_ar if int(p.get("freezing_fog_pct") or 0) >= 30 or p.get("live_fzfg_active")],
            key=lambda p: (1 if p.get("live_fzfg_active") else 0, int(p.get("freezing_fog_pct") or 0)),
            reverse=True,
        )
        if fzfg_peak >= 30 or fzfg_live:
            min_v = fzfg_d.get("min_visibility_mi")
            vis_s = f", lowest visibility near {float(min_v):.2f} mi" if min_v is not None and float(min_v) < 5.0 else ""
            top_names = [str(p.get("name")) for p in fzfg_top[:4] if p.get("name")]
            cities_s = ", ".join(top_names) if top_names else "Arkansas river valleys"
            live_s = f" (currently observed at local airport stations near {', '.join(fzfg_live[:3])})" if fzfg_live else ""
            facts_lines.append(
                f"- Freezing Fog Outlook (24h): Peak {fzfg_peak}% chance near {cities_s}{vis_s}{live_s} — watch elevated bridges and overpasses for patchy slick rime frost. (Use plain English 'chance' or 'potential'; do NOT describe fog using SPC risk tiers.)"
            )
            fzfg_fallback_bullet = (
                f"• Freezing Fog & Visibility: Up to {fzfg_peak}% chance near {cities_s}{vis_s}{live_s} — watch elevated bridges and overpasses for patchy slick spots.\n"
            )
    except Exception:
        pass
    # Include independent Heeler General Thunderstorm & Lightning outlook on Day 1 so morning posts highlight non-severe thunder!
    try:
        d1_sev = http_get_json(f"{API_BASE}/api/severe?day=1", 10)
        d1_ar = [p for p in (d1_sev.get("points") or []) if p.get("in_arkansas", True)]
        th_pts = sorted(
            [p for p in d1_ar if int(p.get("thunder_prob_pct") or 0) >= 20],
            key=lambda p: int(p.get("thunder_prob_pct") or 0),
            reverse=True,
        )
        if th_pts:
            peak_th = int(th_pts[0].get("thunder_prob_pct") or 0)
            th_tier = _thunder_tier_label(peak_th)
            th_cities = ", ".join(str(p.get("name") or "") for p in th_pts[:4] if p.get("name"))
            facts_lines.append(
                f"Heeler Thunderstorm & Lightning Outlook Today (Non-Severe Scale): {th_tier} Thunderstorms "
                f"(up to {peak_th}% chance within 25 miles; highest near {th_cities})."
            )
    except Exception:
        pass
    facts_lines.append(
        f"Statewide Severe Risk Today (0–5 scale): Official NWS SPC = {SPC_LABELS.get(best_spc_cat, 'Level 0/5 — None')} | "
        f"Heeler Model = {heeler_level_label(best_hlr_lvl, best_hlr_sig)} ({best_sev_headline})"
    )
    facts_lines.append("Required link at end: https://heelerwn.com/")

    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write today's Arkansas Morning Weather Briefing Facebook post from these exact facts:\n"
        + "\n".join(facts_lines),
        post_kind="morning",
    )
    if not ai_text:
        lr_td = lr_home.get("today") or {}
        lr_hi = round((float(lr_td.get("high_min_f", 60)) + float(lr_td.get("high_max_f", 60))) / 2)
        lr_lo = round((float(lr_td.get("low_min_f", 40)) + float(lr_td.get("low_max_f", 40))) / 2)
        ai_text = (
            f"Good morning Arkansas! Here is your {now_ct.strftime('%A, %B %-d')} statewide outlook from Heeler Weather Network:\n\n"
            f"• Central AR (Little Rock): {lr_td.get('condition', '')}, High around {lr_hi}°F / Low {lr_lo}°F ({lr_td.get('precip_chance_pct', 0)}% rain/precip odds).\n"
            f"{fzfg_fallback_bullet}"
            f"• Severe Outlook: {best_sev_headline}.\n\n"
            "Check your exact town hourly forecast & live radar (100% free, zero trackers): https://heelerwn.com/"
        )
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nLive radar & town-by-town forecast: https://heelerwn.com/"

    img_path = render_morning_graphic(valid_hub_data, PREVIEW_DIR / "fb_morning_latest.png")
    return ai_text, img_path


# ---------------------------------------------------------------------------
# Night-Before Arkansas Holiday Outlook (Automatic Year-Round Holiday Calendar)
# ---------------------------------------------------------------------------
def _easter_sunday(year: int) -> dt.date:
    """Meeus/Jones/Butcher Gregorian Easter Sunday date algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _nth_weekday_of_month(year: int, month: int, weekday: int, nth: int) -> dt.date:
    """Return the nth weekday (0=Mon .. 6=Sun) of (year, month)."""
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + (nth - 1) * 7)


def _last_weekday_of_month(year: int, month: int, weekday: int) -> dt.date:
    """Return the last weekday (0=Mon .. 6=Sun) of (year, month)."""
    next_first = dt.date(year + 1, 1, 1) if month == 12 else dt.date(year, month + 1, 1)
    last_day = next_first - dt.timedelta(days=1)
    back = (last_day.weekday() - weekday) % 7
    return last_day - dt.timedelta(days=back)


def _annual_holidays_for_year(year: int) -> list[dict[str, Any]]:
    """Return the 8 major US holidays for `year` with themed palettes & activity hints."""
    return [
        {
            "key": "new_years_day",
            "name": "New Year's Day",
            "date": dt.date(year, 1, 1),
            "badge_text": "HOLIDAY OUTLOOK · NEW YEAR'S DAY",
            "badge_color": (67, 56, 202),
            "accent_color": (250, 204, 21),
            "card_border": (99, 102, 241),
            "pill_border": (250, 204, 21, 225),
            "morning_label": "MORNING",
            "afternoon_label": "AFTERNOON",
            "evening_label": "EVENING",
            "morning_hours": (7, 8, 9),
            "afternoon_hours": (13, 14, 15),
            "evening_hours": (18, 19, 20),
            "activity_hint": "New Year's Eve midnight cold, New Year's Day morning temps, and statewide travel conditions",
            "greeting": "Happy New Year's Eve, Arkansas!",
        },
        {
            "key": "easter_sunday",
            "name": "Easter Sunday",
            "date": _easter_sunday(year),
            "badge_text": "HOLIDAY OUTLOOK · EASTER SUNDAY",
            "badge_color": (4, 120, 87),
            "accent_color": (253, 224, 71),
            "card_border": (16, 185, 129),
            "pill_border": (253, 224, 71, 225),
            "morning_label": "SUNRISE",
            "afternoon_label": "AFTERNOON",
            "evening_label": "EVENING",
            "morning_hours": (6, 7, 8),
            "afternoon_hours": (13, 14, 15),
            "evening_hours": (18, 19, 20),
            "activity_hint": "Easter sunrise services, outdoor egg hunts, church travel, and afternoon family plans",
            "greeting": "Good evening, Arkansas — Easter Sunday is tomorrow!",
        },
        {
            "key": "memorial_day",
            "name": "Memorial Day",
            "date": _last_weekday_of_month(year, 5, 0),
            "badge_text": "HOLIDAY OUTLOOK · MEMORIAL DAY",
            "badge_color": (29, 78, 216),
            "accent_color": (248, 113, 113),
            "card_border": (59, 130, 246),
            "pill_border": (147, 197, 253, 225),
            "morning_label": "MORNING",
            "afternoon_label": "AFTERNOON",
            "evening_label": "EVENING",
            "morning_hours": (8, 9, 10),
            "afternoon_hours": (13, 14, 15),
            "evening_hours": (18, 19, 20),
            "activity_hint": "Memorial Day ceremonies, lake trips, outdoor cookouts, heat/storms, and return travel",
            "greeting": "Good evening, Arkansas — here is your Memorial Day forecast!",
        },
        {
            "key": "independence_day",
            "name": "4th of July",
            "date": dt.date(year, 7, 4),
            "badge_text": "HOLIDAY OUTLOOK · 4TH OF JULY",
            "badge_color": (185, 28, 28),
            "accent_color": (96, 165, 250),
            "card_border": (239, 68, 68),
            "pill_border": (147, 197, 253, 225),
            "morning_label": "MORNING",
            "afternoon_label": "PEAK HEAT",
            "evening_label": "FIREWORKS",
            "morning_hours": (8, 9, 10),
            "afternoon_hours": (14, 15, 16),
            "evening_hours": (20, 21, 22),
            "activity_hint": "4th of July daytime heat, lake & cookout conditions, pop-up storm odds, and evening fireworks visibility",
            "greeting": "Happy 4th of July Eve, Arkansas!",
        },
        {
            "key": "labor_day",
            "name": "Labor Day",
            "date": _nth_weekday_of_month(year, 9, 0, 1),
            "badge_text": "HOLIDAY OUTLOOK · LABOR DAY",
            "badge_color": (15, 118, 110),
            "accent_color": (251, 191, 36),
            "card_border": (20, 184, 166),
            "pill_border": (251, 191, 36, 225),
            "morning_label": "MORNING",
            "afternoon_label": "AFTERNOON",
            "evening_label": "EVENING",
            "morning_hours": (8, 9, 10),
            "afternoon_hours": (13, 14, 15),
            "evening_hours": (18, 19, 20),
            "activity_hint": "Labor Day cookouts, lakes, outdoor activities, heat/rain odds, and evening return travel",
            "greeting": "Good evening, Arkansas — here is your Labor Day forecast!",
        },
        {
            "key": "halloween",
            "name": "Halloween",
            "date": dt.date(year, 10, 31),
            "badge_text": "HOLIDAY OUTLOOK · HALLOWEEN",
            "badge_color": (194, 65, 12),
            "accent_color": (251, 146, 60),
            "card_border": (234, 88, 12),
            "pill_border": (251, 146, 60, 225),
            "morning_label": "MORNING",
            "afternoon_label": "AFTERNOON",
            "evening_label": "TRICK-OR-TREAT",
            "morning_hours": (7, 8, 9),
            "afternoon_hours": (13, 14, 15),
            "evening_hours": (18, 19, 20),
            "activity_hint": "Halloween evening trick-or-treating temperatures (6–8 PM), jacket/costume comfort, wind, and rain odds",
            "greeting": "Good evening, Arkansas — Halloween is tomorrow!",
        },
        {
            "key": "thanksgiving",
            "name": "Thanksgiving Day",
            "date": _nth_weekday_of_month(year, 11, 3, 4),
            "badge_text": "HOLIDAY OUTLOOK · THANKSGIVING DAY",
            "badge_color": (154, 52, 18),
            "accent_color": (251, 191, 36),
            "card_border": (217, 119, 6),
            "pill_border": (251, 191, 36, 225),
            "morning_label": "MORNING",
            "afternoon_label": "AFTERNOON",
            "evening_label": "EVENING",
            "morning_hours": (7, 8, 9),
            "afternoon_hours": (13, 14, 15),
            "evening_hours": (18, 19, 20),
            "activity_hint": "Thanksgiving travel across Arkansas highways, morning chill/frost, outdoor fryers/wind, and family gatherings",
            "greeting": "Happy Thanksgiving Eve, Arkansas!",
        },
        {
            "key": "christmas_day",
            "name": "Christmas Day",
            "date": dt.date(year, 12, 25),
            "badge_text": "HOLIDAY OUTLOOK · CHRISTMAS DAY",
            "badge_color": (185, 28, 28),
            "accent_color": (250, 204, 21),
            "card_border": (220, 38, 38),
            "pill_border": (250, 204, 21, 225),
            "morning_label": "MORNING",
            "afternoon_label": "AFTERNOON",
            "evening_label": "EVENING",
            "morning_hours": (7, 8, 9),
            "afternoon_hours": (13, 14, 15),
            "evening_hours": (18, 19, 20),
            "activity_hint": "Christmas morning cold/frost, family travel across Arkansas roads, and afternoon holiday sky conditions",
            "greeting": "Merry Christmas Eve, Arkansas!",
        },
    ]


def get_holiday_for_date(target_date: dt.date) -> dict[str, Any] | None:
    """Return holiday metadata if `target_date` is one of our tracked annual holidays."""
    for h in _annual_holidays_for_year(target_date.year):
        if h["date"] == target_date:
            return h
    return None


def get_next_upcoming_holiday(from_date: dt.date) -> dict[str, Any]:
    """Return the nearest upcoming holiday on or after `from_date` (for --dry-run previewing year-round)."""
    cands = _annual_holidays_for_year(from_date.year) + _annual_holidays_for_year(from_date.year + 1)
    for h in cands:
        if h["date"] >= from_date:
            return h
    return cands[0]


def _short_sky_word(cond: str) -> str:
    c = (cond or "").lower()
    if "thunder" in c or "storm" in c:
        return "Storms"
    if "freezing fog" in c:
        return "Fz Fog"
    if "freezing" in c or "ice" in c or "sleet" in c:
        return "Icy Mix"
    if "snow" in c or "flurr" in c:
        return "Snow"
    if "shower" in c or "rain" in c or "drizzle" in c:
        return "Rain"
    if "fog" in c or "mist" in c:
        return "Foggy"
    if "overcast" in c or c.strip() == "cloudy":
        return "Cloudy"
    if "mostly cloudy" in c:
        return "M. Cloudy"
    if "partly" in c:
        return "Pt. Cloudy"
    if "mostly sunny" in c or "mostly clear" in c:
        return "M. Clear"
    if "clear" in c or "sunny" in c:
        return "Clear"
    return (cond or "Fair")[:10]


def _extract_holiday_daypart_periods(
    hub_data: dict[str, dict[str, Any]],
    target_iso: str,
    holiday: dict[str, Any],
    fallback_lo: int,
    fallback_hi: int,
    fallback_cond: str,
    fallback_pop: int,
) -> list[dict[str, Any]]:
    """Compute Morning / Afternoon / Evening period cards from Central AR (or statewide) hourly forecast."""
    lr = hub_data.get("little-rock-ar") or next(iter(hub_data.values()), {})
    hourly = [h for h in (lr.get("hourly") or []) if str(h.get("time_iso") or "").startswith(target_iso)]
    if not hourly:
        for hv in hub_data.values():
            cand = [h for h in (hv.get("hourly") or []) if str(h.get("time_iso") or "").startswith(target_iso)]
            if cand:
                hourly = cand
                break

    def _summarize(label: str, hours: tuple[int, ...], fb_temp: int) -> dict[str, Any]:
        h_set = {f"{target_iso}T{hr:02d}:" for hr in hours}
        matched = [h for h in hourly if any(str(h.get("time_iso") or "").startswith(pref) for pref in h_set)]
        if not matched:
            return {
                "label": label,
                "temp_f": fb_temp,
                "sky": _short_sky_word(fallback_cond),
                "pop": fallback_pop,
                "wind_mph": 0,
            }
        temps = []
        pops = []
        winds = []
        conds = []
        for h in matched:
            tmin = h.get("temp_min_f")
            tmax = h.get("temp_max_f")
            if tmin is not None and tmax is not None:
                temps.append((float(tmin) + float(tmax)) / 2.0)
            elif tmin is not None:
                temps.append(float(tmin))
            elif tmax is not None:
                temps.append(float(tmax))
            pops.append(int(h.get("precip_chance_pct") or 0))
            winds.append(int(round(float(h.get("wind_mph") or 0))))
            if h.get("condition"):
                conds.append(str(h.get("condition")))
        mid_cond = conds[len(conds) // 2] if conds else fallback_cond
        return {
            "label": label,
            "temp_f": round(sum(temps) / len(temps)) if temps else fb_temp,
            "sky": _short_sky_word(mid_cond),
            "pop": max(pops) if pops else fallback_pop,
            "wind_mph": max(winds) if winds else 0,
        }

    fb_eve = round((fallback_hi + fallback_lo) / 2.0)
    return [
        _summarize(holiday.get("morning_label", "MORNING"), holiday.get("morning_hours", (7, 8, 9)), fallback_lo + 4),
        _summarize(holiday.get("afternoon_label", "AFTERNOON"), holiday.get("afternoon_hours", (13, 14, 15)), fallback_hi),
        _summarize(holiday.get("evening_label", "EVENING"), holiday.get("evening_hours", (18, 19, 20)), fb_eve),
    ]


def _fetch_day2_severe_summary() -> dict[str, Any]:
    """Fetch statewide max Official NWS SPC & Heeler Model Day 2 severe risk across Arkansas."""
    out = {"spc_cat": "NONE", "hlr_lvl": 0, "hlr_sig": 0, "peak_gust_mph": 0}
    try:
        d2 = http_get_json(f"{API_BASE}/api/severe?day=2", 25)
        ar_pts = [p for p in (d2.get("points") or []) if p.get("in_arkansas", True)]
        for p in ar_pts:
            cat = str(p.get("spc_category") or "NONE").upper()
            if SPC_RANK.get(cat, 0) > SPC_RANK.get(out["spc_cat"], 0):
                out["spc_cat"] = cat
            hlr_l = max(
                int(p.get("tornado_intensity") or 0),
                int(p.get("wind_intensity") or 0),
                int(p.get("hail_intensity") or 0),
            )
            hlr_s = max(
                int(p.get("tornado_sig") or 0),
                int(p.get("wind_sig") or 0),
                int(p.get("hail_sig") or 0),
            )
            if hlr_l > out["hlr_lvl"]:
                out["hlr_lvl"] = hlr_l
            if hlr_s > out["hlr_sig"]:
                out["hlr_sig"] = hlr_s
        se = d2.get("storm_environment") or {}
        out["peak_gust_mph"] = int(round(float(se.get("peak_gust_mph") or 0)))
    except Exception as exc:
        print(f"[fb-poster] holiday Day 2 severe check failed: {exc}", file=sys.stderr)
    return out


def render_holiday_graphic(
    hub_data: dict[str, dict[str, Any]],
    hub_days: dict[str, dict[str, Any]],
    holiday: dict[str, Any],
    target_date: dt.date,
    periods: list[dict[str, Any]],
    d2_sev: dict[str, Any],
    takeaways: list[str],
    out_path: Path,
) -> Path:
    canvas = Image.new("RGBA", (1200, 750), (10, 15, 28, 255))
    date_label = target_date.strftime("%a, %b %-d")
    badge_color = tuple(holiday["badge_color"])
    accent = tuple(holiday["accent_color"])
    card_border = tuple(holiday["card_border"])
    pill_border = tuple(holiday["pill_border"])

    draw_header_footer(
        canvas,
        badge_text=holiday["badge_text"],
        badge_color=badge_color,
        title=f"{holiday['name']} Forecast — {date_label}",
        subtitle="Night-Before Statewide Outlook · 10 Weather Models · 7 Custom Arkansas AI Models",
        footer_right="heelerwn.com",
    )

    map_box = (32, 128, 756, 694)
    d_bg = ImageDraw.Draw(canvas)
    d_bg.rounded_rectangle((30, 126, 758, 696), radius=18, fill=(14, 20, 29, 255), outline=(*card_border, 220), width=2)
    proj = draw_arkansas_base(canvas, map_box, round_bottom=True, radius=16, monochrome=False)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    plot_hubs = [
        ("fayetteville-ar", "Fayetteville", 36.0626, -94.1574, -4, -26),
        ("harrison-ar", "Harrison", 36.2298, -93.1077, 14, 28),
        ("jonesboro-ar", "Jonesboro", 35.8423, -90.7043, -4, -26),
        ("fort-smith-ar", "Fort Smith", 35.3859, -94.3985, -8, 28),
        ("russellville-ar", "Russellville", 35.2784, -93.1338, 2, -28),
        ("beebe-ar", "Beebe", 35.0726, -91.8915, 38, -24),
        ("little-rock-ar", "Little Rock", 34.7465, -92.2896, 12, 26),
        ("hot-springs-ar", "Hot Springs", 34.5037, -93.0552, -32, 28),
        ("pine-bluff-ar", "Pine Bluff", 34.2284, -92.0032, 34, 26),
        ("texarkana-ar", "Texarkana", 33.4418, -94.0377, 18, -26),
        ("el-dorado-ar", "El Dorado", 33.2076, -92.6663, 24, -26),
    ]
    highs, lows, pops = [], [], []
    precip_types: set[str] = set()
    for hid, name, lat, lon, dx, dy in plot_hubs:
        day_d = hub_days.get(hid)
        if not day_d:
            continue
        if day_d.get("high_min_f") is None or day_d.get("low_min_f") is None:
            continue
        hi = round((float(day_d["high_min_f"]) + float(day_d.get("high_max_f", day_d["high_min_f"]))) / 2.0)
        lo = round((float(day_d["low_min_f"]) + float(day_d.get("low_max_f", day_d["low_min_f"]))) / 2.0)
        pop = int(day_d.get("precip_chance_pct") or 0)
        pt = str(day_d.get("precip_type") or "None").strip()
        if pt and pt.lower() != "none":
            precip_types.add(pt)
        highs.append(hi)
        lows.append(lo)
        pops.append(pop)
        px, py = proj.pt(lon, lat)
        color = (251, 191, 36) if hi >= 72 else ((56, 189, 248) if hi <= 48 else (248, 250, 252))
        od.line([(px, py), (px + dx, py + dy)], fill=(148, 163, 184, 165), width=2)
        od.ellipse((px - 4.5, py - 4.5, px + 4.5, py + 4.5), fill=(15, 23, 42, 245), outline=(255, 255, 255, 250), width=2)
        draw_city_pill(od, px + dx, py + dy, name, f"{hi}° / {lo}°", pill_bg=(11, 17, 29, 238), val_color=color, border_color=pill_border)

    # Compact legend tag in open bottom-left corner of map frame (zero overlap with NW AR / Fayetteville)
    f_tag = load_font(12, bold=True)
    tag_txt = f"{holiday['name']} High / Low (°F)"
    tb = od.textbbox((0, 0), tag_txt, font=f_tag)
    od.rounded_rectangle((46, 656, 46 + (tb[2] - tb[0]) + 22, 682), radius=8, fill=(10, 16, 28, 228), outline=pill_border, width=1)
    od.text((57, 662), tag_txt, fill=(*accent, 255), font=f_tag)

    draw_map_attribution(od, map_box)
    composite_clipped(canvas, overlay, map_box, radius=16, round_bottom=True)

    # Right Holiday Broadcast Panel
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((774, 128, 1168, 694), radius=18, fill=(16, 23, 37), outline=card_border, width=2)
    d.line([(798, 130), (1144, 130)], fill=accent, width=3)

    lr_day = hub_days.get("little-rock-ar") or next(iter(hub_days.values()), {})
    max_pop = max(pops) if pops else int(lr_day.get("precip_chance_pct") or 0)
    wettest_day = max(hub_days.values(), key=lambda dv: int(dv.get("precip_chance_pct") or 0), default=lr_day)
    cond = (wettest_day.get("condition") if max_pop >= 45 else lr_day.get("condition")) or "Variable Sky"

    f_sec = load_font(14, bold=True)
    f_big = load_font(26, bold=True)
    f_body = load_font(15, bold=False)
    f_small = load_font(14, bold=False)

    d.text((796, 146), "STATEWIDE HOLIDAY OUTLOOK", fill=accent, font=f_sec)
    if highs and lows:
        hi_txt = f"Highs {min(highs)}°F" if min(highs) == max(highs) else f"Highs {min(highs)}°–{max(highs)}°F"
        lo_txt = f"Lows {min(lows)}°F" if min(lows) == max(lows) else f"Lows {min(lows)}°–{max(lows)}°F"
        d.text((796, 173), hi_txt, fill=(251, 191, 36), font=f_big)
        d.text((796, 208), lo_txt, fill=(125, 211, 252), font=f_big)

    d.line((796, 248, 1146, 248), fill=(44, 58, 84), width=1)
    d.text((796, 260), fit_single_line(d, f"Sky: {cond} · Peak Precip: {max_pop}%", f_body, 350), fill=(241, 245, 249), font=f_body)
    d.text((796, 286), fit_single_line(d, f"Sunrise {lr_day.get('sunrise', '--')} · Sunset {lr_day.get('sunset', '--')}", f_body, 350), fill=(148, 163, 184), font=f_body)

    # 3-Column Holiday Daypart Strip (Morning / Afternoon / Evening or custom holiday windows)
    d.text((796, 318), "DAYPART TIMING (CENTRAL AR)", fill=accent, font=load_font(12, bold=True))
    card_w = 110
    gap = 10
    f_dp_lbl = load_font(11, bold=True)
    f_dp_tmp = load_font(22, bold=True)
    f_dp_sub = load_font(11, bold=False)
    for idx_p, p in enumerate(periods[:3]):
        cx0 = 796 + idx_p * (card_w + gap)
        cy0, cx1, cy1 = 339, cx0 + card_w, 424
        d.rounded_rectangle((cx0, cy0, cx1, cy1), radius=10, fill=(22, 32, 50), outline=(58, 76, 108), width=1)
        lbl = fit_single_line(d, p["label"], f_dp_lbl, card_w - 10)
        lb = d.textbbox((0, 0), lbl, font=f_dp_lbl)
        d.text((cx0 + (card_w - (lb[2] - lb[0])) / 2, cy0 + 8), lbl, fill=accent, font=f_dp_lbl)
        t_str = f"{p['temp_f']}°F"
        tb = d.textbbox((0, 0), t_str, font=f_dp_tmp)
        t_col = (251, 191, 36) if p["temp_f"] >= 72 else ((125, 211, 252) if p["temp_f"] <= 38 else (248, 250, 252))
        d.text((cx0 + (card_w - (tb[2] - tb[0])) / 2, cy0 + 27), t_str, fill=t_col, font=f_dp_tmp)
        sub_txt = f"{p['sky']} · {p['pop']}%"
        sub_txt = fit_single_line(d, sub_txt, f_dp_sub, card_w - 8)
        sb = d.textbbox((0, 0), sub_txt, font=f_dp_sub)
        d.text((cx0 + (card_w - (sb[2] - sb[0])) / 2, cy0 + 60), sub_txt, fill=(186, 204, 226), font=f_dp_sub)

    # Holiday Safety / Severe Status Chip
    spc_cat = str(d2_sev.get("spc_cat") or "NONE").upper()
    spc_r = SPC_RANK.get(spc_cat, 0)
    hlr_l = int(d2_sev.get("hlr_lvl") or 0)
    hlr_s = int(d2_sev.get("hlr_sig") or 0)
    has_winter_pt = any(any(w in pt.lower() for w in ("snow", "ice", "freez", "sleet")) for pt in precip_types)
    if spc_r > 0 or hlr_l > 0:
        chip_bg = (153, 27, 27) if (max(spc_r, hlr_l) >= 2 or hlr_s >= 1) else (146, 64, 14)
        nws_part = f"NWS {SPC_SHORT_LABELS.get(spc_cat, '0/5')}" if spc_r > 0 else "NWS 0/5"
        hlr_part = f"Heeler {heeler_level_label(hlr_l, hlr_s, short=True)}"
        chip_txt = f"SEVERE: {nws_part} · {hlr_part}".upper()
    elif has_winter_pt and max_pop >= 20:
        chip_bg = (30, 64, 175)
        chip_txt = "WINTER PRECIP POSSIBLE · CHECK ROADS"
    elif lows and min(lows) <= 32:
        chip_bg = (22, 78, 99)
        chip_txt = "NO SEVERE (0/5) · MORNING FREEZE LIKELY"
    elif highs and max(highs) >= 92:
        chip_bg = (146, 64, 14)
        chip_txt = "NO SEVERE (0/5) · SUMMER HEAT CAUTION"
    else:
        chip_bg = (20, 83, 45)
        chip_txt = "SEVERE RISK: NONE EXPECTED (0/5)"

    f_chip = load_font(12, bold=True)
    d.rounded_rectangle((796, 440, 1146, 474), radius=10, fill=chip_bg)
    d.text((808, 450), fit_single_line(d, chip_txt, f_chip, 326), fill=(248, 250, 252), font=f_chip)

    # Holiday Planning & Travel Takeaways
    d.text((796, 492), "HOLIDAY PLANNING NOTES", fill=accent, font=load_font(13, bold=True))
    y_txt = 516
    for bullet in takeaways[:3]:
        lines = wrap_text(d, f"• {clean_glyphs(bullet)}", f_small, 350, max_lines=3)
        for ln in lines:
            if y_txt > 664:
                break
            d.text((796, y_txt), ln, fill=(214, 224, 238), font=f_small)
            y_txt += 19
        y_txt += 5

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def build_holiday_post(
    target_date: dt.date | None = None,
    force_preview: bool = False,
) -> tuple[str, Path, str, str] | None:
    """Build night-before Arkansas Holiday Outlook Facebook post + graphic for `target_date` (default: tomorrow)."""
    now_ct = dt.datetime.now(CT)
    if target_date is None:
        target_date = (now_ct + dt.timedelta(days=1)).date()

    holiday = get_holiday_for_date(target_date)
    preview_label_only = False
    if holiday is None:
        if not force_preview:
            return None
        holiday = get_next_upcoming_holiday(target_date)
        preview_label_only = True

    target_iso = target_date.isoformat()

    def _fetch_hub(hid: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                return http_get_json(f"{API_BASE}/api/home?location={hid}", 50)
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(1.0)
        assert last_exc is not None
        raise last_exc

    hub_data: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_fetch_hub, hid): hid for hid, _, _, _ in REGIONAL_HUBS}
        for fut, hid in futs.items():
            try:
                hub_data[hid] = fut.result()
            except Exception as exc:
                print(f"[fb-poster] holiday hub {hid} fetch failed: {exc}", file=sys.stderr)

    if not hub_data:
        raise RuntimeError("No local /api/home hub data available for holiday outlook")

    hub_regions = {
        "little-rock-ar": "Central AR",
        "beebe-ar": "Central AR",
        "fayetteville-ar": "Northwest AR",
        "harrison-ar": "North Central AR / Ozarks",
        "jonesboro-ar": "Northeast AR",
        "fort-smith-ar": "River Valley",
        "russellville-ar": "River Valley",
        "hot-springs-ar": "Ouachitas / West-Central AR",
        "pine-bluff-ar": "Southeast AR",
        "texarkana-ar": "Southwest AR",
        "el-dorado-ar": "South AR",
    }

    hub_days: dict[str, dict[str, Any]] = {}
    highs: list[int] = []
    lows: list[int] = []
    pops: list[int] = []
    facts_lines = [
        f"Holiday: {holiday['name']} ({target_date.strftime('%A, %B %-d, %Y')})",
        f"Posted: Night Before ({now_ct.strftime('%A, %B %-d')} evening, Central Time)",
        f"Holiday Context: {holiday['activity_hint']}",
    ]

    for hid, name, _, _ in REGIONAL_HUBS:
        h = hub_data.get(hid)
        if not h:
            continue
        weekly = h.get("weekly") or []
        day_d = next((d for d in weekly if str(d.get("date") or "") == target_iso), None)
        if not day_d or day_d.get("high_min_f") is None or day_d.get("low_min_f") is None:
            continue
        hub_days[hid] = day_d
        hi = round((float(day_d["high_min_f"]) + float(day_d.get("high_max_f", day_d["high_min_f"]))) / 2.0)
        lo = round((float(day_d["low_min_f"]) + float(day_d.get("low_max_f", day_d["low_min_f"]))) / 2.0)
        pop = int(day_d.get("precip_chance_pct") or 0)
        highs.append(hi)
        lows.append(lo)
        pops.append(pop)
        reg = hub_regions.get(hid, "Arkansas")
        pt = str(day_d.get("precip_type") or "None")
        pt_note = f", Precip Type {pt}" if pt.lower() != "none" and pop > 0 else ""
        facts_lines.append(
            f"- {name} ({reg}): High {hi}°F / Low {lo}°F, {day_d.get('condition', '')}, Precip Odds {pop}%{pt_note}"
        )

    if len(hub_days) < 7:
        raise RuntimeError(
            f"Insufficient fresh /api/home forecast hubs for {target_iso} ({len(hub_days)}/{len(REGIONAL_HUBS)})"
        )

    lr_day = hub_days.get("little-rock-ar") or next(iter(hub_days.values()))
    lr_hi = round((float(lr_day["high_min_f"]) + float(lr_day.get("high_max_f", lr_day["high_min_f"]))) / 2.0)
    lr_lo = round((float(lr_day["low_min_f"]) + float(lr_day.get("low_max_f", lr_day["low_min_f"]))) / 2.0)
    lr_pop = int(lr_day.get("precip_chance_pct") or 0)
    lr_cond = str(lr_day.get("condition") or "Partly Cloudy")
    max_pop = max(pops) if pops else lr_pop

    periods = _extract_holiday_daypart_periods(
        hub_data, target_iso, holiday, lr_lo, lr_hi, lr_cond, lr_pop
    )
    d2_sev = _fetch_day2_severe_summary()

    # Build grounded, clean graphic takeaways
    takeaways: list[str] = []
    if lows and min(lows) <= 32:
        takeaways.append(
            f"Crisp freezing start ({min(lows)}°–{max(lows)}°F lows) warming to {min(highs)}°–{max(highs)}°F highs — bundle up early."
        )
    elif highs and max(highs) >= 92:
        takeaways.append(
            f"Hot holiday afternoon ({min(highs)}°–{max(highs)}°F highs) — hydrate and take shade breaks outdoors."
        )
    else:
        takeaways.append(
            f"Statewide temps start in the {min(lows)}°–{max(lows)}°F range and climb to {min(highs)}°–{max(highs)}°F."
        )

    if max_pop >= 45:
        takeaways.append(
            f"Rain/precip chances peak near {max_pop}% — keep an umbrella handy and watch live radar before travel."
        )
    elif max_pop >= 20:
        takeaways.append(
            f"Mostly manageable travel with isolated precip odds up to {max_pop}% in parts of Arkansas."
        )
    else:
        takeaways.append(
            f"Dry roads statewide ({max_pop}% precip) — smooth holiday travel conditions across all 75 counties."
        )

    eve_p = periods[2]
    morn_p = periods[0]
    if holiday["key"] in ("halloween", "independence_day", "valentines_day"):
        takeaways.append(
            f"{eve_p['label'].title()} window near {eve_p['temp_f']}°F ({eve_p['sky']}, {eve_p['pop']}% precip) across Central AR."
        )
    elif holiday["key"] == "easter_sunday":
        takeaways.append(
            f"Sunrise services near {morn_p['temp_f']}°F ({morn_p['sky']}), warming nicely into the afternoon."
        )
    else:
        pres = lr_day.get("pressure_inhg")
        ptrend = lr_day.get("pressure_trend") or ""
        if pres:
            takeaways.append(
                f"Barometer near {float(pres):.2f} inHg ({ptrend}) · Check hourly town forecasts at heelerwn.com."
            )
        else:
            takeaways.append(
                "Check your exact town hourly outlook and live NEXRAD radar anytime at heelerwn.com."
            )

    # Append daypart + severe facts for AI copywriter
    facts_lines.append(
        "Daypart Timing (Central AR): "
        + " | ".join(
            f"{p['label']} ~{p['temp_f']}°F ({p['sky']}, {p['pop']}% precip, wind {p['wind_mph']} mph)"
            for p in periods
        )
    )
    facts_lines.append(
        f"Sunrise {lr_day.get('sunrise', '--')} · Sunset {lr_day.get('sunset', '--')} · "
        f"Pressure {lr_day.get('pressure_inhg', '--')} inHg ({lr_day.get('pressure_trend', 'Steady')})"
    )
    spc_cat = str(d2_sev.get("spc_cat") or "NONE").upper()
    facts_lines.append(
        f"Holiday Severe Risk (0–5 scale): Official NWS SPC = {SPC_LABELS.get(spc_cat, 'Level 0/5 — None')} | "
        f"Heeler Model = {heeler_level_label(int(d2_sev.get('hlr_lvl') or 0), int(d2_sev.get('hlr_sig') or 0))}"
    )
    facts_lines.append("Required link at end: https://heelerwn.com/")

    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        f"Write a warm, helpful night-before Arkansas {holiday['name']} Forecast Facebook post for all Arkansas families from these exact verified facts. "
        f"Open with a friendly holiday greeting (e.g., '{holiday['greeting']}'), give 3–4 short scannable bullets covering statewide highs/lows, morning-to-evening timing, travel/rain/severe safety, and end with https://heelerwn.com/. "
        f"IMPORTANT: You are posting the NIGHT BEFORE — always refer to the forecast as 'tomorrow' or '{holiday['name']}' (NEVER say 'today' for tomorrow's temperatures or severe risk). "
        "Do NOT use snow emojis when precip is 0%, and ONLY use verified numbers below:\n"
        + "\n".join(facts_lines),
        max_tokens=280,
        post_kind="holiday",
    )
    if not ai_text:
        ai_text = (
            f"{holiday['greeting']} Here is your {holiday['name']} ({target_date.strftime('%A, %B %-d')}) statewide Arkansas forecast:\n\n"
            f"• Statewide Temps: Lows {min(lows)}°–{max(lows)}°F climbing to highs {min(highs)}°–{max(highs)}°F ({lr_cond}).\n"
            f"• Timing (Central AR): {periods[0]['label'].title()} ~{periods[0]['temp_f']}°F, "
            f"{periods[1]['label'].title()} ~{periods[1]['temp_f']}°F, {periods[2]['label'].title()} ~{periods[2]['temp_f']}°F.\n"
            f"• Travel & Rain: Peak precip odds {max_pop}% statewide; Severe risk {SPC_SHORT_LABELS.get(spc_cat, '0/5 None')}.\n\n"
            "Check your exact town hourly & 7-day forecast (100% free, zero trackers): https://heelerwn.com/"
        )
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nTown-by-town hourly forecast & live radar: https://heelerwn.com/"

    if preview_label_only:
        print(f"[fb-poster] Holiday preview note: tomorrow ({target_iso}) is not a holiday; previewing next holiday ({holiday['name']}) with tomorrow's live numbers.", file=sys.stderr)

    img_path = render_holiday_graphic(
        hub_data,
        hub_days,
        holiday,
        target_date,
        periods,
        d2_sev,
        takeaways,
        PREVIEW_DIR / "fb_holiday_latest.png",
    )
    return ai_text, img_path, target_iso, holiday["name"]


# ---------------------------------------------------------------------------
# Friday Afternoon Arkansas Weekend Outlook (Saturday & Sunday Briefing)
# ---------------------------------------------------------------------------
def _fetch_day_severe_summary(day_num: int) -> dict[str, Any]:
    """Fetch statewide max Official NWS SPC & Heeler Model severe risk for outlook day 2 or 3."""
    out = {"spc_cat": "NONE", "hlr_lvl": 0, "hlr_sig": 0, "peak_gust_mph": 0}
    try:
        d_resp = http_get_json(f"{API_BASE}/api/severe?day={day_num}", 25)
        ar_pts = [p for p in (d_resp.get("points") or []) if p.get("in_arkansas", True)]
        for p in ar_pts:
            cat = str(p.get("spc_category") or "NONE").upper()
            if SPC_RANK.get(cat, 0) > SPC_RANK.get(out["spc_cat"], 0):
                out["spc_cat"] = cat
            hlr_l = max(
                int(p.get("tornado_intensity") or 0),
                int(p.get("wind_intensity") or 0),
                int(p.get("hail_intensity") or 0),
            )
            hlr_s = max(
                int(p.get("tornado_sig") or 0),
                int(p.get("wind_sig") or 0),
                int(p.get("hail_sig") or 0),
            )
            if hlr_l > out["hlr_lvl"]:
                out["hlr_lvl"] = hlr_l
            if hlr_s > out["hlr_sig"]:
                out["hlr_sig"] = hlr_s
        se = d_resp.get("storm_environment") or {}
        out["peak_gust_mph"] = int(round(float(se.get("peak_gust_mph") or 0)))
    except Exception as exc:
        print(f"[fb-poster] weekend Day {day_num} severe check failed: {exc}", file=sys.stderr)
    return out


def render_weekend_graphic(
    sat_days: dict[str, dict[str, Any]],
    sun_days: dict[str, dict[str, Any]],
    sat_date: dt.date,
    sun_date: dt.date,
    sat_stats: dict[str, Any],
    sun_stats: dict[str, Any],
    wknd_sev: dict[str, Any],
    takeaways: list[str],
    out_path: Path,
) -> Path:
    canvas = Image.new("RGBA", (1200, 750), (10, 15, 28, 255))
    sat_lbl = sat_date.strftime("%b %-d")
    sun_lbl = sun_date.strftime("%b %-d")
    draw_header_footer(
        canvas,
        badge_text="ARKANSAS WEEKEND OUTLOOK",
        badge_color=(29, 78, 216),
        title=f"Weekend Forecast — Sat {sat_lbl} & Sun {sun_lbl}",
        subtitle="Statewide Saturday & Sunday Briefing · 10 Weather Models · 7 Custom Arkansas AI Models",
        footer_right="heelerwn.com",
    )

    map_box = (32, 128, 756, 694)
    d_bg = ImageDraw.Draw(canvas)
    d_bg.rounded_rectangle((30, 126, 758, 696), radius=18, fill=(14, 20, 29, 255), outline=(59, 130, 246, 215), width=2)
    proj = draw_arkansas_base(canvas, map_box, round_bottom=True, radius=16, monochrome=False)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    plot_hubs = [
        ("fayetteville-ar", "Fayetteville", 36.0626, -94.1574, -4, -26),
        ("harrison-ar", "Harrison", 36.2298, -93.1077, 14, 28),
        ("jonesboro-ar", "Jonesboro", 35.8423, -90.7043, -4, -26),
        ("fort-smith-ar", "Fort Smith", 35.3859, -94.3985, -8, 28),
        ("russellville-ar", "Russellville", 35.2784, -93.1338, 2, -28),
        ("beebe-ar", "Beebe", 35.0726, -91.8915, 38, -24),
        ("little-rock-ar", "Little Rock", 34.7465, -92.2896, 12, 26),
        ("hot-springs-ar", "Hot Springs", 34.5037, -93.0552, -32, 28),
        ("pine-bluff-ar", "Pine Bluff", 34.2284, -92.0032, 34, 26),
        ("texarkana-ar", "Texarkana", 33.4418, -94.0377, 18, -26),
        ("el-dorado-ar", "El Dorado", 33.2076, -92.6663, 24, -26),
    ]
    for hid, name, lat, lon, dx, dy in plot_hubs:
        s_d = sat_days.get(hid)
        u_d = sun_days.get(hid)
        if not s_d or not u_d:
            continue
        sat_hi = round((float(s_d["high_min_f"]) + float(s_d.get("high_max_f", s_d["high_min_f"]))) / 2.0)
        sun_hi = round((float(u_d["high_min_f"]) + float(u_d.get("high_max_f", u_d["high_min_f"]))) / 2.0)
        px, py = proj.pt(lon, lat)
        avg_hi = (sat_hi + sun_hi) / 2.0
        color = (251, 191, 36) if avg_hi >= 72 else ((56, 189, 248) if avg_hi <= 48 else (248, 250, 252))
        od.line([(px, py), (px + dx, py + dy)], fill=(148, 163, 184, 165), width=2)
        od.ellipse((px - 4.5, py - 4.5, px + 4.5, py + 4.5), fill=(15, 23, 42, 245), outline=(255, 255, 255, 250), width=2)
        draw_city_pill(
            od,
            px + dx,
            py + dy,
            name,
            f"{sat_hi}° / {sun_hi}°",
            pill_bg=(11, 17, 29, 238),
            val_color=color,
            border_color=(56, 189, 248, 225),
        )

    # Bottom-left clear legend tag in open corner
    f_tag = load_font(12, bold=True)
    tag_txt = "Weekend Highs: Sat / Sun (°F)"
    tb = od.textbbox((0, 0), tag_txt, font=f_tag)
    od.rounded_rectangle((46, 656, 46 + (tb[2] - tb[0]) + 22, 682), radius=8, fill=(10, 16, 28, 228), outline=(56, 189, 248, 225), width=1)
    od.text((57, 662), tag_txt, fill=(125, 211, 252, 255), font=f_tag)

    draw_map_attribution(od, map_box)
    composite_clipped(canvas, overlay, map_box, radius=16, round_bottom=True)

    # Right Weekend Broadcast Panel
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((774, 128, 1168, 694), radius=18, fill=(16, 23, 37), outline=(59, 130, 246), width=2)
    d.line([(798, 130), (1144, 130)], fill=(56, 189, 248), width=3)

    f_hdr = load_font(13, bold=True)
    f_hi = load_font(22, bold=True)
    f_lo = load_font(15, bold=True)
    f_meta = load_font(13, bold=False)
    f_badge = load_font(12, bold=True)
    f_small = load_font(14, bold=False)

    def _draw_day_card(y0: int, day_title: str, stats: dict[str, Any]) -> None:
        d.rounded_rectangle((794, y0, 1148, y0 + 106), radius=12, fill=(22, 32, 50), outline=(58, 78, 110), width=1)
        d.text((808, y0 + 10), day_title, fill=(125, 211, 252), font=f_hdr)
        pop = int(stats["max_pop"])
        pt_word = stats.get("precip_word", "RAIN")
        if pop >= 50:
            p_bg, p_txt = (30, 64, 175), f"{pop}% {pt_word}"
        elif pop >= 20:
            p_bg, p_txt = (14, 116, 144), f"{pop}% {pt_word}"
        else:
            p_bg, p_txt = (20, 83, 45), f"{pop}% DRY"
        pb = d.textbbox((0, 0), p_txt, font=f_badge)
        pw = (pb[2] - pb[0]) + 18
        d.rounded_rectangle((1136 - pw, y0 + 8, 1136, y0 + 30), radius=7, fill=p_bg)
        d.text((1136 - pw + 9, y0 + 12), p_txt, fill=(248, 250, 252), font=f_badge)

        hi_str = f"Highs {stats['hi_min']}°–{stats['hi_max']}°F" if stats["hi_min"] != stats["hi_max"] else f"Highs {stats['hi_min']}°F"
        lo_str = f"Lows {stats['lo_min']}°–{stats['lo_max']}°F" if stats["lo_min"] != stats["lo_max"] else f"Lows {stats['lo_min']}°F"
        d.text((808, y0 + 34), hi_str, fill=(251, 191, 36), font=f_hi)
        d.text((808, y0 + 62), lo_str, fill=(186, 230, 253), font=f_lo)
        sky_line = fit_single_line(d, f"Sky: {stats['cond']} · Sunrise {stats['sunrise']} / Sunset {stats['sunset']}", f_meta, 326)
        d.text((808, y0 + 83), sky_line, fill=(180, 196, 218), font=f_meta)

    _draw_day_card(146, f"SATURDAY · {sat_date.strftime('%B %-d').upper()}", sat_stats)
    _draw_day_card(264, f"SUNDAY · {sun_date.strftime('%B %-d').upper()}", sun_stats)

    # Weekend Safety / Severe Status Chip
    spc_cat = str(wknd_sev.get("spc_cat") or "NONE").upper()
    spc_r = SPC_RANK.get(spc_cat, 0)
    hlr_l = int(wknd_sev.get("hlr_lvl") or 0)
    hlr_s = int(wknd_sev.get("hlr_sig") or 0)
    max_wknd_pop = max(int(sat_stats["max_pop"]), int(sun_stats["max_pop"]))
    min_wknd_lo = min(int(sat_stats["lo_min"]), int(sun_stats["lo_min"]))
    max_wknd_hi = max(int(sat_stats["hi_max"]), int(sun_stats["hi_max"]))
    has_winter = sat_stats.get("has_winter") or sun_stats.get("has_winter")
    if spc_r > 0 or hlr_l > 0:
        chip_bg = (153, 27, 27) if (max(spc_r, hlr_l) >= 2 or hlr_s >= 1) else (146, 64, 14)
        nws_part = f"NWS {SPC_SHORT_LABELS.get(spc_cat, '0/5')}" if spc_r > 0 else "NWS 0/5"
        hlr_part = f"Heeler {heeler_level_label(hlr_l, hlr_s, short=True)}"
        chip_txt = f"WEEKEND SEVERE: {nws_part} · {hlr_part}".upper()
    elif has_winter and max_wknd_pop >= 20:
        chip_bg = (30, 64, 175)
        chip_txt = "WINTER PRECIP POSSIBLE THIS WEEKEND"
    elif max_wknd_pop >= 45:
        chip_bg = (14, 116, 144)
        chip_txt = "NO SEVERE (0/5) · KEEP AN UMBRELLA HANDY"
    elif min_wknd_lo <= 32:
        chip_bg = (22, 78, 99)
        chip_txt = "NO SEVERE (0/5) · CHILLY FREEZING NIGHTS"
    elif max_wknd_hi >= 92:
        chip_bg = (146, 64, 14)
        chip_txt = "NO SEVERE (0/5) · SUMMER HEAT CAUTION"
    else:
        chip_bg = (20, 83, 45)
        chip_txt = "WEEKEND SEVERE RISK: NONE EXPECTED (0/5)"

    f_chip = load_font(12, bold=True)
    d.rounded_rectangle((794, 384, 1148, 418), radius=10, fill=chip_bg)
    d.text((806, 394), fit_single_line(d, chip_txt, f_chip, 328), fill=(248, 250, 252), font=f_chip)

    # Weekend Planning Takeaways
    d.text((794, 436), "WEEKEND PLANNING TAKEAWAYS", fill=(125, 211, 252), font=load_font(13, bold=True))
    y_txt = 462
    for bullet in takeaways[:3]:
        lines = wrap_text(d, f"• {clean_glyphs(bullet)}", f_small, 352, max_lines=3)
        for ln in lines:
            if y_txt > 664:
                break
            d.text((794, y_txt), ln, fill=(214, 224, 238), font=f_small)
            y_txt += 20
        y_txt += 8

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def build_weekend_post(force_preview: bool = False) -> tuple[str, Path, str] | None:
    """Build Friday afternoon Arkansas Weekend Outlook (Saturday & Sunday) post + graphic."""
    now_ct = dt.datetime.now(CT)
    days_until_sat = (5 - now_ct.weekday()) % 7
    if days_until_sat == 0 and not force_preview:
        return None
    if days_until_sat == 0:
        days_until_sat = 7
    sat_date = (now_ct + dt.timedelta(days=days_until_sat)).date()
    sun_date = sat_date + dt.timedelta(days=1)
    sat_iso = sat_date.isoformat()
    sun_iso = sun_date.isoformat()

    def _fetch_hub(hid: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                return http_get_json(f"{API_BASE}/api/home?location={hid}", 50)
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(1.0)
        assert last_exc is not None
        raise last_exc

    hub_data: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_fetch_hub, hid): hid for hid, _, _, _ in REGIONAL_HUBS}
        for fut, hid in futs.items():
            try:
                hub_data[hid] = fut.result()
            except Exception as exc:
                print(f"[fb-poster] weekend hub {hid} fetch failed: {exc}", file=sys.stderr)

    if not hub_data:
        raise RuntimeError("No local /api/home hub data available for weekend outlook")

    sat_days: dict[str, dict[str, Any]] = {}
    sun_days: dict[str, dict[str, Any]] = {}
    for hid, _, _, _ in REGIONAL_HUBS:
        h = hub_data.get(hid)
        if not h:
            continue
        weekly = h.get("weekly") or []
        sd = next((d for d in weekly if str(d.get("date") or "") == sat_iso), None)
        ud = next((d for d in weekly if str(d.get("date") or "") == sun_iso), None)
        if sd and sd.get("high_min_f") is not None and sd.get("low_min_f") is not None:
            sat_days[hid] = sd
        if ud and ud.get("high_min_f") is not None and ud.get("low_min_f") is not None:
            sun_days[hid] = ud

    if len(sat_days) < 7 or len(sun_days) < 7:
        raise RuntimeError(
            f"Insufficient fresh weekend hub forecasts for {sat_iso}/{sun_iso} ({len(sat_days)}/{len(sun_days)})"
        )

    def _agg_day(days_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
        his, los, pops = [], [], []
        ptypes: set[str] = set()
        for dv in days_map.values():
            his.append(round((float(dv["high_min_f"]) + float(dv.get("high_max_f", dv["high_min_f"]))) / 2.0))
            los.append(round((float(dv["low_min_f"]) + float(dv.get("low_max_f", dv["low_min_f"]))) / 2.0))
            pops.append(int(dv.get("precip_chance_pct") or 0))
            pt = str(dv.get("precip_type") or "None").strip()
            if pt and pt.lower() != "none":
                ptypes.add(pt)
        lr_d = days_map.get("little-rock-ar") or next(iter(days_map.values()))
        max_p = max(pops) if pops else 0
        wettest = max(days_map.values(), key=lambda x: int(x.get("precip_chance_pct") or 0), default=lr_d)
        cond = (wettest.get("condition") if max_p >= 45 else lr_d.get("condition")) or "Partly Cloudy"
        has_w = any(any(w in pt.lower() for w in ("snow", "ice", "freez", "sleet")) for pt in ptypes)
        p_word = "WINTER" if has_w else "RAIN"
        return {
            "hi_min": min(his),
            "hi_max": max(his),
            "lo_min": min(los),
            "lo_max": max(los),
            "max_pop": max_p,
            "cond": str(cond),
            "sunrise": str(lr_d.get("sunrise") or "--"),
            "sunset": str(lr_d.get("sunset") or "--"),
            "has_winter": has_w,
            "precip_word": p_word,
        }

    sat_stats = _agg_day(sat_days)
    sun_stats = _agg_day(sun_days)

    d2 = _fetch_day_severe_summary(2)
    d3 = _fetch_day_severe_summary(3)
    best_spc = d2["spc_cat"] if SPC_RANK.get(d2["spc_cat"], 0) >= SPC_RANK.get(d3["spc_cat"], 0) else d3["spc_cat"]
    wknd_sev = {
        "spc_cat": best_spc,
        "hlr_lvl": max(d2["hlr_lvl"], d3["hlr_lvl"]),
        "hlr_sig": max(d2["hlr_sig"], d3["hlr_sig"]),
    }

    # Build crisp grounded graphic takeaways
    takeaways: list[str] = []
    min_pop = min(sat_stats["max_pop"], sun_stats["max_pop"])
    max_pop = max(sat_stats["max_pop"], sun_stats["max_pop"])
    if abs(sat_stats["max_pop"] - sun_stats["max_pop"]) >= 15 and min_pop <= 35:
        drier = "Sunday" if sun_stats["max_pop"] < sat_stats["max_pop"] else "Saturday"
        wetter = "Saturday" if drier == "Sunday" else "Sunday"
        takeaways.append(f"{drier} trends drier ({min_pop}% precip) while {wetter} carries higher rain odds (up to {max_pop}%).")
    elif max_pop >= 40:
        peak_day = "Sunday" if sun_stats["max_pop"] > sat_stats["max_pop"] else "Saturday"
        takeaways.append(f"Rain possible both days (Sat up to {sat_stats['max_pop']}%, Sun up to {sun_stats['max_pop']}%, highest {peak_day}) — pack a rain jacket.")
    else:
        takeaways.append(f"Great outdoor weekend ahead with low rain odds both days (Sat {sat_stats['max_pop']}%, Sun {sun_stats['max_pop']}%).")

    takeaways.append(
        f"Saturday highs reach {sat_stats['hi_min']}°–{sat_stats['hi_max']}°F; Sunday highs settle near {sun_stats['hi_min']}°–{sun_stats['hi_max']}°F statewide."
    )

    if min(sat_stats["lo_min"], sun_stats["lo_min"]) <= 34:
        takeaways.append(
            f"Chilly mornings ({min(sat_stats['lo_min'], sun_stats['lo_min'])}°–{max(sat_stats['lo_max'], sun_stats['lo_max'])}°F lows) — dress in layers for early plans."
        )
    elif max(sat_stats["hi_max"], sun_stats["hi_max"]) >= 90:
        takeaways.append("Warm afternoon heat builds across Arkansas — stay hydrated for lake & outdoor plans.")
    else:
        takeaways.append("Check your exact town hourly rain timing & live 2048px radar anytime at heelerwn.com.")

    sat_low_hub = min(sat_days.items(), key=lambda kv: int(kv[1].get("precip_chance_pct") or 0))
    sat_hi_hub = max(sat_days.items(), key=lambda kv: int(kv[1].get("precip_chance_pct") or 0))
    sun_low_hub = min(sun_days.items(), key=lambda kv: int(kv[1].get("precip_chance_pct") or 0))
    sun_hi_hub = max(sun_days.items(), key=lambda kv: int(kv[1].get("precip_chance_pct") or 0))
    hub_names = {hid: name for hid, name, _, _ in REGIONAL_HUBS}
    hub_regions = {
        "little-rock-ar": "Central AR",
        "beebe-ar": "Central AR",
        "fayetteville-ar": "Northwest AR",
        "harrison-ar": "North Central AR / Ozarks",
        "jonesboro-ar": "Northeast AR",
        "fort-smith-ar": "River Valley",
        "russellville-ar": "River Valley",
        "hot-springs-ar": "Ouachitas",
        "pine-bluff-ar": "Southeast AR",
        "texarkana-ar": "Southwest AR",
        "el-dorado-ar": "South AR",
    }

    facts_lines = [
        f"Weekend: Saturday, {sat_date.strftime('%B %-d')} & Sunday, {sun_date.strftime('%B %-d, %Y')} (Arkansas Statewide)",
        f"Saturday Statewide: Highs {sat_stats['hi_min']}°–{sat_stats['hi_max']}°F / Lows {sat_stats['lo_min']}°–{sat_stats['lo_max']}°F, {sat_stats['cond']}, Rain Odds {int(sat_low_hub[1].get('precip_chance_pct') or 0)}% ({hub_names.get(sat_low_hub[0], '')}) to {int(sat_hi_hub[1].get('precip_chance_pct') or 0)}% ({hub_names.get(sat_hi_hub[0], '')})",
        f"Sunday Statewide: Highs {sun_stats['hi_min']}°–{sun_stats['hi_max']}°F / Lows {sun_stats['lo_min']}°–{sun_stats['lo_max']}°F, {sun_stats['cond']}, Rain Odds {int(sun_low_hub[1].get('precip_chance_pct') or 0)}% ({hub_names.get(sun_low_hub[0], '')}) to {int(sun_hi_hub[1].get('precip_chance_pct') or 0)}% ({hub_names.get(sun_hi_hub[0], '')})",
        f"Weekend Severe Risk (0–5 scale): Official NWS SPC = {SPC_LABELS.get(best_spc, 'Level 0/5 — None')} | Heeler Model = {heeler_level_label(wknd_sev['hlr_lvl'], wknd_sev['hlr_sig'])}",
    ]
    for hid, name, _, _ in REGIONAL_HUBS:
        if hid in sat_days and hid in sun_days:
            s_hi = round((float(sat_days[hid]["high_min_f"]) + float(sat_days[hid].get("high_max_f", sat_days[hid]["high_min_f"]))) / 2.0)
            u_hi = round((float(sun_days[hid]["high_min_f"]) + float(sun_days[hid].get("high_max_f", sun_days[hid]["high_min_f"]))) / 2.0)
            facts_lines.append(
                f"- {name} ({hub_regions.get(hid, 'AR')}): Sat High {s_hi}°F ({sat_days[hid].get('precip_chance_pct', 0)}% precip) · Sun High {u_hi}°F ({sun_days[hid].get('precip_chance_pct', 0)}% precip)"
            )
    facts_lines.append("Required link at end: https://heelerwn.com/")

    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write an engaging, neighborly Friday afternoon Arkansas Weekend Weather Outlook Facebook post for families planning Saturday and Sunday activities or travel. "
        "Include 1 short headline + 3–4 scannable bullets comparing Saturday vs Sunday temps, rain/travel timing, and severe risk, and end with https://heelerwn.com/. "
        "ONLY use verified numbers below and never use snow emojis if precip is rain:\n"
        + "\n".join(facts_lines),
        max_tokens=280,
        post_kind="weekend",
    )
    if not ai_text:
        ai_text = (
            f"Arkansas Weekend Outlook — Sat {sat_date.strftime('%b %-d')} & Sun {sun_date.strftime('%b %-d')}:\n\n"
            f"• Saturday: Highs {sat_stats['hi_min']}°–{sat_stats['hi_max']}°F, Lows {sat_stats['lo_min']}°–{sat_stats['lo_max']}°F ({sat_stats['cond']}, up to {sat_stats['max_pop']}% rain odds).\n"
            f"• Sunday: Highs {sun_stats['hi_min']}°–{sun_stats['hi_max']}°F, Lows {sun_stats['lo_min']}°–{sun_stats['lo_max']}°F ({sun_stats['cond']}, up to {sun_stats['max_pop']}% rain odds).\n"
            f"• Severe Outlook: Official NWS SPC {SPC_SHORT_LABELS.get(best_spc, '0/5 None')} · Heeler Model {heeler_level_label(wknd_sev['hlr_lvl'], wknd_sev['hlr_sig'], short=True)}.\n\n"
            "Check your exact town hourly timing & live 2048px radar (100% free, zero trackers): https://heelerwn.com/"
        )
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nHourly town forecast & live radar: https://heelerwn.com/"

    img_path = render_weekend_graphic(
        sat_days,
        sun_days,
        sat_date,
        sun_date,
        sat_stats,
        sun_stats,
        wknd_sev,
        takeaways,
        PREVIEW_DIR / "fb_weekend_latest.png",
    )
    return ai_text, img_path, sat_iso


def _active_convective_base_date() -> dt.date:
    """Exact SPC convective day anchor (rolls cleanly at 06:00 UTC = midnight CST, matching NOAA SPC & Rust backend)."""
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=6)).date()


def _severe_has_sig_zone(payload_c: dict[str, Any]) -> bool:
    storm_env = payload_c.get("storm_environment") or {}
    if any(bool(h) for h in (storm_env.get("significant_hazards") or [])):
        return True
    ar_pts = [p for p in (payload_c.get("points") or []) if p.get("in_arkansas", True)]
    return any(
        max(int(p.get("tornado_sig") or 0), int(p.get("wind_sig") or 0), int(p.get("hail_sig") or 0)) >= 1
        for p in ar_pts
    )


def compute_severe_coarse_sig(cand: tuple[int, str, dict[str, Any], bool, str]) -> str:
    rank, _sig, payload_c, is_ext_c, mode_lbl = cand
    if is_ext_c:
        spc_p = int(payload_c.get("spc_max_prob_pct") or 0)
        return f"ext:{payload_c.get('date')}:spc{spc_p}"
    day_num = int(payload_c.get("outlook_day") or (3 if "3" in mode_lbl else 2 if "2" in mode_lbl else 1))
    target_d = _active_convective_base_date() + dt.timedelta(days=day_num - 1)
    ar_pts = [p for p in (payload_c.get("points") or []) if p.get("in_arkansas", True)]
    spc_r = max((SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0) for p in ar_pts), default=0)
    sig_flag = 1 if _severe_has_sig_zone(payload_c) else 0
    return f"d{day_num}:{target_d.isoformat()}:spc{spc_r}:r{rank}:s{sig_flag}"


def _last_non_alert_post_ts(state: dict[str, Any]) -> float:
    """Most recent UTC timestamp of any non-alert post (morning, severe, overnight_severe, winter, holiday, weekend, longrange, santa)."""
    best = max(
        float(state.get("last_morning_ts") or 0),
        float(state.get("last_severe_ts") or 0),
        float(state.get("last_overnight_severe_ts") or 0),
        float(state.get("last_winter_ts") or 0),
        float(state.get("last_holiday_ts") or 0),
        float(state.get("last_weekend_ts") or 0),
        float(state.get("last_longrange_ts") or 0),
        float(state.get("last_space_ts") or 0),
    )
    for rec in state.get("recent_posts") or []:
        if rec.get("kind") == "alert":
            continue
        raw_ts = str(rec.get("ts") or "").strip()
        if not raw_ts:
            continue
        try:
            ts_val = dt.datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).timestamp()
            if ts_val > best:
                best = ts_val
        except Exception:
            pass
    return best


def evaluate_severe_candidate() -> tuple[int, str, dict[str, Any], bool, str] | None:
    """Returns (rank, signature, payload, is_extended, mode_label) if severe threshold is met."""
    best: tuple[int, str, dict[str, Any], bool, str] | None = None
    best_key: tuple[int, int, int] | None = None
    for day in (1, 2, 3):
        try:
            s = http_get_json(f"{API_BASE}/api/severe?day={day}", 25)
        except Exception:
            continue
        ar_pts = [p for p in (s.get("points") or []) if p.get("in_arkansas", True)]
        max_rank = max((SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0) for p in ar_pts), default=0)
        max_tor = max((int(p.get("tornado_prob_pct") or 0) for p in ar_pts), default=0)
        max_wh = max((max(int(p.get("wind_prob_pct") or 0), int(p.get("hail_prob_pct") or 0)) for p in ar_pts), default=0)
        max_hlr_lvl = max(
            (max(int(p.get("tornado_intensity") or 0), int(p.get("wind_intensity") or 0), int(p.get("hail_intensity") or 0)) for p in ar_pts),
            default=0,
        )
        any_hlr_sig = any(
            max(int(p.get("tornado_sig") or 0), int(p.get("wind_sig") or 0), int(p.get("hail_sig") or 0)) >= 1
            for p in ar_pts
        )
        hlr_slight_cities = sum(
            1
            for p in ar_pts
            if max(int(p.get("tornado_intensity") or 0), int(p.get("wind_intensity") or 0), int(p.get("hail_intensity") or 0)) >= 2
        )
        # When Official SPC is 0/5 (NONE/TSTM), require either >=2 Arkansas cities at Heeler 2/5+
        # OR a 3/5+ / Sig core so a single isolated border blip never fires a statewide severe outlook post.
        heeler_only_ok = (hlr_slight_cities >= 2) or (max_hlr_lvl >= 3) or any_hlr_sig or (max_tor >= 10) or (max_wh >= 25)
        if max_rank >= 2 or (max_rank >= 1 and (max_hlr_lvl >= 2 or any_hlr_sig or max_tor >= 10 or max_wh >= 25)) or (max_rank == 0 and heeler_only_ok):
            # Keep raw SPC rank distinguishable from Heeler-only triggers so Official SPC Slight (0/1 -> 2) upgrades ALWAYS fire!
            score = max(max_rank, 1)
            sig = f"day{day}:spc{max_rank}:tor{max_tor}:wh{max_wh}"
            cand_key = (score, max_hlr_lvl, -day)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best = (score, sig, s, False, f"Day {day}")

    if best is not None:
        return best

    # Check Days 4-8 extended (pick the highest-probability active day instead of stopping on the first)
    try:
        se = http_get_json(f"{API_BASE}/api/severe/extended", 25)
        best_ext: tuple[tuple[int, int], tuple[int, str, dict[str, Any], bool, str]] | None = None
        for d_item in se.get("days") or []:
            spc_p = int(d_item.get("spc_max_prob_pct") or 0)
            hlr_p = int(d_item.get("heeler_max_prob_pct") or 0)
            if spc_p >= 15 or hlr_p >= 25:
                key = (spc_p, hlr_p)
                ext_rank = 3 if spc_p >= 30 else (2 if spc_p >= 15 else 1)
                sig = f"ext:{d_item.get('date')}:spc{spc_p}:hlr{hlr_p}"
                cand_ext = (ext_rank, sig, d_item, True, str(d_item.get("day_label") or "Days 4–8"))
                if best_ext is None or key > best_ext[0]:
                    best_ext = (key, cand_ext)
        if best_ext is not None:
            return best_ext[1]
    except Exception:
        pass
    return None


def build_severe_post(
    force_preview: bool = False,
    precomputed: tuple[int, str, dict[str, Any], bool, str] | None = None,
) -> tuple[str, Path, int, str] | None:
    cand = precomputed if precomputed is not None else evaluate_severe_candidate()
    if cand is None:
        if not force_preview:
            return None
        s = http_get_json(f"{API_BASE}/api/severe?day=1", 25)
        cand = (0, "preview:day1", s, False, "Day 1")

    rank, sig, payload, is_ext, mode_label = cand
    now_ct = dt.datetime.now(CT)
    if is_ext:
        sig = compute_severe_coarse_sig(cand)
        headline = f"Arkansas Extended Severe Watch — {mode_label}"
        clean_summary = sanitize_public_weather_text(str(payload.get("summary") or ""))
        facts = (
            f"Today's Date: {now_ct.strftime('%A, %B %-d, %Y')} (Central Time)\n"
            f"Extended Target Date: {mode_label} ({payload.get('date', '')}) — ONLY refer to {mode_label}, NEVER call it today!\n"
            f"Official NWS / NOAA SPC Day 4–8 Outlook: {payload.get('spc_status', '')} (max {payload.get('spc_max_prob_pct', 0)}% within 25 miles)\n"
            f"Heeler 3-Center Global Model Ensemble: {payload.get('heeler_max_prob_pct', 0)}% combined peak within 25 miles "
            f"(Euro {payload.get('euro_max_prob_pct', 0)}%, U.S. GFS {payload.get('gfs_max_prob_pct', 0)}%, Canadian {payload.get('gem_max_prob_pct', 0)}% — Model Agreement: {payload.get('model_agreement', '')})\n"
            f"Summary: {clean_summary}\n"
            "IMPORTANT: Compare BOTH the Official NWS SPC outlook AND our Heeler 3-center ensemble (Euro, U.S. GFS, Canadian), note that severe % means chance within 25 miles, and note higher uncertainty past Days 1–3.\n"
            "Required link at end: https://heelerwn.com/severe"
        )
    else:
        day_num = int(payload.get("outlook_day") or (3 if "3" in mode_label else 2 if "2" in mode_label else 1))
        # Compute exact valid convective day weekday/date so LLM NEVER hallucinates the wrong weekday!
        base_ct = _active_convective_base_date()
        target_d = base_ct + dt.timedelta(days=day_num - 1)
        sig = compute_severe_coarse_sig(cand)
        target_label = target_d.strftime("%A, %B %-d, %Y")
        ar_pts = [p for p in (payload.get("points") or []) if p.get("in_arkansas", True)]
        top_cat = max(ar_pts, key=lambda p: SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0), default={}).get("spc_category", "NONE")
        max_tor = max((int(p.get("tornado_prob_pct") or 0) for p in ar_pts), default=0)
        max_wnd = max((int(p.get("wind_prob_pct") or 0) for p in ar_pts), default=0)
        max_hil = max((int(p.get("hail_prob_pct") or 0) for p in ar_pts), default=0)
        max_th = max((int(p.get("thunder_prob_pct") or 0) for p in ar_pts), default=0)
        max_th_tier = _thunder_tier_label(max_th)
        max_tor_lvl = max((int(p.get("tornado_intensity") or 0) for p in ar_pts), default=0)
        max_wnd_lvl = max((int(p.get("wind_intensity") or 0) for p in ar_pts), default=0)
        max_hil_lvl = max((int(p.get("hail_intensity") or 0) for p in ar_pts), default=0)
        max_hlr_lvl = max(max_tor_lvl, max_wnd_lvl, max_hil_lvl)
        tor_sig_n = sum(1 for p in ar_pts if int(p.get("tornado_sig") or 0) >= 1)
        wnd_sig_n = sum(1 for p in ar_pts if int(p.get("wind_sig") or 0) >= 1)
        hil_sig_n = sum(1 for p in ar_pts if int(p.get("hail_sig") or 0) >= 1)
        max_hlr_sig = max(
            (max(int(p.get("tornado_sig") or 0), int(p.get("wind_sig") or 0), int(p.get("hail_sig") or 0)) for p in ar_pts),
            default=0,
        )

        spc_rank_n = SPC_RANK.get(str(top_cat).upper(), 0)
        headline_risk = (
            f"Level {SPC_SHORT_LABELS.get(str(top_cat).upper(), 'Active')} Risk"
            if spc_rank_n >= 1
            else (
                f"Heeler Level {heeler_level_label(max_hlr_lvl, max_hlr_sig, short=True)}"
                if max_hlr_lvl >= 1
                else (
                    f"Heeler {max_th_tier} Thunderstorms ({max_th}%)"
                    if max_th >= 15
                    else f"Heeler Level {heeler_level_label(max_hlr_lvl, max_hlr_sig, short=True)}"
                )
            )
        )
        headline = f"Arkansas {mode_label} ({target_d.strftime('%a, %b %-d')}) Severe Outlook: {headline_risk}"
        # On Day 3, wind_prob_pct holds Combined Severe probability (SPC & Heeler do not split Tor/Wind/Hail on Day 3!)
        if day_num == 3:
            prob_line = (
                f"Heeler Day 3 Model (0–5 scale): {heeler_level_label(max_hlr_lvl, max_hlr_sig)} — "
                f"Peak Combined Severe Probability: {max_wnd}% within 25 miles (all hazards combined, NOT wind-only)"
            )
        else:
            prob_line = (
                f"Heeler Model (0–5 scale): {heeler_level_label(max_hlr_lvl, max_hlr_sig)}\n"
                f"Peak Heeler Probabilities (chance within 25 miles): "
                f"Tornado {max_tor}% ({max_tor_lvl}/5), Damaging Wind {max_wnd}% ({max_wnd_lvl}/5), Large Hail {max_hil}% ({max_hil_lvl}/5)"
            )
            sig_bits = []
            if tor_sig_n:
                sig_bits.append(f"strong tornadoes EF2+ ({tor_sig_n} Arkansas towns)")
            if wnd_sig_n:
                sig_bits.append(f"75+ mph wind gusts ({wnd_sig_n} towns)")
            if hil_sig_n:
                sig_bits.append(f"2+ inch hail ({hil_sig_n} towns)")
            if sig_bits:
                prob_line += "\nHeeler Sig Stronger-Storm Zone Active (cool hatched area on map): " + ", ".join(sig_bits)
        if max_th >= 15:
            prob_line += (
                f"\nHeeler General Thunder / Lightning Scale (separate from 1/5–5/5 severe): "
                f"{max_th_tier} Thunderstorms — up to {max_th}% chance of thunder & lightning within 25 miles"
            )

        extra_lines = []
        storm_env = payload.get("storm_environment") or {}
        sig_haz = [str(h) for h in (storm_env.get("significant_hazards") or []) if h]
        if sig_haz:
            extra_lines.append("Official NWS Stronger-Storm Zone (white dashed outline + inner edge on map): " + ", ".join(sig_haz).replace("Hatched", "").replace("  ", " "))
        if storm_env.get("nocturnal_tornado_risk"):
            extra_lines.append("Overnight / After-Dark Tornado Threat: YES — remind families to have NOAA Weather Radio & Wireless Emergency Alerts loud enough to wake them up.")
        if storm_env.get("hslc_risk"):
            extra_lines.append("Fast-Moving Low-Instability Storm Setup: storms can spin up quickly with little warning time.")
        refs = payload.get("refs_3km") or {}
        uh75_p = int(refs.get("uh75_peak_pct") or 0)
        if day_num in (1, 2) and uh75_p >= 15 and (max_hlr_lvl >= 2 or spc_rank_n >= 1):
            top_c = refs.get("top_city")
            extra_lines.append(
                f"3 km High-Resolution Storm Simulation: up to {uh75_p}% rotating-storm potential"
                + (f" (highest near {top_c})" if top_c else "")
            )
        # Include any currently active NWS Tornado / Severe Thunderstorm Warnings or Watches in Arkansas on Day 1
        active_sev_alerts = []
        active_warning_summary = ""
        if day_num == 1:
            try:
                live_alerts_raw = http_get_json(f"{API_BASE}/api/alerts", 10)
                live_alerts_list = live_alerts_raw if isinstance(live_alerts_raw, list) else (live_alerts_raw.get("alerts") or [])
                for al in live_alerts_list:
                    ev = str(al.get("event") or "").strip()
                    area = str(al.get("area_desc") or al.get("areaDesc") or "").strip()
                    ugcs = [str(u) for u in (al.get("ugc_codes") or [])]
                    is_ar_alert = any(u.startswith("AR") for u in ugcs) or (", AR" in area)
                    if ev in ("Tornado Warning", "Tornado Watch", "Severe Thunderstorm Warning", "Severe Thunderstorm Watch") and is_ar_alert:
                        bits = []
                        if str(al.get("tornado_detection") or "").upper() in ("POSSIBLE", "RADAR INDICATED", "OBSERVED"):
                            td = str(al.get("tornado_detection")).title()
                            bits.append(f"Tornado {td}")
                        if al.get("max_wind_gust"):
                            bits.append(f"{al['max_wind_gust']} gusts")
                        if al.get("max_hail_size"):
                            bits.append(f"{al['max_hail_size']} hail")
                        exp_str = ""
                        raw_exp = str(al.get("expires") or "")
                        if raw_exp:
                            try:
                                exp_dt = dt.datetime.fromisoformat(raw_exp.replace("Z", "+00:00")).astimezone(CT)
                                exp_str = f" until {exp_dt.strftime('%-I:%M %p %Z')}"
                            except Exception:
                                pass
                        detail = f" ({', '.join(bits)})" if bits else ""
                        active_sev_alerts.append(f"{ev}{detail} for {area}{exp_str}")
                if active_sev_alerts:
                    extra_lines.append("Currently Active Official NWS Warnings/Watches in AR: " + "; ".join(active_sev_alerts[:3]))
                    active_warning_summary = (
                        f"Active NWS {active_sev_alerts[0]}. "
                        f"Official NWS SPC keeps Arkansas in {SPC_LABELS.get(str(top_cat).upper(), top_cat)}, "
                        f"while Heeler flags a localized {heeler_level_label(max_hlr_lvl, max_hlr_sig, short=False)} "
                        f"({max_tor}% tornado, {max_wnd}% wind, {max_hil}% hail within 25 mi) in the highlighted zone."
                    )
            except Exception:
                pass
        # Include highest-risk Arkansas cities so the caption explicitly highlights the affected region!
        top_ar_cities = sorted(
            [
                p
                for p in ar_pts
                if max(
                    int(p.get("tornado_intensity") or 0),
                    int(p.get("wind_intensity") or 0),
                    int(p.get("hail_intensity") or 0),
                    SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0),
                )
                >= 1
            ],
            key=lambda p: (
                max(
                    int(p.get("tornado_intensity") or 0),
                    int(p.get("wind_intensity") or 0),
                    int(p.get("hail_intensity") or 0),
                    SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0),
                ),
                max(int(p.get("tornado_prob_pct") or 0), int(p.get("wind_prob_pct") or 0), int(p.get("hail_prob_pct") or 0)),
            ),
            reverse=True,
        )
        if top_ar_cities:
            extra_lines.append("Most-Affected Arkansas Areas: " + ", ".join(str(p.get("name") or "") for p in top_ar_cities[:5]))
        extra_block = ("\n".join(extra_lines) + "\n") if extra_lines else ""

        raw_disc = active_warning_summary or sanitize_public_weather_text(str(payload.get("ai_discussion") or "").strip())
        if len(raw_disc) > 650:
            cut = raw_disc[:650]
            end_p = max(cut.rfind("."), cut.rfind("!"))
            raw_disc = cut[: end_p + 1] if end_p > 120 else cut.rsplit(" ", 1)[0] + "."
        if active_warning_summary:
            payload = dict(payload)
            payload["_active_ar_warning_summary"] = active_warning_summary
        warning_rule = (
            "ACTIVE WARNING RULE: Official NWS has an active warning right now in Arkansas — explicitly highlight those counties, hazards, and expiration time, and DO NOT claim conditions are completely quiet or that severe weather is impossible!\n"
            if active_sev_alerts
            else ""
        )
        facts = (
            f"Today's Date: {now_ct.strftime('%A, %B %-d, %Y')} (Central Time)\n"
            f"Outlook Target: {mode_label} — Valid {target_label} (STRICT RULE: Refer ONLY to {target_d.strftime('%A, %b %-d')}!)\n"
            f"Official NWS SPC Category in AR (0–5 scale): {SPC_LABELS.get(str(top_cat).upper(), top_cat)}\n"
            f"{prob_line}\n"
            f"{extra_block}"
            f"{warning_rule}"
            f"Forecaster Discussion: {raw_disc}\n"
            "IMPORTANT: Clearly compare Official NWS SPC and Heeler Model on the 0–5 scale, explicitly state that % means chance within 25 miles, and use plain Arkansas English.\n"
            "Required link at end: https://heelerwn.com/severe"
        )

    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write an Arkansas Severe Weather Outlook Facebook post from these exact facts:\n" + facts,
        post_kind="severe",
    )
    if not ai_text:
        ai_text = f"⚠️ {headline}\n\nTrack town-by-town 0–5 risk levels, Official NWS SPC outlooks, and live radar: https://heelerwn.com/severe"
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nFull severe maps & live radar: https://heelerwn.com/severe"

    img_path = render_severe_graphic(payload, mode_label, headline, is_ext, PREVIEW_DIR / "fb_severe_latest.png")
    return ai_text, img_path, rank, sig


def evaluate_overnight_severe_candidate() -> tuple[int, str, dict[str, Any], list[str]] | None:
    """Returns (rank, target_date_iso, day1_payload, regional_timing_lines) when an active overnight severe threat exists tonight."""
    try:
        s = http_get_json(f"{API_BASE}/api/severe?day=1", 25)
    except Exception:
        return None
    ar_pts = [p for p in (s.get("points") or []) if p.get("in_arkansas", True)]
    if not ar_pts:
        return None

    overnight_pts = [
        p
        for p in ar_pts
        if max(
            int(p.get("tornado_intensity") or 0),
            int(p.get("wind_intensity") or 0),
            int(p.get("hail_intensity") or 0),
            SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0),
        )
        >= 1
        and _is_overnight_window(p.get("arrival_time"), p.get("end_time"))
    ]
    if len(overnight_pts) < 2:
        return None

    max_spc_rank = max((SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0) for p in overnight_pts), default=0)
    max_tor = max((int(p.get("tornado_prob_pct") or 0) for p in overnight_pts), default=0)
    max_wnd = max((int(p.get("wind_prob_pct") or 0) for p in overnight_pts), default=0)
    max_hlr_lvl = max(
        (max(int(p.get("tornado_intensity") or 0), int(p.get("wind_intensity") or 0), int(p.get("hail_intensity") or 0)) for p in overnight_pts),
        default=0,
    )
    any_sig = _severe_has_sig_zone(s)
    storm_env = s.get("storm_environment") or {}
    nocturnal_tor = bool(storm_env.get("nocturnal_tornado_risk"))

    # Trigger for any genuine overnight severe/tornado threat (SPC Slight+, Heeler 2/5+, Sig zone, nocturnal tornado flag, or >=2% overnight tornado / >=10% wind)
    if not (max_spc_rank >= 2 or max_hlr_lvl >= 2 or any_sig or nocturnal_tor or max_tor >= 2 or max_wnd >= 10):
        return None

    target_d_iso = _active_convective_base_date().isoformat()
    timing_lines = _summarize_overnight_regional_timing(ar_pts)
    rank = max(max_spc_rank, max_hlr_lvl, 1)
    return rank, target_d_iso, s, timing_lines


def build_overnight_severe_post(
    force_preview: bool = False,
    precomputed: tuple[int, str, dict[str, Any], list[str]] | None = None,
) -> tuple[str, Path, int, str] | None:
    cand = precomputed if precomputed is not None else evaluate_overnight_severe_candidate()
    if cand is None:
        if not force_preview:
            return None
        s = http_get_json(f"{API_BASE}/api/severe?day=1", 25)
        ar_pts_fb = [p for p in (s.get("points") or []) if p.get("in_arkansas", True)]
        target_d_iso = _active_convective_base_date().isoformat()
        cand = (0, target_d_iso, s, _summarize_overnight_regional_timing(ar_pts_fb))

    rank, target_d_iso, payload, timing_lines = cand
    now_ct = dt.datetime.now(CT)
    target_d = dt.date.fromisoformat(target_d_iso)
    ar_pts = [p for p in (payload.get("points") or []) if p.get("in_arkansas", True)]
    top_cat = max(ar_pts, key=lambda p: SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0), default={}).get("spc_category", "NONE")
    max_tor = max((int(p.get("tornado_prob_pct") or 0) for p in ar_pts), default=0)
    max_wnd = max((int(p.get("wind_prob_pct") or 0) for p in ar_pts), default=0)
    max_hil = max((int(p.get("hail_prob_pct") or 0) for p in ar_pts), default=0)
    max_tor_lvl = max((int(p.get("tornado_intensity") or 0) for p in ar_pts), default=0)
    max_wnd_lvl = max((int(p.get("wind_intensity") or 0) for p in ar_pts), default=0)
    max_hil_lvl = max((int(p.get("hail_intensity") or 0) for p in ar_pts), default=0)
    max_hlr_lvl = max(max_tor_lvl, max_wnd_lvl, max_hil_lvl)
    tor_sig_n = sum(1 for p in ar_pts if int(p.get("tornado_sig") or 0) >= 1)
    wnd_sig_n = sum(1 for p in ar_pts if int(p.get("wind_sig") or 0) >= 1)
    hil_sig_n = sum(1 for p in ar_pts if int(p.get("hail_sig") or 0) >= 1)
    max_hlr_sig = max(
        (max(int(p.get("tornado_sig") or 0), int(p.get("wind_sig") or 0), int(p.get("hail_sig") or 0)) for p in ar_pts),
        default=0,
    )

    spc_rank_n = SPC_RANK.get(str(top_cat).upper(), 0)
    headline_risk = (
        f"Level {SPC_SHORT_LABELS.get(str(top_cat).upper(), 'Active')} Risk"
        if spc_rank_n >= 1
        else f"Heeler Level {heeler_level_label(max_hlr_lvl, max_hlr_sig, short=True)}"
    )
    headline = f"Arkansas Overnight Severe Outlook ({target_d.strftime('%a Night, %b %-d')}): {headline_risk}"

    prob_line = (
        f"Heeler Model (0–5 scale): {heeler_level_label(max_hlr_lvl, max_hlr_sig)}\n"
        f"Peak Heeler Probabilities Tonight (chance within 25 miles): "
        f"Tornado {max_tor}% ({max_tor_lvl}/5), Damaging Wind {max_wnd}% ({max_wnd_lvl}/5), Large Hail {max_hil}% ({max_hil_lvl}/5)"
    )
    sig_bits = []
    if tor_sig_n:
        sig_bits.append(f"strong tornadoes EF2+ ({tor_sig_n} Arkansas towns)")
    if wnd_sig_n:
        sig_bits.append(f"75+ mph wind gusts ({wnd_sig_n} towns)")
    if hil_sig_n:
        sig_bits.append(f"2+ inch hail ({hil_sig_n} towns)")
    if sig_bits:
        prob_line += "\nHeeler Sig Stronger-Storm Zone Active (hatched area on map): " + ", ".join(sig_bits)

    extra_lines = []
    storm_env = payload.get("storm_environment") or {}
    sig_haz = [str(h) for h in (storm_env.get("significant_hazards") or []) if h]
    if sig_haz:
        extra_lines.append(
            "Official NWS Stronger-Storm Zone (white dashed outline + inner edge on map): "
            + ", ".join(sig_haz).replace("Hatched", "").replace("  ", " ")
        )
    if storm_env.get("hslc_risk"):
        extra_lines.append("Fast-Moving After-Dark Storm Setup: spin-ups and damaging gusts can develop rapidly with little warning time.")
    refs = payload.get("refs_3km") or {}
    uh75_p = int(refs.get("uh75_peak_pct") or 0)
    if uh75_p >= 10:
        top_c = refs.get("top_city")
        extra_lines.append(
            f"3 km High-Resolution Storm Simulation: up to {uh75_p}% rotating-storm potential"
            + (f" (highest near {top_c})" if top_c else "")
        )
    timing_block = (
        "Projected Overnight Storm Timing Across Arkansas (West to East, Central Time):\n"
        + "\n".join(f"- {tl}" for tl in timing_lines)
        + "\n"
        if timing_lines
        else ""
    )
    extra_block = ("\n".join(extra_lines) + "\n") if extra_lines else ""

    raw_disc = sanitize_public_weather_text(str(payload.get("ai_discussion") or "").strip())
    if len(raw_disc) > 550:
        cut = raw_disc[:550]
        end_p = max(cut.rfind("."), cut.rfind("!"))
        raw_disc = cut[: end_p + 1] if end_p > 120 else cut.rsplit(" ", 1)[0] + "."

    facts = (
        f"Category: OVERNIGHT SEVERE OUTLOOK (Before-Bed Arkansas Safety Briefing)\n"
        f"Tonight: {target_d.strftime('%A Night, %B %-d, %Y')} (Issued {now_ct.strftime('%-I:%M %p %Z')})\n"
        f"Official NWS SPC Category in AR (0–5 scale): {SPC_LABELS.get(str(top_cat).upper(), top_cat)}\n"
        f"{prob_line}\n"
        f"{timing_block}"
        f"{extra_block}"
        f"Forecaster Discussion: {raw_disc}\n"
        "IMPORTANT: Focus specifically on TONIGHT'S OVERNIGHT severe weather threat while Arkansans sleep. "
        "Include: (1) Official NWS SPC vs. Heeler Model on the 0–5 scale + Stronger-Storm Zones & 25-mile chance note, "
        "(2) Clear West-to-East overnight arrival timing from the provided hours ONLY, and "
        "(3) A calm, clear before-bed safety reminder (keep NOAA Weather Radio on, make sure phone Wireless Emergency Alerts bypass Do Not Disturb / Silent mode, charge your phone, and know your sturdy interior shelter).\n"
        "Required link at end: https://heelerwn.com/severe"
    )

    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write an Arkansas Overnight Severe Outlook Facebook post from these exact facts:\n" + facts,
        post_kind="overnight_severe",
    )
    if not ai_text:
        t_fallback = ("\n• Timing: " + " | ".join(timing_lines[:3])) if timing_lines else ""
        ai_text = (
            f"🌙 {headline}\n\n"
            f"• Official NWS SPC: {SPC_LABELS.get(str(top_cat).upper(), str(top_cat))} | Heeler Model: {heeler_level_label(max_hlr_lvl, max_hlr_sig)} "
            f"(Tornado {max_tor}%, Wind {max_wnd}%, Hail {max_hil}% chance within 25 miles).{t_fallback}\n"
            "• Before Bed: Keep a NOAA Weather Radio nearby, verify Wireless Emergency Alerts can wake you up past Do Not Disturb, charge your phone, and review your interior shelter plan.\n\n"
            "Live radar, county warnings & exact town arrival times: https://heelerwn.com/severe"
        )
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nLive radar & town overnight timing: https://heelerwn.com/severe"

    img_path = render_severe_graphic(
        payload,
        "Tonight",
        headline,
        False,
        PREVIEW_DIR / "fb_overnight_severe_latest.png",
        is_overnight=True,
    )
    return ai_text, img_path, rank, target_d_iso


def _parse_alert_iso_ts(raw: Any) -> float:
    s = str(raw or "").strip()
    if not s:
        return 0.0
    try:
        parsed = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=CT)
        return parsed.timestamp()
    except Exception:
        return 0.0


def _extract_watch_dedupe_info(alert: dict[str, Any]) -> dict[str, Any]:
    """Extracts canonical Arkansas county GEOIDs, watch expiration timestamp, and PDS flag
    so routine NWS Watch updates / out-of-state trims never trigger duplicate Facebook posts."""
    scope = _filter_watch_to_ar_and_border(alert)
    f_alert = scope["filtered_alert"]
    feats, _, _ = _extract_alert_county_features(f_alert, ar_and_border_only=True)
    ar_keys: set[str] = set()
    for feat in feats:
        props = feat.get("properties") or {}
        st = str(props.get("STATE") or "").zfill(2)
        cty = str(props.get("COUNTY") or "").zfill(3)
        if st == "05":
            ar_keys.add(f"{st}{cty}")
    if not ar_keys:
        for code in f_alert.get("ugc_codes") or []:
            c = str(code or "").strip().upper()
            if c.startswith("AR"):
                ar_keys.add(c)
    if not ar_keys:
        for seg in str(scope["filtered_area_desc"] or "").split(";"):
            seg_c = re.sub(r"\([^)]*\)", "", seg).strip()
            parts = [p.strip() for p in seg_c.split(",") if p.strip()]
            if len(parts) >= 2 and parts[-1].upper().startswith("AR"):
                k = _compact_county_key(parts[0])
                if k:
                    ar_keys.add(f"AR:{k}")
    return {
        "ar_geoids": sorted(ar_keys),
        "expires_ts": _parse_alert_iso_ts(alert.get("expires")),
        "is_pds": bool(alert.get("is_pds")),
        "sender": str(alert.get("sender_name") or ""),
    }


def _is_duplicate_tornado_watch(
    alert: dict[str, Any],
    state: dict[str, Any],
    now_ts: float,
) -> tuple[bool, str]:
    """Returns (True, reason) if every Arkansas county in this Tornado Watch is already covered
    by an active posted Tornado Watch with no >=30 min expiration extension and no PDS upgrade."""
    cur = _extract_watch_dedupe_info(alert)
    cur_ar = set(cur["ar_geoids"])
    if not cur_ar:
        return False, "no_ar_keys"
    cur_exp = float(cur["expires_ts"])
    cur_pds = bool(cur["is_pds"])

    covered_ar: set[str] = set()
    for prev in state.get("posted_tornado_watches") or []:
        if not isinstance(prev, dict):
            continue
        prev_posted = float(prev.get("posted_ts", 0))
        if now_ts - prev_posted > 12 * 3600:
            continue
        prev_exp = float(prev.get("expires_ts", 0))
        if prev_exp > 0 and now_ts >= prev_exp:
            continue
        # If the watch was extended by >=30 minutes, treat as a real update worth posting
        if cur_exp > 0 and prev_exp > 0 and cur_exp >= prev_exp + 30 * 60:
            continue
        # If the watch upgraded from standard to PDS, always post the upgrade
        if cur_pds and not bool(prev.get("is_pds")):
            continue
        covered_ar.update(str(k) for k in (prev.get("ar_geoids") or []))

    if cur_ar.issubset(covered_ar):
        return True, f"all {len(cur_ar)} AR counties already covered by active posted watch"
    return False, f"{len(cur_ar - covered_ar)} new AR counties"


def _record_posted_tornado_watch(
    state: dict[str, Any],
    alert: dict[str, Any],
    now_ts: float,
    aid: str = "",
) -> None:
    info = _extract_watch_dedupe_info(alert)
    if not info["ar_geoids"]:
        return
    watches = state.setdefault("posted_tornado_watches", [])
    entry = {
        "aid": aid,
        "posted_ts": now_ts,
        "expires_ts": info["expires_ts"],
        "is_pds": info["is_pds"],
        "sender": info["sender"],
        "ar_geoids": info["ar_geoids"],
    }
    watches.append(entry)


def is_high_impact_ar_alert(alert: dict[str, Any]) -> bool:
    area = str(alert.get("area_desc") or "")
    sender = str(alert.get("sender_name") or "")
    ugcs = alert.get("ugc_codes") or []
    # Match Arkansas explicitly, Little Rock WFO (including IEM Backup Mirror "NWS LZK"), or ARC/ARZ UGC codes!
    ar_match = (
        ", AR" in area
        or area.endswith(" AR")
        or "Arkansas" in area
        or "Little Rock AR" in sender
        or "NWS LZK" in sender
        or "NWS LZK" in area
        or any(isinstance(u, str) and u.upper().startswith("AR") for u in ugcs)
    )
    if not ar_match:
        return False

    # Reject already-expired alerts from stale caches
    exp_raw = str(alert.get("expires") or "").strip()
    if exp_raw:
        try:
            exp_dt = dt.datetime.fromisoformat(exp_raw.replace("Z", "+00:00"))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=CT)
            if exp_dt <= dt.datetime.now(dt.timezone.utc):
                return False
        except Exception:
            pass

    ev = str(alert.get("event") or "").lower()
    dmg = str(alert.get("damage_threat") or "").upper()
    if alert.get("is_emergency") or alert.get("is_pds"):
        return True
    if "tornado warning" in ev or "tornado watch" in ev:
        return True
    if "severe thunderstorm warning" in ev and dmg in ("DESTRUCTIVE", "CONSIDERABLE"):
        return True
    if "flash flood warning" in ev and dmg in ("CATASTROPHIC", "CONSIDERABLE"):
        return True
    if any(k in ev for k in ("ice storm warning", "blizzard warning", "winter storm warning")):
        return True
    return False


def build_alert_post(alert: dict[str, Any]) -> tuple[str, Path]:
    ev = str(alert.get("event") or "Severe Weather Warning")
    ev_lower = ev.lower()
    is_watch = "watch" in ev_lower
    is_tor_watch = "tornado watch" in ev_lower
    watch_scope = _filter_watch_to_ar_and_border(alert) if is_tor_watch else None
    post_area_desc = watch_scope["filtered_area_desc"] if watch_scope is not None else str(alert.get("area_desc") or "Arkansas")

    exp_ct = format_ct_timestamp(alert.get("expires")) or "See official NWS alert"
    pds_note = "Particularly Dangerous Situation (PDS): YES — explain that PDS means a Particularly Dangerous Situation.\n" if alert.get("is_pds") else ""
    action_rule = (
        "Alert Type: WATCH — explain that a WATCH means conditions are favorable (be prepared, keep NOAA Weather Radio & phone alerts ready, know your shelter spot; do NOT say 'take cover immediately' unless a Warning is issued). ONLY list counties from the filtered Arkansas & directly bordering counties list below — do not mention distant interior out-of-state counties.\n"
        if is_tor_watch
        else (
            "Alert Type: WATCH — explain that a WATCH means conditions are favorable (be prepared, keep NOAA Weather Radio & phone alerts ready, know your shelter spot; do NOT say 'take cover immediately' unless a Warning is issued).\n"
            if is_watch
            else "Alert Type: WARNING — imminent threat; put immediate shelter action FIRST and remind readers to follow official National Weather Service warnings and NOAA Weather Radio.\n"
        )
    )
    area_label = "Affected Areas (Arkansas & Directly Bordering Counties Only)" if is_tor_watch else "Affected Areas"
    facts = (
        f"Event: {ev}\n"
        f"{pds_note}"
        f"{action_rule}"
        f"Headline: {alert.get('headline', '')}\n"
        f"{area_label}: {post_area_desc}\n"
        f"Tornado Detection: {format_alert_detection(alert.get('tornado_detection')) or 'N/A'}\n"
        f"Damage Threat: {format_alert_threat(alert.get('damage_threat')) or 'Standard'}\n"
        f"Max Wind / Hail: {alert.get('max_wind_gust', 'N/A')} / {alert.get('max_hail_size', 'N/A')}\n"
        f"Storm Motion: Moving {alert.get('storm_motion', 'N/A')}\n"
        f"Expires (Central Time): {exp_ct}\n"
        f"Safety Instruction: {str(alert.get('instruction') or '')[:260]}\n"
        "Required link at end: https://heelerwn.com/"
    )
    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write an urgent, plain-English Arkansas weather alert Facebook post from these exact official NWS facts:\n" + facts,
        max_tokens=240,
        post_kind="alert",
    )
    if not ai_text:
        icon = "⚠️" if is_watch else "🚨"
        fb_action = (
            "Stay weather-aware, keep NOAA Weather Radio and phone alerts ready, and know your lowest-floor interior shelter."
            if is_watch
            else "Take shelter immediately and follow official National Weather Service warnings."
        )
        ai_text = (
            f"{icon} {ev.upper()} — {post_area_desc}\n"
            f"{alert.get('headline', '')}\n"
            f"{str(alert.get('instruction') or fb_action)[:220]}\n\n"
            "Live radar & county alerts: https://heelerwn.com/"
        )
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nLive radar & alerts: https://heelerwn.com/"

    # Deterministically include the AR + directly bordering county coverage disclaimer on every Tornado Watch post
    if watch_scope is not None:
        disc_cap = watch_scope["disclaimer_caption"]
        if "coverage note:" not in ai_text.lower() and "weather.gov" not in ai_text.lower():
            m_url = re.search(r"(\n+[^\n]*https?://heelerwn\.com[^\n]*)$", ai_text.strip())
            if m_url:
                ai_text = ai_text.strip()[: m_url.start()].rstrip() + f"\n\n{disc_cap}" + m_url.group(1)
            else:
                ai_text = ai_text.rstrip() + f"\n\n{disc_cap}"

    img_path = render_alert_graphic(alert, PREVIEW_DIR / "fb_alert_latest.png")
    return ai_text, img_path


def evaluate_winter_candidate(force_preview: bool = False) -> dict[str, Any] | None:
    """Evaluate Arkansas-only snow, freezing rain (glaze ice), and Official NOAA WSSI impacts across 3d (and 7d fallback).
    Returns rich dict with rank (0..3) and signature, or None when rank == 0 and force_preview is False."""
    def _fetch_window(tf: str) -> tuple[dict[str, Any], dict[str, Any], float, float, float, float, float, float]:
        snow_d = http_get_json(f"{API_BASE}/api/precip?timeframe={tf}&precip_type=snow", 30)
        ice_d = http_get_json(f"{API_BASE}/api/precip?timeframe={tf}&precip_type=ice", 30)
        ar_snow = [p for p in (snow_d.get("points") or []) if p.get("in_arkansas", True)]
        ar_ice = [p for p in (ice_d.get("points") or []) if p.get("in_arkansas", True)]
        s_peak_pt = max(ar_snow, key=lambda p: float(p.get("most_likely_max_in") or 0.0), default={})
        i_peak_pt = max(ar_ice, key=lambda p: float(p.get("most_likely_max_in") or 0.0), default={})
        s_lo = float(s_peak_pt.get("most_likely_min_in") or 0.0)
        s_hi = float(s_peak_pt.get("most_likely_max_in") or 0.0)
        s_wc = max((float(p.get("worst_case_max_in") or 0.0) for p in ar_snow), default=0.0)
        i_lo = float(i_peak_pt.get("most_likely_min_in") or 0.0)
        i_hi = float(i_peak_pt.get("most_likely_max_in") or 0.0)
        i_wc = max((float(p.get("worst_case_max_in") or 0.0) for p in ar_ice), default=0.0)
        return snow_d, ice_d, s_lo, s_hi, s_wc, i_lo, i_hi, i_wc

    def _score_window(s_hi: float, s_wc: float, i_hi: float, i_wc: float, w_rank: int) -> int:
        if i_hi >= 0.20 or i_wc >= 0.35 or s_hi >= 4.0 or w_rank >= 4:
            return 3
        if i_hi >= 0.08 or i_wc >= 0.15 or s_hi >= 1.5 or s_wc >= 3.0 or w_rank >= 3:
            return 2
        if s_hi >= 0.5 or i_hi >= 0.02 or w_rank >= 2:
            return 1
        return 0

    best_wssi: dict[str, Any] = {}
    best_wssi_rank = 0
    best_wssi_impact = "NONE"
    for wday in (1, 2, 3):
        try:
            wd = http_get_json(f"{API_BASE}/api/wssi?day={wday}", 15)
            imp = str(wd.get("max_impact") or "NONE").strip()
            r_w = _WSSI_RANK_MAP.get(imp.lower(), 0)
            if r_w > best_wssi_rank:
                best_wssi_rank = r_w
                best_wssi_impact = imp
                best_wssi = wd
        except Exception:
            continue

    tf = "3d"
    snow_d, ice_d, s_lo, s_hi, s_wc, i_lo, i_hi, i_wc = _fetch_window("3d")
    rank = _score_window(s_hi, s_wc, i_hi, i_wc, best_wssi_rank)

    # If 72h is quiet, check 7-day window so an approaching Day 4–6 Arkansas winter storm still triggers early heads-up
    if rank == 0:
        try:
            s7, i7, s7_lo, s7_hi, s7_wc, i7_lo, i7_hi, i7_wc = _fetch_window("7d")
            r7 = _score_window(s7_hi, s7_wc, i7_hi, i7_wc, 0)
            if r7 > 0 or (force_preview and (s7_hi > s_hi or i7_hi > i_hi)):
                tf = "7d"
                snow_d, ice_d = s7, i7
                s_lo, s_hi, s_wc = s7_lo, s7_hi, s7_wc
                i_lo, i_hi, i_wc = i7_lo, i7_hi, i7_wc
                rank = r7
        except Exception:
            pass

    if rank == 0 and not force_preview:
        return None

    is_ice_map = (i_hi >= 0.10) or (i_hi >= 0.03 and s_hi < 1.0)
    snow_bucket = 4 if s_hi >= 6.0 else (3 if s_hi >= 3.0 else (2 if s_hi >= 1.5 else (1 if s_hi >= 0.5 else 0)))
    ice_bucket = 3 if i_hi >= 0.25 else (2 if i_hi >= 0.10 else (1 if i_hi >= 0.02 else 0))
    hazard_mode = "ice" if is_ice_map else ("mix" if (i_hi >= 0.02 and s_hi >= 0.5) else "snow")
    sig = f"{tf}:{hazard_mode}:r{rank}:s{snow_bucket}:i{ice_bucket}:w{best_wssi_rank}"

    return {
        "timeframe": tf,
        "rank": rank,
        "sig": sig,
        "is_ice_map": is_ice_map,
        "snow_data": snow_d,
        "ice_data": ice_d,
        "wssi_data": best_wssi,
        "wssi_rank": best_wssi_rank,
        "wssi_max_impact": best_wssi_impact,
        "ar_snow_likely_min": s_lo,
        "ar_snow_likely_max": s_hi,
        "ar_snow_worst_max": s_wc,
        "ar_ice_likely_min": i_lo,
        "ar_ice_likely_max": i_hi,
        "ar_ice_worst_max": i_wc,
    }


def build_winter_post(
    force_preview: bool = False,
    precomputed: dict[str, Any] | None = None,
) -> tuple[str, Path, int, str] | None:
    winter = precomputed if precomputed is not None else evaluate_winter_candidate(force_preview=force_preview)
    if winter is None:
        return None

    tf = str(winter["timeframe"])
    tf_label = "next 24 hours" if tf == "1d" else ("next 72 hours (3 days)" if tf == "3d" else "next 7 days")
    s_lo, s_hi, s_wc = winter["ar_snow_likely_min"], winter["ar_snow_likely_max"], winter["ar_snow_worst_max"]
    i_lo, i_hi, i_wc = winter["ar_ice_likely_min"], winter["ar_ice_likely_max"], winter["ar_ice_worst_max"]
    wssi_imp = str(winter.get("wssi_max_impact") or "NONE")
    wssi_rank = int(winter.get("wssi_rank") or 0)

    snow_pts = [p for p in ((winter.get("snow_data") or {}).get("points") or []) if p.get("in_arkansas", True)]
    ice_pts = [p for p in ((winter.get("ice_data") or {}).get("points") or []) if p.get("in_arkansas", True)]
    snow_top = sorted(snow_pts, key=lambda p: float(p.get("most_likely_max_in") or 0.0), reverse=True)[:5]
    ice_top = sorted(ice_pts, key=lambda p: float(p.get("most_likely_max_in") or 0.0), reverse=True)[:5]

    snow_cities_txt = ", ".join(
        f"{p.get('name')} ({_fmt_in_range(float(p.get('most_likely_min_in') or 0), float(p.get('most_likely_max_in') or 0))})"
        for p in snow_top
        if float(p.get("most_likely_max_in") or 0.0) >= 0.1
    ) or "None (all <0.1\")"
    ice_cities_txt = ", ".join(
        f"{p.get('name')} ({_fmt_in_range(float(p.get('most_likely_min_in') or 0), float(p.get('most_likely_max_in') or 0), True)})"
        for p in ice_top
        if float(p.get("most_likely_max_in") or 0.0) >= 0.01
    ) or "None"

    ice_power_note = (
        "CRITICAL: Freezing rain reaches or exceeds the 0.25-inch Arkansas power-outage & tree-damage threshold — emphasize charging devices, preparing for possible power outages, and avoiding travel.\n"
        if (i_hi >= 0.25 or i_wc >= 0.35)
        else ""
    )
    facts = (
        f"Forecast Window: {tf_label}\n"
        f"Arkansas Peak Snowfall (Most Likely): {_fmt_in_range(s_lo, s_hi)} | High-End (Worst-Case): {s_wc:.1f}\"\n"
        f"Top Arkansas Snow Towns: {snow_cities_txt}\n"
        f"Arkansas Peak Freezing Rain / Glaze Ice (Most Likely): {_fmt_in_range(i_lo, i_hi, True)} | High-End (Worst-Case): {i_wc:.2f}\"\n"
        f"Top Arkansas Ice Towns: {ice_cities_txt}\n"
        f"Official NOAA WPC Winter Storm Severity Index (WSSI): {wssi_imp if wssi_rank >= 2 else 'None Active'}\n"
        f"{ice_power_note}"
        "Source Guidance: Heeler 10-Model Ensemble + 20-Year Arkansas Winter Ice AI + Official NOAA WSSI.\n"
        "Rules: Plain-English Arkansas winter briefing for everyday residents (no model acronyms or raw meteorological jargon). Distinguish Most Likely totals from High-End worst-case amounts honestly, call out Ozark/Ouachita elevation or bridge/overpass impacts where relevant, remind readers to follow official National Weather Service warnings for travel/life safety, and end with https://heelerwn.com/precip"
    )
    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write a clear, helpful Arkansas Winter Weather Forecast Facebook post from these verified facts:\n" + facts,
        max_tokens=300,
        post_kind="winter",
    )
    if not ai_text:
        hdr_icon = "🧊" if (i_hi >= 0.05 or i_wc >= 0.15) else "❄️"
        lines = [f"{hdr_icon} Arkansas Winter Weather Forecast ({tf_label})"]
        if s_hi >= 0.1:
            lines.append(f"• Snowfall: {_fmt_in_range(s_lo, s_hi)} most likely in peak areas (high-end up to {s_wc:.1f}\") — highest near {snow_cities_txt}.")
        else:
            lines.append("• Snowfall: No significant snow accumulation currently expected across Arkansas.")
        if i_hi >= 0.01:
            extra = " (near/above the 0.25\" power-outage threshold!)" if (i_hi >= 0.25 or i_wc >= 0.35) else ""
            lines.append(f"• Freezing Rain / Ice: {_fmt_in_range(i_lo, i_hi, True)} most likely (high-end {i_wc:.2f}\"){extra} — focus near {ice_cities_txt}.")
        else:
            lines.append("• Freezing Rain / Ice: None expected.")
        if wssi_rank >= 2:
            lines.append(f"• Official NOAA Winter Impact (WSSI): {wssi_imp}.")
        lines.append("Always follow official National Weather Service advisories and warnings for road and life safety.")
        lines.append("\nInteractive snow, ice & road maps: https://heelerwn.com/precip")
        ai_text = "\n".join(lines)
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nInteractive snow & ice maps: https://heelerwn.com/precip"

    img_path = render_winter_graphic(winter, PREVIEW_DIR / "fb_winter_latest.png")
    return ai_text, img_path, int(winter["rank"]), str(winter["sig"])


def evaluate_longrange_candidate() -> tuple[dict[str, Any], int, bool] | None:
    lr = http_get_json(f"{API_BASE}/api/long-range", 30)
    snow = lr.get("snow_potential") or {}
    snow_dust = int(snow.get("max_dusting_prob_pct") or 0)
    snow_1in = int(snow.get("max_1in_prob_pct") or 0)
    has_strong_snow = snow_dust >= 30 or snow_1in >= 15
    has_holiday = bool(lr.get("special_event") or lr.get("special_events"))
    is_active_event = has_strong_snow or has_holiday
    has_pattern = (
        has_holiday
        or int(lr.get("hazard_signal_pct") or 0) >= 45
        or int(lr.get("temp_trend_pct") or 0) >= 65
        or int(lr.get("precip_signal_pct") or 0) >= 65
    )
    if not (has_strong_snow or has_pattern):
        return None
    return lr, snow_dust, is_active_event


def build_longrange_post(
    force_preview: bool = False,
    precomputed: tuple[dict[str, Any], int, bool] | tuple[dict[str, Any], int] | None = None,
) -> tuple[str, Path, int] | None:
    if precomputed is not None:
        lr, snow_dust = precomputed[0], precomputed[1]
        snow = lr.get("snow_potential") or {}
        snow_1in = int(snow.get("max_1in_prob_pct") or 0)
    else:
        cand = evaluate_longrange_candidate()
        if cand is not None:
            lr, snow_dust = cand[0], cand[1]
            snow = lr.get("snow_potential") or {}
            snow_1in = int(snow.get("max_1in_prob_pct") or 0)
        elif force_preview:
            lr = http_get_json(f"{API_BASE}/api/long-range", 30)
            snow = lr.get("snow_potential") or {}
            snow_dust = int(snow.get("max_dusting_prob_pct") or 0)
            snow_1in = int(snow.get("max_1in_prob_pct") or 0)
        else:
            return None

    split = lr.get("regional_split") or {}
    events_list = lr.get("special_events") or ([lr["special_event"]] if lr.get("special_event") else [])
    events_line = ""
    if events_list:
        ev_bits = [f"{e.get('name', 'Holiday')} ({e.get('date_range', '')}): {e.get('summary', '')}" for e in events_list]
        events_line = "Special Holiday Spotlight(s): " + " | ".join(ev_bits) + "\n"
    snow_pts = snow.get("points") or []
    max_p90_in = max((float(p.get("p90_in") or 0.0) for p in snow_pts), default=0.0)
    snow_line = (
        f"Snow Potential: up to {snow_dust}% dusting odds, {snow_1in}% odds of 1+ inch, High-End Scenario (1-in-10 chance) {max_p90_in:.1f} in ({snow.get('peak_day_label') or 'Window'})\n"
        if lr.get("snow_potential")
        else ""
    )
    conf_label, _ = confidence_from_spread(lr.get("spread_level"), lr.get("avg_spread_deg_f"))
    def _fmt_verdict(v: Any) -> str:
        if not isinstance(v, dict) or not v.get("category"):
            return "n/a"
        cat = str(v["category"])
        pct = int(v.get("probability_pct") or 0)
        return cat if (cat == "Equal Chances" or pct == 0) else f"{cat} ({pct}%)"

    v_lines = (
        f"6–10 Day Temp: Heeler {_fmt_verdict(lr.get('heeler_6_10_temp'))} vs Official NOAA {_fmt_verdict(lr.get('cpc_6_10_temp'))}\n"
        f"6–10 Day Precip: Heeler {_fmt_verdict(lr.get('heeler_6_10_precip'))} vs Official NOAA {_fmt_verdict(lr.get('cpc_6_10_precip'))}\n"
        f"8–14 Day Temp: Heeler {_fmt_verdict(lr.get('heeler_8_14_temp'))} vs Official NOAA {_fmt_verdict(lr.get('cpc_8_14_temp'))}\n"
        f"8–14 Day Precip: Heeler {_fmt_verdict(lr.get('heeler_8_14_precip'))} vs Official NOAA {_fmt_verdict(lr.get('cpc_8_14_precip'))}\n"
    )
    mem_cnt_lr = int(lr.get("ensemble_member_count") or 203)
    lr_family_txt = "U.S., Euro, Canadian & U.K." if mem_cnt_lr >= 100 else "Euro AIFS-ENS & NOAA AI-GEFS"
    facts = (
        f"Window: Days 6–14 ({lr.get('window_label', 'Days 6–14')})\n"
        f"Forecast Confidence: {conf_label} (from {mem_cnt_lr} global forecast runs across {lr_family_txt} models)\n"
        f"Headline: {lr.get('pattern_headline', '')}\n"
        f"{v_lines}"
        f"{snow_line}"
        f"{events_line}"
        f"North AR: {split.get('ozarks_note', '')}\n"
        f"Central AR: {split.get('central_note', '')}\n"
        f"South AR: {split.get('south_delta_note', '')}\n"
        "IMPORTANT: Compare both 6–10 Day and 8–14 Day Heeler vs. Official NOAA trends, mention the forecast confidence level, note that % means odds of warmer/cooler or wetter/drier than typical (not rain chance or locked-in snow totals), and never hype rare extreme outliers.\n"
        "Required link at end: https://heelerwn.com/long-range"
    )
    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write an Arkansas Days 6–14 Long-Range Outlook Facebook post from these exact facts:\n" + facts,
        post_kind="longrange",
    )
    if not ai_text:
        ai_text = (
            f"📅 Arkansas Days 6–14 Outlook ({lr.get('window_label', '')} · {conf_label})\n"
            f"• {lr.get('pattern_headline', 'Pattern update')}\n"
            f"• 6–10 Day: Heeler {_fmt_verdict(lr.get('heeler_6_10_temp'))} temp / {_fmt_verdict(lr.get('heeler_6_10_precip'))} precip\n"
            f"• 8–14 Day: Heeler {_fmt_verdict(lr.get('heeler_8_14_temp'))} temp / {_fmt_verdict(lr.get('heeler_8_14_precip'))} precip\n"
            "Note: Days 6–14 reflect broad trend odds compared to typical weather, not locked-in daily totals.\n\n"
            "Interactive 6–10d, 8–14d & seasonal maps: https://heelerwn.com/long-range"
        )
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nFull Days 6–14 & seasonal maps: https://heelerwn.com/long-range"

    img_path = render_longrange_graphic(lr, PREVIEW_DIR / "fb_longrange_latest.png")
    return ai_text, img_path, snow_dust


# ---------------------------------------------------------------------------
# Major Space Weather & Arkansas Night-Sky Events (Meteors, Aurora, Eclipses, Supermoons)
# ---------------------------------------------------------------------------
MAJOR_FB_METEOR_SHOWERS: list[dict[str, Any]] = [
    {
        "id": "quadrantids",
        "name": "Quadrantids",
        "parent": "Asteroid 2003 EH1",
        "constellation": "Boötes",
        "direction": "High Northeast (NE)",
        "best_window_ct": "1:00 AM – 5:30 AM CST",
        "peak_alt_deg": 56.0,
        "speed_kms": 41,
        "zhr": 110,
        "half_width_days": 0.55,
        "start_m": 12, "start_d": 28,
        "peak_m": 1, "peak_d": 4,
        "end_m": 1, "end_d": 12,
        "evening_favor": False,
        "tip": "Sharp ~6-hour peak known for bright blue-white fireballs — dress warmly and look northeast before dawn.",
    },
    {
        "id": "lyrids",
        "name": "Lyrids",
        "parent": "Comet C/1861 G1 Thatcher",
        "constellation": "Lyra (near Vega)",
        "direction": "High East-Northeast (ENE)",
        "best_window_ct": "1:00 AM – 5:00 AM CDT",
        "peak_alt_deg": 68.0,
        "speed_kms": 49,
        "zhr": 18,
        "half_width_days": 1.0,
        "start_m": 4, "start_d": 14,
        "peak_m": 4, "peak_d": 22,
        "end_m": 4, "end_d": 30,
        "evening_favor": False,
        "tip": "Fast spring meteors that can leave glowing dust trails for several seconds near bright blue-white Vega.",
    },
    {
        "id": "eta-aquariids",
        "name": "Eta Aquariids",
        "parent": "Halley's Comet (1P/Halley)",
        "constellation": "Aquarius",
        "direction": "Low Southeast (SE)",
        "best_window_ct": "3:00 AM – 5:15 AM CDT",
        "peak_alt_deg": 24.0,
        "speed_kms": 66,
        "zhr": 50,
        "half_width_days": 3.0,
        "start_m": 4, "start_d": 19,
        "peak_m": 5, "peak_d": 6,
        "end_m": 5, "end_d": 28,
        "evening_favor": False,
        "tip": "Ultra-fast Halley's Comet debris producing long 'earthgrazer' streaks skimming up from the southeastern horizon before dawn.",
    },
    {
        "id": "perseids",
        "name": "Perseids",
        "parent": "Comet 109P/Swift-Tuttle",
        "constellation": "Perseus",
        "direction": "High Northeast (NE)",
        "best_window_ct": "12:30 AM – 5:00 AM CDT",
        "peak_alt_deg": 62.0,
        "speed_kms": 59,
        "zhr": 100,
        "half_width_days": 2.0,
        "start_m": 7, "start_d": 17,
        "peak_m": 8, "peak_d": 13,
        "end_m": 8, "end_d": 24,
        "evening_favor": False,
        "tip": "Summer's premier meteor shower — bright, fast streaks and frequent fireballs ramping up strongly after midnight.",
    },
    {
        "id": "orionids",
        "name": "Orionids",
        "parent": "Halley's Comet (1P/Halley)",
        "constellation": "Orion",
        "direction": "High South-Southeast (SSE)",
        "best_window_ct": "1:30 AM – 5:30 AM CDT",
        "peak_alt_deg": 64.0,
        "speed_kms": 66,
        "zhr": 20,
        "half_width_days": 3.0,
        "start_m": 10, "start_d": 2,
        "peak_m": 10, "peak_d": 21,
        "end_m": 11, "end_d": 7,
        "evening_favor": False,
        "tip": "Crisp autumn meteors from Halley's Comet — look slightly away from Orion for the longest glowing streaks.",
    },
    {
        "id": "leonids",
        "name": "Leonids",
        "parent": "Comet 55P/Tempel-Tuttle",
        "constellation": "Leo",
        "direction": "High East-Southeast (ESE)",
        "best_window_ct": "2:00 AM – 5:30 AM CST",
        "peak_alt_deg": 62.0,
        "speed_kms": 71,
        "zhr": 15,
        "half_width_days": 1.2,
        "start_m": 11, "start_d": 6,
        "peak_m": 11, "peak_d": 17,
        "end_m": 11, "end_d": 30,
        "evening_favor": False,
        "tip": "Fastest major meteor shower of the year (~159k mph), famous for sharp green-blue streaks and smoky trails.",
    },
    {
        "id": "geminids",
        "name": "Geminids",
        "parent": "Asteroid 3200 Phaethon",
        "constellation": "Gemini",
        "direction": "Nearly Overhead (East → West)",
        "best_window_ct": "9:30 PM – 4:30 AM CST",
        "peak_alt_deg": 82.0,
        "speed_kms": 35,
        "zhr": 120,
        "half_width_days": 1.4,
        "start_m": 12, "start_d": 4,
        "peak_m": 12, "peak_d": 14,
        "end_m": 12, "end_d": 20,
        "evening_favor": False,
        "tip": "The strongest, most reliable shower of the year — bright multicolored meteors start as early as 9–10 PM CT and peak around 2 AM.",
    },
]

# NASA-verified major Lunar & Solar Eclipses clearly visible from Arkansas (2028–2033; skips subtle penumbral eclipses)
ARKANSAS_MAJOR_ECLIPSES: list[dict[str, Any]] = [
    {
        "id": "lunar-partial-2028-01-11",
        "kind": "lunar",
        "name": "Partial Lunar Eclipse",
        "event_date": dt.date(2028, 1, 11),
        "window_ct": "9:13 PM – 11:15 PM CST (Max 10:13 PM)",
        "direction": "High East-Southeast (ESE)",
        "detail": "Earth's dark shadow clips the Moon's edge in prime Arkansas evening hours — easy naked-eye viewing.",
        "tip": "No special glasses needed for lunar eclipses; binoculars make the shadow edge pop even sharper.",
    },
    {
        "id": "solar-partial-2028-01-26",
        "kind": "solar",
        "name": "Partial Solar Eclipse",
        "event_date": dt.date(2028, 1, 26),
        "window_ct": "Morning (~7:30 AM – 9:30 AM CST)",
        "direction": "Low Southeast (SE)",
        "detail": "The Moon takes a noticeable bite out of the morning Sun across Arkansas.",
        "tip": "ALWAYS wear certified ISO 12312-2 solar eclipse glasses — never look directly at a partial solar eclipse unprotected.",
    },
    {
        "id": "solar-partial-2029-01-14",
        "kind": "solar",
        "name": "Partial Solar Eclipse",
        "event_date": dt.date(2029, 1, 14),
        "window_ct": "Midday (~10:00 AM – 12:30 PM CST)",
        "direction": "South-Southeast (SSE)",
        "detail": "A prominent midday partial solar eclipse crosses North America with strong partial coverage across Arkansas.",
        "tip": "ALWAYS wear certified ISO 12312-2 solar eclipse glasses — sunglasses are NOT safe for viewing the Sun.",
    },
    {
        "id": "lunar-total-2029-06-25",
        "kind": "lunar",
        "name": "Total Lunar Eclipse ('Blood Moon')",
        "event_date": dt.date(2029, 6, 25),
        "window_ct": "8:30 PM – 12:15 AM CDT (Totality ~9:45–11:20 PM)",
        "direction": "Southeast → South",
        "detail": "A premier prime-time Total Lunar Eclipse turning the Full Moon deep copper-red over all of Arkansas!",
        "tip": "Safe to view with bare eyes or binoculars; step away from porch lights to see the deep coppery red glow.",
    },
    {
        "id": "lunar-total-2029-12-20",
        "kind": "lunar",
        "name": "Total Lunar Eclipse ('Blood Moon')",
        "event_date": dt.date(2029, 12, 20),
        "window_ct": "Afternoon / Moonrise Evening (Dec 20 CST)",
        "direction": "East-Northeast (ENE)",
        "detail": "A winter Total Lunar Eclipse turning the rising Full Moon copper-red across Arkansas skies.",
        "tip": "Find a clear view toward the eastern horizon around sunset and moonrise for dramatic twilight photos.",
    },
    {
        "id": "lunar-total-2033-04-14",
        "kind": "lunar",
        "name": "Total Lunar Eclipse ('Blood Moon')",
        "event_date": dt.date(2033, 4, 14),
        "window_ct": "Evening into Overnight (Apr 14 CDT)",
        "direction": "Southeast → South",
        "detail": "Spring Total Lunar Eclipse plunging the Full Moon into Earth's deep umbra across Arkansas.",
        "tip": "Safe for naked-eye viewing; check Arkansas cloud cover on heelerwn.com/space-weather before heading out.",
    },
]


def _moon_illum_and_dist_km(utc_dt: dt.datetime) -> tuple[int, float, float]:
    """Return (illumination_pct, earth_moon_distance_km, elongation_deg) via Meeus lunar elements."""
    jd = utc_dt.timestamp() / 86400.0 + 2440587.5
    t = (jd - 2451545.0) / 36525.0
    d_deg = (297.8501921 + 445267.1114034 * t) % 360.0
    m_deg = (357.5291092 + 35999.0502909 * t) % 360.0
    mp_deg = (134.9633964 + 477198.8675055 * t) % 360.0
    d_r, m_r, mp_r = math.radians(d_deg), math.radians(m_deg), math.radians(mp_deg)
    # Phase angle i (deg) -> illumination %
    i_deg = (
        180.0
        - d_deg
        - 6.289 * math.sin(mp_r)
        + 2.100 * math.sin(m_r)
        - 1.274 * math.sin(2.0 * d_r - mp_r)
        - 0.658 * math.sin(2.0 * d_r)
        - 0.214 * math.sin(2.0 * mp_r)
        - 0.110 * math.sin(d_r)
    )
    illum = int(round(max(0.0, min(100.0, 50.0 * (1.0 + math.cos(math.radians(i_deg)))))))
    # Earth-Moon center distance (km)
    dist_km = (
        385000.56
        - 20905.355 * math.cos(mp_r)
        - 3699.111 * math.cos(2.0 * d_r - mp_r)
        - 2955.968 * math.cos(2.0 * d_r)
        - 569.925 * math.cos(2.0 * mp_r)
    )
    return illum, dist_km, d_deg


def _moon_glare_label(illum_pct: int) -> str:
    if illum_pct >= 70:
        return f"Bright Moon ({illum_pct}% lit)"
    if illum_pct >= 40:
        return f"Moderate Moon ({illum_pct}% lit)"
    if illum_pct >= 15:
        return f"Low Moon ({illum_pct}% lit)"
    return f"Ideal Dark Moon ({illum_pct}% lit)"


def _compute_meteor_event_details(shower: dict[str, Any], today_ct: dt.date) -> dict[str, Any]:
    """Compute exact Arkansas active/peak status and realistic hourly rates matching frontend/src/utils/nightSky.ts."""
    chosen_start = chosen_peak = chosen_end = today_ct
    for cand_yr in (today_ct.year - 1, today_ct.year, today_ct.year + 1):
        s_yr = cand_yr - 1 if shower["start_m"] > shower["peak_m"] else cand_yr
        e_yr = cand_yr + 1 if shower["end_m"] < shower["peak_m"] else cand_yr
        s_d = dt.date(s_yr, shower["start_m"], shower["start_d"])
        p_d = dt.date(cand_yr, shower["peak_m"], shower["peak_d"])
        e_d = dt.date(e_yr, shower["end_m"], shower["end_d"])
        if e_d >= today_ct:
            chosen_start, chosen_peak, chosen_end = s_d, p_d, e_d
            break

    peak_night = chosen_peak if shower.get("evening_favor") else (chosen_peak - dt.timedelta(days=1))
    days_until_peak = (peak_night - today_ct).days
    is_active = chosen_start <= today_ct <= chosen_end

    # Evaluate moonlight around 2:00 AM CT (08:00 UTC) on peak night and tonight
    peak_eval_utc = dt.datetime(chosen_peak.year, chosen_peak.month, chosen_peak.day, 8, 0, tzinfo=dt.timezone.utc)
    tonight_eval_utc = dt.datetime(today_ct.year, today_ct.month, today_ct.day, 8, 0, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
    peak_moon_pct, _, _ = _moon_illum_and_dist_km(peak_eval_utc)
    cur_moon_pct, _, _ = _moon_illum_and_dist_km(tonight_eval_utc)

    alt_scale = max(0.25, math.sin(math.radians(max(15.0, float(shower["peak_alt_deg"])))))
    # Approximate moonlight penalty during viewing window (softened slightly for partial-night Moon presence)
    peak_moon_scale = 1.0 - 0.50 * (peak_moon_pct / 100.0)
    peak_hi = max(2, round(shower["zhr"] * 0.65 * alt_scale * peak_moon_scale))
    peak_lo = max(1, min(peak_hi - 1, round(peak_hi * 0.65)))
    peak_rate_ar = f"~{peak_lo}–{peak_hi} meteors/hr"

    current_rate_ar: str | None = None
    if is_active:
        if days_until_peak == 0:
            current_rate_ar = peak_rate_ar
        else:
            cur_moon_scale = 1.0 - 0.50 * (cur_moon_pct / 100.0)
            hw = float(shower["half_width_days"])
            act_factor = max(0.025, 1.0 / (1.0 + (abs(days_until_peak) / hw) ** 2))
            raw_cur = shower["zhr"] * 0.65 * alt_scale * cur_moon_scale * act_factor
            cur_hi = max(1, min(peak_hi, round(raw_cur)))
            if cur_hi <= 1:
                current_rate_ar = "~1–2 meteors/hr"
            else:
                cur_lo = max(1, min(cur_hi - 1, round(cur_hi * 0.65)))
                current_rate_ar = f"~{cur_lo}–{cur_hi} meteors/hr"

    if shower.get("evening_favor"):
        peak_date_label = f"{chosen_peak.strftime('%b %-d')} evening"
    elif peak_night.month == chosen_peak.month:
        peak_date_label = f"{peak_night.strftime('%b %-d')}–{chosen_peak.day}"
    else:
        peak_date_label = f"{peak_night.strftime('%b %-d')}–{chosen_peak.strftime('%b %-d')}"

    return {
        "shower": shower,
        "start_date": chosen_start,
        "peak_date": chosen_peak,
        "peak_night": peak_night,
        "end_date": chosen_end,
        "days_until_peak": days_until_peak,
        "is_active": is_active,
        "peak_date_label": peak_date_label,
        "active_range_label": f"{chosen_start.strftime('%b %-d')} – {chosen_end.strftime('%b %-d')}",
        "peak_rate_ar": peak_rate_ar,
        "current_rate_ar": current_rate_ar,
        "peak_moon_pct": peak_moon_pct,
        "cur_moon_pct": cur_moon_pct,
        "moon_label": _moon_glare_label(peak_moon_pct if days_until_peak >= 0 else cur_moon_pct),
    }


def _fetch_ar_night_viewing_skies(target_date: dt.date) -> tuple[dict[str, dict[str, Any]], str, bool]:
    """Fetch 11-hub Arkansas sky conditions & overnight lows for `target_date` (for space event viewing map).
    Returns `(hub_skies, summary, is_tonight_fallback)` so preview posts beyond the 7-day window label the map honestly."""
    target_iso = target_date.isoformat()
    hub_skies: dict[str, dict[str, Any]] = {}
    clear_cnt = 0
    partly_cnt = 0
    cloudy_cnt = 0
    matched_target_cnt = 0

    def _get(hid: str) -> dict[str, Any] | None:
        try:
            return http_get_json(f"{API_BASE}/api/home?location={hid}", 20)
        except Exception:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_get, hid): hid for hid, _, _, _ in REGIONAL_HUBS}
        for fut, hid in futs.items():
            h = fut.result()
            if not isinstance(h, dict):
                continue
            chosen = None
            td = h.get("today") or {}
            if str(td.get("date") or "") == target_iso:
                chosen = td
                matched_target_cnt += 1
            else:
                for d in h.get("daily") or []:
                    if str(d.get("date") or "") == target_iso:
                        chosen = d
                        matched_target_cnt += 1
                        break
            if not chosen:
                chosen = td if td else ((h.get("daily") or [{}])[0])
            cond = str(chosen.get("condition") or "Fair")
            pop = int(chosen.get("precip_chance_pct") or 0)
            lo_min = chosen.get("low_min_f")
            lo_max = chosen.get("low_max_f", lo_min)
            lo_f = round((float(lo_min) + float(lo_max)) / 2.0) if lo_min is not None else None
            c_low = cond.lower()
            if pop >= 45 or "rain" in c_low or "storm" in c_low or "snow" in c_low or "overcast" in c_low or c_low.strip() == "cloudy":
                quality = "poor"
                cloudy_cnt += 1
            elif "mostly cloudy" in c_low:
                quality = "fair"
                cloudy_cnt += 1
            elif "partly" in c_low:
                quality = "good"
                partly_cnt += 1
            else:
                quality = "great"
                clear_cnt += 1
            hub_skies[hid] = {
                "condition": cond,
                "short_sky": _short_sky_word(cond),
                "pop": pop,
                "low_f": lo_f,
                "quality": quality,
            }

    total = max(1, len(hub_skies))
    if clear_cnt >= total * 0.6:
        summary = "Mostly clear skies across Arkansas — favorable stargazing!"
    elif (clear_cnt + partly_cnt) >= total * 0.55:
        summary = "Partly clear to clear across much of Arkansas — good viewing breaks."
    elif cloudy_cnt >= total * 0.7:
        summary = "Clouds or rain may limit viewing across much of Arkansas — watch for clearing breaks."
    else:
        summary = "Mixed clouds across Arkansas — check local sky breaks on heelerwn.com."
    is_tonight_fallback = bool(hub_skies) and matched_target_cnt == 0 and target_date != dt.datetime.now(CT).date()
    return hub_skies, summary, is_tonight_fallback


def evaluate_space_event_candidate(
    state: dict[str, Any],
    now_ct: dt.datetime,
    force_preview: bool = False,
) -> dict[str, Any] | None:
    """Select the highest-priority major space/night-sky event eligible for an Arkansas Facebook post."""
    today_ct = now_ct.date()
    now_ts = dt.datetime.now(dt.timezone.utc).timestamp()
    posted = state.get("posted_space_events") or {}
    hour = now_ct.hour
    mins = hour * 60 + now_ct.minute

    # 1. Live NOAA Space Weather (/api/space-weather): G4/G5 Urgent Aurora, G3 Aurora Watch, R3+/S3+ Solar Flare
    sw: dict[str, Any] | None = None
    try:
        sw = http_get_json(f"{API_BASE}/api/space-weather", 15)
    except Exception:
        sw = None

    if isinstance(sw, dict):
        g_lvl = int((sw.get("g_scale") or {}).get("level") or 0)
        r_lvl = int((sw.get("r_scale") or {}).get("level") or 0)
        s_lvl = int((sw.get("s_scale") or {}).get("level") or 0)
        kp_cur = float(sw.get("kp_current") or 0.0)
        kp_3d = float(sw.get("kp_3day_max") or 0.0)
        f3_max_g = max((int(d.get("g_scale") or 0) for d in (sw.get("forecast_3day") or [])), default=0)
        aur_lvl = str(sw.get("arkansas_aurora_level") or "unlikely").lower()
        effective_g = max(g_lvl, f3_max_g)

        # Tier 1: Urgent G4/G5 Severe-Extreme Geomagnetic Storm (Arkansas aurora actually possible!)
        # Track aurora cooldowns independently of routine meteor/supermoon posts, and decay prev_g after 36h.
        last_aur_ts = float(state.get("last_aurora_ts") or 0)
        elapsed_aur = now_ts - last_aur_ts
        if g_lvl >= 4 or kp_cur >= 7.5 or aur_lvl in ("likely", "overhead"):
            dedup_key = f"aurora:g{max(4, g_lvl)}:{today_ct.isoformat()}"
            prev_g = int(state.get("last_space_aurora_g") or 0) if elapsed_aur < 36 * 3600 else 0
            upgraded_g = g_lvl > prev_g and g_lvl >= 4
            if force_preview or (7 <= hour <= 23 and (upgraded_g or (dedup_key not in posted and elapsed_aur >= 12 * 3600))):
                return {
                    "category": "aurora_urgent",
                    "urgent": True,
                    "dedup_key": dedup_key,
                    "aurora_g": max(4, g_lvl),
                    "target_date": today_ct,
                    "badge_text": f"SPACE WEATHER ALERT · G{max(4, g_lvl)} GEOMAGNETIC STORM",
                    "badge_color": (124, 58, 237),
                    "accent_color": (52, 211, 153),
                    "card_border": (16, 185, 129),
                    "title": f"Arkansas Aurora Alert — G{max(4, g_lvl)} Geomagnetic Storm (Kp {kp_cur:.1f})",
                    "subtitle": "Live NOAA SWPC Alert · Look North After Dark · Arkansas Cloud Forecast",
                    "space_weather": sw,
                }

        # Tier 2: G3 Strong Geomagnetic Storm Watch / Forecast (48h aurora cooldown, daytime/evening)
        if effective_g >= 3 or kp_3d >= 7.0:
            dedup_key = f"aurora:g3:{today_ct.strftime('%Y-W%W')}"
            if force_preview or (10 <= hour <= 20 and dedup_key not in posted and elapsed_aur >= 48 * 3600):
                return {
                    "category": "aurora_watch",
                    "urgent": False,
                    "dedup_key": dedup_key,
                    "aurora_g": effective_g,
                    "target_date": today_ct,
                    "badge_text": f"ARKANSAS AURORA WATCH · G{effective_g} STORM FORECAST",
                    "badge_color": (16, 128, 108),
                    "accent_color": (52, 211, 153),
                    "card_border": (20, 184, 166),
                    "title": f"Arkansas Aurora Watch — G{effective_g} Strong Storm (Peak Kp {max(kp_cur, kp_3d):.1f})",
                    "subtitle": "Official NOAA SWPC 3-Day Forecast · Northern Horizon Camera Potential",
                    "space_weather": sw,
                }

        # Tier 3: Major Solar Flare / Radiation Storm (R3+ or S3+)
        if r_lvl >= 3 or s_lvl >= 3:
            tag = f"R{r_lvl}" if r_lvl >= s_lvl else f"S{s_lvl}"
            dedup_key = f"solar:{tag}:{today_ct.isoformat()}"
            if force_preview or (8 <= hour <= 20 and dedup_key not in posted):
                return {
                    "category": "solar_flare",
                    "urgent": False,
                    "dedup_key": dedup_key,
                    "aurora_g": 0,
                    "target_date": today_ct,
                    "badge_text": f"MAJOR SOLAR EVENT · NOAA {tag} ACTIVE",
                    "badge_color": (180, 83, 9),
                    "accent_color": (251, 191, 36),
                    "card_border": (217, 119, 6),
                    "title": f"Strong Solar Activity ({sw.get('xray_class') or tag}) — NOAA {tag} Active",
                    "subtitle": "Official NOAA SWPC Space Weather · HF Radio / GPS & CME Aurora Watch",
                    "space_weather": sw,
                }

    # 2. Major Arkansas-Visible Eclipses (3 days before + Day of!)
    for ecl in ARKANSAS_MAJOR_ECLIPSES:
        d_until = (ecl["event_date"] - today_ct).days
        if d_until not in (0, 3):
            continue
        stage = "day0" if d_until == 0 else "t-3"
        dedup_key = f"eclipse:{ecl['id']}:{stage}"
        if dedup_key in posted and not force_preview:
            continue
        win_ok = (9 * 60 <= mins <= 15 * 60 + 30) if (d_until == 0 and ecl["kind"] == "solar") else (
            (12 * 60 <= mins <= 17 * 60 + 30) if d_until == 0 else (13 * 60 <= mins <= 19 * 60 + 30)
        )
        if force_preview or win_ok:
            is_lunar = ecl["kind"] == "lunar"
            lead_tag = "TONIGHT!" if (d_until == 0 and is_lunar) else ("TODAY!" if d_until == 0 else "IN 3 DAYS")
            return {
                "category": "eclipse",
                "urgent": False,
                "dedup_key": dedup_key,
                "target_date": ecl["event_date"],
                "days_until": d_until,
                "eclipse": ecl,
                "badge_text": f"{'LUNAR' if is_lunar else 'SOLAR'} ECLIPSE · {lead_tag}",
                "badge_color": (153, 27, 27) if is_lunar else (180, 83, 9),
                "accent_color": (248, 113, 113) if is_lunar else (251, 191, 36),
                "card_border": (220, 38, 38) if is_lunar else (234, 179, 8),
                "title": f"Arkansas {ecl['name']} — {ecl['event_date'].strftime('%a, %b %-d, %Y')}",
                "subtitle": f"Arkansas Sky Forecast & Central Time Viewing Guide · {lead_tag}",
            }

    # 3. Major Meteor Showers (EXACTLY 2 days before peak night AND Day of peak night!)
    meteor_details = [_compute_meteor_event_details(sh, today_ct) for sh in MAJOR_FB_METEOR_SHOWERS]
    for md in meteor_details:
        d_pk = md["days_until_peak"]
        if d_pk not in (0, 2):
            continue
        stage = "day0" if d_pk == 0 else "t-2"
        dedup_key = f"meteor:{md['shower']['id']}:{md['peak_night'].isoformat()}:{stage}"
        if dedup_key in posted and not force_preview:
            continue
        win_ok = (12 * 60 <= mins <= 17 * 60 + 30) if d_pk == 0 else (13 * 60 <= mins <= 19 * 60 + 30)
        if force_preview or win_ok:
            sh = md["shower"]
            lead_tag = "PEAK NIGHT TONIGHT" if d_pk == 0 else "PEAKS IN 2 NIGHTS"
            return {
                "category": "meteor",
                "urgent": False,
                "dedup_key": dedup_key,
                "target_date": md["peak_night"],
                "days_until": d_pk,
                "meteor": md,
                "badge_text": f"METEOR SHOWER · {lead_tag}",
                "badge_color": (30, 64, 175),
                "accent_color": (56, 189, 248),
                "card_border": (14, 165, 233),
                "title": f"{sh['name']} Meteor Shower — {lead_tag} ({md['peak_date_label']})",
                "subtitle": f"Arkansas Viewing Window, Expected Meteors/Hr & Sky Forecast",
            }

    # 4. Supermoon (Perigee Full Moon < 360,000 km — only 2–3 times per year; Day Of afternoon!)
    eve_utc = dt.datetime(today_ct.year, today_ct.month, today_ct.day, 23, 0, tzinfo=dt.timezone.utc)
    m_illum, m_dist_km, m_elong = _moon_illum_and_dist_km(eve_utc)
    near_full = abs(((m_elong - 180.0 + 180.0) % 360.0) - 180.0) <= 9.0 and m_illum >= 98
    if near_full and m_dist_km <= 360_000.0:
        dedup_key = f"supermoon:{today_ct.strftime('%Y-%m')}"
        if force_preview or (dedup_key not in posted and 12 * 60 <= mins <= 17 * 60 + 30):
            dist_mi = round(m_dist_km * 0.621371)
            return {
                "category": "supermoon",
                "urgent": False,
                "dedup_key": dedup_key,
                "target_date": today_ct,
                "supermoon": {"illum_pct": m_illum, "dist_km": round(m_dist_km), "dist_mi": dist_mi},
                "badge_text": "NIGHT SKY EVENT · SUPERMOON TONIGHT",
                "badge_color": (67, 56, 202),
                "accent_color": (226, 232, 240),
                "card_border": (129, 140, 248),
                "title": f"Arkansas Supermoon Tonight — {today_ct.strftime('%a, %b %-d')}",
                "subtitle": f"Perigee Full Moon (~{dist_mi:,} mi away) · Arkansas Evening Viewing Skies",
            }

    # Preview fallback for --dry-run space / --post-now space: show nearest upcoming/active major meteor shower!
    if force_preview:
        meteor_details.sort(key=lambda x: x["days_until_peak"] if x["days_until_peak"] >= 0 else 400 + abs(x["days_until_peak"]))
        md = meteor_details[0]
        sh = md["shower"]
        d_pk = md["days_until_peak"]
        lead_tag = "PEAK NIGHT TONIGHT" if d_pk == 0 else (f"PEAKS IN {d_pk} NIGHTS" if d_pk > 0 else "ACTIVE NOW")
        return {
            "category": "meteor",
            "urgent": False,
            "dedup_key": f"meteor:{sh['id']}:{md['peak_night'].isoformat()}:preview",
            "target_date": md["peak_night"],
            "days_until": d_pk,
            "meteor": md,
            "badge_text": f"METEOR SHOWER · {lead_tag}",
            "badge_color": (30, 64, 175),
            "accent_color": (56, 189, 248),
            "card_border": (14, 165, 233),
            "title": f"{sh['name']} Meteor Shower — {lead_tag} ({md['peak_date_label']})",
            "subtitle": "Arkansas Viewing Window, Expected Meteors/Hr & Sky Forecast",
        }
    return None


def render_space_event_graphic(
    cand: dict[str, Any],
    hub_skies: dict[str, dict[str, Any]],
    sky_summary: str,
    out_path: Path,
    sky_is_tonight_fallback: bool = False,
) -> Path:
    canvas = Image.new("RGBA", (1200, 750), (8, 12, 24, 255))
    badge_color = tuple(cand["badge_color"])
    accent = tuple(cand["accent_color"])
    card_border = tuple(cand["card_border"])

    draw_header_footer(
        canvas,
        badge_text=cand["badge_text"],
        badge_color=badge_color,
        title=cand["title"],
        subtitle=cand["subtitle"],
        footer_right="heelerwn.com/space-weather",
    )

    # Left Map: Live Arkansas Viewing Skies across 11 hubs
    map_box = (32, 128, 756, 694)
    d_bg = ImageDraw.Draw(canvas)
    d_bg.rounded_rectangle((30, 126, 758, 696), radius=18, fill=(11, 16, 30, 255), outline=(*card_border, 225), width=2)
    proj = draw_arkansas_base(canvas, map_box, round_bottom=True, radius=16, monochrome=False)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    plot_hubs = [
        ("fayetteville-ar", "Fayetteville", 36.0626, -94.1574, -4, -26),
        ("harrison-ar", "Harrison", 36.2298, -93.1077, 14, 28),
        ("jonesboro-ar", "Jonesboro", 35.8423, -90.7043, -4, -26),
        ("fort-smith-ar", "Fort Smith", 35.3859, -94.3985, -8, 28),
        ("russellville-ar", "Russellville", 35.2784, -93.1338, 2, -28),
        ("beebe-ar", "Beebe", 35.0726, -91.8915, 38, -24),
        ("little-rock-ar", "Little Rock", 34.7465, -92.2896, 12, 26),
        ("hot-springs-ar", "Hot Springs", 34.5037, -93.0552, -32, 28),
        ("pine-bluff-ar", "Pine Bluff", 34.2284, -92.0032, 34, 26),
        ("texarkana-ar", "Texarkana", 33.4418, -94.0377, 18, -26),
        ("el-dorado-ar", "El Dorado", 33.2076, -92.6663, 24, -26),
    ]
    q_colors = {
        "great": (52, 211, 153),
        "good": (56, 189, 248),
        "fair": (251, 191, 36),
        "poor": (248, 113, 113),
    }
    for hid, name, lat, lon, dx, dy in plot_hubs:
        sk = hub_skies.get(hid)
        if not sk:
            continue
        px, py = proj.pt(lon, lat)
        v_col = q_colors.get(sk["quality"], (248, 250, 252))
        val_txt = f"{sk['short_sky']} · {sk['low_f']}°" if sk["low_f"] is not None else sk["short_sky"]
        od.line([(px, py), (px + dx, py + dy)], fill=(148, 163, 184, 165), width=2)
        od.ellipse((px - 4.5, py - 4.5, px + 4.5, py + 4.5), fill=(15, 23, 42, 245), outline=(*v_col, 255), width=2)
        draw_city_pill(
            od, px + dx, py + dy, name, val_txt,
            pill_bg=(10, 15, 28, 240), val_color=v_col, border_color=(*v_col, 200),
        )

    # Bottom-left map legend tag
    f_tag = load_font(12, bold=True)
    t_date = cand["target_date"].strftime("%b %-d")
    tag_txt = (
        f"Arkansas Skies Tonight (Preview · Event {t_date})"
        if sky_is_tonight_fallback
        else f"Arkansas Viewing Skies & Overnight Lows ({t_date})"
    )
    tb = od.textbbox((0, 0), tag_txt, font=f_tag)
    od.rounded_rectangle((46, 656, 46 + (tb[2] - tb[0]) + 22, 682), radius=8, fill=(10, 16, 28, 232), outline=(*accent, 210), width=1)
    od.text((57, 662), tag_txt, fill=(*accent, 255), font=f_tag)

    draw_map_attribution(od, map_box)
    composite_clipped(canvas, overlay, map_box, radius=16, round_bottom=True)

    # Right Cosmic Broadcast Panel
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((774, 128, 1168, 694), radius=18, fill=(14, 20, 36), outline=card_border, width=2)
    d.line([(798, 130), (1144, 130)], fill=accent, width=3)

    f_sec = load_font(13, bold=True)
    f_big = load_font(22, bold=True)
    f_med = load_font(16, bold=True)
    f_body = load_font(14, bold=False)
    f_small = load_font(13, bold=False)

    cat = cand["category"]
    y = 148
    if cat == "meteor":
        md = cand["meteor"]
        sh = md["shower"]
        d.text((796, y), "ARKANSAS METEOR FORECAST", fill=accent, font=f_sec)
        y += 24
        d.text((796, y), fit_single_line(d, f"{sh['name']} ({sh['constellation']})", f_big, 350), fill=(255, 255, 255), font=f_big)
        y += 32
        d.text((796, y), fit_single_line(d, f"Peak: {md['peak_date_label']} · Active {md['active_range_label']}", f_small, 350), fill=(148, 163, 184), font=f_small)
        y += 28

        # Rate box (Active shows BOTH Current Tonight + Expected Peak; Non-active shows Expected Peak)
        d.rounded_rectangle((794, y, 1148, y + 106), radius=12, fill=(20, 31, 56), outline=(56, 189, 248), width=1)
        f_lbl = load_font(11, bold=True)
        f_r20 = load_font(20, bold=True)
        f_r17 = load_font(17, bold=True)
        f_r24 = load_font(24, bold=True)
        f_r12 = load_font(12, bold=False)
        if md["is_active"] and md["current_rate_ar"]:
            lbl_cur = "CURRENT (PEAK TONIGHT)" if md["days_until_peak"] == 0 else "CURRENT APPROX. RATE (TONIGHT)"
            d.text((810, y + 10), fit_single_line(d, lbl_cur, f_lbl, 326), fill=(125, 211, 252), font=f_lbl)
            d.text((810, y + 26), fit_single_line(d, md["current_rate_ar"], f_r20, 326), fill=(255, 255, 255), font=f_r20)
            d.line((810, y + 56, 1132, y + 56), fill=(44, 62, 96), width=1)
            d.text((810, y + 63), fit_single_line(d, f"EXPECTED PEAK RATE ({md['peak_date_label'].upper()})", f_lbl, 326), fill=(165, 180, 252), font=f_lbl)
            d.text((810, y + 79), fit_single_line(d, md["peak_rate_ar"], f_r17, 326), fill=(250, 204, 21), font=f_r17)
        else:
            d.text((810, y + 14), fit_single_line(d, f"EXPECTED PEAK IN ARKANSAS ({md['peak_date_label'].upper()})", f_lbl, 326), fill=(165, 180, 252), font=f_lbl)
            d.text((810, y + 36), fit_single_line(d, md["peak_rate_ar"], f_r24, 326), fill=(250, 204, 21), font=f_r24)
            d.text((810, y + 74), fit_single_line(d, f"Speed: ~{round(sh['speed_kms'] * 2236.936 / 1000):,}k mph · {sh['parent']}", f_r12, 326), fill=(148, 163, 184), font=f_r12)
        y += 120

        rows = [
            ("BEST TIME TO VIEW", sh["best_window_ct"], (56, 189, 248)),
            ("WHERE TO LOOK", f"{sh['direction']} ({sh['constellation']})", (241, 245, 249)),
            ("MOONLIGHT", md["moon_label"], (251, 191, 36) if md["peak_moon_pct"] >= 45 else (52, 211, 153)),
        ]
        for rl, rv, rc in rows:
            d.text((796, y), rl, fill=(148, 163, 184), font=load_font(11, bold=True))
            d.text((796, y + 16), fit_single_line(d, rv, f_med, 350), fill=rc, font=f_med)
            y += 44
        tip_txt = sh["tip"]

    elif cat in ("aurora_urgent", "aurora_watch", "solar_flare"):
        sw = cand["space_weather"]
        g_sc = sw.get("g_scale") or {}
        r_sc = sw.get("r_scale") or {}
        s_sc = sw.get("s_scale") or {}
        l1_craft = str(sw.get("l1_spacecraft") or "").strip()
        sw_hdr = f"OFFICIAL NOAA SWPC · {l1_craft.upper()}" if l1_craft else "OFFICIAL NOAA SWPC TELEMETRY"
        d.text((796, y), fit_single_line(d, sw_hdr, f_sec, 352), fill=accent, font=f_sec)
        y += 26
        eta_txt = ""
        raw_eta = str(sw.get("earth_arrival_eta_utc") or "").strip()
        if raw_eta:
            try:
                eta_dt = dt.datetime.fromisoformat(raw_eta.replace("Z", "+00:00")).astimezone(CT)
                eta_txt = f"Earth ETA: {eta_dt.strftime('%-I:%M %p CT')}"
            except Exception:
                eta_txt = ""
        box_h = 122 if eta_txt else 100
        d.rounded_rectangle((794, y, 1148, y + box_h), radius=12, fill=(18, 34, 44), outline=card_border, width=1)
        f_sw20 = load_font(20, bold=True)
        d.text((810, y + 10), fit_single_line(d, f"G{g_sc.get('level', 0)} {g_sc.get('label', 'Quiet')} · R{r_sc.get('level', 0)} · S{s_sc.get('level', 0)}", f_sw20, 326), fill=accent, font=f_sw20)
        d.text((810, y + 40), fit_single_line(d, f"Live Kp: {float(sw.get('kp_current') or 0):.1f}  |  3-Day Peak Kp: {float(sw.get('kp_3day_max') or 0):.1f}", f_med, 326), fill=(255, 255, 255), font=f_med)
        bz = sw.get("solar_wind_bz_nt")
        spd = sw.get("solar_wind_speed_kms")
        sw_line = f"Solar Wind: {round(spd)} km/s" if spd else "Solar Wind: Monitoring"
        if bz is not None:
            sw_line += f" · Bz {bz:+.1f} nT"
        d.text((810, y + 68), fit_single_line(d, sw_line, f_small, 326), fill=(186, 204, 226), font=f_small)
        if eta_txt:
            d.text((810, y + 92), fit_single_line(d, f"{eta_txt} (Propagated from L1)", f_small, 326), fill=(125, 211, 252), font=f_small)
        y += box_h + 16
        d.text((796, y), "ARKANSAS AURORA OUTLOOK", fill=(148, 163, 184), font=load_font(11, bold=True))
        y += 18
        for ln in wrap_text(d, str(sw.get("arkansas_aurora_verdict") or "Monitoring northern horizon"), f_med, 350, max_lines=2):
            d.text((796, y), ln, fill=(52, 211, 153), font=f_med)
            y += 22
        y += 8
        tip_txt = str(sw.get("arkansas_aurora_detail") or "Look low on the northern horizon away from city lights; phone night mode picks up red/green glow first.")

    elif cat == "eclipse":
        ecl = cand["eclipse"]
        d.text((796, y), "ARKANSAS ECLIPSE VIEWING GUIDE", fill=accent, font=f_sec)
        y += 26
        d.text((796, y), fit_single_line(d, ecl["name"], f_big, 350), fill=(255, 255, 255), font=f_big)
        y += 38
        rows = [
            ("ARKANSAS TIME WINDOW", ecl["window_ct"], accent),
            ("WHERE TO LOOK", ecl["direction"], (241, 245, 249)),
        ]
        for rl, rv, rc in rows:
            d.text((796, y), rl, fill=(148, 163, 184), font=load_font(11, bold=True))
            for ln in wrap_text(d, rv, f_med, 350, max_lines=2):
                d.text((796, y + 16), ln, fill=rc, font=f_med)
                y += 22
            y += 26
        tip_txt = ecl["tip"]

    else:  # supermoon
        sm = cand["supermoon"]
        d.text((796, y), "PERIGEE FULL MOON TELEMETRY", fill=accent, font=f_sec)
        y += 28
        d.text((796, y), f"{sm['illum_pct']}% Illuminated", fill=(255, 255, 255), font=f_big)
        y += 34
        d.text((796, y), f"Distance: ~{sm['dist_mi']:,} miles ({sm['dist_km']:,} km)", fill=(125, 211, 252), font=f_med)
        y += 32
        d.text((796, y), "Best Time: At Sunset / Moonrise (Look East)", fill=(250, 204, 21), font=f_body)
        y += 32
        tip_txt = "Supermoons appear up to 14% larger and 30% brighter than distant Full Moons — best photographed low on the eastern horizon at moonrise."

    # Sky Forecast + Viewing Tip Box at bottom of right panel
    d.line((796, 512, 1146, 512), fill=(44, 58, 84), width=1)
    d.text((796, 524), "ARKANSAS SKY FORECAST & TIPS", fill=accent, font=load_font(12, bold=True))
    ty = 544
    for ln in wrap_text(d, sky_summary, f_body, 350, max_lines=2):
        d.text((796, ty), ln, fill=(241, 245, 249), font=f_body)
        ty += 20
    ty += 6
    for ln in wrap_text(d, tip_txt, f_small, 350, max_lines=3):
        d.text((796, ty), ln, fill=(186, 204, 226), font=f_small)
        ty += 18

    d.rounded_rectangle((796, 646, 1146, 680), radius=10, fill=(23, 37, 84))
    cta = "Arkansas Star Dome & Sky Guide: heelerwn.com/space-weather"
    cb = d.textbbox((0, 0), cta, font=load_font(11, bold=True))
    d.text((796 + (350 - (cb[2] - cb[0])) / 2, 657), cta, fill=(191, 219, 254), font=load_font(11, bold=True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG", optimize=True)
    return out_path


def build_space_event_post(
    state: dict[str, Any] | None = None,
    force_preview: bool = False,
    precomputed: dict[str, Any] | None = None,
) -> tuple[str, Path, dict[str, Any]] | None:
    now_ct = dt.datetime.now(CT)
    cand = precomputed or evaluate_space_event_candidate(state or {}, now_ct, force_preview=force_preview)
    if cand is None:
        return None

    hub_skies, sky_summary, sky_is_tonight_fallback = _fetch_ar_night_viewing_skies(cand["target_date"])
    sky_date_lbl = (
        "Tonight (Preview — event date beyond 7-day forecast)"
        if sky_is_tonight_fallback
        else cand["target_date"].strftime("%b %-d")
    )
    cat = cand["category"]
    sky_examples = []
    for hid, lbl in [("fayetteville-ar", "Northwest AR"), ("little-rock-ar", "Central AR"), ("jonesboro-ar", "Northeast AR"), ("el-dorado-ar", "South AR")]:
        sk = hub_skies.get(hid)
        if sk:
            lo_part = f", low near {sk['low_f']}°F" if sk["low_f"] is not None else ""
            sky_examples.append(f"{lbl}: {sk['condition']} ({sk['pop']}% precip{lo_part})")

    if cat == "meteor":
        md = cand["meteor"]
        sh = md["shower"]
        d_pk = md["days_until_peak"]
        if d_pk == 0:
            timing_note = f"PEAK NIGHT IS TONIGHT ({md['peak_date_label']})!"
        elif d_pk == 1:
            timing_note = f"1-DAY HEADS-UP: Peak night is tomorrow night ({md['peak_date_label']})."
        elif d_pk == 2:
            timing_note = f"2-DAY HEADS-UP: Peak night is in 2 nights ({md['peak_date_label']})."
        elif d_pk > 2:
            timing_note = f"UPCOMING SHOWER: Peak night is in {d_pk} nights ({md['peak_date_label']})."
        else:
            timing_note = f"ACTIVE NOW: {abs(d_pk)} night(s) past peak ({md['peak_date_label']}); meteors still visible."
        rate_line = (
            f"Current Approximate Rate Tonight: {md['current_rate_ar']} | Expected Peak Rate in Arkansas ({md['peak_date_label']}): {md['peak_rate_ar']}"
            if md["is_active"] and md["current_rate_ar"]
            else f"Expected Peak Rate in Arkansas ({md['peak_date_label']}): {md['peak_rate_ar']} (peak rate)"
        )
        facts = (
            f"Event: {sh['name']} Meteor Shower ({sh['parent']}, radiant in {sh['constellation']})\n"
            f"Timing Alert: {timing_note}\n"
            f"Rates: {rate_line}\n"
            f"Best Arkansas Viewing Window: {sh['best_window_ct']}\n"
            f"Where to Look: {sh['direction']}\n"
            f"Moonlight: {md['moon_label']}\n"
            f"Arkansas Sky Forecast ({sky_date_lbl}): {sky_summary} | {' ; '.join(sky_examples)}\n"
            f"Viewing Tip: {sh['tip']}\n"
            "Required link at end: https://heelerwn.com/space-weather"
        )
        fallback = (
            f"🌠 {cand['title']}\n\n"
            f"• Rates in Arkansas: {rate_line}.\n"
            f"• Best Time & Direction: {sh['best_window_ct']} — look {sh['direction']} ({md['moon_label']}).\n"
            f"• Arkansas Sky Forecast: {sky_summary}\n"
            f"• Tip: {sh['tip']}\n\n"
            "Live Arkansas Star Dome, Moon phases & meteor guide: https://heelerwn.com/space-weather"
        )
    elif cat in ("aurora_urgent", "aurora_watch", "solar_flare"):
        sw = cand["space_weather"]
        facts = (
            f"Event: {cand['title']}\n"
            f"Official NOAA SWPC Scales: G{(sw.get('g_scale') or {}).get('level', 0)} / R{(sw.get('r_scale') or {}).get('level', 0)} / S{(sw.get('s_scale') or {}).get('level', 0)}\n"
            f"Kp Index: Live Kp {float(sw.get('kp_current') or 0):.1f} | 3-Day Peak Kp {float(sw.get('kp_3day_max') or 0):.1f}\n"
            f"Arkansas Aurora Verdict: {sw.get('arkansas_aurora_verdict', '')} — {sw.get('arkansas_aurora_detail', '')}\n"
            f"Arkansas Sky Forecast Tonight: {sky_summary} | {' ; '.join(sky_examples)}\n"
            "IMPORTANT: Be honest about Arkansas aurora visibility (look low on the northern horizon away from city lights; camera/phone night mode often reveals red/green glow before bare eyes).\n"
            "Required link at end: https://heelerwn.com/space-weather"
        )
        fallback = (
            f"🌌 {cand['title']}\n\n"
            f"• Official NOAA SWPC: Live Kp {float(sw.get('kp_current') or 0):.1f} (3-day peak Kp {float(sw.get('kp_3day_max') or 0):.1f}).\n"
            f"• Arkansas Outlook: {sw.get('arkansas_aurora_verdict', '')}.\n"
            f"• Arkansas Sky Forecast: {sky_summary}\n\n"
            "Track live NOAA aurora oval, Kp index & Arkansas skies: https://heelerwn.com/space-weather"
        )
    elif cat == "eclipse":
        ecl = cand["eclipse"]
        facts = (
            f"Event: {ecl['name']} on {ecl['event_date'].strftime('%A, %B %-d, %Y')} ({'TONIGHT/TODAY' if cand['days_until'] == 0 else 'in 3 days'})\n"
            f"Arkansas Viewing Window: {ecl['window_ct']} | Direction: {ecl['direction']}\n"
            f"Details: {ecl['detail']}\n"
            f"Safety / Viewing Tip: {ecl['tip']}\n"
            f"Arkansas Sky Forecast: {sky_summary} | {' ; '.join(sky_examples)}\n"
            "Required link at end: https://heelerwn.com/space-weather"
        )
        fallback = (
            f"🌑 {cand['title']}\n\n"
            f"• Viewing Window: {ecl['window_ct']} (look {ecl['direction']}).\n"
            f"• Arkansas Sky Forecast: {sky_summary}\n"
            f"• Viewing Tip: {ecl['tip']}\n\n"
            "Full Arkansas Night Sky & Space Weather guide: https://heelerwn.com/space-weather"
        )
    else:
        sm = cand["supermoon"]
        facts = (
            f"Event: Arkansas Supermoon Tonight ({cand['target_date'].strftime('%A, %B %-d, %Y')})\n"
            f"Moon Telemetry: {sm['illum_pct']}% illuminated, ~{sm['dist_mi']:,} miles from Earth (perigee Full Moon)\n"
            f"Arkansas Sky Forecast Tonight: {sky_summary} | {' ; '.join(sky_examples)}\n"
            "Required link at end: https://heelerwn.com/space-weather"
        )
        fallback = (
            f"🌕 {cand['title']}\n\n"
            f"• Perigee Full Moon: {sm['illum_pct']}% lit at ~{sm['dist_mi']:,} miles away — look east around sunset/moonrise.\n"
            f"• Arkansas Sky Forecast: {sky_summary}\n\n"
            "Live Moon phases & interactive Arkansas Star Dome: https://heelerwn.com/space-weather"
        )

    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write an engaging, plain-English Arkansas Night Sky / Space Weather Facebook post for Arkansas families from these exact verified facts "
        "(1 fresh headline — NEVER open with 'Good morning Arkansas!', instead lead directly with the sky event — followed by 3–4 short '•' bullets and the exact heelerwn.com/space-weather link):\n"
        + facts,
        max_tokens=300,
        post_kind="space",
    )
    if not ai_text:
        ai_text = fallback
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nInteractive Arkansas Star Dome & Space Weather: https://heelerwn.com/space-weather"

    img_path = render_space_event_graphic(
        cand,
        hub_skies,
        sky_summary,
        PREVIEW_DIR / "fb_space_latest.png",
        sky_is_tonight_fallback=sky_is_tonight_fallback,
    )
    return ai_text, img_path, cand


# ---------------------------------------------------------------------------
# Official Meta Graph API Publisher (Zero Third-Party SaaS)
# ---------------------------------------------------------------------------
def fb_verify_token(page_id: str, token: str, version: str = "v22.0") -> dict[str, Any]:
    _validate_fb_target(page_id, version)
    # Pass Page Access Token in Authorization: Bearer header (never in URL query string)
    req = urllib.request.Request(
        f"https://graph.facebook.com/{version}/{page_id}?fields=id,name,link",
        headers={
            "Authorization": f"Bearer {token}",
            "User-Agent": "HeelerFBPoster/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read(256 * 1024).decode("utf-8"))


def _reconcile_recent_page_posts(cfg: dict[str, str], state: dict[str, Any], now_ct: dt.datetime, now_ts: float) -> None:
    """Sync recent Facebook Page posts published by a peer node (e.g. K1 failover) so Primary/K1 never double-post after failback."""
    last_sync = float(state.get("last_graph_reconcile_ts") or 0)
    if (now_ts - last_sync) < 30 * 60:
        return
    page_id = cfg.get("FB_PAGE_ID", "").strip()
    token = cfg.get("FB_PAGE_ACCESS_TOKEN", "").strip()
    ver = cfg.get("FB_GRAPH_VERSION", "v22.0").strip() or "v22.0"
    if not (page_id and token):
        return
    try:
        _validate_fb_target(page_id, ver)
        req = urllib.request.Request(
            f"https://graph.facebook.com/{ver}/{page_id}/posts?fields=id,created_time,message&limit=5",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "HeelerFBPoster/1.0"},
        )
        with urllib.request.urlopen(req, timeout=8) as r:
            body = json.loads(r.read(256 * 1024).decode("utf-8", errors="replace"))
        items = body.get("data") if isinstance(body, dict) else []
        if not isinstance(items, list):
            return
        state["last_graph_reconcile_ts"] = now_ts
        recent = state.get("recent_posts") or []
        known_ids = {str(rec.get("post_id") or "") for rec in recent if isinstance(rec, dict)}
        known_fps: list[tuple[float, str]] = []
        for rec in recent:
            if not isinstance(rec, dict):
                continue
            hl = str(rec.get("headline") or "").strip().lower()
            raw_ts = str(rec.get("ts") or "")
            if hl and raw_ts:
                try:
                    known_fps.append((dt.datetime.fromisoformat(raw_ts).timestamp(), hl))
                except Exception:
                    pass
        today_str = now_ct.strftime("%Y-%m-%d")
        changed = False
        # Iterate oldest-first so appended entries preserve chronological recent_posts ordering
        for item in reversed(items):
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id") or "")
            raw_ct = str(item.get("created_time") or "")
            msg = str(item.get("message") or "")
            if not pid or pid in known_ids or not raw_ct:
                continue
            # Also match bare photo post IDs against "<page_id>_<post_id>"
            bare_pid = pid.split("_", 1)[1] if "_" in pid else pid
            if bare_pid in known_ids:
                continue
            try:
                # Graph API ISO timestamp (e.g. 2026-12-28T13:30:05+0000)
                parsed_dt = dt.datetime.strptime(raw_ct, "%Y-%m-%dT%H:%M:%S%z")
            except ValueError:
                try:
                    parsed_dt = dt.datetime.fromisoformat(raw_ct.replace("Z", "+00:00"))
                except Exception:
                    continue
            post_ts = parsed_dt.timestamp()
            if (now_ts - post_ts) > 24 * 3600:
                continue
            headline = _extract_first_line(msg)
            hl_low = headline.strip().lower()
            if hl_low and any(abs(post_ts - k_ts) <= 90.0 and k_hl == hl_low for k_ts, k_hl in known_fps):
                known_ids.add(pid)
                continue
            post_ct = parsed_dt.astimezone(CT)
            low_m = msg.lower()
            kind = "external"
            if "heelerwn.com/severe" in low_m:
                is_overnight_sev = (
                    "overnight severe" in low_m
                    or "storms after dark" in low_m
                    or (("overnight" in low_m or "after dark" in low_m or "before bed" in low_m) and 18 <= post_ct.hour <= 23)
                )
                if is_overnight_sev:
                    kind = "overnight_severe"
                    if post_ts > float(state.get("last_overnight_severe_ts") or 0):
                        state["last_overnight_severe_ts"] = post_ts
                        state["last_overnight_severe_date"] = post_ct.strftime("%Y-%m-%d")
                else:
                    kind = "severe"
                    if post_ts > float(state.get("last_severe_ts") or 0):
                        state["last_severe_ts"] = post_ts
                    if post_ts > float(state.get("last_severe_external_ts") or 0):
                        state["last_severe_external_ts"] = post_ts
                        ext_rank = 2
                        if "high risk" in low_m or "level 5" in low_m:
                            ext_rank = 5
                        elif "moderate risk" in low_m or "level 4" in low_m:
                            ext_rank = 4
                        elif "enhanced risk" in low_m or "level 3" in low_m:
                            ext_rank = 3
                        elif "slight risk" in low_m or "level 2" in low_m:
                            ext_rank = 2
                        elif "marginal risk" in low_m or "level 1" in low_m:
                            ext_rank = 1
                        state["last_severe_external_rank"] = ext_rank
            elif "heelerwn.com/space-weather" in low_m:
                kind = "space"
                if post_ts > float(state.get("last_space_ts") or 0):
                    state["last_space_ts"] = post_ts
                if any(tok in low_m for tok in ("aurora", "northern lights", "geomagnetic", "kp ")):
                    if post_ts > float(state.get("last_aurora_ts") or 0):
                        state["last_aurora_ts"] = post_ts
            elif "heelerwn.com/long-range" in low_m:
                kind = "longrange"
                if post_ts > float(state.get("last_longrange_ts") or 0):
                    state["last_longrange_ts"] = post_ts
            elif "heelerwn.com/precip" in low_m:
                kind = "winter"
                if post_ts > float(state.get("last_winter_ts") or 0):
                    state["last_winter_ts"] = post_ts
            elif (
                post_ct.strftime("%Y-%m-%d") == today_str
                and 6 <= post_ct.hour <= 9
                and "#arkansasweather" in low_m
                and not any(
                    excl in low_m
                    for excl in (
                        "#arkansassevereweather",
                        "#arkansaswinter",
                        "#arkansasweekend",
                        "#santatracker",
                        "tornado watch",
                        "tornado warning",
                        "severe thunderstorm watch",
                        "severe thunderstorm warning",
                        "flash flood warning",
                        "blizzard warning",
                        "ice storm warning",
                        "winter storm warning",
                    )
                )
            ):
                kind = "morning"
                state["last_morning_date"] = today_str
                if post_ts > float(state.get("last_morning_ts") or 0):
                    state["last_morning_ts"] = post_ts
            state.setdefault("recent_posts", []).append(
                {
                    "kind": kind,
                    "post_id": pid,
                    "ts": post_ct.isoformat(),
                    "headline": headline,
                    "preview": msg[:180],
                }
            )
            known_ids.add(pid)
            if hl_low:
                known_fps.append((post_ts, hl_low))
            changed = True
        if changed:
            state["recent_posts"] = (state.get("recent_posts") or [])[-30:]
        # Always persist last_graph_reconcile_ts after a successful Graph poll so 5-min timers honor the 30-min cadence
        save_state(state)
    except Exception:
        pass


def fb_publish_photo_post(
    page_id: str,
    token: str,
    message: str,
    image_path: Path,
    version: str = "v22.0",
) -> dict[str, Any]:
    _validate_fb_target(page_id, version)
    safe_message = _scrub_untrusted_urls(message)
    boundary = f"----HeelerFB{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        parts.append(value.encode("utf-8"))
        parts.append(b"\r\n")

    add_field("message", safe_message)
    add_field("published", "true")

    ctype = mimetypes.guess_type(str(image_path))[0] or "image/png"
    parts.append(f"--{boundary}\r\n".encode())
    parts.append(
        f'Content-Disposition: form-data; name="source"; filename="{image_path.name}"\r\n'.encode()
    )
    parts.append(f"Content-Type: {ctype}\r\n\r\n".encode())
    parts.append(image_path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())

    body = b"".join(parts)
    req = urllib.request.Request(
        f"https://graph.facebook.com/{version}/{page_id}/photos",
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "HeelerFBPoster/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read(256 * 1024).decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw_err = err.read(4096).decode("utf-8", errors="replace")
        try:
            err_obj = (json.loads(raw_err) or {}).get("error") or {}
            summary = f"type={err_obj.get('type')} code={err_obj.get('code')} subcode={err_obj.get('error_subcode')}"
        except Exception:
            summary = raw_err[:180]
        raise RuntimeError(f"Meta Graph API HTTP {err.code}: {summary}") from err


def _ping_indexnow_on_post(kind: str, message: str) -> None:
    """Best-effort 4s IndexNow search-engine refresh for active severe alerts & forecast updates."""
    try:
        urls = ["https://heelerwn.com/", "https://heelerwn.com/rss.xml"]
        if kind in ("alert", "severe", "overnight_severe"):
            urls.append("https://heelerwn.com/severe")
        elif kind == "winter":
            urls.append("https://heelerwn.com/precip")
        elif kind == "longrange":
            urls.append("https://heelerwn.com/long-range")
        elif kind == "space":
            urls.append("https://heelerwn.com/space-weather")
        seen = set(urls)
        for m in re.finditer(r"\b([A-Za-z. ]{3,22})\s+County\b", message or ""):
            cslug = re.sub(r"[^a-z0-9]+", "-", m.group(1).strip().lower()).strip("-")
            if cslug:
                u = f"https://heelerwn.com/county/{cslug}-county-ar"
                if u not in seen:
                    seen.add(u)
                    urls.append(u)
        payload = json.dumps(
            {
                "host": "heelerwn.com",
                "key": "b7e4c9a2f1084d639e51a7c8203f6b4d",
                "keyLocation": "https://heelerwn.com/b7e4c9a2f1084d639e51a7c8203f6b4d.txt",
                "urlList": urls[:50],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.indexnow.org/indexnow",
            data=payload,
            headers={"Content-Type": "application/json; charset=utf-8", "User-Agent": "HeelerWeatherNetwork-IndexNow/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            if resp.status in (200, 202):
                print(f"[fb-poster] IndexNow instant refresh OK ({len(urls)} URLs for {kind})")
    except Exception:
        pass


def _append_fb_hashtags(kind: str, message: str) -> str:
    """Append 3 clean, standardized Arkansas local discovery hashtags without duplication."""
    tag_map = {
        "morning": ["#ArkansasWeather", "#ARwx", "#Arkansas"],
        "weekend": ["#ArkansasWeather", "#ARwx", "#ArkansasWeekend"],
        "holiday": ["#ArkansasWeather", "#ARwx", "#Arkansas"],
        "severe": ["#ARwx", "#ArkansasWeather", "#ArkansasSevereWeather"],
        "overnight_severe": ["#ARwx", "#ArkansasWeather", "#ArkansasSevereWeather"],
        "alert": ["#ARwx", "#ArkansasWeather", "#ArkansasSevereWeather"],
        "winter": ["#ARwx", "#ArkansasWeather", "#ArkansasWinter"],
        "longrange": ["#ARwx", "#ArkansasWeather", "#ArkansasForecast"],
        "space": ["#ArkansasWeather", "#ARwx", "#ArkansasNightSky"],
        "santa": ["#ArkansasWeather", "#ARwx", "#SantaTracker"],
    }
    tags = tag_map.get(kind, ["#ArkansasWeather", "#ARwx"])
    low = (message or "").lower()
    missing = [t for t in tags if t.lower() not in low]
    if not missing:
        return message
    return (message or "").rstrip() + "\n\n" + " ".join(missing)


def deliver(
    cfg: dict[str, str],
    state: dict[str, Any],
    kind: str,
    message: str,
    img_path: Path,
    dry_run: bool,
) -> bool:
    page_id = cfg.get("FB_PAGE_ID", "").strip()
    token = cfg.get("FB_PAGE_ACCESS_TOKEN", "").strip()
    ver = cfg.get("FB_GRAPH_VERSION", "v22.0").strip() or "v22.0"
    final_msg = _append_fb_hashtags(kind, message)

    if dry_run or cfg.get("FB_DRY_RUN") == "1" or not (page_id and token):
        print(f"\n=== [DRY-RUN:{kind.upper()}] Graphic: {img_path} ===")
        print(final_msg)
        print("=" * 60)
        return False

    res = fb_publish_photo_post(page_id, token, final_msg, img_path, ver)
    post_id = res.get("post_id") or res.get("id") or "unknown"
    print(f"[fb-poster] Published {kind} post -> Meta post_id={post_id}")
    _ping_indexnow_on_post(kind, final_msg)
    state.setdefault("recent_posts", []).append(
        {
            "kind": kind,
            "post_id": post_id,
            "ts": dt.datetime.now(CT).isoformat(),
            "headline": _extract_first_line(final_msg),
            "preview": final_msg[:180],
        }
    )
    return True


# ---------------------------------------------------------------------------
# Autonomous 5-Minute Scheduler Tick
# ---------------------------------------------------------------------------
def run_daemon_tick(cfg: dict[str, str]) -> None:
    import fcntl

    if cfg.get("FB_ENABLED", "1") != "1":
        print("[fb-poster] Disabled (FB_ENABLED != 1); skipping.")
        return
    if not (cfg.get("FB_PAGE_ID") and cfg.get("FB_PAGE_ACCESS_TOKEN")):
        print("[fb-poster] Waiting for Meta credentials in ~/.config/heeler-weather/facebook.env")
        return

    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    lock_path = STATE_FILE.parent / ".fb_autoposter.lock"
    lock_fp = open(lock_path, "w")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fp.close()
        print("[fb-poster] Previous tick still running; skipping overlapping tick.")
        return

    try:
        _run_daemon_tick_locked(cfg)
    finally:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fp.close()


def _run_daemon_tick_locked(cfg: dict[str, str]) -> None:
    state = load_state()
    now_ct = dt.datetime.now(CT)
    now_ts = dt.datetime.now(dt.timezone.utc).timestamp()
    today_str = now_ct.strftime("%Y-%m-%d")
    is_outlook_tick = (now_ct.minute % 5 == 0)

    # 1. Urgent High-Impact NWS Warnings (checked EVERY 1 minute, up to 3 simultaneous warnings/tick!)
    #    Non-warning alerts (e.g. Tornado Watch) remain on the regular 5-minute tick (max 1/tick);
    #    Severe Thunderstorm Watches remain excluded per is_high_impact_ar_alert.
    try:
        alerts_resp = http_get_json(f"{API_BASE}/api/alerts", 15)
        alerts = alerts_resp.get("alerts") if isinstance(alerts_resp, dict) else []
        def _alert_sort_key(a: dict[str, Any]) -> tuple[int, int]:
            ev_l = str(a.get("event") or "").lower()
            if a.get("is_emergency"):
                return (0, 0)
            if "tornado warning" in ev_l:
                return (1, 0)
            if "warning" in ev_l:
                return (2, 0 if a.get("damage_threat") in ("DESTRUCTIVE", "CONSIDERABLE") else 1)
            if "tornado watch" in ev_l:
                return (3, 0 if a.get("is_pds") else 1)
            return (4, 0)

        # Self-heal backfill: record any currently active Tornado Watches that were already
        # posted before posted_tornado_watches tracking existed so routine NWS updates tonight skip cleanly.
        existing_watch_aids = {
            str(w.get("aid") or "")
            for w in state.get("posted_tornado_watches", [])
            if isinstance(w, dict) and w.get("aid")
        }
        backfilled_watch = False
        for al in alerts or []:
            aid0 = str(al.get("id") or "")
            ev0 = str(al.get("event") or "").lower()
            if (
                aid0
                and "tornado watch" in ev0
                and aid0 in state.get("posted_alert_ids", {})
                and aid0 not in existing_watch_aids
                and is_high_impact_ar_alert(al)
            ):
                posted_ts0 = float(state["posted_alert_ids"].get(aid0, now_ts))
                _record_posted_tornado_watch(state, al, posted_ts0, aid=aid0)
                existing_watch_aids.add(aid0)
                backfilled_watch = True
        if backfilled_watch:
            save_state(state)

        warnings_posted = 0
        non_warning_posted = False
        for al in sorted(alerts or [], key=_alert_sort_key):
            aid = str(al.get("id") or "")
            if not aid or aid in state.get("posted_alert_ids", {}):
                continue
            if not is_high_impact_ar_alert(al):
                continue
            ev_lower = str(al.get("event") or "").lower()
            is_warning = ("warning" in ev_lower) or bool(al.get("is_emergency"))
            is_tor_watch = "tornado watch" in ev_lower
            if is_warning:
                if warnings_posted >= 3:
                    continue
            else:
                # Apply the 1-min fast path & multi-post burst to Warnings ONLY
                if (not is_outlook_tick) or non_warning_posted or warnings_posted > 0:
                    continue
            if is_tor_watch:
                dup_watch, dup_reason = _is_duplicate_tornado_watch(al, state, now_ts)
                if dup_watch:
                    print(f"[fb-poster] Skipping duplicate Tornado Watch update ({dup_reason}): {aid}", file=sys.stderr)
                    state.setdefault("posted_alert_ids", {})[aid] = now_ts
                    save_state(state)
                    continue
            area_key = f"{ev_lower[:24]}:{str(al.get('area_desc') or 'ar')[:48]}"
            last_cty = float(state.get("last_alert_county_ts", {}).get(area_key, 0))
            is_urgent_tor = "tornado warning" in ev_lower or bool(al.get("is_emergency"))
            if not is_urgent_tor and (now_ts - last_cty) < 15 * 60:
                continue
            msg, img = build_alert_post(al)
            if deliver(cfg, state, "alert", msg, img, dry_run=False):
                state.setdefault("posted_alert_ids", {})[aid] = now_ts
                state.setdefault("last_alert_county_ts", {})[area_key] = now_ts
                if is_tor_watch:
                    _record_posted_tornado_watch(state, al, now_ts, aid=aid)
                save_state(state)  # Persist immediately so a later timeout can never double-post
                if is_warning:
                    warnings_posted += 1
                else:
                    non_warning_posted = True
    except Exception as exc:
        print(f"[fb-poster] Alert check error: {exc}", file=sys.stderr)

    # Routine outlooks (Morning, Severe, Long-Range, Santa) stay on the exact 5-minute cadence
    # so 1-minute warning checks add near-zero CPU/LLM load during quiet weather.
    if not is_outlook_tick:
        return

    # Reconcile recent Facebook Page posts published by a peer node (K1 <-> Primary) at most every 30 min
    _reconcile_recent_page_posts(cfg, state, now_ct, now_ts)

    # Cap non-alert posts to 1 per 5-min outlook tick so one tick never exceeds systemd TimeoutStartSec
    non_alert_posted = False

    # 2. Daily Morning Briefing (6:25 AM – 8:30 AM Central, strictly once/day)
    m_hour = int(cfg.get("FB_MORNING_HOUR", "6"))
    m_min = int(cfg.get("FB_MORNING_MIN", "30"))
    in_morning_window = (
        (now_ct.hour > m_hour or (now_ct.hour == m_hour and now_ct.minute >= m_min))
        and now_ct.hour < 9
    )
    if not non_alert_posted and in_morning_window and state.get("last_morning_date") != today_str:
        try:
            msg, img = build_morning_post()
            if deliver(cfg, state, "morning", msg, img, dry_run=False):
                state["last_morning_date"] = today_str
                state["last_morning_ts"] = now_ts
                save_state(state)
                non_alert_posted = True
        except Exception as exc:
            print(f"[fb-poster] Morning post error: {exc}", file=sys.stderr)

    # 3. Severe Weather Outlook:
    #    - Day 1 Enhanced+ (3/5+): 24/7 anytime, zero spacing delay
    #    - Day 1 Slight (2/5): 8:00 AM–9:59 PM CT + allows 1 automatic afternoon pre-storm refresh (1–6:59 PM CT, >=6.5h after morning Day 1 post)
    #    - Routine Days 2–8: 9:00 AM–9:59 PM CT, spaced >=2.5h after Morning/other non-alert posts (unless SPC tier or Stronger-Storm Zone upgraded!)
    #    - Stronger-Storm Zone (SPC CIG or Heeler Sig) is encoded in coarse_sig (:s0/:s1) so newly added Sig zones fire an immediate update.
    if not non_alert_posted:
        try:
            cand = evaluate_severe_candidate()
            if cand is not None:
                rank, sig, payload_c, is_ext_c, mode_lbl = cand
                is_day1 = (not is_ext_c) and (str(payload_c.get("outlook_day") or "") == "1" or "day 1" in mode_lbl.lower())
                is_day1_urgent = is_day1 and rank >= 3
                elapsed = now_ts - float(state.get("last_severe_ts", 0))
                since_any_non_alert = now_ts - _last_non_alert_post_ts(state)
                min_cd = 24 * 3600 if is_ext_c else 6 * 3600

                coarse_sig = compute_severe_coarse_sig(cand)
                prev_sig = str(state.get("last_severe_sig") or "")
                sig_base = coarse_sig.rsplit(":s", 1)[0] if ":s" in coarse_sig else coarse_sig
                day_prefix = ":".join(coarse_sig.split(":")[:2])
                same_day_prev = prev_sig.startswith(f"{day_prefix}:")
                same_sig = (coarse_sig == prev_sig) or (prev_sig == sig_base)
                sig_upgraded = coarse_sig.endswith(":s1") and prev_sig == f"{sig_base}:s0"
                # Scope rank upgrade cleanly to the same target day (or any brand-new higher-tier day!),
                # while respecting peer-reconciled cooldown after K1 failback unless tier strictly increased.
                ext_severe_ts = float(state.get("last_severe_external_ts") or 0)
                last_severe_ts = float(state.get("last_severe_ts") or 0)
                if ext_severe_ts > 0 and ext_severe_ts >= last_severe_ts - 1.0 and elapsed < min_cd:
                    rank_upgraded = rank > int(state.get("last_severe_external_rank") or 2)
                    sig_upgraded = False
                else:
                    rank_upgraded = (
                        (rank > int(state.get("last_severe_rank", 0)))
                        if same_day_prev
                        else (rank >= 2 and not same_sig)
                    )
                upgraded_any = rank_upgraded or sig_upgraded

                target_d_iso = (_active_convective_base_date()).isoformat()
                day1_afternoon_refresh = (
                    is_day1
                    and (13 <= now_ct.hour <= 18)
                    and (elapsed >= 6.5 * 3600)
                    and (state.get("last_day1_afternoon_date") != target_d_iso)
                    and prev_sig.startswith(f"d1:{target_d_iso}:")
                )

                if is_day1_urgent:
                    window_ok = True
                    spacing_ok = True
                elif is_day1:
                    window_ok = 8 <= now_ct.hour <= 21
                    spacing_ok = True
                else:
                    window_ok = 9 <= now_ct.hour <= 21
                    spacing_ok = upgraded_any or (since_any_non_alert >= 2.5 * 3600)

                should_post_severe = (
                    window_ok
                    and spacing_ok
                    and (day1_afternoon_refresh or ((elapsed >= min_cd or upgraded_any) and not same_sig))
                )
                if should_post_severe:
                    res = build_severe_post(force_preview=False, precomputed=cand)
                    if res is not None:
                        msg, img, rank, _ = res
                        if deliver(cfg, state, "severe", msg, img, dry_run=False):
                            state["last_severe_ts"] = now_ts
                            state["last_severe_rank"] = rank
                            state["last_severe_sig"] = coarse_sig
                            if day1_afternoon_refresh:
                                state["last_day1_afternoon_date"] = target_d_iso
                            save_state(state)
                            non_alert_posted = True
        except Exception as exc:
            print(f"[fb-poster] Severe outlook check error: {exc}", file=sys.stderr)

    # 3b. Overnight Severe Outlook (Dedicated bedtime Arkansas safety briefing: 7:00–9:30 PM Central on active nights!)
    #     Runs strictly once per convective night independently of daytime severe posts when storms arrive after dark.
    ov_start_h = int(cfg.get("FB_OVERNIGHT_START_HOUR", "19"))
    ov_end_h = int(cfg.get("FB_OVERNIGHT_END_HOUR", "21"))
    in_overnight_window = (
        (ov_start_h <= now_ct.hour < ov_end_h)
        or (now_ct.hour == ov_end_h and now_ct.minute <= 30)
    )
    if not non_alert_posted and in_overnight_window:
        try:
            target_d_iso = _active_convective_base_date().isoformat()
            if state.get("last_overnight_severe_date") != target_d_iso:
                cand_ov = evaluate_overnight_severe_candidate()
                if cand_ov is not None:
                    ov_rank, ov_date_iso, ov_payload, _ = cand_ov
                    since_any = now_ts - _last_non_alert_post_ts(state)
                    ov_urgent = (
                        ov_rank >= 3
                        or _severe_has_sig_zone(ov_payload)
                        or bool((ov_payload.get("storm_environment") or {}).get("nocturnal_tornado_risk"))
                    )
                    if ov_urgent or since_any >= 90 * 60:
                        res_ov = build_overnight_severe_post(force_preview=False, precomputed=cand_ov)
                        if res_ov is not None:
                            msg_ov, img_ov, _, _ = res_ov
                            if deliver(cfg, state, "overnight_severe", msg_ov, img_ov, dry_run=False):
                                state["last_overnight_severe_date"] = ov_date_iso
                                state["last_overnight_severe_ts"] = now_ts
                                save_state(state)
                                non_alert_posted = True
        except Exception as exc:
            print(f"[fb-poster] Overnight severe check error: {exc}", file=sys.stderr)

    # 3c. Arkansas Winter Weather Forecast (Snow, Freezing Rain / Glaze Ice & Official NOAA WSSI):
    #     - Tier 3 (High-Impact Ice >=0.20" / Snow >=4" / WSSI Major+): 6:00 AM–10:59 PM CT, 6h cooldown (immediate on upgrade!)
    #     - Tier 2 (Moderate Ice >=0.08" / Snow >=1.5" / WSSI Moderate): 7:30 AM–9:59 PM CT, 10h cooldown
    #     - Tier 1 (Light Snow >=0.5" / Light Glaze >=0.02" / WSSI Minor): 8:00 AM–8:59 PM CT, 18h cooldown, >=2.5h post spacing
    if not non_alert_posted:
        try:
            cand_w = evaluate_winter_candidate(force_preview=False)
            if cand_w is not None:
                w_rank = int(cand_w["rank"])
                w_sig = str(cand_w["sig"])
                elapsed_w = now_ts - float(state.get("last_winter_ts", 0))
                prev_w_rank = int(state.get("last_winter_rank", 0))
                prev_w_sig = str(state.get("last_winter_sig", ""))
                upgraded_w = w_rank > prev_w_rank and elapsed_w >= 2 * 3600
                since_any_w = now_ts - _last_non_alert_post_ts(state)
                if w_rank >= 3:
                    w_win_ok = 6 <= now_ct.hour <= 22
                    w_cd = 6 * 3600
                    w_space_ok = True
                elif w_rank == 2:
                    w_win_ok = (now_ct.hour > 7 or (now_ct.hour == 7 and now_ct.minute >= 30)) and now_ct.hour <= 21
                    w_cd = 10 * 3600
                    w_space_ok = upgraded_w or since_any_w >= 90 * 60
                else:
                    w_win_ok = 8 <= now_ct.hour <= 20
                    w_cd = 18 * 3600
                    w_space_ok = upgraded_w or since_any_w >= 2.5 * 3600
                same_w_sig = (w_sig == prev_w_sig) and (elapsed_w < 18 * 3600)
                if w_win_ok and w_space_ok and (upgraded_w or (elapsed_w >= w_cd and not same_w_sig)):
                    res_w = build_winter_post(force_preview=False, precomputed=cand_w)
                    if res_w is not None:
                        msg_w, img_w, r_w, sig_w = res_w
                        if deliver(cfg, state, "winter", msg_w, img_w, dry_run=False):
                            state["last_winter_ts"] = now_ts
                            state["last_winter_rank"] = r_w
                            state["last_winter_sig"] = sig_w
                            save_state(state)
                            non_alert_posted = True
        except Exception as exc:
            print(f"[fb-poster] Winter weather check error: {exc}", file=sys.stderr)

    # 3d. Night-Before Arkansas Holiday Outlook (5:30 PM – 8:30 PM Central the evening before major holidays)
    #     Runs strictly once per holiday date, after Warnings/Severe/Overnight Severe/Winter priority checks.
    hol_start_h = int(cfg.get("FB_HOLIDAY_START_HOUR", "17"))
    hol_start_m = int(cfg.get("FB_HOLIDAY_START_MIN", "30"))
    hol_end_h = int(cfg.get("FB_HOLIDAY_END_HOUR", "20"))
    hol_end_m = int(cfg.get("FB_HOLIDAY_END_MIN", "30"))
    now_mins = now_ct.hour * 60 + now_ct.minute
    in_holiday_window = (hol_start_h * 60 + hol_start_m) <= now_mins <= (hol_end_h * 60 + hol_end_m)
    if not non_alert_posted and in_holiday_window:
        tomorrow_d = (now_ct + dt.timedelta(days=1)).date()
        if get_holiday_for_date(tomorrow_d) is not None and state.get("last_holiday_date") != tomorrow_d.isoformat():
            since_any_h = now_ts - _last_non_alert_post_ts(state)
            # Space >=90m after routine daytime posts, but always publish in the final 45 min of window so holidays aren't missed
            if since_any_h >= 90 * 60 or now_mins >= (hol_end_h * 60 + hol_end_m - 45):
                try:
                    res_h = build_holiday_post(target_date=tomorrow_d, force_preview=False)
                    if res_h is not None:
                        msg_h, img_h, hol_iso, _hol_name = res_h
                        if deliver(cfg, state, "holiday", msg_h, img_h, dry_run=False):
                            state["last_holiday_date"] = hol_iso
                            state["last_holiday_ts"] = now_ts
                            save_state(state)
                            non_alert_posted = True
                except Exception as exc:
                    print(f"[fb-poster] Holiday outlook error: {exc}", file=sys.stderr)

    # 3e. Friday Afternoon Arkansas Weekend Outlook (3:30 PM – 5:30 PM Central every Friday for Sat & Sun)
    #     Runs strictly once per weekend (skips if Saturday is a major US holiday covered by Step 3d).
    wk_start_h = int(cfg.get("FB_WEEKEND_START_HOUR", "15"))
    wk_start_m = int(cfg.get("FB_WEEKEND_START_MIN", "30"))
    wk_end_h = int(cfg.get("FB_WEEKEND_END_HOUR", "17"))
    wk_end_m = int(cfg.get("FB_WEEKEND_END_MIN", "30"))
    in_weekend_window = (
        now_ct.weekday() == 4
        and (wk_start_h * 60 + wk_start_m) <= now_mins <= (wk_end_h * 60 + wk_end_m)
    )
    if not non_alert_posted and in_weekend_window:
        sat_d = (now_ct + dt.timedelta(days=1)).date()
        if get_holiday_for_date(sat_d) is None and state.get("last_weekend_sat_date") != sat_d.isoformat():
            since_any_wk = now_ts - _last_non_alert_post_ts(state)
            if since_any_wk >= 90 * 60 or now_mins >= (wk_end_h * 60 + wk_end_m - 45):
                try:
                    res_wk = build_weekend_post(force_preview=False)
                    if res_wk is not None:
                        msg_wk, img_wk, sat_iso_wk = res_wk
                        if deliver(cfg, state, "weekend", msg_wk, img_wk, dry_run=False):
                            state["last_weekend_sat_date"] = sat_iso_wk
                            state["last_weekend_ts"] = now_ts
                            save_state(state)
                            non_alert_posted = True
                except Exception as exc:
                    print(f"[fb-poster] Weekend outlook error: {exc}", file=sys.stderr)

    # 4. Long-Range / Winter Snow Potential:
    #    - Afternoon/early evening engagement window (1:00 PM–7:59 PM CT) & >=3h after any non-alert post
    #    - 48h cooldown during active snow (>=30% dusting / >=15% 1"+) or holiday windows; 72h during quiet patterns
    #    - 12h early override if snow dusting >=30% AND jumped +20%+
    if not non_alert_posted and 13 <= now_ct.hour <= 19 and (now_ts - _last_non_alert_post_ts(state)) >= 3 * 3600:
        try:
            cand_lr = evaluate_longrange_candidate()
            if cand_lr is not None:
                _, snow_pct, is_active_event = cand_lr
                elapsed = now_ts - float(state.get("last_longrange_ts", 0))
                lr_cd = 48 * 3600 if is_active_event else 72 * 3600
                snow_jump = snow_pct >= 30 and snow_pct >= int(state.get("last_longrange_snow_pct", 0)) + 20 and elapsed >= 12 * 3600
                if elapsed >= lr_cd or snow_jump:
                    res_lr = build_longrange_post(force_preview=False, precomputed=cand_lr)
                    if res_lr is not None:
                        msg, img, snow_pct = res_lr
                        if deliver(cfg, state, "longrange", msg, img, dry_run=False):
                            state["last_longrange_ts"] = now_ts
                            state["last_longrange_snow_pct"] = snow_pct
                            save_state(state)
                            non_alert_posted = True
        except Exception as exc:
            print(f"[fb-poster] Long-range check error: {exc}", file=sys.stderr)

    # 4b. Major Space Weather & Arkansas Night-Sky Events:
    #     - Major Meteor Showers: 2 days before peak night + day of peak night
    #     - G4/G5 Severe Geomagnetic Storms (Arkansas aurora likely): urgent 07:00-23:30 CT (bypasses routine spacing!)
    #     - G3 Aurora Watch, R3+/S3+ Solar Flares, Major AR-Visible Eclipses (3d before & day of), Supermoons (day of)
    if not non_alert_posted:
        try:
            cand_sp = evaluate_space_event_candidate(state, now_ct, force_preview=False)
            if cand_sp is not None:
                since_any_sp = now_ts - _last_non_alert_post_ts(state)
                since_space = now_ts - float(state.get("last_space_ts") or 0)
                space_spacing_ok = bool(cand_sp.get("urgent")) or (since_any_sp >= 2 * 3600 and since_space >= 6 * 3600)
                if space_spacing_ok:
                    res_sp = build_space_event_post(state=state, force_preview=False, precomputed=cand_sp)
                    if res_sp is not None:
                        msg_sp, img_sp, meta_sp = res_sp
                        if deliver(cfg, state, "space", msg_sp, img_sp, dry_run=False):
                            state["last_space_ts"] = now_ts
                            if meta_sp.get("category") in ("aurora_urgent", "aurora_watch") and meta_sp.get("aurora_g"):
                                state["last_aurora_ts"] = now_ts
                                state["last_space_aurora_g"] = int(meta_sp["aurora_g"])
                            state.setdefault("posted_space_events", {})[str(meta_sp["dedup_key"])] = now_ts
                            save_state(state)
                            non_alert_posted = True
        except Exception as exc:
            print(f"[fb-poster] Space event check error: {exc}", file=sys.stderr)

    # 5. Annual Santa Tracker Reminder Posts (every year on Dec 23 and Dec 24)
    if not non_alert_posted and now_ct.month == 12 and now_ct.day == 23 and 10 <= now_ct.hour <= 20:
        if int(state.get("last_santa_dec23_year") or 0) != now_ct.year:
            try:
                msg, img = build_santa_post(23)
                if deliver(cfg, state, "santa", msg, img, dry_run=False):
                    state["last_santa_dec23_year"] = now_ct.year
                    save_state(state)
            except Exception as exc:
                print(f"[fb-poster] Santa Dec 23 post error: {exc}", file=sys.stderr)
    elif not non_alert_posted and now_ct.month == 12 and now_ct.day == 24 and 9 <= now_ct.hour <= 20:
        if int(state.get("last_santa_dec24_year") or 0) != now_ct.year:
            try:
                msg, img = build_santa_post(24)
                if deliver(cfg, state, "santa", msg, img, dry_run=False):
                    state["last_santa_dec24_year"] = now_ct.year
                    save_state(state)
            except Exception as exc:
                print(f"[fb-poster] Santa Dec 24 post error: {exc}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description="Heeler Weather Network AI Facebook Page Poster")
    ap.add_argument("--daemon-tick", action="store_true", help="Run one scheduled 5-min check")
    ap.add_argument("--dry-run", choices=["morning", "severe", "overnight_severe", "winter", "holiday", "weekend", "alert", "longrange", "space", "santa", "all"], help="Generate preview text + PNG graphics without posting")
    ap.add_argument("--post-now", choices=["morning", "severe", "overnight_severe", "winter", "holiday", "weekend", "longrange", "space", "santa"], help="Immediately publish one post type")
    ap.add_argument("--verify-token", action="store_true", help="Verify saved Meta Page token & print connected Page")
    args = ap.parse_args()

    cfg = load_env_file(ENV_FILE)
    state = load_state()

    if args.verify_token:
        pid = cfg.get("FB_PAGE_ID", "")
        tok = cfg.get("FB_PAGE_ACCESS_TOKEN", "")
        if not (pid and tok):
            print(f"Missing FB_PAGE_ID or FB_PAGE_ACCESS_TOKEN in {ENV_FILE}", file=sys.stderr)
            return 1
        info = fb_verify_token(pid, tok, cfg.get("FB_GRAPH_VERSION", "v22.0"))
        print(f"CONNECTED OK -> Page: {info.get('name')} (ID: {info.get('id')}) | {info.get('link', '')}")
        return 0

    if args.dry_run:
        targets = ["morning", "severe", "overnight_severe", "winter", "alert", "longrange"] if args.dry_run == "all" else [args.dry_run]
        for t in targets:
            if t == "morning":
                msg, img = build_morning_post()
                deliver(cfg, state, "morning", msg, img, dry_run=True)
            elif t == "severe":
                res = build_severe_post(force_preview=True)
                if res:
                    deliver(cfg, state, "severe", res[0], res[1], dry_run=True)
            elif t == "overnight_severe":
                res_ov = build_overnight_severe_post(force_preview=True)
                if res_ov:
                    deliver(cfg, state, "overnight_severe", res_ov[0], res_ov[1], dry_run=True)
            elif t == "winter":
                res_w = build_winter_post(force_preview=True)
                if res_w:
                    deliver(cfg, state, "winter", res_w[0], res_w[1], dry_run=True)
            elif t == "holiday":
                res_h = build_holiday_post(force_preview=True)
                if res_h:
                    deliver(cfg, state, "holiday", res_h[0], res_h[1], dry_run=True)
            elif t == "weekend":
                res_wk = build_weekend_post(force_preview=True)
                if res_wk:
                    deliver(cfg, state, "weekend", res_wk[0], res_wk[1], dry_run=True)
            elif t == "alert":
                sample_alert = {
                    "event": "Tornado Warning",
                    "headline": "Tornado Warning issued for Central White County including Beebe and Searcy",
                    "area_desc": "White County, AR (Beebe, Searcy, McRae)",
                    "tornado_detection": "RADAR INDICATED",
                    "damage_threat": "CONSIDERABLE",
                    "max_wind_gust": "65 mph",
                    "max_hail_size": "1.25 in",
                    "storm_motion": "NE at 40 mph",
                    "expires": dt.datetime.now(CT).strftime("%Y-%m-%dT%H:%M:%S"),
                    "instruction": "TAKE COVER NOW! Move to an interior room on the lowest floor of a sturdy building and avoid windows.",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-92.05, 34.98], [-91.68, 35.15], [-91.62, 35.30], [-91.95, 35.22], [-92.05, 34.98]]],
                    },
                }
                msg, img = build_alert_post(sample_alert)
                deliver(cfg, state, "alert", msg, img, dry_run=True)
            elif t == "longrange":
                res_lr = build_longrange_post(force_preview=True)
                if res_lr:
                    deliver(cfg, state, "longrange", res_lr[0], res_lr[1], dry_run=True)
            elif t == "space":
                res_sp = build_space_event_post(state=state, force_preview=True)
                if res_sp:
                    deliver(cfg, state, "space", res_sp[0], res_sp[1], dry_run=True)
            elif t == "santa":
                msg, img = build_santa_post(24 if dt.datetime.now(CT).day >= 24 else 23)
                deliver(cfg, state, "santa", msg, img, dry_run=True)
        return 0

    if args.post_now:
        import fcntl
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        lock_path = STATE_FILE.parent / ".fb_autoposter.lock"
        lock_fp = open(lock_path, "w")
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            state = load_state()
            now_ct = dt.datetime.now(CT)
            posted = False
            if args.post_now == "morning":
                msg, img = build_morning_post()
                if deliver(cfg, state, "morning", msg, img, dry_run=False):
                    state["last_morning_date"] = now_ct.strftime("%Y-%m-%d")
                    state["last_morning_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
                    posted = True
            elif args.post_now == "severe":
                res = build_severe_post(force_preview=True)
                if res and deliver(cfg, state, "severe", res[0], res[1], dry_run=False):
                    state["last_severe_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
                    state["last_severe_rank"] = res[2]
                    state["last_severe_sig"] = res[3]
                    posted = True
            elif args.post_now == "overnight_severe":
                res_ov = build_overnight_severe_post(force_preview=True)
                if res_ov and deliver(cfg, state, "overnight_severe", res_ov[0], res_ov[1], dry_run=False):
                    state["last_overnight_severe_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
                    state["last_overnight_severe_date"] = res_ov[3]
                    posted = True
            elif args.post_now == "winter":
                res_w = build_winter_post(force_preview=True)
                if res_w and deliver(cfg, state, "winter", res_w[0], res_w[1], dry_run=False):
                    state["last_winter_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
                    state["last_winter_rank"] = res_w[2]
                    state["last_winter_sig"] = res_w[3]
                    posted = True
            elif args.post_now == "holiday":
                res_h = build_holiday_post(force_preview=True)
                if res_h and deliver(cfg, state, "holiday", res_h[0], res_h[1], dry_run=False):
                    state["last_holiday_date"] = res_h[2]
                    state["last_holiday_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
                    posted = True
            elif args.post_now == "weekend":
                res_wk = build_weekend_post(force_preview=True)
                if res_wk and deliver(cfg, state, "weekend", res_wk[0], res_wk[1], dry_run=False):
                    state["last_weekend_sat_date"] = res_wk[2]
                    state["last_weekend_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
                    posted = True
            elif args.post_now == "longrange":
                res_lr = build_longrange_post(force_preview=True)
                if res_lr and deliver(cfg, state, "longrange", res_lr[0], res_lr[1], dry_run=False):
                    state["last_longrange_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
                    state["last_longrange_snow_pct"] = res_lr[2]
                    posted = True
            elif args.post_now == "space":
                res_sp = build_space_event_post(state=state, force_preview=True)
                if res_sp and deliver(cfg, state, "space", res_sp[0], res_sp[1], dry_run=False):
                    now_u = dt.datetime.now(dt.timezone.utc).timestamp()
                    state["last_space_ts"] = now_u
                    if res_sp[2].get("category") in ("aurora_urgent", "aurora_watch") and res_sp[2].get("aurora_g"):
                        state["last_aurora_ts"] = now_u
                        state["last_space_aurora_g"] = int(res_sp[2]["aurora_g"])
                    state.setdefault("posted_space_events", {})[str(res_sp[2]["dedup_key"])] = now_u
                    posted = True
            elif args.post_now == "santa":
                day_n = 24 if (now_ct.month == 12 and now_ct.day >= 24) else 23
                msg, img = build_santa_post(day_n)
                if deliver(cfg, state, "santa", msg, img, dry_run=False):
                    if day_n == 23:
                        state["last_santa_dec23_year"] = now_ct.year
                    else:
                        state["last_santa_dec24_year"] = now_ct.year
                    posted = True
            if posted:
                save_state(state)
        finally:
            try:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fp.close()
        return 0

    if args.daemon_tick:
        run_daemon_tick(cfg)
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
