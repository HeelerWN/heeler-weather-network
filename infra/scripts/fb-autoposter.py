#!/usr/bin/env python3
"""
Heeler Weather Network — Autonomous AI Facebook Page Poster

Runs locally on the Fedora 45 workstation via systemd user timer (every 5 min).
Uses 100% FOSS Python + Pillow + NumPy + local Ollama (`heeler-met:14b-v3` with
`heeler-met-surge:7b` overflow) + official Meta Graph API (free, $0/month).

Credentials are read strictly from ~/.config/heeler-weather/facebook.env (chmod 600,
never committed to git).

Post types (all automatic with smart anti-spam cooldowns):
  1. morning   — Daily morning Arkansas forecast briefing (~6:30–8:30 AM Central)
  2. severe    — Severe weather outlook (SPC Day 1–3 Slight+ or Days 4–8 signal)
  3. alert     — High-impact NWS alerts (Tornado/PDS Watch, Tornado Warning,
                 Destructive/Considerable SVR, Flash Flood Emergency, Ice/Winter Storm)
  4. longrange — Days 8–14 pattern shifts, holiday spotlights & winter snow potential
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import io
import json
import math
import mimetypes
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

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
PRIMARY_MODEL = os.environ.get("HEELER_PRIMARY_MODEL", "heeler-met:14b-v4")
SURGE_MODEL = os.environ.get("HEELER_SURGE_MODEL", "heeler-met-surge:7b-v2")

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
    "MRGL": "Marginal Risk (Level 1/5)",
    "SLGT": "Slight Risk (Level 2/5)",
    "ENH": "Enhanced Risk (Level 3/5)",
    "MDT": "Moderate Risk (Level 4/5)",
    "HIGH": "High Risk (Level 5/5)",
}
SPC_COLORS = {
    "TSTM": (148, 196, 148, 85),
    "MRGL": (74, 165, 92, 130),
    "SLGT": (244, 208, 63, 155),
    "ENH": (235, 135, 45, 175),
    "MDT": (220, 56, 56, 185),
    "HIGH": (217, 70, 239, 195),
}


def load_env_file(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    if not path.exists():
        return cfg
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        cfg[k] = v
    return cfg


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
        "last_longrange_ts": 0,
        "last_longrange_snow_pct": 0,
        "posted_alert_ids": {},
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
    state["last_alert_county_ts"] = {
        k: v for k, v in state.get("last_alert_county_ts", {}).items() if now_ts - float(v) < 12 * 3600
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


def http_get_json(url: str, timeout: int = 25) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "HeelerFBPoster/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Local Ollama Meteorologist AI Writer (heeler-met:14b-v3 -> surge fallback)
# ---------------------------------------------------------------------------
def call_local_meteorologist_ai(system_prompt: str, user_prompt: str, max_tokens: int = 440) -> str | None:
    targets = [
        (OLLAMA_PRIMARY, PRIMARY_MODEL, 45),
        (OLLAMA_SURGE, SURGE_MODEL, 35),
    ]
    for base, model, timeout in targets:
        payload = json.dumps(
            {
                "model": model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.18, "top_p": 0.85, "top_k": 30, "min_p": 0.05, "num_predict": max_tokens},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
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
                data = json.loads(resp.read().decode("utf-8"))
                txt = (data.get("message", {}).get("content") or "").strip()
                # Strip any leaked <think>...</think> reasoning blocks (including unclosed <think>)
                txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL)
                txt = re.sub(r"<think>.*$", "", txt, flags=re.DOTALL).strip()
                if not txt or len(txt) < 40 or re.search(r"[\u3000-\u30ff\u4e00-\u9fff\uff00-\uffef]", txt):
                    continue
                # Reject truncated mid-sentence outputs when num_predict was exhausted
                if data.get("done_reason") == "length":
                    # Trim back to last clean sentence boundary if mostly complete, else reject
                    last_end = max(txt.rfind("."), txt.rfind("!"), txt.rfind("?"))
                    if last_end >= int(len(txt) * 0.65):
                        txt = txt[: last_end + 1].strip()
                    else:
                        print(f"[fb-poster] Ollama {model} truncated mid-sentence (done_reason=length); retrying fallback.", file=sys.stderr)
                        continue
                # Clean accidental markdown headings/code fences and raw SPC acronyms for Facebook readability
                txt = re.sub(r"^```[a-zA-Z]*\n?|```$", "", txt).strip()
                txt = re.sub(r"\*\*(.+?)\*\*", r"\1", txt)
                txt = re.sub(r"^#+\s*", "", txt, flags=re.MULTILINE)
                txt = re.sub(r"\bMRGL\b", "Marginal Risk", txt)
                txt = re.sub(r"\bSLGT\b", "Slight Risk", txt)
                txt = re.sub(r"\bENH\b", "Enhanced Risk", txt)
                txt = re.sub(r"\bMDT\b", "Moderate Risk", txt)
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
                return txt
        except Exception as exc:
            print(f"[fb-poster] Ollama {model} at {base} skipped: {exc}", file=sys.stderr)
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
) -> None:
    """Alpha-composite overlay onto canvas clipped cleanly to map_box rounded rect."""
    mask = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(map_box, radius=18, fill=255)
    clipped_alpha = ImageChops.multiply(overlay.getchannel("A"), mask)
    clipped = overlay.copy()
    clipped.putalpha(clipped_alpha)
    canvas.alpha_composite(clipped)


def draw_arkansas_base(
    canvas: Image.Image,
    map_box: tuple[int, int, int, int],
) -> MapProjector:
    proj = MapProjector(map_box)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Subtle map panel card
    d.rounded_rectangle(map_box, radius=18, fill=(13, 21, 36, 255), outline=(45, 62, 92, 255), width=2)

    # Surrounding US states (soft background)
    states = load_geojson("us_states.geojson")
    for feat in states.get("features", []):
        name = (feat.get("properties", {}).get("name") or feat.get("properties", {}).get("NAME") or "").lower()
        fill = (24, 38, 62, 255) if name == "arkansas" else (16, 25, 42, 255)
        outline = (72, 102, 146, 210) if name == "arkansas" else (34, 48, 72, 180)
        for ring in iter_geojson_rings(feat.get("geometry") or {}):
            pts = [proj.pt(lon, lat) for lon, lat in ring]
            if len(pts) >= 3:
                d.polygon(pts, fill=fill, outline=outline)

    # All 75 Arkansas counties
    counties = load_geojson("ar_counties.geojson")
    for feat in counties.get("features", []):
        for ring in iter_geojson_rings(feat.get("geometry") or {}):
            pts = [proj.pt(lon, lat) for lon, lat in ring]
            if len(pts) >= 3:
                d.polygon(pts, fill=(26, 42, 68, 255), outline=(58, 82, 118, 175))

    # Crisp Arkansas state outline on top
    for feat in states.get("features", []):
        name = (feat.get("properties", {}).get("name") or feat.get("properties", {}).get("NAME") or "").lower()
        if name == "arkansas":
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    d.line(pts + [pts[0]], fill=(148, 188, 238, 240), width=3)

    composite_clipped(canvas, overlay, map_box)
    return proj


def draw_header_footer(
    canvas: Image.Image,
    badge_text: str,
    badge_color: tuple[int, int, int],
    title: str,
    subtitle: str,
    footer_right: str,
) -> None:
    d = ImageDraw.Draw(canvas)
    # Top bar accent strip
    d.rectangle((0, 0, 1200, 6), fill=badge_color)

    # Badge pill
    f_badge = load_font(15, bold=True)
    bb = d.textbbox((0, 0), badge_text, font=f_badge)
    bw = (bb[2] - bb[0]) + 24
    d.rounded_rectangle((36, 22, 36 + bw, 50), radius=14, fill=badge_color)
    d.text((48, 26), badge_text, fill=(255, 255, 255), font=f_badge)

    # Timestamp top-right
    now_str = dt.datetime.now(CT).strftime("%a, %b %-d · %-I:%M %p %Z")
    f_time = load_font(16, bold=False)
    tb = d.textbbox((0, 0), now_str, font=f_time)
    d.text((1164 - (tb[2] - tb[0]), 26), now_str, fill=(148, 163, 184), font=f_time)

    # Main Title & Subtitle (word-boundary fitted so nothing ever clips mid-word or off-canvas)
    f_title = load_font(31, bold=True)
    f_sub = load_font(17, bold=False)
    safe_title = fit_single_line(d, title, f_title, 1128)
    safe_sub = fit_single_line(d, subtitle, f_sub, 1128)
    d.text((36, 58), safe_title, fill=(248, 250, 252), font=f_title)
    d.text((36, 98), safe_sub, fill=(148, 163, 184), font=f_sub)

    # Footer bar
    d.line((36, 584, 1164, 584), fill=(40, 56, 82), width=1)
    f_brand = load_font(17, bold=True)
    f_url = load_font(16, bold=False)
    logo_path = REPO_ROOT / "frontend" / "public" / "logo-heelerwn.png"
    text_x = 36
    if logo_path.exists():
        try:
            badge = Image.open(logo_path).convert("RGBA").resize((34, 34), Image.Resampling.LANCZOS)
            canvas.alpha_composite(badge, dest=(36, 590))
            text_x = 78
        except Exception:
            pass
    d.text((text_x, 597), "HEELER WEATHER NETWORK", fill=(56, 189, 248), font=f_brand)
    d.text((text_x + 248, 598), "100% Free · Zero Trackers · Independent Arkansas AI Weather", fill=(148, 163, 184), font=f_url)
    rb = d.textbbox((0, 0), footer_right, font=f_brand)
    d.text((1164 - (rb[2] - rb[0]), 597), footer_right, fill=(226, 232, 240), font=f_brand)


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
    canvas = Image.new("RGBA", (1200, 630), (10, 15, 28, 255))
    today_label = dt.datetime.now(CT).strftime("%A, %B %-d")
    draw_header_footer(
        canvas,
        badge_text="ARKANSAS MORNING BRIEFING",
        badge_color=(14, 116, 144),
        title=f"Arkansas Forecast — {today_label}",
        subtitle="8-Model Physics + Dual-AI Ensemble · ML-MOS v3 Calibrated · Live 5-Min Station Mesh",
        footer_right="heelerwn.com",
    )

    map_box = (36, 132, 740, 572)
    proj = draw_arkansas_base(canvas, map_box)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Plot 8 key Arkansas hubs without label collisions
    plot_hubs = [
        ("fayetteville-ar", "Fayetteville", 36.0626, -94.1574, 0, -4),
        ("harrison-ar", "Harrison", 36.2298, -93.1077, 8, -10),
        ("jonesboro-ar", "Jonesboro", 35.8423, -90.7043, 0, 0),
        ("fort-smith-ar", "Fort Smith", 35.3859, -94.3985, 8, 6),
        ("russellville-ar", "Russellville", 35.2784, -93.1338, 0, -2),
        ("beebe-ar", "Beebe", 35.0726, -91.8915, 22, -16),
        ("little-rock-ar", "Little Rock", 34.7465, -92.2896, -8, 12),
        ("hot-springs-ar", "Hot Springs", 34.5037, -93.0552, -16, 10),
        ("pine-bluff-ar", "Pine Bluff", 34.2284, -92.0032, 24, 14),
        ("texarkana-ar", "Texarkana", 33.4418, -94.0377, 8, 0),
        ("el-dorado-ar", "El Dorado", 33.2076, -92.6663, 12, 0),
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
        draw_city_pill(od, px + dx, py + dy, name, f"{hi}° / {lo}°", val_color=color)
    canvas.alpha_composite(overlay)

    # Right summary card
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((764, 132, 1164, 572), radius=18, fill=(17, 26, 44), outline=(45, 62, 92), width=2)

    lr_home = hub_data.get("little-rock-ar") or next(iter(hub_data.values()), {})
    lr_td = lr_home.get("today") or {}

    # Aggregate statewide MAX SPC severe risk across ALL hubs (never read Little Rock alone!)
    best_spc_cat = "NONE"
    for h_val in hub_data.values():
        cat = str(((h_val.get("severe_summary") or {}).get("spc_category")) or "NONE").upper()
        if SPC_RANK.get(cat, 0) > SPC_RANK.get(best_spc_cat, 0):
            best_spc_cat = cat

    f_sec = load_font(15, bold=True)
    f_big = load_font(26, bold=True)
    f_body = load_font(16, bold=False)
    f_small = load_font(14, bold=False)

    d.text((788, 152), "STATEWIDE SNAPSHOT", fill=(56, 189, 248), font=f_sec)
    if highs and lows:
        hi_txt = f"Highs {min(highs)}°F" if min(highs) == max(highs) else f"Highs {min(highs)}°–{max(highs)}°F"
        lo_txt = f"Lows {min(lows)}°F" if min(lows) == max(lows) else f"Lows {min(lows)}°–{max(lows)}°F"
        d.text((788, 180), hi_txt, fill=(251, 191, 36), font=f_big)
        d.text((788, 214), lo_txt, fill=(125, 211, 252), font=f_big)

    max_pop = max(pops) if pops else int(lr_td.get("precip_chance_pct") or 0)
    # Pick representative statewide sky condition (use wettest hub if statewide rain >= 50%)
    wettest_home = max(hub_data.values(), key=lambda hv: int(((hv.get("today") or {}).get("precip_chance_pct")) or 0), default=lr_home)
    cond = (wettest_home.get("today") or {}).get("condition") if max_pop >= 50 else (lr_td.get("condition") or "Variable Sky")
    d.line((788, 258, 1140, 258), fill=(40, 56, 82), width=1)
    d.text((788, 272), fit_single_line(d, f"Sky / Precip: {cond}", f_body, 352), fill=(226, 232, 240), font=f_body)
    d.text((788, 298), fit_single_line(d, f"Peak Rain/Precip Odds: {max_pop}%", f_body, 352), fill=(148, 163, 184), font=f_body)
    d.text((788, 324), fit_single_line(d, f"Sunrise {lr_td.get('sunrise', '--')} · Sunset {lr_td.get('sunset', '--')}", f_body, 352), fill=(148, 163, 184), font=f_body)

    # Severe status chip (statewide max across all Arkansas hubs)
    sev_ok = SPC_RANK.get(best_spc_cat, 0) == 0
    chip_bg = (20, 83, 45) if sev_ok else (153, 27, 27)
    chip_txt = "SEVERE RISK: NONE EXPECTED" if sev_ok else f"SPC OUTLOOK: {SPC_LABELS.get(best_spc_cat, best_spc_cat).upper()}"
    f_chip = load_font(14, bold=True)
    d.rounded_rectangle((788, 360, 1140, 396), radius=10, fill=chip_bg)
    d.text((802, 369), fit_single_line(d, chip_txt, f_chip, 330), fill=(248, 250, 252), font=f_chip)

    # Key bullets from AI briefing or special events
    d.text((788, 414), "KEY TAKEAWAYS", fill=(56, 189, 248), font=f_sec)
    ab = lr_home.get("ai_briefing")
    if isinstance(ab, dict):
        brief = f"{ab.get('headline', '')}: {ab.get('summary', '')}".strip(": ")
    else:
        brief = str(ab or "").strip()
    snippet = brief.replace("\n", " ").strip() if brief else "Check your exact town hourly & 7-day forecast plus live NEXRAD radar on heelerwn.com."
    y_txt = 438
    for line in wrap_text(d, snippet, f_small, 352, max_lines=5):
        d.text((788, y_txt), line, fill=(203, 213, 225), font=f_small)
        y_txt += 21

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def draw_ensemble_idw_layer(
    overlay: Image.Image,
    proj: MapProjector,
    map_box: tuple[int, int, int, int],
    samples: list[tuple[float, float, float]],
    min_threshold: float = 5.0,
    color_low: tuple[int, int, int] = (56, 189, 248),
    color_high: tuple[int, int, int] = (192, 132, 252),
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
    dist2 = dx * dx + dy * dy + 160.0
    w = 1.0 / (dist2 ** 1.45)
    grid_lo = (np.sum(w * vals[None, None, :], axis=2) / np.sum(w, axis=2)).astype(np.float32)

    # Convex IDW of quantized 5% points beside 0% border points always peaks slightly below 5.0 (e.g. 4.85),
    # so use the exact midpoint cutoff (2.6% for 5% steps, matching SeverePage.tsx) for rendering.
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
    # Sample every 4 px on the smooth native grid for clean, continuous vector curves
    c_step = 4
    cg = grid[::c_step, ::c_step]
    ch, cw = cg.shape
    scale_x = (W * ss) / max(1, cw - 1)
    scale_y = (H * ss) / max(1, ch - 1)

    for lvl, edge_col, width_px in (
        (render_threshold, (103, 232, 249, 245), 2.4),
        (12.5, (232, 121, 249, 250), 2.5),
    ):
        if float(np.max(cg)) < lvl:
            continue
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

        if segs:
            halo_w = max(2, int(round((width_px + 1.8) * ss)))
            line_w = max(2, int(round(width_px * ss)))
            for p1, p2 in segs:
                sd.line([p1, p2], fill=(10, 16, 30, 195), width=halo_w)
            for p1, p2 in segs:
                sd.line([p1, p2], fill=edge_col, width=line_w)

    stroke_img = stroke_hi.resize((W, H), Image.Resampling.LANCZOS)
    overlay.alpha_composite(stroke_img, dest=(x0, y0))
    return True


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
            raw = resp.read()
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
    items: list[tuple[tuple[int, int, int], str]],
) -> None:
    """Compact translucent legend bar pinned cleanly at the bottom-left of the map panel."""
    x0, _, _, y1 = map_box
    f = load_font(12, bold=True)
    cur_x = x0 + 14
    total_w = 16
    for _, label in items:
        bb = d.textbbox((0, 0), label, font=f)
        total_w += 18 + (bb[2] - bb[0]) + 16
    ly0 = y1 - 34
    ly1 = y1 - 8
    d.rounded_rectangle((x0 + 8, ly0, min(x0 + 8 + total_w, map_box[2] - 8), ly1), radius=8, fill=(9, 14, 26, 225), outline=(71, 85, 105, 220), width=1)
    for col, label in items:
        d.rounded_rectangle((cur_x, ly0 + 7, cur_x + 12, ly0 + 19), radius=3, fill=(*col, 235), outline=(255, 255, 255, 200), width=1)
        d.text((cur_x + 17, ly0 + 5), label, fill=(226, 232, 240, 255), font=f)
        bb = d.textbbox((0, 0), label, font=f)
        cur_x += 17 + (bb[2] - bb[0]) + 16


def render_severe_graphic(
    severe_payload: dict[str, Any],
    mode_label: str,
    headline: str,
    is_extended: bool,
    out_path: Path,
) -> Path:
    canvas = Image.new("RGBA", (1200, 630), (14, 12, 22, 255))
    draw_header_footer(
        canvas,
        badge_text="EXTENDED SEVERE (DAYS 4–8)" if is_extended else f"ARKANSAS SEVERE OUTLOOK · {mode_label.upper()}",
        badge_color=(180, 83, 9) if is_extended else (185, 28, 28),
        title=headline,
        subtitle=(
            "Official NWS / NOAA SPC + Heeler 3-Center Model Ensemble (ECMWF · GFS · GEM) · Higher Uncertainty Past Days 1–3"
            if is_extended
            else "Official NWS / NOAA SPC Polygons + Heeler Multi-Model Ensemble Probabilities · Live RAP/REFS Ingredients"
        ),
        footer_right="heelerwn.com/severe",
    )

    map_box = (36, 132, 740, 572)
    proj = draw_arkansas_base(canvas, map_box)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Layer 1: Official NWS / NOAA SPC polygons
    spc_geo = severe_payload.get("spc_geojson") if is_extended else (severe_payload.get("spc_overlays") or {}).get("categorical")
    if isinstance(spc_geo, dict):
        for feat in spc_geo.get("features", []):
            props = feat.get("properties") or {}
            label = str(props.get("LABEL") or props.get("label") or props.get("LABEL2") or "").upper()
            dn = int(props.get("DN") or 0)
            if is_extended:
                fill = (235, 135, 45, 130) if dn >= 30 else (244, 208, 63, 115)
                outline = (255, 210, 80, 235)
            else:
                fill = SPC_COLORS.get(label, (244, 208, 63, 105))
                outline = (fill[0], fill[1], fill[2], 235)
            for ring in iter_geojson_rings(feat.get("geometry") or {}):
                pts = [proj.pt(lon, lat) for lon, lat in ring]
                if len(pts) >= 3:
                    od.polygon(pts, fill=fill, outline=outline)
                    od.line(pts + [pts[0]], fill=outline, width=3)

    # Layer 2: Heeler Model Ensemble translucent contour overlay
    all_pts = severe_payload.get("points") or []
    pts_list = [p for p in all_pts if p.get("in_arkansas", True)]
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
    draw_ensemble_idw_layer(overlay, proj, map_box, ens_samples, min_threshold=5.0)

    # Plot top Arkansas city probabilities (showing BOTH NWS SPC & Heeler Ensemble clearly)
    od = ImageDraw.Draw(overlay)
    city_offsets = {
        "Fayetteville": (-14, -4),
        "Harrison": (16, -12),
        "Jonesboro": (4, 0),
        "Fort Smith": (-22, 4),
        "Russellville": (14, -18),
        "Beebe": (48, -14),
        "Little Rock": (12, 2),
        "Hot Springs": (-38, 22),
        "Pine Bluff": (38, 24),
        "Texarkana": (-12, -16),
        "El Dorado": (42, -16),
    }
    for pt in pts_list:
        cname = pt.get("name")
        if cname not in city_offsets:
            continue
        dx, dy = city_offsets[cname]
        px, py = proj.pt(float(pt["lon"]), float(pt["lat"]))
        if is_extended:
            spc_p = int(pt.get("spc_prob_pct") or 0)
            ens_p = int(pt.get("model_consensus_prob_pct") or 0)
            peak_m = max(ens_p, int(pt.get("euro_prob_pct") or 0), int(pt.get("gfs_prob_pct") or 0), int(pt.get("gem_prob_pct") or 0))
            if spc_p > 0 or peak_m > 0:
                val = f"SPC {spc_p}% · Ens {peak_m}%"
            else:
                val = "0%"
            vcol = (251, 191, 36) if spc_p >= 15 else ((103, 232, 249) if peak_m >= 5 else (203, 213, 225))
            bcol = (250, 204, 21, 225) if spc_p >= 15 else (56, 189, 248, 215)
        else:
            tor = int(pt.get("tornado_prob_pct") or 0)
            wnd = int(pt.get("wind_prob_pct") or 0)
            hil = int(pt.get("hail_prob_pct") or 0)
            cat = str(pt.get("spc_category") or "NONE").upper()
            top = max(tor, wnd, hil)
            val = f"{cat} · Ens {top}%" if cat not in ("NONE", "TSTM") else f"Ens {top}%"
            vcol = (248, 113, 113) if top >= 25 else (251, 191, 36)
            bcol = (248, 113, 113, 215)
        draw_city_pill(od, px + dx, py + dy, cname, val, val_color=vcol, border_color=bcol)

    draw_map_legend(
        od,
        map_box,
        [
            ((244, 208, 63), "Official NWS / NOAA SPC"),
            ((56, 189, 248), "Heeler Model Ensemble (ECMWF · GFS · GEM)" if is_extended else "Heeler Multi-Model Ensemble"),
        ],
    )
    composite_clipped(canvas, overlay, map_box)

    # Right panel — explicit side-by-side NWS SPC vs Heeler Model Ensemble comparison
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((764, 132, 1164, 572), radius=18, fill=(24, 20, 34), outline=(100, 48, 62), width=2)
    f_sec = load_font(14, bold=True)
    f_body = load_font(15, bold=False)
    f_small = load_font(14, bold=False)

    d.text((788, 148), "NWS SPC VS. HEELER ENSEMBLE", fill=(248, 113, 113), font=f_sec)
    if is_extended:
        d.text((788, 174), f"Window: {severe_payload.get('day_label', mode_label)}", fill=(248, 250, 252), font=load_font(21, bold=True))
        d.rounded_rectangle((788, 206, 1140, 240), radius=8, fill=(66, 48, 18), outline=(244, 208, 63), width=1)
        d.text((800, 214), f"Official NWS SPC: {severe_payload.get('spc_status', 'Monitoring')}", fill=(254, 240, 138), font=load_font(14, bold=True))

        euro_p = int(severe_payload.get("euro_max_prob_pct") or 0)
        gfs_p = int(severe_payload.get("gfs_max_prob_pct") or 0)
        gem_p = int(severe_payload.get("gem_max_prob_pct") or 0)
        hlr_p = int(severe_payload.get("heeler_max_prob_pct") or 0)
        ens_peak_p = max(euro_p, gfs_p, gem_p)
        d.rounded_rectangle((788, 248, 1140, 304), radius=8, fill=(18, 38, 56), outline=(56, 189, 248), width=1)
        d.text((800, 256), f"Heeler 3-Center Peak: {ens_peak_p}% (Combined {hlr_p}%)", fill=(125, 211, 252), font=load_font(14, bold=True))
        d.text((800, 278), f"ECMWF {euro_p}% · GFS {gfs_p}% · GEM {gem_p}% ({severe_payload.get('model_agreement', 'Low')})", fill=(203, 213, 225), font=load_font(13, bold=False))
        disc = str(severe_payload.get("summary") or "Extended severe signal detected; track daily updates as higher-resolution models come into range.")
    else:
        max_tor = max((int(p.get("tornado_prob_pct") or 0) for p in pts_list), default=0)
        max_wnd = max((int(p.get("wind_prob_pct") or 0) for p in pts_list), default=0)
        max_hil = max((int(p.get("hail_prob_pct") or 0) for p in pts_list), default=0)
        top_cat = max(pts_list, key=lambda p: SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0), default={}).get("spc_category", "NONE")
        d.rounded_rectangle((788, 176, 1140, 212), radius=8, fill=(66, 48, 18), outline=(244, 208, 63), width=1)
        d.text((800, 185), f"Official NWS SPC: {SPC_LABELS.get(str(top_cat).upper(), str(top_cat))}", fill=(254, 240, 138), font=load_font(14, bold=True))
        is_day3 = int(severe_payload.get("outlook_day") or 0) == 3 or "day 3" in mode_label.lower()
        d.rounded_rectangle((788, 222, 1140, 294), radius=8, fill=(18, 38, 56), outline=(56, 189, 248), width=1)
        if is_day3:
            d.text((800, 230), "Heeler 3-Center Ensemble (ECMWF · GFS · GEM):", fill=(125, 211, 252), font=load_font(13, bold=True))
            d.text((800, 254), f"Combined Severe Peak: {max_wnd}%", fill=(248, 250, 252), font=load_font(17, bold=True))
        else:
            d.text((800, 230), "Heeler Multi-Model Ensemble Peaks:", fill=(125, 211, 252), font=load_font(14, bold=True))
            d.text((800, 252), f"Tornado {max_tor}% · Wind {max_wnd}% · Hail {max_hil}%", fill=(248, 250, 252), font=load_font(16, bold=True))
        disc = str(severe_payload.get("ai_discussion") or "Review live radar, county alerts, and timing breakdown at heelerwn.com/severe.")

    d.line((788, 316, 1140, 316), fill=(72, 42, 56), width=1)
    d.text((788, 326), "FORECASTER BRIEFING", fill=(251, 191, 36), font=f_sec)
    y_txt = 350
    for line in wrap_text(d, disc.replace("\n", " "), f_small, 352, max_lines=7):
        d.text((788, y_txt), line, fill=(226, 232, 240), font=f_small)
        y_txt += 21

    d.rounded_rectangle((788, 522, 1140, 558), radius=10, fill=(127, 29, 29))
    d.text((800, 531), "Follow official NWS warnings for life safety", fill=(254, 226, 226), font=load_font(14, bold=True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def render_alert_graphic(alert: dict[str, Any], out_path: Path) -> Path:
    event = str(alert.get("event") or "Severe Weather Alert")
    is_tor = "tornado" in event.lower()
    is_ffw = "flash flood" in event.lower()
    is_win = any(k in event.lower() for k in ("winter", "ice", "blizzard"))
    accent = (220, 38, 38) if is_tor else ((16, 185, 129) if is_ffw else ((59, 130, 246) if is_win else (234, 88, 12)))

    canvas = Image.new("RGBA", (1200, 630), (18, 10, 14, 255))
    tag = "EMERGENCY ALERT" if alert.get("is_emergency") else ("PDS WATCH" if alert.get("is_pds") else "OFFICIAL NWS ALERT")
    draw_header_footer(
        canvas,
        badge_text=tag,
        badge_color=accent,
        title=event.upper(),
        subtitle=str(alert.get("headline") or alert.get("area_desc") or "Active Arkansas Warning"),
        footer_right="heelerwn.com",
    )

    map_box = (36, 132, 740, 572)
    proj = draw_arkansas_base(canvas, map_box)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    geom = alert.get("geometry")
    if isinstance(geom, dict):
        for ring in iter_geojson_rings(geom):
            pts = [proj.pt(lon, lat) for lon, lat in ring]
            if len(pts) >= 3:
                od.polygon(pts, fill=(accent[0], accent[1], accent[2], 175), outline=(255, 255, 255, 255))
                od.line(pts + [pts[0]], fill=(255, 255, 255, 255), width=4)

    # Reference city dots (include all 11 regional hubs, including Beebe & Russellville)
    for _, name, lat, lon in REGIONAL_HUBS:
        px, py = proj.pt(lon, lat)
        od.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(226, 232, 240, 220))
        od.text((px + 7, py - 8), name, fill=(203, 213, 225, 220), font=load_font(12, bold=True))

    composite_clipped(canvas, overlay, map_box)

    # Right panel
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((764, 132, 1164, 572), radius=18, fill=(30, 16, 22), outline=accent, width=2)
    f_sec = load_font(15, bold=True)
    f_body = load_font(16, bold=True)
    f_small = load_font(14, bold=False)

    d.text((788, 152), "AFFECTED AREAS", fill=(252, 165, 165), font=f_sec)
    y_txt = 178
    for line in wrap_text(d, str(alert.get("area_desc") or "Arkansas"), f_body, 352, max_lines=3):
        d.text((788, y_txt), line, fill=(248, 250, 252), font=f_body)
        y_txt += 22

    y_txt = max(y_txt + 8, 250)
    details = []
    if alert.get("tornado_detection"):
        details.append(f"Tornado: {alert['tornado_detection']}")
    if alert.get("damage_threat"):
        details.append(f"Threat Tier: {alert['damage_threat']}")
    if alert.get("max_wind_gust"):
        details.append(f"Max Wind: {alert['max_wind_gust']}")
    if alert.get("max_hail_size"):
        details.append(f"Max Hail: {alert['max_hail_size']}")
    if alert.get("storm_motion"):
        details.append(f"Motion: {alert['storm_motion']}")
    if alert.get("expires"):
        details.append(f"Expires: {format_ct_timestamp(alert['expires'])}")

    for item in details[:6]:
        if y_txt > 382:
            break
        d.text((788, y_txt), fit_single_line(d, f"• {item}", f_small, 352), fill=(253, 224, 71), font=f_small)
        y_txt += 20

    instr = str(alert.get("instruction") or "Move to an interior room on the lowest floor away from windows immediately. Monitor live NEXRAD radar on heelerwn.com.")
    safety_y = max(y_txt + 10, 404)
    d.text((788, safety_y), "SAFETY ACTION", fill=(252, 165, 165), font=f_sec)
    yi = safety_y + 24
    max_instr_lines = max(2, (556 - yi) // 20)
    for line in wrap_text(d, instr.replace("\n", " "), f_small, 352, max_lines=min(5, max_instr_lines)):
        d.text((788, yi), line, fill=(226, 232, 240), font=f_small)
        yi += 20

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def render_longrange_graphic(lr: dict[str, Any], out_path: Path) -> Path:
    snow = lr.get("snow_potential") or {}
    has_snow = int(snow.get("max_dusting_prob_pct") or 0) >= 20
    accent = (37, 99, 235) if has_snow else (79, 70, 229)

    canvas = Image.new("RGBA", (1200, 630), (10, 16, 30, 255))
    draw_header_footer(
        canvas,
        badge_text="DAYS 6–14 SNOW & PATTERN OUTLOOK" if has_snow else "DAYS 6–14 EXTENDED PATTERN",
        badge_color=accent,
        title=str(snow.get("headline") if has_snow else lr.get("pattern_headline") or "Arkansas Days 6–14 Ensemble Outlook"),
        subtitle=f"{lr.get('window_label', 'Days 6–14')} · {lr.get('ensemble_member_count', 203)}-Member 4-Center Dual-AI Ensemble · High Long-Range Uncertainty",
        footer_right="heelerwn.com/long-range",
    )

    map_box = (36, 132, 740, 572)
    proj = draw_arkansas_base(canvas, map_box)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))

    # Layer 1: Official NWS / NOAA CPC 8-14 Day Outlook transparent overlay
    cpc_layer = fetch_noaa_cpc_overlay(proj, map_box, layer_id=0)
    if cpc_layer is not None:
        cpc_img, cpc_xy = cpc_layer
        overlay.alpha_composite(cpc_img, dest=cpc_xy)

    # Layer 2: Heeler 203-member ensemble snow contour shading (if any >=10% snow odds)
    if snow.get("points"):
        snow_samples = [
            (float(p["lon"]), float(p["lat"]), float(p.get("prob_dusting_pct") or 0))
            for p in snow.get("points", [])
            if p.get("lon") is not None and p.get("lat") is not None
        ]
        draw_ensemble_idw_layer(
            overlay,
            proj,
            map_box,
            snow_samples,
            min_threshold=10.0,
            color_low=(96, 165, 250),
            color_high=(191, 219, 254),
        )

    od = ImageDraw.Draw(overlay)
    lr_offsets = {
        "Fayetteville": (-14, -4),
        "Harrison": (16, -12),
        "Jonesboro": (4, 0),
        "Fort Smith": (-18, 4),
        "Russellville": (22, -6),
        "Little Rock": (10, -4),
        "Hot Springs": (-26, 12),
        "Pine Bluff": (26, 18),
        "Texarkana": (12, -10),
        "El Dorado": (16, -16),
    }
    if snow.get("points"):
        by_name = {pt.get("name"): pt for pt in snow.get("points", [])}
        for name, (dx, dy) in lr_offsets.items():
            pt = by_name.get(name)
            if not pt:
                continue
            px, py = proj.pt(float(pt["lon"]), float(pt["lat"]))
            dust = int(pt.get("prob_dusting_pct") or 0)
            one_in = int(pt.get("prob_1in_pct") or 0)
            col = (147, 197, 253) if dust >= 20 else (203, 213, 225)
            lbl = f"{dust}% dust · {one_in}% 1\"" if one_in >= 5 else f"{dust}% snow odds"
            draw_city_pill(od, px + dx, py + dy, name, lbl, val_color=col, border_color=(96, 165, 250, 220))
    else:
        for _, name, lat, lon in REGIONAL_HUBS:
            if name not in lr_offsets:
                continue
            dx, dy = lr_offsets[name]
            px, py = proj.pt(lon, lat)
            draw_city_pill(od, px + dx, py + dy, name, f"{lr.get('temp_trend_pct', 50)}% signal")

    draw_map_legend(
        od,
        map_box,
        [
            ((249, 115, 22), "Official NWS / NOAA CPC 8–14d"),
            ((96, 165, 250), f"Heeler {lr.get('ensemble_member_count', 203)}-Member Ensemble (6–14d)"),
        ],
    )
    composite_clipped(canvas, overlay, map_box)

    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((764, 132, 1164, 572), radius=18, fill=(16, 25, 44), outline=(59, 130, 246), width=2)
    f_sec = load_font(15, bold=True)
    f_sig = load_font(17, bold=True)
    f_sub = load_font(15, bold=True)
    f_small = load_font(14, bold=False)

    d.text((788, 152), "EXTENDED SIGNALS (DAYS 6–14)", fill=(96, 165, 250), font=f_sec)
    d.text((788, 180), fit_single_line(d, f"Temp: {lr.get('temp_trend_label', 'Near Normal')} ({lr.get('temp_trend_pct', 50)}%)", f_sig, 352), fill=(248, 250, 252), font=f_sig)
    d.text((788, 208), fit_single_line(d, f"Precip: {lr.get('precip_signal_label', 'Near Normal')} ({lr.get('precip_signal_pct', 50)}%)", f_sig, 352), fill=(125, 211, 252), font=f_sig)
    if has_snow:
        peak_day_txt = snow.get("peak_day_label") or "Window"
        outlier_in = float(snow.get("max_outlier_in") or 0.0)
        d.text(
            (788, 238),
            fit_single_line(d, f"Peak Snow: {snow.get('max_dusting_prob_pct', 0)}% Dusting / {snow.get('max_1in_prob_pct', 0)}% >=1\"", f_sub, 352),
            fill=(191, 219, 254),
            font=f_sub,
        )
        d.text(
            (788, 264),
            fit_single_line(d, f"Outlier Max (1–2 members): {outlier_in:.1f}\" · Peak {peak_day_txt}", f_small, 352),
            fill=(251, 191, 36),
            font=f_small,
        )

    split = lr.get("regional_split") or {}
    d.line((788, 294, 1140, 294), fill=(40, 58, 92), width=1)
    d.text((788, 308), "NORTH VS. SOUTH ARKANSAS", fill=(96, 165, 250), font=f_sec)
    y_txt = 334
    max_y = 514  # Keep strictly above the bottom uncertainty banner at y=522
    for key in ("ozarks_note", "central_note", "south_delta_note"):
        note = split.get(key)
        if not note:
            continue
        remaining_lines = max(0, (max_y - y_txt) // 20)
        if remaining_lines <= 0:
            break
        for line in wrap_text(d, f"• {note}", f_small, 352, max_lines=min(2, remaining_lines)):
            d.text((788, y_txt), line, fill=(226, 232, 240), font=f_small)
            y_txt += 20
        y_txt += 6

    d.rounded_rectangle((788, 522, 1140, 558), radius=10, fill=(120, 53, 15))
    d.text((800, 531), "Days 6–14 = Pattern Trends (High Uncertainty)", fill=(254, 243, 199), font=load_font(14, bold=True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def render_santa_graphic(day_num: int, out_path: Path) -> Path:
    """Festive 1200x630 Worldwide Santa Tracker announcement graphic (Dec 23 & Dec 24)."""
    is_eve = day_num >= 24
    canvas = Image.new("RGBA", (1200, 630), (14, 15, 29, 255))
    draw_header_footer(
        canvas,
        badge_text="CHRISTMAS EVE LIVE TRACKING" if is_eve else "ANNUAL HOLIDAY SPECIAL · DEC 23–26",
        badge_color=(185, 28, 28) if is_eve else (21, 128, 61),
        title=(
            "Santa Is Flying! Track Him Live Worldwide"
            if is_eve
            else "Track Santa Around the World at HeelerWN!"
        ),
        subtitle="NORAD-Style Global Christmas Eve Route · Live Presents Counter · Arkansas Arrival Countdown (CST)",
        footer_right="heelerwn.com/santa",
    )

    # Left world-radar panel (global equirectangular grid + glowing flight arc across all continents)
    map_box = (36, 132, 740, 572)
    x0, y0, x1, y1 = map_box
    mw, mh = x1 - x0, y1 - y0
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle(map_box, radius=18, fill=(11, 20, 38, 255), outline=(180, 83, 9, 220), width=2)

    def wpt(lon: float, lat: float) -> tuple[float, float]:
        px = x0 + ((lon + 180.0) / 360.0) * mw
        py = y0 + ((86.0 - lat) / 146.0) * mh
        return (px, py)

    # Subtle lat/lon graticule lines
    for lon in range(-150, 180, 30):
        p_top = wpt(lon, 85)
        p_bot = wpt(lon, -55)
        od.line([p_top, p_bot], fill=(30, 48, 78, 130), width=1)
    for lat in (-30, 0, 30, 60):
        p_l = wpt(-180, lat)
        p_r = wpt(180, lat)
        od.line([p_l, p_r], fill=(30, 48, 78, 130), width=1)

    # Stylized festive radar rings centered on the globe
    cx, cy = x0 + mw * 0.5, y0 + mh * 0.48
    for rad in (85, 165, 245, 325):
        od.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(56, 189, 248, 45), width=1)

    # Stylized continental landmasses (clean dark-emerald/slate silhouettes)
    continents = [
        # North America
        [(-165, 65), (-140, 70), (-95, 70), (-60, 52), (-75, 35), (-82, 25), (-98, 22), (-105, 18), (-118, 32), (-125, 48), (-150, 60)],
        # South America
        [(-80, 10), (-60, 10), (-35, -6), (-42, -23), (-55, -36), (-68, -52), (-75, -45), (-72, -18), (-81, -4)],
        # Europe
        [(-10, 36), (25, 36), (45, 48), (55, 65), (20, 70), (5, 60), (-8, 48)],
        # Africa
        [(-17, 15), (10, 36), (35, 31), (50, 11), (40, -15), (20, -35), (12, -20), (8, 4), (-12, 6)],
        # Asia
        [(45, 45), (75, 72), (140, 70), (170, 62), (142, 42), (122, 24), (104, 2), (78, 8), (60, 24), (42, 30)],
        # Australia
        [(114, -22), (132, -12), (153, -24), (148, -38), (115, -34)],
    ]
    for poly in continents:
        pts = [wpt(lo, la) for lo, la in poly]
        od.polygon(pts, fill=(24, 44, 68, 235), outline=(66, 100, 138, 210))

    # Global Christmas Eve flight path (east-to-west around Earth)
    flight_legs = [
        [(168, 82), (175, 62), (174, -36), (151, -34), (139, 35), (116, 40), (103, 1), (77, 28), (55, 25), (37, 55), (2, 48), (0, 51), (-22, 64), (-43, -22), (-58, -34), (-74, 4), (-74, 40), (-84, 33), (-92.3, 34.8), (-105, 39), (-118, 34), (-150, 61), (-157, 21)],
    ]
    for leg in flight_legs:
        pts = [wpt(lo, la) for lo, la in leg]
        od.line(pts, fill=(251, 191, 36, 235), width=4)

    # Highlight iconic world stops + bright Arkansas star pin
    world_stops = [
        ("North Pole", 0, 81, (248, 113, 113)),
        ("Sydney", 151, -34, (251, 191, 36)),
        ("Tokyo", 139, 35, (251, 191, 36)),
        ("Paris", 2, 48, (251, 191, 36)),
        ("Rio", -43, -22, (251, 191, 36)),
        ("New York", -74, 40, (251, 191, 36)),
        ("Hawaii", -157, 21, (251, 191, 36)),
    ]
    f_lbl = load_font(12, bold=True)
    for cname, lo, la, col in world_stops:
        px, py = wpt(lo, la)
        od.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(*col, 255), outline=(255, 255, 255, 255), width=2)
        od.text((px + 8, py - 8), cname, fill=(226, 232, 240, 240), font=f_lbl)

    # Bright Arkansas target pin
    ax, ay = wpt(-92.3, 34.8)
    od.ellipse((ax - 14, ay - 14, ax + 14, ay + 14), fill=(239, 68, 68, 90), outline=(56, 189, 248, 245), width=2)
    od.ellipse((ax - 6, ay - 6, ax + 6, ay + 6), fill=(239, 68, 68, 255), outline=(255, 255, 255, 255), width=2)
    draw_city_pill(od, ax + 18, ay + 36, "ARKANSAS", "Midnight CST!", pill_bg=(127, 29, 29, 240), val_color=(254, 240, 138), border_color=(56, 189, 248, 245))

    # Festive subtle snow dots across top of map
    for sx, sy, sr in ((80, 165, 2), (160, 152, 3), (290, 160, 2), (450, 150, 3), (610, 168, 2), (695, 158, 3), (120, 215, 2), (540, 195, 2)):
        od.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(248, 250, 252, 160))

    composite_clipped(canvas, overlay, map_box)

    # Right festive feature card
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((764, 132, 1164, 572), radius=18, fill=(28, 18, 32), outline=(220, 38, 38), width=2)
    f_sec = load_font(15, bold=True)
    f_big = load_font(22, bold=True)
    f_body = load_font(15, bold=False)

    d.text((788, 152), "LIVE SANTA TRACKER TAB", fill=(252, 165, 165), font=f_sec)
    d.text((788, 180), "Open Dec 23 – Dec 26", fill=(254, 240, 138), font=f_big)
    d.line((788, 218, 1140, 218), fill=(88, 42, 56), width=1)

    features = [
        "• Tracks Santa around the ENTIRE globe",
        "• NORAD-style worldwide time-zone route",
        "• Live Presents Delivered counter",
        "• Countdown to Arkansas midnight flyover",
        "• Live Arkansas Christmas Eve weather",
        "• 100% Free & Zero Trackers for families",
    ]
    yt = 236
    for feat in features:
        d.text((788, yt), feat, fill=(241, 245, 249), font=f_body)
        yt += 34

    d.rounded_rectangle((788, 464, 1140, 512), radius=12, fill=(185, 28, 28), outline=(251, 191, 36), width=2)
    f_cta = load_font(17, bold=True)
    cta_txt = "Track Live: heelerwn.com/santa"
    cb = d.textbbox((0, 0), cta_txt, font=f_cta)
    d.text((788 + (352 - (cb[2] - cb[0])) / 2, 478), cta_txt, fill=(255, 255, 255), font=f_cta)
    d.text((788, 526), "Official military radar: noradsanta.org", fill=(148, 163, 184), font=load_font(13, bold=False))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG", optimize=True)
    return out_path


def build_santa_post(day_num: int) -> tuple[str, Path]:
    is_eve = day_num >= 24
    year = dt.datetime.now(CT).year
    facts = (
        f"Event: Annual Heeler Weather Network Worldwide Santa Tracker ({year})\n"
        f"Day: {'December 24 (Christmas Eve — LIVE TRACKING TODAY!)' if is_eve else 'December 23 (Tomorrow is Christmas Eve — Santa Tracker tab is NOW OPEN!)'}\n"
        "Features: Tracks Santa everywhere around the world (not just Arkansas!), NORAD-style global time-zone flight map, live presents delivered counter, Arkansas arrival countdown (Central Time), and live Arkansas Christmas Eve weather.\n"
        "100% free, kid-friendly, zero ads, zero trackers.\n"
        "Required link at end: https://heelerwn.com/santa"
    )
    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write a warm, festive, family-friendly Arkansas Facebook Page reminder post inviting families to track Santa around the world on our website:\n"
        + facts,
        max_tokens=260,
    )
    if not ai_text:
        if is_eve:
            ai_text = (
                "🎅 Christmas Eve is HERE — track Santa live around the world on Heeler Weather Network!\n\n"
                "• Follow Santa's sleigh across every continent on our interactive global radar map\n"
                "• Watch the live presents counter and countdown to his Arkansas midnight flyover\n"
                "• Check live Arkansas Christmas Eve temperatures & radar — 100% free & zero trackers\n\n"
                "Track Santa live now: https://heelerwn.com/santa"
            )
        else:
            ai_text = (
                "🎅 Our Worldwide Santa Tracker tab is NOW LIVE on Heeler Weather Network (Dec 23–26)!\n\n"
                "• Follow Santa's global journey across every continent & time zone starting Christmas Eve\n"
                "• Live North Pole takeoff countdown, presents delivered counter, and Arkansas arrival ETA\n"
                "• 100% free, kid-friendly, and zero trackers for Arkansas families\n\n"
                "Bookmark & check the countdown now: https://heelerwn.com/santa"
            )
    elif "heelerwn.com/santa" not in ai_text:
        ai_text += "\n\nTrack Santa worldwide: https://heelerwn.com/santa"

    img_path = render_santa_graphic(day_num, PREVIEW_DIR / "fb_santa_latest.png")
    return ai_text, img_path


# ---------------------------------------------------------------------------
# Post Builders (Facts + AI Copy + Graphic)
# ---------------------------------------------------------------------------
FB_SYSTEM_PROMPT = (
    "You are the Lead Meteorologist for Heeler Weather Network writing an official Facebook Page post for Arkansas residents. "
    "Write in a clear, calm, neighborly Arkansas tone. "
    "STRICT RULES: "
    "1) ONLY state temperatures, probabilities, dates, cities, counties, and hazards present in the provided data — NEVER invent numbers, future rain days, towns, or storms. "
    "2) Keep posts scannable with 1 short headline line + 3–4 short bullet lines (~80–140 words max). "
    "3) Plain text only (no markdown **bold** or # headers; modest weather emojis are fine). "
    "4) On warnings, say 'NOAA Weather Radio' and official National Weather Service alerts (never misspell). "
    "5) Always end with the exact heelerwn.com link provided."
)


def build_morning_post() -> tuple[str, Path]:
    hub_data: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = {
            ex.submit(http_get_json, f"{API_BASE}/api/home?location={hid}", 25): hid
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
    best_sev_headline = "No significant severe weather expected"
    valid_hubs = 0
    valid_hub_data: dict[str, dict[str, Any]] = {}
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
        facts_lines.append(
            f"- {name}: Current {cur_t_str} ({cur.get('condition', '')}), "
            f"Today High {hi}°F / Low {lo}°F, {td.get('condition', '')}, Precip {td.get('precip_chance_pct', 0)}%"
        )
        sev_h = h.get("severe_summary") or {}
        cat_h = str(sev_h.get("spc_category") or "NONE").upper()
        if SPC_RANK.get(cat_h, 0) > SPC_RANK.get(best_spc_cat, 0):
            best_spc_cat = cat_h
            best_sev_headline = str(sev_h.get("headline") or SPC_LABELS.get(cat_h, cat_h))

    if valid_hubs == 0:
        raise RuntimeError(f"All local /api/home hub payloads were stale or missing for {today_iso}")

    lr_home = valid_hub_data.get("little-rock-ar") or next(iter(valid_hub_data.values()))
    facts_lines.append(f"Statewide Max Official SPC Severe Outlook: {best_spc_cat} — {best_sev_headline}")
    facts_lines.append("Required link at end: https://heelerwn.com/")

    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write today's Arkansas Morning Weather Briefing Facebook post from these exact facts:\n"
        + "\n".join(facts_lines),
    )
    if not ai_text:
        lr_td = lr_home.get("today") or {}
        lr_hi = round((float(lr_td.get("high_min_f", 60)) + float(lr_td.get("high_max_f", 60))) / 2)
        lr_lo = round((float(lr_td.get("low_min_f", 40)) + float(lr_td.get("low_max_f", 40))) / 2)
        ai_text = (
            f"Good morning Arkansas! Here is your {now_ct.strftime('%A, %B %-d')} statewide outlook from Heeler Weather Network:\n\n"
            f"• Central AR (Little Rock): {lr_td.get('condition', '')}, High around {lr_hi}°F / Low {lr_lo}°F ({lr_td.get('precip_chance_pct', 0)}% precip).\n"
            f"• Severe Outlook: {best_sev_headline}.\n\n"
            "Check your exact town hourly forecast & live NEXRAD radar (100% free, zero trackers): https://heelerwn.com/"
        )
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nLive radar & town-by-town forecast: https://heelerwn.com/"

    img_path = render_morning_graphic(valid_hub_data, PREVIEW_DIR / "fb_morning_latest.png")
    return ai_text, img_path


def _active_convective_base_date() -> dt.date:
    """Exact SPC convective day anchor (rolls cleanly at 10:00 UTC = 4 AM CST / 5 AM CDT)."""
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=10)).date()


def compute_severe_coarse_sig(cand: tuple[int, str, dict[str, Any], bool, str]) -> str:
    rank, _sig, payload_c, is_ext_c, mode_lbl = cand
    if is_ext_c:
        return f"ext:{payload_c.get('date')}:r{rank}"
    day_num = int(payload_c.get("outlook_day") or (3 if "3" in mode_lbl else 2 if "2" in mode_lbl else 1))
    target_d = _active_convective_base_date() + dt.timedelta(days=day_num - 1)
    return f"d{day_num}:{target_d.isoformat()}:r{rank}"


def evaluate_severe_candidate() -> tuple[int, str, dict[str, Any], bool, str] | None:
    """Returns (rank, signature, payload, is_extended, mode_label) if severe threshold is met."""
    best: tuple[int, str, dict[str, Any], bool, str] | None = None
    for day in (1, 2, 3):
        try:
            s = http_get_json(f"{API_BASE}/api/severe?day={day}", 25)
        except Exception:
            continue
        ar_pts = [p for p in (s.get("points") or []) if p.get("in_arkansas", True)]
        max_rank = max((SPC_RANK.get(str(p.get("spc_category") or "NONE").upper(), 0) for p in ar_pts), default=0)
        max_tor = max((int(p.get("tornado_prob_pct") or 0) for p in ar_pts), default=0)
        max_wh = max((max(int(p.get("wind_prob_pct") or 0), int(p.get("hail_prob_pct") or 0)) for p in ar_pts), default=0)
        if max_rank >= 2 or max_tor >= 10 or max_wh >= 25:
            score = max(max_rank, 2)
            sig = f"day{day}:rank{max_rank}:tor{max_tor}:wh{max_wh}"
            if best is None or score > best[0]:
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
                sig = f"ext:{d_item.get('date')}:spc{spc_p}:hlr{hlr_p}"
                cand_ext = (2, sig, d_item, True, str(d_item.get("day_label") or "Days 4–8"))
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
        headline = f"Arkansas Extended Severe Watch — {mode_label}"
        facts = (
            f"Today's Date: {now_ct.strftime('%A, %B %-d, %Y')} (Central Time)\n"
            f"Extended Target Date: {mode_label} ({payload.get('date', '')}) — ONLY refer to {mode_label}, NEVER call it today!\n"
            f"Official NWS / NOAA SPC Day 4–8 Outlook: {payload.get('spc_status', '')} (max {payload.get('spc_max_prob_pct', 0)}%)\n"
            f"Heeler 3-Center Global Model Ensemble: {payload.get('heeler_max_prob_pct', 0)}% combined peak "
            f"(ECMWF IFS {payload.get('euro_max_prob_pct', 0)}%, NOAA GFS {payload.get('gfs_max_prob_pct', 0)}%, Canadian GEM {payload.get('gem_max_prob_pct', 0)}% — Model Agreement: {payload.get('model_agreement', '')})\n"
            f"Summary: {payload.get('summary', '')}\n"
            "IMPORTANT: Explicitly compare BOTH the Official NWS/SPC outlook AND our Heeler 3-center model ensemble (ECMWF, GFS, GEM), and clearly note that uncertainty is much higher past Days 1–3.\n"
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
        headline = f"Arkansas {mode_label} ({target_d.strftime('%a, %b %-d')}) Severe Outlook — {SPC_LABELS.get(str(top_cat).upper(), 'Active Monitoring')}"
        # On Day 3, wind_prob_pct holds Combined Severe probability (SPC & Heeler do not split Tor/Wind/Hail on Day 3!)
        if day_num == 3:
            prob_line = f"Peak Heeler Day 3 Combined Severe Probability (all hazards combined — NOT wind-only): {max_wnd}%"
        else:
            prob_line = f"Peak Heeler Probabilities: Tornado {max_tor}%, Damaging Wind {max_wnd}%, Large Hail {max_hil}%"
        raw_disc = str(payload.get("ai_discussion") or "").strip()
        if len(raw_disc) > 650:
            cut = raw_disc[:650]
            end_p = max(cut.rfind("."), cut.rfind("!"))
            raw_disc = cut[: end_p + 1] if end_p > 120 else cut.rsplit(" ", 1)[0] + "."
        facts = (
            f"Today's Date: {now_ct.strftime('%A, %B %-d, %Y')} (Central Time)\n"
            f"Outlook Target: {mode_label} — Valid {target_label} (STRICT RULE: Refer ONLY to {target_d.strftime('%A, %b %-d')}!)\n"
            f"Highest Official SPC Category in AR: {SPC_LABELS.get(str(top_cat).upper(), top_cat)}\n"
            f"{prob_line}\n"
            f"Forecaster Discussion: {raw_disc}\n"
            "Required link at end: https://heelerwn.com/severe"
        )

    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write an Arkansas Severe Weather Outlook Facebook post from these exact facts:\n" + facts,
    )
    if not ai_text:
        ai_text = f"⚠️ {headline}\n\nTrack county-level severe probabilities, official SPC polygons, and live NEXRAD radar: https://heelerwn.com/severe"
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nFull severe maps & live radar: https://heelerwn.com/severe"

    img_path = render_severe_graphic(payload, mode_label, headline, is_ext, PREVIEW_DIR / "fb_severe_latest.png")
    return ai_text, img_path, rank, sig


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
    exp_ct = format_ct_timestamp(alert.get("expires")) or "See official NWS warning"
    facts = (
        f"Event: {ev}\n"
        f"Headline: {alert.get('headline', '')}\n"
        f"Affected Areas: {alert.get('area_desc', '')}\n"
        f"Tornado Detection: {alert.get('tornado_detection', 'N/A')}\n"
        f"Damage Threat: {alert.get('damage_threat', 'Standard')}\n"
        f"Max Wind / Hail: {alert.get('max_wind_gust', 'N/A')} / {alert.get('max_hail_size', 'N/A')}\n"
        f"Storm Motion: {alert.get('storm_motion', 'N/A')}\n"
        f"Expires (Central Time): {exp_ct}\n"
        f"Safety Instruction: {str(alert.get('instruction') or '')[:260]}\n"
        "Include a clear life-safety reminder to follow official National Weather Service instructions.\n"
        "Required link at end: https://heelerwn.com/"
    )
    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write an urgent, concise Arkansas severe weather alert Facebook post from these exact official NWS facts:\n" + facts,
        max_tokens=240,
    )
    if not ai_text:
        ai_text = (
            f"🚨 {ev.upper()} — {alert.get('area_desc', 'Arkansas')}\n"
            f"{alert.get('headline', '')}\n"
            f"{str(alert.get('instruction') or 'Take shelter immediately and follow official NWS warnings.')[:220]}\n\n"
            "Live NEXRAD radar & county alerts: https://heelerwn.com/"
        )
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nLive NEXRAD radar & alerts: https://heelerwn.com/"

    img_path = render_alert_graphic(alert, PREVIEW_DIR / "fb_alert_latest.png")
    return ai_text, img_path


def evaluate_longrange_candidate() -> tuple[dict[str, Any], int] | None:
    lr = http_get_json(f"{API_BASE}/api/long-range", 30)
    snow = lr.get("snow_potential") or {}
    snow_dust = int(snow.get("max_dusting_prob_pct") or 0)
    snow_1in = int(snow.get("max_1in_prob_pct") or 0)
    has_strong_snow = snow_dust >= 30 or snow_1in >= 15
    has_pattern = (
        bool(lr.get("special_event"))
        or int(lr.get("hazard_signal_pct") or 0) >= 45
        or int(lr.get("temp_trend_pct") or 0) >= 65
        or int(lr.get("precip_signal_pct") or 0) >= 65
    )
    if not (has_strong_snow or has_pattern):
        return None
    return lr, snow_dust


def build_longrange_post(
    force_preview: bool = False,
    precomputed: tuple[dict[str, Any], int] | None = None,
) -> tuple[str, Path, int] | None:
    if precomputed is not None:
        lr, snow_dust = precomputed
        snow = lr.get("snow_potential") or {}
        snow_1in = int(snow.get("max_1in_prob_pct") or 0)
    else:
        cand = evaluate_longrange_candidate()
        if cand is not None:
            lr, snow_dust = cand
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
    snow_line = (
        f"Snow Potential: max {snow_dust}% dusting, {snow_1in}% >=1\", outlier max {float(snow.get('max_outlier_in') or 0.0):.1f} in ({snow.get('peak_day_label') or 'Window'})\n"
        if lr.get("snow_potential")
        else ""
    )
    def _fmt_verdict(v: Any) -> str:
        if not isinstance(v, dict) or not v.get("category"):
            return "n/a"
        cat = str(v["category"])
        pct = int(v.get("probability_pct") or 0)
        return cat if (cat == "Equal Chances" or pct == 0) else f"{cat} ({pct}%)"

    v_lines = (
        f"6–10 Day Temp: Heeler {_fmt_verdict(lr.get('heeler_6_10_temp'))} vs Official NOAA CPC {_fmt_verdict(lr.get('cpc_6_10_temp'))}\n"
        f"6–10 Day Precip: Heeler {_fmt_verdict(lr.get('heeler_6_10_precip'))} vs Official NOAA CPC {_fmt_verdict(lr.get('cpc_6_10_precip'))}\n"
        f"8–14 Day Temp: Heeler {_fmt_verdict(lr.get('heeler_8_14_temp'))} vs Official NOAA CPC {_fmt_verdict(lr.get('cpc_8_14_temp'))}\n"
        f"8–14 Day Precip: Heeler {_fmt_verdict(lr.get('heeler_8_14_precip'))} vs Official NOAA CPC {_fmt_verdict(lr.get('cpc_8_14_precip'))}\n"
    )
    facts = (
        f"Window: Days 6–14 ({lr.get('window_label', 'Days 6–14')})\n"
        f"Headline: {lr.get('pattern_headline', '')}\n"
        f"{v_lines}"
        f"Overall Temp Signal: {lr.get('temp_trend_label', '')} ({lr.get('temp_trend_pct', 0)}%)\n"
        f"Overall Precip Signal: {lr.get('precip_signal_label', '')} ({lr.get('precip_signal_pct', 0)}%)\n"
        f"{snow_line}"
        f"{events_line}"
        f"North AR: {split.get('ozarks_note', '')}\n"
        f"Central AR: {split.get('central_note', '')}\n"
        f"South AR: {split.get('south_delta_note', '')}\n"
        "IMPORTANT: Emphasize high uncertainty at Days 6–14 — these are ensemble trend probabilities, not locked-in totals.\n"
        "Required link at end: https://heelerwn.com/long-range"
    )
    ai_text = call_local_meteorologist_ai(
        FB_SYSTEM_PROMPT,
        "Write an Arkansas Days 6–14 Long-Range Outlook Facebook post from these exact facts:\n" + facts,
    )
    if not ai_text:
        ai_text = (
            f"📅 Arkansas Days 6–14 Outlook ({lr.get('window_label', '')})\n"
            f"• {lr.get('pattern_headline', 'Pattern update')}\n"
            f"• Temp: {lr.get('temp_trend_label', '')} | Precip: {lr.get('precip_signal_label', '')}\n"
            "Note: Long-range ensembles carry high uncertainty and will refine over the coming days.\n\n"
            "Interactive 6–10d, 8–14d & seasonal maps: https://heelerwn.com/long-range"
        )
    elif "heelerwn.com" not in ai_text:
        ai_text += "\n\nFull Days 6–14 & seasonal maps: https://heelerwn.com/long-range"

    img_path = render_longrange_graphic(lr, PREVIEW_DIR / "fb_longrange_latest.png")
    return ai_text, img_path, snow_dust


# ---------------------------------------------------------------------------
# Official Meta Graph API Publisher (Zero Third-Party SaaS)
# ---------------------------------------------------------------------------
def fb_verify_token(page_id: str, token: str, version: str = "v22.0") -> dict[str, Any]:
    # Pass Page Access Token in Authorization: Bearer header (never in URL query string)
    req = urllib.request.Request(
        f"https://graph.facebook.com/{version}/{page_id}?fields=id,name,link",
        headers={
            "Authorization": f"Bearer {token}",
            "User-Agent": "HeelerFBPoster/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def fb_publish_photo_post(
    page_id: str,
    token: str,
    message: str,
    image_path: Path,
    version: str = "v22.0",
) -> dict[str, Any]:
    boundary = f"----HeelerFB{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        parts.append(value.encode("utf-8"))
        parts.append(b"\r\n")

    add_field("message", message)
    add_field("published", "true")
    add_field("access_token", token)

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
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "HeelerFBPoster/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Meta Graph API HTTP {err.code}: {detail}") from err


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

    if dry_run or cfg.get("FB_DRY_RUN") == "1" or not (page_id and token):
        print(f"\n=== [DRY-RUN:{kind.upper()}] Graphic: {img_path} ===")
        print(message)
        print("=" * 60)
        return False

    res = fb_publish_photo_post(page_id, token, message, img_path, ver)
    post_id = res.get("post_id") or res.get("id") or "unknown"
    print(f"[fb-poster] Published {kind} post -> Meta post_id={post_id}")
    state.setdefault("recent_posts", []).append(
        {
            "kind": kind,
            "post_id": post_id,
            "ts": dt.datetime.now(CT).isoformat(),
            "preview": message[:120],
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

    # 1. Urgent High-Impact NWS Alerts (highest priority, sorted Warning > Watch before picking!)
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

        for al in sorted(alerts or [], key=_alert_sort_key):
            aid = str(al.get("id") or "")
            if not aid or aid in state.get("posted_alert_ids", {}):
                continue
            if not is_high_impact_ar_alert(al):
                continue
            ev_lower = str(al.get("event") or "").lower()
            area_key = f"{ev_lower[:24]}:{str(al.get('area_desc') or 'ar')[:48]}"
            last_cty = float(state.get("last_alert_county_ts", {}).get(area_key, 0))
            is_urgent_tor = "tornado warning" in ev_lower or bool(al.get("is_emergency"))
            if not is_urgent_tor and (now_ts - last_cty) < 15 * 60:
                continue
            msg, img = build_alert_post(al)
            if deliver(cfg, state, "alert", msg, img, dry_run=False):
                state.setdefault("posted_alert_ids", {})[aid] = now_ts
                state.setdefault("last_alert_county_ts", {})[area_key] = now_ts
                save_state(state)  # Persist immediately so a later timeout can never double-post
                break  # Max 1 alert post per 5-min tick so feed stays clean
    except Exception as exc:
        print(f"[fb-poster] Alert check error: {exc}", file=sys.stderr)

    # Cap non-alert posts to 1 per 5-min daemon tick so one tick never exceeds systemd TimeoutStartSec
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
                save_state(state)
                non_alert_posted = True
        except Exception as exc:
            print(f"[fb-poster] Morning post error: {exc}", file=sys.stderr)

    # 3. Severe Weather Outlook (enforce quiet hours 9 AM–9 PM CT for Days 2–8 & 24h cooldown on Days 4–8!)
    if not non_alert_posted:
        try:
            cand = evaluate_severe_candidate()
            if cand is not None:
                rank, sig, payload_c, is_ext_c, _ = cand
                # Never post routine Days 2–8 severe outlooks at midnight/4 AM CT! (Day 1 Enhanced+ may post anytime)
                quiet_ok = (8 <= now_ct.hour <= 21) or (not is_ext_c and str(payload_c.get("outlook_day")) == "1" and rank >= 3)
                elapsed = now_ts - float(state.get("last_severe_ts", 0))
                min_cd = 24 * 3600 if is_ext_c else 6 * 3600
                upgraded = rank > int(state.get("last_severe_rank", 0))
                # Use coarse signature with exact target date (not volatile 5% wobble or dateless d1:r2)
                coarse_sig = compute_severe_coarse_sig(cand)
                if quiet_ok and (elapsed >= min_cd or upgraded) and coarse_sig != state.get("last_severe_sig"):
                    res = build_severe_post(force_preview=False, precomputed=cand)
                    if res is not None:
                        msg, img, rank, _ = res
                        if deliver(cfg, state, "severe", msg, img, dry_run=False):
                            state["last_severe_ts"] = now_ts
                            state["last_severe_rank"] = rank
                            state["last_severe_sig"] = coarse_sig
                            save_state(state)
                            non_alert_posted = True
        except Exception as exc:
            print(f"[fb-poster] Severe outlook check error: {exc}", file=sys.stderr)

    # 4. Long-Range / Winter Snow Potential (check cooldown BEFORE running 14B LLM inference & PNG render!)
    if not non_alert_posted and 9 <= now_ct.hour <= 20:
        try:
            cand_lr = evaluate_longrange_candidate()
            if cand_lr is not None:
                snow_pct = cand_lr[1]
                elapsed = now_ts - float(state.get("last_longrange_ts", 0))
                snow_jump = snow_pct >= 30 and snow_pct >= int(state.get("last_longrange_snow_pct", 0)) + 20 and elapsed >= 12 * 3600
                if elapsed >= 48 * 3600 or snow_jump:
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
    ap.add_argument("--dry-run", choices=["morning", "severe", "alert", "longrange", "santa", "all"], help="Generate preview text + PNG graphics without posting")
    ap.add_argument("--post-now", choices=["morning", "severe", "longrange", "santa"], help="Immediately publish one post type")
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
        targets = ["morning", "severe", "alert", "longrange"] if args.dry_run == "all" else [args.dry_run]
        for t in targets:
            if t == "morning":
                msg, img = build_morning_post()
                deliver(cfg, state, "morning", msg, img, dry_run=True)
            elif t == "severe":
                res = build_severe_post(force_preview=True)
                if res:
                    deliver(cfg, state, "severe", res[0], res[1], dry_run=True)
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
                    posted = True
            elif args.post_now == "severe":
                res = build_severe_post(force_preview=True)
                if res and deliver(cfg, state, "severe", res[0], res[1], dry_run=False):
                    state["last_severe_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
                    state["last_severe_rank"] = res[2]
                    state["last_severe_sig"] = res[3]
                    posted = True
            elif args.post_now == "longrange":
                res_lr = build_longrange_post(force_preview=True)
                if res_lr and deliver(cfg, state, "longrange", res_lr[0], res_lr[1], dry_run=False):
                    state["last_longrange_ts"] = dt.datetime.now(dt.timezone.utc).timestamp()
                    state["last_longrange_snow_pct"] = res_lr[2]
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
