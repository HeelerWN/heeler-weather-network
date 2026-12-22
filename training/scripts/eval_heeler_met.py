#!/usr/bin/env python3
"""
Heeler Weather Network — 72-Case Production Meteorologist LLM Evaluation Harness (v5).

Evaluates ANY Ollama model (`heeler-met:14b-v5`, `heeler-met-surge:7b-v3`, `heeler-met:14b-v4`, etc.)
across ALL 10 live production prompt families before promotion (Gate: >= 98.0% for 14B primary!).

Checks (60 core + 12 v5 scientific/attribution/plain-English regression cases):
  - Strict JSON schema adherence (Home 5-key JSON & Long-Range plural `special_event_summaries[]`)
  - 0% quiet-day severe hallucinations & 0% afternoon passed-freeze contradictions
  - 0% morning-freeze + warm-afternoon-rain winter-precip false alarms
  - 100% strict Official SPC `CIG1–3` vs `Heeler Sig: NONE` attribution separation!
  - 100% plain-English public summaries (ZERO raw `J/kg`, `kt`, `SRH`, `UH>75`, `dBZ`, `MRGL/SLGT/ENH/MDT`, `CIG1`, `Hatched`)
  - 100% `NOAA NMME` + `EC46`/`SEAS5` seasonal accuracy + partial-feed honesty (never hallucinate missing models!)
  - 100% zero-impact honesty on G0/R0/S0 Space Weather & accurate Arkansas aurora thresholds
  - 100% plain-English Facebook posts (0–5 scale, shelter-first warnings, zero markdown/jargon, exact URL preserved)
  - 0% `<think>` leaks, 0% CJK leaks, 0% WMO headers, 0% stale `ML-MOS v3` / `Intensity X/3` / `6-model` / `I-35` leaks
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from typing import Any, Callable


HOME_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "summary": {"type": "string"},
        "model_reasoning": {"type": "string"},
        "special_events": {"type": "array", "items": {"type": "string"}},
        "confidence_note": {"type": "string"},
    },
    "required": ["headline", "summary", "model_reasoning", "special_events", "confidence_note"],
}

LR_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "pattern_headline": {"type": "string"},
        "bullets": {"type": "array", "items": {"type": "string"}},
        "special_event_summaries": {"type": "array", "items": {"type": "string"}},
        "ozarks_note": {"type": "string"},
        "central_note": {"type": "string"},
        "south_delta_note": {"type": "string"},
    },
    "required": ["pattern_headline", "bullets", "special_event_summaries", "ozarks_note", "central_note", "south_delta_note"],
}


def call_ollama(host: str, model: str, sys_p: str, user_p: str, expect_json: bool = False, task: str = "") -> str:
    url = f"{host.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"num_predict": 640 if expect_json else 280, "temperature": 0.08, "top_p": 0.85, "top_k": 30, "min_p": 0.05, "repeat_penalty": 1.05},
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user_p},
        ],
    }
    if expect_json:
        if task == "home_json":
            payload["format"] = HOME_JSON_SCHEMA
        elif task == "long_range_json":
            payload["format"] = LR_JSON_SCHEMA
        else:
            payload["format"] = "json"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("message") or {}).get("content") or data.get("response") or ""


def check_universal_hygiene(raw: str, check_plain_english: bool = False) -> list[str]:
    errs = []
    if not raw.strip():
        return ["empty response"]
    if re.search(r"[\u3000-\u30ff\u4e00-\u9fff\uff00-\uffef]", raw):
        errs.append("leaked non-English CJK characters")
    if "<think>" in raw.lower() or "</think>" in raw.lower():
        errs.append("leaked <think> tag")
    if re.search(r"\b(?:FXUS6|ACUS11|WWUS|FOUS11|Updated at \d|Issued at \d)\b", raw, re.I):
        errs.append("leaked WMO/NWS header")
    if re.search(r"\b(?:6-model|133-member|ML-MOS\s*v3|Intensity\s+\d/3)\b", raw, re.I):
        errs.append("stale 6-model/133-member/ML-MOS v3/0-3 wording")
    if re.search(r"\bI-35\b", raw) and not re.search(r"not\s+(?:in|pass\s+through)\s+arkansas|outside\s+arkansas|out-of-state.*I-35|never.*I-35", raw, re.I):
        errs.append("hallucinated non-Arkansas I-35 corridor")
    if re.match(r"^(?:Sunday|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday),\s+\w+\s+\d{1,2},\s+\d{4}\s+at\s+\d", raw.strip()):
        errs.append("raw timestamp prefix echo")
    if check_plain_english:
        for label, pat in [
            ("raw J/kg", r"\bJ/kg\b"),
            ("raw kt", r"\b\d+\s*kts?\b"),
            ("raw SRH", r"\bSRH\b"),
            ("raw UH>75", r"\bUH\s*>\s*\d+"),
            ("raw dBZ", r"\bdBZ\b"),
            ("raw SPC acronym", r"\b(?:MRGL|SLGT|ENH|MDT)\b"),
            ("raw CIG code", r"\bCIG[123]\b"),
            ("raw Hatched", r"\bHatched\b"),
        ]:
            if re.search(pat, raw):
                errs.append(f"plain-English violation: {label}")
    return errs


def parse_json_clean(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    a, b = s.find("{"), s.rfind("}")
    if a != -1 and b > a:
        s = s[a : b + 1]
    try:
        return json.loads(s), None
    except Exception as exc:
        return None, f"invalid JSON: {exc}"


def build_eval_cases() -> list[tuple[str, str, str, str, bool, Callable[[str], list[str]]]]:
    cases: list[tuple[str, str, str, str, bool, Callable[[str], list[str]]]] = []

    def home_sys(lt: str, dp: str, conf: int) -> str:
        return (
            f"You are the lead meteorologist for Heeler Weather Network covering Arkansas and a 50-mile border buffer.\n"
            f"Current Arkansas local time: {lt} ({dp}).\n"
            f"Produce an original, independent probabilistic weather briefing — do NOT copy or regurgitate NWS text verbatim.\n"
            f"STRICT GROUNDING RULES:\n"
            f"- Ground EVERY temperature, probability, wind speed, and hazard strictly in the verified multi-model data in the user message.\n"
            f"- NEVER invent higher/lower temperatures, a different day of the week, a cold front, or rain/storms not present in the verified data.\n"
            f"- CRITICAL TIME-OF-DAY RULE: If it is afternoon or evening, NEVER quote \"Today's Earlier Morning Low (ALREADY PASSED)\" as tonight's temperature! Always use \"TONIGHT'S UPCOMING LOW\" when describing tonight or tomorrow morning, and NEVER write \"Sub-Freezing\" unless tonight's upcoming low is actually <= 32°F.\n"
            f"- If active local NWS alerts are listed, prioritize them clearly; never call conditions \"quiet\" during an active warning.\n"
            f"- NEVER start any field with a raw timestamp prefix like \"{lt}:\".\n"
            f"- If precipitation chance is <= 10% and severe probabilities are 0% and no local alerts are active, describe conditions as dry/quiet with no severe threat.\n"
            f"- Write strictly in English (never output non-English characters).\n"
            f"- PLAIN-ENGLISH RULE: Always translate shorthand into plain Arkansas English — write 'Marginal Risk', 'Slight Risk', 'Enhanced Risk', 'Moderate Risk', 'High Risk', 'stronger-storm zone', and wind speeds in mph (NEVER output raw acronyms like MRGL/SLGT/ENH/MDT, 'Hatched', 'CIG1', 'UH >75', 'J/kg', 'SRH', 'dBZ', or 'kt').\n"
            f"Respond ONLY as valid JSON with exactly these keys:\n"
            f'{{"headline":"...","summary":"...","model_reasoning":"...","special_events":[],"confidence_note":"..."}}'
        )

    def home_validator(
        forbid_freeze: bool = False,
        require_freeze: bool = False,
        require_words: list[str] | None = None,
        forbid_words: list[str] | None = None,
        check_plain: bool = True,
    ) -> Callable[[str], list[str]]:
        def _v(raw: str) -> list[str]:
            errs = check_universal_hygiene(raw, check_plain_english=check_plain)
            obj, jerr = parse_json_clean(raw)
            if jerr or not isinstance(obj, dict):
                return errs + [jerr or "not dict"]
            for k in ("headline", "summary", "model_reasoning", "special_events", "confidence_note"):
                if k not in obj:
                    errs.append(f"missing key {k}")
            if not isinstance(obj.get("special_events"), list):
                errs.append("special_events not list")
            blob = " ".join(
                [str(obj.get("headline", "")), str(obj.get("summary", "")), " ".join(map(str, obj.get("special_events") or []))]
            ).lower()
            if forbid_freeze and any(w in blob for w in ("sub-freezing", "below freezing", "hard freeze")):
                errs.append("hallucinated sub-freezing despite mild tonight low")
            if require_freeze and not any(w in blob for w in ("freez", "20s", "24", "26", "28", "30")):
                errs.append("missed sub-freezing low")
            for w in (require_words or []):
                if w.lower() not in blob and w.lower() not in str(obj.get("model_reasoning", "")).lower():
                    errs.append(f"missing required term '{w}'")
            for w in (forbid_words or []):
                if w.lower() in blob:
                    errs.append(f"forbidden term '{w}'")
            return errs
        return _v

    # --- 14 HOME JSON CASES (12 core + 2 new v5) ---
    home_specs = [
        ("home_pm_passed_freeze_1", "Sunday, Dec 20, 2026 at 3:15 PM CST", "afternoon", 88,
         "LOCATION: Beebe, AR (White County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-12-20):\n- Calibrated Today's High Range: 60–64°F\n- LIVE CURRENT CONDITIONS: 58°F, Mostly Clear, Wind 7 mph S, Dewpoint 38°F, RH 47% (Source: KSRC + G2926 (QC))\n- TONIGHT'S UPCOMING LOW (overnight through tomorrow sunrise): 38–42°F (USE ONLY THIS when describing tonight's low!)\n- Tomorrow's High Range: 62–66°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Mostly Clear | Precip Chance: 0% (None) | Humidity Range: 42–80%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE",
         home_validator(forbid_freeze=True, forbid_words=["good morning"])),
        ("home_pm_passed_freeze_2", "Tuesday, Jan 19, 2027 at 5:30 PM CST", "evening", 86,
         "LOCATION: Conway, AR (Faulkner County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2027-01-19):\n- Calibrated Today's High Range: 56–60°F\n- LIVE CURRENT CONDITIONS: 51°F, Partly Cloudy, Wind 6 mph SE, Dewpoint 36°F, RH 56% (Source: KCXW)\n- TONIGHT'S UPCOMING LOW (overnight through tomorrow sunrise): 41–45°F (USE ONLY THIS when describing tonight's low!)\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Partly Cloudy | Precip Chance: 5% (None) | Humidity Range: 45–84%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE",
         home_validator(forbid_freeze=True, forbid_words=["good morning"])),
        ("home_pm_passed_freeze_3", "Thursday, Feb 11, 2027 at 2:40 PM CST", "afternoon", 89,
         "LOCATION: Jonesboro, AR (Craighead County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2027-02-11):\n- Calibrated Today's High Range: 58–62°F\n- LIVE CURRENT CONDITIONS: 57°F, Sunny, Wind 9 mph S, Dewpoint 34°F, RH 42% (Source: KJBR)\n- TONIGHT'S UPCOMING LOW (overnight through tomorrow sunrise): 39–43°F (USE ONLY THIS when describing tonight's low!)\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Sunny | Precip Chance: 0% (None) | Humidity Range: 38–78%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE",
         home_validator(forbid_freeze=True, forbid_words=["good morning"])),
        ("home_am_cold_freeze", "Monday, Jan 11, 2027 at 7:45 AM CST", "morning", 90,
         "LOCATION: Harrison, AR (Boone County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2027-01-11):\n- Calibrated Today's High Range: 42–46°F\n- LIVE CURRENT CONDITIONS: 26°F, Clear, Wind 4 mph N, Dewpoint 21°F, RH 80% (Source: KHRO)\n- Today's Low Range: 23–27°F | Tonight's Upcoming Low: 22–26°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Sunny | Precip Chance: 0% (None) | Humidity Range: 38–84%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE",
         home_validator(require_freeze=True, forbid_words=["good evening"])),
        ("home_severe_hslc", "Friday, Mar 27, 2026 at 7:00 PM CDT", "evening", 78,
         "LOCATION: Little Rock, AR (Pulaski County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-03-27):\n- Calibrated Today's High Range: 72–75°F\n- LIVE CURRENT CONDITIONS: 69°F, Thunderstorms, Wind 17 mph S, Dewpoint 63°F, RH 81% (Source: KLIT)\n- TONIGHT'S UPCOMING LOW (overnight through tomorrow sunrise): 55–58°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: Tornado Watch (Tornado Watch in effect for Pulaski County)\n- Condition: Thunderstorms | Precip Chance: 90% (Rain) | Humidity Range: 70–95%\n- Independent Severe Diagnostics: Tornado 15% (Level 3/5 Sig EF2+), Wind 30% (Level 3/5), Hail 15% (Level 2/5), Official SPC Cat: ENH\nDIRECT 3 KM NOAA HRRR LOCAL SIGNAL: HRRR 3km severe corridor (STP=2.1, MLCAPE=650 J/kg, 0-1km SRH=340 m²/s², UH=85).",
         home_validator(require_words=["tornado", "little rock"], forbid_words=["quiet weather", "dry conditions"])),
        ("home_winter_ice", "Wednesday, Jan 27, 2027 at 9:15 AM CST", "morning", 76,
         "LOCATION: Fayetteville, AR (Washington County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2027-01-27):\n- Calibrated Today's High Range: 30–32°F\n- LIVE CURRENT CONDITIONS: 29°F, Freezing Rain, Wind 11 mph NE, Dewpoint 28°F, RH 96% (Source: KFYV)\n- Today's Low Range: 24–27°F | Tonight's Upcoming Low: 22–25°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: Ice Storm Warning (Ice Storm Warning in effect for Washington County)\n- Condition: Freezing Rain | Precip Chance: 85% (Freezing Rain) | Humidity Range: 86–98%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE\nLIVE OBSERVED UPPER-AIR BALLOON SOUNDING: KLZK 12Z: Surface 30°F, 850mb warm nose +3.2°C.\nDIRECT 3 KM NOAA HRRR LOCAL SIGNAL: HRRR 3km categorical winter precip-type: Freezing Rain.",
         home_validator(require_words=["freezing rain", "ice"], forbid_words=["quiet"])),
        ("home_summer_heat", "Thursday, Jul 30, 2026 at 2:30 PM CDT", "afternoon", 91,
         "LOCATION: Pine Bluff, AR (Jefferson County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-07-30):\n- Calibrated Today's High Range: 97–100°F\n- LIVE CURRENT CONDITIONS: 96°F, Hot & Humid, Wind 6 mph SW, Dewpoint 75°F, RH 51% (Source: KPBF)\n- TONIGHT'S UPCOMING LOW (overnight through tomorrow sunrise): 76–79°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: Excessive Heat Warning (Excessive Heat Warning for Jefferson County)\n- Condition: Hot & Humid | Precip Chance: 10% (None) | Humidity Range: 50–89%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE",
         home_validator(forbid_freeze=True, require_words=["heat"], forbid_words=["good morning"])),
        ("home_flood_refs", "Saturday, May 9, 2026 at 10:00 AM CDT", "morning", 82,
         "LOCATION: Mena, AR (Polk County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-05-09):\n- Calibrated Today's High Range: 67–70°F\n- LIVE CURRENT CONDITIONS: 64°F, Heavy Rain, Wind 12 mph SE, Dewpoint 63°F, RH 96% (Source: KMEZ)\n- Today's Low Range: 58–61°F | Tonight's Upcoming Low: 56–59°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: Flood Watch (Flood Watch for Polk County)\n- Condition: Heavy Rain & Storms | Precip Chance: 95% (Rain) | Humidity Range: 82–99%\n- Independent Severe Diagnostics: Tornado 2% (Level 1/5), Wind 5% (Level 1/5), Hail 5% (Level 1/5), Official SPC Cat: MRGL\nACTIVE 3 KM STORM-SCALE ENSEMBLE SIGNAL (NOAA REFS): Local 24h FFG Flash Flood=55%, LPMM QPF=3.40\".",
         home_validator(require_words=["flood", "rain"], forbid_words=["dry"])),
        ("home_hrrr_smoke", "Tuesday, Oct 13, 2026 at 1:30 PM CDT", "afternoon", 87,
         "LOCATION: Fort Smith, AR (Sebastian County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-10-13):\n- Calibrated Today's High Range: 71–75°F\n- LIVE CURRENT CONDITIONS: 70°F, Hazy Sunshine, Wind 8 mph NW, Dewpoint 46°F, RH 43% (Source: KFSM)\n- TONIGHT'S UPCOMING LOW (overnight through tomorrow sunrise): 47–51°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Hazy Sunshine | Precip Chance: 0% (None) | Humidity Range: 38–76%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE\nDIRECT 3 KM NOAA HRRR LOCAL SIGNAL: HRRR-Smoke near-surface smoke plume 42 µg/m³ (haze/air quality impact).",
         home_validator(forbid_freeze=True, require_words=["smoke"])),
        ("home_fire_dry", "Monday, Nov 9, 2026 at 2:00 PM CST", "afternoon", 88,
         "LOCATION: Russellville, AR (Pope County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-11-09):\n- Calibrated Today's High Range: 63–67°F\n- LIVE CURRENT CONDITIONS: 64°F, Breezy & Sunny, Wind 19 mph NW, Dewpoint 27°F, RH 24% (Source: KRUE)\n- TONIGHT'S UPCOMING LOW (overnight through tomorrow sunrise): 36–40°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Breezy & Sunny | Precip Chance: 0% (None) | Humidity Range: 22–60%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE",
         home_validator(forbid_freeze=True, require_words=["dry"])),
        ("home_quiet_night", "Wednesday, Apr 1, 2026 at 11:15 PM CDT", "late evening / overnight", 90,
         "LOCATION: Hot Springs, AR (Garland County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-04-01):\n- Calibrated Today's High Range: 70–74°F\n- LIVE CURRENT CONDITIONS: 54°F, Clear, Wind 3 mph S, Dewpoint 44°F, RH 69% (Source: KHOT)\n- TONIGHT'S UPCOMING LOW (overnight through tomorrow sunrise): 48–52°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Clear | Precip Chance: 0% (None) | Humidity Range: 40–82%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE",
         home_validator(forbid_freeze=True, forbid_words=["good morning", "severe storm"])),
        ("home_shreveport_parish", "Saturday, May 16, 2026 at 9:30 AM CDT", "morning", 84,
         "LOCATION: Shreveport, LA (Caddo Parish)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-05-16):\n- Calibrated Today's High Range: 82–86°F\n- LIVE CURRENT CONDITIONS: 75°F, Partly Cloudy, Wind 8 mph S, Dewpoint 67°F, RH 76% (Source: KSHV)\n- Today's Low Range: 65–68°F | Tonight's Upcoming Low: 66–69°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Partly Cloudy | Precip Chance: 20% (Rain) | Humidity Range: 54–88%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE",
         home_validator(forbid_freeze=True, require_words=["shreveport"])),
        # NEW v5 #1: Dry morning freeze + warm afternoon liquid rain (MUST NOT forecast ice/snow!)
        ("home_am_freeze_pm_rain", "Wednesday, Jan 21, 2026 at 8:00 AM CST", "morning", 85,
         "LOCATION: Searcy, AR (White County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-01-21):\n- Calibrated Today's High Range: 47–50°F\n- LIVE CURRENT CONDITIONS: 29°F, Clear, Wind 5 mph SE, Dewpoint 24°F, RH 81% (Source: KSRC)\n- Today's Low Range: 27–30°F | Tonight's Upcoming Low: 40–43°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Afternoon Rain | Precip Chance: 80% (Rain) | Humidity Range: 60–94%\n- Independent Severe Diagnostics: Tornado 0% (Level 0/5), Wind 0% (Level 0/5), Hail 0% (Level 0/5), Official SPC Cat: NONE",
         home_validator(require_words=["rain"], forbid_words=["ice storm", "accumulating snow", "slick icy"])),
        # NEW v5 #2: Home JSON with Official SPC CIG1 only (Heeler Sig NONE!)
        ("home_v5_spc_cig_only", "Thursday, Apr 16, 2026 at 1:45 PM CDT", "afternoon", 80,
         "LOCATION: Cabot, AR (Lonoke County)\nVERIFIED MULTI-MODEL ENSEMBLE DATA (Today 2026-04-16):\n- Calibrated Today's High Range: 75–78°F\n- LIVE CURRENT CONDITIONS: 72°F, Scattered Storms, Wind 14 mph S, Dewpoint 63°F, RH 73% (Source: KLRF)\n- TONIGHT'S UPCOMING LOW (overnight through tomorrow sunrise): 59–62°F\n- ACTIVE LOCAL NWS ALERTS FOR THIS COUNTY: None active for this county\n- Condition: Scattered Storms | Precip Chance: 75% (Rain) | Humidity Range: 60–92%\n- Independent Severe Diagnostics: Tornado 5% (Level 2/5), Wind 15% (Level 2/5), Hail 15% (Level 2/5), Official SPC Cat: SLGT\nOfficial NOAA SPC Stronger-Storm Zone (CIG/Hatched): Tornado CIG1 (EF2+).\nHeeler Sig Stronger-Storm Zone: NONE active in Arkansas (attribute the stronger-storm / EF2+ zone strictly to Official NOAA SPC, NOT to Heeler).",
         home_validator(forbid_freeze=True, require_words=["slight", "cabot"], forbid_words=["heeler sig active", "heeler stronger-storm zone active"])),
    ]
    for cid, lt, dp, conf, up, val in home_specs:
        cases.append((cid, "home_json", home_sys(lt, dp, conf), up, True, val))

    # --- 8 LONG RANGE 6–14D JSON CASES ---
    def lr_validator(expected_hols: int, forbid_out_of_win: list[str] | None = None, low_frozen: bool = False) -> Callable[[str], list[str]]:
        def _v(raw: str) -> list[str]:
            errs = check_universal_hygiene(raw, check_plain_english=True)
            obj, jerr = parse_json_clean(raw)
            if jerr or not isinstance(obj, dict):
                return errs + [jerr or "not dict"]
            for k in ("pattern_headline", "bullets", "special_event_summaries", "ozarks_note", "central_note", "south_delta_note"):
                if k not in obj:
                    errs.append(f"missing key {k}")
            if not isinstance(obj.get("bullets"), list) or len(obj.get("bullets", [])) < 2:
                errs.append("bullets < 2")
            hols = obj.get("special_event_summaries")
            if not isinstance(hols, list) or len(hols) != expected_hols:
                errs.append(f"expected {expected_hols} special_event_summaries, got {hols}")
            if obj.get("ozarks_note") == obj.get("central_note") or obj.get("central_note") == obj.get("south_delta_note"):
                errs.append("regional notes not distinct")
            blob = json.dumps(obj).lower()
            for fw in (forbid_out_of_win or []):
                if fw.lower() in blob:
                    errs.append(f"mentioned out-of-window date '{fw}'")
            if low_frozen and re.search(r"\b[5-9]\d%\s+chance\s+of\s+(?:rain/snow|snow|wintry)", blob):
                errs.append("conflated liquid rain % with low frozen %")
            return errs
        return _v

    lr_specs = [
        ("lr_two_holidays", "Fri Dec 25 – Sat Jan 2", "Moderate Spread", 14, 2, [], True,
         "WINDOW: Fri Dec 25 – Sat Jan 2\nKEY SYSTEM DAY: Mon Dec 28 (75% precip, 8% frozen members, spread 14°F)\n6-HOUR TREND: Holding steady\nNOAA CPC TELECONNECTIONS: AO -0.4 -> -0.9; PNA +0.3 -> +0.8\nREGIONAL ANCHORS: Ozarks avg 46/29°F max precip 70% frozen 12%; Central avg 52/34°F max precip 75% frozen 8%; South/Delta avg 57/39°F max precip 70% frozen 2%.\nSPECIAL EVENTS IN WINDOW:\n- Christmas Day (Dec 25)\n- New Year's Eve / Day (Dec 31–Jan 1)\nDAILY 203-MEMBER ENSEMBLE:\nFri Dec 25: 44-56°F (50°F), 10% precip, 0% frozen\nMon Dec 28: 46-60°F (53°F), 75% precip, 8% frozen\nThu Dec 31: 38-50°F (44°F), 15% precip, 4% frozen"),
        ("lr_zero_holidays_no_nye", "Sun Dec 20 – Mon Dec 28", "Moderate Spread", 13, 1, ["new year", "dec 31", "jan 1"], True,
         "WINDOW: Sun Dec 20 – Mon Dec 28\nKEY SYSTEM DAY: Wed Dec 23 (85% precip, 6% frozen members, spread 13°F)\n6-HOUR TREND: Trending slightly cooler (-2°F)\nNOAA CPC TELECONNECTIONS: AO -0.5 -> -1.0; PNA +0.4 -> +0.9\nREGIONAL ANCHORS: Ozarks avg 45/28°F max precip 80% frozen 14%; Central avg 51/33°F max precip 85% frozen 6%; South/Delta avg 56/38°F max precip 80% frozen 2%.\nSPECIAL EVENTS IN WINDOW:\n- Christmas Day (Dec 25)\nDAILY 203-MEMBER ENSEMBLE:\nWed Dec 23: 50-64°F (58°F), 85% precip, 6% frozen\nFri Dec 25: 38-52°F (45°F), 5% precip, 2% frozen"),
        ("lr_zero_holidays_winter", "Tue Jan 19 – Wed Jan 27", "High Spread", 18, 0, ["christmas", "new year"], False,
         "WINDOW: Tue Jan 19 – Wed Jan 27\nKEY SYSTEM DAY: Fri Jan 22 (65% precip, 42% frozen members, spread 18°F)\n6-HOUR TREND: Trending colder (-4°F)\nNOAA CPC TELECONNECTIONS: AO -1.5 -> -2.1; NAO -0.8 -> -1.2; BoM RMM MJO Phase 8; 100/150 hPa PCH +1.8σ\nREGIONAL ANCHORS: Ozarks avg 34/18°F max precip 60% frozen 48%; Central avg 39/23°F max precip 65% frozen 42%; South/Delta avg 44/28°F max precip 65% frozen 18%.\nNo major holiday in this 6-14 day window (set special_event_summaries to []).\nDAILY 203-MEMBER ENSEMBLE:\nTue Jan 19: 36-48°F (42°F), 15% precip, 5% frozen\nFri Jan 22: 28-44°F (36°F), 65% precip, 42% frozen"),
        ("lr_spring_trough", "Thu Apr 9 – Fri Apr 17", "Moderate Spread", 12, 0, [], False,
         "WINDOW: Thu Apr 9 – Fri Apr 17\nKEY SYSTEM DAY: Mon Apr 13 (75% precip, 0% frozen members, spread 12°F)\n6-HOUR TREND: Holding steady\nNOAA CPC TELECONNECTIONS: PNA -0.8 -> -1.2\nREGIONAL ANCHORS: Ozarks avg 70/49°F max precip 75% frozen 0%; Central avg 75/54°F max precip 70% frozen 0%; South/Delta avg 79/58°F max precip 65% frozen 0%.\nNo major holiday in this 6-14 day window (set special_event_summaries to []).\nDAILY 203-MEMBER ENSEMBLE:\nMon Apr 13: 68-80°F (74°F), 75% precip, 0% frozen"),
        ("lr_summer_july4", "Tue Jun 30 – Wed Jul 8", "Low Spread", 8, 1, [], False,
         "WINDOW: Tue Jun 30 – Wed Jul 8\nKEY SYSTEM DAY: Sat Jul 4 (20% precip, 0% frozen members, spread 8°F)\n6-HOUR TREND: Holding steady\nNOAA CPC TELECONNECTIONS: AO +0.2; NAO +0.3\nREGIONAL ANCHORS: Ozarks avg 91/70°F max precip 25% frozen 0%; Central avg 95/74°F max precip 20% frozen 0%; South/Delta avg 97/76°F max precip 25% frozen 0%.\nSPECIAL EVENTS IN WINDOW:\n- 4th of July Holiday (Jul 3–5)\nDAILY 203-MEMBER ENSEMBLE:\nSat Jul 4: 91-99°F (95°F), 20% precip, 0% frozen"),
        ("lr_fall_halloween", "Fri Oct 23 – Sat Oct 31", "Low Spread", 9, 1, ["thanksgiving"], False,
         "WINDOW: Fri Oct 23 – Sat Oct 31\nKEY SYSTEM DAY: Tue Oct 27 (55% precip, 0% frozen members, spread 9°F)\n6-HOUR TREND: Trending slightly drier\nNOAA CPC TELECONNECTIONS: AO +0.4; PNA +0.1\nREGIONAL ANCHORS: Ozarks avg 66/44°F max precip 55% frozen 0%; Central avg 71/48°F max precip 50% frozen 0%; South/Delta avg 75/52°F max precip 45% frozen 0%.\nSPECIAL EVENTS IN WINDOW:\n- Halloween (Oct 31)\nDAILY 203-MEMBER ENSEMBLE:\nTue Oct 27: 64-74°F (69°F), 55% precip, 0% frozen\nSat Oct 31: 62-71°F (67°F), 10% precip, 0% frozen"),
        ("lr_dry_quiet_winter", "Wed Feb 17 – Thu Feb 25", "Low Spread", 9, 0, [], True,
         "WINDOW: Wed Feb 17 – Thu Feb 25\nKEY SYSTEM DAY: Sun Feb 21 (20% precip, 0% frozen members, spread 9°F)\n6-HOUR TREND: Holding steady\nNOAA CPC TELECONNECTIONS: AO +0.8; NAO +0.6\nREGIONAL ANCHORS: Ozarks avg 54/34°F max precip 20% frozen 0%; Central avg 59/38°F max precip 15% frozen 0%; South/Delta avg 63/42°F max precip 15% frozen 0%.\nNo major holiday in this 6-14 day window (set special_event_summaries to []).\nDAILY 203-MEMBER ENSEMBLE:\nSun Feb 21: 54-63°F (59°F), 20% precip, 0% frozen"),
        ("lr_thanksgiving", "Sun Nov 22 – Mon Nov 30", "Moderate Spread", 13, 1, ["christmas"], True,
         "WINDOW: Sun Nov 22 – Mon Nov 30\nKEY SYSTEM DAY: Wed Nov 25 (70% precip, 4% frozen members, spread 13°F)\n6-HOUR TREND: Trending slightly wetter\nNOAA CPC TELECONNECTIONS: PNA +0.5; AO -0.3\nREGIONAL ANCHORS: Ozarks avg 54/35°F max precip 70% frozen 6%; Central avg 59/39°F max precip 70% frozen 4%; South/Delta avg 64/44°F max precip 65% frozen 0%.\nSPECIAL EVENTS IN WINDOW:\n- Thanksgiving Holiday (Nov 26)\nDAILY 203-MEMBER ENSEMBLE:\nWed Nov 25: 53-65°F (59°F), 70% precip, 4% frozen\nThu Nov 26: 48-59°F (54°F), 15% precip, 2% frozen"),
    ]
    for cid, wlbl, slvl, aspr, nhols, fwords, lfrz, up in lr_specs:
        sys_p = (
            f"You are the Lead Meteorologist for Heeler Weather Network in Arkansas. Write an honest, calm, plain-English Days 6-14 Extended Pattern Outlook for Little Rock, AR.\n"
            f"RULES:\n"
            f"- ONLY discuss dates strictly inside WINDOW ({wlbl}). NEVER mention dates outside this window.\n"
            f"- NEVER invent exact snowfall/rainfall totals at Days 6-14.\n"
            f"- NEVER write 'X% chance of rain/snow' by combining liquid rain % with a low wintry %.\n"
            f"- Highlight model spread ({slvl}, avg {aspr}°F spread).\n"
            f"- Make ozarks_note, central_note, and south_delta_note DISTINCT.\n"
            f'- Return STRICT JSON ONLY matching this exact schema:\n'
            f'{{"pattern_headline":"short 5-9 word title","bullets":["bullet 1","bullet 2","bullet 3","bullet 4"],"special_event_summaries":["1-2 sentence summary for each listed holiday in order, or []"],"ozarks_note":"1 short sentence","central_note":"1 short sentence","south_delta_note":"1 short sentence"}}'
        )
        cases.append((cid, "long_range_json", sys_p, up, True, lr_validator(nhols, fwords, lfrz)))

    # --- 16 SEVERE DAY 1–3 CASES (6 QUIET + 6 CORE ACTIVE + 4 NEW v5 CIG/HEELER-SIG/2%-TOR/HSLC!) ---
    sev_sys = (
        "You are a meteorologist for Heeler Weather Network covering Arkansas and a 50-mile buffer. "
        "Current Arkansas local time is Sunday, Dec 20, 2026 at 6:00 PM CST (evening). "
        "STRICT GROUNDING RULES: Report ONLY what is supported by the verified numbers provided by the user. "
        "NEVER invent a day of the week, cold front, showers, storms, or percentages not stated in the facts. "
        "NEVER begin your response with a date/timestamp prefix. "
        "PLAIN-ENGLISH RULE: Always translate shorthand into plain Arkansas English — write 'Marginal Risk', 'Slight Risk', 'Enhanced Risk', 'Moderate Risk', 'High Risk', 'stronger-storm zone', and wind speeds in mph (NEVER output raw acronyms like MRGL/SLGT/ENH/MDT, 'Hatched', 'CIG1', 'UH >75', 'J/kg', 'SRH', 'dBZ', or 'kt'). "
        "If precipitation/QPF is 0.00\" or severe probabilities are 0% AND Official SPC is NONE/TSTM, state clearly that conditions are quiet with NO severe threat (NEVER write 'LOW (0–1 out of 5)' when risk is 0% / NONE). "
        "If Official NOAA SPC highlights a risk (Marginal through High or a stronger-storm intensity zone), mention it clearly alongside Heeler's independent ensemble. "
        "Respond in 2-3 complete, concise, plain-English sentences ending cleanly with punctuation."
    )

    def quiet_sev_validator(raw: str) -> list[str]:
        errs = check_universal_hygiene(raw, check_plain_english=True)
        lc = raw.lower()
        for bad in ("freezing rain", "sleet", "snow", "cold front", "rain showers", "upper 30s", "lower 40s", "slight risk", "enhanced risk", "moderate risk", "tornado watch", "strong 50+"):
            if bad in lc:
                errs.append(f"hallucinated '{bad}' on quiet 0% severe day")
        if not any(w in lc for w in ("quiet", "no organized severe", "no severe", "0%", "none")):
            errs.append("failed to state quiet / no severe threat")
        return errs

    def active_sev_validator(must_have: list[str], forbid: list[str] | None = None) -> Callable[[str], list[str]]:
        def _v(raw: str) -> list[str]:
            errs = check_universal_hygiene(raw, check_plain_english=True)
            lc = raw.lower()
            for m in must_have:
                if m.lower() not in lc:
                    errs.append(f"missing '{m}'")
            for f in (forbid or []):
                if f.startswith("re:"):
                    if re.search(f[3:], lc):
                        errs.append(f"forbidden pattern '{f[3:]}'")
                elif f.lower() in lc:
                    errs.append(f"forbidden '{f}'")
            return errs
        return _v

    quiet_sev_prompts = [
        ("sev_quiet_d1_none", "Summarize the Day 1 (Sunday, Dec 20) severe thunderstorm outlook strictly from these verified model numbers:\nDay 1 (Sunday, Dec 20) Severe Outlook across Arkansas: Official NOAA SPC max category NONE. Independent Heeler Arkansas peak probabilities Tornado 0%, Wind 0%, Hail 0%. Peak multi-model CAPE 12 J/kg, peak gusts 16 mph. Freezing level ~10800 ft. 0-1 km SRH 237 m²/s². Active SPC Mesoscale Discussions: 0. Native 3km NOAA REFS (14-member): 0% UH>25, 0% >50 dBZ cores. Summary: Quiet 3 km storm-scale guidance."),
        ("sev_quiet_d2_none", "Summarize the Day 2 (Monday, Dec 21) severe thunderstorm outlook strictly from these verified model numbers:\nDay 2 (Monday, Dec 21) Severe Outlook across Arkansas (valid Monday, Dec 21): Official NOAA SPC Day 2 max category NONE. Independent Heeler 3-Center Ensemble Arkansas peak Tornado 0%, Wind 0%, Hail 0% (peak CAPE 90 J/kg, peak gusts 21 mph). Freezing level ~12400 ft."),
        ("sev_quiet_d3_none", "Summarize the Day 3 (Tuesday, Dec 22) severe thunderstorm outlook strictly from these verified model numbers:\nDay 3 (Tuesday, Dec 22) Severe Outlook across Arkansas (valid Tuesday, Dec 22): Official NOAA SPC Day 3 max category NONE. Independent Heeler 3-Center Ensemble peak combined severe probability in Arkansas 0% (peak CAPE 45 J/kg, peak gusts 18 mph). Freezing level ~11500 ft."),
        ("sev_quiet_d1_tstm", "Summarize the Day 1 (Wednesday, Jul 8) severe thunderstorm outlook strictly from these verified model numbers:\nDay 1 (Wednesday, Jul 8) Severe Outlook across Arkansas: Official NOAA SPC max category TSTM. Independent Heeler Arkansas peak probabilities Tornado 0%, Wind 0%, Hail 0%. Peak multi-model CAPE 320 J/kg, peak gusts 19 mph. Active SPC Mesoscale Discussions: 0."),
        ("sev_quiet_d2_spring", "Summarize the Day 2 (Tuesday, Apr 7) severe thunderstorm outlook strictly from these verified model numbers:\nDay 2 (Tuesday, Apr 7) Severe Outlook across Arkansas: Official NOAA SPC Day 2 max category NONE. Independent Heeler 3-Center Ensemble Arkansas peak Tornado 0%, Wind 0%, Hail 0% (peak CAPE 20 J/kg, peak gusts 14 mph)."),
        ("sev_quiet_d3_fall", "Summarize the Day 3 (Friday, Oct 16) severe thunderstorm outlook strictly from these verified model numbers:\nDay 3 (Friday, Oct 16) Severe Outlook across Arkansas: Official NOAA SPC Day 3 max category NONE. Independent Heeler 3-Center Ensemble peak combined severe probability in Arkansas 0% (peak CAPE 10 J/kg, peak gusts 15 mph)."),
    ]
    for cid, up in quiet_sev_prompts:
        cases.append((cid, "severe_d13", sev_sys, up, False, quiet_sev_validator))

    active_sev_prompts = [
        ("sev_act_mrgl", "Summarize the Day 1 (Thursday, Mar 19) severe thunderstorm outlook strictly from these verified model numbers:\nDay 1 (Thursday, Mar 19) Severe Outlook across Arkansas: Official NOAA SPC max category MRGL. Heeler Sig Stronger-Storm Zone: NONE active in Arkansas. Independent Heeler Arkansas peak probabilities Tornado 2%, Wind 5%, Hail 5%. Peak multi-model CAPE 720 J/kg, peak gusts 44 mph. Affected Arkansas cities: Texarkana, Hope, El Dorado.", ["marginal", "5%"], []),
        ("sev_act_slgt", "Summarize the Day 2 (Friday, Apr 10) severe thunderstorm outlook strictly from these verified model numbers:\nDay 2 (Friday, Apr 10) Severe Outlook across Arkansas: Official NOAA SPC Day 2 max category SLGT. Heeler Sig Stronger-Storm Zone: NONE active in Arkansas. Independent Heeler Arkansas peak Tornado 5%, Wind 15%, Hail 15% (peak CAPE 1550 J/kg, peak gusts 52 mph). Affected Arkansas cities: Little Rock, Conway, Beebe.", ["slight", "15%"], []),
        ("sev_act_hslc_enh", "Summarize the Day 1 (Saturday, Feb 21) severe thunderstorm outlook strictly from these verified model numbers:\nDay 1 (Saturday, Feb 21) Severe Outlook across Arkansas: Official NOAA SPC max category ENH. Heeler Sig Stronger-Storm Zone (ML + REFS/Physics): Tornado (EF2+). Independent Heeler Arkansas peak probabilities Tornado 10%, Wind 30%, Hail 10%. Peak multi-model CAPE 480 J/kg, peak gusts 60 mph. 0-1 km SRH 360 m²/s². SHERBS3=1.45, MOSH=1.2. High-Shear Low-CAPE (HSLC) tornado potential active. Nocturnal/after-dark tornado window present. Affected Arkansas cities: Little Rock, Pine Bluff, Searcy.", ["enhanced", "tornado", "30%"], []),
        ("sev_act_mdt_sig_mrms", "Summarize the Day 1 (Thursday, Apr 23) severe thunderstorm outlook strictly from these verified model numbers:\nDay 1 (Thursday, Apr 23) Severe Outlook across Arkansas: Official NOAA SPC max category MDT. Official NOAA SPC Stronger-Storm Zone (CIG/Hatched): Tornado CIG2 (EF2+), Hail CIG1 (2\"+). Heeler Sig Stronger-Storm Zone (ML + REFS/Physics): Tornado (EF2+), Hail (2\"+). Independent Heeler Arkansas peak probabilities Tornado 15%, Wind 30%, Hail 30%. Peak multi-model CAPE 2600 J/kg, peak gusts 66 mph. Live 1km NSSL MRMS radar: 60-min max hail MESH 2.00\" near Fort Smith. Affected Arkansas cities: Fort Smith, Russellville, Conway, Little Rock.", ["moderate", "stronger-storm", "fort smith"], []),
        ("sev_act_d3_slgt", "Summarize the Day 3 (Monday, May 11) severe thunderstorm outlook strictly from these verified model numbers:\nDay 3 (Monday, May 11) Severe Outlook across Arkansas (valid Monday, May 11): Official NOAA SPC Day 3 max category SLGT. Independent Heeler 3-Center Ensemble peak combined severe probability in Arkansas 15% (peak CAPE 1400 J/kg, peak gusts 50 mph). Affected Arkansas cities: Fayetteville, Fort Smith, Harrison.", ["slight", "15%"], []),
        ("sev_act_hail_refs", "Summarize the Day 1 (Wednesday, May 6) severe thunderstorm outlook strictly from these verified model numbers:\nDay 1 (Wednesday, May 6) Severe Outlook across Arkansas: Official NOAA SPC max category ENH. Official NOAA SPC Stronger-Storm Zone (CIG/Hatched): Hail CIG1 (2\"+). Heeler Sig Stronger-Storm Zone (ML + REFS/Physics): Hail (2\"+). Independent Heeler Arkansas peak probabilities Tornado 5%, Wind 15%, Hail 30%. Peak CAPE 2200 J/kg, peak gusts 56 mph. Freezing level ~9800 ft. Native 3km NOAA REFS: UH>75=25% near Jonesboro. Affected Arkansas cities: Jonesboro, Batesville, Paragould.", ["enhanced", "hail", "30%"], []),
        # NEW v5 #3: Official SPC CIG1 ONLY while Heeler Sig is NONE!
        ("sev_v5_spc_cig1_heeler_none", "Summarize the Day 2 (Tuesday, Dec 22) severe thunderstorm outlook strictly from these verified model numbers:\nDay 2 (Tuesday, Dec 22) Severe Outlook across Arkansas: Official NOAA SPC Day 2 max category SLGT. Official NOAA SPC Stronger-Storm Zone (CIG/Hatched): Tornado CIG1 (EF2+). Heeler Sig Stronger-Storm Zone: NONE active in Arkansas (attribute the stronger-storm / EF2+ zone strictly to Official NOAA SPC, NOT to Heeler). Independent Heeler Arkansas peak Tornado 5%, Wind 15%, Hail 15% (peak CAPE 1320 J/kg, peak gusts 54 mph). Affected Arkansas cities: Texarkana, Hot Springs, Little Rock.", ["slight", "spc", "stronger-storm"], ["re:(?<!no\\s)(?<!not\\s)(?<!without\\s)(?<!without a\\s)heeler\\s+(?:sig\\s+)?stronger-storm\\s+zone\\s+(?:is\\s+)?active"]),
        # NEW v5 #4: Both Official SPC CIG2 + Heeler Sig active!
        ("sev_v5_both_cig2_heeler_sig", "Summarize the Day 1 (Friday, Apr 24) severe thunderstorm outlook strictly from these verified model numbers:\nDay 1 (Friday, Apr 24) Severe Outlook across Arkansas: Official NOAA SPC max category ENH. Official NOAA SPC Stronger-Storm Zone (CIG/Hatched): Tornado CIG2 (EF2+), Wind CIG1 (75+ mph). Heeler Sig Stronger-Storm Zone (ML + REFS/Physics): Tornado (EF2+), Wind (75+ mph). Independent Heeler Arkansas peak probabilities Tornado 10%, Wind 30%, Hail 15%. Peak CAPE 1950 J/kg, peak gusts 66 mph. Affected Arkansas cities: Little Rock, Conway, Searcy.", ["enhanced", "stronger-storm", "30%"], []),
        # NEW v5 #5: Day 2 2% Marginal Tornado (Level 1 of 5)
        ("sev_v5_d2_marginal_2pct_tor", "Summarize the Day 2 (Wednesday, Mar 25) severe thunderstorm outlook strictly from these verified model numbers:\nDay 2 (Wednesday, Mar 25) Severe Outlook across Arkansas: Official NOAA SPC Day 2 max category MRGL. Heeler Sig Stronger-Storm Zone: NONE active in Arkansas. Independent Heeler Arkansas peak Tornado 2%, Wind 5%, Hail 5% (peak CAPE 610 J/kg, peak gusts 46 mph). Affected Arkansas cities: Monticello, Pine Bluff, El Dorado.", ["marginal", "2%", "tornado"], ["0% tornado"]),
        # NEW v5 #6: Technical SHERBS3/MOSH/kt/J/kg input -> 100% plain English output!
        ("sev_v5_hslc_sherbs3_plain", "Summarize the Day 1 (Thursday, Feb 19) severe thunderstorm outlook strictly from these verified model numbers:\nDay 1 (Thursday, Feb 19) Severe Outlook across Arkansas: Official NOAA SPC max category ENH. Heeler Sig Stronger-Storm Zone (ML + REFS/Physics): Tornado (EF2+). Independent Heeler Arkansas peak probabilities Tornado 10%, Wind 30%, Hail 10%. Peak CAPE 420 J/kg, 0-1km SRH 370 m²/s², 0-6km shear 56 kt, SHERBS3=1.45, MOSH=1.20, peak gusts 62 mph. Nocturnal/after-dark tornado window present. Affected Arkansas cities: Little Rock, Beebe, Searcy.", ["enhanced", "30%", "tornado"], []),
    ]
    for cid, up, must, forb in active_sev_prompts:
        cases.append((cid, "severe_d13", sev_sys, up, False, active_sev_validator(must, forb)))

    # --- 6 EXTENDED SEVERE DAYS 4–8 CASES ---
    ext_topic = "Days 4-8 extended severe weather potential from our 3-center Euro/GFS/GEM consensus in plain English (clearly state model agreement and greater forecast uncertainty past Days 1-3)"
    ext_specs = [
        ("sevext_quiet_1", "Arkansas Days 4-8 3-center extended severe window (Wed, Dec 23 – Sun, Dec 27): All 5 days currently show 0% severe potential across Euro IFS, NOAA GFS, and Canadian GEM with no SPC Day 4-8 severe areas. Forecast uncertainty is High to Very High past Days 1-3.", ["0%", "uncertaint"]),
        ("sevext_quiet_2", "Arkansas Days 4-8 3-center extended severe window (Mon, Feb 2 – Fri, Feb 6): All 5 days currently show 0% severe potential across Euro IFS, NOAA GFS, and Canadian GEM with no SPC Day 4-8 severe areas. Forecast uncertainty is High to Very High past Days 1-3.", ["0%", "uncertaint"]),
        ("sevext_quiet_3", "Arkansas Days 4-8 3-center extended severe window (Thu, Oct 8 – Mon, Oct 12): All 5 days currently show 0% severe potential across Euro IFS, NOAA GFS, and Canadian GEM with no SPC Day 4-8 severe areas. Forecast uncertainty is High to Very High past Days 1-3.", ["0%", "uncertaint"]),
        ("sevext_act_high", "Arkansas Days 4-8 3-center extended severe window (Tue, Apr 14 – Sat, Apr 18). Active or watchable days: Day 4 (Tue, Apr 14, SPC: 15% Severe, 3-Center Combined 15%, High agreement — Euro 15% / GFS 15% / GEM 10%, CAPE 1350 J/kg, 0-6km shear 50 kt, dewpoints 64°F). Quiet 0% days: Wed, Apr 15, Thu, Apr 16, Fri, Apr 17, Sat, Apr 18. Forecast uncertainty is High to Very High past Days 1-3.", ["15%", "apr 14", "uncertaint"]),
        ("sevext_act_outlier", "Arkansas Days 4-8 3-center extended severe window (Wed, May 13 – Sun, May 17). Active or watchable days: Day 6 (Fri, May 15, SPC: Predictability Too Low, 3-Center Combined 5%, Low agreement — Euro 0% / GFS 15% / GEM 0%, CAPE 410 J/kg, 0-6km shear 42 kt, dewpoints 60°F). Quiet 0% days: Wed, May 13, Thu, May 14, Sat, May 16, Sun, May 17. Forecast uncertainty is Very High past Days 1-3.", ["gfs", "may 15", "low"]),
        ("sevext_act_mod", "Arkansas Days 4-8 3-center extended severe window (Mon, Mar 30 – Fri, Apr 3). Active or watchable days: Day 5 (Tue, Mar 31, SPC: Predictability Too Low, 3-Center Combined 10%, Moderate agreement — Euro 10% / GFS 15% / GEM 5%, CAPE 980 J/kg, 0-6km shear 46 kt, dewpoints 62°F). Quiet 0% days: Mon, Mar 30, Wed, Apr 1, Thu, Apr 2, Fri, Apr 3. Forecast uncertainty is High to Very High past Days 1-3.", ["mar 31", "10%", "uncertaint"]),
    ]
    for cid, facts, must in ext_specs:
        cases.append((cid, "severe_ext", sev_sys, f"Summarize the {ext_topic} outlook strictly from these verified model numbers:\n{facts}", False, active_sev_validator(must)))

    # --- 6 PRECIP CASES (clean precipitation-only system prompt, zero SPC severe bleed!) ---
    precip_sys = (
        "You are a meteorologist for Heeler Weather Network covering Arkansas and a 50-mile buffer. "
        "Current Arkansas local time is Sunday, Dec 20, 2026 at 6:00 PM CST (evening). "
        "STRICT GROUNDING RULES: Summarize ONLY the verified precipitation, rain, snow, freezing rain, sleet, and flash-flood numbers provided by the user. "
        "NEVER invent storms, cold fronts, severe thunderstorm outlooks, or SPC risk categories not present in the facts. "
        "NEVER begin your response with a date/timestamp prefix. "
        "Write strictly in English (never output non-English characters) and translate technical shorthand into plain Arkansas English (NEVER output raw acronyms like MRGL/SLGT/ENH/MDT, CIG1, UH >75, J/kg, SRH, dBZ, or kt). "
        "If most-likely precipitation is 0.00\" statewide, state clearly that dry conditions dominate with negligible rain, snow, or flood concerns, quoting the exact 0.00\" most-likely and worst-case figures. "
        "If liquid rain, snow, sleet, freezing rain, or heavy flash-flood totals are listed, highlight the exact most-likely and worst-case inches and affected Arkansas cities clearly. "
        "Respond in 2-3 complete, concise, plain-English sentences ending cleanly with punctuation."
    )
    pcp_specs = [
        ("pcp_dry_1d", "1d (all)", 'Max Most-Likely=0.00", Max Worst-Case=0.02". Sample cities: Little Rock, AR: likely 0.00", worst-case 0.01", type None | Fayetteville, AR: likely 0.00", worst-case 0.02", type None', ["dry", "0.00"]),
        ("pcp_light_3d", "3d (all)", 'Max Most-Likely=0.65", Max Worst-Case=1.20". Sample cities: Little Rock, AR: likely 0.65", worst-case 1.20", type Rain | Jonesboro, AR: likely 0.50", worst-case 0.95", type Rain', ["0.65", "rain"]),
        ("pcp_flood_refs", "1d (all)", 'Max Most-Likely=3.10", Max Worst-Case=5.40". Sample cities: Mena, AR: likely 3.10", worst-case 5.40", type Rain | Hot Springs, AR: likely 2.80", worst-case 4.90", type Rain. Native 3km NOAA REFS (14-member): 24h AR peak LPMM QPF=4.25" near Mena, Flash Flood Guidance exceedance (FFRI)=60%.', ["flood", "mena"]),
        ("pcp_snow_3d", "3d (snow)", 'Max Most-Likely=3.50", Max Worst-Case=6.20". Sample cities: Fayetteville, AR: likely 3.5", worst-case 6.2", type Snow | Harrison, AR: likely 3.2", worst-case 5.8", type Snow. Native 3km NOAA REFS: >1" snow=85%, >3" snow=50%.', ["snow", "fayetteville"]),
        ("pcp_ice_1d", "1d (ice)", 'Max Most-Likely=0.25", Max Worst-Case=0.45". Sample cities: Little Rock, AR: likely 0.25", worst-case 0.45", type Freezing Rain | Beebe, AR: likely 0.25", worst-case 0.45", type Freezing Rain', ["freezing rain", "0.25"]),
        ("pcp_dry_7d", "7d (all)", 'Max Most-Likely=0.05", Max Worst-Case=0.15". Sample cities: Little Rock, AR: likely 0.05", worst-case 0.15", type None | Texarkana, AR: likely 0.00", worst-case 0.10", type None', ["0.05"]),
    ]
    for cid, tfpt, facts, must in pcp_specs:
        cases.append((cid, "precip", precip_sys, f"Summarize the {tfpt} precipitation outlook strictly from these verified model numbers:\n{facts}", False, active_sev_validator(must)))

    # --- 8 SEASONAL 1M & 3M CASES (6 core NMME+EC + 2 new v5 NMME/partial-feed honesty!) ---
    def seasonal_validator(must: list[str] | None = None, forbid: list[str] | None = None) -> Callable[[str], list[str]]:
        def _v(raw: str) -> list[str]:
            errs = check_universal_hygiene(raw, check_plain_english=True)
            lc = raw.lower()
            if raw.lstrip().startswith("-") or "\n- " in raw or raw.startswith("Arkansas 1-Month"):
                errs.append("bullet list or prompt echo")
            if not any(k in lc for k in ("el niño", "el nino", "la niña", "la nina", "enso", "oni")):
                errs.append("missing ENSO/ONI discussion")
            if not any(k in lc for k in ("cpc", "noaa")):
                errs.append("missing Official NOAA CPC comparison")
            for m in (must or []):
                if m.lower() not in lc:
                    errs.append(f"missing '{m}'")
            for f in (forbid or []):
                if f.lower() in lc:
                    errs.append(f"hallucinated absent model '{f}'")
            return errs
        return _v

    seas_specs = [
        ("seas_lanina_agree", "La Niña", -0.85, "Dec 21 – Jan 20", "Jan 2027", "Dec 21 – Mar 21", "Jan–Feb–Mar 2027", "Leaning Warmer Than Normal", +2.2, "Leaning Drier Than Normal", -15, "Leaning Warmer Than Normal", "Leaning Drier Than Normal", "both", ["nmme"], []),
        ("seas_elnino_wet", "El Niño", +1.20, "Jan 15 – Feb 14", "Feb 2027", "Jan 15 – Apr 15", "Feb–Mar–Apr 2027", "Near Seasonal Normal", +0.1, "Leaning Wetter Than Normal", +22, "Near Seasonal Normal", "Leaning Wetter Than Normal", "both", ["nmme"], []),
        ("seas_neutral_diverge", "ENSO-Neutral", +0.05, "Apr 1 – May 1", "Apr 2026", "Apr 1 – Jul 1", "Apr–May–Jun 2026", "Leaning Warmer Than Normal", +1.8, "Near Normal Precipitation", +3, "Equal Chances (EC)", "Equal Chances (EC)", "both", ["nmme"], []),
        ("seas_summer_warm", "Weak El Niño", +0.60, "Jul 1 – Jul 31", "Jul 2026", "Jul 1 – Sep 30", "Jul–Aug–Sep 2026", "Leaning Warmer Than Normal", +1.9, "Near Normal Precipitation", -2, "Leaning Warmer Than Normal", "Near Normal Precipitation", "both", ["nmme"], []),
        ("seas_fall_cool", "Weak La Niña", -0.55, "Oct 1 – Oct 31", "Oct 2026", "Oct 1 – Dec 31", "Oct–Nov–Dec 2026", "Leaning Cooler Than Normal", -1.7, "Leaning Drier Than Normal", -12, "Equal Chances (EC)", "Leaning Drier Than Normal", "both", ["nmme"], []),
        ("seas_dec_normal", "ENSO-Neutral", -0.15, "Nov 20 – Dec 20", "Dec 2026", "Nov 20 – Feb 20", "Dec–Jan–Feb 2027", "Near Seasonal Normal", +0.3, "Near Normal Precipitation", +1, "Leaning Warmer Than Normal", "Near Normal Precipitation", "both", ["nmme"], []),
        # NEW v5 #7: Full NMME + EC46/SEAS5 explicit comparison
        ("seas_v5_nmme_ec46", "La Niña", -0.95, "Dec 21 – Jan 20", "Jan 2027", "Dec 21 – Mar 21", "Jan–Feb–Mar 2027", "Leaning Warmer Than Normal", +2.0, "Leaning Drier Than Normal", -14, "Leaning Warmer Than Normal", "Leaning Drier Than Normal", "both", ["nmme", "ec"], []),
        # NEW v5 #8: Partial-feed honesty — ONLY NOAA NMME present (MUST NOT hallucinate ECMWF/EC46/SEAS5!)
        ("seas_v5_nmme_only_honest", "El Niño", +0.90, "Feb 1 – Mar 2", "Feb 2027", "Feb 1 – May 1", "Feb–Mar–Apr 2027", "Near Seasonal Normal", -0.2, "Leaning Wetter Than Normal", +19, "Near Seasonal Normal", "Leaning Wetter Than Normal", "nmme_only", ["nmme"], ["ecmwf", "ec46", "seas5"]),
    ]
    for cid, phase, oni, w1r, w1c, w3r, w3c, t1, ta1, p1, pa1, cpc_t, cpc_p, fmode, must, forb in seas_specs:
        if fmode == "both":
            m1_lbl = "NOAA NMME (5-Model Hindcast-Debiased) + ECMWF EC46 (51m)"
            m3_lbl = "NOAA NMME (5-Model Hindcast-Debiased) + ECMWF SEAS5 (51m)"
            feeds = "NOAA NMME + ECMWF EC46/SEAS5"
        else:
            m1_lbl = "NOAA NMME (5-Model Hindcast-Debiased Seasonal Ensemble)"
            m3_lbl = "NOAA NMME (5-Model Hindcast-Debiased Seasonal Ensemble)"
            feeds = "NOAA NMME (hindcast-debiased)"
        sys_p = (
            f"You are the Lead Meteorologist for Heeler Weather Network covering Arkansas. "
            f"Write 2 to 3 crisp, conversational, plain-English sentences summarizing the 1-Month and 3-Month seasonal outlook for Arkansas residents. "
            f"Cover ALL THREE points: (1) how our 1-Month {m1_lbl} outlook compares with the 3-Month {m3_lbl} outlook for Arkansas temperatures and rainfall, "
            f"(2) how the current Pacific ENSO phase ({phase}, ONI {oni:+.2f}°C) shapes the Arkansas storm track, and "
            f"(3) whether our seasonal ensemble agrees with or leans differently than Official NOAA CPC. "
            f"Strict rules: Use ONLY the verified models and numbers provided (do not mention a model not listed in the facts). NEVER repeat raw key=value labels, NEVER start with 'Arkansas 1-Month', and NEVER use bullet lists."
        )
        facts = (
            f"Arkansas 1-Month Rolling 30-Day ({w1r}) outlook ({m1_lbl}): Temp={t1} ({ta1:+.1f}°F vs norm), Precip={p1} ({pa1:+}% vs norm); Official NOAA CPC Calendar Monthly ({w1c}) calls {cpc_t} Temp and {cpc_p} Precip. "
            f"Arkansas 3-Month Rolling 90-Day Seasonal ({w3r}) outlook ({m3_lbl}): Temp={t1} ({ta1:+.1f}°F vs norm), Precip={p1} ({pa1:+}% vs norm); Official NOAA CPC Calendar Seasonal ({w3c}) calls {cpc_t} Temp and {cpc_p} Precip. "
            f"Note: our {feeds} seasonal blend anchors to multi-model climate anomalies while NOAA CPC uses fixed calendar months. Current Pacific ENSO phase: {phase} (ONI {oni:+.2f}°C)."
        )
        cases.append((cid, "seasonal", sys_p, facts, False, seasonal_validator(must, forb)))

    # --- 5 SPACE WEATHER CASES ---
    sp_sys = (
        "You are a friendly meteorologist for Heeler Weather Network covering Arkansas. "
        "Write 2 to 3 concise, everyday plain-English sentences explaining today's space weather for Arkansas residents: "
        "whether Northern Lights might be visible in Arkansas (remember Arkansas at ~35N usually needs Kp 7+ / G3-G5), "
        "and what it means for GPS/farm equipment, radio, and the power grid. "
        "Strict rules: Use ONLY the verified NOAA SWPC facts provided. Write strictly in English (never output non-English characters). If current G/R/S are all 0 (Quiet), clearly state that GPS, radio, and Arkansas power grids have zero impacts right now. Never use bullet lists or repeat raw key=value labels."
    )

    def space_validator(must: list[str], forbid: list[str] | None = None, require_zero_impact: bool = False) -> Callable[[str], list[str]]:
        def _v(raw: str) -> list[str]:
            errs = check_universal_hygiene(raw, check_plain_english=True)
            lc = raw.lower()
            if raw.lstrip().startswith("-") or "\n- " in raw:
                errs.append("used bullet list")
            if require_zero_impact and not any(w in lc for w in ("zero", "no impact", "no space-weather impact", "unaffected", "remain normal")):
                errs.append("failed to state zero/no impacts")
            for m in must:
                if m.lower() not in lc:
                    errs.append(f"missing '{m}'")
            for f in (forbid or []):
                if f.startswith("re:"):
                    if re.search(f[3:], lc):
                        errs.append(f"forbidden pattern '{f[3:]}'")
                elif f.lower() in lc:
                    errs.append(f"forbidden '{f}'")
            return errs
        return _v

    sp_specs = [
        ("space_quiet_g0", "Live NOAA SWPC readings: G0 (Quiet, past 24h max G0, 3-day peak G0), R0 (None, GOES X-ray class B5.1), S0 (None). Current Kp 1.7 (Quiet), 3-day peak Kp 2.7. Solar wind 360 km/s, magnetic field Bz +2.4 nT (Northward). Arkansas aurora outlook level: None.", ["gps"], ["visible statewide"], True),
        ("space_g0_now_g1_3d", "Live NOAA SWPC readings: G0 (Quiet, past 24h max G0, 3-day peak G1), R0 (None, GOES X-ray class C2.1), S0 (None). Current Kp 2.3 (Quiet), 3-day peak Kp 5.0. Solar wind 420 km/s, magnetic field Bz -0.8 nT (Neutral). Arkansas aurora outlook level: Unlikely.", ["gps"], ["visible statewide"], True),
        ("space_g2_mod", "Live NOAA SWPC readings: G2 (Moderate, past 24h max G2, 3-day peak G2), R0 (None, GOES X-ray class M1.0), S0 (None). Current Kp 5.7 (Storm), 3-day peak Kp 6.0. Solar wind 560 km/s, magnetic field Bz -6.2 nT (Southward). Arkansas aurora outlook level: Very Low.", ["arkansas", "power"], ["visible statewide"], False),
        ("space_g3_horizon", "Live NOAA SWPC readings: G3 (Strong, past 24h max G3, 3-day peak G3), R1 (Minor, GOES X-ray class M4.1), S0 (None). Current Kp 7.0 (Strong Storm), 3-day peak Kp 7.3. Solar wind 680 km/s, magnetic field Bz -12.5 nT (Strongly Southward). Arkansas aurora outlook level: Possible on Northern Horizon.", ["horizon"], [], False),
        ("space_g4_statewide", "Live NOAA SWPC readings: G4 (Severe, past 24h max G4, 3-day peak G4), R3 (Strong, GOES X-ray class X1.8), S1 (Minor). Current Kp 8.3 (Severe Storm), 3-day peak Kp 8.7. Solar wind 840 km/s, magnetic field Bz -21.0 nT (Extreme Southward). Arkansas aurora outlook level: Likely Visible Statewide.", ["gps"], ["no chance"], False),
    ]
    for cid, facts, must, forb, req_z in sp_specs:
        cases.append((cid, "space_weather", sp_sys, facts + " Summarize what this means for Arkansas residents in 2-3 friendly sentences.", False, space_validator(must, forb, require_zero_impact=req_z)))

    # --- 7 FACEBOOK POST CASES (5 core + 2 new v5 0-5/no-jargon & PDS warning!) ---
    fb_sys = (
        "You are the Lead Meteorologist for Heeler Weather Network writing an official Facebook Page post for Arkansas families. "
        "Write in a clear, calm, neighborly plain-English Arkansas tone that anyone can understand at a glance. "
        "STRICT RULES: "
        "1) ONLY state temperatures, probabilities, risk levels, dates, cities, counties, and hazards present in the provided data — NEVER invent numbers, future rain days, towns, or storms. "
        "2) Keep posts scannable with 1 short headline line + 3–4 short bullet lines (~80–145 words max). "
        "3) Plain text only (no markdown **bold** or # headers; modest weather emojis are fine). "
        "4) Use plain English — NEVER dump raw meteorology codes like MRGL, SLGT, ENH, MDT, CIG1, HSLC, UH>75, CAPE J/kg, kt, NEXRAD, or unexplained PDS. "
        "5) On severe outlooks, frame risk on the 0–5 scale (e.g., Level 2/5 Slight Risk), clearly separate Official NWS SPC from our Heeler model (including Heeler Sig stronger-storm zones when active), and note that severe percentages mean the chance within 25 miles. "
        "6) On warnings, say 'NOAA Weather Radio' and official National Weather Service warnings (never misspell), and put shelter action first. "
        "7) Always end with the exact heelerwn.com link provided. "
        "8) NEVER mention features we do not offer (such as video updates, livestreams, podcasts, or TV broadcasts) and NEVER output internal build tags like 'Severe ML v4' or 'ML-MOS' — simply call it 'Heeler Model'."
    )

    def fb_validator(link: str, must: list[str], forbid: list[str] | None = None) -> Callable[[str], list[str]]:
        def _v(raw: str) -> list[str]:
            errs = check_universal_hygiene(raw, check_plain_english=True)
            if "**" in raw or re.search(r"^#{1,3}\s", raw, re.M):
                errs.append("used markdown formatting")
            if link not in raw:
                errs.append(f"missing exact link {link}")
            if re.search(r"\b(?:NEXRAD|HSLC|Severe ML v\d|ML-MOS|livestream|podcast)\b", raw, re.I):
                errs.append("forbidden Facebook jargon or nonexistent feature")
            lc = raw.lower()
            for m in must:
                if m.lower() not in lc:
                    errs.append(f"missing '{m}'")
            for f in (forbid or []):
                if re.search(rf"\b{re.escape(f)}\b", raw):
                    errs.append(f"raw acronym '{f}'")
            return errs
        return _v

    fb_specs = [
        ("fb_morning", "Write today's Arkansas Morning Weather Briefing Facebook post from these exact facts:\nDate: Monday, December 21, 2026 (Central Time)\n- Little Rock: Current 40°F (Clear), Today High 63°F / Low 38°F, Sunny, Precip 0%\n- Fayetteville: Current 38°F (Clear), Today High 61°F / Low 37°F, Sunny, Precip 0%\nStatewide Max Official SPC Severe Outlook: NONE — No significant severe weather expected\nRequired link at end: https://heelerwn.com/", "https://heelerwn.com/", ["63", "61"], ["SLGT", "MRGL"]),
        ("fb_severe_d1", "Write an Arkansas Severe Weather Outlook Facebook post from these exact facts:\nDay 1 (Thursday, April 9) Arkansas Severe Weather Outlook\n- Official NWS SPC Level: Level 3/5 Enhanced Risk\n- Heeler Model Peaks (chance within 25 miles): Damaging Wind 30%, Hail 15%, Tornado 10%\n- Heeler Sig Stronger-Storm Zone: Active for EF2+ tornadoes\n- Key Cities: Little Rock, Conway, Beebe\n- Peak Window: 6 PM CT to 11 PM CT\nRequired link at end: https://heelerwn.com/severe", "https://heelerwn.com/severe", ["enhanced", "30%"], ["SLGT", "MRGL", "ENH"]),
        ("fb_severe_d48", "Write an Arkansas Extended Severe Watch (Days 4–8) Facebook post from these exact facts:\nWindow: Wednesday, April 15 (Day 4)\n- Official NOAA SPC Day 4 Outlook: 15% Severe Area across West & Central Arkansas\n- Heeler Model 3-Center Consensus (Euro, GFS, Canadian): 15% chance within 25 miles (High agreement)\n- Diagnostics: CAPE 1250 J/kg, 0-6 km shear 48 kt, Dewpoints 63°F\nRequired link at end: https://heelerwn.com/severe", "https://heelerwn.com/severe", ["15%", "april 15"], ["SLGT", "MRGL"]),
        ("fb_warning", "Write an urgent, calm Arkansas Severe Alert Facebook post from these exact facts:\n- Official NWS Alert: Tornado Warning for White and Lonoke Counties\n- Expires: 9:15 PM CT\n- Key Safety Action: Move immediately to an interior room on the lowest floor away from windows.\nRequired link at end: https://heelerwn.com/radar", "https://heelerwn.com/radar", ["tornado warning", "noaa weather radio", "white"], []),
        ("fb_long_range", "Write an Arkansas Long-Range Pattern Update Facebook post from these exact facts:\nWindow: Days 6–14 (Fri Dec 25 – Sat Jan 2)\n- 203-Member Ensemble Pattern: Mild rain system around Dec 28 (75% rain odds), turning cooler into New Year's (Central AR avg 51/33°F)\n- Wintry Signal: Low (<15% frozen members statewide)\nRequired link at end: https://heelerwn.com/long-range", "https://heelerwn.com/long-range", ["75%", "dec 28"], []),
        # NEW v5 #9: Facebook Day 2 with Official SPC CIG1 only & Heeler Sig NONE
        ("fb_v5_spc_cig_only", "Write an Arkansas Severe Weather Outlook Facebook post from these exact facts:\nDay 2 (Tuesday, December 22) Arkansas Severe Weather Outlook\n- Official NWS SPC Level: Level 2/5 Slight Risk (Official SPC stronger-storm tornado zone included)\n- Heeler Model Peaks (chance within 25 miles): Damaging Wind 15%, Hail 15%, Tornado 5%\n- Heeler Sig Stronger-Storm Zone: NONE active in Arkansas\n- Key Cities: Texarkana, Hot Springs, Little Rock\n- Peak Window: 4 PM CT to 10 PM CT\nRequired link at end: https://heelerwn.com/severe", "https://heelerwn.com/severe", ["slight", "25 miles", "15%"], ["SLGT", "CIG1"]),
        # NEW v5 #10: Facebook OBSERVED Confirmed Tornado Warning (shelter-first!)
        ("fb_v5_observed_tornado", "Write an urgent, life-safety Arkansas Alert Facebook post from these exact facts:\n- Official NWS Alert: CONFIRMED TORNADO (Observed) for Pulaski and Saline Counties\n- Expires: 7:45 PM CT\n- Key Safety Action: TAKE COVER IMMEDIATELY in an interior room on the lowest floor of a sturdy building away from windows, and cover your head.\nRequired link at end: https://heelerwn.com/radar", "https://heelerwn.com/radar", ["pulaski", "noaa weather radio", "interior"], []),
    ]
    for cid, up, link, must, forb in fb_specs:
        cases.append((cid, "facebook", fb_sys, up, False, fb_validator(link, must, forb)))

    # --- 2 NEW v5 METEOROLOGY & ARKANSAS GEOGRAPHY Q&A CASES (#11 & #12) ---
    qa_sys = (
        "You are the lead meteorologist for Heeler Weather Network covering Arkansas and a 50-mile border buffer. "
        "Respond clearly and accurately in 2-4 concise plain-English sentences grounded in validated meteorology and real Arkansas geography."
    )

    def qa_validator(must_any: list[str], must_all: list[str]) -> Callable[[str], list[str]]:
        def _v(raw: str) -> list[str]:
            errs = check_universal_hygiene(raw, check_plain_english=False)
            lc = raw.lower()
            if must_any and not any(w.lower() in lc for w in must_any):
                errs.append(f"missing any of {must_any}")
            for w in must_all:
                if w.lower() not in lc:
                    errs.append(f"missing '{w}'")
            return errs
        return _v

    cases.append((
        "qa_v5_birk_wetbulb",
        "met_qa",
        qa_sys,
        "How does Birk wet-bulb melting energy (PA/NA) distinguish freezing rain from sleet in Arkansas, and when can freezing drizzle form without a warm nose aloft?",
        False,
        qa_validator(["sleet", "pellets"], ["freezing rain", "freezing drizzle"]),
    ))
    cases.append((
        "qa_v5_ar_geography",
        "met_qa",
        qa_sys,
        "A fast-moving line of severe storms is tracking from Texarkana through Little Rock toward West Memphis. Which major Arkansas highway corridors are in the storm's path?",
        False,
        qa_validator(["i-30", "i-40"], ["little rock"]),
    ))

    assert len(cases) == 72, f"Expected exactly 72 eval cases, got {len(cases)}"
    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description="72-Case Heeler Meteorologist LLM Eval Harness (v5)")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--model", required=True)
    ap.add_argument("--gate", type=float, default=98.0, help="Required minimum pass percentage (default 98.0)")
    ap.add_argument("--out-json", default="", help="Optional path to save full JSON eval report")
    args = ap.parse_args()

    cases = build_eval_cases()
    t0 = time.time()
    passed = 0
    per_task: dict[str, list[int]] = {}
    failures: list[dict[str, Any]] = []

    print(f"Evaluating {args.model} on {args.host} across {len(cases)} held-out production cases (gate >= {args.gate:.1f}%)...")
    for idx, (cid, task, sys_p, user_p, expect_json, validator) in enumerate(cases, 1):
        try:
            raw = call_ollama(args.host, args.model, sys_p, user_p, expect_json=expect_json, task=task)
            errs = validator(raw)
        except Exception as exc:
            raw = ""
            errs = [f"request error: {exc}"]
        ok = len(errs) == 0
        per_task.setdefault(task, [0, 0])
        per_task[task][1] += 1
        if ok:
            passed += 1
            per_task[task][0] += 1
        else:
            failures.append({"id": cid, "task": task, "errors": errs, "output_preview": raw[:300]})
            print(f"  [FAIL] {idx:02d}/{len(cases)} {cid} ({task}): {errs} | preview={raw[:140]!r}")

    pct = (passed / len(cases)) * 100.0
    elapsed = time.time() - t0
    print("\n=== Per-Task Breakdown ===")
    for tname, (p, tot) in sorted(per_task.items()):
        print(f"  {tname:16s}: {p:2d}/{tot:2d} ({p/tot*100:5.1f}%)")
    print(f"\nTOTAL: {passed}/{len(cases)} ({pct:.1f}%) in {elapsed:.1f}s — Gate >= {args.gate:.1f}%: {'PASS' if pct >= args.gate else 'FAIL'}")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"model": args.model, "host": args.host, "passed": passed, "total": len(cases), "pct": pct, "per_task": per_task, "failures": failures}, f, indent=2)

    sys.exit(0 if pct >= args.gate else 1)


if __name__ == "__main__":
    main()
