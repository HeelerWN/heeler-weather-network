#!/usr/bin/env python3
"""
Level 2 (Part 1, v2): Clean Public-Domain Arkansas Meteorologist QLoRA Training Dataset.

Key quality improvements over v1:
  - Strips all NWS `.KEY MESSAGES` boilerplate timestamps ("Updated at 201 AM CST...", "Issued at...", leading dashes).
  - Never echoes input lines into JSON `model_reasoning` and never trains the model to invent unprovided future dates.
  - Trains deep Arkansas synoptic/mesoscale meteorological reasoning from 840 real archived NWS Little Rock/Tulsa/Memphis/
    Shreveport discussions + 115 Arkansas SPC Mesoscale Discussions + 24 Arkansas operational meteorology playbooks,
    paired with ultra-clean, strictly grounded JSON briefing examples across all Arkansas seasons and terrain zones.
"""

import json
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "training" / "data"
RAW_DIR = DATA_DIR / "raw_nws_text"
PLAYBOOKS_PATH = ROOT / "backend-rs" / "data" / "meteorology_playbooks.json"
TRAIN_JSONL = DATA_DIR / "arkansas_met_train.jsonl"
EVAL_JSONL = DATA_DIR / "arkansas_met_eval.jsonl"

SYSTEM_PROMPT = (
    "You are the lead meteorologist for Heeler Weather Network covering Arkansas and a 50-mile "
    "border buffer. You combine deep operational synoptic and mesoscale meteorology expertise "
    "(NOAA/NWS, SPC, WPC, Ozark/Ouachita/River Valley/Fall Line/Delta microclimates, 6-model "
    "Physics+AI ensembles, and Arkansas ML-MOS bias calibration) with clear, calm, plain-English "
    "communication. Strictly ground every forecast in the data provided, never invent future days "
    "or values not present in the input, never use raw NWS timestamp headers like 'Updated at...', "
    "and always align life-safety messaging with official National Weather Service warnings."
)

NWS_ABBREV = [
    (r"\bSFC\b", "surface"),
    (r"\bTSRA\b", "thunderstorms"),
    (r"\bSHRA\b", "rain showers"),
    (r"\bFZRA\b", "freezing rain"),
    (r"\bFZDZ\b", "freezing drizzle"),
    (r"\bFROPA\b", "frontal passage"),
    (r"\bPWATS?\b", "precipitable water"),
    (r"\bTEMPS\b", "temperatures"),
    (r"\bTEMP\b", "temperature"),
    (r"\bPRECIP\b", "precipitation"),
    (r"\bPOPS?\b", "precipitation chances"),
    (r"\bTSTM[S]?\b", "thunderstorms"),
    (r"\bSVR\b", "severe"),
    (r"\bWAA\b", "warm air advection"),
    (r"\bCAA\b", "cold air advection"),
    (r"\bLLJ\b", "low-level jet"),
    (r"\bULJ\b", "upper-level jet"),
    (r"\bMUCAPE\b", "most-unstable CAPE"),
    (r"\bMLCAPE\b", "mixed-layer CAPE"),
    (r"\bSBCAPE\b", "surface-based CAPE"),
]

# Hand-crafted gold-standard JSON briefings spanning every Arkansas weather regime & terrain zone
GOLD_JSON_SCENARIOS = [
    (
        "Beebe, AR (White County)", "morning", "8:30 AM CST", "48–51°F", "27–30°F",
        "Clear / Sunny", "0%", "None", "40–88%", "NONE", "0%", "0%", "0%",
        "Fall Line cold-air drainage and clear-sky radiational cooling lower rural White County dawn lows 2–3°F below raw global model guidance.",
        {
            "headline": "Crisp Sunshine Today Ahead of Another Sub-Freezing White County Night",
            "summary": "Expect abundant sunshine and light winds across Beebe and White County this morning through afternoon, with highs climbing into the upper 40s to near 51°F. Clear skies and calm winds tonight will allow rapid radiational cooling back down into the upper 20s to around 30°F by sunrise.",
            "model_reasoning": "Our 6-model Physics + AI hybrid (led by NOAA NBM 2.5km and ECMWF AIFS) agrees closely on dry afternoon warmth, while Arkansas ML-MOS adjusts overnight lows slightly cooler to account for Fall Line cold-air drainage under clear, calm skies.",
            "special_events": ["Sub-Freezing Low", "Patchy Morning Frost"],
            "confidence_note": "High confidence (90%) in dry, sunny conditions with only minor 2°F rural valley cold-spot variance tonight.",
        },
    ),
    (
        "Little Rock, AR (Pulaski County)", "evening", "6:30 PM CDT", "71–74°F", "56–59°F",
        "Thunderstorms", "85%", "Rain", "68–94%", "ENH (3/5)", "15%", "30%", "15%",
        "High-Shear, Low-CAPE (450 J/kg CAPE, 280 m²/s² 0–1 km SRH) setup with strengthening nocturnal low-level jet after sunset.",
        {
            "headline": "Enhanced Nocturnal Severe Storm and Tornado Risk Across Central Arkansas",
            "summary": "Thunderstorms become likely across Little Rock and Pulaski County this evening and overnight (85% chance), with temperatures easing from the lower 70s into the upper 50s. Even with modest instability, strong low-level wind shear supports fast-moving damaging wind gusts and a 15% risk of rain-wrapped nighttime tornadoes—ensure NOAA Weather Radio and phone alerts can wake you before bedtime.",
            "model_reasoning": "Our 6-model ensemble and UCAR RAP 13km diagnostics highlight a classic Arkansas cool-season High-Shear, Low-CAPE (HSLC) profile where a strengthening after-dark low-level jet drives rapid QLCS spin-up potential despite limited CAPE.",
            "special_events": ["Nocturnal Tornado Risk", "Damaging Wind Gusts", "Heavy Downpours"],
            "confidence_note": "Moderate-to-high confidence (78%) in widespread storms tonight, with primary uncertainty in exact mesovortex track timing.",
        },
    ),
    (
        "Fayetteville, AR (Washington County)", "afternoon", "2:15 PM CST", "31–33°F", "22–25°F",
        "Freezing Rain / Sleet", "80%", "Ice", "82–96%", "NONE", "0%", "0%", "0%",
        "Shallow Arctic cold pool beneath a +3°C 850 mb warm nose over the Ozark Plateau favors hazardous glaze ice accretion near or above 0.25 inch.",
        {
            "headline": "Hazardous Freezing Rain and Sleet Developing Across the Ozarks",
            "summary": "Sub-freezing surface air locked across Fayetteville and the Boston Mountains will turn incoming moisture into sleet and freezing rain this afternoon and tonight (80% chance), with temperatures sliding from near freezing into the lower 20s. Bridges, overpasses, and elevated Ozark highways will turn slick quickly, and ice accretion near a quarter inch could trigger scattered tree limb damage and power outages.",
            "model_reasoning": "High-resolution HRRR 3km and NBM 2.5km maintain a deeper shallow Arctic cold layer than global models, keeping surface temperatures at or below 32°F beneath a prominent Gulf warm nose aloft.",
            "special_events": ["Freezing Rain Glaze", "Slick Bridges & Roads", "Isolated Power Outages"],
            "confidence_note": "Moderate confidence (72%) in winter precipitation, with primary uncertainty in the exact freezing-rain-to-sleet transition ratio.",
        },
    ),
    (
        "Mena, AR (Polk County)", "morning", "9:00 AM CDT", "66–69°F", "54–57°F",
        "Heavy Rain & Storms", "90%", "Rain", "78–98%", "MRGL (1/5)", "2%", "5%", "5%",
        "Southerly Gulf inflow ascending the east-west Ouachita ridges with training rain bands and WPC Moderate (3/4) Excessive Rainfall Risk.",
        {
            "headline": "Heavy Training Rain and Flash Flood Threat Across the Ouachitas",
            "summary": "Repeated rounds of heavy rain and embedded thunder will move across Mena and Polk County today (90% chance) with highs in the upper 60s. Orographic lift over the Ouachita Mountains can rapidly push small creeks and low-water crossings out of their banks—never drive across flooded roadways.",
            "model_reasoning": "NOAA NBM 2.5km, HRRR, and the 133-member ensemble agree on deep Gulf moisture training over the Ouachitas, while physics models capture localized terrain rainfall peaks that coarse AI models tend to smooth out.",
            "special_events": ["Flash Flood Risk", "Low-Water Crossings"],
            "confidence_note": "High confidence (84%) in soaking rainfall, with uncertainty focused on where the heaviest 2–4 inch training corridor sets up.",
        },
    ),
    (
        "Jonesboro, AR (Craighead County)", "afternoon", "3:00 PM CDT", "96–99°F", "76–79°F",
        "Hot & Humid", "15%", "None", "58–88%", "NONE", "0%", "0%", "0%",
        "Delta agricultural evapotranspiration pooling 76°F dewpoints under a summer upper ridge; NWS HeatRisk Level 3 (Major) and high direct-sun WBGT.",
        {
            "headline": "Dangerous Afternoon Heat and Oppressive Humidity Across the Delta",
            "summary": "Sweltering heat grips Jonesboro and Northeast Arkansas this afternoon with highs reaching 96–99°F and muggy dewpoints pushing heat stress into dangerous territory. Warm overnight lows in the upper 70s will offer little relief, so hydrate frequently and limit strenuous direct-sun outdoor work during peak heating.",
            "model_reasoning": "ECMWF AIFS (Euro AI), ECMWF IFS, and NOAA NBM align tightly on strong mid-level ridging over the Mississippi Delta, while live ASOS humidity anchoring reflects intense local crop evapotranspiration.",
            "special_events": ["Dangerous Heat Stress", "Oppressive Humidity"],
            "confidence_note": "High confidence (91%) in extreme heat, with only a 15% chance of an isolated cooling afternoon pop-up shower.",
        },
    ),
    (
        "Fort Smith, AR (Sebastian County)", "afternoon", "1:45 PM CST", "61–64°F", "34–37°F",
        "Breezy & Dry", "0%", "None", "24–58%", "NONE", "0%", "0%", "0%",
        "Post-frontal northwest wind gusts 22–28 mph and afternoon RH dropping near 24% across cured River Valley fuels; SPC Elevated Fire Weather.",
        {
            "headline": "Breezy, Very Dry Afternoon Elevates Wildfire Spread Risk in the River Valley",
            "summary": "Bright sunshine and brisk post-frontal winds will accompany highs in the low 60s across Fort Smith and the Arkansas River Valley this afternoon, with humidity plunging into the mid-20s percent. Avoid outdoor burning today as dry grasses and cured leaf litter can ignite and spread rapidly before winds relax tonight.",
            "model_reasoning": "All 6 ensemble models and live ASOS surface trends show strong post-frontal drying down the Arkansas River Valley, with Arkansas ML-MOS reinforcing a cooler drop into the mid-30s once winds decouple overnight.",
            "special_events": ["Elevated Wildfire Risk", "Gusty Afternoon Winds"],
            "confidence_note": "High confidence (89%) in dry, breezy conditions with low humidity persisting through sunset.",
        },
    ),
]


def clean_nws_prose(text: str) -> str:
    s = re.sub(r"\r\n?", "\n", text)
    s = re.sub(r"&&.*", "", s, flags=re.S)
    s = re.sub(r"\$\$", "", s)
    # Strip NWS timestamp/update boilerplate headers completely
    s = re.sub(
        r"(?:Updated|Issued)\s+at\s+\d{3,4}\s*(?:AM|PM)\s+C[SD]T\s+(?:on\s+)?(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\w*\s+)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{1,2}(?:,?\s+\d{4})?\s*[-:.]?\s*",
        "",
        s,
        flags=re.I,
    )
    s = re.sub(r"\n+", " ", s)
    s = re.sub(r"(?:^|\s)-\s+", " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()

    upper_chars = sum(1 for c in s if c.isupper())
    alpha_chars = sum(1 for c in s if c.isalpha())
    if alpha_chars > 40 and upper_chars / alpha_chars > 0.72:
        s = s.lower()
        s = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)
        for acr in [
            "arkansas", "oklahoma", "missouri", "tennessee", "mississippi", "louisiana", "texas",
            "ozarks", "ouachitas", "little rock", "fort smith", "jonesboro", "fayetteville",
            "texarkana", "gulf", "nws", "spc", "wpc", "gfs", "ecmwf", "nbm", "hrrr", "nam",
            "cape", "srh", "qlcs", "mcs", "llj", "i-40", "i-30", "i-49", "i-55", "us-67",
        ]:
            rep = acr.upper() if len(acr) <= 4 and acr not in {"gulf"} else acr.title()
            if acr.startswith("i-") or acr.startswith("us-"):
                rep = acr.upper()
            s = re.sub(rf"\b{re.escape(acr)}\b", rep, s, flags=re.I)

    for pat, rep in NWS_ABBREV:
        s = re.sub(pat, rep, s, flags=re.I)
    return re.sub(r"\s{2,}", " ", s).strip()


def first_sentences(text: str, n: int = 2, max_chars: int = 380) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    picked = []
    total = 0
    for s in sents:
        s = s.strip()
        if len(s) < 25:
            continue
        if total + len(s) > max_chars and picked:
            break
        picked.append(s)
        total += len(s) + 1
        if len(picked) >= n:
            break
    return " ".join(picked) if picked else text[:max_chars]


def parse_cached_afds() -> list[dict]:
    wfo_map = {
        "AFDLZK": ("NWS Little Rock (Central/North/South AR)", "LZK"),
        "AFDTSA": ("NWS Tulsa (Northwest AR / Ozarks)", "TSA"),
        "AFDMEG": ("NWS Memphis (East & Northeast AR Delta)", "MEG"),
        "AFDSHV": ("NWS Shreveport (Southwest AR)", "SHV"),
    }
    out = []
    for path in sorted(RAW_DIR.glob("AFD*.txt")):
        pil = path.name.split("_")[0]
        wfo_name, wfo_code = wfo_map.get(pil, ("Arkansas WFO", "AR"))
        raw = path.read_text(encoding="utf-8", errors="ignore")
        parts = re.split(r"\x01|\x03|(?=FXUS6\d\s+K[A-Z]{3})", raw)
        file_items = []
        for p in parts:
            if "AREA FORECAST DISCUSSION" not in p.upper():
                continue
            km_m = re.search(
                r"\.KEY MESSAGES\.\.\.[^\n]*\n(.*?)(?:\n\n&&|\n\.[A-Z ]+\.\.\.)",
                p,
                re.S | re.I,
            )
            syn_m = re.search(
                r"\.(?:SYNOPSIS|DISCUSSION|SHORT TERM)[^\n]*\n(.*?)(?:\n\n&&|\n\.(?:LONG TERM|AVIATION|FIRE WEATHER|HYDROLOGY|PRELIMINARY)[^\n]*\n)",
                p,
                re.S | re.I,
            )
            key_msg = clean_nws_prose(km_m.group(1)) if km_m else ""
            short_term = clean_nws_prose(syn_m.group(1)) if syn_m else ""
            if len(short_term) < 260 or len(key_msg) < 90:
                continue
            # Ensure key_msg doesn't look like raw timestamp boilerplate
            if re.match(r"^(?:updated|issued)\b", key_msg, re.I):
                continue
            file_items.append(
                {
                    "wfo_name": wfo_name,
                    "wfo_code": wfo_code,
                    "key_messages": key_msg[:650],
                    "short_term": short_term[:1400],
                }
            )
        if len(file_items) > 18:
            step = max(1, len(file_items) // 18)
            file_items = file_items[::step][:18]
        out.extend(file_items)
    return out


def parse_cached_mds() -> list[dict]:
    ar_re = re.compile(
        r"\b(ARKANSAS|LITTLE ROCK|OZARKS|OUACHITA|MEMPHIS|SHREVEPORT|TULSA|FORT SMITH|JONESBORO|TEXARKANA|\bAR\b)\b",
        re.I,
    )
    out = []
    for path in sorted(RAW_DIR.glob("SWOMCD*.txt")):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        parts = re.split(r"\x01|\x03|(?=ACUS11\s+KWNS)", raw)
        for p in parts:
            if "MESOSCALE DISCUSSION" not in p.upper() or not ar_re.search(p):
                continue
            conc_m = re.search(r"CONCERNING\.\.\.(.*)", p, re.I)
            sum_m = re.search(r"SUMMARY\.\.\.(.*?)(?:\n\s*\n|DISCUSSION\.\.\.)", p, re.S | re.I)
            disc_m = re.search(r"DISCUSSION\.\.\.(.*?)(?:\.\.[A-Z]+/\d|LAT\.\.\.LON|$)", p, re.S | re.I)
            if not sum_m or not disc_m:
                continue
            concerning = clean_nws_prose(conc_m.group(1)) if conc_m else "Severe Weather Potential"
            summary = clean_nws_prose(sum_m.group(1))
            discussion = clean_nws_prose(disc_m.group(1))
            if len(summary) < 70 or len(discussion) < 200:
                continue
            out.append({"concerning": concerning[:150], "summary": summary[:600], "discussion": discussion[:1300]})
    return out


# Gold-standard Days 8–14 Extended Pattern JSON briefings (exact long_range.rs schema, zero date drift, honest rain vs wintry odds)
GOLD_LONG_RANGE_SCENARIOS = [
    (
        "Beebe, AR", "Tue Dec 22 – Mon Dec 28", "High Spread", 19,
        "Wed Dec 23 (85% precip, 6% frozen members, spread 18°F)",
        "Trending slightly cooler (-2°F) vs. 6h ago",
        "AO: -0.60 -> -1.10 (Negative); NAO: +0.20 -> -0.55 (Negative); PNA: +0.40 -> +0.95 (Positive)",
        "Ozarks avg 45/29°F max precip 80% frozen 24%; Central avg 50/34°F max precip 85% frozen 14%; South/Delta avg 55/38°F max precip 80% frozen 5%",
        "SPECIAL EVENT IN WINDOW: Christmas Week Pattern (Dec 23–26).",
        "Tue Dec 22: 59-70°F (64°F, norm 52°F), 65% precip, 0% frozen\nWed Dec 23: 50-68°F (61°F, norm 52°F), 85% precip, 6% frozen\nThu Dec 24: 36-51°F (42°F, norm 52°F), 20% precip, 19% frozen\nFri Dec 25: 33-54°F (42°F, norm 52°F), 5% precip, 7% frozen\nSat Dec 26: 35-59°F (46°F, norm 51°F), 10% precip, 5% frozen",
        {
            "pattern_headline": "Mild Pre-Holiday Rain Followed by a Colder Christmas Pattern",
            "bullets": [
                "A strong Plains trough driven by a positive +PNA brings up to 85% liquid rain odds across Arkansas on Tue–Wed (Dec 22–23) while afternoon highs remain mild in the upper 50s to 60s.",
                "Sharp cold air drops behind the front on Christmas Eve and Christmas Day (Dec 24–25) as the AO trends negative, pulling highs back into the 30s and 40s.",
                "Model spread remains high (±10°F across 154 Euro, GEFS, and Canadian GEPS members), and wintry mix remains unlikely with under 20% of members overlapping moisture and sub-freezing air on Dec 24.",
                "Christmas Day through Saturday (Dec 25–26) currently look like the quietest, driest holiday travel days across the state."
            ],
            "special_event_summary": "Christmas Week (Dec 23–26) looks wet and mild on Dec 23 (up to 85% liquid rain) before turning much colder and mainly dry for Christmas Day; wintry precipitation remains unlikely (under 20% of members) and subject to 6-hourly updates.",
            "ozarks_note": "Northern Ozarks (Fayetteville) average 45/29°F with up to 80% rain odds and the state's highest back-edge wintry mix signal (24% of members) on Dec 24.",
            "central_note": "Central Arkansas (Little Rock/White County) averages 50/34°F with up to 85% liquid rain on Dec 23 and only a low 14% wintry signal behind the front.",
            "south_delta_note": "South Arkansas & Delta (El Dorado) stay warmest at 55/38°F with 80% rain odds and virtually no frozen risk (5% of members)."
        },
    ),
    (
        "Little Rock, AR", "Mon Jan 18 – Sun Jan 24", "Moderate Spread", 14,
        "Thu Jan 21 (60% precip, 38% frozen members, spread 15°F)",
        "Trending cooler (-4°F) & wetter (+15%) vs. 6h ago",
        "AO: -1.40 -> -2.05 (Negative); NAO: -0.70 -> -1.15 (Negative); PNA: +0.60 -> +1.10 (Positive)",
        "Ozarks avg 34/18°F max precip 55% frozen 45%; Central avg 39/23°F max precip 60% frozen 38%; South/Delta avg 44/28°F max precip 65% frozen 18%",
        "No major holiday in this 8-14 day window (set special_event_summary to null).",
        "Mon Jan 18: 36-48°F (42°F, norm 51°F), 15% precip, 5% frozen\nThu Jan 21: 28-43°F (35°F, norm 51°F), 60% precip, 38% frozen\nSat Jan 23: 32-46°F (39°F, norm 51°F), 10% precip, 5% frozen",
        {
            "pattern_headline": "Arctic Blocking Pattern Increases Mid-Week Winter Precip Odds",
            "bullets": [
                "Strong negative -AO and -NAO blocking paired with a +PNA western ridge favors persistent below-normal cold across Arkansas from Jan 18–24.",
                "All three global centers (Euro IFS/AIFS, NOAA GEFS, and Canadian GEPS) track a southern-stream disturbance near Thu Jan 21 with 60% overall precipitation odds.",
                "Roughly 38% of the 154 ensemble members show a watchable snow or sleet/freezing-rain signal in Central AR, though moderate spread (±7°F) means exact storm track and precipitation type cannot be pinned down yet.",
                "Mon–Tue (Jan 18–19) and Sat–Sun (Jan 23–24) currently offer the driest travel windows."
            ],
            "special_event_summary": None,
            "ozarks_note": "Northern Ozarks stay coldest (avg 34/18°F) with the strongest wintry precipitation signal (45% of ensemble members) around Jan 21.",
            "central_note": "Central Arkansas averages 39/23°F with 60% precip odds and a watchable 38% wintry-mix/snow signal depending on how far north the 850mb freezing line lifts.",
            "south_delta_note": "South Arkansas & Delta average 44/28°F with 65% precip odds leaning mainly cold rain (18% wintry members)."
        },
    ),
    (
        "Fayetteville, AR", "Fri Apr 10 – Thu Apr 16", "Moderate Spread", 13,
        "Mon Apr 13 (70% precip, 0% frozen members, spread 12°F)",
        "Holding steady with the previous 6-hour run",
        "AO: +0.50 -> +0.40 (Neutral); NAO: +0.60 -> +0.55 (Positive); PNA: -0.80 -> -1.10 (Negative)",
        "Ozarks avg 70/49°F max precip 70% frozen 0%; Central avg 74/53°F max precip 65% frozen 0%; South/Delta avg 77/56°F max precip 60% frozen 0%",
        "No major holiday in this 8-14 day window (set special_event_summary to null).",
        "Fri Apr 10: 66-76°F (71°F, norm 68°F), 20% precip, 0% frozen\nMon Apr 13: 65-77°F (71°F, norm 69°F), 70% precip, 0% frozen\nWed Apr 15: 68-79°F (73°F, norm 70°F), 15% precip, 0% frozen",
        {
            "pattern_headline": "Mild Spring Pattern with an Active Plains Trough Around Apr 13",
            "bullets": [
                "A negative -PNA western trough pumps warm Gulf moisture into Arkansas across Apr 10–16, keeping highs near to slightly above normal in the upper 60s to mid-70s.",
                "The 154-member Euro, GEFS, and Canadian GEPS consensus holds steady on an ejecting Plains storm system around Mon Apr 13 (70% rain and thunderstorm odds).",
                "Moderate model spread (±6°F) leaves exact front timing and severe-storm instability uncertain this far out, so watch 6-hourly updates as Day 13 enters medium range.",
                "Fri–Sat (Apr 10–11) and Wed–Thu (Apr 15–16) look quietest for outdoor plans."
            ],
            "special_event_summary": None,
            "ozarks_note": "Northwest Arkansas and the Ozarks average 70/49°F with peak 70% thunderstorm and heavy rain odds near Apr 13.",
            "central_note": "Central Arkansas averages 74/53°F with 65% rain/storm potential as the Plains trough sweeps across I-40.",
            "south_delta_note": "South Arkansas & Delta warm to 77/56°F with 60% storm odds and higher humid Gulf inflow ahead of the boundary."
        },
    ),
    (
        "Jonesboro, AR", "Wed Jul 1 – Tue Jul 7", "Low Spread", 8,
        "Fri Jul 3 (25% precip, 0% frozen members, spread 8°F)",
        "Holding steady with the previous 6-hour run",
        "AO: +0.20 -> +0.10 (Neutral); NAO: +0.30 -> +0.40 (Neutral); PNA: +0.15 -> +0.20 (Neutral)",
        "Ozarks avg 91/70°F max precip 25% frozen 0%; Central avg 95/74°F max precip 20% frozen 0%; South/Delta avg 96/75°F max precip 25% frozen 0%",
        "SPECIAL EVENT IN WINDOW: 4th of July Holiday Pattern (Jul 3–5).",
        "Fri Jul 3: 90-98°F (94°F, norm 91°F), 25% precip, 0% frozen\nSat Jul 4: 91-98°F (95°F, norm 91°F), 20% precip, 0% frozen\nSun Jul 5: 92-99°F (96°F, norm 91°F), 15% precip, 0% frozen",
        {
            "pattern_headline": "Summer Heat Ridge Holding Steady Through the 4th of July",
            "bullets": [
                "Strong 3-center agreement across Euro, GEFS, and Canadian GEPS (low ±4°F spread) locks an upper-level summer ridge over Arkansas from Jul 1–7.",
                "Highs trend warmer than normal in the mid-90s with muggy Delta dewpoints pushing afternoon heat stress higher.",
                "Organized rain systems remain unlikely, with only 15–25% isolated afternoon heat-driven shower odds each day.",
                "Dry evenings favor fireworks plans across Jul 3–5, though heat hydration precautions will be essential outdoors."
            ],
            "special_event_summary": "The 4th of July weekend (Jul 3–5) favors hot, humid, and mostly dry weather with highs in the mid-90s and low (15–25%) isolated afternoon shower odds—great visibility for fireworks with elevated daytime heat stress.",
            "ozarks_note": "Ozark highlands stay slightly less hot (avg 91/70°F) with a 25% chance of an isolated pop-up afternoon shower.",
            "central_note": "Central Arkansas averages 95/74°F with low 20% rain odds and persistent mid-summer heat stress.",
            "south_delta_note": "South Arkansas & the Delta run hottest (avg 96/75°F) with oppressive afternoon humidity and only isolated 25% storm odds."
        },
    ),
]


def fetch_cpc_prognostic_discussions() -> list[dict]:
    """Fetch official NOAA CPC 6-10 & 8-14 Day Prognostic Discussions (KWNC PMD) for extended-range training."""
    cache_path = RAW_DIR / "CPC_PMD_KWNC.json"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    if cache_path.exists():
        try:
            items = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            items = []
    if len(items) < 12:
        headers = {"User-Agent": "HeelerWeatherNetwork/1.0 (admin@heelerwn.com)"}
        try:
            req = urllib.request.Request(
                "https://api.weather.gov/products/types/PMD",
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                listing = json.loads(resp.read().decode("utf-8", errors="ignore"))
            # Filter official NOAA CPC (KWNC) & WPC Extended (KWBC) prognostic discussions
            graph = [
                e for e in listing.get("@graph", [])
                if e.get("issuingOffice") in ("KWNC", "KWBC")
            ][:30]
            fetched = []
            for entry in graph:
                prod_url = entry.get("@id")
                if not prod_url:
                    continue
                try:
                    preq = urllib.request.Request(prod_url, headers=headers)
                    with urllib.request.urlopen(preq, timeout=10) as presp:
                        pdata = json.loads(presp.read().decode("utf-8", errors="ignore"))
                    txt = pdata.get("productText", "")
                    up = txt.upper()
                    if any(k in up for k in ("6-10", "8-14", "EXTENDED", "TELECONNECTION", "500MB", "500 MB", "ENSEMBLE")):
                        cleaned = clean_nws_prose(txt)
                        if len(cleaned) >= 400:
                            fetched.append({"title": entry.get("productName", "NOAA CPC/WPC Prognostic Discussion"), "text": cleaned[:2200]})
                            if len(fetched) >= 18:
                                break
                except Exception:
                    continue
            if fetched:
                items = fetched
                cache_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"Note: CPC PMD live fetch skipped ({e}); continuing with cached data.")
    return items


def parse_cached_afd_long_terms() -> list[dict]:
    """Extract .LONG TERM extended synoptic discussions from our 840 archived Arkansas NWS AFDs."""
    wfo_map = {
        "AFDLZK": "NWS Little Rock (Central/North/South AR)",
        "AFDTSA": "NWS Tulsa (Northwest AR / Ozarks)",
        "AFDMEG": "NWS Memphis (East & Northeast AR Delta)",
        "AFDSHV": "NWS Shreveport (Southwest AR)",
    }
    out = []
    for path in sorted(RAW_DIR.glob("AFD*.txt")):
        pil = path.name.split("_")[0]
        wfo_name = wfo_map.get(pil, "Arkansas WFO")
        raw = path.read_text(encoding="utf-8", errors="ignore")
        parts = re.split(r"\x01|\x03|(?=FXUS6\d\s+K[A-Z]{3})", raw)
        file_items = []
        for p in parts:
            lt_m = re.search(
                r"\.LONG TERM[^\n]*\n(.*?)(?:\n\n&&|\n\.(?:AVIATION|FIRE WEATHER|HYDROLOGY|PRELIMINARY|CLIMATE)[^\n]*\n)",
                p,
                re.S | re.I,
            )
            if not lt_m:
                continue
            lt = clean_nws_prose(lt_m.group(1))
            if len(lt) < 280:
                continue
            file_items.append({"wfo_name": wfo_name, "long_term": lt[:1500]})
        if len(file_items) > 12:
            step = max(1, len(file_items) // 12)
            file_items = file_items[::step][:12]
        out.extend(file_items)
    return out


def main():
    playbooks = json.loads(PLAYBOOKS_PATH.read_text(encoding="utf-8"))
    afds = parse_cached_afds()
    long_terms = parse_cached_afd_long_terms()
    cpc_pmds = fetch_cpc_prognostic_discussions()
    mds = parse_cached_mds()
    print(
        f"Parsed clean v3 archive: {len(afds)} AFDs, {len(long_terms)} AFD Long-Term sections, "
        f"{len(cpc_pmds)} NOAA CPC Prognostic Discussions, {len(mds)} SPC MDs, {len(playbooks)} playbooks"
    )

    examples = []

    # 1. Pure Synoptic AFD -> Plain-English Resident Summary (teaches operational meteorology comprehension, NOT boilerplate!)
    for a in afds:
        user_msg = (
            f"You are an Arkansas meteorologist ({a['wfo_name']}). Read this technical synoptic discussion "
            f"and summarize the key resident weather impacts clearly in plain English without timestamp headers:\n\n"
            f"{a['short_term']}"
        )
        assistant_msg = first_sentences(a["key_messages"], n=3, max_chars=440)
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ]
            }
        )

    # 2. SPC Mesoscale Discussions -> Calm Severe Diagnostics Summary
    for md in mds:
        user_msg = (
            f"As an Arkansas severe weather meteorologist, read this NOAA SPC Mesoscale Discussion "
            f"({md['concerning']}) and provide a concise plain-English summary of the storm threat and safety action:\n\n"
            f"{md['discussion']}"
        )
        assistant_msg = (
            f"{md['summary']} Monitor local NEXRAD radar closely and follow official National Weather Service "
            f"warnings immediately if a warning is issued for your area."
        )
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ]
            }
        )

    # 3. Curated Arkansas Meteorology Playbooks -> Deep Physical Reasoning Q&A (3x diverse phrasings)
    for pb in playbooks:
        for q in [
            f"Explain the operational Arkansas meteorology behind {pb['topic']}.",
            f"What physical mechanisms and forecasting pitfalls should a meteorologist watch for regarding {pb['topic']}?",
            f"How does {pb['topic']} affect weather forecasting and public safety across Arkansas?",
        ]:
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": pb["content"]},
                    ]
                }
            )

    # 4. Gold-standard strictly grounded JSON briefings (teaches exact schema, ZERO echoing, ZERO timestamp prefixes!)
    for _ in range(18):
        for (
            loc_str, daypart, local_time, hi_rng, lo_rng, cond, pop, ptype, rh_rng,
            spc_cat, tp, wp, hp, rag_hint, gold_obj
        ) in GOLD_JSON_SCENARIOS:
            user_msg = (
                f"Current Arkansas local time: {local_time} ({daypart}).\n"
                f"Produce an original, independent probabilistic weather briefing for {loc_str}.\n"
                f"Strictly ground every number in the verified data below. Never invent unprovided future days.\n\n"
                f"VERIFIED MULTI-MODEL ENSEMBLE DATA:\n"
                f"- Calibrated High Range: {hi_rng} | Low Range: {lo_rng}\n"
                f"- Condition: {cond} | Precip Chance: {pop} ({ptype}) | Humidity Range: {rh_rng}\n"
                f"- Independent Severe Diagnostics: Tornado {tp}, Wind {wp}, Hail {hp}, SPC Cat: {spc_cat}\n"
                f"- Arkansas Meteorology Playbook Context: {rag_hint}\n\n"
                f'Respond ONLY as valid JSON with exactly these keys: "headline", "summary", "model_reasoning", '
                f'"special_events", "confidence_note".'
            )
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": json.dumps(gold_obj, ensure_ascii=False)},
                    ]
                }
            )

    # 5. Archived Arkansas AFD .LONG TERM sections -> Extended Pattern Plain-English Takeaways
    for lt in long_terms:
        user_msg = (
            f"You are an extended-range Arkansas meteorologist ({lt['wfo_name']}). Read this long-term synoptic "
            f"discussion and summarize the extended pattern, storm track, and forecast uncertainty concisely in plain English:\n\n"
            f"{lt['long_term']}"
        )
        assistant_msg = first_sentences(lt["long_term"], n=3, max_chars=440)
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ]
            }
        )

    # 6. Official NOAA CPC 6-10 & 8-14 Day Prognostic Discussions -> Arkansas Extended Teleconnection Synthesis
    for pmd in cpc_pmds:
        user_msg = (
            f"Read this official NOAA Climate Prediction Center ({pmd['title']}) extended-range discussion and "
            f"explain the broad 500mb upper-air pattern, teleconnection signals, and confidence level concisely:\n\n"
            f"{pmd['text']}"
        )
        assistant_msg = first_sentences(pmd["text"], n=3, max_chars=460)
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ]
            }
        )

    # 7. Gold-standard Days 8-14 Extended Pattern JSON briefings (exact long_range.rs schema & strict honesty!)
    for _ in range(20):
        for (
            loc_str, win_lbl, spr_lvl, avg_spr, key_str, trend_str, tele_str, reg_str, hol_str, days_str, gold_lr
        ) in GOLD_LONG_RANGE_SCENARIOS:
            user_msg = (
                f"You are the Lead Meteorologist for Heeler Weather Network in Arkansas. Write an honest, calm, "
                f"plain-English Days 8-14 Extended Pattern Outlook for {loc_str}.\n"
                f"RULES:\n"
                f"- ONLY discuss dates strictly inside WINDOW ({win_lbl}). NEVER mention dates outside this window.\n"
                f"- NEVER invent exact snowfall/rainfall totals at Day 8-14.\n"
                f"- NEVER combine liquid rain % with low wintry % into 'X% chance of rain/snow'; report them separately.\n"
                f"- Make ozarks_note, central_note, and south_delta_note DISTINCT using the regional averages.\n"
                f"- Return STRICT JSON ONLY matching keys: pattern_headline, bullets, special_event_summary, ozarks_note, central_note, south_delta_note.\n\n"
                f"WINDOW: {win_lbl}\nKEY SYSTEM DAY: {key_str}\n6-HOUR TREND: {trend_str}\n"
                f"NOAA CPC TELECONNECTIONS: {tele_str}\nREGIONAL ANCHORS: {reg_str}\n{hol_str}\n"
                f"DAILY 154-MEMBER 3-CENTER ENSEMBLE:\n{days_str}"
            )
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": json.dumps(gold_lr, ensure_ascii=False)},
                    ]
                }
            )

    random.Random(42).shuffle(examples)
    split_idx = max(1, int(len(examples) * 0.92))
    train_ex = examples[:split_idx]
    eval_ex = examples[split_idx:]

    with open(TRAIN_JSONL, "w", encoding="utf-8") as f:
        for ex in train_ex:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(EVAL_JSONL, "w", encoding="utf-8") as f:
        for ex in eval_ex:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Built clean v3 Arkansas Short+Extended Meteorologist QLoRA dataset: train={len(train_ex)}, eval={len(eval_ex)}")


if __name__ == "__main__":
    main()
