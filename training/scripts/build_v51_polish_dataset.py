#!/usr/bin/env python3
"""
Heeler Weather Network — Targeted v5.1 Replay + Hard-Case Polish Dataset Builder.

Builds a compact, balanced polish dataset (~760 train / ~90 eval) designed to resume our
existing `heeler-met-14b-v5-lora` and `heeler-met-surge-7b-v3-lora` adapters with ZERO
catastrophic forgetting while closing every remaining gap from Option 1 eval:
  1. Exact live prompt alignment on `home_json` (English-only + plain-English rule),
     `precip` (dedicated precipitation-only system prompt, zero SPC severe bleed, exact 0.05"/0.00" quoting),
     and `space_weather` (English-only, G2 power grid, G3 aurora/Northern Lights + horizon, G4).
  2. 32 directional Arkansas Interstate & US-Highway geography Q&A scenarios locking exact
     routes (I-30 SW->Central, I-40 W->E Fort Smith->Little Rock->West Memphis, I-49 NW/SW AR,
     I-55 NE AR West Memphis->Blytheville, I-530 Little Rock->Pine Bluff, US-67/167, US-65,
     US-412, US-71, US-63 — NEVER I-35!).
  3. Hard-case reinforcement on `home_json` cold-freeze vs passed-freeze (never write "below freezing"
     on mild nights), `long_range_json` exact 0/1/2 holiday slot counts, `severe_d13` 2% marginal
     tornado & SPC-only CIG1 vs Heeler Sig NONE plain English, and `facebook` Days 4–8 plain English.
  4. Stratified replay across all 12 v5 task families so zero previously mastered skills regress.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from build_qlora_dataset import (
    AR_CITIES,
    DATA_DIR,
    DAYPARTS,
    DATES_BY_SEASON,
    DEFAULT_SYSTEM_PROMPT,
    PLAYBOOKS_PATH,
    PUBLIC_SHORT_SYS_TMPL,
    audit_v5_hygiene,
    build_facebook_examples,
    build_home_json_examples,
    build_long_range_examples,
    build_precip_examples,
    build_seasonal_examples,
    build_severe_day13_examples,
    build_severe_ext_examples,
    build_space_weather_examples,
    cape_to_plain,
    kt_to_mph,
    make_row,
    parse_clean_afds,
    parse_clean_mds,
    verify_token_lengths,
)

TRAIN_OUT = DATA_DIR / "arkansas_met_polish_train_v51.jsonl"
EVAL_OUT = DATA_DIR / "arkansas_met_polish_eval_v51.jsonl"

PRECIP_SYS_TMPL = (
    "You are a meteorologist for Heeler Weather Network covering Arkansas and a 50-mile buffer. "
    "Current Arkansas local time is {lt} ({dp}). "
    "STRICT GROUNDING RULES: Summarize ONLY the verified precipitation, rain, snow, freezing rain, sleet, and flash-flood numbers provided by the user. "
    "NEVER invent storms, cold fronts, severe thunderstorm outlooks, or SPC risk categories not present in the facts. "
    "NEVER begin your response with a date/timestamp prefix (do NOT write '{lt}:'). "
    "Write strictly in English (never output non-English characters) and translate technical shorthand into plain Arkansas English (NEVER output raw acronyms like MRGL/SLGT/ENH/MDT, CIG1, UH >75, J/kg, SRH, dBZ, or kt). "
    "If most-likely precipitation is 0.00\" statewide, state clearly that dry conditions dominate with negligible rain, snow, or flood concerns. "
    "If liquid rain, snow, sleet, freezing rain, or heavy flash-flood totals are listed, highlight the exact most-likely and worst-case inches and affected Arkansas cities clearly. "
    "Respond in 2-3 complete, concise, plain-English sentences ending cleanly with punctuation."
)

QA_GEO_SYS = (
    "You are the lead meteorologist for Heeler Weather Network covering Arkansas and a 50-mile border buffer. "
    "Respond clearly and accurately in 2-4 concise plain-English sentences grounded in validated meteorology and real Arkansas geography."
)

AR_CORRIDOR_QA: list[tuple[str, str]] = [
    (
        "Storms are moving northeast from Texarkana through Hope and Arkadelphia into Benton and Little Rock. Which Interstate corridor lies directly in the path?",
        "That southwest-to-central Arkansas track follows Interstate 30 (I-30) directly from Texarkana through Hope, Arkadelphia, Malvern, and Benton into Little Rock. Residents and drivers along I-30 should monitor live Arkansas radar and heed official National Weather Service warnings immediately.",
    ),
    (
        "A squall line is racing east from Fort Smith through Russellville and Conway into Little Rock, then continuing across Brinkley and Forrest City to West Memphis. Which Arkansas highway corridor is impacted?",
        "That west-to-east storm line moves straight down Interstate 40 (I-40) across the Arkansas River Valley from Fort Smith through Russellville, Conway, and Little Rock, then across the East Arkansas Delta through Brinkley and Forrest City to West Memphis.",
    ),
    (
        "Severe thunderstorms are tracking southwest to northeast from Texarkana through Little Rock and continuing toward Brinkley and West Memphis. Which major Arkansas Interstates are affected?",
        "Storms along that diagonal path follow I-30 northeast from Texarkana through Hope, Arkadelphia, and Benton into Little Rock, and then continue east along I-40 from Little Rock through Brinkley and Forrest City toward West Memphis. Travelers on both I-30 and I-40 should watch official NWS warnings closely.",
    ),
    (
        "Heavy snow and sleet are developing across Fayetteville, Springdale, Rogers, and Bentonville down toward Fort Smith. Which Arkansas Interstate and US highway corridors will turn slick first?",
        "Wintry travel impacts in Northwest Arkansas center directly along I-49 from Fort Smith northward through Fayetteville, Springdale, Rogers, and Bentonville, along with US-412 running east-west from Siloam Springs through Springdale toward Harrison.",
    ),
    (
        "A line of severe storms is moving northward along the Mississippi River Delta from West Memphis through Marion and Osceola to Blytheville. Which Interstate runs through that corridor?",
        "That northeast Arkansas Delta corridor follows I-55 directly from West Memphis northward through Marion and Osceola to Blytheville near the Missouri Bootheel border. Motorists along I-55 and nearby US-63 toward Jonesboro should stay alert for damaging wind gusts and official NWS warnings.",
    ),
    (
        "Thunderstorms are moving southeast from Little Rock to Pine Bluff and continuing toward Monticello and Lake Village. Which Arkansas highways are in the storm path?",
        "Storms moving southeast out of Little Rock follow I-530 straight to Pine Bluff, then continue southward along US-65 toward Dumas and Lake Village (with US-425 and US-278 serving Monticello). Drivers across Central and Southeast Arkansas should watch for heavy downpours and gusty winds.",
    ),
    (
        "Supercells are tracking northeast out of Little Rock through Jacksonville, Cabot, Beebe, Searcy, and Newport toward Walnut Ridge. Which major Arkansas highway corridor is this?",
        "That classic Fall Line severe-weather corridor follows US-67/167 (Future I-57) northeast from Little Rock through Jacksonville, Cabot, Beebe, Searcy, and Newport toward Walnut Ridge and Pocahontas. Residents along US-67/167 should have NOAA Weather Radio and NWS alerts ready.",
    ),
    (
        "Winter ice is spreading across north-central Arkansas from Harrison through Clinton and Conway down into Little Rock. Which major north-south US highway links those communities?",
        "US-65 is the primary north-south corridor connecting Harrison and the Ozarks southward through Clinton and Conway into Little Rock, continuing south via I-530 and US-65 toward Pine Bluff and Lake Village. Bridges and hills along US-65 freeze rapidly during Arkansas winter storms.",
    ),
    (
        "A fast-moving line of storms is pushing east across far northern Arkansas from Siloam Springs and Springdale through Harrison and Mountain Home to Paragould. Which east-west US highway tracks that route?",
        "That northern Arkansas Ozark-to-Crowley's Ridge route follows US-412 eastward from Siloam Springs and Springdale across Harrison and Mountain Home to Paragould. Drivers along US-412 should watch for sudden wind gusts and reduced visibility on winding mountain stretches.",
    ),
    (
        "Heavy rain and flash flooding are targeting western Arkansas from Fort Smith south through Mena and De Queen to Texarkana. Which highway corridor runs through the Ouachita Mountains there?",
        "US-71 runs north-south along Arkansas's western border from Fort Smith through the Ouachita Mountains at Mena and De Queen down to Texarkana (where I-49 and I-30 also converge). Low-water crossings and steep Ouachita creeks near US-71 flood rapidly during heavy rain.",
    ),
    (
        "Storms are moving southeast from Jonesboro through Trumann and Marked Tree toward West Memphis. Which highway corridor links Jonesboro to West Memphis?",
        "I-555 (formerly US-63) connects Jonesboro directly southeast through Trumann and Marked Tree to I-55 just northwest of West Memphis. Drivers along I-555 and I-55 across Northeast Arkansas should monitor live radar and official NWS warnings.",
    ),
    (
        "A severe thunderstorm complex is moving east across southern Arkansas from Texarkana through Magnolia and El Dorado toward Crossett and Lake Village. Which major US highway spans southern Arkansas?",
        "US-82 runs east-west across southern Arkansas from Texarkana through Stamps, Magnolia, El Dorado, Crossett, and Lake Village to the Mississippi River. Residents along US-82 in South Arkansas should prepare for damaging straight-line winds and heavy downpours.",
    ),
    (
        "Which Arkansas highway links Little Rock west-southwest to Hot Springs and De Queen?",
        "US-70 connects Little Rock and Benton west-southwest through Hot Springs, Glenwood, and De Queen (with I-30 paralleling between Little Rock and Benton/Malvern). Travelers heading into the Ouachitas along US-70 and I-30 should watch for sudden fog, slick hills, or severe storms.",
    ),
    (
        "Does Interstate 35 (I-35) pass through Little Rock or anywhere in Arkansas?",
        "No—Interstate 35 (I-35) does NOT pass through Arkansas; it runs north-south through Texas, Oklahoma, and Kansas well west of the state. Central Arkansas's primary Interstates are I-40 (east-west through Fort Smith, Conway, Little Rock, and West Memphis), I-30 (southwest from Little Rock to Texarkana), I-530 (Little Rock to Pine Bluff), and I-430/I-630 in the Little Rock metro.",
    ),
    (
        "A line of severe storms is tracking from Hot Springs and Benton across Little Rock and Cabot toward Searcy and Jonesboro. Which routes should Arkansas commuters watch?",
        "That southwest-to-northeast path impacts US-70 and I-30 from Hot Springs and Benton into Little Rock, then tracks straight up US-67/167 through Jacksonville, Cabot, Beebe, and Searcy before approaching Jonesboro via US-49 and I-555.",
    ),
    (
        "Explain the exact directions of Arkansas's five primary Interstates: I-30, I-40, I-49, I-55, and I-530.",
        "I-40 crosses Arkansas west-to-east (Fort Smith, Russellville, Conway, Little Rock, Brinkley, West Memphis); I-30 runs southwest-to-northeast from Texarkana through Hope, Arkadelphia, and Benton to Little Rock; I-49 runs north-south in western Arkansas (Texarkana and Fort Smith through Fayetteville and Bentonville); I-55 runs north-south in Northeast Arkansas (West Memphis to Blytheville); and I-530 runs southeast from Little Rock to Pine Bluff.",
    ),
    (
        "Storms are moving east-northeast from Mena and Russellville across Conway and Little Rock toward Forrest City. Which major corridors are in the storm's path?",
        "As storms leave the Ouachitas near Mena (US-71/US-270) and cross Russellville, Conway, and Little Rock toward Forrest City, they track directly down I-40 across Central and East Arkansas, crossing US-65 at Conway and I-30/US-67 at Little Rock.",
    ),
    (
        "A freezing rain corridor sets up from Fort Smith and Fayetteville across Russellville and Conway to Beebe and Searcy. Which major Arkansas highways face icing?",
        "Icing along that corridor directly affects I-49 between Fort Smith and Fayetteville, I-40 from Fort Smith through Russellville and Conway toward Little Rock, and US-67/167 northeast through Cabot, Beebe, and Searcy. Bridges and overpasses along I-40, I-49, and US-67 glaze over quickly when surface temperatures sit below 32°F.",
    ),
    (
        "Severe storms are approaching Southwest Arkansas from Shreveport and Texarkana heading toward Arkadelphia, Hot Springs, and Little Rock. Which corridors are affected?",
        "Storms moving north-northeast out of Shreveport and Texarkana track along I-49 and US-71 into Texarkana, then follow I-30 northeast through Hope, Arkadelphia, and Benton into Little Rock (with US-70 branching into Hot Springs).",
    ),
    (
        "Flash flooding is developing between Pine Bluff, Stuttgart, and West Memphis across the Arkansas Delta. Which major corridors lie across East and Southeast Arkansas?",
        "US-79 links Pine Bluff northeast through Stuttgart and Marianna toward West Memphis, while I-40 runs east-west from Little Rock through Brinkley and Forrest City to West Memphis and I-530 connects Little Rock to Pine Bluff.",
    ),
    (
        "What is the main Interstate running right through downtown Little Rock connecting I-430 on the west side to I-30 downtown?",
        "I-630 runs east-west through the heart of Little Rock, linking I-430 on the west side straight to I-30 downtown, while I-40 crosses North Little Rock just across the Arkansas River.",
    ),
    (
        "A winter storm tracks across the Ozarks from Bentonville and Harrison to Mountain Home and Batesville. Which major routes are affected?",
        "Travel across the northern Ozarks centers on I-49 in Bentonville, US-412 east through Harrison and Mountain Home, US-65 north-south through Harrison, and US-167/AR-69 serving Batesville and the Ozark Foothills.",
    ),
    (
        "Thunderstorms are moving along the Arkansas River Valley from Fort Smith and Clarksville through Russellville and Morrilton to Conway and North Little Rock. Which Interstate follows the Arkansas River Valley?",
        "I-40 follows the entire Arkansas River Valley from Fort Smith through Ozark, Clarksville, Russellville, Morrilton, and Conway directly into North Little Rock and Little Rock.",
    ),
    (
        "Severe storms are crossing from Camden and El Dorado northeast toward Pine Bluff and Stuttgart. Which Arkansas highways connect South-Central to Southeast Arkansas?",
        "US-79 runs northeast from Camden toward Pine Bluff and Stuttgart, US-167 runs north-south linking El Dorado through Fordyce and Sheridan toward Little Rock, and US-82 crosses El Dorado east-west across southern Arkansas.",
    ),
    (
        "A fast-moving bowing line of storms pushes from Texarkana through Hope, Benton, and Little Rock, then east across Lonoke and Brinkley to West Memphis. Name the primary Interstates impacted.",
        "That fast-moving line sweeps directly along I-30 from Texarkana through Hope and Benton into Little Rock, then tracks straight east down I-40 through North Little Rock, Lonoke, Brinkley, and Forrest City to West Memphis.",
    ),
    (
        "Heavy rain is falling along the corridor from Little Rock through Conway and Greenbrier to Clinton and Harrison. Which highway connects these towns?",
        "I-40 connects Little Rock northwest to Conway, and US-65 continues straight north from Conway through Greenbrier and Clinton into Harrison and the Missouri border.",
    ),
    (
        "Severe storms are tracking from West Memphis and Forrest City west-southwest? No—moving northeast from Pine Bluff through Stuttgart and Forrest City to West Memphis and Blytheville. Which routes should drivers watch?",
        "That Southeast-to-Northeast Arkansas Delta track crosses I-530 at Pine Bluff, US-79 through Stuttgart, I-40 from Forrest City to West Memphis, and I-55 north from West Memphis to Blytheville.",
    ),
    (
        "A tornado-warned supercell moves northeast from Benton and Bryant across Little Rock into Jacksonville, Cabot, and Beebe. Which routes are directly in its path?",
        "That supercell moves straight up I-30 from Benton and Bryant through Little Rock, then follows US-67/167 northeast through Jacksonville, Cabot, and Beebe. Anyone along I-30 or US-67/167 in the warning polygon should take immediate lowest-floor interior shelter.",
    ),
    (
        "Which major Arkansas highways serve Jonesboro, Paragould, and Blytheville in Northeast Arkansas?",
        "Northeast Arkansas is served by I-555 (US-63) connecting Jonesboro to I-55 near West Memphis, US-49 linking Jonesboro northeast to Paragould, US-412 running east-west through Paragould, and I-55 running north-south through Blytheville along the Mississippi River Delta.",
    ),
    (
        "How do storms moving from Fort Smith to Little Rock and then to Texarkana align with Arkansas's Interstate grid?",
        "Between Fort Smith and Little Rock, the corridor is I-40 running east-southeast through Russellville and Conway; southwest from Little Rock to Texarkana, the corridor is I-30 passing through Benton, Arkadelphia, and Hope.",
    ),
    (
        "A line of severe storms crosses the Oklahoma-Arkansas line near Fort Smith and Fayetteville and pushes east across I-40 and US-412. What cities lie ahead along those routes?",
        "Along I-40 east of Fort Smith sit Clarksville, Russellville, Morrilton, Conway, Little Rock, Brinkley, Forrest City, and West Memphis; along US-412 east of Fayetteville and Springdale sit Huntsville, Harrison, Mountain Home, and Paragould.",
    ),
    (
        "When writing an Arkansas severe weather briefing for Little Rock, Texarkana, Fort Smith, Fayetteville, and West Memphis, which Interstate numbers are valid in Arkansas and which should never be used?",
        "Valid Arkansas Interstates include I-40 (Fort Smith–Conway–Little Rock–West Memphis), I-30 (Texarkana–Little Rock), I-49 (Texarkana and Fort Smith–Fayetteville–Bentonville), I-55 (West Memphis–Blytheville), I-530 (Little Rock–Pine Bluff), I-555 (Jonesboro–West Memphis), and metro loops I-430/I-630/I-440. Never mention I-35, which runs through Oklahoma and Texas and does NOT pass through Arkansas.",
    ),
]


def upgrade_home_prompt(sys_p: str) -> str:
    if "PLAIN-ENGLISH RULE" in sys_p:
        return sys_p
    return sys_p.replace(
        "Respond ONLY as valid JSON with exactly these keys:",
        "- Write strictly in English (never output non-English characters).\n"
        "- PLAIN-ENGLISH RULE: Always translate shorthand into plain Arkansas English — write 'Marginal Risk', 'Slight Risk', 'Enhanced Risk', 'Moderate Risk', 'High Risk', 'stronger-storm zone', and wind speeds in mph (NEVER output raw acronyms like MRGL/SLGT/ENH/MDT, 'Hatched', 'CIG1', 'UH >75', 'J/kg', 'SRH', 'dBZ', or 'kt').\n"
        "Respond ONLY as valid JSON with exactly these keys:",
    )


def upgrade_space_prompt(sys_p: str) -> str:
    if "Write strictly in English" in sys_p:
        return sys_p
    return sys_p.replace(
        "Strict rules: Use ONLY the verified NOAA SWPC facts provided.",
        "Strict rules: Use ONLY the verified NOAA SWPC facts provided. Write strictly in English (never output non-English characters).",
    )


def build_hard_polish_rows(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. All 32 directional Arkansas corridor geography Q&As (high priority — 2 slightly different prompt styles!)
    for idx, (q, a) in enumerate(AR_CORRIDOR_QA):
        rows.append(make_row(f"geo_corridor_{idx}", "met_qa", QA_GEO_SYS, q, a))

    # 2. Hard precip_sys examples (explicitly quoting 0.00" AND near-dry 0.05" / 0.15", zero SPC severe bleed!)
    precip_hard_cases = [
        ("1d (all)", 'Max Most-Likely=0.00", Max Worst-Case=0.02". Sample cities: Little Rock, AR: likely 0.00", worst-case 0.01", type None | Fayetteville, AR: likely 0.00", worst-case 0.02", type None',
         'Dry conditions dominate across Arkansas over the next 1d, with most-likely precipitation at 0.00" statewide across Little Rock and Fayetteville. Even the worst-case ceiling sits at 0.02" or less, meaning negligible rain, snow, or flood concerns.'),
        ("7d (all)", 'Max Most-Likely=0.05", Max Worst-Case=0.15". Sample cities: Little Rock, AR: likely 0.05", worst-case 0.15", type None | Texarkana, AR: likely 0.00", worst-case 0.10", type None',
         'Mostly dry weather holds across Arkansas over the next 7d, with most-likely precipitation peaking at just 0.05" near Little Rock and 0.00" in Texarkana. Even upper-end worst-case totals stay minimal at 0.10" to 0.15", signaling no flood or wintry travel concerns.'),
        ("7d (all)", 'Max Most-Likely=0.04", Max Worst-Case=0.12". Sample cities: Jonesboro, AR: likely 0.04", worst-case 0.12", type None | Fort Smith, AR: likely 0.00", worst-case 0.08", type None',
         'Dry conditions largely prevail across Arkansas over the next 7d, with most-likely totals no higher than 0.04" near Jonesboro and 0.00" in Fort Smith. Worst-case ceilings remain very light at 0.08" to 0.12", leaving no flood or winter hazards.'),
        ("3d (all)", 'Max Most-Likely=0.65", Max Worst-Case=1.20". Sample cities: Little Rock, AR: likely 0.65", worst-case 1.20", type Rain | Jonesboro, AR: likely 0.50", worst-case 0.95", type Rain',
         'A steady round of plain liquid rain spreads across Arkansas over the next 3d, with most-likely rainfall reaching 0.65" around Little Rock and 0.50" in Jonesboro. Localized heavier pockets could hit a worst-case ceiling of 0.95" to 1.20", bringing wet roads without widespread flooding.'),
        ("3d (all)", 'Max Most-Likely=0.45", Max Worst-Case=0.90". Sample cities: Conway, AR: likely 0.45", worst-case 0.90", type Rain | Hot Springs, AR: likely 0.40", worst-case 0.85", type Rain',
         'Beneficial liquid rain moves across Central Arkansas over the next 3d, with most-likely totals near 0.45" in Conway and 0.40" in Hot Springs. Upper-tail worst-case rainfall caps near 0.85" to 0.90", producing wet commutes with minimal flash-flood risk.'),
        ("1d (ice)", 'Max Most-Likely=0.22", Max Worst-Case=0.40". Sample cities: Beebe, AR: likely 0.22", worst-case 0.40", type Freezing Rain | Searcy, AR: likely 0.20", worst-case 0.38", type Freezing Rain',
         'Hazardous freezing rain threatens Central Arkansas over the next 1d, with most-likely ice accumulation near 0.22" in Beebe and 0.20" in Searcy and worst-case glazing up to 0.40". Even a quarter-inch of glaze makes bridges and roads impassable and can snap tree limbs and power lines.'),
        ("3d (snow)", 'Max Most-Likely=3.00", Max Worst-Case=5.50". Sample cities: Harrison, AR: likely 3.0", worst-case 5.5", type Snow | Fayetteville, AR: likely 2.8", worst-case 5.2", type Snow. Native 3km NOAA REFS: >1" snow=80%, >3" snow=45%.',
         'Accumulating snowfall targets northern Arkansas and the Ozarks over the next 3d, with most-likely totals near 3.0" in Harrison and 2.8" in Fayetteville and worst-case banding up to 5.5". Storm-scale guidance signals an 80% chance of over 1 inch across northern counties, creating slick mountain highways.'),
        ("1d (all)", 'Max Most-Likely=2.90", Max Worst-Case=5.10". Sample cities: Mena, AR: likely 2.90", worst-case 5.10", type Rain | Hot Springs, AR: likely 2.50", worst-case 4.50", type Rain. Native 3km NOAA REFS: 24h AR peak LPMM QPF=4.10" near Mena, Flash Flood Guidance exceedance (FFRI)=60%.',
         'Heavy soaking rain raises flash-flood concerns over the next 1d across western Arkansas, with most-likely totals reaching 2.90" around Mena and 2.50" in Hot Springs and worst-case pockets up to 5.10". Storm-scale guidance highlights a 60% flash-flood risk and localized 4.10" downpours near Mena—never drive across flooded roadways.'),
    ]
    for k in range(32):
        tfpt, facts, ans = precip_hard_cases[k % len(precip_hard_cases)]
        date_long, _, tz_abbr, _, _ = rng.choice(DATES_BY_SEASON["winter" if k % 2 == 0 else "spring"])
        dp_desc, _, clock = DAYPARTS[k % len(DAYPARTS)]
        lt = f"{date_long} at {clock} {tz_abbr}"
        sys_p = PRECIP_SYS_TMPL.format(lt=lt, dp=dp_desc)
        rows.append(make_row(f"pcp_hard_{k}", "precip", sys_p, f"Summarize the {tfpt} precipitation outlook strictly from these verified model numbers:\n{facts}", ans))

    # 3. Hard space_weather rows (100% English, G2 explicitly mentioning Arkansas power grids, G3 aurora + Northern Lights + horizon!)
    sp_sys = (
        "You are a friendly meteorologist for Heeler Weather Network covering Arkansas. "
        "Write 2 to 3 concise, everyday plain-English sentences explaining today's space weather for Arkansas residents: "
        "whether Northern Lights might be visible in Arkansas (remember Arkansas at ~35N usually needs Kp 7+ / G3-G5), "
        "and what it means for GPS/farm equipment, radio, and the power grid. "
        "Strict rules: Use ONLY the verified NOAA SWPC facts provided. Write strictly in English (never output non-English characters). If current G/R/S are all 0 (Quiet), clearly state that GPS, radio, and Arkansas power grids have zero impacts right now. Never use bullet lists or repeat raw key=value labels."
    )
    for k in range(25):
        mode = ["g0", "g0_g1", "g2", "g3", "g4"][k % 5]
        if mode == "g0":
            kp = round(rng.uniform(1.0, 2.5), 1)
            facts = f"Live NOAA SWPC readings: G0 (Quiet, past 24h max G0, 3-day peak G0), R0 (None, GOES X-ray class B6.0), S0 (None). Current Kp {kp:.1f} (Quiet), 3-day peak Kp {kp+0.8:.1f}. Solar wind 350 km/s, magnetic field Bz +2.1 nT (Northward). Arkansas aurora outlook level: None. Summarize what this means for Arkansas residents in 2-3 friendly sentences."
            ans = f"Space weather is completely quiet right now (G0/R0/S0, Kp {kp:.1f}), so there is no chance of seeing the aurora or Northern Lights in Arkansas over the next three days. Phone GPS, precision farm guidance, HF radio, and Arkansas power grids have zero space-weather impacts right now."
        elif mode == "g0_g1":
            kp = round(rng.uniform(1.5, 2.9), 1)
            facts = f"Live NOAA SWPC readings: G0 (Quiet, past 24h max G0, 3-day peak G1), R0 (None, GOES X-ray class C2.4), S0 (None). Current Kp {kp:.1f} (Quiet), 3-day peak Kp 5.0. Solar wind 410 km/s, magnetic field Bz -0.6 nT (Neutral). Arkansas aurora outlook level: Unlikely. Summarize what this means for Arkansas residents in 2-3 friendly sentences."
            ans = f"Space weather is calm right now (G0/R0/S0, Kp {kp:.1f}), meaning GPS, farm equipment, radio, and Arkansas power grids have zero impacts right now. A minor G1 storm is possible far north over the next three days (peak Kp 5.0), but Northern Lights remain unlikely to reach Arkansas."
        elif mode == "g2":
            kp = round(rng.uniform(5.3, 6.0), 1)
            facts = f"Live NOAA SWPC readings: G2 (Moderate, past 24h max G2, 3-day peak G2), R0 (None, GOES X-ray class M1.1), S0 (None). Current Kp {kp:.1f} (Storm), 3-day peak Kp 6.0. Solar wind 555 km/s, magnetic field Bz -6.0 nT (Southward). Arkansas aurora outlook level: Very Low. Summarize what this means for Arkansas residents in 2-3 friendly sentences."
            ans = f"A Moderate G2 geomagnetic storm is active (Kp {kp:.1f}, southward Bz -6.0 nT), keeping the aurora concentrated far north with very low odds of reaching Arkansas unless activity climbs to Kp 7+. Everyday cell service and Arkansas power grids remain completely normal, with only minor precision-GPS or HF radio noise possible."
        elif mode == "g3":
            kp = round(rng.uniform(6.7, 7.3), 1)
            facts = f"Live NOAA SWPC readings: G3 (Strong, past 24h max G3, 3-day peak G3), R1 (Minor, GOES X-ray class M4.2), S0 (None). Current Kp {kp:.1f} (Strong Storm), 3-day peak Kp 7.3. Solar wind 675 km/s, magnetic field Bz -12.0 nT (Strongly Southward). Arkansas aurora outlook level: Possible on Northern Horizon. Summarize what this means for Arkansas residents in 2-3 friendly sentences."
            ans = f"A Strong G3 geomagnetic storm is underway (Kp {kp:.1f}, strongly southward Bz -12.0 nT), giving dark-sky observers in northern Arkansas and the Ozarks a chance to spot or photograph a faint aurora (Northern Lights) glow low on the northern horizon after dark. Precision agricultural GPS and HF radio may see brief drift, while home power grids and everyday cell service in Arkansas remain normal."
        else:
            kp = round(rng.uniform(8.0, 8.7), 1)
            facts = f"Live NOAA SWPC readings: G4 (Severe, past 24h max G4, 3-day peak G4), R3 (Strong, GOES X-ray class X2.0), S1 (Minor). Current Kp {kp:.1f} (Severe Storm), 3-day peak Kp 8.7. Solar wind 830 km/s, magnetic field Bz -20.5 nT (Extreme Southward). Arkansas aurora outlook level: Likely Visible Statewide. Summarize what this means for Arkansas residents in 2-3 friendly sentences."
            ans = f"A rare Severe G4 geomagnetic storm is striking Earth right now (Kp {kp:.1f}, extreme southward Bz -20.5 nT), making the aurora (Northern Lights) likely visible statewide across Arkansas tonight—look north away from city lights under clear skies. Expect temporary precision-GPS errors for farm and aviation equipment and R3 HF radio fadeouts while utility operators monitor Arkansas power grid stability."
        rows.append(make_row(f"space_hard_{k}", "space_weather", sp_sys, facts, ans))

    # 4. Hard severe_d13 (2% marginal tornado + SPC CIG1 vs Heeler Sig NONE + zero J/kg/kt!)
    for k in range(28):
        day = 2 if k % 2 == 0 else 1
        tday = rng.choice(["Tuesday, Dec 22", "Wednesday, Mar 25", "Thursday, Apr 9", "Friday, May 8", "Saturday, Nov 14"])
        cities = rng.choice(["Monticello, Pine Bluff, El Dorado", "Texarkana, Hot Springs, Little Rock", "Fort Smith, Russellville, Conway", "Jonesboro, Batesville, West Memphis"])
        lt = "Monday, Dec 21, 2026 at 6:00 PM CST"
        sys_p = PUBLIC_SHORT_SYS_TMPL.format(lt=lt, dp="evening")
        if k % 2 == 0:
            cape = rng.randint(480, 850)
            gust = rng.randint(42, 50)
            facts = f"Day {day} ({tday}) Severe Outlook across Arkansas: Official NOAA SPC Day {day} max category MRGL. Heeler Sig Stronger-Storm Zone: NONE active in Arkansas. Independent Heeler Arkansas peak Tornado 2%, Wind 5%, Hail 5% (peak CAPE {cape} J/kg, peak gusts {gust} mph). Affected Arkansas cities: {cities}."
            ans = (
                f"For Day {day} ({tday}), Official NOAA SPC outlines a Marginal Risk (Level 1 of 5) across portions of Arkansas including {cities}, while Heeler's independent model peaks at 5% damaging wind, 5% hail, and 2% tornado potential with no Heeler stronger-storm zone active. "
                f"{cape_to_plain(cape).capitalize()} and peak wind gusts up to {gust} mph could support an isolated strong storm, so keep standard official NWS alerts enabled."
            )
        else:
            cape = rng.randint(1100, 1750)
            gust = rng.randint(50, 58)
            facts = f"Day {day} ({tday}) Severe Outlook across Arkansas: Official NOAA SPC Day {day} max category SLGT. Official NOAA SPC Stronger-Storm Zone (CIG/Hatched): Tornado CIG1 (EF2+). Heeler Sig Stronger-Storm Zone: NONE active in Arkansas (attribute the stronger-storm / EF2+ zone strictly to Official NOAA SPC, NOT to Heeler). Independent Heeler Arkansas peak Tornado 5%, Wind 15%, Hail 15% (peak CAPE {cape} J/kg, peak gusts {gust} mph). Affected Arkansas cities: {cities}."
            ans = (
                f"For Day {day} ({tday}), Official NOAA SPC highlights a Slight Risk (Level 2 of 5) across {cities} along with an Official SPC stronger-storm tornado zone for a few stronger EF2+ tornadoes. "
                f"Heeler's independent model peaks at 15% damaging wind, 15% hail, and 5% tornado potential with {cape_to_plain(cape)} and gusts near {gust} mph, with no Heeler stronger-storm zone active in Arkansas. Stay weather-aware and keep official NWS warnings enabled."
            )
        rows.append(make_row(f"sev_hard_{k}", "severe_d13", sys_p, f"Summarize the Day {day} ({tday}) severe thunderstorm outlook strictly from these verified model numbers:\n{facts}", ans))

    # 5. Hard Facebook Days 4–8 (CAPE J/kg & shear kt in INPUT -> 100% plain English mph + storm energy in OUTPUT!)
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
    for k in range(24):
        d48 = rng.choice(["Wednesday, April 15 (Day 4)", "Thursday, March 26 (Day 5)", "Monday, May 11 (Day 4)", "Friday, April 24 (Day 5)", "Sunday, November 15 (Day 4)"])
        cape48 = rng.randint(950, 1850)
        shr48 = rng.randint(42, 58)
        dew48 = rng.randint(61, 67)
        area = rng.choice(["West & Central Arkansas", "Central & Eastern Arkansas", "Northwest & Central Arkansas"])
        user_p = (
            f"Write an Arkansas Extended Severe Watch (Days 4–8) Facebook post from these exact facts:\n"
            f"Window: {d48}\n"
            f"- Official NOAA SPC Day 4 Outlook: 15% Severe Area across {area}\n"
            f"- Heeler Model 3-Center Consensus (Euro, GFS, Canadian): 15% chance within 25 miles (High agreement)\n"
            f"- Diagnostics: CAPE {cape48} J/kg, 0-6 km shear {shr48} kt, Dewpoints {dew48}°F\n"
            f"Required link at end: https://heelerwn.com/severe"
        )
        ans = (
            f"Early Arkansas Severe Weather Watch for {d48}:\n\n"
            f"• Official NWS SPC Outlook: Highlights a 15% severe storm area across {area}.\n"
            f"• Heeler Model Consensus: Euro, GFS, and Canadian models show high agreement on a 15% severe storm chance within 25 miles, backed by {cape_to_plain(cape48)}, humid {dew48}°F dewpoints, and upper-level wind shear near {kt_to_mph(shr48)} mph.\n"
            f"• Stay Tuned: Forecast uncertainty is higher past Days 1–3, so exact storm timing and local 0–5 risk levels will sharpen over the next few days—no need to panic, just check daily updates.\n\n"
            f"Track daily updates & Arkansas severe maps: https://heelerwn.com/severe"
        )
        rows.append(make_row(f"fb_d48_hard_{k}", "facebook", fb_sys, user_p, ans))

    return rows


def main() -> None:
    rng = random.Random(2026122151)

    # Generate full synced v5.1 replay pool (with upgraded home_json, precip_sys, and space_weather prompts!)
    replay_by_task: dict[str, list[dict[str, Any]]] = {}

    home_rows = build_home_json_examples(rng)
    for r in home_rows:
        r["messages"][0]["content"] = upgrade_home_prompt(r["messages"][0]["content"])
    replay_by_task["home_json"] = home_rows

    replay_by_task["long_range_json"] = build_long_range_examples(rng)
    replay_by_task["severe_d13"] = build_severe_day13_examples(rng)
    replay_by_task["severe_ext"] = build_severe_ext_examples(rng)

    pcp_rows = build_precip_examples(rng)
    for r in pcp_rows:
        # Swap precip system prompt to the clean precipitation-only live prompt!
        m = re.search(r"Current Arkansas local time is ([^()]+)\(([^)]+)\)", r["messages"][0]["content"])
        lt = m.group(1).strip() if m else "Monday, Dec 21, 2026 at 6:00 PM CST"
        dp = m.group(2).strip() if m else "evening"
        r["messages"][0]["content"] = PRECIP_SYS_TMPL.format(lt=lt, dp=dp)
    replay_by_task["precip"] = pcp_rows

    replay_by_task["seasonal"] = build_seasonal_examples(rng)

    sp_rows = build_space_weather_examples(rng)
    for r in sp_rows:
        r["messages"][0]["content"] = upgrade_space_prompt(r["messages"][0]["content"])
    replay_by_task["space_weather"] = sp_rows

    replay_by_task["facebook"] = build_facebook_examples(rng)

    pb_rows = []
    playbooks = json.loads(PLAYBOOKS_PATH.read_text(encoding="utf-8"))
    for pi, pb in enumerate(playbooks):
        pb_rows.append(make_row(f"pb_{pi}", "playbook_qa", DEFAULT_SYSTEM_PROMPT, f"Explain the operational Arkansas meteorology behind {pb['topic']}.", pb["content"]))
    replay_by_task["playbook_qa"] = pb_rows

    afd_rows = []
    for ai, a in enumerate(parse_clean_afds()[:40]):
        up = f"You are an Arkansas meteorologist ({a['wfo']}). Read this technical synoptic discussion and summarize the key resident weather impacts clearly in plain English without timestamp headers:\n\n{a['short']}"
        afd_rows.append(make_row(f"afd_{ai}", "afd_summary", DEFAULT_SYSTEM_PROMPT, up, a["summary"]))
    replay_by_task["afd_summary"] = afd_rows

    md_rows = []
    for mi, md in enumerate(parse_clean_mds()[:25]):
        up = f"As an Arkansas severe weather meteorologist, read this NOAA SPC Mesoscale Discussion ({md['concerning']}) and provide a concise plain-English summary of the storm threat and safety action:\n\n{md['discussion']}"
        md_rows.append(make_row(f"md_{mi}", "spc_md", DEFAULT_SYSTEM_PROMPT, up, f"{md['summary']} Monitor live Arkansas radar closely and follow official National Weather Service warnings immediately if a warning is issued for your area."))
    replay_by_task["spc_md"] = md_rows

    # Sample balanced replay quotas (prioritizing home_json, precip, long_range_json, severe, fb, space)
    quotas = {
        "home_json": 120,
        "long_range_json": 64,
        "severe_d13": 70,
        "severe_ext": 40,
        "precip": 56,
        "seasonal": 44,
        "space_weather": 35,
        "facebook": 56,
        "playbook_qa": 50,
        "afd_summary": 30,
        "spc_md": 20,
    }
    combined: list[dict[str, Any]] = []
    for tname, q in quotas.items():
        pool = list(replay_by_task[tname])
        rng.shuffle(pool)
        combined.extend(pool[:q])

    # Add ALL targeted hard polish rows!
    combined.extend(build_hard_polish_rows(rng))

    # Deduplicate by exact user prompt
    uniq: list[dict[str, Any]] = []
    seen = set()
    for r in combined:
        sig = hashlib.sha256(r["messages"][1]["content"].encode()).hexdigest()
        if sig not in seen:
            seen.add(sig)
            uniq.append(r)

    audit_v5_hygiene(uniq)
    uniq = verify_token_lengths(uniq)

    # Group-stratified 90/10 split (0.0% leakage)
    by_task: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in uniq:
        by_task.setdefault(r["task"], {}).setdefault(r["group"], []).append(r)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for tname, grp_map in sorted(by_task.items()):
        gids = sorted(grp_map.keys())
        rng.shuffle(gids)
        n_eval = max(1, int(round(len(gids) * 0.10)))
        eval_set = set(gids[:n_eval])
        tc = ec = 0
        for gid in gids:
            bucket = eval_rows if gid in eval_set else train_rows
            for item in grp_map[gid]:
                bucket.append({"messages": item["messages"], "task": item["task"]})
                if gid in eval_set:
                    ec += 1
                else:
                    tc += 1
        print(f"  polish task={tname:16s} train={tc:4d} eval={ec:3d}")

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)

    overlap = len({r["messages"][1]["content"] for r in train_rows} & {r["messages"][1]["content"] for r in eval_rows})
    assert overlap == 0, f"Prompt leakage detected: {overlap}"

    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    print(f"Saved v5.1 polish dataset: train={len(train_rows)}, eval={len(eval_rows)}, leakage=0.0%")


if __name__ == "__main__":
    main()
