#!/usr/bin/env python3
"""
Level 1: Build the Arkansas Operational Meteorology & AFD RAG Knowledge Base.

1. Saves vetted, public-domain Arkansas meteorology playbooks (grounded in NOAA JetStream,
   COMET MetEd, NWS Little Rock Climatology, SPC & WPC operational manuals) to
   `backend-rs/data/meteorology_playbooks.json` (tracked in git).
2. Fetches recent real archived NWS Little Rock (AFDLZK), Tulsa (AFDTSA), Memphis (AFDMEG),
   and Shreveport (AFDSHV) synoptic Key Messages & Discussions from IEM public archives.
3. Embeds every chunk locally using Ollama `nomic-embed-text:latest` into
   `backend-rs/data/meteorology_rag.db` (SQLite vector store read directly by Rust!).
"""

import json
import os
import re
import sqlite3
import struct
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "backend-rs" / "data"
_DEFAULT_RUNTIME_DIR = Path("/mnt/heeler-data/heeler-weather/data")
RUNTIME_DATA_DIR = Path(
    os.environ.get(
        "HEELER_DATA_DIR",
        str(_DEFAULT_RUNTIME_DIR if _DEFAULT_RUNTIME_DIR.exists() else DATA_DIR),
    )
)
PLAYBOOKS_JSON = DATA_DIR / "meteorology_playbooks.json"
RAG_DB = RUNTIME_DATA_DIR / "meteorology_rag.db"
OLLAMA_URL = os.environ.get("HEELER_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
EMBED_MODEL = "nomic-embed-text:latest"

CURATED_PLAYBOOKS = [
    {
        "id": "ar-terrain-fall-line",
        "topic": "Arkansas Fall Line & Central Transition (White, Pulaski, Lonoke, Faulkner)",
        "regimes": ["temperature", "frost", "fog", "winter", "severe", "general"],
        "source": "NWS Little Rock Climatology / NOAA JetStream",
        "content": (
            "Central Arkansas sits along the Fall Line separating the Interior Highlands (Ozarks/Ouachitas) "
            "from the flat Mississippi Alluvial Plain (Delta). On clear, calm nights following dry cold fronts, "
            "cold air drains off the foothills into sheltered valleys across White, Cleburne, Faulkner, and Conway "
            "counties—often dropping rural temperatures 2 to 5°F colder than airport tarmac sensors and NWP model guidance. "
            "In winter storms, the Fall Line (roughly I-30 to US-67/167 from Arkadelphia through Little Rock and Beebe/Searcy "
            "to Newport) is frequently the sharp rain/freezing-rain/sleet transition boundary."
        ),
    },
    {
        "id": "ar-terrain-ozarks-boston",
        "topic": "Ozark Plateau & Boston Mountains (NW & North-Central AR)",
        "regimes": ["snow", "ice", "precip", "flood", "temperature", "wind"],
        "source": "NWS Little Rock & NWS Tulsa Operational Guidance",
        "content": (
            "Elevations across the Boston Mountains and Ozark Plateau reach 1,800 to 2,500+ ft, roughly 1,500 ft above "
            "the Arkansas River Valley and Delta. Standard moist/dry lapse rates yield temperatures 3 to 6°F cooler aloft "
            "during windy/cloudy regimes, turning marginal valley rain into accumulating snow or heavy freezing rain on "
            "Ozark ridges (I-49, US-65, AR-7). Southerly moist flow up the southern Ozark escarpment creates strong "
            "orographic lift, enhancing heavy rain totals and rapid flash flooding in steep creek basins."
        ),
    },
    {
        "id": "ar-terrain-ouachitas",
        "topic": "Ouachita Mountains & Mount Magazine (West-Central & SW AR)",
        "regimes": ["flood", "snow", "ice", "temperature", "wind", "severe"],
        "source": "NWS Little Rock / NWS Shreveport Operational Guidance",
        "content": (
            "The east-west ridges of the Ouachita Mountains (Polk, Montgomery, Garland, Scott, Yell, Logan counties) "
            "force strong orographic lift whenever warm, humid Gulf air flows northward ahead of a trough—producing "
            "localized rainfall maxima and rapid low-water crossing flash floods around Mena, Mount Ida, and Hot Springs. "
            "In winter, Mount Magazine (2,753 ft) and Rich Mountain frequently ice over or accumulate snow hours before "
            "lower elevations along the Arkansas River Valley."
        ),
    },
    {
        "id": "ar-terrain-river-valley",
        "topic": "Arkansas River Valley Channeling & Fog (Fort Smith to Little Rock)",
        "regimes": ["fog", "wind", "temperature", "heat", "severe"],
        "source": "NWS Little Rock & NWS Tulsa Climatology",
        "content": (
            "The Arkansas River Valley (Fort Smith, Clarksville, Russellville, Morrilton, Conway) channels surface winds "
            "east-west along the valley axis and traps shallow moisture overnight. Following rain or under light winds "
            "near sunrise, dense river-valley radiation fog frequently develops along I-40 and river bridges. In summer, "
            "downslope compression and valley moisture retention can boost heat index values sharply."
        ),
    },
    {
        "id": "ar-terrain-delta-crowleys",
        "topic": "Mississippi Delta & Crowley's Ridge (East & NE AR)",
        "regimes": ["severe", "tornado", "wind", "flood", "heat", "fog"],
        "source": "NWS Memphis & NWS Little Rock Operational Guidance",
        "content": (
            "The flat, open Mississippi Delta (Jonesboro, Blytheville, West Memphis, Forrest City, Stuttgart, Helena, "
            "Pine Bluff) offers minimal surface friction, allowing straight-line wind gusts, bow echoes, and supercells "
            "to sustain high momentum with fewer terrain disruptions. Rich agricultural evapotranspiration in late spring "
            "and summer pools high dewpoints (72–78°F), fueling extreme Heat Index / WBGT values and rapid afternoon CAPE "
            "destabilization. Crowley's Ridge provides subtle localized convergence and low-level boundary interactions."
        ),
    },
    {
        "id": "severe-hslc-cool-season",
        "topic": "High-Shear, Low-CAPE (HSLC) Cool-Season Tornadoes in Arkansas",
        "regimes": ["severe", "tornado", "wind", "night"],
        "source": "NOAA SPC / CSTAR HSLC Research",
        "content": (
            "From November through early April, Arkansas frequently experiences High-Shear, Low-CAPE (HSLC) severe "
            "outbreaks where MLCAPE is modest (100–500 J/kg) yet 0–1 km Storm-Relative Helicity exceeds 150–300 m²/s² "
            "with strong low-level shear. Even modest instability can spin up fast-moving QLCS mesovortex tornadoes and "
            "damaging winds with minimal lightning and very short warning lead times. Never dismiss tornado risk in "
            "Arkansas solely because CAPE is under 500 J/kg when SRH is elevated."
        ),
    },
    {
        "id": "severe-nocturnal-llj",
        "topic": "Nocturnal Low-Level Jet (LLJ) & After-Dark Tornado Danger",
        "regimes": ["severe", "tornado", "night"],
        "source": "NOAA SPC / NSSL Mid-South Tornado Climatology",
        "content": (
            "Arkansas lies in the heart of the Mid-South nocturnal tornado maximum. After sunset, a strengthening "
            "southerly 850 mb Low-Level Jet (40–60+ kt) dramatically enlarges low-level hodographs and boosts 0–1 km SRH "
            "even as surface heating ends. Nighttime tornadoes in Arkansas carry more than double the fatality rate of "
            "daytime tornadoes because residents are asleep and storms are rain-wrapped and invisible. Emphasize having "
            "NOAA Weather Radio and mobile wireless/push alerts enabled with Do Not Disturb bypassed before bedtime."
        ),
    },
    {
        "id": "severe-supercell-cap-bust",
        "topic": "Elevated Mixed Layer (EML) Capping Inversion & Conditional Severe Risk",
        "regimes": ["severe", "tornado", "hail", "wind"],
        "source": "NOAA SPC Forecasting Reference",
        "content": (
            "When a strong warm layer aloft (capping inversion / CIN) sits over high-CAPE, high-shear air in Arkansas, "
            "storm coverage can remain sparse or fail to initiate—creating a 'conditional' severe threat. However, any "
            "isolated supercell that does breach the cap along a dryline, outflow boundary, or warm front encounters "
            "uncontested inflow and can rapidly produce very large hail (2+ inches) and strong, long-track tornadoes. "
            "Clearly explain the difference between low storm coverage and high storm intensity when capped."
        ),
    },
    {
        "id": "severe-bow-echo-derecho",
        "topic": "Bow Echoes, Squall Lines (QLCS) & Damaging Straight-Line Winds",
        "regimes": ["severe", "wind", "tornado"],
        "source": "NOAA SPC / COMET MetEd Mesoscale Convective Systems",
        "content": (
            "Linear squall lines and surging bow echoes crossing Arkansas from Oklahoma/Missouri often produce widespread "
            "60–80 mph straight-line wind damage (comparable to EF0–EF1 tornado damage) along with quick, embedded "
            "spin-up tornadoes along the leading edge where line surges bow northeastward. Rear-inflow jets (RIJ) on "
            "NEXRAD Base Velocity and mid-level convergence signatures signal imminent damaging wind gusts."
        ),
    },
    {
        "id": "severe-hail-freezing-level",
        "topic": "Large Hail Potential & Freezing Level (0°C AGL)",
        "regimes": ["severe", "hail"],
        "source": "NOAA SPC / NSSL Hail Forecasting Guidance",
        "content": (
            "Large hail requires strong updrafts (high CAPE, steep mid-level lapse rates >= 7°C/km) combined with "
            "favorable freezing levels (0°C height roughly 9,000–12,500 ft AGL; lower freezing levels allow more hail "
            "to survive melting before reaching the ground). Very high freezing levels (> 14,500 ft AGL) melt smaller "
            "hailstones into heavy rain unless updrafts are extreme. Hail >= 2 inches (hen egg+) constitutes Significant "
            "Severe (SPC hatched risk) capable of roof and vehicle destruction."
        ),
    },
    {
        "id": "severe-spc-md-ibw",
        "topic": "SPC Mesoscale Discussions, Watches vs. Warnings & NWS Impact-Based Warnings",
        "regimes": ["severe", "tornado", "wind", "hail", "flood"],
        "source": "NOAA NWS / SPC Operational Definitions",
        "content": (
            "An SPC Mesoscale Discussion (MD) signals emerging storm organization 1 to 3 hours before a Watch or major "
            "escalation. A Watch means conditions are favorable across a broad area; a Warning means life-threatening "
            "weather is imminent or occurring in a specific storm polygon. NWS Impact-Based Warning (IBW) escalation "
            "tags carry critical urgency: Considerable (80+ mph wind or 2+ in hail / confirmed tornado), Destructive "
            "(80+ mph baseball hail / flash flood catastrophe), and Tornado or Flash Flood Emergency (rare, catastrophic "
            "threat to life—seek lowest interior shelter immediately)."
        ),
    },
    {
        "id": "winter-warm-nose-ptypes",
        "topic": "Arkansas Winter Precipitation Types: Snow vs. Sleet vs. Freezing Rain",
        "regimes": ["winter", "snow", "ice", "sleet", "precip"],
        "source": "NOAA WPC / NWS Little Rock Winter Weather Guide",
        "content": (
            "Arkansas winter storms frequently feature shallow Arctic cold air near the surface overridden by warm, "
            "moist Gulf air around 850 mb (4,500–5,000 ft): (1) Entire column <= 32°F produces snow; (2) A shallow warm "
            "nose (+1 to +3°C) above a deep, cold sub-freezing surface layer melts snow partially and refreezes it into "
            "sleet pellets (pingers); (3) A prominent warm nose (> +3°C) above a thin sub-freezing surface layer (<= 32°F) "
            "melts snow completely into supercooled rain that freezes on contact as destructive freezing rain (glaze ice). "
            "A 1 to 2°F shift in the warm nose or surface temp completely changes impacts."
        ),
    },
    {
        "id": "winter-ice-storm-threshold",
        "topic": "Freezing Rain Ice Accretion Thresholds & Power Outage Impacts",
        "regimes": ["winter", "ice", "precip"],
        "source": "NOAA WPC / NWS Ice Storm Impact Scale",
        "content": (
            "Even a light glaze (0.01–0.10 inch) turns bridges, overpasses, and untreated roads treacherous immediately. "
            "At 0.25 inch (1/4 inch) of radial ice accretion—the official NWS Ice Storm Warning threshold—weight on "
            "pine/oak limbs and power lines causes widespread tree breakage and multi-day power outages, especially if "
            "paired with winds >= 15 mph. At >= 0.50 inch, catastrophic grid and tree damage occurs across Arkansas."
        ),
    },
    {
        "id": "winter-shallow-arctic-cold-pool",
        "topic": "Shallow Arctic Air Masses & Model Warm Bias in Arkansas Winters",
        "regimes": ["winter", "temperature", "ice", "snow"],
        "source": "NWS Little Rock Winter Forecasting Experience",
        "content": (
            "Global models (especially GFS and ECMWF) frequently erode shallow Arctic cold pools too quickly over the "
            "Southern Plains and Arkansas, mixing out cold surface air 6 to 12 hours too soon. High-resolution mesoscale "
            "models (HRRR 3km, NAM-3km) and live ASOS surface temperature trends handle dense, shallow sub-freezing air "
            "far better. When wet-bulb temperatures are below freezing ahead of incoming rain, evaporational cooling can "
            "rapidly drop temperatures from 36–38°F down to 31–32°F once precipitation starts."
        ),
    },
    {
        "id": "winter-black-ice-refreeze",
        "topic": "Overnight Black Ice & Refreeze Risk After Daytime Melt",
        "regimes": ["winter", "temperature", "frost", "ice"],
        "source": "NWS Little Rock Travel Safety Guidance",
        "content": (
            "Whenever wet pavement, melting snowpack, or standing runoff coincides with clearing skies and temperatures "
            "falling below 32°F after sunset, invisible black ice forms first on elevated bridges, overpasses, and shaded "
            "rural roads—even when air temperature reads 33–34°F due to radiative surface cooling."
        ),
    },
    {
        "id": "flood-training-flash-flood",
        "topic": "Training Thunderstorms, Slow-Moving MCSs & Flash Flooding",
        "regimes": ["flood", "precip", "severe"],
        "source": "NOAA WPC Excessive Rainfall Outlook Guide",
        "content": (
            "Flash flooding is the #1 weather-related killer in many years across the U.S. In Arkansas, back-building "
            "or 'training' thunderstorms aligned parallel to a stalled front can drop 2 to 4+ inches per hour over the "
            "same watershed. WPC Excessive Rainfall Outlook (ERO) Slight (2/4), Moderate (3/4), and High (4/4) risks "
            "correlate directly with widespread water rescues—especially in Ozark/Ouachita steep hollows and urban "
            "drainage corridors around Little Rock, Conway, Jonesboro, and Fort Smith. Turn Around, Don't Drown."
        ),
    },
    {
        "id": "flood-river-lag",
        "topic": "Arkansas River Basins & Delayed Crest River Flooding",
        "regimes": ["flood", "precip"],
        "source": "NOAA NWPS / LMRFC River Forecast Guidance",
        "content": (
            "While small creeks in the Ozarks and Ouachitas flood within 1–3 hours of heavy rain, major Arkansas rivers "
            "(White, Black, Cache, Little Red, Ouachita, Red, and Arkansas Rivers) collect upstream runoff from Missouri, "
            "Oklahoma, and Kansas and can continue rising to Action, Minor, Moderate, or Major flood stage 2 to 7 days "
            "after local skies have cleared."
        ),
    },
    {
        "id": "heat-dewpoint-wbgt",
        "topic": "Arkansas Summer Heat, Gulf Dewpoints, HeatRisk (0–4) & WBGT",
        "regimes": ["heat", "temperature", "humidity"],
        "source": "NOAA NWS / CDC HeatRisk & WBGT Guidance",
        "content": (
            "In Arkansas summers, moisture streaming off the Gulf of Mexico plus Delta crop evapotranspiration routinely "
            "pushes dewpoints to 70–78°F ('oppressive' to 'miserable'). High overnight lows (>= 75°F) prevent the body "
            "from recovering—driving NWS/CDC HeatRisk Level 3 (Major) and Level 4 (Extreme). Remember that standard Heat "
            "Index assumes shade, while Wet Bulb Globe Temperature (WBGT) measures direct-sunlight heat stress for "
            "outdoor workers and student athletes (WBGT >= 86°F is high stress; >= 90°F is extreme danger)."
        ),
    },
    {
        "id": "fire-post-frontal-burn-ban",
        "topic": "Arkansas Wildfire Danger, Post-Frontal Dry Wind & Burn Bans",
        "regimes": ["wildfire", "wind", "drought"],
        "source": "Arkansas Forestry Division / NOAA SPC Fire Weather",
        "content": (
            "Arkansas wildfire danger peaks during late winter/early spring (before green-up when dead leaf litter and "
            "cured grasses are abundant) and late summer/autumn droughts. The classic dangerous setup is a dry cold front "
            "bringing relative humidity below 30–35% paired with sustained winds >= 15 mph (gusts 20–30+ mph). Even a "
            "single spark or escaped debris burn spreads rapidly in timber and pasture; always check county burn bans."
        ),
    },
    {
        "id": "temp-radiational-cooling",
        "topic": "Clear-Sky Calm Radiational Cooling & Model Warm Bias",
        "regimes": ["temperature", "frost", "freeze", "night"],
        "source": "NOAA JetStream / COMET MetEd Boundary Layer Physics",
        "content": (
            "On clear nights with dry air (low dewpoint) and light or calm winds (< 5 mph), the ground radiates heat "
            "rapidly to space, forming a sharp surface temperature inversion. Global weather models often under-predict "
            "this cooling by 2 to 5°F in rural Arkansas hollows and open fields, causing frost or freeze conditions "
            "(<= 32°F) even when standard guidance forecasts mid-30s. High-pressure ridges directly overhead maximize "
            "radiational cooling right around sunrise."
        ),
    },
    {
        "id": "precip-pop-meaning",
        "topic": "Probability of Precipitation (PoP) Interpretation",
        "regimes": ["precip", "general"],
        "source": "NOAA NWS Official PoP Definition",
        "content": (
            "Probability of Precipitation (PoP = Confidence × Areal Coverage) expresses the likelihood that at least "
            "0.01 inch of measurable liquid-equivalent rain or snow falls at a specific point during the period. "
            "A 40% PoP does NOT mean it will rain 40% of the day; it can mean 80% confidence that scattered storms "
            "cover 50% of the county (quick downpours for half of residents, dry for the rest)."
        ),
    },
    {
        "id": "models-physics-vs-ai",
        "topic": "How Our 8-Model Physics + Dual-AI Hybrid, 3 km NOAA REFS & 182/203-Member Ensembles Work Together",
        "regimes": ["general", "temperature", "precip", "severe"],
        "source": "Heeler Weather Network / NOAA MDL & ECMWF Verification",
        "content": (
            "Short-range (0–48 hours): High-resolution convective-allowing models (native 3 km 14-member NOAA REFS, "
            "NOAA HRRR 3km, NOAA NBM 2.5km) lead on mesoscale fronts, supercell tracks, flash-flood corridors, and "
            "boundary-layer cooling. Medium-range (Days 2–7): ECMWF AIFS (Euro AI), NOAA AI-GFS, UKMO 10km, and "
            "ECMWF IFS (Euro physics) lead synoptic pattern and 2m temperature skill, while physics models + NBM "
            "preserve sharp rainfall peaks that AI MSE-trained models can blur. The 182-to-203-member 4-center Dual-AI ensemble "
            "(51 Euro IFS-ENS + 51 Euro AIFS-ENS + 31 NOAA GEFS + 31 NOAA AI-GEFS + 18 UKMO ENS) paired with our 8-model "
            "deterministic hybrid (adding NOAA AI-GFS and UK Met Office 10km) quantifies true forecast spread and confidence."
        ),
    },
    {
        "id": "radar-beam-height-overshoot",
        "topic": "NEXRAD Radar Beam Height & Overshooting Low-Level Tornado Circulation",
        "regimes": ["severe", "tornado", "radar"],
        "source": "NOAA WDTB / NWS Radar Operations Center",
        "content": (
            "Because Earth curves away beneath a tilted radar beam (4/3-Earth effective radius refraction), NEXRAD's "
            "lowest 0.5° sweep climbs above 8,000–12,000 ft AGL once a storm is 90–120+ miles from the radar site "
            "(for example, north-central Ozarks or southeast Arkansas between KLZK, KSRX, KSGF, KNQA, and KDGX). "
            "At beam heights >= 10,000 ft AGL, radar sees mid-level storm rotation rather than the ground-level tornado "
            "circulation—so low-level debris or weak tornadoes can occur beneath the beam."
        ),
    },
    {
        "id": "frost-freeze-agriculture",
        "topic": "Arkansas Spring Frost / Freeze Advisories & Dewpoint Floor",
        "regimes": ["frost", "freeze", "temperature"],
        "source": "NWS Little Rock Agricultural & Frost Climatology",
        "content": (
            "Patchy frost forms when air temp reaches 33–36°F under clear skies and calm wind because grass and leaf "
            "surfaces cool several degrees below the 2-meter sensor. Overnight temperatures rarely fall far below the "
            "evening dewpoint unless drier air advects in—once temp reaches dewpoint, condensation (dew or fog) releases "
            "latent heat and slows further cooling."
        ),
    },
    {
        "id": "longrange-ao-nao-blocking",
        "topic": "Arctic Oscillation (AO) & North Atlantic Oscillation (NAO) Impacts on Arkansas",
        "regimes": ["longrange", "teleconnection", "winter", "temperature"],
        "source": "NOAA Climate Prediction Center (CPC) Teleconnection Guidance",
        "content": (
            "In Days 8–14, negative AO (-AO) signals a weakened polar vortex that lets high-latitude Arctic air spill "
            "southward down the Plains into Arkansas, while negative NAO (-NAO, Greenland blocking) slows storm progression "
            "and reinforces eastern/Mid-South troughs. Conversely, strongly positive +AO/+NAO keeps the coldest air bottled "
            "near the Arctic and favors faster, milder Pacific systems across Arkansas."
        ),
    },
    {
        "id": "longrange-pna-storm-track",
        "topic": "Pacific-North American (PNA) Pattern & Arkansas Trough vs. Ridge Setup",
        "regimes": ["longrange", "teleconnection", "precip", "severe", "winter"],
        "source": "NOAA CPC / NWS Extended-Range Synoptic Climatology",
        "content": (
            "A positive +PNA (upper-level ridge over the western U.S. Rockies/Pacific Northwest) forces the 500mb jet "
            "stream to dip southward across the Plains into Arkansas, bringing cooler air, sharp cold fronts, and active "
            "rain or winter-mix storm tracks. A negative -PNA (trough in the West) pumps warm southwest flow and ridging "
            "over Arkansas—often mild and dry, though slow-moving western troughs ejecting east can trigger severe weather "
            "or heavy rain along stalled fronts."
        ),
    },
    {
        "id": "longrange-3center-grand-ensemble",
        "topic": "Why Our 203-Member 4-Center Dual-AI Grand Ensemble Beats Single Models at Days 8–14",
        "regimes": ["longrange", "general", "temperature", "precip"],
        "source": "Heeler Weather Network / 4-Center Dual-AI Multi-Center Verification",
        "content": (
            "At Days 8–14, no deterministic model run can reliably place an exact rain band or snow line. Blending 203 "
            "members across 4 independent global centers—ECMWF IFS (51m), ECMWF AIFS (51m), NOAA GEFS (31m), NOAA AI-GEFS "
            "(31m), Canadian CMC GEPS (21m), and UK Met Office ENS (18m)—with skill-balanced 4-center weights (42% Euro, "
            "30% NOAA, 14% Canadian, 14% UKMO) eliminates single-agency bias and exposes true forecast spread. When all 4 "
            "centers cluster tightly (< 11°F spread), confidence in the broad pattern is high; wide spread (> 18°F) means "
            "timing and precipitation type remain fluid."
        ),
    },
    {
        "id": "longrange-rain-vs-wintry-honesty",
        "topic": "Communicating Days 8–14 Rain vs. Wintry Mix Odds Honestly in Arkansas",
        "regimes": ["longrange", "winter", "precip"],
        "source": "NWS Little Rock / Heeler Weather Network Extended Guidance Standards",
        "content": (
            "Never combine total liquid precipitation probability with a low wintry-member percentage into a misleading "
            "'80% chance of rain/snow' headline. In Arkansas, Days 8–14 fronts frequently bring mild pre-frontal rain "
            "(highs in the 50s–60s) followed by a sharp post-frontal chill where only 10–20% of ensemble members overlap "
            "moisture with sub-freezing air. Always separate rain odds from wintry-mix odds, and note that northern "
            "Ozark elevation carries higher wintry risk than Central and South Arkansas/Delta."
        ),
    },
    {
        "id": "longrange-500mb-850mb-diagnostics",
        "topic": "Using 500mb Heights & the 850mb 0°C Line in Extended Arkansas Patterns",
        "regimes": ["longrange", "winter", "severe", "temperature"],
        "source": "NOAA WPC / NWS Extended-Range Forecaster Handbook",
        "content": (
            "At Days 8–14, 500mb geopotential height anomalies (troughs 'L' vs. ridges 'H') and 500mb jet-stream flow "
            "remain far more predictable than surface rain totals. In winter setups, tracking whether the 850mb 0°C "
            "freezing line pushes south of I-40 simultaneously with Gulf moisture distinguishes a true Arkansas winter "
            "storm signal from a cold-rain-then-dry-chill frontal passage."
        ),
    },
    {
        "id": "raob-klzk-sounding-interpretation",
        "topic": "Interpreting Live KLZK / KSGF / KSHV Weather Balloon Soundings (RAOB)",
        "regimes": ["severe", "winter", "precip", "general"],
        "source": "NOAA / NWS Upper-Air Radiosonde Operational Guidance",
        "content": (
            "Twice daily at 00Z and 12Z (6 PM and 6 AM Central), NWS Little Rock (KLZK), Springfield (KSGF), and "
            "Shreveport (KSHV) launch real weather balloons measuring the true vertical atmosphere. In winter, an "
            "observed 850mb warm nose >= +1°C above a sub-freezing surface signals freezing rain or sleet even if a "
            "coarse model prints snow. In severe setups, observed 700–500mb lapse rates >= 7.0°C/km (steep Elevated "
            "Mixed Layer) paired with 0–6 km bulk shear >= 40 kt signal organized supercells and large hail, while a "
            "strong low-level capping inversion (+2°C or more) can suppress daytime storms until after dark."
        ),
    },
    {
        "id": "nocturnal-thermal-belt-inversion",
        "topic": "Arkansas Nocturnal Thermal Belts, Valley Cold Pools & Real-Time Bias Nudging",
        "regimes": ["temperature", "frost", "freeze", "general"],
        "source": "Heeler Weather Network / Arkansas Mesoscale Climatology",
        "content": (
            "On calm, clear Arkansas nights, dense cold air drains downslope into river bottoms and low-lying airport "
            "runways (such as Searcy KSRC and Clinton KCCA), often dropping 5–10°F colder than nearby Ozark Foothill "
            "ridges and towns just 5–15 miles away (the nocturnal thermal belt). Blending official FAA airports with "
            "ARDOT RWIS highway sensors, NOAA USCRN Batesville, 6-gate QC-vetted CWOP stations, and 2.5km terrain "
            "guidance—plus smoothly decaying measured Hour-0 ground-truth bias across Hours 1–10—prevents valley cold "
            "hollows from skewing town temperatures and improves same-day highs and overnight lows."
        ),
    },
    {
        "id": "wfo-tsa-nw-arkansas-ozarks",
        "topic": "Northwest Arkansas & Boston Mountains Microclimate (NWS Tulsa TSA Domain)",
        "regimes": ["winter", "severe", "temperature", "precip"],
        "source": "NWS Tulsa (TSA) Operational Forecaster Guidance",
        "content": (
            "Benton, Washington, Carroll, and Madison counties sit at 1,100–2,000+ ft elevation across the Ozark Plateau "
            "and Boston Mountains. Arctic cold fronts arrive 4–8 hours earlier and 4–8°F colder than Little Rock, making "
            "the I-49 corridor (Bobby Hopper Tunnel / Fayetteville / Bentonville) the first zone to flip from rain to "
            "sleet or snow. In spring, supercells crossing eastern Oklahoma often intensify entering NW Arkansas."
        ),
    },
    {
        "id": "wfo-meg-ne-arkansas-delta",
        "topic": "Northeast Arkansas, Crowley's Ridge & Mississippi Delta (NWS Memphis MEG Domain)",
        "regimes": ["severe", "tornado", "heat", "wind"],
        "source": "NWS Memphis (MEG) Operational Forecaster Guidance",
        "content": (
            "Flat open farmland across Jonesboro, Paragould, Blytheville, and West Memphis offers minimal surface "
            "friction, allowing squall lines and supercells to sustain 60–75+ mph damaging winds and long-track "
            "tornadoes with little terrain disruption. In summer, dense irrigated agriculture spikes afternoon dewpoints "
            "into the upper 70s, driving dangerous NWS HeatRisk and direct-sun WBGT levels."
        ),
    },
    {
        "id": "wfo-shv-sw-arkansas-red-river",
        "topic": "Southwest Arkansas & Red River Corridor (NWS Shreveport SHV Domain)",
        "regimes": ["severe", "tornado", "precip", "heat"],
        "source": "NWS Shreveport (SHV) Operational Forecaster Guidance",
        "content": (
            "Texarkana, Hope, Magnolia, and El Dorado lie closest to the open Gulf of Mexico, receiving the earliest "
            "warm-sector moisture return ahead of Plains troughs. Discrete supercells frequently initiate along the "
            "Red River and I-30 corridor during late afternoon and evening before tracking northeast into Central "
            "Arkansas, while winter precipitation here leans heavily toward cold rain or brief glaze ice."
        ),
    },
    {
        "id": "wfo-jan-se-arkansas-bayous",
        "topic": "Southeast Arkansas & Lower Delta Floodplains (NWS Jackson JAN Domain)",
        "regimes": ["precip", "flood", "severe", "heat"],
        "source": "NWS Jackson (JAN) Operational Forecaster Guidance",
        "content": (
            "Ashley and Chicot counties (Crossett, Lake Village) experience high subtropical moisture (PWAT > 2.0 in) "
            "and slow-draining bayou and Mississippi River tributaries. Training thunderstorms or tropical remnants "
            "produce rapid street and lowland flooding, while Gulf-fed warm sectors support severe hail and tornadoes "
            "even in late autumn and winter."
        ),
    },
    {
        "id": "wfo-sgf-north-arkansas-border",
        "topic": "North-Central Arkansas & Ozark Border Valleys (NWS Springfield SGF Domain)",
        "regimes": ["winter", "flood", "temperature", "severe"],
        "source": "NWS Springfield (SGF) Operational Forecaster Guidance",
        "content": (
            "Harrison, Mountain Home, Jasper, and the Buffalo/White River watersheds combine steep karst valleys with "
            "exposed 1,500–2,200 ft plateaus. Heavy training rain causes dangerously fast flash floods on low-water "
            "crossings along the Buffalo River, while winter storms routinely drop the state's heaviest snow totals "
            "north of US-62/US-412."
        ),
    },
    {
        "id": "refs-3km-supercell-uh",
        "topic": "Interpreting Native 3 km NOAA REFS Supercell Updraft Helicity (UH) & Storm Cores",
        "regimes": ["severe", "tornado", "hail", "wind", "storm"],
        "source": "NOAA SPC / NCEP Operational 3 km REFS (HREF Successor) Guidance",
        "content": (
            "NOAA REFS is NOAA's operational 14-member 3 km storm-scale ensemble (successor to HREF). 2–5 km Updraft "
            "Helicity (MXUPHL) measures storm rotation: UH >25 m²/s² (>=15–20% neighborhood prob) highlights rotating "
            "strong storms; UH >75 m²/s² (>=10–20% prob) marks a prime supercell corridor capable of tornadoes and large "
            "hail; UH >150 m²/s² (>=10% prob) signals intense, long-track violent supercell potential. Always cross-check "
            "3 km CAPE >1000 and 0–3 km Helicity >200: high shear (HLCY >200 at 80–100%) with 0% CAPE >1000 and 0% UH "
            "means a dry/stable sheared night (no severe threat), whereas modest CAPE paired with high HLCY >200 warns "
            "of fast-moving Arkansas HSLC/QLCS spin-up tornadoes."
        ),
    },
    {
        "id": "refs-3km-flash-flood-lpmm",
        "topic": "Interpreting Native 3 km NOAA REFS Flash Flood Guidance (FFRI), LPMM QPF & Snow Bands",
        "regimes": ["flood", "precip", "rain", "winter", "snow"],
        "source": "NOAA WPC / NCEP 3 km REFS FFRI & LPMM Operational Guidance",
        "content": (
            "Standard ensemble means smear out localized convective downpours. NOAA REFS Localized Probability-Matched "
            "Mean (LPMM) QPF preserves realistic 3 km convective rainfall peaks (2–6\" training bands) that trigger flash "
            "flooding in Ozark/Ouachita hollows and urban Arkansas creeks. The Flash Flood & Intense Rainfall Index "
            "(FFRI / PPFFG) directly measures the 3 km probability that rainfall exceeds local 1-hr, 3-hr, or 6-hr Flash "
            "Flood Guidance (>=20% warrants elevated flood awareness; >=40% or >10-yr/100-yr ARI signals dangerous flash "
            "flooding). In winter storms, 3 km REFS >1\" / >3\" / >6\" snow probabilities pinpoint narrow mesoscale heavy "
            "snow bands that coarser global models smooth away."
        ),
    },
    {
        "id": "ar-ai-nowcast-2hr-radar",
        "topic": "Interpreting Heeler AI 0–2 Hour NEXRAD Radar Storm Nowcast (Motion, Cores & 2-Hr Rain)",
        "regimes": ["severe", "flood", "precip", "rain", "tornado", "storm", "general"],
        "source": "Heeler Weather Network Phase 3 Operational Guidance (ArkansasRadarNowcastNet / NOAA MRMS 1 km RALA)",
        "content": (
            "Heeler's Phase 3 AI radar nowcaster (ArkansasRadarNowcastNet) projects live 1 km NOAA MRMS NEXRAD "
            "reflectivity out 0–2 hours in 15-minute steps using learned semi-Lagrangian storm motion plus residual "
            "growth/decay. When live nowcast notes are present (>=30 dBZ over Arkansas), translate motion and trend "
            "into plain-English timing: slow-moving or training echoes (<20 mph) with localized 2-hr radar rainfall "
            ">=1.0–2.0\" rapidly elevate flash-flood risk along Ozark/Ouachita hollows, low-water crossings, and urban "
            "creeks; fast-moving >=45–50+ dBZ cores (>40 mph) point to quick-hitting damaging wind, hail, or QLCS "
            "spin-up timing with shorter lead time. Use the AI radar nowcast strictly for near-term 0–2 hr arrival "
            "and trend context—never over-extrapolate past 2 hours, never invent radar cells when skies are quiet, "
            "and always defer immediate life-safety actions to official NWS warnings."
        ),
    },
    {
        "id": "ar-goes19-satellite-glm-nowcast",
        "topic": "Interpreting Live NOAA GOES-19 Satellite (IR Cloud Tops, Fog/Stratus & GLM Total Lightning)",
        "regimes": ["severe", "tornado", "storm", "fog", "precip", "wildfire", "general"],
        "source": "NOAA GOES-19 (GOES-East) ABI & GLM Operational Forecasting Guidance for Arkansas",
        "content": (
            "Live GOES-19 (GOES-East) satellite imagery fills two critical short-range gaps that radar and global "
            "models miss across Arkansas: (1) Pre-storm convective initiation and severe intensification — rapid "
            "15-minute Band 13 (10.3 um) cloud-top cooling (>=10°C drop), cold tops <= -50°C to -65°C (overshooting "
            "supercell cores), and a Geostationary Lightning Mapper (GLM) lightning jump (flash rate doubling in 5 min) "
            "frequently precede severe hail, damaging winds, or tornado warnings by 15–30 minutes; (2) Daytime "
            "temperature busts from trapped low stratus and river-valley fog (White River, Arkansas River Valley, "
            "Delta) detected via Band 13 minus Band 7 BTD and daytime Visible albedo, which can hold afternoon highs "
            "2–5°F cooler than sunny model guidance. When GOES-19 thermal fire hotspots are active during dry or windy "
            "conditions, note elevated wildfire awareness alongside Arkansas Forestry burn bans. Never invent satellite "
            "features when live GOES notes are absent."
        ),
    },
    {
        "id": "ar-seasonal-enso-climate",
        "topic": "Arkansas 1-Month & 3-Month Seasonal Outlooks (NOAA NMME, ECMWF EC46/SEAS5, NOAA CPC & Pacific ENSO)",
        "regimes": ["seasonal", "long-range", "climate", "enso", "temperature", "precip", "drought", "general"],
        "source": "NOAA CPC ENSO Climatology / NOAA NMME & ECMWF EC46/SEAS5 Arkansas Seasonal Guidance",
        "content": (
            "Monthly and 3-month seasonal outlooks describe broad temperature and precipitation odds rather than "
            "day-specific storms. Heeler's 1-Month outlook blends hindcast-debiased 5-model NOAA NMME (55%: CFSv2, "
            "CanESM5, GEM5.2-NEMO, NCAR CCSM4, NCAR CESM1) with 51-member ECMWF EC46 (45%), while the 3-Month outlook "
            "blends NOAA NMME (75%) with ECMWF SEAS5 (25%) to remove raw climate drift, compared side-by-side against "
            "Official NOAA CPC contours. Pacific ENSO (official CPC 5-consecutive-season ONI rule) strongly shapes "
            "Arkansas seasons: El Niño (+0.5°C or higher) strengthens the southern subtropical jet, often favoring wetter "
            "and cloudier late-winter/early-spring periods across Arkansas; La Niña (-0.5°C or lower) shifts the storm "
            "track north toward the Mid-South/Ohio Valley, frequently bringing milder southern Arkansas spells alongside "
            "active winter/spring severe-weather corridors; ENSO-Neutral leaves Arkansas governed more by shorter-range "
            "Arctic (AO/NAO/SSW) and tropical (MJO) swings. Always state seasonal trends honestly in terms of odds and "
            "departures from 30-year Arkansas normals—never predict specific storm dates or snow totals a month ahead."
        ),
    },
    {
        "id": "ar-space-weather-aurora",
        "topic": "NOAA SWPC Space Weather, Geomagnetic Storms & Arkansas Aurora Visibility (~33°N–36.5°N)",
        "regimes": ["space-weather", "aurora", "solar", "geomagnetic", "general"],
        "source": "NOAA Space Weather Prediction Center (SWPC) Mid-Latitude Guidance",
        "content": (
            "Arkansas sits at mid-latitudes (~33°N to 36.5°N, geomagnetic ~43°N–47°N), so routine G1 (Kp 5) and G2 (Kp 6) "
            "geomagnetic storms almost never produce visible Northern Lights over Arkansas—they remain confined to the "
            "northern US tier. Genuine Arkansas aurora viewing generally requires at least a G3 Strong storm (Kp 7+) with "
            "sustained southward interplanetary magnetic field (negative Bz <= -10 nT) and fast solar wind (>550 km/s) "
            "for a faint northern-horizon glow (best seen on camera from dark Ozark/rural north-facing horizons), while "
            "G4 Severe (Kp 8) to G5 Extreme (Kp 9) storms can bring vivid overhead red/green displays across the state. "
            "For daily life in Arkansas: G0–G2 has zero noticeable impact on phones, power, or GPS; G3–G5 can briefly "
            "affect precision agricultural RTK-GPS, HF/amateur radio, and prompt routine utility voltage monitoring, "
            "while normal consumer cell phones and household electronics remain unaffected."
        ),
    },
    {
        "id": "severe-march2026-cig-heeler-sig",
        "topic": "March 2026 NOAA SPC Conditional Intensity Groups (CIG1–3), 0–5 Risk Scale & Heeler Sig Independence",
        "regimes": ["severe", "tornado", "wind", "hail", "spc"],
        "source": "NOAA SPC March 3, 2026 Probabilistic-to-Categorical & CIG Operational Framework",
        "content": (
            "Severe storm probability percentages (including the 2% Marginal Tornado tier and up to 75–90% extreme wind tiers) "
            "represent the chance of severe weather within 25 miles of any point, mapped onto the 0–5 Risk Level scale "
            "(0 = None, 1 = Marginal, 2 = Slight, 3 = Enhanced, 4 = Moderate, 5 = High). Separate from probability, "
            "Official NOAA SPC issues Conditional Intensity Groups (CIG1 = Tier 1 stronger EF2+ tornadoes / 75+ mph wind / 2\"+ hail, "
            "CIG2 = Tier 2 high-end intensity, CIG3 = Tier 3 extreme/violent potential) shown as white/yellow/pink outlines. "
            "Heeler's independent Stronger-Storm Zone (Heeler Sig, cool ice-cyan diagonal hatching) is driven strictly by Heeler's own "
            "Arkansas Severe ML v5 + 3 km REFS + synoptic physics and never copies SPC's CIG polygon. Always attribute Official "
            "SPC CIG zones vs. Heeler Sig zones accurately—never claim Heeler highlights an EF2+ or significant zone when only "
            "Official SPC CIG is active."
        ),
    },
    {
        "id": "severe-sherbs3-mosh-hslc",
        "topic": "SHERBS3, MOSH Ascent Gating, Arkansas Severe ML v5 & 26-Year GEFS v12 Days 4–8 ML",
        "regimes": ["severe", "tornado", "wind", "hail", "night"],
        "source": "Sherburn & Parker (2014 WAF) / Sherburn et al. (2016 WAF) / Hill et al. (2023 WAF)",
        "content": (
            "Cool-season Arkansas High-Shear, Low-CAPE (HSLC) tornado events rely on exact 0–3 km bulk vector wind shear "
            "(700 hPa minus 10 m) paired with low-level and mid-level lapse rates (SHERBS3) plus active synoptic or convective "
            "ascent (MOSH-inspired 700 hPa upward motion, low-level jet strength, or active precipitation) to separate real "
            "spin-up setups from harmless dry windy days. Heeler pairs 9-head Arkansas Severe ML v5 (trained across the full "
            "5-year HRRR v4 era 2021–2025 against official SPC storm reports plus 1 km MRMS radar hail MESH and rotation tracks "
            "with zero urban-population bias) with smooth 25-mile (38 km) mesoscale neighborhood blending on Days 1–3, and "
            "26-Year Frozen-Physics GEFS v12 Days 4–8 ML (2000–2025 Reforecast + Operational ensemble mean, spread, and 180 km "
            "neighborhood maxima) for extended severe outlooks."
        ),
    },
    {
        "id": "winter-birk-wetbulb-ice-nucleation",
        "topic": "Birk Wet-Bulb Bourgouin PA/NA, Ice Nucleation & Dynamic Snow-to-Liquid Ratios in Arkansas",
        "regimes": ["winter", "snow", "ice", "sleet", "precip"],
        "source": "Birk et al. (2021 WAF) / Cobb & Waldstreicher / Roebber Thermal SLR",
        "content": (
            "Arkansas winter precipitation type depends on pressure-aware wet-bulb temperature (Tw) integrated across warm "
            "melting layers aloft (Positive Area, PA) and sub-freezing refreezing layers below (Negative Area, NA), using "
            "terrain-accurate surface pressure so elevated Ozark and Ouachita ridges never sample underground 925 hPa levels. "
            "When cloud layers lack saturation at or below -10°C (missing ice nucleation), shallow sub-freezing stratus produces "
            "supercooled freezing drizzle or freezing rain rather than snow even without a warm nose aloft. Snow accumulation "
            "uses thermal Snow-to-Liquid Ratios (roughly 6:1 in wet 32–34°F southern events up to 12–15:1 in frigid Arctic air). "
            "A dry freezing morning followed by warm 45°F afternoon rain is plain rain, never freezing rain."
        ),
    },
    {
        "id": "radar-dualpol-zdr-col-ra-qpe",
        "topic": "Dual-Pol NEXRAD 3D ZDR Column Depth, Specific Attenuation R(A) QPE & Dealiased Velocity",
        "regimes": ["radar", "severe", "tornado", "hail", "flood"],
        "source": "NOAA NSSL / Kumjian et al. / Ryzhkov et al. Dual-Pol WSR-88D Guidance",
        "content": (
            "Dual-polarization NEXRAD radar across Arkansas's 7 domes provides three life-safety diagnostics beyond standard "
            "reflectivity: (1) 3D ZDR Column Depth measures how far supercooled liquid raindrops are lofted above the 0°C "
            "freezing level by intense storm updrafts—tall columns (>1.5–2.5 km) often precede large hail or tornado "
            "intensification by 10 to 25 minutes; (2) Specific Attenuation R(A) QPE estimates hourly rainfall rates using "
            "phase shift so giant hail cores do not falsely inflate flash-flood rainfall totals; (3) Region-based Doppler "
            "velocity dealiasing with meteorological GateFilters preserves real Tornado Debris Signatures (low correlation "
            "coefficient inside strong rotation) while eliminating folded Nyquist velocity spikes."
        ),
    },
    {
        "id": "radar-probsevere-v3-ground-reports",
        "topic": "Live ProbSevere v3 Storm Cells, Dual-Pol Nowcast QPF, IMPROVER Blending & 7-WFO Ground Reports",
        "regimes": ["radar", "nowcast", "severe", "precip", "general"],
        "source": "NOAA/CIMSS ProbSevere v3.0 / UK Met Office IMPROVER / NWS 7-WFO LSR Network",
        "content": (
            "Short-fuse 0–2 hour forecasting across Arkansas combines live 2-minute NOAA/CIMSS ProbSevere v3.0 storm-cell "
            "tracking (hail, wind, and tornado probabilities per cell), our 3-model AI Radar Nowcaster anchored to live "
            "Dual-Pol MRMS PrecipRate QPF, and IMPROVER-style seamless blending that smoothly transitions 16 km neighborhood "
            "radar odds into hourly NWP guidance over Hours 0–2 while scoping home briefings to storms within 25 miles of "
            "the resident's town. Verified ground reports (Local Storm Reports, CoCoRaHS, spotters, mPING) are ingested "
            "live across all 7 Arkansas-serving NWS offices: LZK, TSA, MEG, SHV, JAN, SGF, and PAH."
        ),
    },
    {
        "id": "longrange-s2s-mjo-spv-ai-nwp",
        "topic": "Sub-Seasonal MJO (BoM RMM vs ROMI), Stratospheric Polar Vortex SSW & Dual-AI 203-Member Ensembles",
        "regimes": ["long-range", "seasonal", "winter", "severe", "temperature", "precip"],
        "source": "Wheeler & Hendon / Kiladis ROMI / Karpechko et al. (2017) / ECMWF AIFS-ENS & NOAA EAGLE AI-GEFS",
        "content": (
            "Days 6–14 and Weeks 2–4 pattern shifts across Arkansas are tracked with three validated sub-seasonal tools: "
            "(1) Madden-Julian Oscillation (MJO) using BoM RMM cross-checked against NOAA PSL ROMI to detect convective vs. "
            "circulation decoupling (Phases 8/1/2 often favor colder winter patterns in the Mid-South while Phases 4/5/6 "
            "favor milder or stormier Gulf return); (2) Two-layer Stratospheric Polar Vortex monitoring using 10 hPa zonal wind "
            "and 100/150 hPa Polar Cap Height anomalies against 1991–2020 ERA5 climatology—requiring sustained >= +1.5 sigma "
            "warming over 5+ days (Karpechko downward coupling) before signaling elevated Arctic-air risk 10–21 days later; "
            "(3) 203-member 4-center ensembles backed by zero-quota AWS S3 ECMWF AIFS-ENS and NOAA EAGLE AI-GEFS. "
            "Present long-range snow upper bounds honestly as High-End (1-in-10) rather than extreme single-member outliers."
        ),
    },
    {
        "id": "calibration-ml-mos-v51-aci-pcaps",
        "topic": "Arkansas ML-MOS v6 (20-Yr Winter Ice + Modern 28-St), Seasonal Mondrian CQR-r, Online 21-Day ACI & PCAPS Cold-Pool Persistence",
        "regimes": ["temperature", "winter", "heat", "frost", "general"],
        "source": "Sesia & Romano (2021) / Gibbs & Candes (2021 ACI) / Univ. of Utah PCAPS",
        "content": (
            "Heeler calibrates daily Arkansas temperatures with ML-MOS v6 (modern 2022–2026 precision ASOS + 28-station terrain "
            "expansion paired with 20 full Arkansas winters 2006–2026 for freezing-rain vs. snow classification), preserving "
            "asymmetric 80% uncertainty bounds across seasons (DJF/MAM/JJA/SON via Seasonal Mondrian CQR-r) and adapting "
            "automatically via rolling 21-day Adaptive Conformal Inference (ACI) verified across 32 Arkansas stations. Under "
            "shallow winter Arctic inversions and persistent valley fog/stratus (PCAPS cold-pool persistence), sheltered Ozark, "
            "Ouachita, and River Valley hollows often stay colder during the afternoon than raw global models predict. Always "
            "communicate forecast spread plainly as High, Medium, or Low Confidence."
        ),
    },
    {
        "id": "arkansas-plain-english-geography",
        "topic": "Plain-English Arkansas Weather Communication & Authentic Arkansas Highway Corridors",
        "regimes": ["general", "severe", "winter", "precip", "long-range", "facebook"],
        "source": "Heeler Weather Network Public Communication Standard",
        "content": (
            "Always speak to Arkansans in clear, calm, plain English: express winds and wind shear in mph (never raw knots "
            "in public summaries), describe instability as storm energy or fuel rather than dumping raw J/kg jargon, "
            "translate model spread into High/Medium/Low Confidence, state severe odds as the chance within 25 miles on "
            "the 0–5 Risk Level scale, and frame active warnings with immediate WHAT TO DO NOW shelter guidance. Reference "
            "only real Arkansas highway corridors and landmarks—I-30 (Texarkana–Arkadelphia–Benton–Little Rock), I-40 "
            "(Fort Smith–Russellville–Conway–Little Rock–Forrest City–West Memphis), I-49 (Fayetteville–Bentonville–Fort "
            "Smith–Texarkana), I-55 (West Memphis–Blytheville), I-530 (Little Rock–Pine Bluff), US-67/167 (Beebe–Searcy–"
            "Batesville/Walnut Ridge), US-65 (Harrison–Conway–Pine Bluff–Dumas), US-71 (Mena–De Queen), and US-412—and "
            "never mention out-of-state highways like I-35, I-20, or I-70 as Arkansas routes."
        ),
    },
]


def fetch_recent_nws_afd_snippets():
    """Fetch recent public-domain NWS Area Forecast Discussions across all 6 bordering AR WFOs."""
    wfo_pils = [
        ("AFDLZK", "NWS Little Rock AR"),
        ("AFDTSA", "NWS Tulsa OK (NW AR)"),
        ("AFDMEG", "NWS Memphis TN (East AR)"),
        ("AFDSHV", "NWS Shreveport LA (SW AR)"),
        ("AFDJAN", "NWS Jackson MS (SE AR)"),
        ("AFDSGF", "NWS Springfield MO (North AR)"),
    ]
    docs = []
    for pil, label in wfo_pils:
        try:
            url = f"https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?pil={pil}&limit=4&fmt=text"
            r = requests.get(url, timeout=15)
            if r.status_code != 200 or len(r.text) < 200:
                continue
            # Split products by control char or FXUS header
            parts = re.split(r"\x01|\x03|(?=FXUS6\d\s+K[A-Z]{3})", r.text)
            kept = 0
            for idx, part in enumerate(parts):
                if "AREA FORECAST DISCUSSION" not in part.upper():
                    continue
                # Extract KEY MESSAGES or SHORT TERM / SYNOPSIS section
                m = re.search(
                    r"\.(?:KEY MESSAGES|SYNOPSIS|SHORT TERM)[^\n]*\n(.*?)(?:\n\n&&|\n\.[A-Z ]+\.\.\.|$)",
                    part,
                    re.S | re.I,
                )
                if not m:
                    continue
                snippet = re.sub(r"\s+", " ", m.group(1)).strip()
                if len(snippet) < 120:
                    continue
                snippet = snippet[:700]
                docs.append(
                    {
                        "id": f"afd-{pil.lower()}-{kept}",
                        "topic": f"Recent {label} Forecaster Discussion",
                        "regimes": ["synoptic", "general", "afd"],
                        "source": f"{label} ({pil}) via IEM Public Archive",
                        "content": snippet,
                    }
                )
                kept += 1
                if kept >= 2:
                    break
        except Exception as e:
            print(f"[warn] AFD fetch {pil} failed: {e}", file=sys.stderr)
    return docs


def embed_text(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    resp.raise_for_status()
    emb = resp.json().get("embedding")
    if not emb or len(emb) < 64:
        raise RuntimeError(f"Invalid embedding length from Ollama: {len(emb or [])}")
    return emb


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Save curated playbooks to git-tracked JSON
    with open(PLAYBOOKS_JSON, "w", encoding="utf-8") as f:
        json.dump(CURATED_PLAYBOOKS, f, indent=2)
    print(f"Saved {len(CURATED_PLAYBOOKS)} curated playbooks to {PLAYBOOKS_JSON}")

    # Keep RAG strictly curated operational meteorology playbooks (no frozen past-date AFD rows;
    # fresh live AFDs are injected directly at runtime so stale dates never contaminate briefings).
    all_docs = list(CURATED_PLAYBOOKS)

    tmp_db = RAG_DB.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(tmp_db)
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.execute(
        """
        CREATE TABLE rag_chunks (
            id TEXT PRIMARY KEY,
            topic TEXT NOT NULL,
            regimes TEXT NOT NULL,
            source TEXT NOT NULL,
            content TEXT NOT NULL,
            embed_dim INTEGER NOT NULL,
            embedding BLOB NOT NULL
        )
        """
    )

    t0 = time.time()
    for doc in all_docs:
        embed_input = f"{doc['topic']}. Regimes: {', '.join(doc['regimes'])}. {doc['content']}"
        vec = embed_text(embed_input)
        # L2-normalize before saving so Rust cosine similarity is a fast dot product
        norm = sum(x * x for x in vec) ** 0.5
        if norm > 0:
            vec = [x / norm for x in vec]
        blob = struct.pack(f"<{len(vec)}f", *vec)
        conn.execute(
            "INSERT OR REPLACE INTO rag_chunks (id, topic, regimes, source, content, embed_dim, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                doc["id"],
                doc["topic"],
                ",".join(doc["regimes"]),
                doc["source"],
                doc["content"],
                len(vec),
                blob,
            ),
        )
    conn.commit()
    conn.close()
    os.replace(tmp_db, RAG_DB)
    print(
        f"Built SQLite RAG vector store {RAG_DB} with {len(all_docs)} embedded chunks "
        f"({RAG_DB.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.2f}s!"
    )


if __name__ == "__main__":
    main()
