#!/usr/bin/env python3
"""
Heeler Weather Network — Autonomous IndexNow Search Indexing Submitter

100% free, open-standard IndexNow protocol (zero accounts, zero trackers, zero cookies).
Notifies Bing, DuckDuckGo, Yahoo, Copilot, Ecosia, Seznam, and Yandex whenever Arkansas
weather forecasts, 75 county pages, or active NWS severe alert areas update.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

SITE_HOST = "heelerwn.com"
SITE_ORIGIN = f"https://{SITE_HOST}"
INDEXNOW_KEY = "b7e4c9a2f1084d639e51a7c8203f6b4d"
KEY_LOCATION = f"{SITE_ORIGIN}/{INDEXNOW_KEY}.txt"
INDEXNOW_ENDPOINT = "https://api.indexnow.org/indexnow"
LOCAL_API = os.environ.get("HEELER_LOCAL_API", "http://127.0.0.1:8000").rstrip("/")
DATA_DIR = Path(os.environ.get("HEELER_DATA_DIR", "/mnt/heeler-data/heeler-weather/data"))
STATUS_FILE = DATA_DIR / "indexnow_status.json"
CT = ZoneInfo("America/Chicago")

CORE_URLS = [
    f"{SITE_ORIGIN}/",
    f"{SITE_ORIGIN}/severe",
    f"{SITE_ORIGIN}/precip",
    f"{SITE_ORIGIN}/counties",
    f"{SITE_ORIGIN}/long-range",
    f"{SITE_ORIGIN}/wildfire",
    f"{SITE_ORIGIN}/drought",
    f"{SITE_ORIGIN}/space-weather",
    f"{SITE_ORIGIN}/learn",
    f"{SITE_ORIGIN}/about",
    f"{SITE_ORIGIN}/rss.xml",
    f"{SITE_ORIGIN}/llms.txt",
]


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

AR_COUNTY_SLUGS: frozenset[str] = frozenset({
    "arkansas", "ashley", "baxter", "benton", "boone", "bradley", "calhoun",
    "carroll", "chicot", "clark", "clay", "cleburne", "cleveland", "columbia",
    "conway", "craighead", "crawford", "crittenden", "cross", "dallas", "desha",
    "drew", "faulkner", "franklin", "fulton", "garland", "grant", "greene",
    "hempstead", "hot-spring", "howard", "independence", "izard", "jackson",
    "jefferson", "johnson", "lafayette", "lawrence", "lee", "lincoln",
    "little-river", "logan", "lonoke", "madison", "marion", "miller",
    "mississippi", "monroe", "montgomery", "nevada", "newton", "ouachita",
    "perry", "phillips", "pike", "poinsett", "polk", "pope", "prairie",
    "pulaski", "randolph", "saline", "scott", "searcy", "sebastian", "sevier",
    "sharp", "st-francis", "stone", "union", "van-buren", "washington", "white",
    "woodruff", "yell",
})


def fetch_sitemap_urls() -> list[str]:
    req = urllib.request.Request(
        f"{SITE_ORIGIN}/sitemap.xml",
        headers={"User-Agent": "HeelerWeatherNetwork-IndexNow/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        xml = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
    return re.findall(r"<loc>(https://heelerwn\.com[^<]+)</loc>", xml)


def fetch_active_alert_county_urls() -> list[str]:
    urls: list[str] = []
    try:
        req = urllib.request.Request(
            f"{LOCAL_API}/api/alerts",
            headers={"Accept": "application/json"},
        )
        open_fn = _LOCAL_OPENER.open if LOCAL_API.startswith(("http://127.0.0.1", "http://localhost")) else urllib.request.urlopen
        with open_fn(req, timeout=8) as resp:
            data = json.loads(resp.read(4 * 1024 * 1024).decode("utf-8"))
        alerts = data.get("alerts") if isinstance(data, dict) else data
        if not isinstance(alerts, list):
            return []
        seen: set[str] = set()
        for al in alerts:
            area = str(al.get("area_desc") or "")
            for part in re.split(r"[;,]", area):
                m = re.search(r"([A-Za-z.\s]+?)\s+County", part, flags=re.IGNORECASE)
                if not m:
                    continue
                cname = re.sub(r"[^a-z0-9]+", "-", m.group(1).strip().lower()).strip("-")
                if cname == "saint-francis":
                    cname = "st-francis"
                if cname in AR_COUNTY_SLUGS and cname not in seen:
                    seen.add(cname)
                    urls.append(f"{SITE_ORIGIN}/county/{cname}-county-ar")
    except Exception:
        pass
    return urls


def verify_key_live() -> bool:
    try:
        req = urllib.request.Request(
            KEY_LOCATION,
            headers={"User-Agent": "HeelerWeatherNetwork-IndexNow/1.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read(4096).decode("utf-8", errors="replace").strip()
            return resp.status == 200 and body == INDEXNOW_KEY
    except Exception:
        return False


def submit_indexnow(url_list: list[str], dry_run: bool = False) -> tuple[int, str]:
    deduped = list(dict.fromkeys(u for u in url_list if u.startswith(SITE_ORIGIN)))
    if not deduped:
        return 0, "no URLs to submit"
    if dry_run:
        return 200, f"dry-run ({len(deduped)} URLs)"
    payload = json.dumps(
        {
            "host": SITE_HOST,
            "key": INDEXNOW_KEY,
            "keyLocation": KEY_LOCATION,
            "urlList": deduped[:10000],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        INDEXNOW_ENDPOINT,
        data=payload,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "HeelerWeatherNetwork-IndexNow/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, resp.read(65536).decode("utf-8", errors="replace").strip() or "OK"
    except urllib.error.HTTPError as e:
        return e.code, e.read(65536).decode("utf-8", errors="replace").strip()


def write_status(status_code: int, message: str, count: int, mode: str) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        record = {
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "mode": mode,
            "status_code": status_code,
            "submitted_count": count,
            "message": message[:300],
            "key_location": KEY_LOCATION,
        }
        tmp = STATUS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, STATUS_FILE)
    except Exception as exc:
        print(f"[indexnow] status write warning: {exc}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description="Heeler Weather Network IndexNow Submitter")
    ap.add_argument("--full", action="store_true", help="Submit all URLs from live sitemap.xml")
    ap.add_argument("--dry-run", action="store_true", help="Preview submission without sending to IndexNow")
    args = ap.parse_args()

    if not args.dry_run and not verify_key_live():
        print(f"[indexnow] Key file not yet live at {KEY_LOCATION}; skipping submission.", file=sys.stderr)
        write_status(0, "Key file not yet live; skipped", 0, "skipped")
        return 0

    now_ct = dt.datetime.now(CT)
    try:
        sitemap_urls = fetch_sitemap_urls()
    except Exception as exc:
        print(f"[indexnow] Could not fetch sitemap.xml: {exc}", file=sys.stderr)
        sitemap_urls = list(CORE_URLS)

    # Full submission on explicit --full or Sunday morning; otherwise core + active alert counties + rotating 60 URLs
    is_full = args.full or (now_ct.weekday() == 6 and now_ct.hour < 12)
    if is_full:
        mode = "full"
        targets = list(dict.fromkeys(CORE_URLS + sitemap_urls))
    else:
        mode = "incremental"
        non_core = [u for u in sitemap_urls if u not in set(CORE_URLS)]
        slice_size = 60
        slot = (now_ct.timetuple().tm_yday * 2 + (1 if now_ct.hour >= 12 else 0)) % max(1, (len(non_core) + slice_size - 1) // slice_size)
        start = slot * slice_size
        batch = non_core[start : start + slice_size]
        alert_urls = fetch_active_alert_county_urls()
        targets = list(dict.fromkeys(CORE_URLS + alert_urls + batch))

    code, msg = submit_indexnow(targets, dry_run=args.dry_run)
    print(f"[indexnow] mode={mode} urls={len(targets)} http={code} msg={msg}")
    if not args.dry_run:
        write_status(code, msg, len(targets), mode)
    return 0 if code in (200, 202) else 1


if __name__ == "__main__":
    raise SystemExit(main())
