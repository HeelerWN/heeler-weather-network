# Heeler Weather Network — Complete Maintainer & AI Handoff Guide

> **Purpose:** Give this document to any future FOSS coding LLM (such as `qwen3.8:27b`, `qwen3.6:35b`, or `devstral-small-2:24b` via OpenCode / Roo Code / Cline / Aider) at the start of a session so it understands the entire system, hardware, architecture, design rules, caching guardrails, and GitHub release process without breaking anything.

---

## 1. Project Identity & Non-Negotiable Rules

- **Project Name:** Heeler Weather Network
- **Public Domain:** `https://heelerwn.com` (hosted behind Cloudflare Tunnel + optional Cloudflare Edge Worker)
- **Contact / Admin Email:** `admin@heelerwn.com` (Cloudflare Email Routing)
- **GitHub Repository:** `https://github.com/HeelerWN/heeler-weather-network` (Public, MIT License)
- **Desktop Releases URL:** `https://github.com/HeelerWN/heeler-weather-network/releases/latest`
- **PayPal Donate Button ID:** `W68MUXQBX9PRC` (`https://www.paypal.com/donate/?hosted_button_id=W68MUXQBX9PRC`) — **no** tracking `pixel.gif`.
- **Geographic Forecast Domain:** Entire State of Arkansas + 50-mile border buffer in all directions (`32.29°N–37.21°N`, `95.52°W–88.79°W`, covering bordering parts of MO, TN, MS, LA, TX, OK). Map location dots should only highlight Arkansas cities (no dots outside AR unless clicked).
- **100% FOSS & Open-Data Rule:** Every library, model, font, map tile, and weather feed inside the application MUST be Free & Open-Source Software or public-domain / open data. *(Explicit user exceptions outside the app: Cloudflare edge/tunnel hosting and NVIDIA Linux GPU drivers.)*
- **Zero-Tracker Policy:** Never add Google Analytics, Facebook Pixel, PayPal `pixel.gif`, or commercial ad/tracking scripts.
- **Independent Probabilistic Forecasting:** Never simply regurgitate a single website. Blend the 6-model Physics + AI hybrid (`NOAA GFS+HRRR`, `NOAA NBM 2.5km`, `ECMWF IFS`, `ECMWF AIFS AI`, `DWD ICON`, `CMC RDPS+GEM`) + 133-member ensembles (`IFS-ENS`, `AIFS-ENS`, `GEFS`), apply live ASOS bias correction + 30-day Arkansas verification calibration, and synthesize plain-English briefings with local FOSS Ollama (`gemma4:26b`).
- **Automatic NWS Failover:** If Ollama or Open-Meteo is offline or rate-limited, the system MUST stay 100% operational via zero-quota NOAA/NWS Direct Grid backup (`nws.rs`) and Tier-2 official NWS Failover (`api.weather.gov` + `edge-worker/`).
- **Life-Safety Rule:** Always preserve the disclaimer directing users to follow official National Weather Service warnings for tornadoes, flash floods, and life-safety decisions.

---

## 2. Host Hardware & Fedora 45 Environment

- **OS:** Fedora Linux 45 (KDE Plasma Desktop Edition, Wayland), rootless Podman + systemd user services (`Linger=yes`)
- **CPU / RAM:** AMD Ryzen 9 5900XT (16 cores / 32 threads), 62 GiB RAM
- **GPUs (3× NVIDIA Ada Lovelace, 36 GB nominal VRAM):**
  - **RTX 4080 (16 GB)** — headless compute
  - **RTX 4070 Ti (12 GB)** — headless compute
  - **RTX 4060 Ti (8 GB)** — drives KDE Plasma desktop + optional 3-GPU pool member
- **Workspace Path:** `/home/HeelerWN/Desktop/HeelerWN AI systm`
- **Toolchains:** Rust (`~/.cargo/bin`), Node.js + pnpm (`~/.local/bin`), Python venv (`backend/.venv/bin/python`), GitHub CLI (`gh`, logged in as `HeelerWN`).
- **Live Systemd User Services (`systemctl --user`):**
  - `ollama.service` — Hardened rootless Podman Quadlet (`127.0.0.1:11434`, `OLLAMA_LLM_LIBRARY=cuda_v12`, `OLLAMA_NO_CLOUD=1`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_CONTEXT_LENGTH=32768`, `OLLAMA_MAX_LOADED_MODELS=1`).
  - `heeler-weather.service` — Autonomous Rust Axum server (`127.0.0.1:8000`) serving both `/api/*` and the built React SPA (`frontend/dist`).
  - `cloudflared.service` — Optional Cloudflare Tunnel exposing `127.0.0.1:8000` to `https://heelerwn.com` (setup via `infra/scripts/setup-cloudflare-tunnel.sh`).
- **GPU Pool Switcher:**
  ```bash
  ./infra/scripts/switch-ollama-pool.sh status   # Inspect active pool, loaded model, VRAM
  ./infra/scripts/switch-ollama-pool.sh 2gpu     # RTX 4080 + 4070 Ti (~23.2 GiB usable, fastest)
  ./infra/scripts/switch-ollama-pool.sh 3gpu     # All 3 GPUs (~28.1 GiB usable, 1 GiB KDE margin)
  ```
- **Installed Ollama Models:** `gemma4:26b` (18.7 GB, primary weather briefing model), `qwen3.6:35b` (22.6 GB, fast MoE coding model), `qwen3.5:4b` (3.3 GB), `nomic-embed-text:latest` (0.3 GB).
- **One-Click KDE Desktop Launcher:** `/home/HeelerWN/Desktop/Heeler-Weather-Network.desktop` → runs `infra/scripts/launch-heeler-weather.sh` (Start, Status, Restart, Stop/Free GPU VRAM).

---

## 3. Complete Repository Map

### Rust Backend (`backend-rs/`)
- `Cargo.toml` — Axum 0.8, Tokio, Reqwest, Rusqlite (bundled SQLite), Tower-HTTP (CORS + gzip + static `ServeDir`), Chrono.
- `src/main.rs` — HTTP router, autonomous 24/7 background scheduler (15-min loop), shared SQLite-cached NWS/SPC helpers, `POST /api/feedback` (honeypot + 5/15m rate limit), loopback-only `GET /api/admin/feedback`.
- `src/config.rs` — Env vars (`HEELER_BIND_ADDR`, `HEELER_OLLAMA_URL`, `HEELER_PRIMARY_MODEL`, `HEELER_DONATION_URL`, `HEELER_NWS_USER_AGENT`), 42 Arkansas + border hub definitions, domain bounding box.
- `src/models.rs` — All JSON response structs (`HomeResponse`, `DailyForecast`, `HourlyForecast`, `AlertItem`, `PrecipMapResponse`, `SevereMapResponse`, `DroughtResponse`, `WildfireResponse`, `RiversResponse`, `StormReportsResponse`, `AirQualityResponse`, `VerificationScorecard`, `AboutResponse`).
- `src/cache.rs` — SQLite WAL store (`backend-rs/data/heeler_cache.db`) with 5 tables:
  1. `kv_cache` (TTL key-value store + stale fallback)
  2. `forecast_archive` (daily forecast snapshots)
  3. `verification_forecasts` (Day 1–3 forecasts for Heeler AI, NWS, and 6 models across 10 AR ASOS hubs)
  4. `verification_observations` (official IEM `AR_ASOS` daily High/Low/Precip observations)
  5. `feedback_submissions` (user suggestions & bug reports from the Feedback tab)
  6. `push_subscriptions` & `push_sent_log` (RFC 8291/8292 Web Push phone/browser subscribers & alert deduplication)
- `src/services/webpush.rs` — Pure-Rust RFC 8291 (`aes128gcm`) + RFC 8292 (VAPID ES256) Web Push engine; persistent P-256 keys stored at `backend-rs/data/vapid_keys.json` (`0600`, gitignored); 90-second autonomous severe-weather dispatcher (`GET /api/push/vapid-key`, `POST /api/push/subscribe`, `POST /api/push/unsubscribe`, `POST /api/push/test`).
- `src/services/ensemble.rs` — 6-model Physics+AI blend, 133-member ensemble IQR fusion, spatial precipitation & severe maps, **15-min Open-Meteo HTTP 429 circuit breaker (`om_rate_limit_cooldown:v1`)**, `0.15°` model-grid coordinate snapping.
- `src/services/nws.rs` — `resolve_point_location` (`0.05°` grid snap + 7-day SQLite cache), domain alerts with GeoJSON warning polygons & IBW tags, ASOS obs, WFO AFD, Tier-2 NWS failover, **zero-quota NOAA/NWS Direct Grid backup** (`fetch_nws_grid_as_ensemble` and `fetch_nws_spatial_precip_backup`).
- `src/services/solar.rs` — Pure-Rust NOAA astronomical Sunrise & Sunset calculator (exact US Central CST/CDT DST rules, zero API calls). Populates Current, all 36 Hourly cards, and all 7 Daily rows in both primary & failover paths.
- `src/services/ai_analyst.rs` — Local Ollama (`gemma4:26b`) meteorological briefing synthesis & health check.
- `src/services/spc.rs` — NOAA SPC Day 1 categorical/tornado/wind/hail GeoJSON fetching & ray-casting point lookup.
- `src/services/radar.rs` — Lists NEXRAD Level II scans from AWS S3 (`unidata-nexrad-level2`) and invokes `backend/radar_worker.py` (capped by 4-slot semaphore).
- `src/services/verification.rs` — 6-hourly IEM `AR_ASOS` observation ingestion + Day 1–3 forecast logging + rolling 30-day adaptive skill weighting.
- `src/services/extras.rs` — Live SPC Local Storm Reports CSV (`today_{torn,hail,wind}.csv`), NOAA NWPS River Flood Gauges (`api.water.noaa.gov`), Open-Meteo AQI (`0.2°` cell).
- `src/services/drought.rs` — U.S. Drought Monitor GeoJSON (`droughtmonitor.unl.edu`).
- `src/services/wildfire.rs` — Arkansas Forestry Division wildfire danger & county burn ban scraper.
- `src/services/history.rs` — "On This Day in Weather" (Arkansas-first via NWS Little Rock history, national fallback).
- `data/*.geojson` — Static GIS boundaries (`ar_domain.geojson`, `ar_counties.geojson`, `ar_buffer_counties.geojson`). *(Tracked in git; `heeler_cache.db*` and `radar_cache/` are gitignored.)*

### Python Radar Worker (`backend/`)
- `radar_worker.py` — Decodes raw NEXRAD Level II (`KLZK`, `KSRX`, `KNQA`, `KSHV`, `KSGF`, `KPAH`, `KDGX`) into **2048×2048 lossless 8-bit indexed-palette PNGs (`mode="P"` + `tRNS`)** (~115–415 KB, RadarScope-grade crispness, exact `cos(lat)` projection, 0°/360° wraparound fix, `_sr2_` cache key). Supports Base Reflectivity, Base Velocity, SRV, CC, ZDR, and Spectrum Width across elevation tilts.

### React / TypeScript Frontend (`frontend/`)
- `src/App.tsx` — Root shell, sticky NWS Warning Bar + Header + Tabs, `Dark | Medium | Light` theme toggle, **web-only `Desktop | Tablet | Phone` mode switcher** (automatically hidden inside Tauri desktop via `!isTauriDesktop()`), global 2-min `/api/alerts` poller, visibility-aware silent auto-refresh, URL query sync (`?loc=&lat=&lon=&tab=`), Tauri tray event listeners.
- `src/desktop.ts` — Zero-dependency Tauri v2 bridge (`window.__TAURI__`, default desktop server `https://heelerwn.com`, automatic `127.0.0.1:8000` dev fallback, hometown sync to Rust tray monitor, public share URL builder).
- `src/api.ts` — Typed `GET`/`POST` client + `resolveApiUrl()` (resolves relative `/api/radar/image/...` URLs against `https://heelerwn.com` inside the desktop app).
- `src/components/AlertBar.tsx` — Sticky expandable NWS Warning/Watch/Advisory banner.
- `src/components/LocationSearch.tsx` — Offline search across 140+ Arkansas/border towns & ZIPs (`src/data/arkansasPlaces.ts`), Favorites pinning, and GPS `Locate`.
- `src/components/ArkansasBaseMap.tsx` — Shared Leaflet map (`surfacePane`, `alertPane`, `countyPane`, fine zoom increments, `maxZoom: 13`, `detectRetina: true`, click-anywhere forecasting, live cursor range/bearing HUD).
- `src/components/LiveRadarPanel.tsx` — Single & Dual side-by-side NEXRAD radar, 3–16 frame loop, Full Window & Full Screen 24/7 monitor (`gap-1`, ultra-slim `117px` toolbar, tilt dropdown, wheel zoom), live NWS Warning Polygons, confirmed SPC Storm Reports, `25/50/100 mi` Range Rings, and optional Web Audio alert chime.
- `src/pages/HomePage.tsx` — Warm editorial hero card (Current temp, High/Low, **Sunrise & Sunset**, AQI pill, AI briefing, "On This Day in Weather"), **Hour-by-Hour Outlook** (placed **above** Radar; 3-col Phone / 4-col Tablet / horizontal Desktop strip; exact sunrise/sunset times on matching hour cards), **Live NEXRAD Radar**, and **7-Day Forecast** (explicit `LOW`/`HIGH` labels + **Sunrise & Sunset** on every row) + Severe Outlook summary.
- `src/pages/PrecipPage.tsx` — Full-map NWS-color continuous accumulation contours (Most Likely & Worst-Case across 1d/3d/7d and Rain/Snow/Ice/Sleet), live NOAA NWPS River Flood Gauges overlay & cards/table.
- `src/pages/SeverePage.tsx` — 0%–90% (5% step) Tornado, Damaging Wind, and Hail risk maps + optional SPC dashed contours + town arrival/end timing cards/table.
- `src/pages/DroughtPage.tsx` — U.S. Drought Monitor map.
- `src/pages/WildfirePage.tsx` — 75-county Arkansas Wildfire Risk & Burn Ban map + AQI bar.
- `src/pages/AboutPage.tsx` — About the Project, **PayPal Donate card (`W68MUXQBX9PRC`) positioned directly under About the Project**, Rolling 30-Day Arkansas Accuracy Scorecard (Heeler AI vs. NWS), **Phone & Tablet Home Screen Install Guide (iOS Safari + Android Chrome) & Lock-Screen Web Push Alerts** (`MobileInstallAndPushCard.tsx` + `public/sw.js`), Native Desktop App Linux & Windows download links (`releases/latest`), Data Sources, and Disclaimer.
- `src/pages/LearnPage.tsx` — Free Weather & Radar Guide (forecasts, watches vs. warnings & SPC 1–5 scale, all 6 radar products with light-silver `#eef2f6` bordered/labeled color scales, 4 real circled NOAA `KLZK` Arkansas radar examples **directly under** the radar explanations with lightbox zoom, searchable 29-term A–Z Glossary, and 12 verified free NOAA/NWS/NSSL/UCAR/FEMA links).
- `src/pages/FeedbackPage.tsx` — Suggestions & Feedback form (`POST /api/feedback`) with category pills, honeypot spam protection, and direct `admin@heelerwn.com` + GitHub Issues links.

### Native Desktop App (`desktop/` — Tauri v2, Rust)
- `package.json`, `src-tauri/Cargo.toml`, `src-tauri/tauri.conf.json` — **All 3 hold the app version** (must stay synchronized on releases!). `withGlobalTauri: true`, `frontendDist: "../../frontend/dist"`, identifier `com.heelerwn.desktop`.
- `src-tauri/src/lib.rs` — System tray (`Show`, `Open Live NEXRAD Radar`, `Check Severe Warnings Now`, `Send Test Warning Alert`, `Alert Scope`, `Server: heelerwn.com / Local Dev`, `Launch at Login`, `Quit`), close-to-tray behavior, single-instance lock, IPC commands.
- `src-tauri/src/monitor.rs` — 90-second background Rust severe warning monitor polling `{server_url}/api/alerts` with automatic direct failover to `https://api.weather.gov/alerts/active?area=AR`; fires native Linux (`libnotify`) & Windows Action Center notifications.
- `src-tauri/src/config.rs` — Persists server URL (default `https://heelerwn.com`), monitored hometown/county, and alert scope to OS app config dir (`desktop-config.json`).

### Cloudflare Edge & Infrastructure (`edge-worker/`, `infra/`, `.github/`)
- `edge-worker/src/index.ts` — Cloudflare Worker proxying to origin with full route-aware Edge Caching (90s–24h), `POST /api/feedback` passthrough, and automatic Cloudflare-edge NWS failover if home power/internet goes out.
- `.github/workflows/build-desktop.yml` — Builds Linux (`.rpm`, `.deb`, `.AppImage`) on `ubuntu-22.04` and Windows (`.exe`, `.msi`) on `windows-latest` on every `v*` tag push and publishes them automatically to GitHub Releases.
- `infra/scripts/` — `launch-heeler-weather.sh`, `build-desktop.sh`, `rebuild-heeler-weather.sh`, `switch-ollama-pool.sh`, `setup-cloudflare-tunnel.sh`, `view-feedback.sh`.

---

## 4. Critical UX & Efficiency Invariants (DO NOT BREAK)

1. **Tab Order:** `Home` → `Precipitation` → `Severe Weather` → `Drought` → `Wildfire & Burn Bans` → `About` → `Learn` → `Feedback`.
2. **Theme & Device Controls:** `Dark | Medium | Light` always visible. `Desktop | Tablet | Phone` shown **ONLY** in web browsers (`!isTauriDesktop()`) and **hidden** in the downloadable desktop app.
3. **Zero Side-Scrolling in Phone & Tablet Modes:** Never introduce `overflow-x-auto` containers that trigger horizontal scrollbars in `viewMode === 'phone'` or `viewMode === 'tablet'`. Use wrapped grids (`grid-cols-2`/`3`/`4`) and stacked cards for compact modes.
4. **Home Layout Order:** Hero Card → **Hour-by-Hour Outlook** → **Live NEXRAD Weather Radar** → **7-Day Forecast** + Severe Outlook.
5. **About Layout Order:** About the Project → **Support / Donate (PayPal `W68MUXQBX9PRC`)** immediately underneath → Accuracy Scorecard → Native Desktop App Downloads → Data Sources → Disclaimer.
6. **Learn Layout Order:** Part 1 Forecasts → Part 2 Advisories/Watches/Warnings & SPC 1–5 → Part 3 Radar Products (with `#eef2f6` light-silver bordered/labeled swatch boxes) followed **directly underneath** by the 4 circled real Arkansas radar photos → Part 4 A–Z Glossary → Part 5 Vetted Free Links.
7. **Rate-Limit & Anti-Ban Guardrails:**
   - Never bypass SQLite caches (`get_cached_domain_alerts`, `get_cached_obs`, `get_cached_afd`, `get_cached_spc_day1`) inside request handlers.
   - Keep `resolve_point_location` snapped to `0.05°` (7-day cache) and Open-Meteo snapped to `0.15°` (60m point / 3h spatial / 6h 133-member) with the 15-min HTTP 429 circuit breaker intact.
   - Never add a second `/api/alerts` poller on the frontend (`App.tsx` owns the single 2-minute poller and passes `liveAlerts` down).
   - Keep `/api/admin/feedback` strictly blocking proxied requests (`cf-connecting-ip`, `x-forwarded-for`, `x-real-ip`, `cf-ray` → `403`).

---

## 5. Build, Test & Restart Runbook (Local Fedora 45)

Always export toolchain paths when running from non-interactive shells:
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "/home/HeelerWN/Desktop/HeelerWN AI systm"
```

### A. Update Frontend Only (React / TypeScript / CSS)
```bash
cd frontend && pnpm build
# heeler-weather.service serves frontend/dist directly — no backend restart needed!
```

### B. Update Rust Backend (`backend-rs/`)
```bash
cd backend-rs
cargo test                  # Must pass all tests with 0 warnings
cargo build --release
systemctl --user restart heeler-weather.service
curl -fsS http://127.0.0.1:8000/api/health
```
*(If you changed `HomeResponse` fields and want immediate refresh of cached homes, clear `home:%` rows in `backend-rs/data/heeler_cache.db` before restarting.)*

### C. Test Desktop App Rust Code & Build Local Fedora Installers
```bash
cd desktop/src-tauri && cargo test
cd "/home/HeelerWN/Desktop/HeelerWN AI systm"
./infra/scripts/build-desktop.sh
```

### D. View User Suggestions & Feedback (Localhost Only)
```bash
./infra/scripts/view-feedback.sh
```

### E. Connect / Manage Cloudflare Tunnel (`https://heelerwn.com`)
```bash
./infra/scripts/setup-cloudflare-tunnel.sh <CLOUDFLARE_TUNNEL_TOKEN>
systemctl --user status cloudflared.service
```

---

## 6. How to Update GitHub & Publish a New Version of the App

### Normal Website / Backend Update (No New Desktop Installer Needed)
```bash
cd "/home/HeelerWN/Desktop/HeelerWN AI systm"
git status
git add -A
git commit -m "Describe your change clearly"
git push origin main
```

### Publishing a New Desktop App Release (Linux `.rpm`, `.deb`, `.AppImage` + Windows `.exe`, `.msi`)
Whenever you change `frontend/` or `desktop/` and want new downloadable Linux & Windows installers on GitHub Releases:

1. **Bump the version number in all 3 desktop files** (e.g., `1.0.2` → `1.0.3` or `1.1.0`):
   - `desktop/package.json` → `"version": "1.0.3"`
   - `desktop/src-tauri/Cargo.toml` → `version = "1.0.3"`
   - `desktop/src-tauri/tauri.conf.json` → `"version": "1.0.3"`
2. **Sync `desktop/src-tauri/Cargo.lock` and verify clean builds & tests:**
   ```bash
   export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
   cd "/home/HeelerWN/Desktop/HeelerWN AI systm"
   (cd frontend && pnpm build)
   (cd backend-rs && cargo test)
   (cd desktop/src-tauri && cargo update -w && cargo test)
   ```
3. **Commit, push `main`, and push the matching `vX.Y.Z` tag:**
   ```bash
   git add -A
   git commit -m "Release v1.0.3: <short summary of changes>"
   git push origin main
   git tag -a v1.0.3 -m "Heeler Weather Network v1.0.3 — <summary>"
   git push origin v1.0.3
   ```
4. **Watch the automated Windows + Linux build & verify the published release:**
   ```bash
   RUN_ID=$(gh run list --repo HeelerWN/heeler-weather-network --limit 1 --json databaseId --jq '.[0].databaseId')
   gh run watch "$RUN_ID" --repo HeelerWN/heeler-weather-network --exit-status
   gh release view v1.0.3 --repo HeelerWN/heeler-weather-network --json url,assets
   ```
   GitHub Actions automatically compiles all 5 installers (`.exe`, `.msi`, `.rpm`, `.deb`, `.AppImage`) in ~5–6 minutes and attaches them to `https://github.com/HeelerWN/heeler-weather-network/releases/latest` (which your website's **About** page download buttons link to automatically!).

---

## 7. Recommended Local FOSS Coding Model & Workflow for This Rig

- **Primary Coding Model (`3gpu` or `2gpu` pool):** **`qwen3.8:27b`** (Apache 2.0, ~18 GB Q4_K_M — fits in `2gpu` 23.2 GiB with 32K context, or in `3gpu` 28.1 GiB with 64K+ context using `OLLAMA_KV_CACHE_TYPE=q8_0`). Best overall Rust + TypeScript + Tauri accuracy.
- **Fast MoE Alternative (Already Installed!):** **`qwen3.6:35b`** (Apache 2.0, 22.6 GB, 3B active params — blazing fast streaming & frontend/multi-file edits in `3gpu` mode).
- **Compact Agentic Specialist:** **`devstral-small-2:24b`** (Apache 2.0, ~15 GB — great tool-calling precision with maximum KV-cache headroom even in `2gpu` mode).
- **Recommended 100% FOSS Coding Harnesses on Fedora 45:** **OpenCode** (MIT, CLI), **Roo Code / Cline** in **VSCodium** (Apache-2.0, GUI), or **Aider** (Apache-2.0, Git-native CLI) pointed at `http://127.0.0.1:11434`.
- **Important Note:** `heeler-weather.service` uses `gemma4:26b` on the same Ollama instance (`OLLAMA_MAX_LOADED_MODELS=1`). During a coding session, Ollama cleanly swaps models while cached forecasts (60m) and NWS failover keep `heelerwn.com` uninterrupted.
