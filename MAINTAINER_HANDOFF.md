# Heeler Weather Network — Complete Maintainer & AI Handoff Guide

> **Purpose:** Give this document (also synced live to `/home/HeelerWN/Desktop/HeelerWN-Maintainer-Guide.md`) to any future FOSS coding LLM (such as `qwen3.8:27b`, `qwen3.6:35b`, or `devstral-small-2:24b` via OpenCode / Roo Code / Cline / Aider) at the start of a session so it understands the entire live system, hardware, architecture, multi-tier failover, design rules, security boundaries, and GitHub release process without breaking anything.

---

## 1. Project Identity & Non-Negotiable Rules

- **Project Name:** Heeler Weather Network
- **Live Public Domains:** `https://heelerwn.com` and `https://www.heelerwn.com` (live via unified Cloudflare Worker + Static Assets `heeler-weather-edge-failover` auto-deployed from `main` → proxying `/api/*` with edge caching to Cloudflare Tunnel `https://origin.heelerwn.com` → `http://127.0.0.1:8000`, with automatic Cloudflare-edge live NWS/Mosaic failover during any home power or internet outage)
- **Contact / Admin Email:** `admin@heelerwn.com` (Cloudflare Email Routing)
- **GitHub Repository:** `https://github.com/HeelerWN/heeler-weather-network` (Public, MIT License)
- **Desktop Releases URL:** `https://github.com/HeelerWN/heeler-weather-network/releases/latest` (latest published release: `v1.0.16`)
- **PayPal Donate Button ID:** `W68MUXQBX9PRC` (`https://www.paypal.com/donate/?hosted_button_id=W68MUXQBX9PRC`, POST form) — **no** tracking `pixel.gif`.
- **Geographic Forecast Domain:** Entire State of Arkansas + 50-mile border buffer in all directions (`32.29°N–37.21°N`, `95.52°W–88.79°W`, covering bordering parts of MO, TN, MS, LA, TX, OK). Map location dots only highlight Arkansas cities (no dots outside AR unless clicked).
- **100% FOSS & Open-Data Rule:** Every library, model, font, map tile, push encryption crate, and weather feed inside the application MUST be Free & Open-Source Software or public-domain / open data. *(Explicit user exceptions outside the app: Cloudflare edge/tunnel/Access hosting and NVIDIA Linux GPU drivers.)*
- **Zero-Tracker Policy:** Never add Google Analytics, Facebook Pixel, PayPal `pixel.gif`, Firebase/OneSignal push SDKs, or commercial ad/tracking scripts.
- **Independent Probabilistic Forecasting:** Never simply regurgitate a single website. Blend the **8-model Physics + Dual-AI hybrid** (`NOAA GFS+HRRR`, `NOAA NBM 2.5km`, `NOAA AI-GFS`, `ECMWF IFS (Euro)`, `ECMWF AIFS (Euro AI)`, `UK Met Office 10km`, `DWD ICON`, `CMC RDPS+GEM`) + **182-to-203-member 4-center ensembles** (`51 Euro IFS-ENS`, `51 Euro AIFS-ENS`, `31 NOAA GEFS`, `31 NOAA AI-GEFS`, `21 CMC GEPS`, `18 UKMO ENS`), apply **4-year Arkansas Hourly & Multi-Hazard LightGBM ML-MOS v3 calibration** (321,141 AR hourly METARs + 1 km USGS DEM/CDI topography: daily High/Low, hourly Temp, hourly Dewpoint/RH, hourly Wind Gusts, and Winter Frozen/Ice precipitation type) + **Hours 1–10 real-time ground-truth bias nudging** + live 5-minute 110+ station ASOS/AWOS, 37 ARDOT RWIS, NOAA USCRN & 6-gate QC CWOP spatial interpolation + twice-daily live `KLZK`/`KSGF`/`KSHV` weather balloon soundings (RAOB) + 30-day Arkansas verification calibration, retrieve matching **51-chunk 6-WFO Arkansas Operational Meteorology RAG playbooks** + live Phase 3 0–2 hr AI NEXRAD radar nowcast motion/intensity signals (gated >=30 dBZ), and synthesize plain-English briefings with our custom Arkansas-trained local FOSS meteorologist LLM (**`heeler-met:14b-v3`** `Q8_0` primary, `gemma4:26b` Tier-2).
- **Multi-Tier Automatic Redundancy (Must Never Break):**
  - **Home & Precip Forecasts (4 tiers):** Open-Meteo 8-model Dual-AI + 182-member 4-center Ensembles (with wet-fraction PoP, live ASOS/ARDOT/CWOP High/Low anchoring, Hours 1–10 live bias nudging, and real daily snowfall) → Direct Zero-Quota NOAA/NWS Gridpoints (`api.weather.gov` + EPA Envirofacts UV) → Independent **MET Norway Global ECMWF** (`api.met.no`) → **24-hour Stale SQLite Cache**.
  - **Air Quality (2 tiers, zero-quota primary):** Official **U.S. EPA AirNow / Arkansas DEQ** public S3 feed (`reportingarea.dat`, Primary) → Open-Meteo CAMS AQI (Tier-2 Backup).
  - **Severe Storm Environment (3 tiers, zero-quota primary):** Official **NOAA/NCEP GFS 0.25° & RAP 13km via UCAR/NSF THREDDS** (`CAPE`, `0–1/0–3 km` Storm-Relative Helicity + HSLC detection, `0°C` Freezing Level with live `KLZK` RAOB balloon fallback & AI sounding injection, Surface Wind Gusts, Primary) + **Native 3 km NOAA REFS (14-Member Storm-Scale Ensemble GRIB2 via NOMADS `.grib2.idx` byte-range)** for Arkansas 2–5 km Updraft Helicity supercell corridors (`MXUPHL >25/>75/>150`), Official Flash Flood & Intense Rainfall Index (`FFRI/PPFFG`), Localized Probability-Matched Mean (`LPMM`) QPF, >50 dBZ cores & heavy rain/snow bands → Open-Meteo Multi-Model (Tier-2 Backup) → Direct NOAA SPC Day 1–3 Polygons (Tier-3 Backup).
  - **Local AI LLM Chain (5 tiers):** **`heeler-met:14b-v3`** (custom QLoRA-trained Arkansas Meteorologist LLM on `Qwen2.5-14B-Instruct` Apache 2.0, `15.7 GB Q8_0` near-lossless precision) → `gemma4:26b` → `qwen3.6:35b` → `qwen3.5:4b` (with 5-min per-model crash cooldown + 2-min `heeler-ollama-watchdog.timer`) → Live NWS (or MET Norway ECMWF if NWS is also down) failover when Ollama itself is offline.
  - **Severe Weather Alerts (2 tiers):** NOAA/NWS Alerts API (`api.weather.gov/alerts/active`) → **Iowa Environmental Mesonet (IEM) Live Storm-Based Warnings** (`mesonet.agron.iastate.edu/geojson/sbw.geojson`) so Warning Bar, Desktop Tray alerts, and Phone Web Push keep firing during NWS API outages.
- **Life-Safety Rule:** Always preserve the disclaimer directing users to follow official National Weather Service warnings for tornadoes, flash floods, and life-safety decisions.

---

## 2. Host Hardware & Fedora 45 Environment

- **OS:** Fedora Linux 45 (KDE Plasma Desktop Edition, Wayland), rootless Podman + systemd user services (`Linger=yes`, auto-start on boot)
- **CPU / RAM:** AMD Ryzen 9 5900XT (16 cores / 32 threads), 62 GiB RAM, Corsair digital PSU (`corsairpsu` hwmon telemetry)
- **GPUs (3× NVIDIA Ada Lovelace, 36 GB nominal VRAM):**
  - **RTX 4080 (16 GB, `0000:0b:00.0`, `boot_vga=1`)** — motherboard primary boot/HDMI display GPU + primary Ollama compute (~2.9 GB VRAM remains free even with `gemma4:26b` + KDE running)
  - **RTX 4070 Ti (12 GB, `0000:0c:00.0`)** — headless Ollama compute
  - **RTX 4060 Ti (8 GB, `0000:03:00.0`)** — headless spare / optional 3-GPU pool member
- **Workspace Path:** `/home/HeelerWN/Desktop/HeelerWN AI systm`
- **Storage Layout (2 TB WD_BLACK NVMe `/dev/nvme0n1`, Legacy BIOS GPT):**
  - `nvme0n1p1` (`466 GiB` Btrfs `/`, `compress=zstd:1`) — Fedora 45 OS & source repo (~415 GB free).
  - `nvme0n1p2` (`48 MiB` `BIOS boot`) — GRUB2 Legacy BIOS bootloader (**do not delete or overwrite**).
  - `nvme0n1p3` (`1.4 TiB` Btrfs `HeelerData`, auto-mounted at **`/mnt/heeler-data`** with `compress=zstd:1,noatime,nofail`, ~1.26 TB free) — holds all heavy AI & Heeler Weather data:
    - **`/mnt/heeler-data/ollama`** — Ollama LLM model store (bind-mounted `:z` to `/root/.ollama` in `ollama.container` & `infra/quadlets/ollama*.container`, with `RequiresMountsFor=/mnt/heeler-data`).
    - **`/mnt/heeler-data/cache/huggingface`** — HuggingFace base model cache (symlinked from `~/.cache/huggingface`).
    - **`/mnt/heeler-data/heeler-weather/training/{models,output,data}`** — QLoRA/ML weights, outputs & datasets (symlinked from `training/{models,output,data}`, gitignored).
    - **`/mnt/heeler-data/heeler-weather/data`** — Active `HEELER_DATA_DIR` for `heeler-weather.service`, `heeler-ai-monitor.service`, and `build_meteorology_rag.py` (`heeler_cache.db`, `meteorology_rag.db`, `radar_cache/`, `vapid_keys.json`, plus symlinks to the 9 git-tracked static GeoJSON/DEM/MOS/Microclimate/Nowcast/playbook files in `backend-rs/data/`).
- **Toolchains:** Rust (`~/.cargo/bin`), Node.js + pnpm (`~/.local/bin`), Python venv (`backend/.venv/bin/python`), GitHub CLI (`gh`, logged in as `HeelerWN`).
- **Live Systemd User Services (`systemctl --user`, all enabled & auto-start on boot):**
  - `ollama.service` — Hardened rootless Podman Quadlet (`127.0.0.1:11434`, `OLLAMA_LLM_LIBRARY=cuda_v12`, `OLLAMA_NO_CLOUD=1`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_CONTEXT_LENGTH=32768`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=24h`).
  - `heeler-weather.service` — Autonomous Rust Axum server (`127.0.0.1:8000`) serving `/api/*`, `/sw.js` (no-cache), and the built React SPA (`frontend/dist`).
  - `cloudflared.service` — Rootless Cloudflare Zero-Trust Tunnel (`heeler-weather`, token stored strictly locally at `~/.config/heeler-weather/cloudflared.env`, `chmod 600`) routing `https://origin.heelerwn.com` → `127.0.0.1:8000` (backend origin for the live Cloudflare Worker `heeler-weather-edge-failover`), and private `https://monitor.heelerwn.com` → `127.0.0.1:8787` (protected by Cloudflare Zero Trust Access). *(Public `heelerwn.com` & `www.heelerwn.com` are Custom Domains on `heeler-weather-edge-failover`, not directly on the Tunnel.)*
  - `heeler-ai-monitor.service` — **Strictly local-only / gitignored** Python 3 stdlib hardware, Ollama, GPU/CPU/PSU, **Phone View / Desktop View** toggle (auto-enables on narrow screens), **Critical-Only Web Push Watchdog** (30s background daemon + autonomous 5-min upstream probing + PWA `/manifest.json` & `/monitor-sw.js`, delivers RFC 8291/8292 encrypted pushes via `heeler-weather-backend --send-push` using persistent VAPID keys even if `heeler-weather.service` is down; alerts strictly on sustained CRITICAL failures — service down, `heelerwn.com` unreachable, `/mnt/heeler-data` unmounted, GPU drop/overheat ≥86°C, disk ≥92%, RAM ≥95%, NWS failover, dual-tier upstream outage — plus RESOLVED notices; ignores routine WARN/error log noise; CSRF-protected POST routes; subscriptions saved strictly locally at `~/.config/heeler-weather/monitor_push_subs.json` `chmod 600`), **Custom Arkansas AI Weather Model Suite (Phases 1–3)** card, **Live Website & App Traffic (Zero-Tracker)** card, **Arkansas Ground-Truth Mesh & 6-Gate CWOP QC** mini-card (live FAA ASOS count, CWOP catalog/active counts, NOAA USCRN Batesville temp, and 30-min pass/reject gate pills read from `cwop_qc_audit:v1:*`), upstream source health (**20 primary+backup probes** including NOAA MRMS 1km RALA, NOAA REFS 3km NOMADS, NOAA CPC Long Range & dynamic-year NOAA USCRN Batesville with 2 retries), and live ANSI-stripped log monitor (`127.0.0.1:8787`; verifies Cloudflare Access JWT + owner email allowlist for remote `monitor.heelerwn.com` access, blocks remote shutdown).
  - `heeler-ollama-watchdog.timer` — 2-minute systemd user watchdog that auto-restarts `ollama.service` if `llama-server` crashes or becomes unresponsive. *(Kernel also boots with `pcie_aspm=off` and `nvidia-persistenced` enabled for 24/7 multi-GPU stability.)*
- **GPU Pool Switcher:**
  ```bash
  ./infra/scripts/switch-ollama-pool.sh status   # Inspect active pool, loaded model, VRAM
  ./infra/scripts/switch-ollama-pool.sh 2gpu     # RTX 4080 + 4070 Ti (~23.2 GiB usable, fastest)
  ./infra/scripts/switch-ollama-pool.sh 3gpu     # All 3 GPUs (~28.1 GiB usable)
  ```
- **Installed Ollama Models:** **`heeler-met:14b-v3`** (15.7 GB `Q8_0`, custom QLoRA fine-tuned Arkansas Meteorologist primary model trained on all 6 bordering AR WFO AFDs LZK/TSA/MEG/SHV/JAN/SGF, WPC Flash-Flood MPDs, SPC MDs, NOAA CPC Extended Discussions & observed KLZK/KSGF/KSHV RAOB soundings), **`qwen3.8:27b`** (17.7 GB, Apache 2.0, primary local full-stack coding maintainer), `gemma4:26b` (18.7 GB, Tier-2 weather backup), `qwen3.6:35b` (22.6 GB, Tier-3 weather backup + fast MoE coding alternative), `qwen3.5:4b` (3.3 GB, Tier-4 ultra-fast backup), `nomic-embed-text:latest` (0.3 GB, used to build the local Meteorology RAG store).
- **KDE Desktop Shortcuts:**
  - `/home/HeelerWN/Desktop/Heeler-Weather-Network.desktop` → runs `infra/scripts/launch-heeler-weather.sh` (Start, Status, Restart, Stop/Free GPU VRAM).
  - `/home/HeelerWN/Desktop/Heeler-AI-Monitor.desktop` → opens the local-only AI/GPU/CPU/Upstream monitor window (`infra/scripts/launch-ai-monitor.sh`, gitignored).
  - `/home/HeelerWN/Desktop/HeelerWN-Maintainer-Guide.md` → live symlink to this `MAINTAINER_HANDOFF.md`.

---

## 3. Complete Repository Map

### Rust Backend (`backend-rs/`)
- `Cargo.toml` — Axum 0.8, Tokio, Reqwest, Rusqlite (bundled SQLite), Tower-HTTP (CORS + gzip + static `ServeDir`), Chrono, plus pure-Rust RustCrypto Web Push crates (`p256`, `aes-gcm`, `hkdf`, `sha2`, `base64`, `rand_core`).
- `src/main.rs` — HTTP router, standalone one-shot `--send-push` CLI mode (RFC 8291/8292 Web Push sender used by the local monitor even if the HTTP server is down), explicit `/sw.js` route with `Cache-Control: no-cache, no-store, must-revalidate`, autonomous 24/7 background scheduler (15-min loop), **5-minute live ASOS/AWOS mesh & hub refresher (`spawn_live_obs_refresher`)**, **zero-quota live 5-minute observation & alert overlay (`refresh_live_current_conditions`) on cached `/api/home` responses**, 90-second autonomous Web Push dispatcher, 3-tier weather model orchestration, shared SQLite-cached NWS/SPC helpers, `POST /api/feedback` (honeypot + 5/15m rate limit), loopback-only `GET /api/admin/feedback`, **zero-tracker in-memory live presence (`POST /api/ping`) & loopback-only `GET /api/admin/traffic`** (RAM-only anonymous active/15m/60m/daily visitor counts, zero cookies/IPs/disk logs), and Web Push endpoints (`GET /api/push/vapid-key`, `POST /api/push/{subscribe,unsubscribe,test}`).
- `src/config.rs` — Env vars (`HEELER_BIND_ADDR`, `HEELER_OLLAMA_URL`, `HEELER_PRIMARY_MODEL`, `HEELER_FALLBACK_MODELS`, `HEELER_DONATION_URL`, `HEELER_NWS_USER_AGENT`), `model_failover_chain()`, 42 Arkansas + border hub definitions, domain bounding box.
- `src/models.rs` — All JSON response structs (`HomeResponse`, `DailyForecast`, `HourlyForecast`, `AlertItem`, `PrecipMapResponse`, `SevereMapResponse`, `DroughtResponse`, `WildfireResponse`, `RiversResponse`, `StormReportsResponse`, `AirQualityResponse`, `VerificationScorecard`, `AboutResponse`).
- `src/cache.rs` — SQLite WAL store (`$HEELER_DATA_DIR/heeler_cache.db`, live at `/mnt/heeler-data/heeler-weather/data/heeler_cache.db`, **24-hour stale fallback retention** in `maintain()`) with **8 tables**:
  1. `kv_cache` (TTL key-value store + 24h stale fallback)
  2. `forecast_archive` (daily forecast snapshots)
  3. `verification_forecasts` (Day 1–3 forecasts for Heeler AI, NWS, and all 8 models across 10 AR ASOS hubs, plus Days 8–14 Long Range consensus)
  4. `verification_observations` (official IEM `AR_ASOS` daily High/Low/Precip observations)
  5. `feedback_submissions` (user suggestions & bug reports from the Feedback tab)
  6. `push_subscriptions` (RFC 8291/8292 Web Push device endpoints, keys, county, alert scope)
  7. `push_sent_log` (per-alert + per-device deduplication)
  8. `traffic_daily` (last 30 days of **anonymous aggregate-only daily integer totals** — date, unique count, peak, pings, per-device counts — so today's stats survive restarts with zero IPs, cookies, or session IDs stored on disk)
- `src/services/webpush.rs` — Pure-Rust RFC 8291 (`aes128gcm`) + RFC 8292 (VAPID ES256) Web Push engine; persistent P-256 keys stored at `$HEELER_DATA_DIR/vapid_keys.json` (`0600`, gitignored; live at `/mnt/heeler-data/heeler-weather/data/vapid_keys.json`); works with iOS 16.4+ Home Screen Safari (`web.push.apple.com`), Android Chrome (FCM), and Firefox Autopush; auto-prunes `404`/`410` Gone subscriptions.
- `src/services/rate_limit.rs` — Unified per-provider HTTP 429 circuit breaker honoring exact `Retry-After` headers (both delta-seconds and RFC 2822 HTTP-date) persisted to SQLite `kv_cache` across all upstream providers (`open_meteo`, `open_meteo_aqi`, `met_no`, `nws`, `spc`, `wpc_ero`, `ucar_thredds`, `epa_airnow`, `epa_uv`, `nwps`, `iem`, `drought`, `wildfire`, `nexrad`, `nws_history`).
- `src/services/ensemble.rs` — **8-model Physics+Dual-AI blend** (`NOAA GFS+HRRR`, `NBM 2.5km`, `NOAA AI-GFS`, `ECMWF IFS`, `ECMWF AIFS`, `UKMO 10km`, `DWD ICON`, `CMC RDPS+GEM`), **182-member 4-center ensemble** IQR + wet-fraction PoP + real snowfall + live ASOS Today High/Low anchoring, official NOAA Wind Chill / Rothfusz Heat Index / Magnus Dewpoint, **UCAR/NSF THREDDS NOAA GFS 0.25° Primary Severe Environment (`fetch_ucar_gfs_domain_severe`)**, spatial precipitation & severe maps, `0.15°` model-grid snapping, **Retry-After Open-Meteo circuit breaker**, and **Tier-3 independent MET Norway ECMWF backup (`fetch_met_no_backup_ensemble`, 30m cached)**.
- `src/services/nws.rs` — `resolve_point_location` (`0.05°` grid snap + 7-day SQLite cache + exact closest NWS `observationStations` lookup), **5-minute 110+ station Arkansas & 6-border-state FAA ASOS/AWOS mesh (`fetch_domain_station_mesh`, 90-min stale QC)** + **paginated audited Arkansas non-airport weather station catalog (`fetch_ar_citizen_station_catalog`, `ar_citizen_station_catalog:v2`, 7d cached — 37 official ARDOT RWIS highway stations `ARD##` + 69 CWOP `[C-G]####` + verified Ozark RAWS `AV###`/`TT###`, filtering out 180 `*A4` river gauges, `UP*` dewpoint-less sensors & 404 COOP/APRS/A#### IDs) & on-demand 10m-cached `/observations?limit=5` fetcher (`fetch_nws_station_recent_valid_obs`, recovering valid temp+dewpoint packets even when intermediate CWOP/ARDOT `qualityControl: 'Z'` rain-only packets have null temp, 18 mi / 4 nearest) guarded by strict 6-gate automated QC (`qc_validate_citizen_obs_reason`: freshness ≤60m, mandatory dewpoint completeness, daytime `+6.0/-6.5°F` sun-bake vs nighttime `+8.5/-7.5°F` inversion FAA buddy check, dewpoint buddy `<=9.0°F`, cross-model double-lock, ≤45% combined CWOP weight cap with 100% FAA-only wind isolation, and 30-min SQLite audit keys `cwop_qc_audit:v1:<ID>` for the local monitor)** + **NOAA NCEI USCRN Batesville 5-min research station (`fetch_uscrn_batesville_obs`, <1 KB HTTP Range tail)** + **graduated spatial interpolation & FAA 3-knot calm-sensor wind recovery (`synthesize_spatial_obs`: direct FAA ≤4 mi with single-airport outlier guard, smooth multi-station + QC ARDOT/CWOP/USCRN + 0→20% 2.5km terrain blend 4–15 mi, rural IDW + 20→45% terrain >15 mi)**, domain alerts with GeoJSON warning polygons & IBW tags + **automatic IEM Storm-Based Warnings mirror (`fetch_iem_sbw_backup_alerts`)** if `api.weather.gov` is down, ASOS obs with IEM freshness fallback, WFO AFD, Tier-2 NWS failover, and **zero-quota NOAA/NWS Direct Grid backup** (`fetch_nws_grid_as_ensemble` with EPA UV and `fetch_nws_spatial_precip_backup`).
- `src/services/solar.rs` — Pure-Rust NOAA astronomical Sunrise & Sunset calculator (exact US Central CST/CDT DST rules, zero API calls). Populates Current, all 36 Hourly cards, and all 7 Daily rows in all primary & backup paths.
- `src/services/ai_analyst.rs` — Local Ollama meteorological briefing synthesis walking `cfg.model_failover_chain()` (`heeler-met:14b-v3` → `gemma4:26b` → `qwen3.6:35b` → `qwen3.5:4b`) with 5-minute failed-model cooldown, live Arkansas Central Time full weekday+date+daypart prompting (`arkansas_time_context`, `temperature: 0.15`, strict anti-hallucination grounding rules preventing phantom weekdays/fronts/showers), injected **51-chunk 6-WFO Arkansas Meteorology RAG playbooks** + live observed **`KLZK`/`KSGF`/`KSHV` RAOB balloon sounding** + active **3 km NOAA REFS storm-scale signals** + live **Phase 3 0–2 hr AI NEXRAD Radar Nowcast** motion/core/rain notes (auto-gated >=30 dBZ across Home, 1-Day Precip, and Day 1 Severe briefings), `num_predict=640`, & health check.
- `src/services/raob.rs` — Twice-daily **Live Observed Weather Balloon Sounding Engine (`KLZK`, `KSGF`, `KSHV` RAOB)** via Iowa Mesonet (`/json/raob.py`, 3h cached): computes real observed 850mb/925mb temps, freezing-rain warm-nose detection, 700–500mb lapse rate, 0°C freezing level AGL, 0–1/0–6 km bulk vector wind shear, integrated PWAT, and surface capping/nocturnal inversion strength.
- `src/services/rag.rs` — **Level 1 Arkansas Operational Meteorology & AFD RAG Engine**; loads `data/meteorology_rag.db` (**51** `nomic-embed-text` embedded chunks: 39 curated Arkansas short-range, 3 km NOAA REFS storm-scale, Phase 3 0–2 hr AI NEXRAD nowcast, 6-WFO regional, RAOB sounding, nocturnal thermal belt & extended/teleconnection playbooks + 12 live 6-WFO AFDs) or git-tracked `data/meteorology_playbooks.json` once into memory and retrieves top playbooks in `< 0.05 ms` with zero Ollama VRAM swapping.
- `src/services/nowcast.rs` — **Phase 3 Heeler AI 0–2 Hour Arkansas NEXRAD Storm Nowcaster (`GET /api/radar/nowcast`)**; invokes `backend/nowcast_worker.py` (`training/.venv/bin/python`, ~78 ms CPU inference, 0 MB GPU VRAM, 1-slot semaphore, 45s `kill_on_drop(true)` timeout, 8-min SQLite cache `ar_radar_nowcast:v1` + bounded 60-min stale fallback + autonomous scheduler pre-warm) fetching 4 live 15-min NOAA MRMS 1 km `RALA` scans (with IEM `N0Q` fallback), running `ArkansasRadarNowcastNet` (`/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v1.pt`, 2.77M-param semi-Lagrangian optical-flow warp + residual UNet trained on 42 real 2023–2026 AR storm outbreaks on RTX 4060 Ti; verified on 6 unseen 2025–2026 outbreaks beating classical optical flow: CSI≥20 `0.525→0.633` `+20.6%`, CSI≥35 `0.228→0.287` `+25.9%`, CSI≥45 `0.050→0.096` `+91%`, Wet MAE `12.48→9.64 dBZ`), and rendering 9 Web-Mercator transparent NWS PNGs (`Now`..`+120m`) served via `/api/radar/image/nowcast_*.png`.
- `src/services/microclimate.rs` — **Phase 2 Pure-Rust Arkansas Neural-Kernel 3D Anisotropic Terrain Kriging Engine**; loads `data/ar_microclimate_net.json` (trained by `training/scripts/train_spatial_microclimate.py` on RTX 4060 Ti across **487,433** 3-year hourly observations from 40 Arkansas ASOS/AWOS stations + 1 km USGS 3DEP DEM; compact 831-parameter atmospheric-regime hyper-network predicting Matérn-3/2 3D along/cross-wind, elevation, CDI, and TPI covariance + nugget + exact `7×7` convex Ordinary Kriging solve in `<25 µs`; verified on 8 completely unseen Arkansas stations with `0.60` blend beating both raw IDW and IDW+Topo on MAE & RMSE: 3-yr unseen Temp `2.087→1.976→1.922°F` MAE / `2.722→2.627°F` RMSE, Double-Unseen Year `2.093→1.989→1.973°F`, Dewpoint `2.071→1.948°F` 3-yr & `1.842→1.771°F` unseen yr; bit-exact `<1e-3°F` PyTorch parity verified in `cargo test`).
- `src/services/ml_mos.rs` — **Phase 1 Pure-Rust Arkansas Hourly & Multi-Hazard LightGBM ML-MOS v3 Engine**; loads `data/ml_mos_arkansas.json` (trained by `training/scripts/train_ml_mos_v3.py` on **321,141** 4-year zero-quota IEM `AR_ASOS` Routine+SPECI METARs + 720,192 NOAA `NBS`/`GFS` MOS rows + exact 1 km USGS 3DEP DEM elevation & 2.2 km Cold-Drainage Index `cdi_ft` across 12 AR hubs; strict chronological unseen holdout `> 2025-12-15` beating official NOAA NBM across **7 of 8 heads**: Daily High MAE `2.54→2.29°F` vs NBM `2.47°F`, Daily Low MAE `3.47→2.86°F` vs NBM `3.58°F`, Hourly Temp MAE `2.44→2.19°F` vs NBM `2.40°F`, Hourly Dewpoint MAE `2.28→2.03°F` vs NBM `2.14°F`, Hourly Wind Gust MAE `6.56→3.93 mph` `-40%` with convective safety floor, Winter Frozen vs. Rain Brier `0.0725→0.0199` `-73%`, Winter Ice vs. Snow Brier `0.1053→0.0835` `-21%`; Daily Wet-Day PoP stays disabled by zero-placebo gate) and runs sub-millisecond inference inside `ensemble.rs`.
- `src/services/long_range.rs` — **Days 8–14 Extended Pattern Outlook Engine (`GET /api/long-range`, cached 6 hours per global cycle)** combining the **203-member 4-center Dual-AI grand ensemble** (51 ECMWF IFS + 51 ECMWF AIFS + 31 NOAA GEFS + 31 NOAA AI-GEFS + 21 Canadian CMC GEPS + 18 UKMO ENS with skill-balanced 42%/30%/14%/14% center consensus), **live NOAA CPC GEFS 14-day AO/NAO/PNA teleconnection forecasts**, **automatic Days 8–14 verification logging (`heeler_long_range_154m`)** into `verification_forecasts`, regional 500mb/850mb upper-air synoptic grid (Open-Meteo GFS + zero-quota UCAR THREDDS GFS backup), official NOAA CPC 8–14 Day overlay URLs, automatic Holiday & Major Event spotlight detector (Christmas, Thanksgiving, Easter, 4th of July, etc.), 6-hour run-to-run trend comparator (`long_range_prev`), and `heeler-met:14b-v3` AI briefing synthesis.
- `src/services/topo.rs` & `data/ar_dem_grid.bin` — **100% Offline Topographic Elevation & Cold-Air Drainage (TPI) Microclimate Engine** (zero runtime API calls, `< 1 µs` bilinear lookup from the embedded 690 KB public-domain 1 km USGS 3DEP/SRTM DEM grid built via `infra/scripts/build-ar-dem.py` across Arkansas + 50-mile buffer). Computes the **live measured Arkansas vertical lapse rate (`°F / 1,000 ft`)** directly from the 5-min 110+ station FAA mesh (capturing both daytime cooling up Ozark/Ouachita mountains and nighttime/morning thermal-belt inversions where foothill ridges stay warmer than calm valley floors) plus an 8-point **Cold-Drainage Index (`CDI`)** separating enclosed cold hollows from draining slopes/ridges, plugged directly into `synthesize_spatial_obs_with_topo`.
- `src/services/spc.rs` — NOAA SPC **Day 1, Day 2, and Day 3** categorical/tornado/wind/hail/combined-prob GeoJSON fetching, ray-casting point lookup + Hatched Significant Severe detection, live **SPC Mesoscale Discussions (`spcmdrss.xml` + `LAT...LON` polygon parsing)**, **SPC Day 1–2 Fire Weather Outlooks (`GET /api/fire-weather`)**, **NOAA WPC Day 1–3 Excessive Rainfall Outlook (`GET /api/ero`)**, and **NOAA WPC Day 1–3 Winter Storm Severity Index (`GET /api/wssi`)**.
- `src/services/radar.rs` — Pure-Rust AWS S3 listing for NEXRAD Level II (`unidata-nexrad-level2`) and `backend/radar_worker.py` invocation (capped by 4-slot semaphore + 45s `kill_on_drop` timeout).
- `src/services/refs.rs` & `backend/refs_worker.py` — **Native 3 km NOAA REFS (14-Member Storm-Scale Ensemble — Operational HREF Successor)** via NOMADS `.grib2.idx` byte-range extraction + `eccodes`/`numpy`/`PIL` (3h SQLite cache `noaa_refs_3km:v1`, 1-slot semaphore, 75s `kill_on_drop` timeout, pre-warmed by the autonomous scheduler). Extracts Day 1 (0–24h) & Day 2 (24–48h) Arkansas 2–5 km Updraft Helicity (`MXUPHL >25/>75/>150`), Flash Flood Guidance exceedance (`FFRI/PPFFG` + 10/100-yr ARI), 24h `LPMM` QPF, >1"/2"/3"/5" rain & >1"/3"/6" snow bands, >50 dBZ cores, Lightning, CAPE & 0–3 km Helicity; renders crisp Web-Mercator 3 km PNG overlays into `radar_cache/images/refs_*.png` served via `/api/radar/image/{filename}` and feeds active storm-scale signals directly into Severe, Precip, Home UI & `heeler-met:14b-v3` briefings (`GET /api/refs`).
- `src/services/verification.rs` — 6-hourly IEM `AR_ASOS` observation ingestion + Day 1–3 forecast logging (with automatic retry after Open-Meteo cooldowns) + rolling 30-day adaptive skill weighting.
- `src/services/extras.rs` — Live SPC Local Storm Reports CSV (`today_{torn,hail,wind}.csv`), NOAA NWPS River Flood Gauges (`api.water.noaa.gov`), **EPA AirNow / Arkansas DEQ Primary US AQI** (with Open-Meteo AQI Tier-2 backup), and **U.S. EPA Envirofacts Hourly UV** (with astronomical clear-sky solar fallback).
- `src/services/drought.rs` — U.S. Drought Monitor GeoJSON (`droughtmonitor.unl.edu`).
- `src/services/wildfire.rs` — Arkansas Forestry Division wildfire danger & county burn ban scraper (`mip.agri.arkansas.gov/agtools/Forestry/Fire_Info`).
- `src/services/history.rs` — "On This Day in Weather" (Arkansas-first via NWS Little Rock history, national fallback).
- `data/*.geojson`, `data/ar_dem_grid.bin`, `data/meteorology_playbooks.json`, `data/ml_mos_arkansas.json`, `data/ar_microclimate_net.json`, `data/ar_nowcast_metrics.json` — All 9 git-tracked static GIS boundaries, 1 km DEM grid, curated Arkansas playbooks, and verified ML/AI model weights/metrics. *(Tracked in git; `heeler_cache.db*`, `meteorology_rag.db*`, `radar_cache/`, and `vapid_keys.json` are gitignored.)*

### Reproducible Local ML & LLM Training Pipeline (`training/scripts/`)
- `training/scripts/build_meteorology_rag.py` — Rebuilds `backend-rs/data/meteorology_playbooks.json` & embeds curated Arkansas playbooks + live NWS AFD excerpts via Ollama `nomic-embed-text` into `backend-rs/data/meteorology_rag.db`.
- `training/scripts/build_ar_radar_dataset.py` & `training/scripts/train_radar_nowcaster.py` — Phase 3 zero-quota AWS Open Data NOAA MRMS `RALA` 42-outbreak Arkansas radar curator (~4,032 scans) & PyTorch CUDA trainer for `ArkansasRadarNowcastNet` (runs on idle RTX 4060 Ti `cuda:2`, saves checkpoint to `/mnt/heeler-data/heeler-weather/training/models/ar_radar_nowcast_v1.pt` + unseen-outbreak benchmark to `backend-rs/data/ar_nowcast_metrics.json`).
- `training/scripts/train_spatial_microclimate.py` — Phase 2 zero-quota 3-year 43-station Arkansas ASOS/AWOS PyTorch CUDA trainer for `ArkansasNeuralKrigingNet` (runs on idle RTX 4060 Ti `cuda:2`, double-unseen 8-station validation gate, exports pure-Rust weights to `backend-rs/data/ar_microclimate_net.json`).
- `training/scripts/train_ml_mos_v3.py` — Phase 1 zero-quota 4-year IEM `AR_ASOS` hourly Routine+SPECI METAR + NOAA `NBS`/`GFS` MOS + 1 km USGS DEM/CDI trainer (LightGBM, strict chronological unseen holdout gate across 8 daily/hourly/winter heads, exports pure-JSON trees to `backend-rs/data/ml_mos_arkansas.json`; legacy daily v2 trainer retained at `train_ml_mos.py`).
- `training/scripts/build_qlora_dataset.py` & `training/scripts/train_qlora_meteorologist.py` — Collects seasonal AFDs across all 6 bordering Arkansas WFOs (LZK/TSA/MEG/SHV/JAN/SGF), WPC Flash-Flood MPDs, Arkansas SPC MDs, NOAA CPC Extended Discussions & observed KLZK/KSGF/KSHV RAOB soundings (`train=975, eval=85`), runs 2-GPU assistant-masked QLoRA fine-tuning on `Qwen/Qwen2.5-14B-Instruct` (Apache 2.0), merges bf16 weights on CPU RAM, ready for `llama.cpp` `Q8_0` GGUF conversion & Ollama `heeler-met:14b-v3` import. *(Isolated `training/.venv/`, raw datasets, and model weights are gitignored.)*

### Python Radar & GRIB2 Workers (`backend/`)
- `radar_worker.py` — Decodes raw NEXRAD Level II (`KLZK`, `KSRX`, `KNQA`, `KSHV`, `KSGF`, `KPAH`, `KDGX`) into **2048×2048 lossless 8-bit indexed-palette PNGs (`mode="P"` + `tRNS`)** (~115–415 KB, RadarScope-grade crispness, exact `cos(lat)` projection, 0°/360° wraparound fix, `_sr2_` cache key). Supports Base Reflectivity, Base Velocity, SRV, CC, ZDR, and Spectrum Width across elevation tilts.
- `refs_worker.py` — Decodes native **3 km NOAA REFS (14-member storm-scale ensemble)** GRIB2 byte-ranges from NOMADS (`eccodes` + `numpy` + `PIL`, cached Arkansas Lambert→Web-Mercator index `radar_cache/refs_ar_grid_v1.npz`) into Day 1/2 supercell Updraft Helicity (`MXUPHL`), Flash Flood `FFRI/PPFFG`, 24h `LPMM` QPF, heavy rain/snow probabilities, and crisp transparent 3 km PNG overlays (`radar_cache/images/refs_*.png`).
- `nowcast_worker.py` — Runs Phase 3 `ArkansasRadarNowcastNet` (~73 ms CPU, 0 MB VRAM) over 4 live 15-min NOAA MRMS 1 km `RALA` scans (with IEM `N0Q` fallback), writing 9 atomic Web-Mercator NWS Reflectivity PNGs (`Now`..`+120m`) into `radar_cache/images/nowcast_*.png`.

### React / TypeScript Frontend (`frontend/`)
- `public/sw.js`, `public/_headers` & `src/main.tsx` — Cache-free PWA Push Service Worker (`heeler-shell-v3`, registered as `/sw.js?v=3` with `updateViaCache: 'none'`); purges legacy caches on activate, never intercepts page/JS fetches (prevents stale lazy-chunk errors after Cloudflare deploys), and handles `push` and `notificationclick` lock-screen severe weather alerts with vibration and `requireInteraction` for urgent warnings. `public/_headers` enforces `Cache-Control: no-cache, no-store, must-revalidate` on `/`, `/index.html`, and `/sw.js`.
- `src/App.tsx` — Root shell with `lazyWithRetry` automatic chunk recovery on all secondary tabs, **responsive sticky layout** (on **Phone & Tablet**, ONLY `<AlertBar>` is sticky while `<header>` scrolls off-screen so it never blocks half the mobile viewport; on **Desktop**, both Warning Bar and Header stay sticky), compact **Donate** button inline with **Heeler Weather Network**, dedicated cache-bypassing **Refresh** button (`live_refresh=1` + `cache: 'no-store'` bypassing both browser & Cloudflare Edge caches for instant live-sensor updates + Service Worker update check), `Dark | Medium | Light` theme toggle, **web-only `Desktop | Tablet | Phone` mode switcher** (hidden inside Tauri desktop via `!isTauriDesktop()`), global 2-min `/api/alerts` poller, visibility-aware silent auto-refresh (**5-min live-temp Home refresh** with `no-store` across all dynamic endpoints in `src/api.ts`), URL query sync (`?loc=&lat=&lon=&tab=`), Tauri tray event listeners.
- `src/desktop.ts` — Zero-dependency Tauri v2 bridge (`window.__TAURI__`, default desktop server `https://heelerwn.com`, automatic `127.0.0.1:8000` dev fallback, hometown sync to Rust tray monitor, public share URL builder).
- `src/api.ts` — Typed `GET`/`POST` client (`resolveApiUrl()`, 30s `AbortController` timeouts, `severe(sim, day)`, `ero(day)`, plus `pushVapidKey`, `pushSubscribe`, `pushUnsubscribe`, `pushTest`).
- `src/components/AlertBar.tsx` — Sticky expandable county-filtered NWS Warning/Watch/Advisory banner with **official IBW escalation tiers** (`EMERGENCY` Catastrophic, `DESTRUCTIVE`, `CONSIDERABLE`, `PDS WATCH`) plus live Observed Tornado, Max Wind, Max Hail, and Storm Motion badges. **Only renders when the user's selected county is included in an active alert (`local_match === true`)** and returns `null` (completely hidden) otherwise, while `App.tsx` still passes all statewide/domain warning polygons to `LiveRadarPanel`.
- `src/components/DesktopUpdateBanner.tsx` — Slim desktop-only (`isTauriDesktop()`) update notice banner with an expandable **"See changes"** button (showing 1–3 basic, non-critical plain-English release highlights), **"Download"** button, and session dismiss. Never renders in web browsers.
- `src/components/LiveRadarPanel.tsx` & `src/components/AiFutureRadarPanel.tsx` — Single & Dual side-by-side NEXRAD Level II & Mosaic viewer (passing live site + tilt angle for beam height HUD, 3–16 frame loop, Full Window & Full Screen 24/7 monitor, live NWS Warning Polygons, confirmed SPC Storm Reports, `25/50/100 mi` Range Rings, and optional Web Audio alert chime) + **AI Future (+2 hr)** 0–2 hr Arkansas NEXRAD Storm Nowcaster player (`GET /api/radar/nowcast`, 100% FOSS OpenStreetMap basemap, preloaded Web-Mercator NWS PNG loop `Now`..`+120m`, AI Storm Motion vector, 2-hr localized max rain estimate, and verified unseen-outbreak CSI badge).
- `src/utils/sanitize.ts` — Shared XSS HTML-escaping (`escapeHtml`), external `http(s)` URL validation (`safeExternalUrl`), safe `localStorage` wrappers, and state-validated word-boundary county alert matcher (`alertMatchesLocation`, handling NWS directional/elevation zones and preventing AR town-vs-county collisions such as Searcy in White Co. vs. Searcy Co.).
- `src/pages/AboutPage.tsx` & `src/pages/LearnPage.tsx` — Full transparency & educational guides covering the 3-Phase Custom Arkansas AI Weather Model Suite (ML-MOS v3, 3D Neural Terrain Kriging, 0–2 Hr NEXRAD AI Storm Nowcaster `#learn-ai-models`), 3 km NOAA REFS (`#learn-refs-3km`), Long Range Pattern Outlook (`#learn-long-range`), and searchable A–Z Weather Glossary.
- `src/components/LocationSearch.tsx` — Tier-ranked offline search across **all 3,605 Arkansas cities, towns, CDPs & rural communities across all 75 counties + 615 official AR ZIPs + 14 border towns** (`src/data/arkansasPlaces.ts`, generated from public-domain U.S. Census Bureau 2025 Places + USGS GNIS Populated Places + 2024 ZCTA via `infra/scripts/generate-arkansas-places.py`), automatic on-device saved location (`heeler_saved_location_v1` in `localStorage` — remembers any searched town, ZIP, GPS Locate, or exact clicked map pin across reloads/reopens with one-click `Auto-detect` reset), first-visit privacy-safe rough auto-location via Cloudflare Edge `GET /api/geo-hint` (`request.cf`, zero IP logging, falls back to Beebe if outside AR + 50 mi), Favorites pinning, and GPS `Locate`; passes exact `(lat, lon, label, county)` to `/api/home` and `/api/long-range` so every town gets its exact local forecast & live 5-min interpolated temperature under its exact name.
- `src/components/ArkansasBaseMap.tsx` — Shared Leaflet map (`surfacePane`, `alertPane`, `countyPane`, fine zoom increments, `maxZoom: 13`, `detectRetina: true`, click-anywhere forecasting, live cursor range/bearing + **NOAA 4/3-Earth Radar Beam Height (`ft AGL`) HUD**).
- `src/components/MobileInstallAndPushCard.tsx` — Step-by-step **iPhone & iPad (iOS 16.4+ Safari — explicitly requiring "Open as Web App" ON)** and **Android (Chrome/Edge — choosing "Install", not "Create shortcut", plus live `Install App Now` button)** Home Screen guides, paired with interactive **Lock-Screen Severe Weather Push Alerts** controls (*My County Only* vs *All Arkansas Severe + My County*, Enable/Update/Test/Disable).
- `src/pages/HomePage.tsx` — Warm editorial hero card (Current temp, live Central Time clock across from Town/State, High/Low, **Sunrise & Sunset**, **Dew Point · RH** with comfort/storm-fuel label, **EPA UV Index categories (0–11+)**, interactive **`?` PoP explainer tooltip**, **NWS HeatRisk 0–4 + Direct-Sun WBGT pill** on warm days, AQI pill, **Overnight Tornado Readiness banner** when nocturnal tornado risk exists, AI briefing grounded in live AR time-of-day, "On This Day in Weather"), **Hour-by-Hour Outlook** (placed **above** Radar), **Live NEXRAD Radar**, and **7-Day Forecast** + **Severe Outlook (with official SPC 0–5 badge)**.
- `src/pages/PrecipPage.tsx` — Full-map NWS-color continuous accumulation contours (Most Likely & Worst-Case across 1d/3d/7d and Rain/Snow/Ice/Sleet), **Native 3 km NOAA REFS (14-Member 24h Flash Flood FFRI, LPMM Peak QPF & Heavy Rain/Snow) card + toggleable `3km REFS FFRI` map overlay**, **`≥ 0.25"` Ice Storm power-outage threshold callout**, **NOAA WPC Day 1–3 Excessive Rainfall Outlook (Level 1/4–4/4)** & **Winter Storm Severity Index WSSI (Level 0/4–4/4)** polygon overlays + toggles, and live NOAA NWPS River Flood Gauges overlay & cards/table.
- `src/pages/SeverePage.tsx` — **`Day 1 (Today) | Day 2 (Tomorrow) | Day 3`** outlook switcher with official **SPC 0–5 badge**, **SPC Hatched Significant Severe** & **Overnight Tornado Safety** banners, live **NOAA SPC Mesoscale Discussions (MDs)** cards + dashed purple map polygons, **5-card Storm Environment Strip** (CAPE, **NOAA RAP 13km 0–1/0–3 km SRH + HSLC flag**, Peak Gusts, Freezing Level ft AGL with `KLZK` RAOB fallback, Hatched/MD status), **Native 3 km NOAA REFS (14-Member Storm-Scale Ensemble) card + toggleable `3km REFS Rotation Swath` map overlay & per-city UH/>50 dBZ tooltips**, 0%–90% Tornado/Wind/Hail maps, and town table/cards with official SPC 0–5 levels.
- `src/pages/LongRangePage.tsx` — **Days 8–14 Extended Pattern Outlook** placed right after Severe Weather: explicit **Updates every 6 hours** (`Last Updated` + `Next Update` CST/CDT) bar, **6h Run Trend** badge, automatic **Special Holiday & Major Event Spotlights**, interactive **Rockies→Plains→Arkansas→Southeast Regional Map** (exact Web Mercator 500mb height contours, `L`/`H` markers, golden jet-stream arrows, Temp Anomaly, Precip & 850mb 0°C freezing line, and live NOAA CPC 8–14 Day official layer), Ozarks/Central/South-Delta split + cleanest travel window, **Days 8–14 203-member 4-center temperature spread range bars**, **"How to Read This"** jump link to Learn, and **one-click synchronous Web Mercator 1600×900 Branded Share Graphic PNG exporter with in-app Preview & Save Modal** (`Download PNG`, native `Share / Save to Photos`, `Open Full Size`).
- `src/pages/DroughtPage.tsx` — U.S. Drought Monitor map (`D0–D4`).
- `src/pages/WildfirePage.tsx` — 75-county Arkansas Wildfire Risk & Burn Ban map + **official SPC Day 1–2 Fire Weather Outlooks overlay** + EPA AirNow AQI bar.
- `src/pages/AboutPage.tsx` — About the Project, **PayPal Donate card (`W68MUXQBX9PRC`) directly under About the Project**, Rolling 30-Day Arkansas Accuracy Scorecard (Heeler AI vs. NWS + all 8 component models), **Phone & Tablet Home Screen Install Guide & Lock-Screen Web Push Alerts**, Native Desktop App Linux & Windows download links (`releases/latest`), all 15 Authoritative Data Sources (including Native 3 km NOAA REFS & Phase 3 AI Nowcaster), and Disclaimer.
- `src/pages/LearnPage.tsx` — Free Weather & Radar Guide (forecasts, watches vs. warnings, SPC 1–5 + **Official Multi-Hazard Indexes Reference**, all 6 radar products with `#eef2f6` light-silver bordered/labeled color scales, 4 real circled NOAA `KLZK` Arkansas radar examples **directly under** the radar explanations with lightbox zoom, **Part 4 How to Read Our Long Range Outlook**, **Native 3 km NOAA REFS Storm-Scale Guide (`#learn-refs-3km`)**, searchable 37-term A–Z Glossary, and 16 verified free NOAA/NWS/WPC/NSSL/UCAR/FEMA links).
- `src/pages/FeedbackPage.tsx` — Suggestions & Feedback form (`POST /api/feedback`) with category pills, honeypot spam protection, and direct `admin@heelerwn.com` + GitHub Issues links.

### Native Desktop App (`desktop/` — Tauri v2, Rust)
- `package.json`, `src-tauri/Cargo.toml`, `src-tauri/tauri.conf.json` — **All 3 hold the app version** (must stay synchronized on releases!). `withGlobalTauri: true`, `frontendDist: "../../frontend/dist"`, identifier `com.heelerwn.desktop`.
- `src-tauri/src/lib.rs` — System tray (`Show`, `Open Live NEXRAD Radar`, `Check Severe Warnings Now`, `Send Test Warning Alert`, `Alert Scope`, `Server: heelerwn.com / Local Dev`, `Launch at Login`, `Check for Updates` / dynamic `Update Available (vX.Y.Z)`, `Quit`), close-to-tray behavior, single-instance lock, IPC commands.
- `src-tauri/src/updater.rs` — 100% FOSS GitHub Releases update checker (checks once 8s after startup + every 24h via `api.github.com/repos/HeelerWN/heeler-weather-network/releases/latest`), SemVer comparison, plain-English non-critical release-note summarizer (caps at 3 short basics), and cross-platform OS browser opener.
- `src-tauri/src/monitor.rs` — 90-second background Rust severe warning monitor polling `{server_url}/api/alerts` with automatic direct failover to `https://api.weather.gov/alerts/active?area=AR`; fires native Linux (`libnotify`) & Windows Action Center notifications.
- `src-tauri/src/config.rs` — Persists server URL (default `https://heelerwn.com`), monitored hometown/county, and alert scope to OS app config dir (`desktop-config.json`).

### Cloudflare Edge & Infrastructure (`edge-worker/`, `infra/`, `.github/`)
- `edge-worker/src/index.ts` & `edge-worker/wrangler.toml` — **Live production** unified Cloudflare Worker + Static Assets deployment (`heeler-weather-edge-failover`, auto-deployed from GitHub `main`) serving `frontend/dist` at the global edge, blocking `/api/admin/*` immediately at the edge (`403`), stripping `live_refresh`/`force_refresh`/`simulate_ai_down`/`_t` before forwarding, proxying `/api/*` with route-aware Edge Caching (`s-maxage`: 60s `/api/radar/meta`, 90s alerts/radar scans, **180s `/api/home`** and latest sweep, 300s nowcast/vapid-key, up to 24h static GeoJSON/locations, passing through all `2xx`/`204`/`4xx` responses cleanly while sending **`Cache-Control: no-cache, no-store, must-revalidate`** to browsers on all dynamic responses so Cloudflare's 4-hour default Browser Cache TTL never traps stale temps/radar/alerts) to `https://origin.heelerwn.com` (`ORIGIN_TIMEOUT_MS=26000`, `X-Heeler-Origin: home-rust-ai`), and automatically failing over cleanly to domain-filtered live NOAA/NWS forecasts, IBW alerts (filtered to AR + 50-mile WFOs/bbox before slicing), locations, and Regional NEXRAD Mosaic (`X-Heeler-Origin: cloudflare-edge-nws-failover`) whenever the home PC or internet is offline.
- `.github/workflows/build-desktop.yml` — Builds Linux (`.rpm`, `.deb`, `.AppImage`) on `ubuntu-22.04` and Windows (`.exe`, `.msi`) on `windows-latest` on every `v*` tag push and publishes them automatically to GitHub Releases (putting the annotated tag message under `## What's New` so desktop users see basic plain-English update highlights in the expandable "See changes" banner).
- `infra/scripts/` — Tracked scripts: `launch-heeler-weather.sh`, `build-desktop.sh`, `rebuild-heeler-weather.sh`, `switch-ollama-pool.sh`, `setup-cloudflare-tunnel.sh` (auto-extracts `eyJ...` JWT tokens), `view-feedback.sh`.
  - **Local-Only / Gitignored Scripts (DO NOT COMMIT):** `infra/scripts/ai-monitor.py` and `infra/scripts/launch-ai-monitor.sh`.

---

## 4. Critical UX, Efficiency & Security Invariants (DO NOT BREAK)

1. **Tab Order:** `Home` → `Precipitation` → `Severe Weather` → `Long Range` → `Drought` → `Wildfire & Burn Bans` → `About` → `Learn` → `Feedback`.
2. **Theme & Device Controls:** `Dark | Medium | Light` always visible. `Desktop | Tablet | Phone` shown **ONLY** in web browsers (`!isTauriDesktop()`) and **hidden** in the downloadable desktop app.
3. **County-Specific Top Warnings Bar & Mobile Sticky Header Rule:** The top `<AlertBar>` MUST **only render when the user's selected county is included in an active NWS alert (`local_match === true`)** and remain completely hidden (`null`) otherwise, while all statewide/50-mile warning polygons remain visible on Live NEXRAD Radar. On `phone` and `tablet`, **ONLY `<AlertBar>` stays `sticky top-0`** — `<header>` MUST scroll off-screen so it never blocks half the mobile viewport. On `desktop`, both Warning Bar and Header stay sticky.
4. **Zero Side-Scrolling in Phone & Tablet Modes:** Never introduce `overflow-x-auto` containers that trigger horizontal scrollbars in `viewMode === 'phone'` or `viewMode === 'tablet'`. Use wrapped grids (`grid-cols-2`/`3`/`4`) and stacked cards for compact modes.
5. **Home Layout Order:** Hero Card → **Hour-by-Hour Outlook** → **Live NEXRAD Weather Radar** → **7-Day Forecast** + Severe Outlook.
6. **About Layout Order:** About the Project → **Support / Donate (PayPal `W68MUXQBX9PRC`)** immediately underneath → Accuracy Scorecard → **Phone & Tablet Home Screen Guide + Web Push Alerts** → Native Desktop App Downloads → Data Sources → Disclaimer.
7. **Learn Layout Order:** Part 1 Forecasts → Part 2 Advisories/Watches/Warnings & SPC 1–5 → Part 3 Radar Products (with `#eef2f6` light-silver bordered/labeled swatch boxes) followed **directly underneath** by the 4 circled real Arkansas radar photos → **Part 4 How to Read Our Long Range Outlook (`#learn-long-range`)** → **3 km NOAA REFS Storm-Scale Guide (`#learn-refs-3km`)** → Part 5 A–Z Glossary → Part 6 Vetted Free Links.
8. **Rate-Limit, Caching & Service Worker Guardrails:**
   - Never bypass SQLite caches (`get_cached_domain_alerts`, `get_cached_obs`, `get_cached_afd`, `get_cached_spc_day1`, `noaa_refs_3km:v1`) inside request handlers.
   - Keep `resolve_point_location` snapped to `0.05°` (7-day cache), Open-Meteo snapped to `0.15°` (60m point / 3h spatial / 6h 182–203 member ensembles) with the 15-min HTTP 429 circuit breaker, NOAA REFS 3 km cached 3h (1-slot semaphore), MET Norway Tier-3 backup cached 30m, and `cache.maintain()` retaining 24h stale fallbacks.
   - Never add a second `/api/alerts` poller on the frontend (`App.tsx` owns the single 2-minute poller and passes `liveAlerts` down).
   - Keep `/`, `/index.html`, and `/sw.js` served with `Cache-Control: no-cache, no-store, must-revalidate` (in both `backend-rs/src/main.rs` and `frontend/public/_headers`), and never add cache-first HTML/JS fetch interception to `public/sw.js`, so Cloudflare edge deploys never strand open tabs on stale hashed chunk URLs.
9. **Security & Secrets Guardrails:**
   - Keep `/api/admin/feedback` and `/api/admin/traffic` strictly blocking proxied requests (`cf-connecting-ip`, `x-forwarded-for`, `x-real-ip`, `cf-ray` → `403`).
   - Keep `POST /api/ping` strictly zero-tracker (ephemeral in-memory tab UUID only — never cookies, `localStorage`, visitor IPs, or disk writes).
   - **NEVER commit** `backend-rs/data/vapid_keys.json`, `~/.config/heeler-weather/cloudflared.env`, `infra/scripts/ai-monitor.py`, or `infra/scripts/launch-ai-monitor.sh` to GitHub.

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
# Local 127.0.0.1:8000 serves frontend/dist directly — no backend restart needed.
# For live https://heelerwn.com, commit & push to GitHub `main` — Cloudflare
# `heeler-weather-edge-failover` auto-builds and deploys the edge frontend + Worker in ~50s!
```

### B. Update Rust Backend (`backend-rs/`)
```bash
cd backend-rs
cargo test                  # 39 unit tests (Web Push RFC 8291/VAPID, 429 Retry-After, EPA AirNow, UCAR GFS/RAP SRH, Native 3km NOAA REFS summary & AI facts, Phase 3 AI Radar Nowcast JSON parser & >=30 dBZ prompt gating, Topographic offline 1km DEM & elevation/TPI lapse + morning inversion physics, Phase 2 Neural-Kernel 3D Terrain Kriging bit-exact PyTorch parity, SPC MD polygons, Wind Chill/Dewpoint, live ASOS/IEM obs overlay, Hours 1-10 live bias nudging, live KLZK/KSGF/KSHV RAOB weather balloon sounding warm-nose & shear parser, rural spatial IDW + FAA calm-stall wind recovery + stale-station QC, 6-gate CWOP/ARDOT RWIS citizen station QC + USCRN tail parser + graduated 4-15 mi blend with FAA wind isolation, zero-tracker traffic counter, Long Range 6h schedule/trend/holiday/CPC AO-NAO-PNA detector, Arkansas Meteorology RAG, Arkansas LightGBM ML-MOS v3 (daily + hourly + winter p-type), solar, MET Norway, county matching, wildfire, cache)
cargo build --release
systemctl --user restart heeler-weather.service
curl -fsS http://127.0.0.1:8000/api/health
```
*(Note: 2 harmless `generic-array` deprecation warnings from `aes-gcm 0.10` in `webpush.rs` are expected. If you change `HomeResponse` fields and want immediate refresh of cached homes, clear `home:%` rows in `/mnt/heeler-data/heeler-weather/data/heeler_cache.db` before restarting.)*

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

### E. Check All Live Services & Cloudflare Tunnel
```bash
systemctl --user status ollama.service heeler-weather.service cloudflared.service heeler-ai-monitor.service
# If adding a new subdomain on Cloudflare Tunnel and Fedora caches an old NXDOMAIN locally:
resolvectl flush-caches
```

---

## 6. How to Update GitHub & Publish a New Version of the App

### Normal Website / Backend Update (No New Desktop Installer Needed)
```bash
cd "/home/HeelerWN/Desktop/HeelerWN AI systm"
git status                  # Verify vapid_keys.json & ai-monitor.py are NOT listed!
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
   GitHub Actions automatically compiles all 5 installers (`.exe`, `.msi`, `.rpm`, `.deb`, `.AppImage`) in ~5–6 minutes and attaches them to `https://github.com/HeelerWN/heeler-weather-network/releases/latest` (which the website's **About** page download buttons link to automatically!).

---

## 7. Recommended Local FOSS Coding Model & Workflow for This Rig

- **Primary Coding Model (Already Installed! — `2gpu` or `3gpu` pool):** **`qwen3.8:27b`** (Apache 2.0, `17.3 GB` VRAM, **100% GPU**, verified **94.7 tok/s** — fits in `2gpu` 23.2 GiB with 32K context, or in `3gpu` 28.1 GiB with 64K+ context using `OLLAMA_KV_CACHE_TYPE=q8_0`). Best overall Rust + TypeScript + Tauri + Cloudflare Worker maintainer accuracy.
- **Fast MoE Alternative (Already Installed!):** **`qwen3.6:35b`** (Apache 2.0, `20.3 GB` VRAM, **99% GPU**, verified **135.4 tok/s** — blazing fast streaming & frontend/multi-file edits).
- **Verified Weather LLM Fleet Baselines (`2gpu` RTX 4080 + 4070 Ti):** **`heeler-met:14b-v3`** (`Q8_0`, 20.5 GB, **100% GPU**, **35.5 tok/s**, primary), **`gemma4:26b`** (**100% GPU**, **148.0 tok/s**, Tier-2 backup), **`qwen3.6:35b`** (**99% GPU**, **135.4 tok/s**, Tier-3 backup), **`qwen3.5:4b`** (3.9 GB, **100% GPU**, **160.4 tok/s**, Tier-4 emergency backup), **`nomic-embed-text:latest`** (768-dim RAG embedder).
- **Compact Agentic Specialist (Optional Pull):** **`devstral-small-2:24b`** (Apache 2.0, `15.2 GB` — strong autonomous tool-calling precision with maximum KV-cache headroom even in `2gpu` mode).
- **Recommended 100% FOSS Coding Harnesses on Fedora 45:** **OpenCode** (MIT, CLI), **Roo Code / Cline** in **VSCodium** (Apache-2.0, GUI), or **Aider** (Apache-2.0, Git-native CLI) pointed at `http://127.0.0.1:11434`.
- **Important Note:** `heeler-weather.service` runs **`heeler-met:14b-v3`** (`Q8_0`, with `gemma4:26b` / `qwen3.6:35b` / `qwen3.5:4b` fallbacks) on the same Ollama instance (`OLLAMA_MAX_LOADED_MODELS=1`). Keep `heeler-met:14b-v3` strictly for Arkansas meteorology briefings and `qwen3.8:27b` / `qwen3.6:35b` for code maintenance. During a coding session, Ollama cleanly swaps models while cached forecasts (60m), live 5-minute ASOS/AWOS overlays, NWS/MET Norway backups, and 24h stale SQLite cache keep `heelerwn.com` uninterrupted.
