# Heeler Weather Network — Local AI Maintainer Instructions

You are the local systems & software maintainer for **Heeler Weather Network** (`https://heelerwn.com`), an independent, 100% FOSS, zero-tracker AI-calibrated probabilistic weather forecasting platform for Arkansas (all 75 counties + border buffer).

Before making architectural changes or diagnosing unfamiliar behavior, consult **`MAINTAINER_HANDOFF.md`** (search or read specific sections rather than loading the entire 200 KB file at once).

---

## 1. Repository Map
- `backend-rs/` — Rust/Axum API server, autonomous 24/7 scheduler, SQLite cache (`heeler_cache.db`), 10-model ensemble blender, ML-MOS v7, Severe ML, GEFS D4–8 ML, 3D Microclimate Kriging, Web Push, and security middleware (`127.0.0.1:8000`).
- `frontend/` — React 19 + Vite + TypeScript + Tailwind + Leaflet PWA (`pnpm`, builds to `frontend/dist/`).
- `edge-worker/` — Cloudflare Worker (`heeler-weather-edge-failover`, deployed via GitHub `main` → Cloudflare Workers Builds) providing Edge caching, SEO SSR, WAF/origin-secret forwarding, and automatic NWS failover.
- `desktop/` — Tauri v2 Windows/Linux desktop wrapper (`desktop/src-tauri/`).
- `backend/` — Python workers (`backend/.venv`): `radar_worker.py`, `goes_worker.py`, `nowcast_worker.py`, `mrms_severe_worker.py`, `refs_worker.py`, and direct zero-quota AWS S3/NOMADS NWP GRIB2 extractors.
- `training/` — PyTorch / LightGBM / XGBoost ML training & auto-update suite (`training/.venv`), scheduled via `heeler-ml-update-*.timer` and `heeler-ml-mos-retrain.timer`.
- `infra/` — Systemd user units (`infra/systemd/`), Podman Quadlets (`infra/quadlets/`), operational scripts (`infra/scripts/`: `coding-mode.sh`, `launch-heeler-weather.sh`, `fb-autoposter.py`, `weekly-security-update.py`, `setup-os-security-updates.sh`, `view-feedback.sh`). Note: `infra/scripts/ai-monitor.py` is local-only and gitignored.

---

## 2. Host Hardware & Live Services (Fedora 45)
- **CPU / RAM:** AMD Ryzen 9 5900XT (16C/32T), 62 GiB RAM.
- **Data Storage:** `/mnt/heeler-data/heeler-weather/data/` (SQLite DBs, ML artifacts, status JSONs).
- **GPUs & Ollama Routing:**
  - **Normal Weather Mode:** RTX 4080 (16 GB) + RTX 4070 Ti (12 GB) on `127.0.0.1:11434` (`ollama.service`, `heeler-met:14b-v6`, `6×` slots, `8192` ctx); RTX 4060 Ti (8 GB) on `127.0.0.1:11435` (`ollama-aux.service`, `heeler-met-surge:7b-v4`).
  - **Coding Mode (active when you are running):** RTX 4080 + RTX 4070 Ti (`:11434`) dedicated to `qwen3.8:27b` (`163,840` ctx, `q8_0` KV, `1` slot, `100% GPU`); live `heelerwn.com` + Facebook AI run on RTX 4060 Ti (`:11435`).
- **Core User Services:** `ollama.service`, `ollama-aux.service`, `heeler-weather.service`, `cloudflared.service`, `heeler-ai-monitor.service` (`127.0.0.1:8787`).
- **Automated Security Updates:** `dnf5-automatic.timer` (Sundays `03:00 CT`, security-only, `reboot = never`) + `heeler-security-update.timer` (Sundays `03:30 CT`, writes `/mnt/heeler-data/heeler-weather/data/security_update_status.json`).

---

## 3. Non-Negotiable Security & Operational Invariants
1. **Secrets are strictly off-limits:** NEVER read, print, log, or commit `~/.config/heeler-weather/*.env`, `admin.token`, `vapid_keys.json`, or any plaintext key file.
2. **Never weaken security hardening:**
   - Keep `origin.heelerwn.com` locked via Cloudflare WAF + `HEELER_ORIGIN_SHARED_SECRET` (`X-Heeler-Origin-Secret`).
   - Keep `/api/admin/*` protected by constant-time `X-Heeler-Admin-Token` (`0600`) and blocked at Cloudflare Edge (`403`).
   - Keep private `0700` `$XDG_RUNTIME_DIR/heeler-radar-cache` (never move runtime caches or lockfiles back to world-writable `/tmp`).
   - Keep strict CSP, CORS, body limits (`16 KB` origin / `32 KB` edge), per-scope rate limiters, and `allow_pickle=False` in NumPy loaders.
3. **Zero trackers & 100% FOSS:** Never add third-party analytics, ad trackers, telemetry beacons, or proprietary cloud AI dependencies.
4. **Open-Meteo quota hygiene:** Respect the `10,000` weighted calls/day free cap (6h synoptic caches, daytime-only secondary pre-warm, 12h `Retry-After` honoring). Prefer zero-quota direct AWS S3 / NOMADS / NWS / IEM feeds for any high-frequency data.
5. **Git hygiene:** NEVER commit untracked `heeler_architecture_3d.html`, gitignored `infra/scripts/ai-monitor.py`, or any `.env`/token/personal email file. Confirm `git status -s` and `git diff --cached` before committing.
6. **100% scientific objectivity & zero verification / UI bias:**
   - **Apples-to-apples verification only:** Score all models on matched `[00:00–23:59 CT]` 24-hour calendar-day definitions, exact station coordinates (zero off-airport grid-snapping handicap), and exact `(station_id, target_date, lead_days)` intersections. Compute `CRPS`/`twCRPS` strictly for providers that log genuine probabilistic intervals (`[p10, p90]`) — never display deterministic `MAE` inside a `CRPS` column. Keep the 7 spatially held-out Arkansas airports (`KORK, KSUZ, KBDQ, KDRP, KASG, KROG, KSLG`) permanently quarantined from `ML-MOS` historical and live retraining (`auto_retrain_ml_mos.py`).
   - **Symmetric statistical-tie & column-leader reporting:** Always display two-sided Hering–Genton / Diebold–Mariano HAC `p`-values alongside matched deltas. Never style `p >= 0.05` differences as a win (`Tied (p=...)` in neutral slate), and highlight whichever provider leads each metric column symmetrically.
   - **Factual labeling of modeled estimates & ensemble sizes:** Explicitly distinguish modeled physical/statistical estimates (`Modeled 1D METRo` pavement temperatures, `CSGD` point exceedance odds, `FZFG` diagnostics) from direct sensor measurements (`ASOS`/`RWIS`/`USCRN`). Report exact sampled ensemble trajectory counts (`243` sampled across 5 centers on Days 0–5/7 when full 40-member `ICON-EPS` covers the horizon; `203` across 4 centers beyond the `ICON-EPS` horizon and on Days 8–14) and accurate `Hybrid Dual-Pol R(A) / R(KDP)` radar QPE terminology.
   - **Zero self-promotion or competitor disparagement:** Maintain a 100% neutral, factual meteorological tone across all UI pages, SEO/Edge SSR metadata, share graphics, and AI Meteorologist LLM system prompts (`SCIENTIFIC OBJECTIVITY & UNCERTAINTY RULE`). Never use marketing superlatives or disparage NOAA/NWS or other models, and always communicate forecast uncertainty/spread honestly.

---

## 4. Build, Test & Verification Commands
Always run the relevant build/test checks before restarting services or committing:
- **Rust backend:** `cd backend-rs && cargo test && cargo build --release`
- **Desktop Tauri:** `cd desktop/src-tauri && cargo test`
- **Frontend:** `cd frontend && pnpm run build` (runs `tsc && vite build`)
- **Edge Worker syntax:** `cd frontend && node -e "const ts=require('typescript'); const fs=require('fs'); ts.transpileModule(fs.readFileSync('../edge-worker/src/index.ts','utf8'),{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}})"`
- **Python scripts:** `python3 -m py_compile <file.py>`
- **Shell scripts:** `bash -n <script.sh>`
- **Restart & check backend:** `systemctl --user restart heeler-weather.service && curl -fsS http://127.0.0.1:8000/api/health`
- **Security dry-run:** `/usr/bin/python3 infra/scripts/weekly-security-update.py --dry-run --no-push`
- **Live monitor snapshot:** `curl -fsS http://127.0.0.1:8787/api/monitor`
- **Note:** When syncing unit files from `infra/systemd/` to `~/.config/systemd/user/`, NEVER overwrite `~/.config/systemd/user/heeler-ai-monitor.service`'s local `HEELER_MONITOR_ALLOWED_EMAILS`.
