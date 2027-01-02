#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — 4-Mode GPU & Cluster Compute Controller
#
# Mode 1 — Normal Weather Mode (`off` / `weather`):
#   • RTX 4080 + 4070 Ti (:11434): heeler-met:14b-v6 (6× parallel slots, 8K q8_0 ctx)
#   • RTX 4060 Ti (:11435): heeler-met-surge:7b-v4 (4× surge overflow slots, 6K ctx)
#   • Node 2 (K1): STANDBY (Cortana voice assistant active)
#
# Mode 2 — 2-GPU Coding Mode (`on` / `coding`):
#   • RTX 4080 + 4070 Ti (:11434): Dedicated to qwen3.8:27b (160K q8_0 ctx, 1 slot, 100% GPU)
#   • RTX 4060 Ti (:11435): Serves live heelerwn.com + Facebook AI (heeler-met-surge:7b-v4)
#   • Node 2 (K1): STANDBY
#
# Mode 3 — 3-GPU Architect Mode (`architect` / `3gpu` [model]):
#   • Hands live heelerwn.com seamlessly to Node 2 (K1) failover (Radeon 680M, ~3.5s warm)
#   • Pauses Node 1 weather backend & stops ollama-aux to free RTX 4060 Ti (8 GB)
#   • Unlocks ALL 3 GPUs (36 GB VRAM, 256K q8_0 ctx, 1 slot, 100% GPU) for flint-1.1
#     or qwen3.8:27b across RTX 4080 + 4070 Ti + 4060 Ti.
#
# Mode 4 — Game Dev / All-GPUs-Free Mode (`gamedev` / `free`):
#   • Syncs fresh cache/state and hands live heelerwn.com + FB Auto-Poster to Node 2 (K1)
#   • Pauses Node 1 weather, FB poster, BOTH Ollama servers & Ollama watchdog
#   • Frees 100% of ALL 3 NVIDIA GPUs (RTX 4080 + 4070 Ti + 4060 Ti · 36 GB VRAM) + CPU/RAM.

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
QUADLET_REPO_DIR="$(cd "${SCRIPT_DIR}/../quadlets" && pwd)"

APP_TITLE="Heeler Coding & Architect Mode"
ICON_PATH="/home/HeelerWN/Desktop/HeelerWN AI systm/frontend/public/logo-heelerwn.png"
WEATHER_DROPIN_DIR="$HOME/.config/systemd/user/heeler-weather.service.d"
WEATHER_DROPIN="$WEATHER_DROPIN_DIR/coding-mode.conf"
FB_DROPIN_DIR="$HOME/.config/systemd/user/heeler-fb-poster.service.d"
FB_DROPIN="$FB_DROPIN_DIR/coding-mode.conf"
ARCHITECT_STATE="$HOME/.config/heeler-weather/architect-mode.state"
GAMEDEV_STATE="$HOME/.config/heeler-weather/gamedev-mode.state"
GAMEDEV_SPLIT_STATE="$HOME/.config/heeler-weather/gamedev-4060ti.state"
USER_QUADLET_DIR="$HOME/.config/containers/systemd"
ACTIVE_QUADLET="$USER_QUADLET_DIR/ollama.container"

OLLAMA_PRIMARY="http://127.0.0.1:11434"
OLLAMA_AUX="http://127.0.0.1:11435"

CODING_MODEL="${HEELER_CODING_MODEL:-qwen3.8:27b}"
CODING_CTX="${HEELER_CODING_CTX:-163840}"
CODING_PARALLEL="${HEELER_CODING_PARALLEL:-1}"
CODING_SPREAD="1"
CODING_FIT_TARGET="256"

ARCHITECT_MODEL="${HEELER_ARCHITECT_MODEL:-}"
ARCHITECT_CTX="${HEELER_ARCHITECT_CTX:-262144}"
ARCHITECT_PARALLEL="1"
ARCHITECT_SPREAD="1"
ARCHITECT_FIT_TARGET="256"

WEATHER_CTX="8192"
WEATHER_PARALLEL="6"
WEATHER_SPREAD="0"
WEATHER_FIT_TARGET=""

PRIMARY_WEATHER_MODEL="heeler-met:14b-v6"
SURGE_WEATHER_MODEL="heeler-met-surge:7b-v4"
K1_WATCHDOG_CMD='python3 ~/heeler-weather-network/infra/k1-failover/failover-watchdog.py'
K1_SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2)

notify() {
  local title="$1"
  local body="$2"
  local urgency="${3:-normal}"
  if command -v notify-send >/dev/null 2>&1; then
    notify-send -u "$urgency" -a "$APP_TITLE" -i "$ICON_PATH" "$title" "$body" || true
  fi
}

curl_local() {
  curl --noproxy '*' "$@"
}

is_gamedev_mode() {
  [[ -f "$GAMEDEV_STATE" ]]
}

is_gamedev_split_mode() {
  [[ -f "$GAMEDEV_SPLIT_STATE" ]]
}

is_coding_mode() {
  [[ -f "$WEATHER_DROPIN" ]] && ! is_architect_mode && ! is_gamedev_mode && ! is_gamedev_split_mode
}

is_architect_mode() {
  ! is_gamedev_mode && ! is_gamedev_split_mode && ([[ -f "$ARCHITECT_STATE" ]] || is_3gpu_pool)
}

is_3gpu_pool() {
  [[ -f "$ACTIVE_QUADLET" ]] && grep -q '^AddDevice=nvidia\.com/gpu=all$' "$ACTIVE_QUADLET"
}

ollama_has_model() {
  local want="$1"
  curl_local -fsS --max-time 3 "$OLLAMA_PRIMARY/api/tags" 2>/dev/null | \
    /usr/bin/python3 -c '
import json, sys
want = sys.argv[1]
models = [m.get("name", "") for m in json.load(sys.stdin).get("models", [])]
ok = any(m == want or m == want + ":latest" or m.split(":")[0] == want for m in models)
sys.exit(0 if ok else 1)
' "$want"
}

ollama_unload() {
  local base="$1"
  local model="$2"
  local payload
  payload=$(/usr/bin/python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "keep_alive": 0}))' "$model")
  curl_local -fsS --max-time 10 -X POST "$base/api/generate" \
    -H "Content-Type: application/json" \
    -d "$payload" >/dev/null 2>&1 || true
}

ollama_unload_all() {
  local base="$1"
  local keep_model="${2:-}"
  local loaded
  loaded="$(curl_local -fsS --max-time 3 "$base/api/ps" 2>/dev/null | \
    /usr/bin/python3 -c 'import sys,json; print("\n".join(m.get("name","") for m in json.load(sys.stdin).get("models",[])))' 2>/dev/null || true)"
  while IFS= read -r m; do
    if [[ -n "$m" && "$m" != "$keep_model" ]]; then
      ollama_unload "$base" "$m"
    fi
  done <<< "$loaded"
}

ollama_preload() {
  local base="$1"
  local model="$2"
  local keep="${3:-2h}"
  local ctx="${4:-}"
  local payload
  payload=$(/usr/bin/python3 -c '
import json, sys
d = {"model": sys.argv[1], "keep_alive": sys.argv[2]}
if sys.argv[3]:
    d["options"] = {"num_ctx": int(sys.argv[3])}
print(json.dumps(d))
' "$model" "$keep" "$ctx")
  if ! curl_local -fsS --max-time 180 -X POST "$base/api/generate" \
    -H "Content-Type: application/json" \
    -d "$payload" >/dev/null 2>&1; then
    echo "ERROR: Failed to preload model '$model' on $base" >&2
    return 1
  fi
}

wait_ollama_ready() {
  local base="$1"
  local label="$2"
  for _ in $(seq 1 40); do
    if curl_local -fsS --max-time 2 "$base/api/version" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  echo "ERROR: $label ($base) did not respond within 20s" >&2
  return 1
}

wait_weather_ready() {
  for _ in $(seq 1 40); do
    if curl_local -fsS --max-time 2 "http://127.0.0.1:8000/api/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  echo "WARNING: heeler-weather.service did not respond on :8000 within 20s" >&2
  return 1
}

install_ollama_quadlet_profile() {
  local profile="$1" # 2gpu or 3gpu
  local src="${QUADLET_REPO_DIR}/ollama-${profile}.container"
  if [[ ! -f "$src" ]]; then
    echo "ERROR: Missing quadlet profile: $src" >&2
    return 1
  fi
  mkdir -p "$USER_QUADLET_DIR"
  cp "${QUADLET_REPO_DIR}/weather_ai.network" "${USER_QUADLET_DIR}/weather_ai.network"
  cp "${QUADLET_REPO_DIR}/ollama_data.volume" "${USER_QUADLET_DIR}/ollama_data.volume"
  cp "$src" "$ACTIVE_QUADLET"
}

set_ollama_quadlet_tuning() {
  local target_ctx="$1"
  local target_par="$2"
  local target_spread="$3"
  local target_fit="${4:-}"
  local force_restart="${5:-0}"
  if [[ ! -f "$ACTIVE_QUADLET" ]]; then
    return 0
  fi
  local changed
  changed=$(/usr/bin/python3 - "$ACTIVE_QUADLET" "$target_ctx" "$target_par" "$target_spread" "$target_fit" <<'PY'
import os, re, sys
path, ctx, par, spread, fit = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
orig = open(path, encoding="utf-8").read()
txt = orig
def upsert(s, key, val):
    pat = rf"^Environment={re.escape(key)}=.*\n?"
    if not val:
        return re.sub(pat, "", s, flags=re.M)
    rep = f"Environment={key}={val}\n"
    if re.search(pat, s, flags=re.M):
        return re.sub(pat, rep, s, flags=re.M)
    return re.sub(r"(Environment=OLLAMA_SCHED_SPREAD=.*\n)", rf"\1{rep}", s, count=1) if key == "LLAMA_ARG_FIT_TARGET" else re.sub(r"(\[Container\]\n)", rf"\1{rep}", s, count=1)
txt = upsert(txt, "OLLAMA_KV_CACHE_TYPE", "q8_0")
txt = upsert(txt, "OLLAMA_CONTEXT_LENGTH", ctx)
txt = upsert(txt, "OLLAMA_NUM_PARALLEL", par)
txt = upsert(txt, "OLLAMA_SCHED_SPREAD", spread)
txt = upsert(txt, "LLAMA_ARG_FIT_TARGET", fit)
if txt != orig:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(txt)
    os.replace(tmp, path)
    print("CHANGED")
else:
    print("SAME")
PY
)
  if [[ "$changed" == "CHANGED" || "$force_restart" == "1" ]]; then
    systemctl --user daemon-reload
    systemctl --user restart ollama.service
    wait_ollama_ready "$OLLAMA_PRIMARY" "Primary Ollama (:11434)"
  fi
}

k1_force_failover() {
  echo "==> Handing live heelerwn.com cleanly to Node 2 (K1) failover..."
  if ! ssh "${K1_SSH_OPTS[@]}" k1 "$K1_WATCHDOG_CMD --force-failover"; then
    echo "ERROR: Could not activate Node 2 (K1) failover over 'ssh k1'!" >&2
    return 1
  fi
  # Verify live K1 backend + watchdog state (immune to 30s daemon poll cache lag)
  local ok="NO"
  for _ in 1 2 3; do
    if ssh "${K1_SSH_OPTS[@]}" k1 \
      "systemctl --user is-active --quiet heeler-weather-k1.service && curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8000/api/health >/dev/null" \
      2>/dev/null; then
      ok="YES"
      break
    fi
    sleep 1
  done
  if [[ "$ok" != "YES" ]]; then
    echo "ERROR: Node 2 (K1) backend did not confirm healthy on :8000; rolling K1 back to STANDBY to protect live site!" >&2
    k1_force_standby || true
    return 1
  fi
  echo "==> Node 2 (K1) is LIVE and serving https://heelerwn.com (Radeon 680M)."
}

k1_force_standby() {
  echo "==> Returning Node 2 (K1) to STANDBY and restoring Cortana..."
  if ! ssh "${K1_SSH_OPTS[@]}" k1 "$K1_WATCHDOG_CMD --force-standby"; then
    echo "WARNING: Failed to return Node 2 (K1) to standby over 'ssh k1'; check K1 manually." >&2
    return 1
  fi
  echo "==> Node 2 (K1) returned to STANDBY."
}

ensure_2gpu_and_aux_running() {
  local need_restart=0
  if is_3gpu_pool; then
    echo "==> Switching Ollama Quadlet back from 3-GPU to 2-GPU (RTX 4080 + 4070 Ti)..."
    ollama_unload_all "$OLLAMA_PRIMARY"
    install_ollama_quadlet_profile "2gpu"
    need_restart=1
  fi
  if [[ "$need_restart" == "1" ]]; then
    systemctl --user daemon-reload
    systemctl --user restart ollama.service
    wait_ollama_ready "$OLLAMA_PRIMARY" "Primary Ollama (:11434)"
  elif ! systemctl --user is-active --quiet ollama.service; then
    echo "==> Starting Primary Ollama (:11434)..."
    systemctl --user start ollama.service
    wait_ollama_ready "$OLLAMA_PRIMARY" "Primary Ollama (:11434)"
  fi
  if ! systemctl --user is-active --quiet ollama-aux.service; then
    systemctl --user start ollama-aux.service
  fi
  systemctl --user start heeler-ollama-watchdog.timer 2>/dev/null || true
  wait_ollama_ready "$OLLAMA_AUX" "RTX 4060 Ti Surge Ollama"
  ollama_preload "$OLLAMA_AUX" "$SURGE_WEATHER_MODEL" "24h"
}

enable_coding_mode() {
  local target_model="${1:-$CODING_MODEL}"
  local was_k1_handoff=0
  if is_architect_mode || is_gamedev_mode; then was_k1_handoff=1; fi

  notify "$APP_TITLE" "Switching to 2-GPU Coding Mode ($target_model @ ${CODING_CTX} ctx)..."
  ensure_2gpu_and_aux_running

  mkdir -p "$WEATHER_DROPIN_DIR" "$FB_DROPIN_DIR"
  cat > "$WEATHER_DROPIN" <<EOF
[Service]
Environment=HEELER_OLLAMA_URL=http://127.0.0.1:11435
Environment=HEELER_OLLAMA_SURGE_URL=
Environment=HEELER_PRIMARY_MODEL=$SURGE_WEATHER_MODEL
Environment=HEELER_FALLBACK_MODELS=$SURGE_WEATHER_MODEL
EOF

  cat > "$FB_DROPIN" <<EOF
[Service]
Environment=HEELER_OLLAMA_URL=http://127.0.0.1:11435
Environment=HEELER_OLLAMA_SURGE_URL=
Environment=HEELER_PRIMARY_MODEL=$SURGE_WEATHER_MODEL
EOF

  rm -f "$ARCHITECT_STATE" "$GAMEDEV_STATE" "$GAMEDEV_SPLIT_STATE"
  systemctl --user daemon-reload
  systemctl --user restart heeler-weather.service
  systemctl --user start heeler-fb-poster.timer 2>/dev/null || true
  wait_weather_ready || true

  if [[ "$was_k1_handoff" == "1" ]]; then
    k1_force_standby || true
  fi

  ollama_unload_all "$OLLAMA_PRIMARY" "$target_model"
  set_ollama_quadlet_tuning "$CODING_CTX" "$CODING_PARALLEL" "$CODING_SPREAD" "$CODING_FIT_TARGET" 0
  ollama_preload "$OLLAMA_PRIMARY" "$target_model" "2h" "$CODING_CTX"

  local msg="2-GPU Coding Mode is NOW ON!

• RTX 4080 + 4070 Ti (:11434): $target_model loaded (${CODING_CTX} ctx · q8_0 KV · ${CODING_PARALLEL} slot)
• RTX 4060 Ti (:11435): Handling live heelerwn.com + Facebook AI ($SURGE_WEATHER_MODEL)
• Node 2 (K1): STANDBY"
  notify "$APP_TITLE — 2-GPU Coding ON" "RTX 4080+4070 Ti ready with $target_model (${CODING_CTX} ctx)."
  echo "$msg"
  if [[ "${SHOW_DIALOG:-0}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    kdialog --title "$APP_TITLE — 2-GPU Coding" --msgbox "$msg" || true
  fi
}

enable_architect_mode() {
  local requested_model="${1:-$ARCHITECT_MODEL}"
  local skip_k1="${HEELER_SKIP_K1_FAILOVER:-0}"

  if [[ -z "$requested_model" ]]; then
    if ollama_has_model "flint-1.1"; then
      requested_model="flint-1.1"
    else
      requested_model="qwen3.8:27b"
    fi
  fi

  notify "$APP_TITLE" "Entering 3-GPU Architect Mode — handing heelerwn.com to Node 2 (K1) and unlocking all 36 GB VRAM for $requested_model..."

  if [[ "$skip_k1" != "1" ]]; then
    k1_force_failover
  else
    echo "==> Skipping Node 2 (K1) failover (HEELER_SKIP_K1_FAILOVER=1)."
  fi

  mkdir -p "$(dirname "$ARCHITECT_STATE")"
  printf 'model=%s\nctx=%s\nk1_handoff=%s\nstarted_utc=%s\n' \
    "$requested_model" "$ARCHITECT_CTX" "$([[ "$skip_k1" != "1" ]] && echo 1 || echo 0)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$ARCHITECT_STATE"
  chmod 600 "$ARCHITECT_STATE"

  echo "==> Pausing Node 1 weather backend & freeing RTX 4060 Ti (ollama-aux)..."
  systemctl --user stop heeler-fb-poster.timer heeler-weather.service ollama-aux.service 2>/dev/null || true
  rm -f "$WEATHER_DROPIN" "$FB_DROPIN" "$GAMEDEV_STATE" "$GAMEDEV_SPLIT_STATE"

  ollama_unload_all "$OLLAMA_PRIMARY"
  install_ollama_quadlet_profile "3gpu"
  set_ollama_quadlet_tuning "$ARCHITECT_CTX" "$ARCHITECT_PARALLEL" "$ARCHITECT_SPREAD" "$ARCHITECT_FIT_TARGET" 1
  systemctl --user start heeler-ollama-watchdog.timer 2>/dev/null || true

  echo "==> Preloading $requested_model across ALL 3 GPUs (36 GB VRAM · ${ARCHITECT_CTX} q8_0 ctx)..."
  if ! ollama_preload "$OLLAMA_PRIMARY" "$requested_model" "4h" "$ARCHITECT_CTX"; then
    echo "ERROR: 3-GPU preload failed for '$requested_model' — rolling back cleanly to Normal Weather Mode & K1 STANDBY!" >&2
    disable_coding_mode || true
    return 1
  fi

  local msg="3-GPU Architect Mode is NOW ON!

• ALL 3 GPUs (RTX 4080 + 4070 Ti + 4060 Ti · 36 GB VRAM): $requested_model loaded (${ARCHITECT_CTX} ctx · q8_0 KV)
• Live https://heelerwn.com: Handed over to Node 2 (GMKtec K1 Radeon 680M Failover)
• Switch back to Normal Weather or 2-GPU Coding Mode anytime to restore Node 1 & K1 Standby."
  notify "$APP_TITLE — 3-GPU Architect ON" "All 3 GPUs (36 GB) ready with $requested_model (${ARCHITECT_CTX} ctx). Live site on K1."
  echo "$msg"
  if [[ "${SHOW_DIALOG:-0}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    kdialog --title "$APP_TITLE — 3-GPU Architect" --msgbox "$msg" || true
  fi
}

enable_gamedev_mode() {
  local skip_k1="${HEELER_SKIP_K1_FAILOVER:-0}"

  notify "$APP_TITLE" "Entering Game Dev Mode — syncing & handing heelerwn.com to Node 2 (K1) and freeing all 3 NVIDIA GPUs..."

  if [[ "$skip_k1" != "1" ]]; then
    echo "==> Syncing fresh cache, ML artifacts & FB state to Node 2 (K1) before handoff..."
    ssh "${K1_SSH_OPTS[@]}" k1 "systemctl --user start heeler-k1-sync.service" || \
      echo "WARNING: Pre-handoff K1 sync returned non-zero; proceeding with latest synced snapshot." >&2
    k1_force_failover
  else
    echo "==> Skipping Node 2 (K1) failover (HEELER_SKIP_K1_FAILOVER=1)."
  fi

  mkdir -p "$(dirname "$GAMEDEV_STATE")"
  printf 'k1_handoff=%s\nstarted_utc=%s\n' \
    "$([[ "$skip_k1" != "1" ]] && echo 1 || echo 0)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$GAMEDEV_STATE"
  chmod 600 "$GAMEDEV_STATE"
  rm -f "$ARCHITECT_STATE" "$WEATHER_DROPIN" "$FB_DROPIN" "$GAMEDEV_SPLIT_STATE"

  echo "==> Stopping Node 1 weather backend, FB poster, Ollama watchdog & BOTH Ollama GPU servers..."
  systemctl --user stop \
    heeler-ollama-watchdog.timer \
    heeler-ollama-watchdog.service \
    heeler-fb-poster.timer \
    heeler-fb-poster.service \
    heeler-weather.service \
    ollama.service \
    ollama-aux.service 2>/dev/null || true

  local msg="Game Dev / All-GPUs-Free Mode is NOW ON!

• ALL 3 NVIDIA GPUs (RTX 4080 + 4070 Ti + 4060 Ti · 36 GB VRAM): 100% FREE (Ollama stopped)
• Live https://heelerwn.com + Facebook Auto-Poster: Running on Node 2 (GMKtec K1 Failover)
• Run 'bash infra/scripts/coding-mode.sh weather' anytime to return everything to Node 1 & restore K1 Standby/Cortana."
  notify "$APP_TITLE — Game Dev Mode ON" "All 3 GPUs (36 GB VRAM) are 100% free. Live heelerwn.com running on Node 2 (K1)."
  echo "$msg"
  if [[ "${SHOW_DIALOG:-0}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    kdialog --title "$APP_TITLE — Game Dev Mode" --msgbox "$msg" || true
  fi
}

enable_gamedev_split_mode() {
  local was_k1_handoff=0
  if is_architect_mode || is_gamedev_mode; then was_k1_handoff=1; fi

  notify "$APP_TITLE" "Entering Game Dev Split Mode — freeing RTX 4080 + 4070 Ti (28 GB) and keeping live weather on RTX 4060 Ti..."

  echo "==> Stopping Primary Ollama (:11434) & watchdog to free RTX 4080 + RTX 4070 Ti (28 GB VRAM)..."
  systemctl --user stop heeler-ollama-watchdog.timer heeler-ollama-watchdog.service ollama.service 2>/dev/null || true

  if ! systemctl --user is-active --quiet ollama-aux.service; then
    echo "==> Starting Aux Ollama (:11435) on RTX 4060 Ti..."
    systemctl --user start ollama-aux.service
  fi
  wait_ollama_ready "$OLLAMA_AUX" "RTX 4060 Ti Surge Ollama"
  ollama_preload "$OLLAMA_AUX" "$SURGE_WEATHER_MODEL" "24h"

  mkdir -p "$WEATHER_DROPIN_DIR" "$FB_DROPIN_DIR" "$(dirname "$GAMEDEV_SPLIT_STATE")"
  cat > "$WEATHER_DROPIN" <<EOF
[Service]
Environment=HEELER_OLLAMA_URL=http://127.0.0.1:11435
Environment=HEELER_OLLAMA_SURGE_URL=
Environment=HEELER_OLLAMA_PRIMARY_SLOTS=4
Environment=HEELER_PRIMARY_MODEL=$SURGE_WEATHER_MODEL
Environment=HEELER_FALLBACK_MODELS=$SURGE_WEATHER_MODEL
EOF

  cat > "$FB_DROPIN" <<EOF
[Service]
Environment=HEELER_OLLAMA_URL=http://127.0.0.1:11435
Environment=HEELER_OLLAMA_SURGE_URL=
Environment=HEELER_PRIMARY_MODEL=$SURGE_WEATHER_MODEL
EOF

  rm -f "$ARCHITECT_STATE" "$GAMEDEV_STATE"
  printf 'mode=gamedev_4060ti_split\nstarted_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$GAMEDEV_SPLIT_STATE"
  chmod 600 "$GAMEDEV_SPLIT_STATE"

  systemctl --user daemon-reload
  systemctl --user restart heeler-weather.service
  systemctl --user start heeler-fb-poster.timer 2>/dev/null || true
  systemctl --user stop heeler-ollama-watchdog.timer heeler-ollama-watchdog.service ollama.service 2>/dev/null || true
  wait_weather_ready || true

  if [[ "$was_k1_handoff" == "1" ]]; then
    k1_force_standby || true
  fi

  local msg="Game Dev Split Mode (RTX 4060 Ti Weather) is NOW ON!

• RTX 4080 (16 GB) + RTX 4070 Ti (12 GB): 100% FREE for Game Dev / Unreal Engine (Primary Ollama stopped)
• RTX 4060 Ti (:11435): Serving live https://heelerwn.com + Facebook AI ($SURGE_WEATHER_MODEL, 4 slots)
• Node 2 (K1): STANDBY (Cortana active)"
  notify "$APP_TITLE — Game Dev Split Mode ON" "RTX 4080 + 4070 Ti (28 GB) free. Live heelerwn.com running on RTX 4060 Ti."
  echo "$msg"
  if [[ "${SHOW_DIALOG:-0}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    kdialog --title "$APP_TITLE — Game Dev Split Mode" --msgbox "$msg" || true
  fi
}

disable_coding_mode() {
  local was_k1_handoff=0
  if is_architect_mode || is_gamedev_mode; then was_k1_handoff=1; fi

  notify "$APP_TITLE" "Restoring Normal Weather Mode — reloading $PRIMARY_WEATHER_MODEL on RTX 4080 + 4070 Ti..."

  if [[ "$was_k1_handoff" == "1" ]] || ! systemctl --user is-active --quiet ollama.service; then
    ensure_2gpu_and_aux_running
  else
    ollama_unload_all "$OLLAMA_PRIMARY" "$PRIMARY_WEATHER_MODEL"
  fi

  set_ollama_quadlet_tuning "$WEATHER_CTX" "$WEATHER_PARALLEL" "$WEATHER_SPREAD" "$WEATHER_FIT_TARGET" 0
  ollama_preload "$OLLAMA_PRIMARY" "$PRIMARY_WEATHER_MODEL" "24h" "$WEATHER_CTX" || \
    echo "[coding-mode] WARNING: primary preload returned non-zero; still restoring weather service." >&2

  rm -f "$WEATHER_DROPIN" "$FB_DROPIN" "$ARCHITECT_STATE" "$GAMEDEV_STATE" "$GAMEDEV_SPLIT_STATE"
  systemctl --user daemon-reload
  systemctl --user restart heeler-weather.service
  systemctl --user start heeler-fb-poster.timer heeler-ollama-watchdog.timer 2>/dev/null || true
  wait_weather_ready || true

  if [[ "$was_k1_handoff" == "1" ]]; then
    k1_force_standby || true
  fi

  local msg="Normal Weather Mode RESTORED!

• RTX 4080 + 4070 Ti (:11434): $PRIMARY_WEATHER_MODEL loaded (${WEATHER_PARALLEL}× parallel slots · ${WEATHER_CTX} ctx)
• RTX 4060 Ti (:11435): $SURGE_WEATHER_MODEL surge overflow (Phase 3 Nowcast runs on CPU)
• Node 2 (K1): STANDBY"
  notify "$APP_TITLE — Normal Weather" "Normal Weather Mode restored ($PRIMARY_WEATHER_MODEL back on RTX 4080 + 4070 Ti)."
  echo "$msg"
  if [[ "${SHOW_DIALOG:-0}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    kdialog --title "$APP_TITLE — Normal Mode" --msgbox "$msg" || true
  fi
}

current_mode_id() {
  if is_gamedev_mode; then
    echo "gamedev"
  elif is_gamedev_split_mode; then
    echo "gamedev_split"
  elif is_architect_mode; then
    echo "architect"
  elif is_coding_mode; then
    echo "coding"
  else
    echo "weather"
  fi
}

show_status_json() {
  local mode_id
  mode_id="$(current_mode_id)"
  local pool
  pool="$(is_3gpu_pool && echo 3gpu || echo 2gpu)"
  local weather_st aux_st primary_st
  weather_st="$(systemctl --user is-active heeler-weather.service 2>/dev/null || true)"
  aux_st="$(systemctl --user is-active ollama-aux.service 2>/dev/null || true)"
  primary_st="$(systemctl --user is-active ollama.service 2>/dev/null || true)"
  [[ -n "$weather_st" ]] || weather_st="inactive"
  [[ -n "$aux_st" ]] || aux_st="inactive"
  [[ -n "$primary_st" ]] || primary_st="inactive"
  local ps1 ps2
  ps1="$(curl_local -fsS --max-time 2 "$OLLAMA_PRIMARY/api/ps" 2>/dev/null || echo '{"models":[]}')"
  ps2="$(curl_local -fsS --max-time 2 "$OLLAMA_AUX/api/ps" 2>/dev/null || echo '{"models":[]}')"
  /usr/bin/python3 - "$mode_id" "$pool" "$weather_st" "$primary_st" "$aux_st" "$ps1" "$ps2" <<'PY'
import json, sys
mode_id, pool, weather_st, primary_st, aux_st, ps1_s, ps2_s = sys.argv[1:8]
try: ps1 = json.loads(ps1_s).get("models", [])
except Exception: ps1 = []
try: ps2 = json.loads(ps2_s).get("models", [])
except Exception: ps2 = []
print(json.dumps({
    "mode": mode_id,
    "pool": pool,
    "heeler_weather": weather_st,
    "ollama_primary": primary_st,
    "ollama_aux": aux_st,
    "primary_models": [{"name": m.get("name"), "context_length": m.get("context_length"), "size_vram": m.get("size_vram"), "size": m.get("size")} for m in ps1],
    "aux_models": [{"name": m.get("name"), "context_length": m.get("context_length"), "size_vram": m.get("size_vram"), "size": m.get("size")} for m in ps2],
}, indent=2))
PY
}

show_status() {
  local mode_id mode loaded_primary loaded_aux summary
  mode_id="$(current_mode_id)"
  case "$mode_id" in
    gamedev)       mode="GAME DEV / ALL-GPUS-FREE MODE (36 GB VRAM FREE · K1 SERVING LIVE SITE)" ;;
    gamedev_split) mode="GAME DEV SPLIT MODE (RTX 4080 + 4070 Ti 28 GB FREE · SITE ON RTX 4060 Ti)" ;;
    architect)     mode="3-GPU ARCHITECT MODE (ALL 36 GB VRAM · K1 SERVING LIVE SITE)" ;;
    coding)        mode="2-GPU CODING MODE (ON)" ;;
    *)             mode="NORMAL WEATHER MODE (OFF)" ;;
  esac
  loaded_primary="$(curl_local -fsS --max-time 2 "$OLLAMA_PRIMARY/api/ps" 2>/dev/null | /usr/bin/python3 -c 'import sys,json; m=json.load(sys.stdin).get("models",[]); print(", ".join(f"{x[\"name\"]} ({x.get(\"context_length\",0):,} ctx)" for x in m) or "None loaded")' 2>/dev/null || echo "Unavailable")"
  loaded_aux="$(curl_local -fsS --max-time 2 "$OLLAMA_AUX/api/ps" 2>/dev/null | /usr/bin/python3 -c 'import sys,json; m=json.load(sys.stdin).get("models",[]); print(", ".join(f"{x[\"name\"]} ({x.get(\"context_length\",0):,} ctx)" for x in m) or "None loaded")' 2>/dev/null || echo "Stopped")"

  local weather_st
  weather_st="$(systemctl --user is-active heeler-weather.service 2>/dev/null || true)"
  [[ -n "$weather_st" ]] || weather_st="inactive"
  summary="Current Mode: $mode

Primary Ollama (:11434): $loaded_primary
Aux RTX 4060 Ti (:11435): $loaded_aux
heeler-weather.service: $weather_st"
  echo "$summary"
  if [[ "${SHOW_DIALOG:-0}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    kdialog --title "$APP_TITLE — Status" --msgbox "$summary" || true
  fi
}

run_gui() {
  export SHOW_DIALOG=1
  if ! command -v kdialog >/dev/null 2>&1; then
    if is_architect_mode || is_coding_mode; then disable_coding_mode; else enable_coding_mode; fi
    return
  fi

  local cur choice
  cur="$(current_mode_id)"
  choice="$(kdialog --title "$APP_TITLE" --menu "Current Mode: ${cur^^} — Select Node 1 GPU Compute Mode:" \
    "weather"       "Normal Weather Mode (heeler-met:14b-v6 on 4080+4070 Ti + 4060 Ti surge)" \
    "gamedev_split" "Game Dev Split Mode (4080+4070 Ti 28 GB Free · Weather on 4060 Ti)" \
    "coding"        "2-GPU Coding Mode (qwen3.8:27b 160K on 4080+4070 Ti · Site on 4060 Ti)" \
    "architect"     "3-GPU Architect Mode (flint-1.1 256K across ALL 36 GB · Site on Node 2 K1)" \
    "gamedev"       "Game Dev All-Free Mode (ALL 3 GPUs 100% Free · Site & FB on Node 2 K1)" \
    "status"        "Show Live GPU & Service Status" 2>/dev/null || true)"
  case "$choice" in
    weather)       disable_coding_mode ;;
    gamedev_split) enable_gamedev_split_mode ;;
    coding)        enable_coding_mode ;;
    architect)     enable_architect_mode ;;
    gamedev)       enable_gamedev_mode ;;
    status)        show_status ;;
  esac
}

ACTION="${1:-gui}"
ARG2="${2:-}"
case "$ACTION" in
  on|enable|coding)     enable_coding_mode "$ARG2" ;;
  architect|3gpu)       enable_architect_mode "$ARG2" ;;
  gamedev-split|gamedev-4060|gamedev-4060ti|split|4060) enable_gamedev_split_mode ;;
  gamedev|free|gpu-free) enable_gamedev_mode ;;
  off|disable|weather)  disable_coding_mode ;;
  toggle)               if is_architect_mode || is_coding_mode || is_gamedev_mode || is_gamedev_split_mode; then disable_coding_mode; else enable_coding_mode; fi ;;
  status)               show_status ;;
  status-json|--json)   show_status_json ;;
  gui)                  run_gui ;;
  *)
    echo "Usage: $0 {gui|weather|off|gamedev-4060|split|coding|on [model]|architect|3gpu [model]|gamedev|free|toggle|status|status-json}" >&2
    exit 1
    ;;
esac
