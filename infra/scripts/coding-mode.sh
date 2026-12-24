#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — 1-Click Coding Mode Toggle
#
# Coding Mode ON:
#   • Routes heeler-weather.service & heeler-fb-poster.service strictly to your
#     dedicated RTX 4060 Ti (127.0.0.1:11435, heeler-met-surge:7b) via clean
#     systemd drop-in overrides so https://heelerwn.com stays 100% live.
#   • Unloads heeler-met:14b-v3 from RTX 4080 + 4070 Ti (127.0.0.1:11434) and
#     preloads qwen3.8:27b (~95 tok/s) with zero model ping-pong.
#
# Coding Mode OFF (Normal Weather Mode):
#   • Removes the drop-in overrides, restarts heeler-weather.service, unloads
#     coding models from :11434, and reloads heeler-met:14b-v3 on RTX 4080 + 4070 Ti.

APP_TITLE="Heeler Coding Mode"
ICON_PATH="/home/HeelerWN/Desktop/HeelerWN AI systm/frontend/public/logo-heelerwn.png"
WEATHER_DROPIN_DIR="$HOME/.config/systemd/user/heeler-weather.service.d"
WEATHER_DROPIN="$WEATHER_DROPIN_DIR/coding-mode.conf"
FB_DROPIN_DIR="$HOME/.config/systemd/user/heeler-fb-poster.service.d"
FB_DROPIN="$FB_DROPIN_DIR/coding-mode.conf"
OLLAMA_PRIMARY="http://127.0.0.1:11434"
OLLAMA_AUX="http://127.0.0.1:11435"
CODING_MODEL="${HEELER_CODING_MODEL:-qwen3.8:27b}"
PRIMARY_WEATHER_MODEL="heeler-met:14b-v6"
SURGE_WEATHER_MODEL="heeler-met-surge:7b-v4"

notify() {
  local title="$1"
  local body="$2"
  local urgency="${3:-normal}"
  if command -v notify-send >/dev/null 2>&1; then
    notify-send -u "$urgency" -a "$APP_TITLE" -i "$ICON_PATH" "$title" "$body" || true
  fi
}

is_coding_mode() {
  [[ -f "$WEATHER_DROPIN" ]]
}

ollama_unload() {
  local base="$1"
  local model="$2"
  local payload
  payload=$(/usr/bin/python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "keep_alive": 0}))' "$model")
  curl -fsS --max-time 10 -X POST "$base/api/generate" \
    -H "Content-Type: application/json" \
    -d "$payload" >/dev/null 2>&1 || true
}

ollama_preload() {
  local base="$1"
  local model="$2"
  local keep="${3:-2h}"
  local payload
  payload=$(/usr/bin/python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "keep_alive": sys.argv[2]}))' "$model" "$keep")
  if ! curl -fsS --max-time 90 -X POST "$base/api/generate" \
    -H "Content-Type: application/json" \
    -d "$payload" >/dev/null 2>&1; then
    echo "ERROR: Failed to preload model '$model' on $base" >&2
    return 1
  fi
}

is_3gpu_pool() {
  local active_q="$HOME/.config/containers/systemd/ollama.container"
  [[ -f "$active_q" ]] && grep -q '^AddDevice=nvidia\.com/gpu=all$' "$active_q"
}

wait_ollama_ready() {
  local base="$1"
  local label="$2"
  for _ in $(seq 1 30); do
    if curl -fsS --max-time 2 "$base/api/version" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  echo "ERROR: $label ($base) did not respond within 15s" >&2
  return 1
}

ensure_aux_running() {
  if is_3gpu_pool; then
    echo "ERROR: Ollama is currently in 3gpu mode (claiming the RTX 4060 Ti)." >&2
    echo "       Switch back to 2gpu first ('switch-ollama-pool.sh 2gpu') before enabling Coding Mode." >&2
    notify "$APP_TITLE — Blocked" "Switch Ollama from 3gpu to 2gpu pool before enabling Coding Mode." "critical"
    exit 1
  fi
  if ! systemctl --user is-active --quiet ollama-aux.service; then
    systemctl --user start ollama-aux.service
  fi
  wait_ollama_ready "$OLLAMA_AUX" "RTX 4060 Ti Surge Ollama"
  ollama_preload "$OLLAMA_AUX" "$SURGE_WEATHER_MODEL" "24h"
}

enable_coding_mode() {
  notify "$APP_TITLE" "Switching to Coding Mode — moving live weather AI to RTX 4060 Ti and loading $CODING_MODEL on RTX 4080 + 4070 Ti..."
  ensure_aux_running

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
Environment=HEELER_PRIMARY_MODEL=$SURGE_WEATHER_MODEL
EOF

  systemctl --user daemon-reload
  systemctl --user restart heeler-weather.service

  # Free 4080 + 4070 Ti and warm up the coding model
  ollama_unload "$OLLAMA_PRIMARY" "$PRIMARY_WEATHER_MODEL"
  ollama_preload "$OLLAMA_PRIMARY" "$CODING_MODEL" "2h"

  local msg="Coding Mode is NOW ON!

• RTX 4080 + 4070 Ti (:11434): $CODING_MODEL loaded & ready (~95 tok/s)
• RTX 4060 Ti (:11435): Handling live heelerwn.com + Facebook AI ($SURGE_WEATHER_MODEL)

Zero model ping-pong while you code. Click the Desktop button again when done to restore Normal Weather Mode."
  notify "$APP_TITLE — ON" "RTX 4080+4070 Ti ready with $CODING_MODEL. Live site running on RTX 4060 Ti."
  echo "$msg"
  if [[ "${SHOW_DIALOG:-0}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    kdialog --title "$APP_TITLE — ON" --msgbox "$msg" || true
  fi
}

disable_coding_mode() {
  notify "$APP_TITLE" "Restoring Normal Weather Mode — reloading $PRIMARY_WEATHER_MODEL on RTX 4080 + 4070 Ti..."

  # Unload coding models and preload primary meteorologist LLM BEFORE restarting heeler-weather.service
  # so live site traffic stays on RTX 4060 Ti during the swap with ZERO timeout or VRAM contention!
  local loaded_models
  loaded_models="$(curl -fsS --max-time 3 "$OLLAMA_PRIMARY/api/ps" 2>/dev/null | python3 -c 'import sys,json; print("\n".join(m.get("name","") for m in json.load(sys.stdin).get("models",[])))' 2>/dev/null || true)"
  while IFS= read -r m; do
    if [[ -n "$m" && "$m" != "$PRIMARY_WEATHER_MODEL" ]]; then
      ollama_unload "$OLLAMA_PRIMARY" "$m"
    fi
  done <<< "$loaded_models"
  ollama_preload "$OLLAMA_PRIMARY" "$PRIMARY_WEATHER_MODEL" "24h"

  rm -f "$WEATHER_DROPIN" "$FB_DROPIN"
  systemctl --user daemon-reload
  systemctl --user restart heeler-weather.service

  local msg="Normal Weather Mode RESTORED!

• RTX 4080 + 4070 Ti (:11434): $PRIMARY_WEATHER_MODEL loaded (4× parallel slots)
• RTX 4060 Ti (:11435): $SURGE_WEATHER_MODEL surge overflow (Phase 3 Nowcast runs on CPU)"
  notify "$APP_TITLE — OFF" "Normal Weather Mode restored ($PRIMARY_WEATHER_MODEL back on RTX 4080 + 4070 Ti)."
  echo "$msg"
  if [[ "${SHOW_DIALOG:-0}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    kdialog --title "$APP_TITLE — Normal Mode" --msgbox "$msg" || true
  fi
}

show_status() {
  local mode loaded_primary loaded_aux summary
  if is_coding_mode; then
    mode="CODING MODE (ON)"
  else
    mode="NORMAL WEATHER MODE (OFF)"
  fi
  loaded_primary="$(curl -fsS --max-time 2 "$OLLAMA_PRIMARY/api/ps" 2>/dev/null | python3 -c 'import sys,json; m=json.load(sys.stdin).get("models",[]); print(", ".join(x["name"] for x in m) or "None loaded")' 2>/dev/null || echo "Unavailable")"
  loaded_aux="$(curl -fsS --max-time 2 "$OLLAMA_AUX/api/ps" 2>/dev/null | python3 -c 'import sys,json; m=json.load(sys.stdin).get("models",[]); print(", ".join(x["name"] for x in m) or "None loaded")' 2>/dev/null || echo "Unavailable")"

  summary="Current Mode: $mode

RTX 4080 + 4070 Ti (:11434): $loaded_primary
RTX 4060 Ti (:11435): $loaded_aux
heeler-weather.service: $(systemctl --user is-active heeler-weather.service 2>/dev/null || echo inactive)"
  echo "$summary"
  if [[ "${SHOW_DIALOG:-0}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    kdialog --title "$APP_TITLE — Status" --msgbox "$summary" || true
  fi
}

run_gui() {
  export SHOW_DIALOG=1
  if ! command -v kdialog >/dev/null 2>&1; then
    if is_coding_mode; then disable_coding_mode; else enable_coding_mode; fi
    return
  fi

  if is_coding_mode; then
    if kdialog --title "$APP_TITLE" \
      --yes-label "Return to Normal Weather Mode" \
      --no-label "Keep Coding Mode ON" \
      --yesno "Coding Mode is currently ON.

• RTX 4080 + 4070 Ti (:11434): Dedicated to $CODING_MODEL
• RTX 4060 Ti (:11435): Serving live heelerwn.com ($SURGE_WEATHER_MODEL)

Switch back to Normal Weather Mode ($PRIMARY_WEATHER_MODEL on 4080 + 4070 Ti)?"; then
      disable_coding_mode
    fi
  else
    if kdialog --title "$APP_TITLE" \
      --yes-label "Enable Coding Mode ($CODING_MODEL)" \
      --no-label "Cancel" \
      --yesno "Currently in Normal Weather Mode ($PRIMARY_WEATHER_MODEL on RTX 4080 + 4070 Ti).

Enable Coding Mode now?
• Frees RTX 4080 + 4070 Ti for $CODING_MODEL (~95 tok/s, zero ping-pong)
• Moves live heelerwn.com + Facebook AI cleanly to your RTX 4060 Ti ($SURGE_WEATHER_MODEL)"; then
      enable_coding_mode
    fi
  fi
}

ACTION="${1:-gui}"
case "$ACTION" in
  on|enable)     enable_coding_mode ;;
  off|disable)   disable_coding_mode ;;
  toggle)        if is_coding_mode; then disable_coding_mode; else enable_coding_mode; fi ;;
  status)        show_status ;;
  gui)           run_gui ;;
  *)
    echo "Usage: $0 {gui|on|off|toggle|status}" >&2
    exit 1
    ;;
esac
