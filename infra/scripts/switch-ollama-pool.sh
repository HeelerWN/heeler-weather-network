#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
QUADLET_REPO_DIR="$(cd "${SCRIPT_DIR}/../quadlets" && pwd)"
USER_QUADLET_DIR="${HOME}/.config/containers/systemd"
ACTIVE_QUADLET="${USER_QUADLET_DIR}/ollama.container"

usage() {
  cat <<'EOF'
Usage: ollama-pool <2gpu | 3gpu | status>

  2gpu    Fast headless pool (RTX 4080 + RTX 4070 Ti, ~23.2 GiB usable, ~130 tok/s on gemma4:26b)
  3gpu    Max-VRAM pool (all 3 GPUs, ~28.1 GiB usable for 25-28 GB models / 128K+ context)
  status  Show active pool mode, container GPUs, loaded models, and host VRAM
EOF
}

detect_mode() {
  if [[ ! -f "${ACTIVE_QUADLET}" ]]; then
    echo "unconfigured"
  elif grep -q '^AddDevice=nvidia\.com/gpu=all$' "${ACTIVE_QUADLET}"; then
    echo "3gpu"
  else
    echo "2gpu"
  fi
}

show_status() {
  local mode
  mode="$(detect_mode)"
  echo "Active pool mode : ${mode}"
  echo "Service status   : $(systemctl --user is-active ollama.service 2>/dev/null || true)"
  echo ""
  echo "=== GPUs visible inside Ollama container ==="
  if podman ps --format '{{.Names}}' | grep -qx 'ollama'; then
    podman exec ollama nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
    echo ""
    echo "=== Loaded models (ollama ps) ==="
    podman exec ollama ollama ps
  else
    echo "(ollama container is not running)"
  fi
  echo ""
  echo "=== Host GPU VRAM & display status ==="
  nvidia-smi --query-gpu=index,name,display_active,memory.used,memory.total --format=csv
}

switch_pool() {
  local target="$1"
  local src="${QUADLET_REPO_DIR}/ollama-${target}.container"

  if [[ ! -f "${src}" ]]; then
    echo "ERROR: Missing profile file: ${src}" >&2
    exit 1
  fi

  # Refuse entering 3gpu mode while Coding Mode drop-in is active (would stop ollama-aux and break live heelerwn.com AI!)
  if [[ "${target}" == "3gpu" ]] && [[ -f "${HOME}/.config/systemd/user/heeler-weather.service.d/coding-mode.conf" ]]; then
    echo "ERROR: Coding Mode is currently ON (live site is pinned to RTX 4060 Ti ollama-aux)." >&2
    echo "       Run 'coding-mode.sh off' first before switching to 3gpu mode." >&2
    exit 1
  fi

  # Prevent RTX 4060 Ti VRAM collision if optional ollama-aux is active when entering 3gpu mode
  if [[ "${target}" == "3gpu" ]] && systemctl --user is-active --quiet ollama-aux.service 2>/dev/null; then
    echo "==> Stopping ollama-aux.service to free RTX 4060 Ti for 3-GPU pool..."
    systemctl --user stop ollama-aux.service
  fi

  mkdir -p "${USER_QUADLET_DIR}"
  cp "${QUADLET_REPO_DIR}/weather_ai.network" "${USER_QUADLET_DIR}/weather_ai.network"
  cp "${QUADLET_REPO_DIR}/ollama_data.volume" "${USER_QUADLET_DIR}/ollama_data.volume"
  cp "${src}" "${ACTIVE_QUADLET}"

  echo "==> Switched Quadlet to ${target} profile. Reloading systemd and restarting ollama.service..."
  systemctl --user daemon-reload
  systemctl --user restart ollama.service

  local ready=0
  for _ in $(seq 1 40); do
    if curl -sf --max-time 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 0.5
  done
  if [[ "${ready}" -ne 1 ]]; then
    echo "ERROR: ollama.service did not become ready on http://127.0.0.1:11434 within 20s!" >&2
    systemctl --user status ollama.service -n 12 --no-pager >&2 || true
    exit 1
  fi

  echo "==> Ready!"
  echo ""
  show_status
}

case "${1:-}" in
  2gpu|3gpu)
    switch_pool "$1"
    ;;
  status)
    show_status
    ;;
  -h|--help|"")
    usage
    exit 0
    ;;
  *)
    echo "ERROR: Unknown command '${1}'" >&2
    usage
    exit 1
    ;;
esac
