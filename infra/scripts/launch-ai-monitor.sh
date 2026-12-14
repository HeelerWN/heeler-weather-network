#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MONITOR_SCRIPT="$SCRIPT_DIR/ai-monitor.py"
PORT="${HEELER_MONITOR_PORT:-8787}"
URL="http://127.0.0.1:${PORT}"
ACTION="${1:-open}"

if [[ "$ACTION" == "stop" ]]; then
  curl -fsS -X POST "${URL}/api/shutdown" >/dev/null 2>&1 || pkill -f "ai-monitor.py" >/dev/null 2>&1 || true
  exit 0
fi

# Start local-only monitor server if not already listening on 127.0.0.1:$PORT
if ! curl -fsS --max-time 1 "${URL}/" >/dev/null 2>&1; then
  nohup /usr/bin/python3 "$MONITOR_SCRIPT" >/dev/null 2>&1 &
  for _ in $(seq 1 25); do
    if curl -fsS --max-time 1 "${URL}/" >/dev/null 2>&1; then
      break
    fi
    sleep 0.2
  done
fi

# Open in a clean standalone app window on the local desktop
if command -v google-chrome >/dev/null 2>&1; then
  nohup google-chrome --app="${URL}" --new-window >/dev/null 2>&1 &
elif command -v chromium >/dev/null 2>&1; then
  nohup chromium --app="${URL}" --new-window >/dev/null 2>&1 &
else
  nohup xdg-open "${URL}" >/dev/null 2>&1 &
fi
