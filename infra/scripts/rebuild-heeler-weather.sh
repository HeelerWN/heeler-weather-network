#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "==> [1/3] Building production React frontend..."
cd "${ROOT}/frontend"
pnpm build

echo "==> [2/3] Running Rust tests & building release binary..."
cd "${ROOT}/backend-rs"
cargo test --quiet
cargo build --release

echo "==> [3/3] Restarting autonomous heeler-weather.service..."
systemctl --user daemon-reload
systemctl --user restart heeler-weather.service

ready=0
for _ in $(seq 1 30); do
  if curl -fsS --max-time 2 http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 0.5
done
if [[ "${ready}" -ne 1 ]]; then
  echo "ERROR: heeler-weather.service did not pass /api/health within 15s!" >&2
  systemctl --user status heeler-weather.service -n 20 --no-pager >&2 || true
  exit 1
fi
echo "==> Verified http://127.0.0.1:8000/api/health is responding 200 OK!"
systemctl --user status heeler-weather.service -n 8 --no-pager || true
