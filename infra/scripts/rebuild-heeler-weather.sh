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
systemctl --user status heeler-weather.service -n 8 --no-pager || true
