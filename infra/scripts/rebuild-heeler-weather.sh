#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
ROOT="/home/HeelerWN/Desktop/HeelerWN AI systm"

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
systemctl --user status heeler-weather.service --no-pager | head -n 12
