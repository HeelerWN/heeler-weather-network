#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Local Offline AI Maintainer Launcher (OpenCode + qwen3.8:27b @ 160K q8_0)
#
# 1. Automatically enables Coding Mode (moves live heelerwn.com AI to RTX 4060 Ti and
#    dedicates RTX 4080 + 4070 Ti to qwen3.8:27b at 160K q8_0 context, 100% GPU).
# 2. Launches OpenCode in the project root (automatically loading AGENTS.md & opencode.json).
# 3. On exit, offers to restore Normal Weather Mode (heeler-met:14b-v6, 6x slots) if we enabled Coding Mode.

REPO_DIR="/home/HeelerWN/Desktop/HeelerWN AI systm"
CODING_SCRIPT="$REPO_DIR/infra/scripts/coding-mode.sh"
WEATHER_DROPIN="$HOME/.config/systemd/user/heeler-weather.service.d/coding-mode.conf"
OPENCODE_BIN="${OPENCODE_BIN:-$HOME/.opencode/bin/opencode}"

export PATH="$HOME/.opencode/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if [[ ! -x "$OPENCODE_BIN" ]]; then
  OPENCODE_BIN="$(command -v opencode || true)"
fi
if [[ -z "$OPENCODE_BIN" || ! -x "$OPENCODE_BIN" ]]; then
  echo "ERROR: opencode binary not found. Install via: curl -fsSL https://opencode.ai/install | bash" >&2
  exit 1
fi

KEEP_CODING=0
PASS_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--keep-coding" ]]; then
    KEEP_CODING=1
  else
    PASS_ARGS+=("$arg")
  fi
done

WE_ENABLED_CODING=0
if [[ ! -f "$WEATHER_DROPIN" ]]; then
  echo "==> Enabling Heeler Coding Mode (qwen3.8:27b · 160K q8_0 · 100% GPU)..."
  echo "    (Live heelerwn.com & Facebook AI stay online on RTX 4060 Ti)"
  "$CODING_SCRIPT" on
  WE_ENABLED_CODING=1
else
  echo "==> Coding Mode already active (qwen3.8:27b @ 160K q8_0)."
fi

cd "$REPO_DIR"
set +e
"$OPENCODE_BIN" "${PASS_ARGS[@]}"
OC_RC=$?
set -e

if [[ "$WE_ENABLED_CODING" -eq 1 && "$KEEP_CODING" -eq 0 ]]; then
  if [[ -t 0 ]]; then
    echo ""
    read -r -p "Restore Normal Weather Mode (heeler-met:14b-v6, 6x slots) now? [Y/n] " ans
    if [[ -z "$ans" || "$ans" =~ ^[Yy]$ ]]; then
      "$CODING_SCRIPT" off
    else
      echo "Leaving Coding Mode ON. Run 'coding-mode.sh off' or click Heeler Coding Mode when done."
    fi
  else
    "$CODING_SCRIPT" off
  fi
fi

exit "$OC_RC"
