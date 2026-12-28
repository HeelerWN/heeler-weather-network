#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Standby LAN Sync (Primary Workstation -> GMKtec K1)
# Runs every 30 minutes via heeler-k1-sync.timer ONLY while the K1 is in STANDBY.
# Safely snapshots heeler_cache.db via SQLite online .backup (WAL-safe), plus ML artifacts,
# fb_autoposter_state.json (prevents duplicate Facebook posts), and frontend/dist.

CONF_FILE="$HOME/.config/heeler-weather/k1-failover.env"
if [[ -f "$CONF_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$CONF_FILE"
fi

PRIMARY_SSH_TARGET="${PRIMARY_SSH_TARGET:-}"
PRIMARY_DATA_DIR="${PRIMARY_DATA_DIR:-/mnt/heeler-data/heeler-weather/data}"
PRIMARY_MODELS_DIR="${PRIMARY_MODELS_DIR:-/mnt/heeler-data/heeler-weather/training/models}"
PRIMARY_REPO_DIR="${PRIMARY_REPO_DIR:-/home/HeelerWN/Desktop/HeelerWN AI systm}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-$HOME/heeler-data/data}"
LOCAL_MODELS_DIR="${LOCAL_MODELS_DIR:-$HOME/heeler-data/models}"
LOCAL_REPO_DIR="${LOCAL_REPO_DIR:-$HOME/heeler-weather-network}"

if [[ -z "$PRIMARY_SSH_TARGET" ]]; then
  echo "[k1-sync] PRIMARY_SSH_TARGET not set in $CONF_FILE — skipping LAN sync (standalone live mode)."
  exit 0
fi

# Never overwrite live local data/FB state while K1 failover is actively serving!
if systemctl --user is-active --quiet heeler-weather-k1.service; then
  echo "[k1-sync] K1 failover is ACTIVE — skipping standby sync to protect live state."
  exit 0
fi

mkdir -p "$LOCAL_DATA_DIR" "$LOCAL_MODELS_DIR"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new"

# Verify primary is reachable over LAN SSH
if ! ssh $SSH_OPTS "$PRIMARY_SSH_TARGET" "true" 2>/dev/null; then
  echo "[k1-sync] Primary ($PRIMARY_SSH_TARGET) unreachable via SSH — skipping sync."
  exit 0
fi

# 1. Transactionally consistent SQLite online backup of heeler_cache.db (safe under WAL, private dir — never /tmp!)
REMOTE_TMP_DB="$PRIMARY_DATA_DIR/.heeler_cache_k1_sync_$$.db"
if ssh $SSH_OPTS "$PRIMARY_SSH_TARGET" \
  "command -v sqlite3 >/dev/null && test -f '$PRIMARY_DATA_DIR/heeler_cache.db' && umask 077 && sqlite3 '$PRIMARY_DATA_DIR/heeler_cache.db' \".timeout 5000\" \".backup '$REMOTE_TMP_DB'\"" 2>/dev/null; then
  rsync -az --timeout=25 -e "ssh $SSH_OPTS" \
    "$PRIMARY_SSH_TARGET:$REMOTE_TMP_DB" \
    "$LOCAL_DATA_DIR/.heeler_cache.db.incoming" && \
    mv -f "$LOCAL_DATA_DIR/.heeler_cache.db.incoming" "$LOCAL_DATA_DIR/heeler_cache.db" && \
    rm -f "$LOCAL_DATA_DIR/heeler_cache.db-wal" "$LOCAL_DATA_DIR/heeler_cache.db-shm"
  ssh $SSH_OPTS "$PRIMARY_SSH_TARGET" "rm -f '$REMOTE_TMP_DB'" 2>/dev/null || true
  echo "[k1-sync] Synced consistent SQLite heeler_cache.db snapshot."
fi

# 2. Sync FB autoposter state (critical: prevents duplicate Facebook posts if failover activates!)
#    and static ML artifacts / DEM / optional push state (excluding live SQLite WAL files)
rsync -az --timeout=30 -e "ssh $SSH_OPTS" \
  --include='fb_autoposter_state.json' \
  --include='ar_dem_v1.npz' \
  --include='ml_mos/***' \
  --include='severe_ml/***' \
  --include='gefs_d48/***' \
  --include='microclimate/***' \
  --include='vapid_keys.json' \
  --include='push_subscriptions.sqlite' \
  --exclude='*' \
  "$PRIMARY_SSH_TARGET:$PRIMARY_DATA_DIR/" "$LOCAL_DATA_DIR/" || true

# 3. Sync lightweight PyTorch radar nowcast model (skip massive multi-GB LLM dirs unless manually copied)
rsync -az --timeout=30 -e "ssh $SSH_OPTS" \
  --include='ar_radar_nowcast_v3.pt' \
  --exclude='*' \
  "$PRIMARY_SSH_TARGET:$PRIMARY_MODELS_DIR/" "$LOCAL_MODELS_DIR/" || true

# 4. Sync pre-built frontend/dist so K1 always serves the latest web app without needing Node/pnpm
if [[ -d "$LOCAL_REPO_DIR" ]]; then
  mkdir -p "$LOCAL_REPO_DIR/frontend/dist"
  rsync -azs --delete --timeout=30 -e "ssh $SSH_OPTS" \
    "$PRIMARY_SSH_TARGET:$PRIMARY_REPO_DIR/frontend/dist/" \
    "$LOCAL_REPO_DIR/frontend/dist/" || true
fi

echo "[k1-sync] Standby sync complete."
