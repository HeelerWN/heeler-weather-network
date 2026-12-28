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
PRIMARY_SYNC_RESTRICTED="${PRIMARY_SYNC_RESTRICTED:-0}"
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

# Reject unsafe characters in remote paths before any SSH/rsync invocation
for p in "$PRIMARY_DATA_DIR" "$PRIMARY_MODELS_DIR" "$PRIMARY_REPO_DIR"; do
  if [[ ! "$p" =~ ^/[A-Za-z0-9._/\ -]+$ || "$p" == *".."* ]]; then
    echo "[k1-sync] ERROR: Refusing unsafe path: $p" >&2
    exit 1
  fi
done

umask 077
mkdir -p "$LOCAL_DATA_DIR" "$LOCAL_MODELS_DIR" "$(dirname "$LOCAL_DATA_DIR")"
chmod 700 "$LOCAL_DATA_DIR" "$LOCAL_MODELS_DIR"

# Share lock with failover-watchdog.py so standby sync can never race failover activation
LOCK_FILE="${HA_STATUS_FILE:+$(dirname "$HA_STATUS_FILE")/.k1_failover.lock}"
LOCK_FILE="${LOCK_FILE:-$HOME/heeler-data/.k1_failover.lock}"
mkdir -p "$(dirname "$LOCK_FILE")"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[k1-sync] Failover transition or another sync holds $LOCK_FILE — skipping sync."
  exit 0
fi

# Never overwrite live local data/FB state while K1 failover is actively serving!
if systemctl --user is-active --quiet heeler-weather-k1.service; then
  echo "[k1-sync] K1 failover is ACTIVE — skipping standby sync to protect live state."
  exit 0
fi

# Auto-upgrade to StrictHostKeyChecking=yes once primary host key is pinned in ~/.ssh/known_hosts
PRIMARY_HOST="${PRIMARY_SSH_TARGET#*@}"
STRICT_OPT="accept-new"
if command -v ssh-keygen >/dev/null 2>&1 && ssh-keygen -F "$PRIMARY_HOST" >/dev/null 2>&1; then
  STRICT_OPT="yes"
fi
SSH_OPTS=(
  -o BatchMode=yes
  -o ConnectTimeout=8
  -o ServerAliveInterval=10
  -o ServerAliveCountMax=3
  -o "StrictHostKeyChecking=$STRICT_OPT"
)
RSYNC_SSH="ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=$STRICT_OPT"

REMOTE_TMP_DB=""
TRANSPORT_ABORT=0
is_transport_rc() {
  case "${1:-0}" in
    10|12|30|35|255) return 0 ;;
    *) return 1 ;;
  esac
}
cleanup_remote_tmp() {
  rm -f "$LOCAL_DATA_DIR/.heeler_cache.db.incoming" 2>/dev/null || true
  if [[ -n "$REMOTE_TMP_DB" && "$TRANSPORT_ABORT" -eq 0 ]]; then
    if [[ "$PRIMARY_SYNC_RESTRICTED" == "1" ]]; then
      ssh "${SSH_OPTS[@]}" "$PRIMARY_SSH_TARGET" "heeler-sqlite-cleanup" 2>/dev/null || true
    else
      ssh "${SSH_OPTS[@]}" "$PRIMARY_SSH_TARGET" "rm -f '$REMOTE_TMP_DB'" 2>/dev/null || true
    fi
  fi
}
trap cleanup_remote_tmp EXIT

# Verify primary is reachable over LAN SSH
if ! ssh "${SSH_OPTS[@]}" "$PRIMARY_SSH_TARGET" "true" 2>/dev/null; then
  echo "[k1-sync] Primary ($PRIMARY_SSH_TARGET) unreachable via SSH — skipping sync."
  exit 0
fi

SYNC_RC=0

# 1. Transactionally consistent SQLite online backup of heeler_cache.db (safe under WAL, private dir — never /tmp!)
if [[ "$PRIMARY_SYNC_RESTRICTED" == "1" ]]; then
  REMOTE_TMP_DB="$PRIMARY_DATA_DIR/.heeler_cache_k1_sync.db"
  SNAP_CMD="heeler-sqlite-snapshot"
else
  REMOTE_TMP_DB="$PRIMARY_DATA_DIR/.heeler_cache_k1_sync_$$.db"
  SNAP_CMD="command -v sqlite3 >/dev/null && test -f '$PRIMARY_DATA_DIR/heeler_cache.db' && umask 077 && sqlite3 '$PRIMARY_DATA_DIR/heeler_cache.db' \".timeout 5000\" \".backup '$REMOTE_TMP_DB'\""
fi

rc=0
ssh "${SSH_OPTS[@]}" "$PRIMARY_SSH_TARGET" "$SNAP_CMD" 2>/dev/null || rc=$?
if [[ "$rc" -eq 0 ]]; then
  rsync_rc=0
  rsync -az --timeout=25 -e "$RSYNC_SSH" \
    "$PRIMARY_SSH_TARGET:$REMOTE_TMP_DB" \
    "$LOCAL_DATA_DIR/.heeler_cache.db.incoming" || rsync_rc=$?
  if [[ "$rsync_rc" -eq 0 ]]; then
    # Re-check failover state right before swap; remove stale WAL/SHM BEFORE replacing main DB!
    if systemctl --user is-active --quiet heeler-weather-k1.service; then
      echo "[k1-sync] K1 failover became ACTIVE mid-sync — aborting DB swap."
      exit 0
    fi
    chmod 600 "$LOCAL_DATA_DIR/.heeler_cache.db.incoming"
    rm -f "$LOCAL_DATA_DIR/heeler_cache.db-wal" "$LOCAL_DATA_DIR/heeler_cache.db-shm"
    mv -f "$LOCAL_DATA_DIR/.heeler_cache.db.incoming" "$LOCAL_DATA_DIR/heeler_cache.db"
    echo "[k1-sync] Synced consistent SQLite heeler_cache.db snapshot."
  else
    echo "[k1-sync] ERROR: rsync failed for heeler_cache.db snapshot (rc=$rsync_rc)." >&2
    if is_transport_rc "$rsync_rc"; then
      TRANSPORT_ABORT=1
      echo "[k1-sync] Primary transport lost — releasing failover lock immediately." >&2
      exit "$rsync_rc"
    fi
    SYNC_RC=1
  fi
  cleanup_remote_tmp
  REMOTE_TMP_DB=""
else
  echo "[k1-sync] WARNING: SQLite snapshot command failed on primary (rc=$rc)." >&2
  if is_transport_rc "$rc"; then
    TRANSPORT_ABORT=1
    echo "[k1-sync] Primary transport lost — releasing failover lock immediately." >&2
    exit "$rc"
  fi
  SYNC_RC=1
fi

# 2. Sync production ML artifacts, RAG DB, FB state & push keys WITHOUT dereferencing symlinks (-L removed!)
rc=0
rsync -rtz --no-links --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= --timeout=30 -e "$RSYNC_SSH" \
  --exclude='heeler_cache.db*' \
  --exclude='.heeler_cache_k1_sync*' \
  --exclude='radar_cache/' \
  --exclude='nbm_cache/' \
  --exclude='fb_previews/' \
  "$PRIMARY_SSH_TARGET:$PRIMARY_DATA_DIR/" "$LOCAL_DATA_DIR/" || rc=$?
if [[ "$rc" -ne 0 ]]; then
  echo "[k1-sync] ERROR: rsync failed for primary data directory (rc=$rc)." >&2
  if is_transport_rc "$rc"; then
    TRANSPORT_ABORT=1
    exit "$rc"
  fi
  SYNC_RC=1
fi

# 2b. Sync canonical backend-rs/data assets (GeoJSONs, DEM, ML-MOS, OSM basemaps) directly as real files
#     without ever needing rsync -L symlink dereferencing!
rc=0
if [[ "$PRIMARY_SYNC_RESTRICTED" == "1" ]]; then
  rsync -rtz --no-links --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= --timeout=30 -e "$RSYNC_SSH" \
    "$PRIMARY_SSH_TARGET:$PRIMARY_REPO_DIR/backend-rs/data/" "$LOCAL_DATA_DIR/" || rc=$?
else
  rsync -rtzs --no-links --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= --timeout=30 -e "$RSYNC_SSH" \
    "$PRIMARY_SSH_TARGET:$PRIMARY_REPO_DIR/backend-rs/data/" "$LOCAL_DATA_DIR/" || rc=$?
fi
if [[ "$rc" -ne 0 ]]; then
  echo "[k1-sync] ERROR: rsync failed for backend-rs/data (rc=$rc)." >&2
  if is_transport_rc "$rc"; then
    TRANSPORT_ABORT=1
    exit "$rc"
  fi
  SYNC_RC=1
fi

chmod 700 "$LOCAL_DATA_DIR"
chmod 600 "$LOCAL_DATA_DIR/heeler_cache.db" "$LOCAL_DATA_DIR/vapid_keys.json" "$LOCAL_DATA_DIR/fb_autoposter_state.json" 2>/dev/null || true

# 3. Sync lightweight PyTorch radar nowcast model (skip massive multi-GB LLM dirs unless manually copied)
rc=0
rsync -rtz --no-links --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= --timeout=30 -e "$RSYNC_SSH" \
  --include='ar_radar_nowcast_v3.pt' \
  --exclude='*' \
  "$PRIMARY_SSH_TARGET:$PRIMARY_MODELS_DIR/" "$LOCAL_MODELS_DIR/" || rc=$?
if [[ "$rc" -ne 0 ]]; then
  echo "[k1-sync] ERROR: rsync failed for nowcast model (rc=$rc)." >&2
  if is_transport_rc "$rc"; then
    TRANSPORT_ABORT=1
    exit "$rc"
  fi
  SYNC_RC=1
fi

# 4. Sync pre-built frontend/dist so K1 always serves the latest web app without needing Node/pnpm
if [[ -d "$LOCAL_REPO_DIR" ]]; then
  mkdir -p "$LOCAL_REPO_DIR/frontend/dist"
  rc=0
  if [[ "$PRIMARY_SYNC_RESTRICTED" == "1" ]]; then
    # Plain rsync (without -s/--protect-args) sends the escaped path on argv so heeler-k1-sync-gate validates it
    rsync -rtz --no-links --delete --timeout=30 -e "$RSYNC_SSH" \
      "$PRIMARY_SSH_TARGET:$PRIMARY_REPO_DIR/frontend/dist/" \
      "$LOCAL_REPO_DIR/frontend/dist/" || rc=$?
  else
    rsync -rtzs --no-links --delete --timeout=30 -e "$RSYNC_SSH" \
      "$PRIMARY_SSH_TARGET:$PRIMARY_REPO_DIR/frontend/dist/" \
      "$LOCAL_REPO_DIR/frontend/dist/" || rc=$?
  fi
  if [[ "$rc" -ne 0 ]]; then
    echo "[k1-sync] ERROR: rsync failed for frontend/dist (rc=$rc)." >&2
    if is_transport_rc "$rc"; then
      TRANSPORT_ABORT=1
      exit "$rc"
    fi
    SYNC_RC=1
  fi
fi

if [[ "$SYNC_RC" -ne 0 ]]; then
  echo "[k1-sync] Standby sync completed with errors." >&2
  exit "$SYNC_RC"
fi
echo "[k1-sync] Standby sync complete."
