#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Complete Disaster-Recovery Backup (Primary Workstation -> GMKtec K1)
# Run ON the K1 (uses your existing K1 -> Primary passwordless SSH link):
#   bash ~/heeler-weather-network/infra/k1-failover/backup-from-primary.sh
#
# Modes:
#   default                 : Production data + SQLite DBs + configs (0700) + systemd units + local tools
#                             + trained GGUF AI models (~21.5 GB total, skips already-copied files)
#   --essential-only        : Production data + configs + systemd units + local tools + radar nowcast (~100 MB)
#   --include-training-full : Everything above PLUS training/data (2.2G), training/output (1.3G),
#                             and raw unquantized *-merged model weights (~67 GB total)

MODE="standard"
for arg in "$@"; do
  case "$arg" in
    --essential-only) MODE="essential" ;;
    --include-training-full) MODE="full" ;;
    -h|--help)
      sed -n '3,13p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

CONF_FILE="$HOME/.config/heeler-weather/k1-failover.env"
if [[ -f "$CONF_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$CONF_FILE"
fi

PRIMARY_SSH_TARGET="${PRIMARY_SSH_TARGET:-HeelerWN@192.168.1.121}"
PRIMARY_DATA_DIR="${PRIMARY_DATA_DIR:-/mnt/heeler-data/heeler-weather/data}"
PRIMARY_MODELS_DIR="${PRIMARY_MODELS_DIR:-/mnt/heeler-data/heeler-weather/training/models}"
PRIMARY_TRAINING_DIR="$(dirname "$PRIMARY_MODELS_DIR")"
PRIMARY_REPO_DIR="${PRIMARY_REPO_DIR:-/home/HeelerWN/Desktop/HeelerWN AI systm}"

BACKUP_ROOT="${BACKUP_ROOT:-$HOME/heeler-backups/primary}"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new"

echo "=== Heeler Weather Network — Full Primary Backup to K1 (mode: $MODE) ==="
echo "Source : $PRIMARY_SSH_TARGET"
echo "Target : $BACKUP_ROOT"
df -h "$HOME" | awk 'NR==1 || NR==2 {print "  " $0}'
echo ""

if ! ssh $SSH_OPTS "$PRIMARY_SSH_TARGET" "true" 2>/dev/null; then
  echo "ERROR: Cannot connect to $PRIMARY_SSH_TARGET via SSH." >&2
  exit 1
fi

umask 077
mkdir -p \
  "$BACKUP_ROOT/data" \
  "$BACKUP_ROOT/config" \
  "$BACKUP_ROOT/systemd-user" \
  "$BACKUP_ROOT/local-tools" \
  "$BACKUP_ROOT/models"
chmod 700 "$HOME/heeler-backups" "$BACKUP_ROOT" "$BACKUP_ROOT/config"

echo "==> [1/5] Backing up consistent SQLite heeler_cache.db + ALL production data/ML/RAG/GeoJSON files..."
REMOTE_TMP_DB="$PRIMARY_DATA_DIR/.heeler_cache_dr_backup_$$.db"
ssh $SSH_OPTS "$PRIMARY_SSH_TARGET" \
  "umask 077 && sqlite3 '$PRIMARY_DATA_DIR/heeler_cache.db' \".timeout 5000\" \".backup '$REMOTE_TMP_DB'\""
rsync -az --timeout=40 -e "ssh $SSH_OPTS" \
  "$PRIMARY_SSH_TARGET:$REMOTE_TMP_DB" \
  "$BACKUP_ROOT/data/.heeler_cache.db.incoming"
mv -f "$BACKUP_ROOT/data/.heeler_cache.db.incoming" "$BACKUP_ROOT/data/heeler_cache.db"
ssh $SSH_OPTS "$PRIMARY_SSH_TARGET" "rm -f '$REMOTE_TMP_DB'" 2>/dev/null || true

rsync -az --timeout=60 -e "ssh $SSH_OPTS" \
  --exclude='heeler_cache.db*' \
  --exclude='.heeler_cache_*' \
  --exclude='radar_cache/' \
  --exclude='nbm_cache/' \
  "$PRIMARY_SSH_TARGET:$PRIMARY_DATA_DIR/" "$BACKUP_ROOT/data/"

echo "==> [2/5] Backing up primary private configs (0700 isolated dir — does NOT overwrite K1 configs)..."
rsync -az --timeout=30 -e "ssh $SSH_OPTS" \
  "$PRIMARY_SSH_TARGET:~/.config/heeler-weather/" "$BACKUP_ROOT/config/"
chmod 700 "$BACKUP_ROOT/config"
chmod 600 "$BACKUP_ROOT/config"/* 2>/dev/null || true

echo "==> [3/5] Backing up primary systemd user units & local-only gitignored scripts..."
rsync -az --timeout=30 -e "ssh $SSH_OPTS" \
  "$PRIMARY_SSH_TARGET:~/.config/systemd/user/" "$BACKUP_ROOT/systemd-user/"
rsync -azs --timeout=30 -e "ssh $SSH_OPTS" \
  "$PRIMARY_SSH_TARGET:$PRIMARY_REPO_DIR/infra/scripts/ai-monitor.py" \
  "$BACKUP_ROOT/local-tools/" 2>/dev/null || true
rsync -azs --timeout=30 -e "ssh $SSH_OPTS" \
  "$PRIMARY_SSH_TARGET:$PRIMARY_REPO_DIR/heeler_architecture_3d.html" \
  "$BACKUP_ROOT/local-tools/" 2>/dev/null || true

echo "==> [4/5] Backing up trained AI/ML models..."
# Always include lightweight PyTorch radar nowcast + Modelfiles
rsync -az --timeout=60 -e "ssh $SSH_OPTS" \
  --include='ar_radar_nowcast_v3.pt' \
  --include='Modelfile.*' \
  --exclude='*' \
  "$PRIMARY_SSH_TARGET:$PRIMARY_MODELS_DIR/" "$BACKUP_ROOT/models/"

if [[ "$MODE" == "standard" || "$MODE" == "full" ]]; then
  echo "    Transferring custom quantized GGUF models (~21 GB total; skips unchanged files)..."
  rsync -az --info=progress2 --timeout=120 -e "ssh $SSH_OPTS" \
    --include='*.gguf' \
    --exclude='*' \
    "$PRIMARY_SSH_TARGET:$PRIMARY_MODELS_DIR/" "$BACKUP_ROOT/models/"
fi

if [[ "$MODE" == "full" ]]; then
  echo "    Transferring full training datasets, logs & merged weights (~46 GB extra)..."
  mkdir -p "$BACKUP_ROOT/training-full"
  rsync -az --info=progress2 --timeout=120 -e "ssh $SSH_OPTS" \
    "$PRIMARY_SSH_TARGET:$PRIMARY_TRAINING_DIR/data" \
    "$PRIMARY_SSH_TARGET:$PRIMARY_TRAINING_DIR/output" \
    "$BACKUP_ROOT/training-full/"
  rsync -az --info=progress2 --timeout=120 -e "ssh $SSH_OPTS" \
    --include='*-merged/***' \
    --exclude='*' \
    "$PRIMARY_SSH_TARGET:$PRIMARY_MODELS_DIR/" "$BACKUP_ROOT/models/"
fi

echo "==> [5/5] Refreshing live K1 standby runtime data too..."
if ! systemctl --user is-active --quiet heeler-weather-k1.service; then
  bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/sync-from-primary.sh" || true
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$BACKUP_ROOT/LAST_BACKUP_UTC.txt"
echo ""
echo "=== Backup Complete! ==="
du -sh "$BACKUP_ROOT" "$BACKUP_ROOT"/* 2>/dev/null || true
