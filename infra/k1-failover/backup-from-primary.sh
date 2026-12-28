#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Complete Disaster-Recovery Backup (Primary Workstation -> GMKtec K1)
# Run ON the K1 (uses your existing K1 -> Primary passwordless SSH link):
#   bash ~/heeler-weather-network/infra/k1-failover/backup-from-primary.sh
#
# Modes:
#   default                 : Production data + SQLite DBs + AES-256 encrypted configs + systemd units + local tools
#                             + trained GGUF AI models (~21.5 GB total, skips already-copied files)
#   --essential-only        : Production data + encrypted configs + systemd units + local tools + radar nowcast (~100 MB)
#   --include-training-full : Everything above PLUS training/data (2.2G), training/output (1.3G),
#                             and raw unquantized *-merged model weights (~67 GB total)
#   --skip-configs          : Skip backing up primary ~/.config/heeler-weather/ secrets altogether
#   --plaintext-configs     : Store primary config secrets unencrypted in 0700 dir (NOT recommended on multi-use K1)

MODE="standard"
CONFIG_MODE="encrypted"
for arg in "$@"; do
  case "$arg" in
    --essential-only) MODE="essential" ;;
    --include-training-full) MODE="full" ;;
    --skip-configs) CONFIG_MODE="skip" ;;
    --plaintext-configs) CONFIG_MODE="plaintext" ;;
    -h|--help)
      sed -n '3,16p' "$0"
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

# Validate remote paths against unsafe shell characters
for p in "$PRIMARY_DATA_DIR" "$PRIMARY_MODELS_DIR" "$PRIMARY_TRAINING_DIR" "$PRIMARY_REPO_DIR"; do
  if [[ ! "$p" =~ ^/[A-Za-z0-9._/\ -]+$ || "$p" == *".."* ]]; then
    echo "ERROR: Refusing unsafe path: $p" >&2
    exit 1
  fi
done

PRIMARY_HOST="${PRIMARY_SSH_TARGET#*@}"
STRICT_OPT="accept-new"
if command -v ssh-keygen >/dev/null 2>&1 && ssh-keygen -F "$PRIMARY_HOST" >/dev/null 2>&1; then
  STRICT_OPT="yes"
fi
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o "StrictHostKeyChecking=$STRICT_OPT")
RSYNC_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=$STRICT_OPT"

REMOTE_TMP_DB=""
TMP_CFG_STAGE=""
cleanup_backup_tmp() {
  if [[ -n "$REMOTE_TMP_DB" ]]; then
    ssh "${SSH_OPTS[@]}" "$PRIMARY_SSH_TARGET" "rm -f '$REMOTE_TMP_DB'" 2>/dev/null || true
  fi
  if [[ -n "$TMP_CFG_STAGE" && -d "$TMP_CFG_STAGE" ]]; then
    rm -rf "$TMP_CFG_STAGE"
  fi
}
trap cleanup_backup_tmp EXIT

echo "=== Heeler Weather Network — Full Primary Backup to K1 (mode: $MODE, configs: $CONFIG_MODE) ==="
echo "Source : $PRIMARY_SSH_TARGET"
echo "Target : $BACKUP_ROOT"
df -h "$HOME" | awk 'NR==1 || NR==2 {print "  " $0}'
echo ""

if ! ssh "${SSH_OPTS[@]}" "$PRIMARY_SSH_TARGET" "true" 2>/dev/null; then
  echo "ERROR: Cannot connect to $PRIMARY_SSH_TARGET via SSH." >&2
  exit 1
fi

umask 077
mkdir -p \
  "$BACKUP_ROOT/data" \
  "$BACKUP_ROOT/systemd-user" \
  "$BACKUP_ROOT/local-tools" \
  "$BACKUP_ROOT/models"
chmod 700 "$HOME/heeler-backups" "$BACKUP_ROOT"

echo "==> [1/5] Backing up consistent SQLite heeler_cache.db + ALL production data/ML/RAG/GeoJSON files..."
REMOTE_TMP_DB="$PRIMARY_DATA_DIR/.heeler_cache_dr_backup_$$.db"
ssh "${SSH_OPTS[@]}" "$PRIMARY_SSH_TARGET" \
  "umask 077 && sqlite3 '$PRIMARY_DATA_DIR/heeler_cache.db' \".timeout 5000\" \".backup '$REMOTE_TMP_DB'\""
rsync -az --timeout=40 -e "$RSYNC_SSH" \
  "$PRIMARY_SSH_TARGET:$REMOTE_TMP_DB" \
  "$BACKUP_ROOT/data/.heeler_cache.db.incoming"
chmod 600 "$BACKUP_ROOT/data/.heeler_cache.db.incoming"
mv -f "$BACKUP_ROOT/data/.heeler_cache.db.incoming" "$BACKUP_ROOT/data/heeler_cache.db"
ssh "${SSH_OPTS[@]}" "$PRIMARY_SSH_TARGET" "rm -f '$REMOTE_TMP_DB'" 2>/dev/null || true
REMOTE_TMP_DB=""

# -L dereferences symlinks (ml_mos_arkansas.json, DEM, GeoJSONs, playbooks) so the DR backup holds real files
rsync -aLz --timeout=60 -e "$RSYNC_SSH" \
  --exclude='heeler_cache.db*' \
  --exclude='.heeler_cache_*' \
  --exclude='radar_cache/' \
  --exclude='nbm_cache/' \
  "$PRIMARY_SSH_TARGET:$PRIMARY_DATA_DIR/" "$BACKUP_ROOT/data/"

echo "==> [2/5] Backing up primary private configs (mode: $CONFIG_MODE)..."
if [[ "$CONFIG_MODE" == "skip" ]]; then
  echo "    Skipping primary secret configs (--skip-configs)."
elif [[ "$CONFIG_MODE" == "encrypted" ]]; then
  TMP_CFG_STAGE="$(mktemp -d "$BACKUP_ROOT/.cfg_stage.XXXXXX")"
  chmod 700 "$TMP_CFG_STAGE"
  rsync -az --timeout=30 -e "$RSYNC_SSH" \
    "$PRIMARY_SSH_TARGET:~/.config/heeler-weather/" "$TMP_CFG_STAGE/"
  if command -v gpg >/dev/null 2>&1; then
    echo "    Encrypting primary secret configs with AES-256 (enter a backup passphrase — works locally & over SSH)..."
    PASS1=""
    PASS2=""
    while true; do
      read -r -s -p "    New AES-256 backup passphrase: " PASS1 </dev/tty
      echo ""
      if [[ ${#PASS1} -lt 8 ]]; then
        echo "    Passphrase must be at least 8 characters. Try again."
        continue
      fi
      read -r -s -p "    Confirm backup passphrase    : " PASS2 </dev/tty
      echo ""
      if [[ "$PASS1" != "$PASS2" ]]; then
        echo "    Passphrases did not match. Try again."
        continue
      fi
      break
    done
    tar -C "$TMP_CFG_STAGE" -czf - . | \
      gpg --batch --yes --pinentry-mode loopback --passphrase-fd 3 \
        --symmetric --cipher-algo AES256 \
        --output "$BACKUP_ROOT/config.tar.gz.gpg.tmp" 3<<<"$PASS1"
    unset PASS1 PASS2
    chmod 600 "$BACKUP_ROOT/config.tar.gz.gpg.tmp"
    mv -f "$BACKUP_ROOT/config.tar.gz.gpg.tmp" "$BACKUP_ROOT/config.tar.gz.gpg"
    # Remove any legacy plaintext directory if present
    rm -rf "$BACKUP_ROOT/config"
    echo "    Saved encrypted archive: $BACKUP_ROOT/config.tar.gz.gpg (restore with: gpg -d config.tar.gz.gpg | tar -xzf -)"
  elif command -v openssl >/dev/null 2>&1; then
    echo "    Encrypting primary secret configs with OpenSSL AES-256-CBC PBKDF2..."
    tar -C "$TMP_CFG_STAGE" -czf - . | \
      openssl enc -aes-256-cbc -pbkdf2 -salt -out "$BACKUP_ROOT/config.tar.gz.enc.tmp"
    chmod 600 "$BACKUP_ROOT/config.tar.gz.enc.tmp"
    mv -f "$BACKUP_ROOT/config.tar.gz.enc.tmp" "$BACKUP_ROOT/config.tar.gz.enc"
    rm -rf "$BACKUP_ROOT/config"
    echo "    Saved encrypted archive: $BACKUP_ROOT/config.tar.gz.enc"
  else
    echo "ERROR: Neither gpg nor openssl found; refusing to write plaintext secrets without --plaintext-configs." >&2
    exit 1
  fi
  rm -rf "$TMP_CFG_STAGE"
  TMP_CFG_STAGE=""
else
  mkdir -p "$BACKUP_ROOT/config"
  chmod 700 "$BACKUP_ROOT/config"
  rsync -az --timeout=30 -e "$RSYNC_SSH" \
    "$PRIMARY_SSH_TARGET:~/.config/heeler-weather/" "$BACKUP_ROOT/config/"
  chmod 600 "$BACKUP_ROOT/config"/* 2>/dev/null || true
fi

echo "==> [3/5] Backing up primary systemd user units & local-only gitignored scripts..."
rsync -az --timeout=30 -e "$RSYNC_SSH" \
  "$PRIMARY_SSH_TARGET:~/.config/systemd/user/" "$BACKUP_ROOT/systemd-user/"
rsync -azs --timeout=30 -e "$RSYNC_SSH" \
  "$PRIMARY_SSH_TARGET:$PRIMARY_REPO_DIR/infra/scripts/ai-monitor.py" \
  "$BACKUP_ROOT/local-tools/" 2>/dev/null || true
rsync -azs --timeout=30 -e "$RSYNC_SSH" \
  "$PRIMARY_SSH_TARGET:$PRIMARY_REPO_DIR/heeler_architecture_3d.html" \
  "$BACKUP_ROOT/local-tools/" 2>/dev/null || true

echo "==> [4/5] Backing up trained AI/ML models..."
# Always include lightweight PyTorch radar nowcast + Modelfiles
rsync -aLz --timeout=60 -e "$RSYNC_SSH" \
  --include='ar_radar_nowcast_v3.pt' \
  --include='Modelfile.*' \
  --exclude='*' \
  "$PRIMARY_SSH_TARGET:$PRIMARY_MODELS_DIR/" "$BACKUP_ROOT/models/"

if [[ "$MODE" == "standard" || "$MODE" == "full" ]]; then
  echo "    Transferring custom quantized GGUF models (~21 GB total; skips unchanged files)..."
  rsync -az --info=progress2 --timeout=120 -e "$RSYNC_SSH" \
    --include='*.gguf' \
    --exclude='*' \
    "$PRIMARY_SSH_TARGET:$PRIMARY_MODELS_DIR/" "$BACKUP_ROOT/models/"
fi

if [[ "$MODE" == "full" ]]; then
  echo "    Transferring full training datasets, logs & merged weights (~46 GB extra)..."
  mkdir -p "$BACKUP_ROOT/training-full"
  rsync -az --info=progress2 --timeout=120 -e "$RSYNC_SSH" \
    "$PRIMARY_SSH_TARGET:$PRIMARY_TRAINING_DIR/data" \
    "$PRIMARY_SSH_TARGET:$PRIMARY_TRAINING_DIR/output" \
    "$BACKUP_ROOT/training-full/"
  rsync -az --info=progress2 --timeout=120 -e "$RSYNC_SSH" \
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
