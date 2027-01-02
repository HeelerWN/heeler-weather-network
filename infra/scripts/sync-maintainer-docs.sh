#!/usr/bin/env bash
# Sync all single-project Maintainer Documents into mirrored Desktop folders on Node 1 & Node 2
# (plus canonical repo mirrors on Node 2 & Node 3). Strictly skips all secrets/env/token files.
set -euo pipefail

NODE1_DESKTOP_DIR="/home/HeelerWN/Desktop/Maintainer Docs"
NODE2_DESKTOP_DIR="/home/HEELER_2/Desktop/Maintainer Docs"

declare -a DOC_MAP=(
  "Heeler-Weather-Network-Maintainer.md|/home/HeelerWN/Desktop/HeelerWN AI systm/MAINTAINER_HANDOFF.md|Heeler Weather Network (heelerwn.com + Node 2 K1 Failover)|Node 1 & Node 2"
  "Cortana-Voice-Assistant-Maintainer.md|k1:/home/HEELER_2/Desktop/Home assist/Cortana-Maintainer.md|Cortana Local Voice Assistant|Node 2 (GMKtec K1)"
  "Weather-Station-Hub-Maintainer.md|/home/HeelerWN/weather-station-hub/MAINTAINER.md|Heeler Weather Station Hub (Davis WLL)|Node 3 (WTF-WEATHER-SERVER) + Node 1/2"
  "Heeler-Cluster-Command-Maintainer.md|/home/HeelerWN/heeler-cluster-command/MAINTAINER.md|Heeler Cluster Command (3-Node AI Desk)|Node 1 (HeelerWN)"
  "OpenCut-Studio-Maintainer.md|/home/HeelerWN/Desktop/circut program/MAINTAINERS.md|OpenCut Studio (FOSS Cutting & AI Workbench)|Node 1 (HeelerWN)"
  "WikiDown-Maintainer.md|/home/HeelerWN/Desktop/WIKIDOWN/WikiDown-Maintainer.md|WikiDown (Portable Offline English Wikipedia)|Node 1 (HeelerWN)"
  "Pelagic-Maritime-Simulator-Maintainer.md|/home/HeelerWN/Desktop/ship sim/MAINTAINER.md|PELAGIC 1:1 Maritime Simulator (UE 5.9 + Rust)|Node 1 (HeelerWN)"
)

mkdir -p "$NODE1_DESKTOP_DIR"
TMP_STAGING="$(mktemp -d)"
trap 'rm -rf "$TMP_STAGING"' EXIT

STAMP="$(date '+%Y-%m-%d %H:%M %Z')"
INDEX_FILE="$TMP_STAGING/00-INDEX.md"

cat > "$INDEX_FILE" <<EOF
# Cluster Maintainer Documents Index

> **Rule:** Strictly **one project per maintainer document**.  
> **Mirrored Desktop Folders:** Identical copies kept in \`/home/HeelerWN/Desktop/Maintainer Docs/\` (Node 1) and \`/home/HEELER_2/Desktop/Maintainer Docs/\` (Node 2).  
> **Last Synced:** \`$STAMP\`  
> **Re-Sync Command (from Node 1):** \`bash "/home/HeelerWN/Desktop/HeelerWN AI systm/infra/scripts/sync-maintainer-docs.sh"\`

| Desktop Copy File | Project | Host Node(s) | Canonical Source Path |
| :--- | :--- | :--- | :--- |
EOF

for entry in "${DOC_MAP[@]}"; do
  IFS='|' read -r dest_name src_spec project_name host_nodes <<< "$entry"
  if [[ "$src_spec" == k1:* ]]; then
    remote_path="${src_spec#k1:}"
    ssh -o BatchMode=yes -o ConnectTimeout=8 k1 "cat $(printf '%q' "$remote_path")" > "$TMP_STAGING/$dest_name"
    display_src="Node 2: \`$remote_path\`"
  else
    cp -f "$src_spec" "$TMP_STAGING/$dest_name"
    display_src="Node 1: \`$src_spec\`"
  fi
  if [[ ! -s "$TMP_STAGING/$dest_name" ]]; then
    echo "ERROR: Empty or missing maintainer doc: $src_spec" >&2
    exit 1
  fi
  echo "| \`$dest_name\` | **$project_name** | $host_nodes | $display_src |" >> "$INDEX_FILE"
done

# 1. Atomically populate Node 1 Desktop folder (remove any stale extra files)
rsync -a --delete "$TMP_STAGING/" "$NODE1_DESKTOP_DIR/"

# 2. Mirror identically to Node 2 (K1) Desktop folder + keep K1 heeler-weather-network handoff synced
ssh -o BatchMode=yes -o ConnectTimeout=8 k1 "mkdir -p $(printf '%q' "$NODE2_DESKTOP_DIR")"
rsync -azs --delete \
  -e "ssh -o BatchMode=yes -o ConnectTimeout=8" \
  "$NODE1_DESKTOP_DIR/" \
  "k1:$NODE2_DESKTOP_DIR/"

rsync -azs \
  -e "ssh -o BatchMode=yes -o ConnectTimeout=8" \
  "/home/HeelerWN/Desktop/HeelerWN AI systm/MAINTAINER_HANDOFF.md" \
  "k1:/home/HEELER_2/heeler-weather-network/MAINTAINER_HANDOFF.md"

# 3. Also sync Weather Station Hub MAINTAINER.md to Node 3 if reachable (non-fatal if offline)
if ssh -o BatchMode=yes -o ConnectTimeout=5 weather-station 'exit 0' >/dev/null 2>&1; then
  tar -C /home/HeelerWN/weather-station-hub -cf - MAINTAINER.md | \
    ssh -o BatchMode=yes -o ConnectTimeout=8 weather-station 'tar.exe -xf - -C "C:\Users\ex325\OneDrive\Desktop\weather station"'
  echo "Synced MAINTAINER.md to Node 3 (WTF-WEATHER-SERVER)."
else
  echo "NOTE: Node 3 (weather-station) unreachable right now; skipped Node 3 canonical copy."
fi

echo "=== Node 1 Desktop Maintainer Docs ($NODE1_DESKTOP_DIR) ==="
ls -lh "$NODE1_DESKTOP_DIR"
echo "=== Node 2 Desktop Maintainer Docs (k1:$NODE2_DESKTOP_DIR) ==="
ssh -o BatchMode=yes -o ConnectTimeout=8 k1 "ls -lh $(printf '%q' "$NODE2_DESKTOP_DIR")"
