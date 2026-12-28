# GMKtec K1 — Heeler Weather Network Blackout / Failover Node

Runs quietly alongside **Home Assistant (Podman)** on your Fedora GMKtec K1 (Ryzen 7 6800H · Radeon 680M · 40 GB DDR5).

* **Normal mode (`STANDBY`):** Only `heeler-failover-watchdog.service` (~15 MB RAM, 0% GPU) and optional `heeler-k1-sync.timer` run. Ollama, the Rust weather backend, Cloudflare failover tunnel, and Facebook poster stay **stopped** (0% GPU/RAM, 0 Open-Meteo API calls, 0 duplicate Facebook posts).
* **Automatic failover (`FAILOVER_ACTIVE`):** If `origin.heelerwn.com/api/health` fails 3 checks (~90s) while internet is up, the watchdog gracefully unloads any pinned co-host GPU model (e.g., Cortana's `gemma4:26b` on `127.0.0.1:11435` — keeping Home Assistant containers 100% online!), then starts `ollama-k1` (`heeler-met-surge:7b-v4` on Radeon 680M Vulkan), `heeler-weather-k1` (`127.0.0.1:8000`), `cloudflared-failover` (`failover.heelerwn.com`), and `heeler-fb-poster-k1.timer`. Cloudflare Edge (`edge-worker`) automatically shifts `heelerwn.com` traffic from Tier 1 (`origin.heelerwn.com`) → Tier 2 (`failover.heelerwn.com`) with the exact same `X-Heeler-Origin-Secret` WAF lock.
* **Automatic failback:** When Primary stays healthy for 6 consecutive checks (~3 minutes), the K1 stops the FB poster first, closes the failover tunnel, stops the backend & Ollama, automatically reloads the co-host GPU model back into `127.0.0.1:11435` (preserving its exact context window & `Forever` pin), and returns to `STANDBY`.

---

## Step 1 — Clone & Bootstrap on the K1 (Fedora)

```bash
git clone https://github.com/HeelerWN/heeler-weather-network.git ~/heeler-weather-network
cd ~/heeler-weather-network
bash infra/k1-failover/setup-k1-node.sh
```

Reboot once after `setup-k1-node.sh` finishes so the 20 GB dynamic Radeon 680M GTT memory pool (`ttm.pages_limit`) takes effect (Home Assistant Podman stays untouched).

---

## Step 2 — Copy Required Config Secrets (Never Commit to Git!)

From your main workstation, copy these `0600` files over USB or `scp` to `~/.config/heeler-weather/` on the K1:

1. **`origin-secret.env`** *(required — exact same 64-char `HEELER_ORIGIN_SHARED_SECRET` as main rig)*
2. **`facebook.env`** *(optional — only if you want K1 to continue Facebook alerts during a main-PC blackout)*

Set strict permissions on the K1:

```bash
chmod 700 ~/.config/heeler-weather
chmod 600 ~/.config/heeler-weather/*.env
```

---

## Step 3 — Load `heeler-met-surge:7b-v4` on the K1

Copy these two files from your main workstation (`/mnt/heeler-data/heeler-weather/training/models/`):
* `heeler-met-surge-7b-v4-q6_k.gguf` (6.25 GB)
* `Modelfile.surge7b-v4`

Put them in `~/heeler-data/models/` on the K1, then temporarily start `ollama-k1` to register the model:

```bash
systemctl --user start ollama-k1.service
sed 's|^FROM .*|FROM ./heeler-met-surge-7b-v4-q6_k.gguf|' ~/heeler-data/models/Modelfile.surge7b-v4 > ~/heeler-data/models/Modelfile.k1
(cd ~/heeler-data/models && ollama create heeler-met-surge:7b-v4 -f Modelfile.k1)
ollama list
systemctl --user stop ollama-k1.service
```

---

## Step 4 — Create `failover.heelerwn.com` Tunnel & Update Cloudflare WAF

1. In **Cloudflare Zero Trust → Networks → Tunnels**, click **Create a tunnel** → **Cloudflared** → Name: `heeler-weather-failover`.
2. Add **Public Hostname**:
   * **Subdomain:** `failover` · **Domain:** `heelerwn.com`
   * **Service:** `HTTP` → `127.0.0.1:8000`
3. Copy the tunnel token and run on the K1:
   ```bash
   cd ~/heeler-weather-network
   bash infra/k1-failover/setup-k1-tunnel.sh
   ```
4. In **Cloudflare Dashboard → heelerwn.com → Security → WAF → Custom rules**, edit your existing **"Block direct origin.heelerwn.com without shared secret"** rule expression to cover **both** origins:
   ```text
   (http.host in {"origin.heelerwn.com" "failover.heelerwn.com"} and not any(http.request.headers["x-heeler-origin-secret"][*] eq "YOUR_64_CHAR_HEX_SECRET"))
   ```
   *(Keep Action = Block and Status = Active!)*

---

## Step 5 — Optional 30-Minute LAN Standby Sync (Recommended)

Keeps K1 warm with your latest SQLite cache, ML models, `frontend/dist`, and `fb_autoposter_state.json`:

1. On your **main workstation**, enable SSH:
   ```bash
   sudo systemctl enable --now sshd
   ```
2. On your **K1**, generate an SSH key and authorize it on your main workstation (`192.168.1.121`):
   ```bash
   ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
   ssh-copy-id HeelerWN@192.168.1.121
   ```
3. Edit `~/.config/heeler-weather/k1-failover.env` on the K1 and set:
   ```bash
   PRIMARY_SSH_TARGET=HeelerWN@192.168.1.121
   ```
4. Test sync:
   ```bash
   bash ~/heeler-weather-network/infra/k1-failover/sync-from-primary.sh
   ```

---

## Step 6 — Test Failover & Add Optional Home Assistant Sensor

```bash
# Check watchdog status
python3 ~/heeler-weather-network/infra/k1-failover/failover-watchdog.py --status

# Manually test activating failover on K1 (leaves primary running safely!)
python3 ~/heeler-weather-network/infra/k1-failover/failover-watchdog.py --force-failover
curl -fsS http://127.0.0.1:8000/api/health

# Return K1 to standby
python3 ~/heeler-weather-network/infra/k1-failover/failover-watchdog.py --force-standby
```

### Home Assistant Integration (`configuration.yaml`)

If your Home Assistant Podman container uses `--network=host`, add a REST sensor pointing at `http://127.0.0.1:8790/status` (if using bridge networking, bind `STATUS_HTTP_BIND` to your Podman bridge IP such as `10.88.0.1`—**never** `0.0.0.0` on a LAN firewall):

```yaml
rest:
  - resource: http://127.0.0.1:8790/status
    scan_interval: 30
    sensor:
      - name: "Heeler Failover Mode"
        value_template: "{{ value_json.mode }}"
        json_attributes:
          - primary_healthy
          - failover_since_utc
          - last_primary_error
          - services
```

---

## Step 7 — Production Security Hardening (Recommended)

1. **Peer-Only Key-Auth SSH & Firewall (both machines, set DHCP reservations first):**
   ```bash
   # On Primary Workstation (192.168.1.121) — allow ONLY K1 (192.168.1.36):
   sudo bash infra/k1-failover/harden-host-ssh.sh \
     --listen-ip 192.168.1.121 --peer-ip 192.168.1.36 --allow-user HeelerWN

   # On K1 (192.168.1.36) — allow ONLY Primary (192.168.1.121):
   sudo bash infra/k1-failover/harden-host-ssh.sh \
     --listen-ip 192.168.1.36 --peer-ip 192.168.1.121 --allow-user HEELER_2
   ```
2. **Least-Privilege Forced-Command Sync Key on Primary:**
   Install `heeler-k1-sync-gate.py` at `/usr/local/bin/heeler-k1-sync-gate` (`chmod 755`), prefix the K1 sync key in Primary `~/.ssh/authorized_keys` with:
   ```text
   from="192.168.1.36",restrict,command="/usr/local/bin/heeler-k1-sync-gate" ssh-ed25519 AAAA...
   ```
   and set `PRIMARY_SYNC_RESTRICTED=1` in K1 `~/.config/heeler-weather/k1-failover.env`.
3. **Encrypted Disaster-Recovery Backups:**
   `bash infra/k1-failover/backup-from-primary.sh` automatically encrypts primary secret configs into `config.tar.gz.gpg` (AES-256) so Main PC tokens are never stored in plaintext on K1's live disk.
4. **Automated Fedora Security Patches on K1:**
   Run `sudo bash infra/scripts/setup-os-security-updates.sh` on K1 to enable weekly security-only `dnf5-automatic.timer` (`reboot = never`).
5. **Physical Blackout Readiness:**
   Verify `Restore AC Power Loss = Power On` in K1 BIOS, place **modem/ONT + router + K1** on UPS battery, and optionally enable LUKS + AMD fTPM 2.0 auto-unlock (`systemd-cryptenroll --tpm2-device=auto`).
