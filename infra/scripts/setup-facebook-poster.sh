#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Interactive Meta Facebook Page Token Setup
# Converts a temporary Graph API Explorer User Token into a NEVER-EXPIRING
# Facebook Page Access Token and saves it strictly locally at:
#   ~/.config/heeler-weather/facebook.env (chmod 600, outside git repo)
# Security: credentials are passed exclusively via stdin pipe (NEVER argv or URL query strings).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="$REPO_ROOT/backend/.venv/bin/python"
POSTER_SCRIPT="$SCRIPT_DIR/fb-autoposter.py"
ENV_DIR="$HOME/.config/heeler-weather"
ENV_FILE="$ENV_DIR/facebook.env"
GRAPH_VER="v22.0"

echo "================================================================="
echo " Heeler Weather Network — Facebook AI Auto-Poster Setup ($0/mo)"
echo "================================================================="
echo ""
echo "Before continuing, make sure you have:"
echo "  1. A Meta Developer App (Business type) at https://developers.facebook.com/apps"
echo "  2. App ID & App Secret (App Settings -> Basic)"
echo "  3. A temporary User Access Token from https://developers.facebook.com/tools/explorer/"
echo "     with permissions: pages_show_list, pages_read_engagement, pages_manage_posts"
echo ""

read -r -p "Meta App ID: " APP_ID
read -r -s -p "Meta App Secret (hidden): " APP_SECRET
echo ""
read -r -s -p "Temporary User Access Token (hidden): " SHORT_TOKEN
echo ""
echo ""

if [[ -z "$APP_ID" || -z "$APP_SECRET" || -z "$SHORT_TOKEN" ]]; then
  echo "ERROR: App ID, App Secret, and User Token are all required." >&2
  exit 1
fi

echo "[1/3] Exchanging short-lived token for never-expiring Page Access Token..."
# Single Python process receives credentials via stdin FD 3 so nothing touches /proc/<pid>/cmdline
"$PYTHON_BIN" - "$GRAPH_VER" "$ENV_FILE" <<'PYEOF' 3< <(printf '%s\n%s\n%s\n' "$APP_ID" "$APP_SECRET" "$SHORT_TOKEN")
import json, os, pathlib, sys, tempfile, urllib.error, urllib.parse, urllib.request

ver = sys.argv[1]
env_path = pathlib.Path(sys.argv[2])

with os.fdopen(3, "r", encoding="utf-8") as cred_fd:
    lines = cred_fd.read().splitlines()
if len(lines) < 3:
    print("ERROR: Incomplete credentials passed.", file=sys.stderr)
    sys.exit(1)
app_id, app_secret, short_tok = lines[0].strip(), lines[1].strip(), lines[2].strip()

def request_json(url: str, token: str | None = None, form_data: dict[str, str] | None = None):
    headers = {"User-Agent": "HeelerFBSetup/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None
    method = "GET"
    if form_data is not None:
        body = urllib.parse.urlencode(form_data).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        method = "POST"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print("META_ERROR:" + e.read().decode("utf-8", errors="replace"), file=sys.stderr)
        sys.exit(2)

# Step A: Exchange for 60-day User Token via POST form body (keeps secret out of URLs)
long_user = request_json(
    f"https://graph.facebook.com/{ver}/oauth/access_token",
    form_data={
        "grant_type": "fb_exchange_token",
        "client_id": app_id,
        "client_secret": app_secret,
        "fb_exchange_token": short_tok,
    },
)
long_user_tok = long_user.get("access_token")
if not long_user_tok:
    print("Failed to get long-lived user token.", file=sys.stderr)
    sys.exit(2)

# Step B: Fetch Pages & Never-Expiring Page Access Tokens via Authorization: Bearer header
pages = request_json(
    f"https://graph.facebook.com/{ver}/me/accounts?fields=id,name,access_token",
    token=long_user_tok,
).get("data", [])

if not pages:
    try:
        biz_data = request_json(
            f"https://graph.facebook.com/{ver}/me/businesses?fields=id,name,owned_pages%7Bid,name,access_token%7D,client_pages%7Bid,name,access_token%7D",
            token=long_user_tok,
        ).get("data", [])
        seen = set()
        for b in biz_data:
            for grp in ("owned_pages", "client_pages"):
                for p in (b.get(grp) or {}).get("data", []):
                    if p.get("id") and p.get("access_token") and p["id"] not in seen:
                        seen.add(p["id"])
                        pages.append(p)
    except SystemExit:
        pass
    except Exception:
        pass

if not pages:
    try:
        perms = request_json(
            f"https://graph.facebook.com/{ver}/me/permissions",
            token=long_user_tok,
        ).get("data", [])
        granted = [p["permission"] for p in perms if p.get("status") == "granted"]
        print(f"Granted permissions on this token: {', '.join(granted) or 'none'}", file=sys.stderr)
    except Exception:
        pass
    print(
        "No Facebook Pages returned.\n"
        "Fix in Graph API Explorer:\n"
        "  1. Add 'business_management' to Permissions too (if your Page is in a Business Portfolio).\n"
        "  2. Click 'User or Page' dropdown -> 'Get Page Access Token' (this opens the Page checkbox popup).\n"
        "  3. In the popup, click 'Edit previous settings' and CHECK your Heeler Weather Network Page.\n"
        "  4. After approving, switch 'User or Page' back to 'User Token', copy that token, and re-run this script!",
        file=sys.stderr,
    )
    sys.exit(3)

print(f"Found {len(pages)} Facebook Page(s):")
for i, p in enumerate(pages, 1):
    print(f"  [{i}] {p.get('name', 'Unnamed')} (ID: {p.get('id', '')})")

idx = 1
if len(pages) > 1:
    with open("/dev/tty", "r", encoding="utf-8") as tty:
        sys.stdout.write(f"Choose Page number [1-{len(pages)}]: ")
        sys.stdout.flush()
        raw_idx = tty.readline().strip()
    try:
        idx = int(raw_idx)
    except ValueError:
        print("ERROR: Invalid page number.", file=sys.stderr)
        sys.exit(4)
    if not (1 <= idx <= len(pages)):
        print(f"ERROR: Page number must be between 1 and {len(pages)}.", file=sys.stderr)
        sys.exit(4)

chosen = pages[idx - 1]
page_id = str(chosen["id"]).strip()
page_name = str(chosen.get("name") or "Facebook Page").strip()
page_token = str(chosen["access_token"]).strip()

env_path.parent.mkdir(parents=True, exist_ok=True)
os.chmod(env_path.parent, 0o700)
content = (
    "# Heeler Weather Network — Strictly Local Meta Facebook Page Credentials\n"
    "# NEVER commit this file to git.\n"
    "FB_ENABLED=1\n"
    "FB_DRY_RUN=0\n"
    f"FB_GRAPH_VERSION={ver}\n"
    "FB_MORNING_HOUR=6\n"
    "FB_MORNING_MIN=30\n"
    f"FB_PAGE_ID={page_id}\n"
    f"FB_PAGE_ACCESS_TOKEN={page_token}\n"
)
fd, tmp_name = tempfile.mkstemp(dir=str(env_path.parent), prefix=".facebook.env.")
try:
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_name, env_path)
except Exception:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
print(f"Saved credentials for '{page_name}' cleanly with mode 0600.")
PYEOF

echo ""
echo "[2/3] Verifying live connection to Facebook Page..."
"$PYTHON_BIN" "$POSTER_SCRIPT" --verify-token

echo ""
echo "[3/3] Enabling 5-minute background systemd user timer..."
systemctl --user daemon-reload
systemctl --user enable --now heeler-fb-poster.timer
systemctl --user status --no-pager heeler-fb-poster.timer | head -n 8

echo ""
echo "ALL SET! Your AI auto-poster is live."
echo "  • Test a live morning post right now:"
echo "      \"$PYTHON_BIN\" \"$POSTER_SCRIPT\" --post-now morning"
echo "  • Pause auto-posting anytime: set FB_ENABLED=0 in $ENV_FILE"
