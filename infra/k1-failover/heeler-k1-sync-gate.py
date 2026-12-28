#!/usr/bin/env python3
"""
Heeler Weather Network — Least-Privilege Forced-Command SSH Gate for K1 Standby Sync

Install on Primary Workstation (/usr/local/bin/heeler-k1-sync-gate, chmod 755) and
prefix the K1 automated sync key in ~/.ssh/authorized_keys with:
  from="192.168.1.36",restrict,command="/usr/local/bin/heeler-k1-sync-gate" ssh-ed25519 AAAA...

Even if the K1 node is ever compromised, this key can ONLY:
  1. Run 'true' (reachability check)
  2. Run 'heeler-sqlite-snapshot' / 'heeler-sqlite-cleanup' (WAL-safe .backup of heeler_cache.db)
  3. Pull read-only files via 'rsync --server --sender' strictly inside the 3 allowed Heeler paths:
       - /mnt/heeler-data/heeler-weather/data
       - /mnt/heeler-data/heeler-weather/training/models
       - /home/HeelerWN/Desktop/HeelerWN AI systm/frontend/dist
It CANNOT open an interactive shell, write files, or read ~/.config/heeler-weather/*.env!
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

PRIMARY_DATA_DIR = Path(os.environ.get("HEELER_GATE_DATA_DIR", "/mnt/heeler-data/heeler-weather/data")).resolve()
PRIMARY_MODELS_DIR = Path(os.environ.get("HEELER_GATE_MODELS_DIR", "/mnt/heeler-data/heeler-weather/training/models")).resolve()
PRIMARY_FRONTEND_DIST = Path(
    os.environ.get("HEELER_GATE_FRONTEND_DIST", "/home/HeelerWN/Desktop/HeelerWN AI systm/frontend/dist")
).resolve()

ALLOWED_ROOTS = (PRIMARY_DATA_DIR, PRIMARY_MODELS_DIR, PRIMARY_FRONTEND_DIST)
SNAPSHOT_DB = PRIMARY_DATA_DIR / ".heeler_cache_k1_sync.db"
SOURCE_DB = PRIMARY_DATA_DIR / "heeler_cache.db"

_SHORT_FLAG_RE = re.compile(r"^-[a-zA-Z0-9.]+$")


def _path_allowed(raw_path: str) -> bool:
    if not raw_path or "\x00" in raw_path or ".." in Path(raw_path).parts:
        return False
    try:
        resolved = Path(raw_path).resolve()
    except OSError:
        return False
    for root in ALLOWED_ROOTS:
        if resolved == root or root in resolved.parents:
            return True
    return False


def main() -> int:
    orig = os.environ.get("SSH_ORIGINAL_COMMAND", "").strip()
    if not orig:
        sys.stderr.write("heeler-k1-sync-gate: interactive shell denied.\n")
        return 1

    if orig == "true":
        return 0

    if orig == "heeler-sqlite-snapshot":
        if not SOURCE_DB.is_file():
            sys.stderr.write("heeler-k1-sync-gate: source DB missing.\n")
            return 1
        os.umask(0o077)
        res = subprocess.run(
            ["/usr/bin/sqlite3", str(SOURCE_DB), ".timeout 5000", f".backup '{SNAPSHOT_DB}'"],
            check=False,
        )
        if res.returncode == 0 and SNAPSHOT_DB.exists():
            os.chmod(SNAPSHOT_DB, 0o600)
        return res.returncode

    if orig == "heeler-sqlite-cleanup":
        try:
            SNAPSHOT_DB.unlink(missing_ok=True)
        except OSError:
            pass
        return 0

    try:
        argv = shlex.split(orig)
    except ValueError:
        sys.stderr.write("heeler-k1-sync-gate: malformed command.\n")
        return 1

    # Strict read-only rsync sender validation:
    #   rsync --server --sender -<safe_flags> [--timeout=N] . <allowed_path>
    if len(argv) < 5 or argv[0] != "rsync" or argv[1] != "--server" or argv[2] != "--sender":
        sys.stderr.write("heeler-k1-sync-gate: command not allowed.\n")
        return 1

    try:
        dot_idx = argv.index(".", 3)
    except ValueError:
        sys.stderr.write("heeler-k1-sync-gate: missing rsync sender separator.\n")
        return 1

    flags = argv[3:dot_idx]
    targets = argv[dot_idx + 1 :]
    if len(targets) != 1:
        sys.stderr.write("heeler-k1-sync-gate: exactly one sender path required.\n")
        return 1

    for fl in flags:
        if fl.startswith("--timeout="):
            val = fl.split("=", 1)[1]
            if not val.isdigit() or int(val) > 120:
                sys.stderr.write("heeler-k1-sync-gate: invalid timeout.\n")
                return 1
            continue
        if fl in ("--no-implied-dirs",):
            continue
        # Block --protect-args (-s) which hides paths on stdin, and reject unknown long options
        if not _SHORT_FLAG_RE.match(fl) or "s" in fl.split(".", 1)[0]:
            sys.stderr.write(f"heeler-k1-sync-gate: disallowed rsync option: {fl}\n")
            return 1

    if not _path_allowed(targets[0]):
        sys.stderr.write("heeler-k1-sync-gate: target path outside allowed sync roots.\n")
        return 1

    os.execv("/usr/bin/rsync", ["rsync"] + argv[1:])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
