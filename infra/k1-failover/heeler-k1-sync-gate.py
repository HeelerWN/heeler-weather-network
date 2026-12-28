#!/usr/bin/env python3
"""
Heeler Weather Network — Least-Privilege Forced-Command SSH Gate for K1 Standby Sync

Install on Primary Workstation (/usr/local/bin/heeler-k1-sync-gate, chmod 755) and
prefix the K1 automated sync key in ~/.ssh/authorized_keys with:
  from="192.168.1.36",restrict,command="/usr/local/bin/heeler-k1-sync-gate" ssh-ed25519 AAAA...

Even if the K1 node is ever compromised, this key can ONLY:
  1. Run 'true' (reachability check)
  2. Run 'heeler-sqlite-snapshot' / 'heeler-sqlite-cleanup' (serialized WAL-safe .backup of heeler_cache.db)
  3. Pull read-only files via 'rsync --server --sender --confine-root=<root>' strictly inside 4 allowed roots:
       - /mnt/heeler-data/heeler-weather/data
       - /home/HeelerWN/Desktop/HeelerWN AI systm/backend-rs/data
       - /mnt/heeler-data/heeler-weather/training/models
       - /home/HeelerWN/Desktop/HeelerWN AI systm/frontend/dist
It CANNOT open an interactive shell, dereference symlinks (-L/-k/-K), send in-band merge rules
outside the confined root (--confine-root), write files, or read ~/.config/heeler-weather/*.env!
"""

from __future__ import annotations

import fcntl
import os
import re
import shlex
import signal
import sqlite3
import sys
import tempfile
from pathlib import Path

PRIMARY_DATA_DIR = Path("/mnt/heeler-data/heeler-weather/data").resolve()
PRIMARY_BACKEND_DATA = Path("/home/HeelerWN/Desktop/HeelerWN AI systm/backend-rs/data").resolve()
PRIMARY_MODELS_DIR = Path("/mnt/heeler-data/heeler-weather/training/models").resolve()
PRIMARY_FRONTEND_DIST = Path("/home/HeelerWN/Desktop/HeelerWN AI systm/frontend/dist").resolve()

ALLOWED_ROOTS = (
    PRIMARY_DATA_DIR,
    PRIMARY_BACKEND_DATA,
    PRIMARY_MODELS_DIR,
    PRIMARY_FRONTEND_DIST,
)
SNAPSHOT_DB = PRIMARY_DATA_DIR / ".heeler_cache_k1_sync.db"
SNAPSHOT_LOCK = PRIMARY_DATA_DIR / ".heeler_cache_k1_sync.lock"
SOURCE_DB = PRIMARY_DATA_DIR / "heeler_cache.db"

# Strict allowlist of safe read-only rsync short sender flags + optional protocol compatibility tail (e.g. e.iLsfxCIvu).
# Explicitly forbids -L/-k/-K (symlink traversal), -f/-F (filters), -c (checksum DoS), -s (--protect-args), -T/-B/-b.
_SHORT_FLAG_RE = re.compile(r"^-[logDtprvzin]+(?:e\d*\.[A-Za-z0-9]+)?$")


def _match_allowed_root(raw_path: str) -> tuple[Path, Path] | None:
    """Return (matched_root, canonical_target) if raw_path is absolute and strictly inside ALLOWED_ROOTS."""
    if not raw_path or "\x00" in raw_path:
        return None
    p = Path(raw_path)
    if not p.is_absolute() or ".." in p.parts:
        return None
    try:
        resolved = p.resolve(strict=False)
    except OSError:
        return None
    for root in ALLOWED_ROOTS:
        if resolved == root or root in resolved.parents:
            return root, resolved
    return None


def _sweep_stale_snapshot_tmps() -> None:
    """Remove any orphaned SQLite snapshot temp files left by interrupted sync runs (caller holds LOCK_EX)."""
    for stale in PRIMARY_DATA_DIR.glob(".heeler_cache_k1_sync.*.tmp"):
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass


def _run_sqlite_snapshot() -> int:
    if not SOURCE_DB.is_file():
        sys.stderr.write("heeler-k1-sync-gate: source DB missing.\n")
        return 1
    os.umask(0o077)
    lock_fd = os.open(str(SNAPSHOT_LOCK), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    tmp_path = ""
    try:
        os.fchmod(lock_fd, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        _sweep_stale_snapshot_tmps()
        fd, tmp_path = tempfile.mkstemp(prefix=".heeler_cache_k1_sync.", suffix=".tmp", dir=str(PRIMARY_DATA_DIR))
        os.fchmod(fd, 0o600)
        os.close(fd)
        src = sqlite3.connect(f"file:{SOURCE_DB}?mode=ro", uri=True, timeout=5.0)
        dst = sqlite3.connect(tmp_path, timeout=5.0)
        try:
            src.backup(dst, pages=256, sleep=0.02)
        finally:
            dst.close()
            src.close()
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, SNAPSHOT_DB)
        tmp_path = ""
        return 0
    except Exception as exc:
        sys.stderr.write(f"heeler-k1-sync-gate: sqlite snapshot failed: {exc}\n")
        return 1
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def _run_sqlite_cleanup() -> int:
    os.umask(0o077)
    lock_fd = os.open(str(SNAPSHOT_LOCK), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(lock_fd, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        _sweep_stale_snapshot_tmps()
        try:
            SNAPSHOT_DB.unlink(missing_ok=True)
        except OSError:
            pass
        return 0
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def main() -> int:
    def _abort_on_signal(_signum: int, _frame: object) -> None:
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, _abort_on_signal)
    signal.signal(signal.SIGHUP, _abort_on_signal)

    orig = os.environ.get("SSH_ORIGINAL_COMMAND", "").strip()
    if not orig:
        sys.stderr.write("heeler-k1-sync-gate: interactive shell denied.\n")
        return 1

    if orig == "true":
        return 0

    if orig == "heeler-sqlite-snapshot":
        return _run_sqlite_snapshot()

    if orig == "heeler-sqlite-cleanup":
        return _run_sqlite_cleanup()

    try:
        argv = shlex.split(orig)
    except ValueError:
        sys.stderr.write("heeler-k1-sync-gate: malformed command.\n")
        return 1

    # Strict read-only rsync sender validation:
    #   rsync --server --sender -<safe_flags> [--timeout=N] [--no-links] . <allowed_path>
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

    validated_flags: list[str] = []
    for fl in flags:
        if fl.startswith("--timeout="):
            val = fl.split("=", 1)[1]
            if not (val.isascii() and val.isdigit()) or not (1 <= int(val) <= 120):
                sys.stderr.write("heeler-k1-sync-gate: invalid timeout (must be 1..120).\n")
                return 1
            validated_flags.append(fl)
            continue
        if fl in ("--no-implied-dirs", "--no-links"):
            validated_flags.append(fl)
            continue
        if not _SHORT_FLAG_RE.match(fl):
            sys.stderr.write(f"heeler-k1-sync-gate: disallowed rsync option: {fl}\n")
            return 1
        validated_flags.append(fl)

    raw_target = targets[0]
    matched = _match_allowed_root(raw_target)
    if matched is None:
        sys.stderr.write("heeler-k1-sync-gate: target path outside allowed sync roots.\n")
        return 1
    matched_root, canonical_target = matched
    target_arg = str(canonical_target) + ("/" if raw_target.endswith("/") else "")

    exec_argv = [
        "rsync",
        "--server",
        "--sender",
        f"--confine-root={matched_root}",
        *validated_flags,
        "--",
        ".",
        target_arg,
    ]
    os.execv("/usr/bin/rsync", exec_argv)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
