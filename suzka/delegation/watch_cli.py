"""Human-only command line for Delegation S3 (#430): read-only file watches.  Structured arguments only.

    python -m suzka.delegation.watch_cli watches register --kind {exists,not-exists,mtime,size,sha256}
                                                          --path /abs/file --interval-seconds 60 [--label TEXT]
    python -m suzka.delegation.watch_cli watches list
    python -m suzka.delegation.watch_cli watches cancel WATCH_ID
    python -m suzka.delegation.watch_cli notifications list [--all]
    python -m suzka.delegation.watch_cli notifications ack ID

The store and the allowlist of directories come from ``--config`` (default ``config.yaml``, the ``delegation_watch``
section, which must have ``enabled: true``) or from ``--db`` plus one or more ``--root`` (a lab; the flag is not
checked).  ``list`` never creates the file.  Registration only stats the file (and hashes it for ``sha256``) to take
its baseline; the file is never written to.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import sys

from suzka.delegation.contracts import ContractRefusal
from suzka.delegation.watcher import (
    MAX_INTERVAL_S, MAX_LABEL, MIN_INTERVAL_S, FileWatcher, WatchLimits, WatchNotification, WatchRow,
)

DEFAULT_CONFIG = Path("config.yaml")
MAX_ID = 2**63 - 1
KIND_NAMES = {"exists": "EXISTS", "not-exists": "NOT_EXISTS", "mtime": "MTIME_CHANGED", "size": "SIZE_CHANGED", "sha256": "SHA256_CHANGED"}


class CliError(Exception):
    """A closed, printable reason; the exit code is 1."""


def resolve(args: argparse.Namespace) -> tuple[Path, list[Path], WatchLimits]:
    if args.db is not None:
        return args.db, list(args.root), WatchLimits()
    from suzka.config import load_settings  # imported late: --db alone needs no config

    try:
        settings = load_settings(args.config)
    except Exception as error:
        raise CliError(f"cannot read {args.config}: {type(error).__name__}") from error
    watch = settings.delegation_watch
    if not watch.enabled:
        raise CliError("delegation_watch.enabled is false in that config (use --db and --root for a lab file)")
    return watch.path, list(watch.roots), WatchLimits(watch.per_watch_cap, watch.global_cap, watch.window_seconds, watch.max_hash_bytes)


def _interval(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--interval-seconds must be an integer") from error
    if not MIN_INTERVAL_S <= value <= MAX_INTERVAL_S:
        raise argparse.ArgumentTypeError(f"--interval-seconds must be between {MIN_INTERVAL_S} and {MAX_INTERVAL_S}")
    return value


def _label(text: str) -> str:
    if len(text) > MAX_LABEL:
        raise argparse.ArgumentTypeError(f"--label must be at most {MAX_LABEL} characters")
    return text


def _row_id(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("id must be an integer") from error
    if not 1 <= value <= MAX_ID:
        raise argparse.ArgumentTypeError("id out of range")
    return value


def _fmt_watch(w: WatchRow) -> str:
    return f"{w.watch_id}  {w.state:<9} {w.kind:<14} every {w.interval_s}s  deduped {w.deduped}  dropped {w.dropped}  {w.label}"


def _fmt_note(n: WatchNotification) -> str:
    state = "read" if n.acked_utc else "NEW "
    return f"{n.notification_id:>5}  {state}  {n.created_utc}  {n.kind}  {n.watch_id or '-'}  x{n.count}  {n.label}"


def run(args: argparse.Namespace) -> list[str]:
    path, roots, limits = resolve(args)
    writes = (args.group, args.action) in {("watches", "register"), ("watches", "cancel"), ("notifications", "ack")}
    if not writes and not path.exists():
        return ["(no watch store yet)"]
    watcher = FileWatcher(path, roots, limits=limits)
    if args.group == "notifications":
        if args.action == "list":
            return [_fmt_note(n) for n in watcher.list_notifications(unacked_only=not args.all)] or ["(no notifications)"]
        item = watcher.ack(args.id)
        return [f"acknowledged {item.notification_id} at {item.acked_utc}"]
    if args.action == "list":
        return [_fmt_watch(w) for w in watcher.list_watches()] or ["(no watches)"]
    if args.action == "cancel":
        return [f"{(row := watcher.cancel(args.id)).watch_id} is {row.state}"]
    row = watcher.register(kind=KIND_NAMES[args.kind], path=args.path, interval_s=args.interval_seconds, label=args.label)
    return [f"registered {row.watch_id} ({row.kind}) every {row.interval_s}s"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="suzka.delegation.watch_cli", description="Delegation S3: read-only file watches.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--db", type=Path, default=None, help="watch store (a lab); skips the config and its enabled flag")
    parser.add_argument("--root", type=Path, action="append", default=[], help="allowed directory (with --db only; repeatable)")
    groups = parser.add_subparsers(dest="group", required=True)
    watches = groups.add_parser("watches").add_subparsers(dest="action", required=True)
    watches.add_parser("list")
    register = watches.add_parser("register")
    register.add_argument("--kind", choices=sorted(KIND_NAMES), required=True)
    register.add_argument("--path", required=True)
    register.add_argument("--interval-seconds", type=_interval, required=True)
    register.add_argument("--label", type=_label, default="")
    watches.add_parser("cancel").add_argument("id")
    notes = groups.add_parser("notifications").add_subparsers(dest="action", required=True)
    listing = notes.add_parser("list")
    listing.add_argument("--all", action="store_true", help="include acknowledged notifications")
    notes.add_parser("ack").add_argument("id", type=_row_id)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        print("\n".join(run(args)))
    except (CliError, ContractRefusal) as error:
        print(f"delegation: {error}", file=sys.stderr)
        return 1
    except (ValueError, OverflowError, OSError, sqlite3.Error) as error:
        print(f"delegation: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
