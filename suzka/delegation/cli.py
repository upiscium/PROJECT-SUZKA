"""Human-only command line for Delegation S1 (#430).  Structured arguments only: no natural language is parsed.

    python -m suzka.delegation.cli notifications list [--all]
    python -m suzka.delegation.cli notifications ack ID
    python -m suzka.delegation.cli triggers list
    python -m suzka.delegation.cli triggers register (--at 2026-12-10T15:00:00+09:00 | --in-seconds N)
                                                     [--within-minutes 60] [--label TEXT] [--key KEY]
    python -m suzka.delegation.cli triggers cancel DELEGATION_ID

It opens the ledger file directly (there is no route and no model call).  The file comes from ``--config`` (default
``config.yaml``, the ``delegation`` section, which must have ``enabled: true``) or from ``--db`` (a lab file; the flag
is not checked).  ``list`` never creates the file.  A naive ``--at`` is read as this machine's local time.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path
import secrets
import sys

from suzka.delegation.contracts import ContractRefusal
from suzka.delegation.ledger import DelegationLedger, Notification

DEFAULT_CONFIG = Path("config.yaml")


class CliError(Exception):
    """A closed, printable reason; the exit code is 1."""


def resolve_path(config: Path, db: Path | None) -> Path:
    if db is not None:
        return db
    from suzka.config import load_settings  # imported late: --db alone needs no config

    try:
        settings = load_settings(config)
    except Exception as error:
        raise CliError(f"cannot read {config}: {type(error).__name__}") from error
    if not settings.delegation.enabled:
        raise CliError("delegation.enabled is false in that config (use --db for a lab file)")
    return settings.delegation.path


def parse_when(at: str | None, in_seconds: float | None, now: datetime) -> datetime:
    if (at is None) == (in_seconds is None):
        raise CliError("give exactly one of --at and --in-seconds")
    if in_seconds is not None:
        if in_seconds < 0:
            raise CliError("--in-seconds must not be negative")
        return now + timedelta(seconds=in_seconds)
    try:
        when = datetime.fromisoformat(str(at))
    except ValueError as error:
        raise CliError("--at must be an ISO 8601 time such as 2026-12-10T15:00:00+09:00") from error
    return when.astimezone() if when.tzinfo is None else when


def _fmt_notification(n: Notification) -> str:
    state = "read" if n.acked_utc else "NEW "
    return f"{n.notification_id:>5}  {state}  {n.created_utc}  {n.delegation_id}  {n.label}"


def run(args: argparse.Namespace) -> list[str]:
    path = resolve_path(args.config, args.db)
    writes = (args.group, args.action) in {("notifications", "ack"), ("triggers", "register"), ("triggers", "cancel")}
    if not writes and not path.exists():
        return ["(no ledger yet)"]
    ledger = DelegationLedger(path)
    if args.group == "notifications":
        if args.action == "list":
            items = ledger.list_notifications(unacked_only=not args.all)
            return [_fmt_notification(i) for i in items] or ["(no notifications)"]
        item = ledger.ack(args.id)
        return [f"acknowledged {item.notification_id} at {item.acked_utc}"]
    if args.action == "list":
        return [
            f"{d.delegation_id}  {d.state.value:<9} fire {d.fire_at:%Y-%m-%dT%H:%M:%SZ}  until {d.expires_at:%Y-%m-%dT%H:%M:%SZ}  {d.label}"
            for d in ledger.list_delegations()
        ] or ["(no triggers)"]
    if args.action == "cancel":
        row = ledger.cancel(args.id)
        return [f"{row.delegation_id} is {row.state.value}"]
    now = datetime.now(UTC)
    fire_at = parse_when(args.at, args.in_seconds, now)
    key = args.key or "cli-" + secrets.token_hex(8)
    row = ledger.register(
        fire_at=fire_at, expires_at=fire_at + timedelta(minutes=args.within_minutes), label=args.label, idempotency_key=key
    )
    return [f"registered {row.delegation_id} ({row.state.value}) fires at {row.fire_at:%Y-%m-%dT%H:%M:%SZ} key {key}"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="suzka.delegation.cli", description="Delegation S1: one-shot triggers and notifications.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--db", type=Path, default=None, help="ledger file (a lab); skips the config and its enabled flag")
    groups = parser.add_subparsers(dest="group", required=True)
    notes = groups.add_parser("notifications").add_subparsers(dest="action", required=True)
    listing = notes.add_parser("list")
    listing.add_argument("--all", action="store_true", help="include acknowledged notifications")
    notes.add_parser("ack").add_argument("id", type=int)
    triggers = groups.add_parser("triggers").add_subparsers(dest="action", required=True)
    triggers.add_parser("list")
    register = triggers.add_parser("register")
    register.add_argument("--at")
    register.add_argument("--in-seconds", type=float)
    register.add_argument("--within-minutes", type=float, default=60.0, help="late-fire window; after it the trigger EXPIRES")
    register.add_argument("--label", default="")
    register.add_argument("--key", help="idempotency key (default: random)")
    triggers.add_parser("cancel").add_argument("id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        print("\n".join(run(args)))
    except (CliError, ContractRefusal) as error:
        print(f"delegation: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
