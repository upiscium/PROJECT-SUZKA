"""Human-only command line for Delegation S1 (#430).  Structured arguments only: no natural language is parsed.

    python -m suzka.delegation.cli notifications list [--all]
    python -m suzka.delegation.cli notifications ack ID
    python -m suzka.delegation.cli triggers list
    python -m suzka.delegation.cli triggers register (--at 2026-12-10T15:00:00+09:00 | --in-seconds N)
                                                     [--within-minutes 60] [--label TEXT] [--key KEY]
    python -m suzka.delegation.cli triggers cancel DELEGATION_ID
    python -m suzka.delegation.cli schedules list
    python -m suzka.delegation.cli schedules register (--every-seconds N [--first-at ISO] | --daily HH:MM --tz ZONE
                                                       | --weekly HH:MM --days mon,thu --tz ZONE)
                                                      [--within-minutes 60] [--label TEXT] [--key KEY]
    python -m suzka.delegation.cli schedules cancel SCHEDULE_ID
    python -m suzka.delegation.cli clock reset

It opens the ledger file directly (there is no route and no model call).  The file comes from ``--config`` (default
``config.yaml``, the ``delegation`` section, which must have ``enabled: true``) or from ``--db`` (a lab file; the flag
is not checked).  ``list`` never creates the file.  A naive ``--at`` is read as this machine's local time.

S2 recurring schedules: ``--every-seconds`` is at least 60; ``--daily`` / ``--weekly`` are local wall-clock times in
the IANA zone given by ``--tz`` (DST rules: see ``suzka.delegation.recurrence``).  An occurrence not fired within
``--within-minutes`` of its time (after downtime) is dropped; after downtime at most one occurrence fires and the
notification says how many were skipped.  For a safe retry of an ``--every-seconds`` register give ``--key`` and
an absolute ``--first-at`` (daily / weekly retries are safe with just ``--key``).

Retrying a ``register`` with the same ``--key`` and a relative ``--in-seconds`` is an IDEMPOTENCY_CONFLICT (the time
moved); to make a retry safe give both ``--key`` and an absolute ``--at``.  ``clock reset`` forgets the ledger's
clock high-water mark (use it only if the machine's clock was once set far into the future).
"""

from __future__ import annotations

import argparse
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
import secrets
import sqlite3
import sys

from suzka.delegation.contracts import ContractRefusal
from suzka.delegation.ledger import DelegationLedger, Notification
from suzka.delegation.recurrence import MAX_INTERVAL_SECONDS, MIN_INTERVAL_SECONDS, Recurrence, RecurrenceSpec, weekday_mask

DEFAULT_CONFIG = Path("config.yaml")
MAX_SECONDS = 10 * 366 * 86400.0  # ten years: bounds every duration the Human can type
MAX_ID = 2**63 - 1
MAX_WINDOW_MINUTES = 7 * 24 * 60.0
DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
BUSY_TIMEOUT_S = 5.0  # a locked ledger is reported after this long, not hung on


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


def _bounded(text: str, name: str, low: float = 0.0) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{name} must be a number") from error
    if not math.isfinite(value) or not low <= value <= MAX_SECONDS:
        low_text = f"{low:.6f}".rstrip("0").rstrip(".")  # 1e-06 would read badly
        raise argparse.ArgumentTypeError(f"{name} must be between {low_text} and {MAX_SECONDS:g}")
    return value


def _seconds(text: str) -> float:
    return _bounded(text, "--in-seconds")


def _minutes(text: str) -> float:
    return _bounded(text, "--within-minutes", low=1e-6)


def _window_minutes(text: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--within-minutes must be a number") from error
    if not math.isfinite(value) or not 1 / 60 <= value <= MAX_WINDOW_MINUTES:
        raise argparse.ArgumentTypeError(f"--within-minutes must be between 0.0166667 and {MAX_WINDOW_MINUTES:g}")
    return value


def _every_seconds(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--every-seconds must be a whole number") from error
    if not MIN_INTERVAL_SECONDS <= value <= MAX_INTERVAL_SECONDS:
        raise argparse.ArgumentTypeError(f"--every-seconds must be between {MIN_INTERVAL_SECONDS} and {MAX_INTERVAL_SECONDS}")
    return value


def _days(text: str) -> int:
    names = [part.strip().lower() for part in text.split(",")]
    if not 1 <= len(names) <= 7 or any(name not in DAY_NAMES for name in names):
        raise argparse.ArgumentTypeError("--days must be a comma list of mon,tue,wed,thu,fri,sat,sun")
    return weekday_mask([DAY_NAMES.index(name) for name in names])


def _row_id(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("id must be an integer") from error
    if not 1 <= value <= MAX_ID:
        raise argparse.ArgumentTypeError("id out of range")
    return value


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
    skipped = f"  (skipped {n.skipped} earlier)" if n.skipped else ""
    return f"{n.notification_id:>5}  {state}  {n.created_utc}  {n.delegation_id}  {n.label}{skipped}"


def _spec(args: argparse.Namespace, now: datetime) -> RecurrenceSpec:
    chosen = [v for v in (args.every_seconds, args.daily, args.weekly) if v is not None]
    if len(chosen) != 1:
        raise CliError("give exactly one of --every-seconds, --daily and --weekly")
    if args.every_seconds is not None:
        if args.tz is not None or args.days is not None:
            raise CliError("--tz and --days do not go with --every-seconds")
        first = parse_when(args.first_at, None if args.first_at else float(args.every_seconds), now)
        return RecurrenceSpec(Recurrence.INTERVAL, interval_seconds=args.every_seconds, anchor=first.replace(microsecond=0))
    if args.first_at is not None:
        raise CliError("--first-at goes with --every-seconds only")
    if args.tz is None:
        raise CliError("--daily and --weekly need --tz (an IANA zone such as Asia/Tokyo)")
    if args.daily is not None:
        if args.days is not None:
            raise CliError("--days goes with --weekly")
        return RecurrenceSpec(Recurrence.DAILY, tz=args.tz, at=args.daily)
    if args.days is None:
        raise CliError("--weekly needs --days")
    return RecurrenceSpec(Recurrence.WEEKLY, tz=args.tz, at=args.weekly, weekdays=args.days)


def _fmt_spec(spec: RecurrenceSpec) -> str:
    if spec.kind is Recurrence.INTERVAL:
        return f"every {spec.interval_seconds}s from {spec.anchor:%Y-%m-%dT%H:%M:%SZ}"
    days = "" if spec.kind is Recurrence.DAILY else " " + ",".join(n for i, n in enumerate(DAY_NAMES) if spec.weekdays >> i & 1)
    return f"{spec.kind.value.lower()} {spec.at} {spec.tz}{days}"


def run(args: argparse.Namespace) -> list[str]:
    path = resolve_path(args.config, args.db)
    writes = (args.group, args.action) in {
        ("notifications", "ack"), ("triggers", "register"), ("triggers", "cancel"), ("clock", "reset"),
        ("schedules", "register"), ("schedules", "cancel")}
    if not writes and not path.exists():
        return ["(no ledger yet)"]
    ledger = DelegationLedger(path, busy_timeout=BUSY_TIMEOUT_S)
    if args.group == "notifications":
        if args.action == "list":
            items = ledger.list_notifications(unacked_only=not args.all)
            return [_fmt_notification(i) for i in items] or ["(no notifications)"]
        item = ledger.ack(args.id)
        return [f"acknowledged {item.notification_id} at {item.acked_utc}"]
    if args.group == "schedules":
        if args.action == "list":
            return [
                f"{r.schedule_id}  {r.state:<9} {_fmt_spec(r.spec)}  next {r.next_due:%Y-%m-%dT%H:%M:%SZ}  window {r.late_window_seconds}s  {r.label}"
                for r in ledger.list_schedules()
            ] or ["(no schedules)"]
        if args.action == "cancel":
            cancelled = ledger.cancel_schedule(args.id)
            return [f"{cancelled.schedule_id} is {cancelled.state}"]
        now = datetime.now(UTC)
        key = args.key or "cli-" + secrets.token_hex(8)
        created = ledger.register_schedule(
            spec=_spec(args, now), late_window_seconds=math.ceil(args.within_minutes * 60), label=args.label, idempotency_key=key
        )
        return [f"registered {created.schedule_id} ({created.state}) {_fmt_spec(created.spec)} next {created.next_due:%Y-%m-%dT%H:%M:%SZ} key {key}"]
    if args.action == "list":
        return [
            f"{d.delegation_id}  {d.state.value:<9} fire {d.fire_at:%Y-%m-%dT%H:%M:%SZ}  until {d.expires_at:%Y-%m-%dT%H:%M:%SZ}  {d.label}"
            for d in ledger.list_delegations()
        ] or ["(no triggers)"]
    if args.group == "clock":
        ledger.reset_clock()
        return ["clock high-water mark cleared"]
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
    notes.add_parser("ack").add_argument("id", type=_row_id)
    triggers = groups.add_parser("triggers").add_subparsers(dest="action", required=True)
    triggers.add_parser("list")
    register = triggers.add_parser("register")
    register.add_argument("--at")
    register.add_argument("--in-seconds", type=_seconds)
    register.add_argument("--within-minutes", type=_minutes, default=60.0, help="late-fire window; after it the trigger EXPIRES")
    register.add_argument("--label", default="")
    register.add_argument("--key", help="idempotency key (default: random)")
    triggers.add_parser("cancel").add_argument("id")
    schedules = groups.add_parser("schedules").add_subparsers(dest="action", required=True)
    schedules.add_parser("list")
    recurring = schedules.add_parser("register")
    recurring.add_argument("--every-seconds", type=_every_seconds)
    recurring.add_argument("--first-at", help="interval only: the first occurrence (ISO 8601); default now + the interval")
    recurring.add_argument("--daily", metavar="HH:MM")
    recurring.add_argument("--weekly", metavar="HH:MM")
    recurring.add_argument("--days", type=_days, help="with --weekly: mon,tue,...")
    recurring.add_argument("--tz", help="IANA zone for --daily / --weekly, e.g. Asia/Tokyo")
    recurring.add_argument("--within-minutes", type=_window_minutes, default=60.0, help="late-fire window per occurrence")
    recurring.add_argument("--label", default="")
    recurring.add_argument("--key", help="idempotency key (default: random)")
    schedules.add_parser("cancel").add_argument("id")
    groups.add_parser("clock").add_subparsers(dest="action", required=True).add_parser("reset")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        print("\n".join(run(args)))
    except (CliError, ContractRefusal, ValueError, OverflowError, OSError, sqlite3.Error) as error:
        print(f"delegation: {type(error).__name__}: {error}" if not isinstance(error, (CliError, ContractRefusal)) else f"delegation: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
