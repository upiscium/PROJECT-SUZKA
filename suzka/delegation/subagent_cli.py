"""Human-only command line for Delegation S4 (#430): the read-only stub SubAgent.  Structured arguments only.

    python -m suzka.delegation.subagent_cli jobs submit --task TEXT [--label TEXT] [--executor stub] [--timeout-seconds 30]
    python -m suzka.delegation.subagent_cli jobs list
    python -m suzka.delegation.subagent_cli jobs cancel JOB_ID
    python -m suzka.delegation.subagent_cli candidates list
    python -m suzka.delegation.subagent_cli candidates show JOB_ID

The store comes from ``--config`` (default ``config.yaml``, the ``delegation_subagent`` section, which must have
``enabled: true``) or from ``--db`` (a lab; the flag is not checked).  ``list`` and ``show`` never create the file.
A candidate is printed with every control character escaped, so a forged result cannot drive the terminal.  Jobs run in
the app process (on the Delegation Trigger tick); this command only queues, cancels and reads.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import sys

from suzka.delegation.contracts import ContractRefusal
from suzka.delegation.subagent import (
    DEFAULT_TIMEOUT_S, MAX_LABEL, MAX_TIMEOUT_S, MIN_TIMEOUT_S, Candidate, JobRow, SubAgentLimits, SubAgentRunner,
)

DEFAULT_CONFIG = Path("config.yaml")


class CliError(Exception):
    """A closed, printable reason; the exit code is 1."""


def resolve(args: argparse.Namespace) -> tuple[Path, SubAgentLimits]:
    if args.db is not None:
        return args.db, SubAgentLimits()
    from suzka.config import load_settings  # imported late: --db alone needs no config

    try:
        settings = load_settings(args.config)
    except Exception as error:
        raise CliError(f"cannot read {args.config}: {type(error).__name__}") from error
    sub = settings.delegation_subagent
    if not sub.enabled:
        raise CliError("delegation_subagent.enabled is false in that config (use --db for a lab file)")
    return sub.path, SubAgentLimits(sub.max_concurrent, sub.max_output_bytes)


def safe(text: str) -> str:
    """Escape control characters (including ESC and newline) so stored text is displayed, never interpreted."""

    return "".join(c if c.isprintable() else f"\\x{ord(c):02x}" if ord(c) < 256 else f"\\u{ord(c):04x}" for c in text)


def _timeout(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--timeout-seconds must be an integer") from error
    if not MIN_TIMEOUT_S <= value <= MAX_TIMEOUT_S:
        raise argparse.ArgumentTypeError(f"--timeout-seconds must be between {MIN_TIMEOUT_S} and {MAX_TIMEOUT_S}")
    return value


def _label(text: str) -> str:
    if len(text) > MAX_LABEL:
        raise argparse.ArgumentTypeError(f"--label must be at most {MAX_LABEL} characters")
    return text


def _fmt_job(j: JobRow) -> str:
    return f"{j.job_id}  {j.state:<9} {j.reason or '-':<15} {j.executor}  {j.timeout_s}s  {safe(j.label)}"


def _fmt_candidate(c: Candidate, *, full: bool) -> str:
    head = f"{c.job_id}  {c.status}  {c.executor}  sha256 {c.output_sha256[:12]}{'  TRUNCATED' if c.truncated else ''}  {c.created_utc}"
    return f"{head}\n{safe(c.output)}" if full else head


def run(args: argparse.Namespace) -> list[str]:
    path, limits = resolve(args)
    writes = (args.group, args.action) in {("jobs", "submit"), ("jobs", "cancel")}
    if not writes and not path.exists():
        return ["(no sub-agent store yet)"]
    runner = SubAgentRunner(path, limits=limits)
    if args.group == "candidates":
        if args.action == "show":
            return [_fmt_candidate(runner.get_candidate(args.id), full=True)]
        return [_fmt_candidate(c, full=False) for c in runner.list_candidates()] or ["(no candidates)"]
    if args.action == "list":
        return [_fmt_job(j) for j in runner.list_jobs()] or ["(no jobs)"]
    if args.action == "cancel":
        return [f"{(row := runner.cancel(args.id)).job_id} is {row.state}"]
    row = runner.submit(task=args.task, label=args.label, executor=args.executor, timeout_s=args.timeout_seconds)
    return [f"queued {row.job_id} ({row.executor}) timeout {row.timeout_s}s"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="suzka.delegation.subagent_cli", description="Delegation S4: read-only stub SubAgent.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--db", type=Path, default=None, help="sub-agent store (a lab); skips the config and its enabled flag")
    groups = parser.add_subparsers(dest="group", required=True)
    jobs = groups.add_parser("jobs").add_subparsers(dest="action", required=True)
    jobs.add_parser("list")
    submit = jobs.add_parser("submit")
    submit.add_argument("--task", required=True)
    submit.add_argument("--label", type=_label, default="")
    submit.add_argument("--executor", default="stub")
    submit.add_argument("--timeout-seconds", type=_timeout, default=DEFAULT_TIMEOUT_S)
    jobs.add_parser("cancel").add_argument("id")
    candidates = groups.add_parser("candidates").add_subparsers(dest="action", required=True)
    candidates.add_parser("list")
    candidates.add_parser("show").add_argument("id")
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
