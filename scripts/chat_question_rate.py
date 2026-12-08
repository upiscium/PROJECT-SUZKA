"""Offline, read-only measurement of the share of assistant replies that END IN A QUESTION (#518).

Run it on a COPY of the chat display log (``chat_log.sqlite3``; tables ``chat_sessions`` / ``chat_turns``, see
``suzka/chat_log.py``), never on the live file::

    python scripts/chat_question_rate.py COPY.sqlite3 [--deploy 2026-12-01] [--utc-offset-hours 9]

The output is NUMBERS ONLY (counts, shares, periods).  No reply or user text is ever printed or logged, not even in an
error: every failure is reported as a fixed message plus an exit code.  The database is opened read-only through an
SQLite ``mode=ro`` URI; a path that is a symlink or not a regular file is refused.

Which definition of "ends in a question": this script reuses ``experiments.r20.style_labels.ends_with_question``, the
SAME predicate the R20 smoke recorded as ``ends_with_question`` (final sentence ends with ``？`` / ``?`` or with a
polite / plain Japanese question ending such as ですか / でしょうか / かな), so a rate measured here is directly
comparable with the C9 smoke numbers.  ``suzka.learning.adapter_evaluation._is_question`` is a similar but SEPARATE
definition (last letter/number character, a smaller ending set, built for the adapter evaluation suite); it is not
reused, because mixing it in would make this rate incomparable with the R20 smoke it is meant to check.

Closing greetings are excluded from the denominator: a reply is dropped when the user turn it answers is a short
closing greeting (おやすみ, また明日, ...), or when the reply itself is a short closing greeting.  The number of
excluded replies is reported.

Days and weeks are in a fixed UTC offset (default +9, Japan); weeks are ISO weeks labelled by their Monday.  Stored
``created_at`` values are ISO-8601 (naive values are taken as UTC).  The ``--deploy`` instant is a date (local
midnight) or an ISO datetime; replies strictly before it are "before", the rest "after".
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.r20.style_labels import ends_with_question  # noqa: E402

DEFAULT_DEPLOY = "2026-12-01"
DEFAULT_UTC_OFFSET_HOURS = 9
CLOSING_MARKERS: tuple[str, ...] = (
    "おやすみ", "お休み", "また明日", "良い夢", "いい夢", "さようなら", "ばいばい", "バイバイ", "ゆっくり休",
)
CLOSING_MAX_CHARS = 30  # a longer turn is a conversation that merely mentions sleeping, not a closing greeting
_TRIM = re.compile(r"[\s。、！!？?…~〜ー・「」『』（）()\"'”’]+")

EXIT_OK, EXIT_USAGE, EXIT_UNREADABLE = 0, 2, 3


class MeasureError(Exception):
    """A failure whose message is a fixed text (it never carries database content)."""


def is_closing_greeting(text: str) -> bool:
    """Whether a turn is a short closing greeting (``おやすみなさい。`` and the like)."""

    if ends_with_question(text):  # "お休みの日は何してた？" is a question about a day off, not a goodnight
        return False
    core = _TRIM.sub("", text)
    # the marker must open or close the turn: "明日お休みなんだ" merely mentions a day off
    return 0 < len(core) <= CLOSING_MAX_CHARS and any(core.startswith(m) or core.endswith(m) for m in CLOSING_MARKERS)


def _open_readonly(path_text: str) -> sqlite3.Connection:
    path = Path(path_text)
    try:
        info = os.lstat(path)
    except OSError:
        raise MeasureError("database path is not accessible") from None
    if stat.S_ISLNK(info.st_mode):
        raise MeasureError("database path is a symlink: refused")
    if not stat.S_ISREG(info.st_mode):
        raise MeasureError("database path is not a regular file: refused")
    try:
        # immutable=1: the file is a COPY nobody writes, so SQLite creates no -wal / -shm next to it even for a WAL-mode database
        uri = "file:" + quote(str(path.resolve())) + "?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True)
    except (sqlite3.Error, UnicodeEncodeError):
        raise MeasureError("database could not be opened read-only") from None


def _parse_when(value: object, offset: timezone) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(offset)
    except (ValueError, OverflowError):  # unparseable, or too close to year 1 / 9999 to shift into the offset
        return None


def parse_deploy(text: str, offset: timezone) -> datetime:
    try:
        parsed = datetime.fromisoformat(text)
        return parsed.replace(tzinfo=offset) if parsed.tzinfo is None else parsed.astimezone(offset)
    except (ValueError, OverflowError):
        raise MeasureError("--deploy is not an ISO date or datetime") from None


class Tally:
    """Counts of eligible replies and of those ending in a question."""

    __slots__ = ("questions", "total")

    def __init__(self) -> None:
        self.questions = 0
        self.total = 0

    def add(self, is_question: bool) -> None:
        self.total += 1
        self.questions += is_question

    def share(self) -> str:
        return "n/a" if not self.total else f"{100 * self.questions / self.total:.1f}%"


class Result:
    def __init__(self) -> None:
        self.overall, self.before, self.after = Tally(), Tally(), Tally()
        self.by_day: dict[date, Tally] = defaultdict(Tally)
        self.by_week: dict[date, Tally] = defaultdict(Tally)
        self.assistant_replies = 0
        self.closing_excluded = 0
        self.unusable = 0


def measure(connection: sqlite3.Connection, deploy: datetime, offset: timezone) -> Result:
    """The tallies from one open connection (numbers only)."""

    result = Result()
    try:
        cursor = connection.execute(
            "SELECT session_id, role, content, created_at FROM chat_turns ORDER BY session_id, turn_id")
        user_closing: dict[object, bool] = {}
        for session_id, role, content, created_at in cursor:
            if role == "user":
                user_closing[session_id] = isinstance(content, str) and is_closing_greeting(content)
                continue
            if role != "assistant":
                continue
            result.assistant_replies += 1
            when = _parse_when(created_at, offset)
            if when is None or not isinstance(content, str):
                result.unusable += 1
                continue
            if user_closing.pop(session_id, False) or is_closing_greeting(content):
                result.closing_excluded += 1
                continue
            asked = ends_with_question(content)
            day = when.date()
            for tally in (result.overall, result.before if when < deploy else result.after, result.by_day[day],
                          result.by_week[day - timedelta(days=day.weekday())]):  # date.min is a Monday: this cannot underflow
                tally.add(asked)
    except sqlite3.Error:
        raise MeasureError("database is malformed or lacks the chat_turns table") from None
    return result


def render(result: Result, deploy: datetime) -> str:
    def row(label: str, tally: Tally) -> str:
        return f"{label}\tquestions={tally.questions}\treplies={tally.total}\tshare={tally.share()}"

    lines = [
        f"deploy_at\t{deploy.isoformat()}",
        f"assistant_replies\t{result.assistant_replies}",
        f"closing_excluded\t{result.closing_excluded}",
        f"unusable_rows\t{result.unusable}",
        row("overall", result.overall),
        row("before_deploy", result.before),
        row("after_deploy", result.after),
        "-- by week (ISO week, Monday date) --",
    ]
    lines += [row(f"week {key.isoformat()}", tally) for key, tally in sorted(result.by_week.items())]
    lines.append("-- by day --")
    lines += [row(f"day {key.isoformat()}", tally) for key, tally in sorted(result.by_day.items())]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Share of assistant replies ending in a question (numbers only).")
    parser.add_argument("database", help="path to a COPY of chat_log.sqlite3")
    parser.add_argument("--deploy", default=DEFAULT_DEPLOY, help="C9 deploy instant: ISO date or datetime (default %(default)s)")
    parser.add_argument("--utc-offset-hours", type=int, default=DEFAULT_UTC_OFFSET_HOURS,
                        help="offset used to cut days and weeks (default %(default)s)")
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return EXIT_USAGE if stop.code else EXIT_OK
    try:
        if not -14 <= args.utc_offset_hours <= 14:
            raise MeasureError("--utc-offset-hours is out of range")
        offset = timezone(timedelta(hours=args.utc_offset_hours))
        deploy = parse_deploy(args.deploy, offset)
        connection = _open_readonly(args.database)
        try:
            result = measure(connection, deploy, offset)
        finally:
            connection.close()
    except MeasureError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_UNREADABLE
    print(render(result, deploy))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
