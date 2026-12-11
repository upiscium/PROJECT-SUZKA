"""Delegation S2 (#430): the recurrence spec and the pure next-occurrence function.  No store, thread, clock or I/O.

Owns: what "every N seconds" and "every day / these weekdays at HH:MM in a time zone" mean as a sequence of UTC instants.
May: validate a spec and compute occurrences from it.
Must not: read the clock (the caller passes ``now``) or decide what to do with an occurrence (that is the ledger's job).

Kinds
* ``INTERVAL``: every ``interval_seconds`` (at least ``MIN_INTERVAL_SECONDS``) counted from a whole-second ``anchor``;
  the first occurrence is the anchor itself.  Pure elapsed time, so DST does not matter.
* ``DAILY`` / ``WEEKLY``: one occurrence per local calendar date (every date, or only the chosen weekdays) at the local
  wall-clock time ``HH:MM`` in an IANA time zone (``zoneinfo``).

DST rule (daily / weekly).  Occurrences are enumerated by local DATE, one candidate per date, and each candidate is
turned into an instant with ``fold=0`` (PEP 495).  That gives, with no special cases in the loop:

* Spring-forward gap (the wall time does not exist that day, e.g. 02:30 on the night 02:00 -> 03:00): the candidate is
  read with the offset in force before the gap, so it fires at the same elapsed time as if the gap had not happened,
  i.e. 03:30 local.  The day is not skipped and fires once.
* Fall-back overlap (the wall time happens twice, e.g. 01:30 on the night 02:00 -> 01:00): ``fold=0`` is the FIRST
  occurrence of that wall time.  Only that one instant is an occurrence; the repeat is not, so it fires once, never twice.
* A date that does not exist at all in a zone (a skipped day such as Pacific/Apia 2011-12-30) collapses onto the next
  date's instant; the strict ``>`` / dedup in the search makes that a single occurrence.

``first_occurrence(spec, not_before)`` is the first occurrence at or after ``not_before``; ``next_occurrence(spec, after)``
the first strictly after.  ``latest_due(spec, first_due, now)`` is the missed-fire arithmetic: of every occurrence from
``first_due`` through ``now`` it names the latest one and how many earlier ones are skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
import re
from typing import Final
from zoneinfo import ZoneInfo

from suzka.delegation.contracts import ContractRefusal

MIN_INTERVAL_SECONDS: Final = 60
MAX_INTERVAL_SECONDS: Final = 366 * 86400
MAX_CATCHUP_STEPS: Final = 100_000  # the most skipped occurrences counted in one catch-up; beyond it the count is "at least"
ALL_WEEKDAYS: Final = 0b1111111  # bit 0 = Monday ... bit 6 = Sunday (date.weekday())
_TZ_NAME: Final = re.compile(r"[A-Za-z0-9_+\-/]{1,64}")
_MICRO: Final = timedelta(microseconds=1)
_LAST_YEAR: Final = 9990  # far enough for any bounded input, far from datetime's own limit


class Recurrence(StrEnum):
    INTERVAL = "INTERVAL"
    DAILY = "DAILY"
    WEEKLY = "WEEKLY"


@dataclass(frozen=True, slots=True)
class RecurrenceSpec:
    kind: Recurrence
    interval_seconds: int | None = None
    anchor: datetime | None = None  # INTERVAL: the first occurrence (whole seconds, timezone-aware)
    tz: str | None = None  # DAILY / WEEKLY: an IANA name
    at: str | None = None  # DAILY / WEEKLY: "HH:MM" local wall-clock time
    weekdays: int = ALL_WEEKDAYS  # bit mask; DAILY is always every day

    def __post_init__(self) -> None:
        if not isinstance(self.kind, Recurrence):
            raise ContractRefusal("SCHEDULE_INVALID", "kind must be a closed Recurrence value")
        if self.kind is Recurrence.INTERVAL:
            if self.tz is not None or self.at is not None or self.weekdays != ALL_WEEKDAYS:
                raise ContractRefusal("SCHEDULE_INVALID", "an interval takes no time zone, time of day or weekdays")
            seconds = self.interval_seconds
            if type(seconds) is not int or not MIN_INTERVAL_SECONDS <= seconds <= MAX_INTERVAL_SECONDS:
                raise ContractRefusal("SCHEDULE_INVALID", f"interval must be {MIN_INTERVAL_SECONDS}..{MAX_INTERVAL_SECONDS} whole seconds")
            anchor = self.anchor
            if type(anchor) is not datetime or anchor.tzinfo is None or anchor.utcoffset() is None:
                raise ContractRefusal("SCHEDULE_INVALID", "the anchor must be a timezone-aware datetime")
            anchor = anchor.astimezone(UTC)
            if anchor.microsecond or not 1990 <= anchor.year <= _LAST_YEAR - 100:
                raise ContractRefusal("SCHEDULE_INVALID", "the anchor must be whole seconds in a sane year")
            object.__setattr__(self, "anchor", anchor)
            return
        if self.interval_seconds is not None or self.anchor is not None:
            raise ContractRefusal("SCHEDULE_INVALID", "a daily or weekly schedule takes no interval or anchor")
        if type(self.tz) is not str or not _TZ_NAME.fullmatch(self.tz):
            raise ContractRefusal("SCHEDULE_INVALID", "tz must be an IANA zone name")
        try:
            ZoneInfo(self.tz)
        except Exception as error:  # unknown key, missing tz database, a directory ...
            raise ContractRefusal("SCHEDULE_INVALID", "unknown time zone") from error
        if type(self.at) is not str or not re.fullmatch(r"([01][0-9]|2[0-3]):[0-5][0-9]", self.at):
            raise ContractRefusal("SCHEDULE_INVALID", "at must be HH:MM (24 hour)")
        if type(self.weekdays) is not int or not 1 <= self.weekdays <= ALL_WEEKDAYS:
            raise ContractRefusal("SCHEDULE_INVALID", "weekdays must be a non-empty set of days")
        if self.kind is Recurrence.DAILY and self.weekdays != ALL_WEEKDAYS:
            raise ContractRefusal("SCHEDULE_INVALID", "a daily schedule runs every day")

    def same_schedule(self, other: RecurrenceSpec) -> bool:
        return self == other


def weekday_mask(days: list[int] | tuple[int, ...]) -> int:
    """0 = Monday .. 6 = Sunday."""

    mask = 0
    for day in days:
        if type(day) is not int or not 0 <= day <= 6:
            raise ContractRefusal("SCHEDULE_INVALID", "a weekday is 0 (Monday) .. 6 (Sunday)")
        mask |= 1 << day
    return mask


def _local_instant(day: date, at: str, zone: ZoneInfo) -> datetime:
    """The UTC instant of local ``day`` ``at`` read with ``fold=0`` (see the module docstring for what that means in a gap and an overlap)."""

    hour, minute = int(at[:2]), int(at[3:])
    return datetime.combine(day, time(hour, minute), tzinfo=zone).astimezone(UTC)  # fold defaults to 0


def first_occurrence(spec: RecurrenceSpec, not_before: datetime) -> datetime:
    """The first occurrence at or after ``not_before`` (a timezone-aware instant)."""

    if type(not_before) is not datetime or not_before.tzinfo is None or not_before.utcoffset() is None:
        raise ContractRefusal("SCHEDULE_INVALID", "not_before must be a timezone-aware datetime")
    start = not_before.astimezone(UTC)
    if start.year > _LAST_YEAR - 100:
        raise ContractRefusal("SCHEDULE_INVALID", "time out of range")
    if spec.kind is Recurrence.INTERVAL:
        assert spec.anchor is not None and spec.interval_seconds is not None
        if start <= spec.anchor:
            return spec.anchor
        step = spec.interval_seconds
        elapsed = start - spec.anchor
        whole = elapsed // timedelta(seconds=step)
        candidate = spec.anchor + timedelta(seconds=step) * whole
        return candidate if candidate >= start else candidate + timedelta(seconds=step)
    assert spec.tz is not None and spec.at is not None
    zone = ZoneInfo(spec.tz)
    first_day = start.astimezone(zone).date() - timedelta(days=2)  # a gap shift is hours, never days; two days back is ample
    for offset in range(0, 16):  # a weekly schedule has a candidate within 7 days; the rest is slack for a skipped day
        day = first_day + timedelta(days=offset)
        if not spec.weekdays >> day.weekday() & 1:
            continue
        candidate = _local_instant(day, spec.at, zone)
        if candidate >= start:
            return candidate
    raise ContractRefusal("SCHEDULE_INVALID", "no occurrence found")  # unreachable for a validated spec


def next_occurrence(spec: RecurrenceSpec, after: datetime) -> datetime:
    """The first occurrence strictly after ``after``."""

    return first_occurrence(spec, after + _MICRO)


def latest_due(spec: RecurrenceSpec, first_due: datetime, now: datetime) -> tuple[datetime, int]:
    """Missed-fire arithmetic.  ``first_due`` is an occurrence at or before ``now``.  Returns ``(latest, skipped)``:
    the latest occurrence at or before ``now`` and how many occurrences between ``first_due`` and it are skipped.
    Interval schedules are closed-form; daily / weekly count day by day, at most ``MAX_CATCHUP_STEPS`` (then
    ``skipped`` is "at least" that many)."""

    if first_due > now:
        raise ContractRefusal("SCHEDULE_INVALID", "first_due is in the future")
    if spec.kind is Recurrence.INTERVAL:
        assert spec.interval_seconds is not None
        count = (now - first_due) // timedelta(seconds=spec.interval_seconds)
        return first_due + timedelta(seconds=spec.interval_seconds) * count, count
    latest, skipped = first_due, 0
    while skipped < MAX_CATCHUP_STEPS:
        following = next_occurrence(spec, latest)
        if following > now:
            break
        latest, skipped = following, skipped + 1
    return latest, skipped


__all__ = [
    "ALL_WEEKDAYS", "MAX_CATCHUP_STEPS", "MAX_INTERVAL_SECONDS", "MIN_INTERVAL_SECONDS", "Recurrence", "RecurrenceSpec",
    "first_occurrence", "latest_due", "next_occurrence", "weekday_mask",
]
