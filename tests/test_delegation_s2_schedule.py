"""Delegation S2: recurrence arithmetic (interval / daily / weekly, DST), the schedule ledger and its CLI.

Table-driven with a fake clock; no model, no thread timing, no real time zone of the machine."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
import sqlite3
import threading
from zoneinfo import ZoneInfo

import pytest

from suzka.delegation import cli
from suzka.delegation.contracts import ContractRefusal, Reason, State
from suzka.delegation.ledger import DelegationLedger
from suzka.delegation.recurrence import (
    MAX_CATCHUP_STEPS,
    Recurrence,
    RecurrenceSpec,
    first_occurrence,
    latest_due,
    next_occurrence,
    weekday_mask,
)
from suzka.delegation.trigger import DelegationTrigger

T0 = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def test_the_tz_database_is_present() -> None:
    """The DST tests must run, not skip: ``tzdata`` is an unconditional dependency, so a missing zone is a failure."""

    for name in ("America/New_York", "Europe/London", "Asia/Tokyo", "Australia/Lord_Howe", "America/Sao_Paulo"):
        ZoneInfo(name)



def interval(seconds: int = 600, anchor: datetime = T0) -> RecurrenceSpec:
    return RecurrenceSpec(Recurrence.INTERVAL, interval_seconds=seconds, anchor=anchor)


def daily(at: str, tz: str) -> RecurrenceSpec:
    return RecurrenceSpec(Recurrence.DAILY, tz=tz, at=at)


def weekly(at: str, tz: str, *days: int) -> RecurrenceSpec:
    return RecurrenceSpec(Recurrence.WEEKLY, tz=tz, at=at, weekdays=weekday_mask(days))


# ---------------------------------------------------------------------------------------------- the pure function


@pytest.mark.parametrize(("not_before", "first", "after", "next_"), [
    (T0 - timedelta(days=1), T0, T0 - timedelta(days=1), T0),  # before the anchor: the anchor
    (T0, T0, T0, T0 + timedelta(minutes=10)),  # exactly on an occurrence: first_occurrence includes it, next_occurrence does not
    (T0 + timedelta(seconds=1), T0 + timedelta(minutes=10), T0 + timedelta(seconds=1), T0 + timedelta(minutes=10)),
    (T0 + timedelta(minutes=10), T0 + timedelta(minutes=10), T0 + timedelta(minutes=10), T0 + timedelta(minutes=20)),
    (T0 + timedelta(days=400, seconds=1), T0 + timedelta(days=400, minutes=10), T0 + timedelta(days=400, seconds=1),
     T0 + timedelta(days=400, minutes=10)),
])
def test_interval_occurrences(not_before: datetime, first: datetime, after: datetime, next_: datetime) -> None:
    spec = interval(600)
    assert first_occurrence(spec, not_before) == first
    assert next_occurrence(spec, after) == next_


@pytest.mark.parametrize("kwargs", [
    {"interval_seconds": 59, "anchor": T0},  # below the minimum
    {"interval_seconds": 366 * 86400 + 1, "anchor": T0},
    {"interval_seconds": True, "anchor": T0},
    {"interval_seconds": 600, "anchor": T0.replace(tzinfo=None)},
    {"interval_seconds": 600, "anchor": T0 + timedelta(microseconds=5)},
    {"interval_seconds": 600, "anchor": T0, "tz": "UTC"},
    {"interval_seconds": 600},
])
def test_bad_interval_specs_are_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises(ContractRefusal) as error:
        RecurrenceSpec(Recurrence.INTERVAL, **kwargs)  # type: ignore[arg-type]
    assert error.value.code == "SCHEDULE_INVALID"


@pytest.mark.parametrize("kwargs", [
    {"tz": "Not/AZone", "at": "09:00"}, {"tz": "../etc/passwd", "at": "09:00"}, {"tz": "", "at": "09:00"}, {"tz": None, "at": "09:00"},
    {"tz": "UTC", "at": "24:00"}, {"tz": "UTC", "at": "9:00"}, {"tz": "UTC", "at": "09:00:30"}, {"tz": "UTC", "at": None},
    {"tz": "UTC", "at": "09:00", "interval_seconds": 600}, {"tz": "UTC", "at": "09:00", "weekdays": 0},
    {"tz": "UTC", "at": "09:00", "weekdays": 128}, {"tz": "UTC", "at": "09:00", "weekdays": 0b11},  # daily is every day
])
def test_bad_daily_specs_are_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises(ContractRefusal) as error:
        RecurrenceSpec(Recurrence.DAILY, **kwargs)  # type: ignore[arg-type]
    assert error.value.code == "SCHEDULE_INVALID"


def test_weekday_mask_is_bounded() -> None:
    assert weekday_mask([0, 6]) == 0b1000001
    for bad in ([7], [-1], [1.5]):
        with pytest.raises(ContractRefusal):
            weekday_mask(bad)  # type: ignore[arg-type]


# (spec, not_before, expected first occurrence)  -- 2026-12-10 is a Thursday
DAILY_TABLE = [
    (daily("09:00", "UTC"), utc(2026, 12, 10, 8, 59), utc(2026, 12, 10, 9, 0)),
    (daily("09:00", "UTC"), utc(2026, 12, 10, 9, 0), utc(2026, 12, 10, 9, 0)),  # at or after: the instant itself counts
    (daily("09:00", "UTC"), utc(2026, 12, 10, 9, 1), utc(2026, 12, 11, 9, 0)),
    (daily("00:00", "UTC"), utc(2026, 12, 31, 12, 0), utc(2027, 1, 1, 0, 0)),  # year end
    (daily("09:00", "Asia/Tokyo"), utc(2026, 12, 10, 0, 0), utc(2026, 12, 10, 0, 0)),  # 09:00 JST = 00:00Z
    (daily("09:00", "Asia/Tokyo"), utc(2026, 12, 10, 0, 1), utc(2026, 12, 11, 0, 0)),
    (daily("02:29", "UTC"), utc(2028, 2, 28, 3, 0), utc(2028, 2, 29, 2, 29)),  # a leap day exists
    (weekly("09:00", "UTC", 0), utc(2026, 12, 10, 12, 0), utc(2026, 12, 14, 9, 0)),  # Mondays: Thursday -> next Monday
    (weekly("09:00", "UTC", 3), utc(2026, 12, 10, 8, 0), utc(2026, 12, 10, 9, 0)),  # Thursdays, same day
    (weekly("09:00", "UTC", 3), utc(2026, 12, 10, 9, 1), utc(2026, 12, 17, 9, 0)),
    (weekly("09:00", "UTC", 0, 2, 4), utc(2026, 12, 10, 12, 0), utc(2026, 12, 11, 9, 0)),  # Mon/Wed/Fri: Thursday -> Friday
    (weekly("09:00", "Asia/Tokyo", 4), utc(2026, 12, 10, 12, 0), utc(2026, 12, 11, 0, 0)),
    (weekly("00:30", "Asia/Tokyo", 0), utc(2026, 12, 13, 15, 29), utc(2026, 12, 13, 15, 30)),  # Monday 00:30 JST is Sunday in UTC
]


@pytest.mark.parametrize(("spec", "not_before", "expected"), DAILY_TABLE)
def test_daily_and_weekly_first_occurrence(spec: RecurrenceSpec, not_before: datetime, expected: datetime) -> None:
    assert first_occurrence(spec, not_before) == expected
    assert next_occurrence(spec, expected) > expected


# --------------------------------------------------------------------------------------------------------- DST

DST_TABLE = [
    # Spring forward, America/New_York 2026-03-08: 02:00 -> 03:00, so 02:30 does not exist that day.
    ("US gap day before", daily("02:30", "America/New_York"), utc(2026, 3, 7, 0, 0), utc(2026, 3, 7, 7, 30)),  # EST, -5
    ("US gap day: once, shifted by the gap (03:30 EDT)", daily("02:30", "America/New_York"), utc(2026, 3, 8, 0, 0), utc(2026, 3, 8, 7, 30)),
    ("US gap day after", daily("02:30", "America/New_York"), utc(2026, 3, 8, 7, 31), utc(2026, 3, 9, 6, 30)),  # EDT, -4
    ("US gap day, a time that exists", daily("03:30", "America/New_York"), utc(2026, 3, 8, 0, 0), utc(2026, 3, 8, 7, 30)),
    # Fall back, America/New_York 2026-11-01: 02:00 -> 01:00, so 01:30 happens twice (05:30Z and 06:30Z).
    ("US overlap day: the FIRST 01:30", daily("01:30", "America/New_York"), utc(2026, 11, 1, 0, 0), utc(2026, 11, 1, 5, 30)),
    ("US overlap day: not the repeat, the next day", daily("01:30", "America/New_York"), utc(2026, 11, 1, 5, 31), utc(2026, 11, 2, 6, 30)),
    ("US overlap day, a time after it", daily("02:30", "America/New_York"), utc(2026, 11, 1, 0, 0), utc(2026, 11, 1, 7, 30)),
    # Europe/London 2026-03-29: 01:00 -> 02:00 (gap), 2026-10-25: 02:00 -> 01:00 (overlap)
    ("UK gap", daily("01:30", "Europe/London"), utc(2026, 3, 29, 0, 0), utc(2026, 3, 29, 1, 30)),
    ("UK overlap: first 01:30 (BST)", daily("01:30", "Europe/London"), utc(2026, 10, 25, 0, 0), utc(2026, 10, 25, 0, 30)),
    ("UK overlap: next day", daily("01:30", "Europe/London"), utc(2026, 10, 25, 0, 31), utc(2026, 10, 26, 1, 30)),
    # Half-hour DST: Australia/Lord_Howe 2026-10-04: 02:00 -> 02:30 (gap of 30 min)
    ("Lord Howe gap", daily("02:15", "Australia/Lord_Howe"), utc(2026, 10, 3, 15, 0), utc(2026, 10, 3, 15, 45)),
    # Weekly across the spring gap: Sunday 2026-03-08 02:30 New York
    ("weekly gap Sunday", weekly("02:30", "America/New_York", 6), utc(2026, 3, 2, 0, 0), utc(2026, 3, 8, 7, 30)),
    ("weekly next Sunday after the gap", weekly("02:30", "America/New_York", 6), utc(2026, 3, 8, 7, 31), utc(2026, 3, 15, 6, 30)),
    # a midnight gap: Sao Paulo 2018-11-04 00:00 -> 01:00 (the 00:30 wall time does not exist)
    ("Sao Paulo midnight gap", daily("00:30", "America/Sao_Paulo"), utc(2018, 11, 4, 0, 0), utc(2018, 11, 4, 3, 30)),
]


@pytest.mark.parametrize(("name", "spec", "not_before", "expected"), DST_TABLE, ids=[row[0] for row in DST_TABLE])
def test_dst_table(name: str, spec: RecurrenceSpec, not_before: datetime, expected: datetime) -> None:
    assert first_occurrence(spec, not_before) == expected


@pytest.mark.parametrize(("tz", "at", "start"), [
    ("America/New_York", "02:30", date(2026, 1, 1)), ("America/New_York", "01:30", date(2026, 1, 1)),
    ("Europe/London", "01:30", date(2026, 1, 1)), ("Australia/Lord_Howe", "02:15", date(2026, 1, 1)),
    ("America/Sao_Paulo", "00:30", date(2018, 1, 1)), ("Asia/Tokyo", "09:00", date(2026, 1, 1)),
])
def test_exactly_one_occurrence_per_local_date_through_a_whole_year(tz: str, at: str, start: date) -> None:
    """Never twice, never skip a day: walk 400 days of occurrences and map each back to its local calendar date."""

    spec, zone = daily(at, tz), ZoneInfo(tz)
    current = first_occurrence(spec, datetime.combine(start, datetime.min.time(), tzinfo=UTC))
    seen: list[date] = []
    for _ in range(400):
        seen.append(current.astimezone(zone).date())
        following = next_occurrence(spec, current)
        assert following > current
        current = following
    assert len(set(seen)) == 400
    assert all((b - a) == timedelta(days=1) for a, b in zip(seen, seen[1:], strict=False)), "a local day was skipped or doubled"


def test_dst_weekly_walk_never_doubles() -> None:
    spec = weekly("01:30", "America/New_York", 6)  # Sundays; includes the overlap Sunday 2026-11-01 and the gap Sunday 2026-03-08
    current = first_occurrence(spec, utc(2026, 1, 1))
    stamps = []
    for _ in range(60):
        stamps.append(current)
        current = next_occurrence(spec, current)
    assert [b - a for a, b in zip(stamps, stamps[1:], strict=False)].count(timedelta(days=7)) >= 55
    assert all(s.astimezone(ZoneInfo("America/New_York")).weekday() == 6 for s in stamps)


@pytest.mark.parametrize(("spec", "first_due", "now", "latest", "skipped"), [
    (interval(600), T0, T0, T0, 0),
    (interval(600), T0, T0 + timedelta(seconds=599), T0, 0),
    (interval(600), T0, T0 + timedelta(seconds=600), T0 + timedelta(seconds=600), 1),
    (interval(600), T0 + timedelta(seconds=600), T0 + timedelta(seconds=3700), T0 + timedelta(seconds=3600), 5),
    (daily("09:00", "UTC"), utc(2026, 12, 10, 9), utc(2026, 12, 10, 23), utc(2026, 12, 10, 9), 0),
    (daily("09:00", "UTC"), utc(2026, 12, 10, 9), utc(2026, 12, 15, 10), utc(2026, 12, 15, 9), 5),
    (weekly("09:00", "UTC", 0, 3), utc(2026, 12, 10, 9), utc(2026, 12, 22, 12), utc(2026, 12, 21, 9), 3),  # Thu, Mon, Thu, Mon
])
def test_latest_due_counts_the_missed_window(spec: RecurrenceSpec, first_due: datetime, now: datetime, latest: datetime, skipped: int) -> None:
    assert latest_due(spec, first_due, now) == (latest, skipped)


def test_latest_due_refuses_a_future_start_and_caps_the_count() -> None:
    with pytest.raises(ContractRefusal):
        latest_due(interval(600), T0 + timedelta(seconds=1), T0)
    far = utc(2026, 12, 10, 9) + timedelta(days=MAX_CATCHUP_STEPS + 50)
    latest, skipped = latest_due(daily("09:00", "UTC"), utc(2026, 12, 10, 9), far)
    assert skipped == MAX_CATCHUP_STEPS and latest < far


# ------------------------------------------------------------------------------------------------- the ledger


class Clock:
    def __init__(self, now: datetime = T0 - timedelta(hours=1)) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def make(tmp_path: Path) -> tuple[DelegationLedger, Clock]:
    clock = Clock()
    return DelegationLedger(tmp_path / "ledger" / "delegation.sqlite3", clock=clock), clock


def schedule(ledger: DelegationLedger, spec: RecurrenceSpec | None = None, key: str = "s1", window: int = 300, label: str = "tea"):  # type: ignore[no-untyped-def]
    return ledger.register_schedule(spec=spec or interval(600), late_window_seconds=window, label=label, idempotency_key=key)


def occurrences(ledger: DelegationLedger, schedule_id: str):  # type: ignore[no-untyped-def]
    return [d for d in ledger.list_delegations() if d.schedule_id == schedule_id]


def test_register_schedule_is_idempotent_and_bounded(tmp_path: Path) -> None:
    ledger, _ = make(tmp_path)
    first = schedule(ledger)
    assert first.state == "ACTIVE" and first.next_due == T0 and schedule(ledger).schedule_id == first.schedule_id
    assert len(ledger.list_schedules()) == 1 and occurrences(ledger, first.schedule_id) == []
    with pytest.raises(ContractRefusal) as error:
        schedule(ledger, window=60)
    assert error.value.code == "IDEMPOTENCY_CONFLICT"
    for kwargs in ({"window": 0}, {"window": 7 * 86400 + 1}, {"key": "bad key"}, {"label": "x" * 121}, {"label": "a\nb"}):
        with pytest.raises(ContractRefusal):
            schedule(ledger, **kwargs)  # type: ignore[arg-type]
    for index in range(99):
        schedule(ledger, key=f"more{index}")
    with pytest.raises(ContractRefusal) as error:
        schedule(ledger, key="one-too-many")
    assert error.value.code == "SCHEDULE_LIMIT"


def test_each_cycle_is_a_normal_one_shot_that_fires_once(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    sch = schedule(ledger)
    assert trigger.tick() == 0  # an hour early
    fired_at: list[datetime] = []
    for minutes in (0, 5, 10, 15, 20):  # two full cycles and the half-way points
        clock.now = T0 + timedelta(minutes=minutes)
        fired_at.append(clock.now) if trigger.tick() else None
        assert trigger.tick() == 0  # a second tick at the same instant fires nothing
    assert fired_at == [T0, T0 + timedelta(minutes=10), T0 + timedelta(minutes=20)]
    rows = occurrences(ledger, sch.schedule_id)
    assert [r.fire_at for r in rows] == fired_at and {r.state for r in rows} == {State.FIRED}
    assert [e[1] for e in ledger.events(rows[0].delegation_id)] == ["REQUESTED", "ARMED", "CLAIMED", "FIRED"]
    notes = ledger.list_notifications()
    assert [(n.schedule_id, n.skipped, n.label) for n in notes] == [(sch.schedule_id, 0, "tea")] * 3
    assert ledger.get_schedule(sch.schedule_id).next_due == T0 + timedelta(minutes=30)
    ledger.ack(notes[0].notification_id)
    assert ledger.get(rows[0].delegation_id).state is State.NOTIFIED


def test_missed_window_fires_at_most_once_and_records_the_skipped(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    sch = schedule(ledger, window=300)
    clock.now = T0
    assert trigger.tick() == 1
    clock.now = T0 + timedelta(seconds=3700)  # five occurrences (+10m .. +50m) missed, the one at +60m is 100 s old
    assert trigger.tick() == 1 and trigger.tick() == 0  # one fire, no catch-up burst
    latest = occurrences(ledger, sch.schedule_id)[-1]
    assert (latest.fire_at, latest.skipped, latest.state) == (T0 + timedelta(seconds=3600), 5, State.FIRED)
    assert ledger.list_notifications()[-1].skipped == 5 and len(ledger.list_notifications()) == 2
    assert ledger.get_schedule(sch.schedule_id).next_due == T0 + timedelta(seconds=4200)  # computed from now, not from the old cursor


def test_missed_window_past_the_late_window_expires_instead_of_firing(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    sch = schedule(ledger, window=300)
    clock.now = T0
    trigger.tick()
    clock.now = T0 + timedelta(seconds=4000)  # the latest due occurrence (+60m) is 400 s old: beyond its 300 s window
    assert trigger.tick() == 0
    latest = occurrences(ledger, sch.schedule_id)[-1]
    assert (latest.state, latest.reason, latest.skipped) == (State.EXPIRED, Reason.EXPIRED, 5)
    assert len(ledger.list_notifications()) == 1
    clock.now = T0 + timedelta(seconds=4200)
    assert trigger.tick() == 1  # the schedule itself carries on


def test_daily_schedule_with_downtime_skips_whole_days_but_fires_one(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    sch = schedule(ledger, daily("09:00", "UTC"), window=3600)
    assert sch.next_due == utc(2026, 12, 11, 9)  # clock is 14:00 on the 10th
    clock.now = utc(2026, 12, 15, 9, 30)  # the machine was off for four days
    assert trigger.tick() == 1
    row = occurrences(ledger, sch.schedule_id)[-1]
    assert (row.fire_at, row.skipped) == (utc(2026, 12, 15, 9), 4)
    assert ledger.get_schedule(sch.schedule_id).next_due == utc(2026, 12, 16, 9)


def test_restart_mid_claim_fails_that_occurrence_only(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    sch = schedule(ledger)
    clock.now = T0
    (due,) = ledger.sweep().due
    assert ledger.claim(due)  # crash here: CLAIMED, no notification
    restarted = DelegationLedger(ledger.path, clock=clock)
    trigger = DelegationTrigger(restarted, 60.0)
    trigger.start()
    try:
        assert restarted.get(due).state is State.FAILED and restarted.get(due).reason is Reason.INTERRUPTED_RESTART
        assert trigger.tick() == 0 and restarted.list_notifications() == []  # never re-fired
        clock.now = T0 + timedelta(minutes=10)
        assert trigger.tick() == 1  # the next cycle is untouched
    finally:
        trigger.stop()
    assert restarted.get_schedule(sch.schedule_id).state == "ACTIVE" and len(occurrences(restarted, sch.schedule_id)) == 2


def test_restart_before_the_cycle_still_fires_it_once(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    sch = schedule(ledger)
    restarted = DelegationLedger(ledger.path, clock=clock)
    clock.now = T0 + timedelta(minutes=1)
    assert DelegationTrigger(restarted, 60.0).tick() == 1 and DelegationTrigger(ledger, 60.0).tick() == 0
    assert len(occurrences(ledger, sch.schedule_id)) == 1


def test_concurrent_sweeps_and_claims_make_one_occurrence_and_one_fire(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    sch = schedule(ledger)
    clock.now = T0
    other = DelegationLedger(ledger.path, clock=clock)
    barrier = threading.Barrier(6)
    claims: list[bool] = []

    def go(target: DelegationLedger) -> None:
        barrier.wait()
        for due in target.sweep().due:
            claims.append(target.claim(due))

    threads = [threading.Thread(target=go, args=(ledger if i % 2 else other,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(occurrences(ledger, sch.schedule_id)) == 1 and claims.count(True) == 1


def test_a_rewound_cursor_cannot_make_the_same_occurrence_twice(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    sch = schedule(ledger)
    clock.now = T0
    DelegationTrigger(ledger, 1.0).tick()
    with sqlite3.connect(ledger.path) as db:  # simulate a lost cursor update
        db.execute("UPDATE schedules SET next_due_utc = '2026-12-10T15:00:00.000000Z'")
    assert ledger.sweep().scheduled == 0  # the occurrence exists: nothing new, the cursor just moves on
    assert len(occurrences(ledger, sch.schedule_id)) == 1 and ledger.get_schedule(sch.schedule_id).next_due == T0 + timedelta(minutes=10)
    assert len(ledger.list_notifications()) == 1


def test_cancel_schedule_stops_future_cycles_and_cancels_the_armed_one(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    sch = schedule(ledger)
    clock.now = T0
    (due,) = ledger.sweep().due  # the occurrence exists (ARMED), nobody has claimed it yet
    assert ledger.cancel_schedule(sch.schedule_id).state == "CANCELLED"
    assert ledger.claim(due) is False and ledger.get(due).state is State.CANCELLED  # cancel was first
    clock.now = T0 + timedelta(hours=5)
    assert trigger.tick() == 0 and len(occurrences(ledger, sch.schedule_id)) == 1 and ledger.list_notifications() == []
    assert ledger.cancel_schedule(sch.schedule_id).state == "CANCELLED"  # twice: a no-op
    with pytest.raises(ContractRefusal) as error:
        ledger.cancel_schedule("sch-" + "0" * 32)
    assert error.value.code == "SCHEDULE_UNKNOWN"


def test_cancel_after_the_claim_lets_that_one_fire_but_no_more(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    sch = schedule(ledger)
    clock.now = T0
    (due,) = ledger.sweep().due
    assert ledger.claim(due)
    ledger.cancel_schedule(sch.schedule_id)  # the claimed occurrence is not recalled
    assert ledger.fire(due).schedule_id == sch.schedule_id and ledger.get(due).state is State.FIRED
    clock.now = T0 + timedelta(hours=1)
    assert trigger.tick() == 0 and len(ledger.list_notifications()) == 1


def test_a_small_clock_step_back_materializes_nothing_and_never_doubles(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    sch = schedule(ledger)
    clock.now = T0 + timedelta(minutes=10)
    assert trigger.tick() == 1  # the cycle at +10m (the one at T0 was folded into it: skipped 1)
    assert occurrences(ledger, sch.schedule_id)[-1].skipped == 1
    clock.now = T0 + timedelta(minutes=5)  # five minutes back, before the occurrence just fired
    sweep = ledger.sweep()
    assert sweep.clock_regressed and sweep.scheduled == 0 and trigger.tick() == 0
    clock.now = T0 + timedelta(minutes=11)  # forward again: the +10m cycle is already done
    assert trigger.tick() == 0 and len(occurrences(ledger, sch.schedule_id)) == 1
    clock.now = T0 + timedelta(minutes=20)
    assert trigger.tick() == 1 and len(occurrences(ledger, sch.schedule_id)) == 2


def test_a_poisoned_future_reading_does_not_silence_a_schedule(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    sch = schedule(ledger, interval(3600), window=600)
    clock.now = T0 + timedelta(days=30)  # one absurd reading: the cursor moves 30 days ahead
    trigger.tick()
    assert ledger.get_schedule(sch.schedule_id).next_due > T0 + timedelta(days=30)
    clock.now = T0 + timedelta(hours=2, minutes=10)  # the real time, far behind the mark: the mark heals and the cursor re-anchors
    ledger.sweep()
    assert ledger.get_schedule(sch.schedule_id).next_due == T0 + timedelta(hours=3)
    clock.now = T0 + timedelta(hours=3)
    assert trigger.tick() == 1


def test_a_real_reset_to_the_past_re_anchors_but_never_refires_an_old_occurrence(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    sch = schedule(ledger, interval(3600), window=3600)
    clock.now = T0 + timedelta(minutes=30)
    assert trigger.tick() == 1  # fires T0; the cursor is T0 + 1h
    clock.now = T0 - timedelta(hours=3)  # the machine's clock was reset far into the past
    ledger.sweep()
    assert ledger.get_schedule(sch.schedule_id).next_due == T0  # the real next occurrence (the anchor)
    clock.now = T0 + timedelta(minutes=1)
    assert trigger.tick() == 0  # (schedule, T0) already has its row: nothing fires twice
    assert len(occurrences(ledger, sch.schedule_id)) == 1 and ledger.get_schedule(sch.schedule_id).next_due == T0 + timedelta(hours=1)


def test_an_s1_ledger_is_refused_not_migrated(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE delegations (a)")
        db.execute("PRAGMA user_version = 1")
    with pytest.raises(ContractRefusal, match="unsupported ledger schema"):
        DelegationLedger(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] == 1  # untouched


def test_an_s2_ledger_missing_a_schedule_trigger_is_refused(tmp_path: Path) -> None:
    ledger, _ = make(tmp_path)
    with sqlite3.connect(ledger.path) as db:
        db.execute("DROP TRIGGER occurrences_need_an_active_schedule")
    with pytest.raises(ContractRefusal, match="occurrences_need_an_active_schedule"):
        DelegationLedger(ledger.path)


def test_schema_triggers_guard_schedules_on_raw_sql(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    sch = schedule(ledger)
    other = schedule(ledger, key="s2")
    clock.now = T0
    (due,) = [d for d in ledger.sweep().due if ledger.get(d).schedule_id == sch.schedule_id]
    ledger.cancel_schedule(other.schedule_id)
    sid, oid = sch.schedule_id, other.schedule_id
    insert = (
        "INSERT INTO delegations (delegation_id, idempotency_key, kind, requester, action, fire_at, expires_at, label, schema_version, "
        "state, reason, created_utc, updated_utc, schedule_id, occurrence_utc, skipped) VALUES "
    )
    with sqlite3.connect(ledger.path, isolation_level=None) as db:
        db.execute("PRAGMA foreign_keys = ON")
        for sql in (
            "DELETE FROM schedules",
            f"UPDATE schedules SET state = 'ACTIVE' WHERE schedule_id = '{oid}'",  # a cancelled schedule never comes back
            f"UPDATE schedules SET next_due_utc = 'x' WHERE schedule_id = '{oid}'",
            f"UPDATE schedules SET state = 'BOGUS' WHERE schedule_id = '{sid}'",
            f"UPDATE schedules SET interval_seconds = 61 WHERE schedule_id = '{sid}'",
            f"UPDATE schedules SET label = 'changed' WHERE schedule_id = '{sid}'",
            f"UPDATE schedules SET late_window_seconds = 1 WHERE schedule_id = '{sid}'",
            f"UPDATE schedules SET late_window_seconds = 99999999 WHERE schedule_id = '{sid}'",
            "INSERT INTO schedules (schedule_id, idempotency_key, recurrence, interval_seconds, anchor_utc, weekdays, late_window_seconds, "
            "label, state, next_due_utc, created_utc, updated_utc) VALUES ('sch-" + "a" * 32 + "', 'raw', 'INTERVAL', 60, 'x', 127, 60, '', "
            "'CANCELLED', 'x', 'x', 'x')",  # born cancelled
            "INSERT INTO schedules (schedule_id, idempotency_key, recurrence, interval_seconds, anchor_utc, weekdays, late_window_seconds, "
            "label, state, next_due_utc, created_utc, updated_utc) VALUES ('sch-" + "b" * 32 + "', 'raw2', 'INTERVAL', 5, 'x', 127, 60, '', "
            "'ACTIVE', 'x', 'x', 'x')",  # interval below the minimum
            insert + f"('dlg-{'c' * 32}', 'raw3', 'OCCURRENCE', 'HUMAN', 'NOTIFY', 'a', 'a', '', 1, 'REQUESTED', 'REQUESTED', 'x', 'x', "
            f"'{oid}', 'a', 0)",  # an occurrence of a cancelled schedule
            insert + f"('dlg-{'e' * 32}', 'raw5', 'ONE_SHOT', 'HUMAN', 'NOTIFY', 'a', 'a', '', 1, 'REQUESTED', 'REQUESTED', 'x', 'x', "
            f"'{sid}', 'a', 0)",  # a one-shot may not carry a schedule
            insert + f"('dlg-{'f' * 32}', 'raw6', 'OCCURRENCE', 'HUMAN', 'NOTIFY', 'a', 'a', '', 1, 'REQUESTED', 'REQUESTED', 'x', 'x', "
            "NULL, NULL, 0)",  # an occurrence must name its schedule
            f"UPDATE delegations SET skipped = 9 WHERE delegation_id = '{due}'",
            f"UPDATE delegations SET occurrence_utc = 'z', fire_at = 'z' WHERE delegation_id = '{due}'",
            f"UPDATE delegations SET schedule_id = '{oid}' WHERE delegation_id = '{due}'",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                db.execute(sql)
        row = db.execute("SELECT occurrence_utc, fire_at FROM delegations WHERE delegation_id = ?", (due,)).fetchone()
        with pytest.raises(sqlite3.DatabaseError):  # a second row for the same (schedule, occurrence time)
            db.execute(insert + f"('dlg-{'9' * 32}', 'dup', 'OCCURRENCE', 'HUMAN', 'NOTIFY', '{row[1]}', '{row[1]}', '', 1, 'REQUESTED', "
                       f"'REQUESTED', 'x', 'x', '{sid}', '{row[0]}', 0)")
    assert ledger.claim(due) and ledger.fire(due).schedule_id == sid
    with sqlite3.connect(ledger.path) as db, pytest.raises(sqlite3.DatabaseError):
        db.execute("UPDATE notifications SET skipped = 3")


# ------------------------------------------------------------------------------------------------------ the CLI


def run_cli(db: Path, *argv: str) -> tuple[int, str, str]:
    import contextlib
    import io

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(["--db", str(db), *argv])
        except SystemExit as exit_:  # argparse
            code = int(exit_.code or 0)
    return code, out.getvalue(), err.getvalue()


def test_cli_register_list_cancel_schedules(tmp_path: Path) -> None:
    db = tmp_path / "d" / "ledger.sqlite3"
    assert run_cli(db, "schedules", "list") == (0, "(no ledger yet)\n", "")
    assert not db.exists()
    code, out, err = run_cli(db, "schedules", "register", "--every-seconds", "600", "--first-at", "2099-01-01T00:00:00+00:00",
                             "--label", "tea", "--key", "k1", "--within-minutes", "5")
    assert code == 0 and "registered sch-" in out and "next 2099-01-01T00:00:00Z" in out, (out, err)
    assert run_cli(db, "schedules", "register", "--every-seconds", "600", "--first-at", "2099-01-01T00:00:00+00:00",
                   "--label", "tea", "--key", "k1", "--within-minutes", "5")[0] == 0  # same request: same schedule
    assert len(DelegationLedger(db).list_schedules()) == 1
    code, out, _ = run_cli(db, "schedules", "register", "--daily", "09:30", "--tz", "UTC", "--label", "morning")
    assert code == 0 and "daily 09:30 UTC" in out
    code, out, _ = run_cli(db, "schedules", "register", "--weekly", "18:00", "--days", "mon,thu", "--tz", "UTC")
    assert code == 0 and "weekly 18:00 UTC mon,thu" in out
    code, out, _ = run_cli(db, "schedules", "list")
    assert code == 0 and out.count("ACTIVE") == 3 and "every 600s" in out
    schedule_id = DelegationLedger(db).list_schedules()[0].schedule_id
    code, out, _ = run_cli(db, "schedules", "cancel", schedule_id)
    assert (code, out.strip()) == (0, f"{schedule_id} is CANCELLED")
    assert run_cli(db, "schedules", "list")[1].count("CANCELLED") == 1


@pytest.mark.parametrize("argv", [
    ("--every-seconds", "59"), ("--every-seconds", "abc"), ("--every-seconds", "99999999999"), ("--every-seconds", "60.5"),
    (), ("--every-seconds", "60", "--daily", "09:00", "--tz", "UTC"), ("--every-seconds", "60", "--tz", "UTC"),
    ("--daily", "09:00"), ("--daily", "25:00", "--tz", "UTC"), ("--daily", "09:00", "--tz", "No/Zone"),
    ("--daily", "09:00", "--tz", "UTC", "--days", "mon"), ("--weekly", "09:00", "--tz", "UTC"),
    ("--weekly", "09:00", "--tz", "UTC", "--days", "funday"), ("--weekly", "09:00", "--tz", "UTC", "--days", ""),
    ("--daily", "09:00", "--tz", "UTC", "--first-at", "2099-01-01T00:00:00Z"),
    ("--daily", "09:00", "--tz", "UTC", "--within-minutes", "0"), ("--daily", "09:00", "--tz", "UTC", "--within-minutes", "999999"),
    ("--daily", "09:00", "--tz", "UTC", "--within-minutes", "nan"), ("--daily", "09:00", "--tz", "UTC", "--label", "x" * 121),
    ("--daily", "09:00", "--tz", "UTC", "--key", "bad key"),
])
def test_cli_refuses_bad_schedules_with_a_delegation_error(tmp_path: Path, argv: tuple[str, ...]) -> None:
    db = tmp_path / "ledger.sqlite3"
    code, out, err = run_cli(db, "schedules", "register", *argv)
    assert code != 0 and out == "" and "Traceback" not in err
    if code == 1:
        assert err.startswith("delegation: ")
    assert not db.exists() or DelegationLedger(db).list_schedules() == []


def test_cli_cancel_unknown_and_notification_shows_skipped(tmp_path: Path) -> None:
    db = tmp_path / "ledger.sqlite3"
    code, _, err = run_cli(db, "schedules", "cancel", "sch-" + "0" * 32)
    assert code == 1 and err.startswith("delegation: SCHEDULE_UNKNOWN")
    clock = Clock(T0)
    ledger = DelegationLedger(db, clock=clock)
    schedule(ledger, interval(600), window=300)
    DelegationTrigger(ledger, 1.0).tick()
    clock.now = T0 + timedelta(seconds=3700)
    DelegationTrigger(ledger, 1.0).tick()
    out = run_cli(db, "notifications", "list")[1]
    assert "(skipped 5 earlier)" in out and out.count("NEW") == 2


# ------------------------------------------------------------------ one bad schedule never blocks the sweep


def test_a_year_9999_reading_does_not_block_one_shots_or_the_clock_mark(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    ledger, clock = make(tmp_path)
    sch = schedule(ledger, interval(600), window=300)
    one_shot = ledger.register(fire_at=T0, expires_at=T0 + timedelta(minutes=30), label="plain", idempotency_key="one")
    clock.now = datetime(9999, 6, 1, tzinfo=UTC)
    with caplog.at_level("WARNING"):
        sweep = ledger.sweep()
        ledger.sweep()
    assert sweep.expired == 1 and ledger.get(one_shot.delegation_id).state is State.EXPIRED  # the one-shot was still judged
    assert ledger.get_schedule(sch.schedule_id).next_due == T0  # unchanged, not half-moved
    assert occurrences(ledger, sch.schedule_id) == []
    assert len([r for r in caplog.records if sch.schedule_id in r.getMessage()]) == 1  # logged once
    with sqlite3.connect(ledger.path) as db:
        assert db.execute("SELECT last_seen_utc FROM clock_seen").fetchone()[0].startswith("9999")  # the mark was kept


def test_a_schedule_with_an_unknown_zone_is_skipped_and_the_others_run(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    ledger, clock = make(tmp_path)
    good = schedule(ledger, interval(600), key="good", window=300)
    bad = schedule(ledger, daily("09:00", "UTC"), key="bad")
    with sqlite3.connect(ledger.path) as db:  # a database from a machine whose tz data had this zone
        db.execute("DROP TRIGGER schedules_only_cursor_and_cancel")  # test-only: the trigger rightly forbids this edit
        db.execute("UPDATE schedules SET tz = 'Mars/Olympus', next_due_utc = '2026-12-10T10:00:00.000000Z' WHERE schedule_id = ?", (bad.schedule_id,))
    clock.now = T0
    with caplog.at_level("WARNING"):
        assert DelegationTrigger(ledger, 1.0).tick() == 1
        DelegationTrigger(ledger, 1.0).tick()
    assert len(occurrences(ledger, good.schedule_id)) == 1 and occurrences(ledger, bad.schedule_id) == []
    assert len([r for r in caplog.records if bad.schedule_id in r.getMessage()]) == 1
