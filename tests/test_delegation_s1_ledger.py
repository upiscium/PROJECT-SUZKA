"""Delegation S1: the ledger, the one-shot Trigger, the CLI and the proof that firing never calls the model."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import sqlite3
import stat
import threading
import time

import pytest

from suzka.delegation import cli
from suzka.delegation.contracts import ContractRefusal, Reason, State
from suzka.delegation.ledger import DelegationLedger
from suzka.delegation.trigger import DelegationTrigger

T0 = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime = T0 - timedelta(hours=1)) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def make(tmp_path: Path) -> tuple[DelegationLedger, Clock]:
    clock = Clock()
    return DelegationLedger(tmp_path / "ledger" / "delegation.sqlite3", clock=clock), clock


def register(ledger: DelegationLedger, key: str = "k1", label: str = "tea", minutes: int = 0, window: int = 30):  # type: ignore[no-untyped-def]
    return ledger.register(
        fire_at=T0 + timedelta(minutes=minutes), expires_at=T0 + timedelta(minutes=minutes + window), label=label, idempotency_key=key
    )


def test_file_is_private_and_wal_and_strict(tmp_path: Path) -> None:
    ledger, _ = make(tmp_path)
    register(ledger)
    assert stat.S_IMODE(os.stat(ledger.path).st_mode) == 0o600 and stat.S_IMODE(os.stat(ledger.path.parent).st_mode) == 0o700
    with sqlite3.connect(ledger.path) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert "STRICT" in db.execute("SELECT sql FROM sqlite_master WHERE name = 'delegations'").fetchone()[0]


def test_symlink_and_foreign_database_are_refused(tmp_path: Path) -> None:
    target = tmp_path / "t.sqlite3"
    target.touch()
    link = tmp_path / "l.sqlite3"
    link.symlink_to(target)
    with pytest.raises(ContractRefusal):
        DelegationLedger(link)
    foreign = tmp_path / "f.sqlite3"
    with sqlite3.connect(foreign) as db:
        db.execute("CREATE TABLE x (a)")
    with pytest.raises(ContractRefusal):
        DelegationLedger(foreign)


def test_an_old_ledger_missing_triggers_is_refused_and_left_alone(tmp_path: Path) -> None:
    ledger, _ = make(tmp_path)
    with sqlite3.connect(ledger.path) as db:
        db.execute("DROP TRIGGER delegations_no_delete")
    with pytest.raises(ContractRefusal, match="delegations_no_delete.*Move the old file"):
        DelegationLedger(ledger.path)
    assert ledger.path.exists()
    DelegationLedger(make(tmp_path / "other")[0].path)  # a complete ledger still opens


def test_register_is_armed_and_idempotent(tmp_path: Path) -> None:
    ledger, _ = make(tmp_path)
    first = register(ledger)
    assert first.state is State.ARMED and ledger.events(first.delegation_id) == [
        (None, "REQUESTED", "REQUESTED"), ("REQUESTED", "ARMED", "ARMED")]
    assert register(ledger).delegation_id == first.delegation_id and len(ledger.list_delegations()) == 1
    with pytest.raises(ContractRefusal) as error:
        register(ledger, label="other")
    assert error.value.code == "IDEMPOTENCY_CONFLICT"


@pytest.mark.parametrize("kwargs", [
    {"label": "x" * 121}, {"idempotency_key": "bad key"}, {"fire_at": T0.replace(tzinfo=None)},
    {"expires_at": T0 - timedelta(days=1), "fire_at": T0 - timedelta(days=2)},  # already past the deadline
])
def test_register_refuses_bad_input(tmp_path: Path, kwargs: dict[str, object]) -> None:
    ledger, _ = make(tmp_path)
    base: dict[str, object] = dict(fire_at=T0, expires_at=T0 + timedelta(minutes=5), label="x", idempotency_key="k")
    base.update(kwargs)
    with pytest.raises(ContractRefusal):
        ledger.register(**base)  # type: ignore[arg-type]
    assert ledger.list_delegations() == []


def test_not_due_then_due_fires_once_with_one_notification(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    row = register(ledger)
    assert trigger.tick() == 0 and ledger.list_notifications() == []
    clock.now = T0
    assert trigger.tick() == 1 and trigger.tick() == 0
    (note,) = ledger.list_notifications()
    assert (note.delegation_id, note.label, note.acked_utc) == (row.delegation_id, "tea", None)
    assert ledger.get(row.delegation_id).state is State.FIRED
    assert [e[1] for e in ledger.events(row.delegation_id)] == ["REQUESTED", "ARMED", "CLAIMED", "FIRED"]


def test_late_inside_window_fires_and_past_deadline_expires(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    trigger = DelegationTrigger(ledger, 1.0)
    late = register(ledger, "late", window=30)
    gone = register(ledger, "gone", minutes=-50, window=10)  # deadline T0-40min: expired by the time of the sweep
    clock.now = T0 + timedelta(minutes=20)
    assert trigger.tick() == 1
    assert ledger.get(late.delegation_id).state is State.FIRED and ledger.get(gone.delegation_id).state is State.EXPIRED


def test_cancel_before_fire_never_fires_and_cancel_after_claim_is_refused(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    first = register(ledger, "a")
    ledger.cancel(first.delegation_id)
    assert ledger.cancel(first.delegation_id).state is State.CANCELLED  # twice: a no-op
    clock.now = T0
    assert ledger.sweep().due == () and ledger.claim(first.delegation_id) is False  # cancel-vs-fire: cancel was first
    second = register(ledger, "b")
    assert ledger.claim(second.delegation_id) is True
    with pytest.raises(ContractRefusal) as error:
        ledger.cancel(second.delegation_id)  # the fire wins
    assert error.value.code == "ILLEGAL_TRANSITION"
    ledger.fire(second.delegation_id)
    assert len(ledger.list_notifications()) == 1


def test_double_claim_exactly_one_wins(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    row = register(ledger)
    clock.now = T0
    wins: list[bool] = []
    barrier = threading.Barrier(8)

    def go() -> None:
        barrier.wait()
        wins.append(ledger.claim(row.delegation_id))

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert wins.count(True) == 1


def test_restart_while_claimed_fails_it_and_never_fires_again(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    row = register(ledger)
    clock.now = T0
    assert ledger.claim(row.delegation_id)  # crash here: CLAIMED, no notification
    restarted = DelegationLedger(ledger.path, clock=clock)
    trigger = DelegationTrigger(restarted, 60.0)
    trigger.start()
    try:
        assert restarted.get(row.delegation_id).state is State.FAILED
        assert restarted.get(row.delegation_id).reason is Reason.INTERRUPTED_RESTART
        assert trigger.tick() == 0 and restarted.list_notifications() == []
    finally:
        trigger.stop()


def test_restart_while_armed_still_fires_once(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    row = register(ledger)
    restarted = DelegationLedger(ledger.path, clock=clock)
    trigger = DelegationTrigger(restarted, 60.0)
    trigger.start()
    try:
        clock.now = T0 + timedelta(minutes=1)
        assert trigger.tick() == 1
    finally:
        trigger.stop()
    assert restarted.get(row.delegation_id).state is State.FIRED and len(restarted.list_notifications()) == 1


def test_clock_going_backwards_decides_nothing(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    row = register(ledger, window=10)
    clock.now = T0 - timedelta(minutes=5)
    assert ledger.sweep().due == ()  # records the reading
    clock.now = T0 + timedelta(minutes=5)
    assert ledger.sweep().due == (row.delegation_id,)  # reading recorded: T0 + 5 min
    sweep = ledger.sweep(T0 + timedelta(minutes=1))  # now behind the latest reading
    assert sweep.clock_regressed and sweep.due == () and sweep.expired == 0
    assert ledger.get(row.delegation_id).state is State.ARMED


def test_ack_moves_fired_to_notified_once(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    row = register(ledger)
    clock.now = T0
    DelegationTrigger(ledger, 1.0).tick()
    (note,) = ledger.list_notifications(unacked_only=True)
    acked = ledger.ack(note.notification_id)
    assert acked.acked_utc is not None and ledger.get(row.delegation_id).state is State.NOTIFIED
    assert ledger.ack(note.notification_id) == acked and ledger.list_notifications(unacked_only=True) == []
    with pytest.raises(ContractRefusal):
        ledger.ack(999)


def test_schema_triggers_enforce_the_closed_rules_on_raw_sql(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    row = register(ledger)
    clock.now = T0
    DelegationTrigger(ledger, 1.0).tick()
    with sqlite3.connect(ledger.path) as db:
        for sql in (
            "UPDATE delegations SET state = 'ARMED'",  # terminal-ish FIRED -> ARMED
            "UPDATE delegations SET label = 'changed'",
            "DELETE FROM delegations",
            "DELETE FROM delegation_events",
            "UPDATE delegation_events SET reason = 'FIRED'",
            "DELETE FROM notifications",
            "UPDATE notifications SET label = 'changed'",
            "UPDATE notifications SET acked_utc = NULL",
            "INSERT INTO notifications (delegation_id, kind, label, created_utc) VALUES ('" + row.delegation_id + "', 'TRIGGER_FIRED', 'x', 'y')",
            "UPDATE delegations SET state = 'BOGUS'",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                db.execute(sql)


def test_raw_sql_cannot_make_out_of_order_or_unborn_moves(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    armed = register(ledger, "a")
    claimed = register(ledger, "c")
    clock.now = T0
    assert ledger.claim(claimed.delegation_id) is True
    a_id, born = armed.delegation_id, "dlg-" + "e" * 32
    event = "INSERT INTO delegation_events (delegation_id, from_state, to_state, reason, at_utc) VALUES "
    with sqlite3.connect(ledger.path, isolation_level=None) as db:
        db.execute("PRAGMA foreign_keys = ON")
        for sql in (
            f"UPDATE delegations SET state = 'FIRED' WHERE delegation_id = '{a_id}'",  # ARMED -> FIRED
            f"UPDATE delegations SET state = 'CANCELLED' WHERE delegation_id = '{claimed.delegation_id}'",  # CLAIMED -> CANCELLED
            f"UPDATE delegations SET reason = 'FIRED' WHERE delegation_id = '{a_id}'",  # a reason without a move
            event + f"('{a_id}', 'ARMED', 'FIRED', 'FIRED', 'z')",  # out of order
            event + f"('{a_id}', NULL, 'REQUESTED', 'REQUESTED', 'z')",  # a second birth
            event + f"('{a_id}', 'REQUESTED', 'ARMED', 'ARMED', 'z')",  # repeats an old move
            f"INSERT INTO notifications (delegation_id, kind, label, created_utc) VALUES ('{a_id}', 'TRIGGER_FIRED', 'x', 'y')",
            "INSERT INTO delegations (delegation_id, idempotency_key, kind, requester, action, fire_at, expires_at, label, "
            f"schema_version, state, reason, created_utc, updated_utc) VALUES ('{born}', 'raw', 'ONE_SHOT', 'HUMAN', 'NOTIFY', 'a', 'b', '', 1, "
            "'ARMED', 'ARMED', 'c', 'd')",  # born ARMED
        ):
            with pytest.raises(sqlite3.DatabaseError):
                db.execute(sql)
    assert ledger.get(a_id).state is State.ARMED and ledger.get(claimed.delegation_id).state is State.CLAIMED


def test_claim_rechecks_the_deadline_in_code_and_in_sql(tmp_path: Path) -> None:
    ledger, clock = make(tmp_path)
    row = register(ledger, window=10)
    clock.now = T0 + timedelta(minutes=11)  # past expires_at, before any sweep expired it
    assert ledger.claim(row.delegation_id) is False and ledger.get(row.delegation_id).state is State.ARMED
    assert ledger.sweep().expired == 1
    other = register(ledger, "o", minutes=100, window=10)  # deadline T0 + 110 min
    with sqlite3.connect(ledger.path, isolation_level=None) as db:
        with pytest.raises(sqlite3.DatabaseError):
            db.execute(
                "UPDATE delegations SET state = 'CLAIMED', reason = 'CLAIMED', updated_utc = '2099-01-01T00:00:00.000000Z' "
                f"WHERE delegation_id = '{other.delegation_id}'"
            )


def test_an_existing_parent_directory_is_never_chmodded(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    DelegationLedger(shared / "d.sqlite3")
    assert stat.S_IMODE(os.stat(shared).st_mode) == 0o755  # left as it was
    DelegationLedger(tmp_path / "fresh" / "d.sqlite3")
    assert stat.S_IMODE(os.stat(tmp_path / "fresh").st_mode) == 0o700  # a directory it created is private


def test_a_far_future_reading_does_not_poison_the_clock_and_can_be_reset(tmp_path: Path) -> None:
    ledger, _ = make(tmp_path)
    ledger.register(fire_at=T0, expires_at=T0 + timedelta(minutes=10), label="", idempotency_key="first")
    ledger.sweep(T0 - timedelta(minutes=30))
    ledger.sweep(T0 + timedelta(days=3650))  # one bogus far-future reading becomes the mark
    other = register(ledger, "o", minutes=60 * 24 * 365 * 20)  # armed far ahead, so it is not touched by the bogus reading
    sweep = ledger.sweep(T0 + timedelta(minutes=1))  # real time again: far behind the mark is a reset, not a regression
    assert sweep.clock_regressed is False
    sweep = ledger.sweep(T0 + timedelta(minutes=2))
    assert sweep.clock_regressed is False and ledger.get(other.delegation_id).state is State.ARMED
    ledger.reset_clock()  # the Human's reset path
    with sqlite3.connect(ledger.path) as db:
        assert db.execute("SELECT count(*) FROM clock_seen").fetchone()[0] == 0


def test_a_small_step_back_is_still_a_regression_and_writes_nothing(tmp_path: Path) -> None:
    ledger, _ = make(tmp_path)
    register(ledger, minutes=600)
    ledger.sweep(T0)
    assert ledger.sweep(T0 - timedelta(minutes=5)).clock_regressed is True


def test_a_sweep_with_nothing_armed_or_fresh_and_not_due_writes_nothing(tmp_path: Path) -> None:
    ledger, _ = make(tmp_path)
    with sqlite3.connect(ledger.path) as watcher:
        def data_version() -> int:
            return int(watcher.execute("PRAGMA data_version").fetchone()[0])

        start = data_version()
        assert ledger.sweep(T0).due == ()  # nothing armed
        assert data_version() == start
        register(ledger, minutes=600)
        mid = data_version()
        ledger.sweep(T0)  # armed, not due, first reading: records the mark once
        recorded = data_version()
        assert recorded != mid
        for seconds in (1, 2, 3):  # fresh mark, still not due: no write at all
            assert ledger.sweep(T0 + timedelta(seconds=seconds)).due == ()
        assert data_version() == recorded


def test_stop_is_prompt_and_a_repeated_error_is_logged_once(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    ledger, _ = make(tmp_path)
    assert ledger._busy_timeout <= 5.0  # so a locked file cannot hold stop() for long
    trigger = DelegationTrigger(ledger, 0.01)

    def boom() -> int:
        raise sqlite3.OperationalError("database is locked")

    trigger.tick = boom  # type: ignore[method-assign]
    with caplog.at_level("WARNING"):
        trigger.start()
        time.sleep(0.3)
        trigger.stop()
    assert len([r for r in caplog.records if "tick failed" in r.getMessage()]) == 1


def test_stop_gives_up_on_a_stuck_tick_and_reports_it_alive(tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    from suzka.delegation import trigger as trigger_module

    monkeypatch.setattr(trigger_module, "_JOIN_GRACE_S", 0.0)
    ledger = DelegationLedger(tmp_path / "stuck.sqlite3", busy_timeout=0.2)
    trigger = DelegationTrigger(ledger, 0.01)
    release = threading.Event()
    entered = threading.Event()

    def stuck() -> int:
        entered.set()
        release.wait(10)
        return 0

    trigger.tick = stuck  # type: ignore[method-assign]
    trigger.start()
    assert entered.wait(5)
    started = time.monotonic()
    with caplog.at_level("WARNING"):
        trigger.stop()
    assert time.monotonic() - started < 3
    assert len([r for r in caplog.records if "did not stop in time" in r.getMessage()]) == 1
    assert trigger.threads_alive() == ("suzka-delegation-trigger",)
    release.set()
    deadline = time.monotonic() + 5
    while trigger.threads_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert trigger.threads_alive() == ()


# ---------------------------------------------------------------------------------------------------- the thread


def test_thread_fires_on_its_own_and_stops_cleanly(tmp_path: Path) -> None:
    ledger = DelegationLedger(tmp_path / "d.sqlite3")  # the real clock
    now = datetime.now(UTC)
    ledger.register(fire_at=now + timedelta(seconds=0.3), expires_at=now + timedelta(minutes=5), label="real", idempotency_key="rt")
    trigger = DelegationTrigger(ledger, 0.05)
    assert trigger.threads_alive() == ()
    trigger.start()
    trigger.start()  # no second thread
    try:
        assert trigger.threads_alive() == ("suzka-delegation-trigger",)
        end = time.monotonic() + 10
        while not ledger.list_notifications() and time.monotonic() < end:
            time.sleep(0.02)
        assert [n.label for n in ledger.list_notifications()] == ["real"]
    finally:
        trigger.stop()
    assert trigger.threads_alive() == ()


def test_a_fire_error_fails_the_delegation_instead_of_retrying(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger, clock = make(tmp_path)
    row = register(ledger)
    clock.now = T0

    def boom(_self: DelegationLedger, _id: str) -> None:
        raise sqlite3.OperationalError("disk")

    monkeypatch.setattr(DelegationLedger, "fire", boom)
    trigger = DelegationTrigger(ledger, 1.0)
    assert trigger.tick() == 0 and trigger.tick() == 0
    assert ledger.get(row.delegation_id).state is State.FAILED and ledger.get(row.delegation_id).reason is Reason.FIRE_ERROR


# ---------------------------------------------------------------------------------------------------- the CLI


def run_cli(tmp_path: Path, *argv: str) -> tuple[int, str, str]:
    import contextlib
    import io

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(["--db", str(tmp_path / "cli.sqlite3"), *argv])
        except SystemExit as exit_:  # argparse refusing a bad value or a missing argument
            code = int(exit_.code or 0)
    return code, out.getvalue(), err.getvalue()


def test_cli_list_never_creates_the_file(tmp_path: Path) -> None:
    for argv in (("notifications", "list"), ("triggers", "list")):
        code, out, _ = run_cli(tmp_path, *argv)
        assert code == 0 and "no ledger" in out
    assert not (tmp_path / "cli.sqlite3").exists()


def test_cli_register_list_ack_cancel(tmp_path: Path) -> None:
    code, out, _ = run_cli(tmp_path, "triggers", "register", "--in-seconds", "0", "--label", "stretch", "--key", "k")
    assert code == 0 and "registered dlg-" in out
    delegation_id = out.split()[1]
    assert run_cli(tmp_path, "triggers", "register", "--in-seconds", "0", "--label", "stretch", "--key", "k")[0] == 1  # fire time differs
    ledger = DelegationLedger(tmp_path / "cli.sqlite3")
    assert DelegationTrigger(ledger, 1.0).tick() == 1
    code, out, _ = run_cli(tmp_path, "notifications", "list")
    assert code == 0 and "NEW" in out and "stretch" in out
    code, out, _ = run_cli(tmp_path, "notifications", "ack", "1")
    assert code == 0 and "acknowledged 1" in out
    assert "(no notifications)" in run_cli(tmp_path, "notifications", "list")[1]
    assert "stretch" in run_cli(tmp_path, "notifications", "list", "--all")[1]
    code, _, err = run_cli(tmp_path, "triggers", "cancel", delegation_id)  # already FIRED/NOTIFIED
    assert code == 1 and "ILLEGAL_TRANSITION" in err


def test_cli_register_then_cancel_in_the_future(tmp_path: Path) -> None:
    out = run_cli(tmp_path, "triggers", "register", "--in-seconds", "3600")[1]
    delegation_id = out.split()[1]
    assert f"{delegation_id} is CANCELLED" in run_cli(tmp_path, "triggers", "cancel", delegation_id)[1]
    assert "CANCELLED" in run_cli(tmp_path, "triggers", "list")[1]


@pytest.mark.parametrize("argv", [
    ("triggers", "register"), ("triggers", "register", "--at", "tomorrow at 3pm"),
    ("triggers", "register", "--at", "2026-12-10T15:00:00Z", "--in-seconds", "5"), ("triggers", "register", "--in-seconds", "-1"),
])
def test_cli_takes_structured_time_only(tmp_path: Path, argv: tuple[str, ...]) -> None:
    code, _, err = run_cli(tmp_path, *argv)
    assert code in (1, 2) and ("delegation:" in err or "error:" in err)


@pytest.mark.parametrize("argv", [
    ("triggers", "register", "--in-seconds", "nan"), ("triggers", "register", "--in-seconds", "1e20"),
    ("triggers", "register", "--in-seconds", "10", "--within-minutes", "inf"),
    ("triggers", "register", "--in-seconds", "10", "--within-minutes", "0"),
    ("notifications", "ack", "99999999999999999999"), ("notifications", "ack", "0"),
    ("triggers", "register", "--at", "9999-12-31T23:59:59+00:00", "--within-minutes", "5000000"),
])
def test_cli_refuses_absurd_numbers_without_a_traceback(tmp_path: Path, argv: tuple[str, ...]) -> None:
    import contextlib
    import io

    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        try:
            code = cli.main(["--db", str(tmp_path / "cli.sqlite3"), *argv])
        except SystemExit as exit_:  # argparse's own refusal of a bad value
            code = int(exit_.code or 0)
    assert code in (1, 2) and "Traceback" not in err.getvalue()
    assert "e-0" not in err.getvalue()  # the lower bound reads 0.000001, not 1e-06


def test_cli_prints_a_locked_database_instead_of_a_traceback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "cli.sqlite3"
    DelegationLedger(path)
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    monkeypatch.setattr(cli, "BUSY_TIMEOUT_S", 0.1)
    try:
        code, _, err = run_cli(tmp_path, "triggers", "register", "--in-seconds", "60")
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert code == 1 and err.startswith("delegation:") and "locked" in err and "Traceback" not in err


def test_cli_clock_reset(tmp_path: Path) -> None:
    run_cli(tmp_path, "triggers", "register", "--in-seconds", "60")
    assert run_cli(tmp_path, "clock", "reset")[0] == 0


def test_cli_follows_the_config_flag(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("delegation:\n  enabled: false\n", encoding="utf-8")
    assert cli.main(["--config", str(config), "triggers", "list"]) == 1


# ------------------------------------------------------------------------ firing never calls the model (inference 0)


ALLOWED_SUZKA = ("suzka.delegation", "suzka.runtime.thread_liveness", "suzka.config")  # everything else in suzka is forbidden


def imported_modules(path: Path) -> tuple[set[str], list[str]]:
    """Every module a file may import (absolute and relative, ``from m import x`` as both ``m`` and ``m.x``) and the
    dynamic-import spellings it uses."""

    package = "suzka.delegation"
    modules: set[str] = set()
    dynamic: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                base = ".".join([*parts, *([base] if base else [])])
            modules.add(base)
            modules.update(f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Name) and node.id in ("__import__", "importlib"):
            dynamic.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in ("import_module", "__import__"):
            dynamic.append(node.attr)
    return modules, dynamic


def stray_modules(modules: set[str]) -> set[str]:
    return {m for m in modules if m.startswith("suzka") and not m.startswith(ALLOWED_SUZKA) and m != "suzka"}


def test_the_delegation_package_imports_no_model_runtime_api_or_journal_module() -> None:
    root = Path(__file__).resolve().parents[1] / "suzka" / "delegation"
    for path in root.glob("*.py"):
        modules, dynamic = imported_modules(path)
        assert dynamic == [], (path.name, dynamic)
        assert not stray_modules(modules), (path.name, stray_modules(modules))


def test_the_import_guard_catches_the_spellings_it_must(tmp_path: Path) -> None:
    sample = tmp_path / "x.py"
    sample.write_text("from suzka.runtime import agent_runtime\nfrom ..r19 import contracts\nfrom . import ledger\nimport importlib\n"
                      "importlib.import_module('suzka.api')\nfrom suzka.api import server\nimport suzka.journal\n", encoding="utf-8")
    modules, dynamic = imported_modules(sample)
    stray = stray_modules(modules)
    assert {"suzka.runtime.agent_runtime", "suzka.r19.contracts", "suzka.api.server", "suzka.journal"} <= stray
    assert "suzka.delegation.ledger" in modules and "suzka.delegation.ledger" not in stray
    assert set(dynamic) == {"importlib", "import_module"}


def test_firing_in_the_real_app_makes_zero_model_calls(tmp_path: Path) -> None:
    from test_fastapi_backend import ThinkingProvider, _client, _settings

    class RecordingProvider(ThinkingProvider):
        def __init__(self) -> None:
            super().__init__()
            object.__setattr__(self, "calls", [])

        def __getattribute__(self, name: str):  # type: ignore[no-untyped-def]
            value = super().__getattribute__(name)
            if callable(value) and not name.startswith("_") and name != "calls":
                super().__getattribute__("calls").append(name)
            return value

    base = _settings(tmp_path)
    settings = base.model_copy(update={"delegation": base.delegation.model_copy(
        update={"enabled": True, "path": tmp_path / "private" / "delegation" / "delegation.sqlite3", "poll_seconds": 0.05})})
    provider = RecordingProvider()
    with _client(tmp_path, settings=settings, provider=provider) as client:
        trigger = client.app.state.delegation_trigger
        assert trigger.threads_alive() == ("suzka-delegation-trigger",)
        provider.calls.clear()  # startup may touch the provider; only what happens from here counts
        ledger = DelegationLedger(settings.delegation.path)
        now = datetime.now(UTC)
        ledger.register(fire_at=now + timedelta(seconds=0.2), expires_at=now + timedelta(minutes=5), label="no model", idempotency_key="app")
        end = time.monotonic() + 10
        while not ledger.list_notifications() and time.monotonic() < end:
            time.sleep(0.02)
        assert [n.label for n in ledger.list_notifications()] == ["no model"]
        assert provider.calls == []
        assert json.dumps(ledger.events(ledger.list_delegations()[0].delegation_id))
    assert trigger.threads_alive() == ()


def test_disabled_by_default_means_no_thread_and_no_file(tmp_path: Path) -> None:
    from test_fastapi_backend import _client, _settings

    settings = _settings(tmp_path)
    assert settings.delegation.enabled is False
    with _client(tmp_path, settings=settings) as client:
        assert client.app.state.delegation_trigger is None
    assert not settings.delegation.path.exists()
