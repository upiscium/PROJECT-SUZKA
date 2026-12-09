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
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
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
        code = cli.main(["--db", str(tmp_path / "cli.sqlite3"), *argv])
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
    assert code == 1 and "delegation:" in err


def test_cli_follows_the_config_flag(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("delegation:\n  enabled: false\n", encoding="utf-8")
    assert cli.main(["--config", str(config), "triggers", "list"]) == 1


# ------------------------------------------------------------------------ firing never calls the model (inference 0)


def test_the_delegation_package_imports_no_model_or_runtime_module() -> None:
    forbidden = ("suzka.runtime.agent_runtime", "suzka.runtime.chat_turn", "suzka.model", "suzka.chat", "suzka.r19", "suzka.r18", "suzka.agent")
    root = Path(__file__).resolve().parents[1] / "suzka" / "delegation"
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not [n for n in names if n.startswith(forbidden)], (path.name, names)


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
