"""Delegation S0: the pure contract (envelope + state machine) and its failure-case matrix."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from suzka.delegation.contracts import (
    TERMINAL, TRANSITIONS, Action, ContractRefusal, DelegationEnvelope, Due, Event, Kind, Requester, State, TARGET,
    judge_due, recover_after_restart, step,
)

T0 = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)


def envelope(**over: object) -> DelegationEnvelope:
    base: dict[str, object] = dict(
        delegation_id="dlg-" + "a" * 32, idempotency_key="k1", kind=Kind.ONE_SHOT, requester=Requester.HUMAN,
        action=Action.NOTIFY, fire_at=T0, expires_at=T0 + timedelta(hours=1), created_at=T0 - timedelta(days=1), label="tea",
    )
    base.update(over)
    return DelegationEnvelope(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize("over", [
    {"delegation_id": "dlg-xyz"}, {"delegation_id": 5}, {"idempotency_key": ""}, {"idempotency_key": "a b"},
    {"kind": "ONE_SHOT"}, {"requester": "SUZKA"}, {"action": "RUN"}, {"fire_at": datetime(2026, 1, 1)},
    {"expires_at": T0 - timedelta(seconds=1)}, {"label": "x" * 121}, {"label": "a\nb"}, {"schema_version": 2},
])
def test_envelope_rejects_open_or_malformed_values(over: dict[str, object]) -> None:
    with pytest.raises(ContractRefusal) as error:
        envelope(**over)
    assert error.value.code == "ENVELOPE_INVALID"


def test_envelope_normalizes_to_utc_and_is_frozen() -> None:
    jst = timezone(timedelta(hours=9))
    e = envelope(fire_at=datetime(2026, 12, 11, 0, 0, tzinfo=jst), expires_at=datetime(2026, 12, 11, 1, 0, tzinfo=jst))
    assert e.fire_at == T0 and e.fire_at.utcoffset() == timedelta(0)
    with pytest.raises(AttributeError):
        e.action = Action.NOTIFY  # type: ignore[misc]


def test_same_request_ignores_id_and_creation_time() -> None:
    assert envelope().same_request(envelope(delegation_id="dlg-" + "b" * 32, created_at=T0))
    assert not envelope().same_request(envelope(fire_at=T0 + timedelta(minutes=1)))


def test_transition_table_is_closed_and_terminals_are_final() -> None:
    assert set(TRANSITIONS) == set(State) and set(TARGET) == set(Event)
    assert all(not TRANSITIONS[s] for s in TERMINAL) and all(TRANSITIONS[s] for s in set(State) - TERMINAL)
    assert all(s in TRANSITIONS for t in TRANSITIONS.values() for s in t)


# (start state, event, expected state, applied); expected state None means a refusal.  Every failure family is here.
MATRIX = [
    # happy path
    (State.REQUESTED, Event.ARM, State.ARMED, True),
    (State.ARMED, Event.CLAIM, State.CLAIMED, True),
    (State.CLAIMED, Event.FIRE, State.FIRED, True),
    (State.FIRED, Event.ACK, State.NOTIFIED, True),
    # duplicate delivery of an event already applied: no-op
    (State.ARMED, Event.ARM, State.ARMED, False),
    (State.CLAIMED, Event.CLAIM, State.CLAIMED, False),
    (State.FIRED, Event.FIRE, State.FIRED, False),
    (State.CANCELLED, Event.CANCEL, State.CANCELLED, False),
    (State.EXPIRED, Event.EXPIRE, State.EXPIRED, False),
    (State.NOTIFIED, Event.ACK, State.NOTIFIED, False),
    # cancel before claim wins; cancel-vs-fire race: whoever moved first wins
    (State.ARMED, Event.CANCEL, State.CANCELLED, True),
    (State.CANCELLED, Event.CLAIM, None, None),  # claim after cancel: refused, never fires
    (State.CLAIMED, Event.CANCEL, None, None),  # cancel after claim: refused, the fire wins
    (State.FIRED, Event.CANCEL, None, None),
    # out of order
    (State.REQUESTED, Event.CLAIM, None, None),
    (State.REQUESTED, Event.FIRE, None, None),
    (State.ARMED, Event.FIRE, None, None),
    (State.ARMED, Event.ACK, None, None),
    (State.CLAIMED, Event.ACK, None, None),
    # expiry
    (State.ARMED, Event.EXPIRE, State.EXPIRED, True),
    (State.CLAIMED, Event.EXPIRE, None, None),
    (State.EXPIRED, Event.CLAIM, None, None),
    # failure
    (State.CLAIMED, Event.FAIL, State.FAILED, True),
    (State.FAILED, Event.FIRE, None, None),
    (State.FIRED, Event.FAIL, None, None),
]


@pytest.mark.parametrize(("start", "event", "state", "applied"), MATRIX)
def test_failure_matrix(start: State, event: Event, state: State | None, applied: bool | None) -> None:
    if state is None:
        with pytest.raises(ContractRefusal) as error:
            step(start, event)
        assert error.value.code == "ILLEGAL_TRANSITION"
    else:
        result = step(start, event)
        assert (result.state, result.applied) == (state, applied)


def test_terminal_states_accept_nothing_new() -> None:
    for state in TERMINAL:
        for event in Event:
            if TARGET[event] is state:
                assert step(state, event).applied is False
            else:
                with pytest.raises(ContractRefusal):
                    step(state, event)


DUE = [
    # (now offset from fire_at, last_seen offset or None, expected)
    (timedelta(seconds=-1), None, Due.NOT_YET),
    (timedelta(0), None, Due.FIRE),
    (timedelta(minutes=30), None, Due.FIRE),  # late but inside the deadline: still fires once
    (timedelta(hours=1), None, Due.FIRE),  # exactly the deadline is on time
    (timedelta(hours=1, seconds=1), None, Due.EXPIRE),
    (timedelta(minutes=5), timedelta(minutes=6), Due.CLOCK_REGRESSED),  # clock went backwards
    (timedelta(hours=2), timedelta(hours=3), Due.CLOCK_REGRESSED),  # a regressed reading never expires it
    (timedelta(minutes=5), timedelta(minutes=5), Due.FIRE),
]


@pytest.mark.parametrize(("offset", "seen", "expected"), DUE)
def test_judge_due(offset: timedelta, seen: timedelta | None, expected: Due) -> None:
    e = envelope()
    assert judge_due(T0 + offset, e.fire_at, e.expires_at, None if seen is None else T0 + seen) is expected


def test_judge_due_refuses_naive_time() -> None:
    with pytest.raises(ContractRefusal):
        judge_due(datetime(2026, 1, 1), T0, T0, None)


@pytest.mark.parametrize(("state", "event"), [
    (State.REQUESTED, None), (State.ARMED, None), (State.CLAIMED, Event.FAIL), (State.FIRED, None),
    (State.NOTIFIED, None), (State.CANCELLED, None), (State.EXPIRED, None), (State.FAILED, None),
])
def test_restart_recovery(state: State, event: Event | None) -> None:
    assert recover_after_restart(state) is event
    if event is not None:
        assert step(state, event).state is State.FAILED  # a CLAIMED occurrence is never re-fired
