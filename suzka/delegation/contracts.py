"""Delegation contract (#430 S0): the envelope and the closed state machine.  Pure Python: no store, thread or I/O.

Owns: the shape of one delegation request and the legal moves of its state.
May: validate values and say what a transition or a clock reading means.
Must not: hold authority from text.  Every field that decides behaviour is a closed enum, an id or a timestamp; the
only free text is ``label``, which is inert display text typed by the Human and never interpreted.  A delegation
never calls a model, a Tool or the AgentRuntime: its only effect (S1) is a notification row.

State machine (one-shot)::

    REQUESTED -> ARMED -> CLAIMED -> FIRED -> NOTIFIED
         |          |         |
         |          |         +-> FAILED   (a claim whose outcome is unknown after a restart is never re-fired)
         |          +-> CANCELLED | EXPIRED
         +-> CANCELLED | FAILED

CLAIMED means "one firer owns this occurrence"; once claimed, a cancel is refused (the fire wins) and a second
claim is refused.  FIRED = the notification was written; NOTIFIED = the Human acknowledged it.  CANCELLED, EXPIRED,
FAILED and NOTIFIED are terminal.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import re
from typing import Final

SCHEMA_VERSION: Final = 1
_ID: Final = re.compile(r"dlg-[0-9a-f]{32}")
_KEY: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")
MAX_LABEL: Final = 120


class Kind(StrEnum):
    ONE_SHOT = "ONE_SHOT"
    OCCURRENCE = "OCCURRENCE"  # S2: one materialized occurrence of a recurring schedule; otherwise an ordinary one-shot


class Requester(StrEnum):
    HUMAN = "HUMAN"  # SUZKA self-registration is a later, governed addition


class Action(StrEnum):
    NOTIFY = "NOTIFY"  # the only action: write a notification row


class State(StrEnum):
    REQUESTED = "REQUESTED"
    ARMED = "ARMED"
    CLAIMED = "CLAIMED"
    FIRED = "FIRED"
    NOTIFIED = "NOTIFIED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"


class Event(StrEnum):
    ARM = "ARM"
    CLAIM = "CLAIM"
    FIRE = "FIRE"
    ACK = "ACK"
    CANCEL = "CANCEL"
    EXPIRE = "EXPIRE"
    FAIL = "FAIL"


class Reason(StrEnum):
    REQUESTED = "REQUESTED"
    ARMED = "ARMED"
    CLAIMED = "CLAIMED"
    FIRED = "FIRED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    CANCELLED_BY_HUMAN = "CANCELLED_BY_HUMAN"
    EXPIRED = "EXPIRED"
    INTERRUPTED_RESTART = "INTERRUPTED_RESTART"
    FIRE_ERROR = "FIRE_ERROR"
    INVALID = "INVALID"


TERMINAL: Final = frozenset({State.NOTIFIED, State.CANCELLED, State.EXPIRED, State.FAILED})
TARGET: Final[dict[Event, State]] = {
    Event.ARM: State.ARMED, Event.CLAIM: State.CLAIMED, Event.FIRE: State.FIRED, Event.ACK: State.NOTIFIED,
    Event.CANCEL: State.CANCELLED, Event.EXPIRE: State.EXPIRED, Event.FAIL: State.FAILED,
}
TRANSITIONS: Final[dict[State, frozenset[State]]] = {
    State.REQUESTED: frozenset({State.ARMED, State.CANCELLED, State.FAILED}),
    State.ARMED: frozenset({State.CLAIMED, State.CANCELLED, State.EXPIRED}),
    State.CLAIMED: frozenset({State.FIRED, State.FAILED}),
    State.FIRED: frozenset({State.NOTIFIED}),
    State.NOTIFIED: frozenset(),
    State.CANCELLED: frozenset(),
    State.EXPIRED: frozenset(),
    State.FAILED: frozenset(),
}


class ContractRefusal(ValueError):
    """A closed refusal; ``code`` names it."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def _aware(value: datetime, name: str) -> datetime:
    if type(value) is not datetime or value.tzinfo is None or value.utcoffset() is None:
        raise ContractRefusal("ENVELOPE_INVALID", f"{name} must be a timezone-aware datetime")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class DelegationEnvelope:
    """One delegation request.  Frozen; built (and validated) once, then only ever read."""

    delegation_id: str
    idempotency_key: str
    kind: Kind
    requester: Requester
    action: Action
    fire_at: datetime
    expires_at: datetime  # the deadline: a fire later than this is EXPIRED, never late-fired
    created_at: datetime
    label: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.delegation_id) is not str or not _ID.fullmatch(self.delegation_id):
            raise ContractRefusal("ENVELOPE_INVALID", "delegation_id must look like dlg-<32 hex>")
        if type(self.idempotency_key) is not str or not _KEY.fullmatch(self.idempotency_key):
            raise ContractRefusal("ENVELOPE_INVALID", "idempotency_key form")
        for name, enum in (("kind", Kind), ("requester", Requester), ("action", Action)):
            if not isinstance(getattr(self, name), enum):
                raise ContractRefusal("ENVELOPE_INVALID", f"{name} must be a closed {enum.__name__} value")
        if self.schema_version != SCHEMA_VERSION:
            raise ContractRefusal("ENVELOPE_INVALID", "unsupported schema_version")
        fire, expires, created = (_aware(getattr(self, n), n) for n in ("fire_at", "expires_at", "created_at"))
        if expires < fire:
            raise ContractRefusal("ENVELOPE_INVALID", "expires_at must not be before fire_at")
        if type(self.label) is not str or len(self.label) > MAX_LABEL or not self.label.isprintable():
            raise ContractRefusal("ENVELOPE_INVALID", "label must be short printable display text")
        object.__setattr__(self, "fire_at", fire)
        object.__setattr__(self, "expires_at", expires)
        object.__setattr__(self, "created_at", created)

    def same_request(self, other: DelegationEnvelope) -> bool:
        """The idempotency comparison: what the Human asked for, ignoring the generated id and creation time."""

        return (self.kind, self.requester, self.action, self.fire_at, self.expires_at, self.label) == \
            (other.kind, other.requester, other.action, other.fire_at, other.expires_at, other.label)


@dataclass(frozen=True, slots=True)
class StepResult:
    state: State
    applied: bool  # False: a duplicate of an already-applied event (a no-op, not an error)


def step(current: State, event: Event) -> StepResult:
    """Apply one event.  A repeat of the event that produced ``current`` is a harmless no-op (duplicate delivery);
    any other move that is not in ``TRANSITIONS`` is ``ILLEGAL_TRANSITION`` (out of order, cancel after claim, ...)."""

    target = TARGET[event]
    if target in TRANSITIONS[current]:
        return StepResult(target, True)
    if target is current:
        return StepResult(current, False)
    raise ContractRefusal("ILLEGAL_TRANSITION", f"{current.value} --{event.value}--> {target.value}")


class Due(StrEnum):
    NOT_YET = "NOT_YET"
    FIRE = "FIRE"
    EXPIRE = "EXPIRE"
    CLOCK_REGRESSED = "CLOCK_REGRESSED"  # the clock went backwards: decide nothing this tick


def judge_due(now: datetime, fire_at: datetime, expires_at: datetime, last_seen: datetime | None) -> Due:
    """What an ARMED delegation should do at ``now``.  ``last_seen`` is the latest clock reading already observed
    (persisted by the caller).  A reading before it is a regression: never fire early and never expire on it.
    ``now == expires_at`` is still on time; strictly after is EXPIRED."""

    now, fire_at, expires_at = _aware(now, "now"), _aware(fire_at, "fire_at"), _aware(expires_at, "expires_at")
    if last_seen is not None and now < _aware(last_seen, "last_seen"):
        return Due.CLOCK_REGRESSED
    if now > expires_at:
        return Due.EXPIRE
    return Due.FIRE if now >= fire_at else Due.NOT_YET


def recover_after_restart(state: State) -> Event | None:
    """What to do with a persisted state when the process restarts.  ARMED stays armed (the due check decides);
    CLAIMED has an unknown outcome and is FAILED, never fired again; everything else is left alone."""

    return Event.FAIL if state is State.CLAIMED else None


__all__ = [
    "MAX_LABEL", "SCHEMA_VERSION", "TARGET", "TERMINAL", "TRANSITIONS", "Action", "ContractRefusal", "DelegationEnvelope",
    "Due", "Event", "Kind", "Reason", "Requester", "State", "StepResult", "judge_due", "recover_after_restart", "step",
]
