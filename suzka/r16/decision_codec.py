"""R16 U4-A0: pure, bounded prospective Decision authority *shapes*.

None of these constructors, digests, ticket identities, or event fences attest an
issuer, change AgentState, install a runtime owner, or publish a Decision. The
future U4-B owner must authenticate source and issuer and atomically commit to
the versioned StateWAL/AgentState authority before a Decision is authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from enum import Enum
from hashlib import sha256
from typing import ClassVar, Final, Self

from suzka.identifiers import validate_identifier
from suzka.limits import MAX_PERSISTED_EVENT_SEQUENCE, MAX_PERSISTED_REVISION
from suzka.r16.contracts import (
    MAX_JSON_BYTES,
    UNCERTAINTY_SCALE,
    CandidateKind,
    DecisionRecord,
    PlanCandidate,
    canonical_json,
    checksum,
    closed,
    digest,
    integer,
    parse_json,
    sequence,
)

SCHEMA_VERSION: Final = 1
MAX_DECISIONS: Final = 2
MAX_BINDINGS: Final = 4
MAX_DECISION_BYTES: Final = MAX_JSON_BYTES  # 65,536 B, including all U1 fields
MAX_ENVELOPE_BYTES: Final = 96 * 1024  # 98,304 B, including witnesses
MAX_ROOT_BYTES: Final = 256 * 1024  # 262,144 B, including index/framing/digest
_MAX_INTENT_BYTES: Final = 8 * 1024
_MAX_TICKET_BYTES: Final = 1024
_MAX_BINDING_BYTES: Final = 4 * 1024

_INTENT_DOMAIN: Final = b"PROJECT-SUZKA:R16:REVIEW-INTENT:V1\0"
_DECISION_ID_DOMAIN: Final = b"PROJECT-SUZKA:R16:ISSUED-DECISION-ID:V1\0"
_ONTOLOGY_SEMANTICS: Final = (
    (
        "source_first",
        (
            ("verify_goal_source", "check", ()),
            ("assess_review_readiness", "assess", ("verify_goal_source",)),
        ),
    ),
    (
        "responsibility_review",
        (
            ("verify_goal_source", "check", ()),
            ("compare_review_constraints", "compare", ("verify_goal_source",)),
            ("assess_review_readiness", "assess", ("compare_review_constraints",)),
        ),
    ),
)
_POLICY_SEMANTICS: Final = (
    "human-approved-source-review-honesty/v1",
    "goal-only-source-first",
    "independent-commitment-constraint-review",
    "no-positive-no-op-without-review-unnecessary-proof",
)
ONTOLOGY_DIGEST_V1: Final = sha256(
    b"PROJECT-SUZKA:R16:STEP-ONTOLOGY:V1\0" + canonical_json(_ONTOLOGY_SEMANTICS)
).hexdigest()
POLICY_DIGEST_V1: Final = sha256(
    b"PROJECT-SUZKA:R16:DECISION-POLICY:V1\0" + canonical_json(_POLICY_SEMANTICS)
).hexdigest()


class _CodecError(ValueError):
    """Closed, source-text-free pure validation error."""


def _exact_version(version: object) -> None:
    if type(version) is not int or version != SCHEMA_VERSION:
        raise _CodecError("unsupported Decision authority codec version")


def _event_sequence(value: object) -> int:
    return integer(
        value, "event sequence", minimum=1, maximum=MAX_PERSISTED_EVENT_SEQUENCE
    )


def _revision(value: object) -> int:
    return integer(value, "revision", maximum=MAX_PERSISTED_REVISION)


def _hex_ticket(value: object) -> str:
    # Shape only. A0 cannot prove randomness or issue a ticket.
    if (
        type(value) is not str
        or len(value) != 32
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise _CodecError("ticket must be exactly 128 bits of lowercase hex")
    return value


def _optional_digest(value: object) -> str | None:
    return None if value is None else digest(value, "optional digest")


def _optional_id(value: object) -> str | None:
    return None if value is None else validate_identifier(value)


def _utc_stamp(value: object) -> str:
    if type(value) is not str:
        raise _CodecError("event time must be canonical UTC string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise _CodecError("invalid event time") from exc
    if (
        parsed.tzinfo is None
        or parsed.utcoffset() != timedelta(0)
        or parsed.isoformat(timespec="microseconds") != value
    ):
        raise _CodecError("event time must be exact UTC microseconds")
    return value


def _encode(value: object) -> object:
    if isinstance(value, (_PureCodec, DecisionRecord)):
        return value.canonical_value()
    if type(value) is tuple:
        return [_encode(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value


@dataclass(frozen=True, slots=True)
class _PureCodec:
    """Independent strict canonical V1 value; never a source/issuer proof."""

    schema_version: int
    _domain: ClassVar[bytes]
    _maximum: ClassVar[int]

    def __post_init__(self) -> None:
        _exact_version(self.schema_version)

    def canonical_value(self) -> dict[str, object]:
        body = {f.name: _encode(getattr(self, f.name)) for f in fields(self)}
        return {**body, "content_digest": checksum(self._domain, body)}

    def canonical_bytes(self) -> bytes:
        result = canonical_json(self.canonical_value())
        if len(result) > self._maximum:
            raise _CodecError("Decision codec canonical bytes exceed the bound")
        return result

    def _check_bytes(self) -> None:
        _ = self.canonical_bytes()

    @property
    def content_digest(self) -> str:
        return digest(self.canonical_value()["content_digest"], "content_digest")

    @classmethod
    def from_value(cls, value: object) -> Self:
        row = closed(
            value,
            (*(f.name for f in fields(cls)), "content_digest"),
            cls.__name__,
        )
        claimed = digest(row["content_digest"], "content_digest")
        instance = cls._from_fields(row)
        if instance.content_digest != claimed:
            raise _CodecError("content digest differs from declared fields")
        if instance.canonical_bytes() != canonical_json(row):
            raise _CodecError("Decision codec value is not canonical")
        return instance

    @classmethod
    def from_json(cls, raw: bytes) -> Self:
        return cls.from_value(parse_json(raw, cls._maximum))

    @classmethod
    def _from_fields(cls, row: dict[str, object]) -> Self:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class ReviewIntentKeyV1(_PureCodec):
    """Exact source/policy *assertions*, not proof that sources are authentic."""

    goal_id: str
    goal_revision: int
    goal_digest: str
    goal_proposal_receipt_digest: str
    goal_adopt_receipt_digest: str
    value_id: str
    value_revision: int
    value_digest: str
    experience_id: str
    experience_digest: str
    goal_proposal_event_id: str
    motivation_event_id: str
    motivation_receipt_digest: str
    context_id: str
    context_revision: int
    commitment_id: str | None
    commitment_digest: str | None
    commitment_accept_receipt_digest: str | None
    ontology_version: int
    policy_version: int

    _domain: ClassVar[bytes] = _INTENT_DOMAIN
    _maximum: ClassVar[int] = _MAX_INTENT_BYTES

    def __post_init__(self) -> None:
        _PureCodec.__post_init__(self)
        for name in (
            "goal_id",
            "goal_digest",
            "goal_proposal_receipt_digest",
            "goal_adopt_receipt_digest",
            "value_digest",
            "experience_digest",
            "motivation_receipt_digest",
        ):
            digest(getattr(self, name), name)
        for name in (
            "value_id",
            "experience_id",
            "goal_proposal_event_id",
            "motivation_event_id",
            "context_id",
        ):
            validate_identifier(getattr(self, name))
        if self.value_id != "honesty":
            raise _CodecError("V1 review-integrity policy requires honesty Value")
        _revision(self.goal_revision)
        _revision(self.value_revision)
        _revision(self.context_revision)
        optional = (
            _optional_id(self.commitment_id),
            _optional_digest(self.commitment_digest),
            _optional_digest(self.commitment_accept_receipt_digest),
        )
        if any(item is None for item in optional) != all(
            item is None for item in optional
        ):
            raise _CodecError("Commitment evidence must be entirely present or absent")
        _exact_version(self.ontology_version)
        _exact_version(self.policy_version)
        self._check_bytes()

    @classmethod
    def _from_fields(cls, row: dict[str, object]) -> Self:
        return cls(
            _exact_version_for_parse(row["schema_version"]),
            digest(row["goal_id"], "goal_id"),
            _revision(row["goal_revision"]),
            digest(row["goal_digest"], "goal_digest"),
            digest(row["goal_proposal_receipt_digest"], "goal_proposal_receipt_digest"),
            digest(row["goal_adopt_receipt_digest"], "goal_adopt_receipt_digest"),
            validate_identifier(row["value_id"]),
            _revision(row["value_revision"]),
            digest(row["value_digest"], "value_digest"),
            validate_identifier(row["experience_id"]),
            digest(row["experience_digest"], "experience_digest"),
            validate_identifier(row["goal_proposal_event_id"]),
            validate_identifier(row["motivation_event_id"]),
            digest(row["motivation_receipt_digest"], "motivation_receipt_digest"),
            validate_identifier(row["context_id"]),
            _revision(row["context_revision"]),
            _optional_id(row["commitment_id"]),
            _optional_digest(row["commitment_digest"]),
            _optional_digest(row["commitment_accept_receipt_digest"]),
            _exact_version_for_parse(row["ontology_version"]),
            _exact_version_for_parse(row["policy_version"]),
        )


def _exact_version_for_parse(value: object) -> int:
    _exact_version(value)
    return SCHEMA_VERSION


def decision_id_for_intent(intent: ReviewIntentKeyV1) -> str:
    """Domain-separated prospective publisher ID, NOT the U3 preview ID."""
    if type(intent) is not ReviewIntentKeyV1:
        raise TypeError("Decision ID requires exact ReviewIntentKeyV1")
    return sha256(_DECISION_ID_DOMAIN + intent.canonical_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class DecisionReviewTicketV1(_PureCodec):
    """128-bit *form* only; the real owner must mint unpredictable bytes."""

    ticket: str

    _domain: ClassVar[bytes] = b"PROJECT-SUZKA:R16:DECISION-TICKET:V1\0"
    _maximum: ClassVar[int] = _MAX_TICKET_BYTES

    def __post_init__(self) -> None:
        _PureCodec.__post_init__(self)
        _hex_ticket(self.ticket)
        self._check_bytes()

    @classmethod
    def _from_fields(cls, row: dict[str, object]) -> Self:
        return cls(
            _exact_version_for_parse(row["schema_version"]),
            _hex_ticket(row["ticket"]),
        )


@dataclass(frozen=True, slots=True)
class DecisionEnvelopeV1(_PureCodec):
    """Immutable prospective Decision + private evidence and issuer assertions."""

    decision_id: str
    intent: ReviewIntentKeyV1
    decision: DecisionRecord
    initial_ticket: DecisionReviewTicketV1
    issuer_event_id: str
    issuer_event_sequence: int
    issuer_recorded_at: str
    ontology_digest: str
    policy_digest: str

    _domain: ClassVar[bytes] = b"PROJECT-SUZKA:R16:DECISION-ENVELOPE:V1\0"
    _maximum: ClassVar[int] = MAX_ENVELOPE_BYTES

    def __post_init__(self) -> None:
        _PureCodec.__post_init__(self)
        digest(self.decision_id, "decision_id")
        if type(self.intent) is not ReviewIntentKeyV1:
            raise TypeError("envelope needs exact intent")
        if type(self.decision) is not DecisionRecord:
            raise TypeError("envelope needs exact U1 DecisionRecord")
        if type(self.initial_ticket) is not DecisionReviewTicketV1:
            raise TypeError("envelope needs exact private ticket shape")
        self.intent.__post_init__()
        self.initial_ticket.__post_init__()
        self.decision.__post_init__()
        if len(self.decision.canonical_bytes()) > MAX_DECISION_BYTES:
            raise _CodecError("U1 Decision exceeds emitted 65,536 byte bound")
        expected = decision_id_for_intent(self.intent)
        if self.decision_id != expected or self.decision.decision_id != expected:
            raise _CodecError("publisher Decision ID must bind exact intent")
        for candidate in self.decision.candidates:
            if (
                candidate.goal.goal_id != self.intent.goal_id
                or candidate.goal.revision != self.intent.goal_revision
                or candidate.goal.goal_digest != self.intent.goal_digest
                or candidate.value.value_id != self.intent.value_id
                or candidate.value.revision != self.intent.value_revision
                or candidate.value.value_digest != self.intent.value_digest
            ):
                raise _CodecError("Decision candidates use another Goal/Value")
        validate_identifier(self.issuer_event_id)
        _event_sequence(self.issuer_event_sequence)
        _utc_stamp(self.issuer_recorded_at)
        if self.ontology_digest != ONTOLOGY_DIGEST_V1:
            raise _CodecError("unknown Plan ontology semantics")
        if self.policy_digest != POLICY_DIGEST_V1:
            raise _CodecError("unknown Decision policy semantics")
        # U1 validates a generic DAG, not that these are the *claimed* code-owned
        # Plan ontology. Bind the complete step graph to this semantic version.
        plan_specifications = dict(_ONTOLOGY_SEMANTICS)
        branches: dict[str, PlanCandidate] = {}
        for candidate in self.decision.candidates:
            if candidate.kind is CandidateKind.NO_OP:
                continue
            if candidate.plan is None:
                raise _CodecError("Plan candidate without its DAG")
            steps = tuple(
                (step.step_id, step.kind.value, step.depends_on)
                for step in candidate.plan.steps
            )
            matches = tuple(
                branch
                for branch, specification in plan_specifications.items()
                if specification == steps
            )
            if len(matches) != 1 or matches[0] in branches:
                raise _CodecError("Plan DAG does not match the declared ontology")
            branches[matches[0]] = candidate
        if set(branches) != set(plan_specifications):
            raise _CodecError("both distinct V1 review Plan semantics are required")
        selected_branch = (
            "responsibility_review"
            if self.intent.commitment_id is not None
            else "source_first"
        )
        selected = branches[selected_branch]
        if (
            self.decision.selected.candidate_id != selected.candidate_id
            or self.decision.selected.candidate_digest != selected.content_digest
            or self.decision.uncertainty != UNCERTAINTY_SCALE
        ):
            raise _CodecError("selection violates the source-grounded V1 policy")
        self._check_bytes()

    @classmethod
    def _from_fields(cls, row: dict[str, object]) -> Self:
        return cls(
            _exact_version_for_parse(row["schema_version"]),
            digest(row["decision_id"], "decision_id"),
            ReviewIntentKeyV1.from_value(row["intent"]),
            DecisionRecord.from_value(row["decision"]),
            DecisionReviewTicketV1.from_value(row["initial_ticket"]),
            validate_identifier(row["issuer_event_id"]),
            _event_sequence(row["issuer_event_sequence"]),
            _utc_stamp(row["issuer_recorded_at"]),
            digest(row["ontology_digest"], "ontology_digest"),
            digest(row["policy_digest"], "policy_digest"),
        )


class TicketBindingKind(str, Enum):
    INITIAL = "initial"
    DUPLICATE_ALIAS = "duplicate_alias"


@dataclass(frozen=True, slots=True)
class DecisionTicketBindingV1(_PureCodec):
    """A candidate ticket→Decision relation, NOT an admission or lookup right."""

    ticket: DecisionReviewTicketV1
    intent_key: ReviewIntentKeyV1
    decision_id: str
    binding_event_id: str
    event_sequence: int
    kind: TicketBindingKind

    _domain: ClassVar[bytes] = b"PROJECT-SUZKA:R16:DECISION-TICKET-BINDING:V1\0"
    _maximum: ClassVar[int] = _MAX_BINDING_BYTES

    def __post_init__(self) -> None:
        _PureCodec.__post_init__(self)
        if type(self.ticket) is not DecisionReviewTicketV1:
            raise TypeError("binding requires exact ticket")
        if type(self.intent_key) is not ReviewIntentKeyV1:
            raise TypeError("binding requires exact intent")
        self.ticket.__post_init__()
        self.intent_key.__post_init__()
        digest(self.decision_id, "decision_id")
        if self.decision_id != decision_id_for_intent(self.intent_key):
            raise _CodecError("binding Decision ID differs from intent")
        validate_identifier(self.binding_event_id)
        _event_sequence(self.event_sequence)
        if type(self.kind) is not TicketBindingKind:
            raise TypeError("binding kind must be exact closed enum")
        self._check_bytes()

    @classmethod
    def _from_fields(cls, row: dict[str, object]) -> Self:
        kind = row["kind"]
        if type(kind) is not str:
            raise TypeError("binding kind must be string")
        try:
            parsed_kind = TicketBindingKind(kind)
        except ValueError as exc:
            raise _CodecError("unknown binding kind") from exc
        return cls(
            _exact_version_for_parse(row["schema_version"]),
            DecisionReviewTicketV1.from_value(row["ticket"]),
            ReviewIntentKeyV1.from_value(row["intent_key"]),
            digest(row["decision_id"], "decision_id"),
            validate_identifier(row["binding_event_id"]),
            _event_sequence(row["event_sequence"]),
            parsed_kind,
        )


@dataclass(frozen=True, slots=True)
class DecisionAuthoritySnapshotV1(_PureCodec):
    """Finite, canonical candidate root with referential event-fence consistency."""

    decisions: tuple[DecisionEnvelopeV1, ...]
    ticket_bindings: tuple[DecisionTicketBindingV1, ...]

    _domain: ClassVar[bytes] = b"PROJECT-SUZKA:R16:DECISION-AUTHORITY:V1\0"
    _maximum: ClassVar[int] = MAX_ROOT_BYTES

    def __post_init__(self) -> None:
        _PureCodec.__post_init__(self)
        sequence(self.decisions, "decisions", MAX_DECISIONS, json_input=False)
        sequence(
            self.ticket_bindings,
            "ticket_bindings",
            MAX_BINDINGS,
            json_input=False,
        )
        for decision in self.decisions:
            if type(decision) is not DecisionEnvelopeV1:
                raise TypeError("Decision root requires exact immutable envelopes")
            decision.__post_init__()
        for binding in self.ticket_bindings:
            if type(binding) is not DecisionTicketBindingV1:
                raise TypeError("Decision root requires exact immutable bindings")
            binding.__post_init__()

        issuers = tuple(item.issuer_event_sequence for item in self.decisions)
        if issuers != tuple(sorted(set(issuers))):
            raise _CodecError("Decision envelopes must be issuer-sequence ordered")
        if len({item.issuer_event_id for item in self.decisions}) != len(
            self.decisions
        ):
            raise _CodecError("issuer event ID reused by another Decision")
        ids = tuple(item.decision_id for item in self.decisions)
        if len(set(ids)) != len(ids):
            raise _CodecError("duplicate Decision ID")
        intents = tuple(item.intent.content_digest for item in self.decisions)
        if len(set(intents)) != len(intents):
            raise _CodecError("one intent cannot issue multiple Decisions")

        bind_sequences = tuple(x.event_sequence for x in self.ticket_bindings)
        if bind_sequences != tuple(sorted(set(bind_sequences))):
            raise _CodecError("bindings must be strictly increasing by sequence")
        if len({b.binding_event_id for b in self.ticket_bindings}) != len(
            self.ticket_bindings
        ):
            raise _CodecError("binding event ID reused")
        if len({b.ticket.ticket for b in self.ticket_bindings}) != len(
            self.ticket_bindings
        ):
            raise _CodecError("ticket reused by another binding")

        by_id = {item.decision_id: item for item in self.decisions}
        primaries: dict[str, int] = {identity: 0 for identity in by_id}
        for binding in self.ticket_bindings:
            target = by_id.get(binding.decision_id)
            if target is None:
                raise _CodecError("ticket refers to absent Decision")
            if binding.intent_key != target.intent:
                raise _CodecError("ticket intent does not match target Decision")
            fence = (binding.binding_event_id, binding.event_sequence)
            issuer = (target.issuer_event_id, target.issuer_event_sequence)
            if binding.kind is TicketBindingKind.INITIAL:
                if fence != issuer or binding.ticket != target.initial_ticket:
                    raise _CodecError("INITIAL must match original issuer fence/ticket")
                primaries[target.decision_id] += 1
            elif (
                binding.event_sequence <= target.issuer_event_sequence
                or binding.binding_event_id == target.issuer_event_id
            ):
                raise _CodecError("duplicate alias must postdate its target issuer")
        if any(count != 1 for count in primaries.values()):
            raise _CodecError("every Decision requires exactly one INITIAL ticket")
        self._check_bytes()

    @classmethod
    def empty(cls) -> DecisionAuthoritySnapshotV1:
        return cls(SCHEMA_VERSION, (), ())

    @classmethod
    def _from_fields(cls, row: dict[str, object]) -> Self:
        return cls(
            _exact_version_for_parse(row["schema_version"]),
            tuple(
                DecisionEnvelopeV1.from_value(item)
                for item in sequence(
                    row["decisions"], "decisions", MAX_DECISIONS, json_input=True
                )
            ),
            tuple(
                DecisionTicketBindingV1.from_value(item)
                for item in sequence(
                    row["ticket_bindings"],
                    "ticket_bindings",
                    MAX_BINDINGS,
                    json_input=True,
                )
            ),
        )


def validate_append_only(
    previous: DecisionAuthoritySnapshotV1,
    current: DecisionAuthoritySnapshotV1,
) -> None:
    """Pure prefix check only. Not a real WAL/issuer mutation authority."""
    if (
        type(previous) is not DecisionAuthoritySnapshotV1
        or type(current) is not DecisionAuthoritySnapshotV1
    ):
        raise TypeError("append-only check requires exact Decision roots")
    previous.__post_init__()
    current.__post_init__()
    if (
        current.decisions[: len(previous.decisions)] != previous.decisions
        or current.ticket_bindings[: len(previous.ticket_bindings)]
        != previous.ticket_bindings
    ):
        raise _CodecError("Decision roots cannot edit/reorder/prune retained history")


def project_v11_candidate_max_bytes() -> tuple[int, int, int]:
    """Non-activating worst-legal *conditional* AgentState v11 projection.

    No AgentState schema, union, capture/restore, StateWAL or runtime change.
    The future v11 schema owner must still prove all of its actual validators,
    exact legal field maxima and the WAL operational resource envelope.
    """
    from suzka.r15.bounds import derive_r15_schema_budget
    from suzka.r15.continuity_state import MAX_CHECKPOINT_BYTES, checkpoint_max_bytes
    from suzka.runtime.agent_state import (
        AGENT_STATE_FUTURE_STATE_RESERVE_BYTES,
        AGENT_STATE_MAX_SERIALIZED_BYTES,
        project_agent_state_schema_max_bytes,
        project_agent_state_v10_schema_max_bytes,
    )

    if checkpoint_max_bytes() != MAX_CHECKPOINT_BYTES:
        raise RuntimeError("R15 checkpoint maximum changed")
    budget = derive_r15_schema_budget()
    projected = project_agent_state_schema_max_bytes(
        schema_version=11,
        base_schema_version=9,
        added_field_maxima={
            "relationship_state": budget.relationship_bytes,
            "narrative_self_state": budget.narrative_bytes,
            "self_model_state": budget.self_model_bytes,
            "narrative_admission_checkpoint": checkpoint_max_bytes(),
            "decision_state": MAX_ROOT_BYTES,
        },
    )
    prior = project_agent_state_v10_schema_max_bytes()
    if AGENT_STATE_FUTURE_STATE_RESERVE_BYTES != 16 * 1024 * 1024:
        raise RuntimeError("full future-state reserve not preserved")
    if projected > AGENT_STATE_MAX_SERIALIZED_BYTES or projected < prior:
        raise RuntimeError("future Decision root capacity is not feasible")
    return prior, projected, AGENT_STATE_MAX_SERIALIZED_BYTES - projected
