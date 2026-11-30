"""Pure R16 U4-A0 codec: no v11 schema, runtime issuer or WAL activation."""

from __future__ import annotations

from dataclasses import replace
from json import dumps
from hashlib import sha256

import pytest

from suzka.r16 import contracts
from suzka.r16.contracts import (
    CandidateKind,
    CandidateSelection,
    DecisionRecord,
    GoalEvidenceRef,
    PlanCandidate,
    PlanDAG,
    PlanStep,
    ReasonCode,
    StepKind,
    ValueEvidenceRef,
)
from suzka.r16 import decision_codec as codec
from suzka.r16.decision_codec import (
    DecisionAuthoritySnapshotV1,
    DecisionEnvelopeV1,
    DecisionReviewTicketV1,
    DecisionTicketBindingV1,
    ReviewIntentKeyV1,
    TicketBindingKind,
    decision_id_for_intent,
    project_v11_candidate_max_bytes,
    validate_append_only,
)


def h(value: str) -> str:
    return sha256(value.encode("ascii")).hexdigest()


def intent(index: int, *, commitment: bool = False) -> ReviewIntentKeyV1:
    return ReviewIntentKeyV1(
        1,
        h(f"goal-{index}"),
        1,
        h(f"goal-record-{index}"),
        h(f"proposal-receipt-{index}"),
        h(f"adopt-receipt-{index}"),
        "honesty",
        index,
        h(f"value-state-{index}"),
        h(f"experience-{index}"),
        h(f"experience-record-{index}"),
        f"goal-proposal-{index}",
        f"motivation-event-{index}",
        h(f"motivation-receipt-{index}"),
        f"context-{index}",
        index,
        h(f"commitment-{index}") if commitment else None,
        h(f"commitment-state-{index}") if commitment else None,
        h(f"commitment-accept-{index}") if commitment else None,
        1,
        1,
    )


def ticket(number: int) -> DecisionReviewTicketV1:
    return DecisionReviewTicketV1(1, f"{number:032x}")


def decision(source: ReviewIntentKeyV1) -> DecisionRecord:
    identity = decision_id_for_intent(source)
    goal = GoalEvidenceRef(1, source.goal_id, source.goal_revision, source.goal_digest)
    value = ValueEvidenceRef(
        1, source.value_id, source.value_revision, source.value_digest
    )
    a = PlanDAG(
        1,
        h(f"plan-a-{identity}"),
        (
            PlanStep(1, "verify_goal_source", StepKind.CHECK, ()),
            PlanStep(
                1,
                "assess_review_readiness",
                StepKind.ASSESS,
                ("verify_goal_source",),
            ),
        ),
    )
    b = PlanDAG(
        1,
        h(f"plan-b-{identity}"),
        (
            PlanStep(1, "verify_goal_source", StepKind.CHECK, ()),
            PlanStep(
                1,
                "compare_review_constraints",
                StepKind.COMPARE,
                ("verify_goal_source",),
            ),
            PlanStep(
                1,
                "assess_review_readiness",
                StepKind.ASSESS,
                ("compare_review_constraints",),
            ),
        ),
    )
    choices = (
        PlanCandidate(1, "a", CandidateKind.PLAN, goal, value, a),
        PlanCandidate(1, "b", CandidateKind.PLAN, goal, value, b),
        PlanCandidate(1, "noop", CandidateKind.NO_OP, goal, value, None),
    )
    chosen = choices[1] if source.commitment_id is not None else choices[0]
    return DecisionRecord(
        1,
        identity,
        choices,
        CandidateSelection(1, chosen.candidate_id, chosen.content_digest),
        ReasonCode.PLAN_PREFERRED,
        contracts.UNCERTAINTY_SCALE,
    )


def envelope(
    index: int,
    *,
    event_sequence: int,
    ticket_number: int,
    commitment: bool = False,
) -> DecisionEnvelopeV1:
    source = intent(index, commitment=commitment)
    return DecisionEnvelopeV1(
        1,
        decision_id_for_intent(source),
        source,
        decision(source),
        ticket(ticket_number),
        f"r16-decision-event-{index}",
        event_sequence,
        "2026-11-07T09:00:00.000000+00:00",
        codec.ONTOLOGY_DIGEST_V1,
        codec.POLICY_DIGEST_V1,
    )


def initial(record: DecisionEnvelopeV1) -> DecisionTicketBindingV1:
    return DecisionTicketBindingV1(
        1,
        record.initial_ticket,
        record.intent,
        record.decision_id,
        record.issuer_event_id,
        record.issuer_event_sequence,
        TicketBindingKind.INITIAL,
    )


def alias(
    record: DecisionEnvelopeV1, *, event_sequence: int, ticket_number: int
) -> DecisionTicketBindingV1:
    return DecisionTicketBindingV1(
        1,
        ticket(ticket_number),
        record.intent,
        record.decision_id,
        f"r16-alias-event-{event_sequence}",
        event_sequence,
        TicketBindingKind.DUPLICATE_ALIAS,
    )


def populated() -> DecisionAuthoritySnapshotV1:
    d0 = envelope(0, event_sequence=10, ticket_number=1)
    d1 = envelope(1, event_sequence=30, ticket_number=2, commitment=True)
    return DecisionAuthoritySnapshotV1(
        1,
        (d0, d1),
        (
            initial(d0),
            alias(d0, event_sequence=20, ticket_number=3),
            initial(d1),
            alias(d1, event_sequence=40, ticket_number=4),
        ),
    )


def test_empty_and_max_two_decision_four_ticket_root_roundtrip() -> None:
    for root in (DecisionAuthoritySnapshotV1.empty(), populated()):
        data = root.canonical_value()
        raw = root.canonical_bytes()
        assert DecisionAuthoritySnapshotV1.from_value(data) == root
        assert DecisionAuthoritySnapshotV1.from_json(raw) == root
        assert DecisionAuthoritySnapshotV1.from_json(raw).canonical_bytes() == raw
        assert len(raw) <= codec.MAX_ROOT_BYTES
    full = populated()
    assert len(full.decisions) == 2
    assert len(full.ticket_bindings) == 4
    assert full.ticket_bindings[1].decision_id == full.decisions[0].decision_id
    assert full.ticket_bindings[3].decision_id == full.decisions[1].decision_id
    for record in full.decisions:
        assert len(record.decision.canonical_bytes()) <= codec.MAX_DECISION_BYTES
        assert len(record.canonical_bytes()) <= codec.MAX_ENVELOPE_BYTES
        assert DecisionEnvelopeV1.from_json(record.canonical_bytes()) == record
        assert decision_id_for_intent(record.intent) == record.decision_id


def test_pure_shapes_never_authenticate_issuer_or_issue_a_ticket() -> None:
    root = populated()
    assert not hasattr(root, "authorize")
    assert not hasattr(root, "publish")
    assert not hasattr(root, "commit")
    assert not hasattr(root, "get_review_status")
    assert not hasattr(codec, "issue_review_ticket")
    assert codec.DecisionEnvelopeV1.__module__ == "suzka.r16.decision_codec"
    assert root.decisions[0].decision.decision_id != h("U3 preview id")


@pytest.mark.parametrize(
    "bad",
    ("short", "upper", "nonhex", "long", "empty"),
)
def test_ticket_shape_rejects_untrusted_noncanonical_hex(bad: str) -> None:
    text = {
        "short": "a" * 31,
        "upper": "A" * 32,
        "nonhex": "g" * 32,
        "long": "a" * 64,
        "empty": "",
    }[bad]
    with pytest.raises((TypeError, ValueError)):
        DecisionReviewTicketV1(1, text)
    with pytest.raises((TypeError, ValueError)):
        DecisionReviewTicketV1(1, 2)  # type: ignore[arg-type]


def test_intent_key_checks_commitment_all_or_none_and_distinct_ids() -> None:
    base = intent(0)
    assert base.content_digest != intent(0, commitment=True).content_digest
    assert decision_id_for_intent(base) != decision_id_for_intent(
        intent(0, commitment=True)
    )
    with pytest.raises(ValueError):
        replace(base, commitment_id=h("C"))
    with pytest.raises(ValueError):
        replace(base, commitment_digest=h("C"))
    with pytest.raises(ValueError):
        replace(base, goal_revision=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        replace(base, goal_digest="not-sha")
    with pytest.raises(ValueError):
        replace(base, ontology_version=2)
    assert ReviewIntentKeyV1.from_json(base.canonical_bytes()) == base


def test_publisher_id_and_candidates_must_match_exact_intent() -> None:
    d = envelope(0, event_sequence=10, ticket_number=1)
    with pytest.raises(ValueError):
        replace(d, decision_id=h("caller-selected-id"))
    with pytest.raises(ValueError):
        replace(d, decision=replace(d.decision, decision_id="other-valid-id"))
    with pytest.raises(ValueError):
        replace(d, intent=intent(1))
    other = intent(1)
    with pytest.raises(ValueError):
        malformed = replace(
            d.decision,
            candidates=(
                PlanCandidate(
                    1,
                    "a",
                    CandidateKind.PLAN,
                    GoalEvidenceRef(
                        1, other.goal_id, other.goal_revision, other.goal_digest
                    ),
                    d.decision.candidates[0].value,
                    d.decision.candidates[0].plan,
                ),
                *d.decision.candidates[1:],
            ),
        )
        replace(d, decision=malformed)
    with pytest.raises(ValueError):
        replace(d, policy_digest=h("other-policy"))
    with pytest.raises(ValueError):
        replace(d, ontology_digest=h("other-ontology"))


def test_event_timestamp_and_sequence_are_exactly_bounded() -> None:
    d = envelope(0, event_sequence=10, ticket_number=1)
    for stamp in (
        "2026-11-07T09:00:00+00:00",
        "2026-11-07T09:00:00.000000Z",
        "2026-11-07T10:00:00.000000+01:00",
        "2026-11-07T09:00:00.000000",
        "untrusted",
    ):
        with pytest.raises((ValueError, TypeError)):
            replace(d, issuer_recorded_at=stamp)
    for seq in (True, 0, -1, 1.2):
        with pytest.raises((ValueError, TypeError)):
            replace(d, issuer_event_sequence=seq)


def test_initial_requires_exact_envelope_ticket_and_full_event_fence() -> None:
    d = envelope(0, event_sequence=10, ticket_number=1)
    good = initial(d)
    DecisionAuthoritySnapshotV1(1, (d,), (good,))
    for bad in (
        replace(good, binding_event_id="another-event"),
        replace(good, event_sequence=11),
        replace(good, ticket=ticket(9)),
        replace(good, kind=TicketBindingKind.DUPLICATE_ALIAS),
    ):
        with pytest.raises(ValueError):
            DecisionAuthoritySnapshotV1(1, (d,), (bad,))


def test_alias_must_postdate_issuer_and_use_exact_intent_and_target() -> None:
    d = envelope(0, event_sequence=10, ticket_number=1)
    good = alias(d, event_sequence=20, ticket_number=2)
    DecisionAuthoritySnapshotV1(1, (d,), (initial(d), good))
    for changes in (
        {"event_sequence": 9},
        {"event_sequence": 10},
        {"binding_event_id": d.issuer_event_id},
        {
            "intent_key": intent(1),
            "decision_id": decision_id_for_intent(intent(1)),
        },
        {"decision_id": h("other-decision")},
    ):
        with pytest.raises(ValueError):
            wrong = replace(good, **changes)
            DecisionAuthoritySnapshotV1(1, (d,), (initial(d), wrong))


def test_binding_order_ticket_event_and_issuer_uniqueness_fail_closed() -> None:
    d0 = envelope(0, event_sequence=10, ticket_number=1)
    d1 = envelope(1, event_sequence=30, ticket_number=2)
    initial0, initial1 = initial(d0), initial(d1)
    a = alias(d0, event_sequence=20, ticket_number=3)
    wrong = (
        (initial0, initial1, a),
        (initial0, replace(a, binding_event_id=initial0.binding_event_id), initial1),
        (initial0, replace(a, ticket=initial0.ticket), initial1),
        (initial0, replace(a, event_sequence=30), initial1),
    )
    for bindings in wrong:
        with pytest.raises(ValueError):
            DecisionAuthoritySnapshotV1(1, (d0, d1), bindings)
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1(1, (d0, d0), (initial0,))
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1(
            1,
            (d0, replace(d1, issuer_event_id=d0.issuer_event_id)),
            (initial0, initial1),
        )


def test_missing_initial_absent_target_and_duplicate_intent_are_rejected() -> None:
    d0 = envelope(0, event_sequence=10, ticket_number=1)
    d1 = envelope(1, event_sequence=30, ticket_number=2)
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1(1, (d0,), ())
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1(1, (), (initial(d0),))
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1(1, (d0, d1), (initial(d0),))
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1(
            1, (d0, d1), (initial(d0), initial(d1), initial(d1))
        )


def test_at_most_two_decisions_and_four_ticket_bindings() -> None:
    d0, d1 = populated().decisions
    d2 = envelope(2, event_sequence=50, ticket_number=5)
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1(
            1,
            (d0, d1, d2),
            (initial(d0), initial(d1), initial(d2)),
        )
    full = populated()
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1(
            1,
            full.decisions,
            (*full.ticket_bindings, alias(d1, event_sequence=50, ticket_number=5)),
        )
    # A free Decision slot does not imply a free ticket slot.
    d = envelope(0, event_sequence=10, ticket_number=1)
    one_decision_full_tickets = DecisionAuthoritySnapshotV1(
        1,
        (d,),
        (initial(d),)
        + tuple(alias(d, event_sequence=i, ticket_number=i) for i in (20, 30, 40)),
    )
    assert len(one_decision_full_tickets.decisions) == 1
    assert len(one_decision_full_tickets.ticket_bindings) == 4


def test_append_only_prefix_rejects_mutation_delete_and_reorder() -> None:
    empty = DecisionAuthoritySnapshotV1.empty()
    d = envelope(0, event_sequence=10, ticket_number=1)
    initial_root = DecisionAuthoritySnapshotV1(1, (d,), (initial(d),))
    alias_root = DecisionAuthoritySnapshotV1(
        1, (d,), (initial(d), alias(d, event_sequence=20, ticket_number=2))
    )
    validate_append_only(empty, initial_root)
    validate_append_only(initial_root, alias_root)
    validate_append_only(alias_root, alias_root)
    with pytest.raises(ValueError):
        validate_append_only(initial_root, empty)
    with pytest.raises(ValueError):
        validate_append_only(alias_root, initial_root)
    modified = DecisionAuthoritySnapshotV1(
        1,
        (replace(d, issuer_event_sequence=11),),
        (replace(initial(d), event_sequence=11),),
    )
    with pytest.raises(ValueError):
        validate_append_only(initial_root, modified)


def test_codec_canonical_rejects_duplicate_keys_unknown_fields_and_tamper() -> None:
    root = populated()
    canonical = root.canonical_value()
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1.from_json(
            dumps(canonical, ensure_ascii=True).encode("utf-8")
        )
    raw = root.canonical_bytes()
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1.from_json(
            raw.replace(
                b'"schema_version":1', b'"schema_version":1,"schema_version":1', 1
            )
        )
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1.from_value(
            {**canonical, "unexpected_user_text": "do something else"}
        )
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1.from_value(
            {**canonical, "content_digest": h("tamper")}
        )
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1.from_value({**canonical, "schema_version": True})
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1.from_json(raw + b" ")
    with pytest.raises(ValueError):
        DecisionAuthoritySnapshotV1.from_json(b"[" * 262145)


def test_nested_and_whole_emitted_caps_apply_at_constructor_and_decode(
    monkeypatch,
) -> None:
    d = envelope(0, event_sequence=10, ticket_number=1)
    root = DecisionAuthoritySnapshotV1(1, (d,), (initial(d),))
    assert len(d.decision.canonical_bytes()) <= codec.MAX_DECISION_BYTES
    assert len(d.canonical_bytes()) <= codec.MAX_ENVELOPE_BYTES
    assert len(root.canonical_bytes()) <= codec.MAX_ROOT_BYTES
    with monkeypatch.context() as patch:
        patch.setattr(
            DecisionRecord,
            "canonical_bytes",
            lambda self: b"x" * (codec.MAX_DECISION_BYTES + 1),
        )
        with pytest.raises(ValueError):
            replace(d)
    with monkeypatch.context() as patch:
        patch.setattr(DecisionEnvelopeV1, "_maximum", len(d.canonical_bytes()) - 1)
        with pytest.raises(ValueError):
            replace(d)
        with pytest.raises(ValueError):
            DecisionEnvelopeV1.from_value(d.canonical_value())
    with monkeypatch.context() as patch:
        patch.setattr(
            DecisionAuthoritySnapshotV1, "_maximum", len(root.canonical_bytes()) - 1
        )
        with pytest.raises(ValueError):
            replace(root)
        with pytest.raises(ValueError):
            DecisionAuthoritySnapshotV1.from_value(root.canonical_value())


def test_conditional_v11_projection_protects_full_future_reserve_without_wiring() -> (
    None
):
    before, projected, headroom = project_v11_candidate_max_bytes()
    assert before == 133_729_894
    assert projected == 133_992_056
    assert headroom == 225_672
    assert projected - before == 262_162
    # Pure preflight cannot install the planned future version.
    from suzka.runtime.agent_state import AGENT_STATE_V10_SCHEMA_VERSION

    assert AGENT_STATE_V10_SCHEMA_VERSION == 10
    assert DecisionAuthoritySnapshotV1.empty().schema_version == 1


def test_fixed_ontology_digest_must_match_exact_embedded_plan_steps() -> None:
    """A valid generic U1 DAG cannot impersonate our claimed closed ontology."""
    d = envelope(0, event_sequence=10, ticket_number=1)
    first, second, noop = d.decision.candidates
    assert first.plan is not None
    altered = replace(
        first.plan,
        steps=(
            PlanStep(1, "verify_goal_source", StepKind.CHECK, ()),
            PlanStep(
                1,
                "assess_review_readiness",
                StepKind.COMPARE,
                ("verify_goal_source",),
            ),
        ),
    )
    replacement = replace(first, plan=altered)
    valid_u1 = replace(
        d.decision,
        candidates=(replacement, second, noop),
        selected=CandidateSelection(
            1, replacement.candidate_id, replacement.content_digest
        ),
    )
    # U1 only validates generic DAG shape; U4-A0 must reject semantic mismatch.
    assert isinstance(valid_u1, DecisionRecord)
    with pytest.raises(ValueError, match="ontology"):
        replace(d, decision=valid_u1)


def test_fixed_policy_requires_goal_only_a_or_accepted_commitment_b() -> None:
    for committed in (False, True):
        d = envelope(5, event_sequence=50, ticket_number=7, commitment=committed)
        assert d.decision.selected.candidate_id == ("b" if committed else "a")
        wrong = d.decision.candidates[0 if committed else 1]
        invalid = replace(
            d.decision,
            selected=CandidateSelection(1, wrong.candidate_id, wrong.content_digest),
        )
        # Still a correct U1 Decision shape, but wrong *asserted* V1 policy.
        assert isinstance(invalid, DecisionRecord)
        with pytest.raises(ValueError, match="policy"):
            replace(d, decision=invalid)
    no_op = d.decision.candidates[2]
    valid_u1_no_op = replace(
        d.decision,
        selected=CandidateSelection(
            1,
            no_op.candidate_id,
            no_op.content_digest,
        ),
        reason=ReasonCode.NO_OP_PREFERRED,
    )
    with pytest.raises(ValueError, match="policy"):
        replace(d, decision=valid_u1_no_op)
    with pytest.raises(ValueError, match="honesty"):
        replace(intent(0), value_id="care")
