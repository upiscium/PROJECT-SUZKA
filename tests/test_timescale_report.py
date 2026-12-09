"""#487: the read-only timescale report, on synthetic WAL fixtures only."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from suzka.runtime.agent_state import (
    AgentStateSnapshotV2,
    EmotionStateSnapshot,
    WorkingMemoryItemSnapshot,
    WorkingMemorySnapshot,
)
from suzka.working_memory_contracts import WorkingMemorySourceKind, working_memory_item_id
from suzka.runtime.state_wal import RecoveryReason, StateWAL
from suzka.runtime import timescale_report as report


def snapshot(sequence: int, valence: float, arousal: float, activation: float | None) -> AgentStateSnapshotV2:
    items = ()
    if activation is not None:
        items = (
            WorkingMemoryItemSnapshot(
                item_id=working_memory_item_id(WorkingMemorySourceKind.EPISODIC, "ep1"),
                source_kind="episodic",
                source_id="ep1",
                activation=activation,
                salience=0.5,
                retention_reason="recent",
                created_revision=1,
                last_activated_revision=sequence,
            ),
        )
    return AgentStateSnapshotV2(
        saved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        last_processed_event_sequence=sequence,
        emotion_state=EmotionStateSnapshot(valence=valence, arousal=arousal, optimal_loss=1.0),
        working_memory=WorkingMemorySnapshot(revision=sequence, items=items),
    )


def build_wal(root: Path) -> Path:
    wal_dir = root / "private" / "state_wal"
    wal = StateWAL(wal_dir)
    first = snapshot(1, 0.0, 0.0, None)
    wal.begin_generation(first, 1, reason=RecoveryReason.BOOTSTRAP)
    states = [
        ("chat", snapshot(2, 0.2, 0.4, 1.0)),
        ("chat", snapshot(3, 0.3, 0.4, 0.85)),
        ("emotion_tick", snapshot(4, 0.25, 0.3, 0.85)),
    ]
    prior = first
    for sequence, (event_type, candidate) in enumerate(states, start=2):
        wal.append_transition(
            event_id=uuid4(),
            event_type=event_type,
            event_source="test",
            processing_sequence=sequence,
            prior_snapshot=prior,
            candidate_snapshot=candidate,
        )
        prior = candidate
    return wal_dir


def test_report_measures_emotion_and_working_memory(tmp_path: Path) -> None:
    wal_dir = build_wal(tmp_path)
    before = {path: path.read_bytes() for path in wal_dir.rglob("*") if path.is_file()}
    window = report.read_window(wal_dir)
    assert window.generations == 1 and len(window.steps) == 3 and window.skipped_lines == 0
    result = report.to_jsonable(window, report.measure(window.steps))
    chat = result["groups"]["chat"]
    assert chat["events"] == 2
    # The first step of the window has no previous transition: no elapsed time
    # is invented from the baseline; it is counted instead.
    assert result["window"]["unmeasured_elapsed"] == 1
    emotion = chat["domains"]["emotion"]
    assert emotion["pairs"] == 2 and emotion["changed_pairs"] == 2
    assert abs(emotion["metrics"]["valence"]["max_abs_delta"] - 0.2) < 1e-9
    memory = chat["domains"]["working_memory"]
    assert memory["added"] == 1  # the first chat admitted one item
    assert abs(memory["metrics"]["activation"]["max_abs_delta"] - 0.15) < 1e-9
    tick = result["groups"]["emotion_tick"]["domains"]["emotion"]
    assert abs(tick["metrics"]["arousal"]["mean_abs_delta"] - 0.1) < 1e-9
    # Schema V2 has no Value / Belief / Attention state: reported as absent, not as zero change.
    assert chat["domains"]["value"]["pairs"] == 0
    assert "not in these snapshots" in report.render_text(result)
    # Read-only: no file was created, changed or removed.
    assert {path: path.read_bytes() for path in wal_dir.rglob("*") if path.is_file()} == before


def test_first_step_of_a_continuing_generation_is_measured_from_the_previous_transition(tmp_path: Path) -> None:
    wal_dir = build_wal(tmp_path)
    wal = StateWAL(wal_dir)
    last = snapshot(4, 0.25, 0.3, 0.85)
    wal.begin_generation(last, 4, reason=RecoveryReason.ROLLOVER)
    wal.append_transition(
        event_id=uuid4(),
        event_type="chat",
        event_source="test",
        processing_sequence=5,
        prior_snapshot=last,
        candidate_snapshot=snapshot(5, 0.3, 0.3, 0.7),
    )
    window = report.read_window(wal_dir)
    assert window.generations == 2 and window.discontinuities == 0 and len(window.steps) == 4
    # Only the very first step of the window is unmeasured; the first step of
    # the second generation is measured from the previous generation's last
    # transition, not from the new baseline's created_at.
    assert [step.elapsed_seconds is None for step in window.steps] == [True, False, False, False]


def test_output_carries_no_ids_or_text(tmp_path: Path) -> None:
    window = report.read_window(build_wal(tmp_path))
    text = json.dumps(report.to_jsonable(window, report.measure(window.steps)))
    assert "ep1" not in text and working_memory_item_id(WorkingMemorySourceKind.EPISODIC, "ep1") not in text


def test_cli_state_dir_and_missing_dir(tmp_path: Path, capsys) -> None:
    build_wal(tmp_path)
    assert report.main(["--state-dir", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["window"]["steps"] == 3
    assert report.main(["--state-dir", str(tmp_path / "nowhere")]) == 2


def test_damaged_line_is_counted_not_shown(tmp_path: Path) -> None:
    wal_dir = build_wal(tmp_path)
    generation = next((wal_dir / "generations").glob("*.jsonl"))
    generation.write_bytes(generation.read_bytes() + b"not json\n")
    window = report.read_window(wal_dir)
    assert window.skipped_lines == 1 and len(window.steps) == 3


def test_diff_features_counts_changes_and_entities() -> None:
    stats = report.DomainStats()
    report.diff_features({"x": {"m": 1.0}, "gone": {"m": 0.0}}, {"x": {"m": 1.5}, "new": {"m": 0.0}}, stats)
    assert (stats.pairs, stats.changed_pairs, stats.added, stats.removed) == (1, 1, 1, 1)
    assert stats.metrics["m"].maximum == 0.5
    still = report.DomainStats()
    report.diff_features({"x": {"m": 1.0}}, {"x": {"m": 1.0}}, still)
    assert still.changed_pairs == 0 and still.metrics["m"].nonzero == 0


def test_attention_and_appraisal_duck_typed_extractors() -> None:
    # Duck-typed on purpose for the attention/appraisal DIFF arithmetic only;
    # the field names themselves are pinned against real classes below.
    def value(strength: float, revision: int) -> SimpleNamespace:
        return SimpleNamespace(
            value_state=SimpleNamespace(
                values=[SimpleNamespace(value_id="v", strength=strength, confidence=0.8, revision=revision, frozen=False)]
            ),
            appraisal_state=SimpleNamespace(calibration_entries=[SimpleNamespace(model_key="k", count=revision, mean=1.0)]),
            attention_state=SimpleNamespace(
                revision=revision,
                focused_ids=("a",),
                candidates=[
                    SimpleNamespace(
                        target=SimpleNamespace(candidate_id="c"),
                        habituation=50_000 * revision,
                        inhibition=0,
                        focused_event_count=revision,
                        unattended_event_count=0,
                    )
                ],
            ),
        )

    before, after = value(0.8, 1), value(0.81, 2)
    att = report.DomainStats()
    report.diff_features(report.EXTRACTORS["attention"](before), report.EXTRACTORS["attention"](after), att)
    assert abs(att.metrics["habituation"].maximum - 0.05) < 1e-12
    app = report.DomainStats()
    report.diff_features(report.EXTRACTORS["appraisal"](before), report.EXTRACTORS["appraisal"](after), app)
    assert app.metrics["count"].maximum == 1
    # A snapshot without the section is "absent", never an error or zero.
    assert report.EXTRACTORS["belief"](before) is None
    assert report.EXTRACTORS["conversation_trace"](before) is None


# --- Extractors against the real snapshot classes -------------------------
# A full AgentStateSnapshotV11 needs a whole AgentStateStore capture, which is
# impractical here, so each section is built from the REAL class (the same
# builders the AgentState codec uses) and carried by a plain namespace.  The
# extractor only reads attributes, so a field rename in any section class makes
# these tests fail instead of only raising the ``errors`` counter.


def _measure_errors(before: object, after: object, domain: str) -> report.DomainStats:
    groups = report.measure([report.Step("chat", 1.0, before, after)])
    stats = groups["chat"]["domains"][domain]
    assert stats.errors == 0, f"{domain} extractor raised on a real snapshot"
    return stats


def _value_sections():
    from test_agent_state import NOW, value_seed
    from suzka.identity.value_system import (
        IdentityOrigin,
        OriginActor,
        OriginInputKind,
        ValueAdmissionStatus,
        ValueMutationEvidence,
        ValueMutationReason,
        ValueSelfAdmission,
        ValueSystem,
    )
    from suzka.runtime.agent_state import _value_state_snapshot_v7

    seed = value_seed()
    system = ValueSystem.from_seed_declarations((seed,))
    before = _value_state_snapshot_v7(system)
    origin = IdentityOrigin(
        OriginActor.SELF,
        OriginInputKind.INTERNAL_STATE,
        ValueAdmissionStatus.SELF_ENDORSED,
        event_id="e0",
        event_sequence=0,
    )
    system.apply_update(
        ValueSelfAdmission(
            target_value_id=seed.value_id,
            subject_origin=origin,
            evidence_refs=("value-evidence-0",),
            requested_delta=-1.0,
            confidence=1.0,
            reason=ValueMutationReason.ADMITTED_UPDATE,
        ),
        ValueMutationEvidence(event_id="e0", event_sequence=0, recorded_at=NOW),
    )
    return before, _value_state_snapshot_v7(system)


def test_value_extractor_on_real_value_snapshots() -> None:
    before, after = _value_sections()
    stats = _measure_errors(
        SimpleNamespace(value_state=before), SimpleNamespace(value_state=after), "value"
    )
    assert stats.pairs == 1 and stats.changed_pairs == 1
    assert set(stats.metrics) == {"strength", "confidence", "revision", "frozen"}
    assert stats.metrics["strength"].maximum > 0.0
    assert stats.metrics["revision"].maximum == 1.0


def test_belief_extractor_on_real_belief_snapshots() -> None:
    from test_agent_state import belief_system_with_compacted_history, belief_system_with_proposal
    from suzka.runtime.agent_state import _belief_state_snapshot

    before = _belief_state_snapshot(belief_system_with_proposal().snapshot())
    after = _belief_state_snapshot(belief_system_with_compacted_history().snapshot())
    features = report.EXTRACTORS["belief"](SimpleNamespace(belief_state=after))
    assert features is not None and len(features) == 1
    (metrics,) = features.values()
    assert set(metrics) == {"confidence", "revision", "lifecycle"}
    assert metrics["lifecycle"] == 1.0  # adopted, not the -1.0 "unknown lifecycle" fallback
    stats = _measure_errors(
        SimpleNamespace(belief_state=before), SimpleNamespace(belief_state=after), "belief"
    )
    assert stats.pairs == 1 and stats.changed_pairs == 1
    assert stats.metrics["revision"].maximum > 0.0


def test_r13_extractors_on_real_snapshots() -> None:
    from test_r13_codec import _commitment_snapshot, _goal_snapshot, _motivation_snapshot
    from suzka.runtime.r13_codec import R13_CODEC_SCHEMA_VERSION, R13GraphSnapshot, R13StateSnapshot

    empty = R13StateSnapshot.empty()
    full = R13StateSnapshot(
        schema_version=R13_CODEC_SCHEMA_VERSION,
        motivation=R13GraphSnapshot.capture(_motivation_snapshot()),
        goal=R13GraphSnapshot.capture(_goal_snapshot()),
        commitment=R13GraphSnapshot.capture(_commitment_snapshot()),
    )
    before, after = SimpleNamespace(r13_state=empty), SimpleNamespace(r13_state=full)
    for domain, metrics in (
        ("motivation", {"strength", "persistence", "satiation", "uncertainty", "revision"}),
        ("goal", {"revision", "lifecycle"}),
        ("commitment", {"revision", "lifecycle"}),
    ):
        features = report.EXTRACTORS[domain](after)
        assert features, domain
        assert all(set(entity) == metrics for entity in features.values()), domain
        stats = _measure_errors(before, after, domain)
        assert stats.pairs == 1 and stats.added == len(features) and stats.removed == 0


def test_attention_extractor_on_real_continuity() -> None:
    from datetime import timedelta

    from r14_attention_fixtures import coherent_r13_systems
    from suzka.attention.adapters import project_goal
    from suzka.attention.contracts import AttentionEvent
    from suzka.attention.system import AttentionSystem

    _, goals, _ = coherent_r13_systems(1)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    system = AttentionSystem()
    snapshots = []
    for sequence in (20, 21):
        event = AttentionEvent(f"attention:test:{sequence}", sequence, base + timedelta(seconds=sequence))
        system.refresh((project_goal(goals.snapshot().records[0], event=event),), event)
        snapshots.append(system.snapshot())
    before, after = (SimpleNamespace(attention_state=s) for s in snapshots)
    features = report.EXTRACTORS["attention"](after)
    assert features is not None and len(features) == 2  # "_" plus one candidate
    candidate = next(metrics for key, metrics in features.items() if key != "_")
    assert set(candidate) == {"habituation", "inhibition", "focused_event_count", "unattended_event_count"}
    assert set(features["_"]) == {"revision", "focused"}
    stats = _measure_errors(before, after, "attention")
    assert stats.metrics["revision"].maximum == 1.0
    assert stats.metrics["habituation"].observations == 1


def test_appraisal_extractor_on_real_calibration_entries() -> None:
    from suzka.runtime.agent_state import AppraisalStateSnapshot, CalibrationEntrySnapshot

    key = "model." + "0" * 64

    def appraisal(count: int, mean: float) -> SimpleNamespace:
        entry = CalibrationEntrySnapshot(model_key=key, count=count, mean=mean, m2=0.0)
        return SimpleNamespace(
            appraisal_state=AppraisalStateSnapshot(calibration_entries=(entry,), last_emotion_update_at=None)
        )

    stats = _measure_errors(appraisal(1, 1.0), appraisal(2, 1.5), "appraisal")
    assert stats.metrics["count"].maximum == 1.0
    assert abs(stats.metrics["mean"].maximum - 0.5) < 1e-12


def test_conversation_trace_extractor_on_real_trace_state() -> None:
    from datetime import timedelta

    from suzka.runtime.conversation_trace import (
        ContextTrace,
        ConversationTraceState,
        TraceItem,
        TraceTurnKind,
    )

    at = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def trace(revision: int, stability: float, recalls: int) -> SimpleNamespace:
        item = TraceItem(
            episode_id="ep-1",
            turn_kind=TraceTurnKind.CHAT,
            requested_at=at,
            event_sequence=1,
            surprise=0.5,
            surprise_measured=True,
            stability_hours=stability,
            last_reinforced_at=at + timedelta(minutes=1),
            last_reinforced_event_sequence=2,
            recall_count=recalls,
        )
        state = ConversationTraceState(revision=revision, contexts=(ContextTrace("conversation.default", (item,)),))
        # The WAL stores the canonical JSON value, not the dataclass.
        return SimpleNamespace(conversation_trace=state.canonical_value())

    stats = _measure_errors(trace(1, 1.0, 0), trace(2, 3.0, 1), "conversation_trace")
    assert set(stats.metrics) == {"revision", "stability_hours", "recall_count", "double_recall_count"}
    assert stats.metrics["stability_hours"].maximum == 2.0
    assert stats.metrics["recall_count"].maximum == 1.0
