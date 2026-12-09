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


def test_value_belief_attention_appraisal_extractors_use_duck_typing() -> None:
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
    stats = report.DomainStats()
    report.diff_features(report.EXTRACTORS["value"](before), report.EXTRACTORS["value"](after), stats)
    assert abs(stats.metrics["strength"].maximum - 0.01) < 1e-12 and stats.metrics["revision"].maximum == 1
    att = report.DomainStats()
    report.diff_features(report.EXTRACTORS["attention"](before), report.EXTRACTORS["attention"](after), att)
    assert abs(att.metrics["habituation"].maximum - 0.05) < 1e-12
    app = report.DomainStats()
    report.diff_features(report.EXTRACTORS["appraisal"](before), report.EXTRACTORS["appraisal"](after), app)
    assert app.metrics["count"].maximum == 1
    # A snapshot without the section is "absent", never an error or zero.
    assert report.EXTRACTORS["belief"](before) is None
    assert report.EXTRACTORS["conversation_trace"](before) is None
