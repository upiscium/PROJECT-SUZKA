"""#487: read-only report of how much each Domain changed per event.

    python -m suzka.runtime.timescale_report --state-dir COPY_OF/.suzka [--json]
    python -m suzka.runtime.timescale_report --wal-dir COPY_OF/.suzka/private/state_wal

Run it on a COPY of the state directory, never on the live one.  It only reads
the retained StateWAL generations (``generations/*.jsonl``): every transition
carries the full AgentState snapshot after one event, so two consecutive
snapshots give the change that one event made.  Nothing is written, no file is
chmod-ed, no hash chain is verified (it is a measurement of a copy, not a
recovery), and no model, store or network is touched.

Output is counts and magnitudes only (no ids, no text).  Domains whose state
is not in the AgentState snapshot (Episodic / Semantic / Experience stores,
the Journal, adapters) are NOT measured here; see ``docs/timescales.md``.
Only the retained generations are visible: the WAL rolls over every 32
transitions (or at 8 MiB, whichever comes first) and keeps at most three
generations, so this is a short window.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys
from typing import Any

from suzka.runtime.state_wal import BaselineRecord, TransitionRecord

WAL_RELATIVE_PATH = Path("private") / "state_wal"

# entity key -> metric name -> value.  Scalar-only domains use one entity "_".
Features = dict[str, dict[str, float]]


def _get(obj: object, *names: str) -> Any:
    for name in names:
        obj = getattr(obj, name, None)
        if obj is None:
            return None
    return obj


def _emotion(snapshot: object) -> Features | None:
    state = _get(snapshot, "emotion_state")
    if state is None:
        return None
    return {"_": {"valence": state.valence, "arousal": state.arousal, "optimal_loss": state.optimal_loss}}


def _working_memory(snapshot: object) -> Features | None:
    memory = _get(snapshot, "working_memory")
    if memory is None:
        return None
    features: Features = {"_": {"revision": float(memory.revision)}}
    for item in memory.items:
        features[item.item_id] = {"activation": item.activation, "salience": item.salience}
    return features


def _value(snapshot: object) -> Features | None:
    state = _get(snapshot, "value_state")
    if state is None:
        return None
    return {
        item.value_id: {
            "strength": item.strength,
            "confidence": item.confidence,
            "revision": float(item.revision),
            "frozen": float(item.frozen),
        }
        for item in state.values
    }


_BELIEF_LIFECYCLE = {"proposed": 0.0, "adopted": 1.0, "superseded": 2.0, "retracted": 3.0, "expired": 4.0}


def _belief(snapshot: object) -> Features | None:
    state = _get(snapshot, "belief_state")
    if state is None:
        return None
    return {
        item.belief_id: {
            "confidence": item.confidence,
            "revision": float(item.revision),
            "lifecycle": _BELIEF_LIFECYCLE.get(item.lifecycle, -1.0),
        }
        for item in state.records
    }


def _r13(snapshot: object, domain: str) -> Any:
    state = _get(snapshot, "r13_state")
    if state is None:
        return None
    return getattr(state, domain).restore()


def _motivation(snapshot: object) -> Features | None:
    restored = _r13(snapshot, "motivation")
    if restored is None:
        return None
    return {
        item.motivation_id: {
            "strength": item.strength,
            "persistence": item.persistence,
            "satiation": item.satiation,
            "uncertainty": item.uncertainty,
            "revision": float(item.revision),
        }
        for item in restored.records
    }


def _goal_or_commitment(domain: str) -> Callable[[object], Features | None]:
    def extract(snapshot: object) -> Features | None:
        restored = _r13(snapshot, domain)
        if restored is None:
            return None
        features: Features = {}
        for item in restored.records:
            identity = getattr(item, "goal_id", None) or getattr(item, "commitment_id", None) or str(len(features))
            features[identity] = {
                "revision": float(item.revision),
                "lifecycle": float(list(type(item.lifecycle).__members__.values()).index(item.lifecycle)),
            }
        return features

    return extract


def _attention(snapshot: object) -> Features | None:
    state = _get(snapshot, "attention_state")
    if state is None:
        return None
    scale = 1_000_000.0
    features: Features = {"_": {"revision": float(state.revision), "focused": float(len(state.focused_ids))}}
    for item in state.candidates:
        features[item.target.candidate_id] = {
            "habituation": item.habituation / scale,
            "inhibition": item.inhibition / scale,
            "focused_event_count": float(item.focused_event_count),
            "unattended_event_count": float(item.unattended_event_count),
        }
    return features


def _appraisal(snapshot: object) -> Features | None:
    state = _get(snapshot, "appraisal_state")
    if state is None:
        return None
    return {
        entry.model_key: {"count": float(entry.count), "mean": entry.mean}
        for entry in state.calibration_entries
    }


def _conversation_trace(snapshot: object) -> Features | None:
    raw = _get(snapshot, "conversation_trace")
    if raw is None:
        return None
    from suzka.runtime.conversation_trace import ConversationTraceState

    state = ConversationTraceState.from_value(raw)
    features: Features = {"_": {"revision": float(state.revision)}}
    for context in state.contexts:
        for item in context.items:
            features[item.episode_id] = {
                "stability_hours": item.stability_hours,
                "recall_count": float(item.recall_count),
                "double_recall_count": float(item.double_recall_count),
            }
    return features


def _r15(field_name: str) -> Callable[[object], Features | None]:
    def extract(snapshot: object) -> Features | None:
        raw = _get(snapshot, field_name)
        if not isinstance(raw, dict):
            return None
        metrics: dict[str, float] = {}
        revision = raw.get("revision")
        if isinstance(revision, int):
            metrics["revision"] = float(revision)
        for key, value in raw.items():
            if isinstance(value, list) and key != "revision_history":
                metrics[f"n_{key}"] = float(len(value))
        return {"_": metrics}

    return extract


EXTRACTORS: dict[str, Callable[[object], Features | None]] = {
    "emotion": _emotion,
    "working_memory": _working_memory,
    "conversation_trace": _conversation_trace,
    "appraisal": _appraisal,
    "attention": _attention,
    "motivation": _motivation,
    "goal": _goal_or_commitment("goal"),
    "commitment": _goal_or_commitment("commitment"),
    "value": _value,
    "belief": _belief,
    "relationship": _r15("relationship_state"),
    "narrative_self": _r15("narrative_self_state"),
    "self_model": _r15("self_model_state"),
}


@dataclass
class MetricStats:
    observations: int = 0
    nonzero: int = 0
    total: float = 0.0
    maximum: float = 0.0

    def add(self, delta: float) -> None:
        self.observations += 1
        if delta != 0.0:
            self.nonzero += 1
        self.total += delta
        self.maximum = max(self.maximum, delta)


@dataclass
class DomainStats:
    pairs: int = 0
    changed_pairs: int = 0
    added: int = 0
    removed: int = 0
    errors: int = 0
    metrics: dict[str, MetricStats] = field(default_factory=lambda: defaultdict(MetricStats))


def diff_features(before: Features, after: Features, stats: DomainStats) -> None:
    """Accumulate the absolute change between two feature maps into ``stats``."""

    stats.pairs += 1
    added = len(after.keys() - before.keys())
    removed = len(before.keys() - after.keys())
    stats.added += added
    stats.removed += removed
    changed = bool(added or removed)
    for entity in before.keys() & after.keys():
        for metric, old in before[entity].items():
            if metric not in after[entity]:
                continue
            delta = abs(after[entity][metric] - old)
            stats.metrics[metric].add(delta)
            changed = changed or delta != 0.0
    if changed:
        stats.changed_pairs += 1


@dataclass(frozen=True)
class Step:
    event_type: str
    # None when the time since the previous event is unknown (see read_window).
    elapsed_seconds: float | None
    before: object
    after: object


@dataclass
class Window:
    generations: int = 0
    records: int = 0
    skipped_lines: int = 0
    discontinuities: int = 0
    unmeasured_elapsed: int = 0
    schema_versions: set[int] = field(default_factory=set)
    steps: list[Step] = field(default_factory=list)


def _parse_generation(path: Path, window: Window) -> list[BaselineRecord | TransitionRecord]:
    records: list[BaselineRecord | TransitionRecord] = []
    for line in path.read_bytes().splitlines():
        if not line.strip():
            continue
        try:
            kind = json.loads(line).get("record_type")
            if kind == "baseline":
                records.append(BaselineRecord.model_validate_json(line))
            elif kind == "transition":
                records.append(TransitionRecord.model_validate_json(line))
            else:
                window.skipped_lines += 1
        except Exception:  # a damaged line is counted, never shown (no content)
            window.skipped_lines += 1
    return records


def read_window(wal_dir: Path) -> Window:
    """Read every retained generation, oldest first, into consecutive steps.

    A step's elapsed time is measured from the previous transition, including
    across a contiguous generation boundary.  The first step of the window, and
    the first step after a discontinuity (a non-contiguous boot-anchor
    generation), has no previous transition: a baseline's ``created_at`` is
    when the generation was opened, not when the previous event happened, so
    using it would understate the gap.  Such steps get ``elapsed_seconds=None``,
    are excluded from the elapsed statistics and counted in
    ``unmeasured_elapsed``; their Domain deltas are still measured.
    """

    window = Window()
    directory = Path(wal_dir) / "generations"
    generations = []
    for path in sorted(directory.glob("*.jsonl")) if directory.is_dir() else ():
        records = _parse_generation(path, window)
        if records and isinstance(records[0], BaselineRecord):
            generations.append(records)
        elif records:
            window.skipped_lines += len(records)
    generations.sort(key=lambda records: records[0].created_at)
    previous: object | None = None
    last_at: datetime | None = None
    for records in generations:
        window.generations += 1
        window.records += len(records)
        baseline = records[0]
        assert isinstance(baseline, BaselineRecord)
        window.schema_versions.add(baseline.baseline_snapshot.schema_version)
        if (
            previous is None
            or previous.last_processed_event_sequence != baseline.baseline_snapshot_sequence  # type: ignore[attr-defined]
        ):
            window.discontinuities += 0 if previous is None else 1
            previous = baseline.baseline_snapshot
            last_at = None
        for record in records[1:]:
            if not isinstance(record, TransitionRecord):
                continue
            window.schema_versions.add(record.candidate_snapshot.schema_version)
            if last_at is None:
                window.unmeasured_elapsed += 1
            window.steps.append(
                Step(
                    record.event_type,
                    None if last_at is None else max(0.0, (record.created_at - last_at).total_seconds()),
                    previous,
                    record.candidate_snapshot,
                )
            )
            previous = record.candidate_snapshot
            last_at = record.created_at
    return window


def group_name(event_type: str) -> str:
    return event_type if event_type in ("chat", "emotion_tick") else "other"


def measure(steps: Iterable[Step]) -> dict[str, dict[str, Any]]:
    """Return ``{group: {"events", "elapsed", "domains": {domain: DomainStats}}}``."""

    groups: dict[str, dict[str, Any]] = {}
    for step in steps:
        group = groups.setdefault(
            group_name(step.event_type),
            {"events": 0, "elapsed": [], "domains": defaultdict(DomainStats)},
        )
        group["events"] += 1
        if step.elapsed_seconds is not None:
            group["elapsed"].append(step.elapsed_seconds)
        for domain, extract in EXTRACTORS.items():
            stats: DomainStats = group["domains"][domain]
            try:
                before, after = extract(step.before), extract(step.after)
            except Exception:
                stats.errors += 1
                continue
            if before is None or after is None:
                continue
            diff_features(before, after, stats)
    return groups


def to_jsonable(window: Window, groups: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "window": {
            "generations": window.generations,
            "records": window.records,
            "steps": len(window.steps),
            "skipped_lines": window.skipped_lines,
            "discontinuities": window.discontinuities,
            "unmeasured_elapsed": window.unmeasured_elapsed,
            "schema_versions": sorted(window.schema_versions),
        },
        "groups": {
            name: {
                "events": group["events"],
                "elapsed_seconds_median": statistics.median(group["elapsed"]) if group["elapsed"] else None,
                "elapsed_seconds_max": max(group["elapsed"]) if group["elapsed"] else None,
                "domains": {
                    domain: {
                        "pairs": stats.pairs,
                        "changed_pairs": stats.changed_pairs,
                        "added": stats.added,
                        "removed": stats.removed,
                        "errors": stats.errors,
                        "metrics": {
                            metric: {
                                "observations": m.observations,
                                "nonzero": m.nonzero,
                                "mean_abs_delta": m.total / m.observations if m.observations else 0.0,
                                "max_abs_delta": m.maximum,
                            }
                            for metric, m in sorted(stats.metrics.items())
                        },
                    }
                    for domain, stats in group["domains"].items()
                },
            }
            for name, group in sorted(groups.items())
        },
    }


def render_text(report: dict[str, Any]) -> str:
    window = report["window"]
    lines = [
        "timescale report (counts and magnitudes only; absolute change per event)",
        f"window: {window['generations']} generation(s), {window['steps']} event(s), "
        f"schemas {window['schema_versions']}, skipped lines {window['skipped_lines']}, "
        f"discontinuities {window['discontinuities']}, "
        f"steps without elapsed time {window['unmeasured_elapsed']}",
    ]
    for name, group in report["groups"].items():
        lines.append("")
        median, maximum = group["elapsed_seconds_median"], group["elapsed_seconds_max"]
        elapsed = "n/a" if median is None else f"median={median:.1f} max={maximum:.1f}"
        lines.append(f"[{name}] events={group['events']} elapsed_s {elapsed}")
        for domain, stats in group["domains"].items():
            if stats["pairs"] == 0 and not stats["errors"]:
                lines.append(f"  {domain}: not in these snapshots")
                continue
            lines.append(
                f"  {domain}: changed {stats['changed_pairs']}/{stats['pairs']} events, "
                f"+{stats['added']} -{stats['removed']} entities, errors {stats['errors']}"
            )
            for metric, m in stats["metrics"].items():
                lines.append(
                    f"    {metric}: nonzero {m['nonzero']}/{m['observations']} "
                    f"mean|d|={m['mean_abs_delta']:.6f} max|d|={m['max_abs_delta']:.6f}"
                )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--state-dir", type=Path, help="a COPY of the .suzka directory")
    where.add_argument("--wal-dir", type=Path, help="a COPY of .suzka/private/state_wal")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    wal_dir = args.wal_dir if args.wal_dir is not None else args.state_dir / WAL_RELATIVE_PATH
    if not (wal_dir / "generations").is_dir():
        print(f"no WAL generations under {wal_dir}", file=sys.stderr)
        return 2
    window = read_window(wal_dir)
    report = to_jsonable(window, measure(window.steps))
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
