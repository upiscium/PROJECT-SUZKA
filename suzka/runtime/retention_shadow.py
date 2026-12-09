"""#489 first slice A: a SHADOW retention score, and the read-only command line that shows it.

    python -m suzka.runtime.retention_shadow [--config PATH] COMMAND

* ``check``: integrity of the recall ledger (turn count, ``turn_seq`` gaps, per-turn ``item_count`` mismatches, turns this
  process failed to record, ``event_sequence`` gaps).  Counts only.
* ``report``: scores every ACTIVE Experience from facts that are already stored (``subjective_salience``, post-appraisal
  arousal/valence, ``created_at``) and from the ledger (how many distinct turns the episode ENTERED a prompt), and prints
  COUNTS and distributions only.  Computes in memory; writes nothing.
* ``snapshot``: the same computation, appended as one evaluation to the separate shadow file (the only thing any command
  here writes).  ``shadow`` prints the stored evaluations the same way.

It is a SHADOW: nothing reads the score back into retrieval, ranking, archiving or any behaviour, and nothing is deleted.
A low score here is not forgetting; it is "what this rule would have weakened".  The formula and its constants are a
first guess to look at, not a decision (no threshold is set).  Experience files are read as plain JSON and are neither
digest-verified nor repaired (opening the store through ``ExperienceStore`` may reconcile files; this must not).

The output never contains message text: ids are not printed, only counts and numbers.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from typing import Final

from suzka.runtime.recall_ledger import open_for_read, valid_id

FORMULA_VERSION: Final = "v1"
REASONS: Final = (
    "NEVER_RECALLED",
    "RECALLED_ONCE",
    "REPEATED_RECALL",
    "HIGH_SALIENCE",
    "EMOTIONAL",
    "AGED",
)
SALIENCE_HIGH: Final = 0.5
EMOTION_AROUSAL: Final = 0.7  # the same numbers as the SLEEP selection rule, so the two can be compared
EMOTION_VALENCE: Final = 0.6
AGED_DAYS: Final = 30.0
AGE_HALF_LIFE_DAYS: Final = 90.0
_REVISION_FILE: Final = re.compile(r"(0|[1-9][0-9]{0,5})\.json")
_BINS: Final = 10


@dataclass(frozen=True, slots=True)
class EpisodeFacts:
    episode_id: str
    salience: float
    arousal: float
    valence: float
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ShadowScore:
    episode_id: str
    score: float
    reasons: tuple[str, ...]
    recall_count: int
    age_days: float


def score_episode(facts: EpisodeFacts, recall_count: int, now: datetime) -> ShadowScore:
    """Deterministic: the same facts, count and ``now`` give the same score and reasons."""

    age_days = max(0.0, (now - facts.created_at).total_seconds() / 86_400.0)
    emotion = max(facts.arousal, abs(facts.valence))
    repetition = 1.0 - 0.5**recall_count  # 0, .5, .75, ...: saturating
    base = 0.4 * facts.salience + 0.3 * emotion + 0.3 * repetition
    age_factor = 0.5 ** (age_days / AGE_HALF_LIFE_DAYS)
    score = min(1.0, max(0.0, base * (0.5 + 0.5 * age_factor)))
    reasons = ["NEVER_RECALLED" if recall_count == 0 else "RECALLED_ONCE" if recall_count == 1 else "REPEATED_RECALL"]
    if facts.salience >= SALIENCE_HIGH:
        reasons.append("HIGH_SALIENCE")
    if facts.arousal > EMOTION_AROUSAL or abs(facts.valence) > EMOTION_VALENCE:
        reasons.append("EMOTIONAL")
    if age_days >= AGED_DAYS:
        reasons.append("AGED")
    return ShadowScore(facts.episode_id, round(score, 6), tuple(reasons), recall_count, round(age_days, 3))


def read_experience_facts(root: Path) -> tuple[list[EpisodeFacts], Counter[str]]:
    """Read the current revision of every Experience as plain JSON, never writing; counts what it skips."""

    facts: list[EpisodeFacts] = []
    skipped: Counter[str] = Counter()
    records = Path(root) / "records"
    try:
        directories = sorted(path for path in records.iterdir() if path.is_dir())
    except OSError:
        return facts, Counter({"records_root_unreadable": 1})
    for directory in directories:
        try:
            revisions = [int(m.group(1)) for m in (_REVISION_FILE.fullmatch(p.name) for p in directory.iterdir()) if m]
            if not revisions:
                skipped["no_revision"] += 1
                continue
            payload = json.loads((directory / f"{max(revisions)}.json").read_text(encoding="utf-8"))
            record = payload["record"]
            if record["lifecycle"] != "ACTIVE":
                skipped["not_active"] += 1
                continue
            episode_id = record["source_episode_id"]
            created = datetime.fromisoformat(record["created_at"])
            if created.tzinfo is None or not valid_id(episode_id):
                raise ValueError
            post = record["post_appraisal_emotion"]
            values = (
                float.fromhex(record["subjective_salience"]),
                float.fromhex(post["arousal"]),
                float.fromhex(post["valence"]),
            )
            if not all(math.isfinite(value) for value in values):
                raise ValueError
            facts.append(EpisodeFacts(episode_id, *values, created.astimezone(UTC)))
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            skipped["unreadable"] += 1
    return facts, skipped


def recall_counts(ledger_path: Path) -> dict[str, int]:
    """For each episode id: the number of distinct turns in which it ENTERED a prompt (any source kind)."""

    with closing(open_for_read(ledger_path)) as connection:
        rows = connection.execute(
            "SELECT item_id, count(DISTINCT turn_seq) FROM recall_items WHERE domain = 'episodic' GROUP BY item_id"
        ).fetchall()
    return {item_id: count for item_id, count in rows}


def compute(experience_root: Path, ledger_path: Path, now: datetime) -> tuple[list[ShadowScore], Counter[str]]:
    facts, skipped = read_experience_facts(experience_root)
    counts = recall_counts(ledger_path)
    return [score_episode(item, counts.get(item.episode_id, 0), now) for item in facts], skipped


def ledger_check(ledger_path: Path) -> dict[str, int]:
    """Counts that tell a gap from a clean ledger.  ``event_sequence`` gaps are informational: other event kinds use it too."""

    with closing(open_for_read(ledger_path)) as connection:
        turns, first, last, dropped = connection.execute(
            "SELECT count(*), coalesce(min(turn_seq), 0), coalesce(max(turn_seq), 0), coalesce(sum(dropped_before), 0) FROM recall_turns"
        ).fetchone()
        mismatched = connection.execute(
            "SELECT count(*) FROM recall_turns t WHERE t.item_count != "
            "(SELECT count(*) FROM recall_items i WHERE i.turn_seq = t.turn_seq)"
        ).fetchone()[0]
        truncated = connection.execute("SELECT count(*) FROM recall_turns WHERE offered_count > item_count").fetchone()[0]
        items = connection.execute("SELECT count(*) FROM recall_items").fetchone()[0]
        sequences = [row[0] for row in connection.execute(
            "SELECT event_sequence FROM recall_turns WHERE event_sequence IS NOT NULL ORDER BY turn_seq"
        )]
    event_gaps = sum(1 for a, b in zip(sequences, sequences[1:], strict=False) if b > a + 1)
    return {
        "turns": turns,
        "items": items,
        "turn_seq_gaps": (last - first + 1 - turns) if turns else 0,
        "turns_with_item_count_mismatch": mismatched,
        "turns_truncated": truncated,
        "turns_dropped_before_recorded": dropped,
        "event_sequence_jumps": event_gaps,
    }


# --- the shadow file -------------------------------------------------------------------------------------------------

_SHADOW_SQL: Final = (
    """CREATE TABLE evaluations (
    eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
    formula_version TEXT NOT NULL,
    evaluated_utc TEXT NOT NULL,
    ledger_turns INTEGER NOT NULL,
    episode_count INTEGER NOT NULL
) STRICT""",
    """CREATE TABLE shadow_scores (
    eval_id INTEGER NOT NULL REFERENCES evaluations (eval_id),
    episode_id TEXT NOT NULL CHECK (length(episode_id) BETWEEN 1 AND 128 AND episode_id NOT GLOB '*[^A-Za-z0-9._:-]*'),
    score REAL NOT NULL CHECK (score BETWEEN 0 AND 1),
    reasons TEXT NOT NULL CHECK (reasons != '' AND reasons NOT GLOB '*[^A-Z_,]*'),
    recall_count INTEGER NOT NULL CHECK (recall_count >= 0),
    age_days REAL NOT NULL CHECK (age_days >= 0),
    PRIMARY KEY (eval_id, episode_id)
) STRICT""",
    *(
        f"CREATE TRIGGER {table}_no_{verb.lower()} BEFORE {verb} ON {table} "
        f"BEGIN SELECT RAISE(ABORT, 'the shadow retention file is append-only'); END"
        for table in ("evaluations", "shadow_scores")
        for verb in ("UPDATE", "DELETE")
    ),
)


def append_evaluation(shadow_path: Path, scores: Sequence[ShadowScore], ledger_turns: int, now: datetime, *, max_page_count: int) -> int:
    """Append one evaluation (all rows in one transaction) to the shadow file; returns its ``eval_id``."""

    from suzka.runtime.recall_ledger import _secure_file  # the same private-file rule as the ledger

    shadow_path = Path(shadow_path)
    _secure_file(shadow_path)
    with closing(sqlite3.connect(shadow_path, timeout=5, isolation_level=None)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA max_page_count = {int(max_page_count)}")
        connection.execute("BEGIN IMMEDIATE")
        try:
            if connection.execute("PRAGMA user_version").fetchone()[0] == 0:
                for statement in _SHADOW_SQL:
                    connection.execute(statement)
                connection.execute("PRAGMA user_version = 1")
            eval_id = connection.execute(
                "INSERT INTO evaluations (formula_version, evaluated_utc, ledger_turns, episode_count) VALUES (?, ?, ?, ?)",
                (FORMULA_VERSION, now.isoformat(), ledger_turns, len(scores)),
            ).lastrowid
            connection.executemany(
                "INSERT INTO shadow_scores (eval_id, episode_id, score, reasons, recall_count, age_days) VALUES (?, ?, ?, ?, ?, ?)",
                [(eval_id, s.episode_id, s.score, ",".join(s.reasons), s.recall_count, s.age_days) for s in scores],
            )
        except BaseException:
            connection.rollback()
            raise
        connection.commit()
    assert eval_id is not None
    return eval_id


def stored_scores(shadow_path: Path, eval_id: int | None = None) -> tuple[int, list[ShadowScore]]:
    with closing(open_for_read(shadow_path)) as connection:
        if eval_id is None:
            row = connection.execute("SELECT max(eval_id) FROM evaluations").fetchone()
            eval_id = row[0]
        if eval_id is None:
            return 0, []
        rows = connection.execute(
            "SELECT episode_id, score, reasons, recall_count, age_days FROM shadow_scores WHERE eval_id = ?", (eval_id,)
        ).fetchall()
    return eval_id, [ShadowScore(e, s, tuple(r.split(",")), c, a) for e, s, r, c, a in rows]


# --- output (counts and numbers only) --------------------------------------------------------------------------------


def summarize(scores: Sequence[ShadowScore]) -> list[str]:
    lines = [f"episodes scored: {len(scores)}"]
    if not scores:
        return lines
    values = sorted(s.score for s in scores)
    quartile = values[max(0, math.ceil(len(values) / 4) - 1)]
    histogram = Counter(min(_BINS - 1, int(s.score * _BINS)) for s in scores)
    lines.append(
        "score min/median/max: "
        f"{values[0]:.3f}/{values[len(values) // 2]:.3f}/{values[-1]:.3f}"
    )
    lines.append("score distribution (bins of 0.1):")
    lines.extend(f"  {b / _BINS:.1f}-{(b + 1) / _BINS:.1f}: {histogram.get(b, 0)}" for b in range(_BINS))
    reasons = Counter(code for s in scores for code in s.reasons)
    lines.append("reason counts: " + ", ".join(f"{code}={reasons.get(code, 0)}" for code in REASONS))
    recalled = [s for s in scores if s.recall_count > 0]
    lines.append(f"episodes that entered a prompt at least once: {len(recalled)}")
    lines.append(
        f"  of those, in the lowest score quartile (a rule that would have weakened what was used): "
        f"{sum(1 for s in recalled if s.score <= quartile)}"
    )
    return lines


def _settings(config: str | None):  # type: ignore[no-untyped-def]
    from suzka.config import load_settings

    return load_settings(config)


def run(argv: Sequence[str] | None = None, *, now: datetime | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m suzka.runtime.retention_shadow", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("command", choices=("check", "report", "snapshot", "shadow"))
    args = parser.parse_args(argv)
    settings = _settings(args.config)
    ledger = settings.recall_ledger
    when = now or datetime.now(UTC)
    try:
        if args.command == "check":
            print("recall ledger (observation only; not forgetting)")
            for name, value in ledger_check(ledger.path).items():
                print(f"{name}: {value}")
            return 0
        if args.command == "shadow":
            eval_id, scores = stored_scores(ledger.shadow_path)
            print(f"stored evaluation: {eval_id or 'none'} (shadow; nothing reads it)")
            print("\n".join(summarize(scores)))
            return 0
        from suzka.memory.experience_store import ExperienceStore

        root = ExperienceStore.from_memory_root(settings.memory.persist_directory).root
        scores, skipped = compute(root, ledger.path, when)
        print(f"retention shadow {FORMULA_VERSION} (shadow only: no effect on retrieval, ranking or storage)")
        print("\n".join(summarize(scores)))
        print("skipped: " + (", ".join(f"{k}={v}" for k, v in sorted(skipped.items())) or "none"))
        if args.command == "snapshot":
            turns = ledger_check(ledger.path)["turns"]
            eval_id = append_evaluation(ledger.shadow_path, scores, turns, when, max_page_count=ledger.max_page_count)
            print(f"appended evaluation {eval_id} to the shadow file")
        return 0
    except (OSError, sqlite3.Error) as error:
        print(f"unavailable: {type(error).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
