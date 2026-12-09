"""#489/#488 first slice: the recall-event ledger (what ENTERED the prompt) and the shadow retention score.

The ledger is an observation: OFF by default (nothing created), best-effort (a failure never fails or changes a Chat turn),
ids and numbers only (no text), append-only.  The shadow score never writes anywhere but its own file.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import logging
from pathlib import Path
import sqlite3
import stat
import time

import pytest
import yaml

from chat_composition_scenarios import MessagesProvider, PlainProvider, normalize
from suzka.runtime import recall_ledger as ledger_module
from suzka.runtime import retention_shadow as shadow
from suzka.runtime.recall_ledger import Domain, RecallItem, RecallLedger, SourceKind, open_for_read
from test_chat_composition_wiring import TURNS, _chat, _client, _run, _settings
from test_conversation_trace_chat import _settings_with

SENTINEL = "ZQXJ-SENTINEL-4471"
NOW = datetime(2026, 12, 9, tzinfo=UTC)


def _with_ledger(settings, directory: Path, **updates):  # type: ignore[no-untyped-def]
    section = settings.recall_ledger.model_copy(
        update={"enabled": True, "path": directory / "ledger.sqlite3", "shadow_path": directory / "shadow.sqlite3", **updates}
    )
    return settings.model_copy(update={"recall_ledger": section})


def _rows(path: Path):  # type: ignore[no-untyped-def]
    with open_for_read(path) as connection:
        turns = connection.execute(
            "SELECT turn_seq, event_id, context_id, event_sequence, item_count FROM recall_turns ORDER BY turn_seq"
        ).fetchall()
        items = connection.execute("SELECT turn_seq, source_kind, domain, item_id, rank FROM recall_items ORDER BY item_seq").fetchall()
    return turns, items


# ------------------------------------------------------------------ default OFF


def test_default_is_off_and_creates_nothing(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert settings.recall_ledger.enabled is False
    guard = tmp_path / "guard"
    section = settings.recall_ledger.model_copy(update={"path": guard / "l.sqlite3", "shadow_path": guard / "s.sqlite3"})
    _run(tmp_path, settings.model_copy(update={"recall_ledger": section}), MessagesProvider())
    assert not guard.exists()


def test_flag_on_changes_nothing_the_model_sees_or_the_response(tmp_path: Path) -> None:
    off, on = MessagesProvider(), MessagesProvider()
    results_off = _run(tmp_path / "off", _settings(tmp_path / "off"), off)
    results_on = _run(tmp_path / "on", _with_ledger(_settings(tmp_path / "on"), tmp_path / "led"), on)

    def normal(calls, results):  # type: ignore[no-untyped-def]
        return normalize(json.dumps(calls), {r["episode_id"]: f"<E{i}>" for i, r in enumerate(results)})

    assert normal(off.message_calls, results_off) == normal(on.message_calls, results_on)
    assert [r["response"] for r in results_off] == [r["response"] for r in results_on]
    assert [set(r) for r in results_off] == [set(r) for r in results_on]


# ------------------------------------------------------------------ what is recorded = what was in the model input


def test_history_rows_are_exactly_the_exchanges_sent_to_the_model(tmp_path: Path) -> None:
    provider = MessagesProvider()
    settings = _with_ledger(_settings(tmp_path, "chat_roles"), tmp_path / "led")
    results = _run(tmp_path, settings, provider)
    turns, items = _rows(settings.recall_ledger.path)
    ids = [r["episode_id"] for r in results]
    assert [t[0] for t in turns] == [1, 2, 3]  # monotone
    history = [[(i[3], i[4]) for i in items if i[0] == t[0] and i[1] == "HISTORY"] for t in turns]
    assert history[0] == []
    assert history[1] == [(ids[0], 0)]
    assert history[2] == [(ids[0], 0), (ids[1], 1)]  # oldest sent first, as in the messages
    assert (len(provider.message_calls[2]) - 2) // 2 == 2  # the model input really held those two exchanges
    assert turns[2][3] is not None and all(t[1] and t[2] for t in turns)
    assert all(t[4] == sum(1 for it in items if it[0] == t[0]) for t in turns)


def test_history_window_smaller_than_history_records_only_what_was_sent(tmp_path: Path) -> None:
    settings = _with_ledger(_settings(tmp_path, "chat_roles", history_window=1), tmp_path / "led")
    results = _run(tmp_path, settings, MessagesProvider())
    turns, items = _rows(settings.recall_ledger.path)
    last = [it for it in items if it[0] == turns[2][0] and it[1] == "HISTORY"]
    assert [(i[3], i[4]) for i in last] == [(results[1]["episode_id"], 0)]


def test_evidence_rows_are_only_those_that_survived_the_limit(tmp_path: Path) -> None:
    settings = _with_ledger(_settings(tmp_path, "chat_roles", k=3, evidence_top_k=1), tmp_path / "led")
    _run(tmp_path, settings, MessagesProvider())
    turns, items = _rows(settings.recall_ledger.path)
    assert any(it[1] == "WM_EVIDENCE" for it in items)
    for seq, *_ in turns:
        wm = [it for it in items if it[0] == seq and it[1] == "WM_EVIDENCE"]
        assert len(wm) <= 1 and all(it[2] in ("episodic", "semantic") for it in wm)


def test_legacy_mode_records_trace_lines_not_history(tmp_path: Path) -> None:
    settings = _with_ledger(_settings_with(tmp_path, enabled=True), tmp_path / "led")
    _run(tmp_path, settings, PlainProvider())
    _turns, items = _rows(settings.recall_ledger.path)
    kinds = {it[1] for it in items}
    assert kinds and "HISTORY" not in kinds and kinds <= {"TRACE_LINE", "WM_EVIDENCE"}


# ------------------------------------------------------------------ never fails or changes a turn; never stores text


def test_a_ledger_write_error_does_not_fail_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(self, **kwargs):  # type: ignore[no-untyped-def]
        raise sqlite3.OperationalError("disk I/O error " + SENTINEL)

    monkeypatch.setattr(RecallLedger, "append_turn", boom)
    settings = _with_ledger(_settings(tmp_path, "chat_roles"), tmp_path / "led")
    with caplog.at_level(logging.WARNING):
        results = _run(tmp_path, settings, MessagesProvider())
    assert len(results) == 3 and all(r["response"] for r in results)
    assert "OperationalError" in caplog.text and SENTINEL not in caplog.text  # a class name, never the message


def test_a_locked_ledger_costs_a_bounded_wait_and_does_not_fail_the_turn(tmp_path: Path) -> None:
    settings = _with_ledger(_settings(tmp_path, "chat_roles"), tmp_path / "led")
    RecallLedger(settings.recall_ledger.path)  # create it
    blocker = sqlite3.connect(settings.recall_ledger.path, isolation_level=None)
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        started = time.monotonic()
        results = _run(tmp_path, settings, MessagesProvider(), TURNS[:2])
        elapsed = time.monotonic() - started
    finally:
        blocker.rollback()
        blocker.close()
    assert len(results) == 2 and elapsed < 20  # each turn waited at most BUSY_TIMEOUT_SECONDS for the lock
    assert _rows(settings.recall_ledger.path) == ([], [])


def test_an_unusable_path_is_logged_once_and_the_turn_succeeds(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    settings = _with_ledger(_settings(tmp_path / "s", "chat_roles"), blocker / "sub")
    with caplog.at_level(logging.WARNING):
        results = _run(tmp_path / "s", settings, MessagesProvider())
    assert len(results) == 3
    assert caplog.text.count("recall ledger unavailable") == 1


def test_a_dropped_turn_is_visible_in_the_next_row(tmp_path: Path) -> None:
    ledger = RecallLedger(tmp_path / "l.sqlite3")
    assert ledger.record_turn(event_id="e1", context_id="c", event_sequence=1, items=[]) is True
    assert ledger.record_turn(event_id="bad id", context_id="c", event_sequence=2, items=[]) is False  # refused, counted
    assert ledger.record_turn(event_id="e3", context_id="c", event_sequence=3, items=[]) is True
    with open_for_read(tmp_path / "l.sqlite3") as connection:
        assert connection.execute("SELECT dropped_before FROM recall_turns ORDER BY turn_seq").fetchall() == [(0,), (1,)]
    check = shadow.ledger_check(tmp_path / "l.sqlite3")
    assert check["turns_dropped_before_recorded"] == 1 and check["event_sequence_jumps"] == 1


def test_no_message_text_is_ever_stored(tmp_path: Path) -> None:
    settings = _with_ledger(_settings(tmp_path, "chat_roles"), tmp_path / "led")
    provider = MessagesProvider()
    _run(tmp_path, settings, provider, (f"{SENTINEL} one", f"{SENTINEL} two", f"{SENTINEL} three"))
    assert any(SENTINEL in m["content"] for m in provider.message_calls[2])  # it was in the model input...
    for path in settings.recall_ledger.path.parent.iterdir():
        assert SENTINEL.encode() not in path.read_bytes()  # ...but never in the ledger
    with open_for_read(settings.recall_ledger.path) as connection:
        for table in ("recall_turns", "recall_items"):
            columns = {r[1] for r in connection.execute(f"PRAGMA table_info({table})")}
            assert not {"text", "content", "message", "user_input", "response"} & columns


def test_text_in_an_id_field_is_refused() -> None:
    assert not ledger_module.valid_id("hello world, my password is x")
    assert not ledger_module.valid_id("a" * 129)
    assert ledger_module.valid_id("episode-123e4567-e89b-12d3-a456-426614174000")


def test_construction_is_retried_after_a_failure_and_recording_resumes(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    blocker = tmp_path / "led"
    blocker.write_text("x")  # a FILE where the directory must be: construction fails
    settings = _with_ledger(_settings(tmp_path / "s", "chat_roles"), blocker)
    path = settings.recall_ledger.path
    assert path.parent == blocker
    with _client(tmp_path / "s", settings=settings, provider=MessagesProvider()) as client:
        with caplog.at_level(logging.WARNING):
            for message in TURNS[:1]:
                _chat(client, message)
        assert caplog.text.count("recall ledger unavailable") == 1 and not path.exists()
        blocker.unlink()  # released, same process
        with caplog.at_level(logging.WARNING):
            for message in TURNS:
                _chat(client, message)
    assert "recall ledger recovered" in caplog.text
    turns, _ = _rows(path)
    assert 1 <= len(turns) < 3 + 1  # recording resumed within the bounded backoff


def test_a_replay_is_quiet_but_other_integrity_errors_are_counted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    ledger = RecallLedger(tmp_path / "l.sqlite3")
    assert ledger.append_turn(event_id="e1", context_id="c", event_sequence=1, items=[]) == 1
    assert ledger.record_turn(event_id="e1", context_id="c", event_sequence=1, items=[]) is True  # replay: quiet no-op
    assert ledger._dropped == 0
    with caplog.at_level(logging.WARNING):
        assert ledger.record_turn(event_id="e2", context_id="c", event_sequence=-5, items=[]) is False  # CHECK failure
    assert ledger._dropped == 1 and "IntegrityError" in caplog.text


def test_truncated_turns_are_detectable_and_domains_do_not_merge(tmp_path: Path) -> None:
    ledger = RecallLedger(tmp_path / "l.sqlite3")
    items = [RecallItem(SourceKind.WM_EVIDENCE, Domain.EPISODIC, "same", 0), RecallItem(SourceKind.WM_EVIDENCE, Domain.SEMANTIC, "same", 1)]
    items += [RecallItem(SourceKind.HISTORY, Domain.EPISODIC, "bad id", 0), RecallItem(SourceKind.HISTORY, Domain.EPISODIC, "dup", 1)] * 2
    assert ledger.append_turn(event_id="e1", context_id="c", event_sequence=1, items=items) == 1
    big = [RecallItem(SourceKind.HISTORY, Domain.EPISODIC, f"ep-{k}", k) for k in range(70)]
    assert ledger.append_turn(event_id="e2", context_id="c", event_sequence=2, items=big) == 2
    with open_for_read(tmp_path / "l.sqlite3") as connection:
        assert connection.execute("SELECT item_count, offered_count FROM recall_turns ORDER BY turn_seq").fetchall() == [(3, 6), (64, 70)]
    assert shadow.ledger_check(tmp_path / "l.sqlite3")["turns_truncated"] == 2


def test_old_or_unversioned_files_are_refused(tmp_path: Path) -> None:
    old = tmp_path / "old.sqlite3"
    with sqlite3.connect(old) as connection:
        connection.execute("CREATE TABLE recall_turns (x)")
        connection.execute("PRAGMA user_version = 1")
    with pytest.raises(RuntimeError, match="schema version 1"):
        RecallLedger(old)
    foreign = tmp_path / "foreign.sqlite3"
    with sqlite3.connect(foreign) as connection:
        connection.execute("CREATE TABLE other (x)")
    with pytest.raises(RuntimeError, match="no schema version"):
        RecallLedger(foreign)


# ------------------------------------------------------------------ the store itself


def test_file_is_private_strict_and_append_only(tmp_path: Path) -> None:
    path = tmp_path / "d" / "l.sqlite3"
    ledger = RecallLedger(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    item = RecallItem(SourceKind.HISTORY, Domain.EPISODIC, "episode-a", 0)
    assert ledger.append_turn(event_id="e1", context_id="c", event_sequence=1, items=[item, item]) == 1  # duplicate dropped
    assert ledger.append_turn(event_id="e1", context_id="c", event_sequence=1, items=[item]) is None  # replay: one row
    with sqlite3.connect(path) as connection:
        for statement in (
            "UPDATE recall_turns SET context_id = 'x'",
            "DELETE FROM recall_turns",
            "UPDATE recall_items SET rank = 3",
            "DELETE FROM recall_items",
            "INSERT INTO recall_items (turn_seq, source_kind, domain, item_id, rank) VALUES (1, 'NOPE', 'episodic', 'a', 0)",
            "INSERT INTO recall_items (turn_seq, source_kind, domain, item_id, rank) VALUES (1, 'HISTORY', 'episodic', 'a b', 0)",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                connection.execute(statement)
    turns, items = _rows(path)
    assert len(turns) == 1 and turns[0][4] == 1 and len(items) == 1
    with pytest.raises(sqlite3.OperationalError):
        open_for_read(path).execute("DELETE FROM recall_items")  # the reader cannot write


def test_the_page_cap_bounds_the_file(tmp_path: Path) -> None:
    ledger = RecallLedger(tmp_path / "l.sqlite3", max_page_count=128)
    wrote = [
        ledger.record_turn(
            event_id=f"e{n}",
            context_id="c",
            event_sequence=n,
            items=[RecallItem(SourceKind.HISTORY, Domain.EPISODIC, f"episode-{n}-{k}", k) for k in range(40)],
        )
        for n in range(400)
    ]
    assert wrote[0] is True and False in wrote  # full: later turns are dropped, never raised
    assert (tmp_path / "l.sqlite3").stat().st_size <= 128 * 4096 * 2


# ------------------------------------------------------------------ the shadow score and its command line


def _facts(salience=0.2, arousal=0.1, valence=0.0, days=1.0, episode="episode-a"):  # type: ignore[no-untyped-def]
    return shadow.EpisodeFacts(episode, salience, arousal, valence, NOW - timedelta(days=days))


def test_score_is_deterministic_reason_coded_and_monotone_in_repetition() -> None:
    a = shadow.score_episode(_facts(), 0, NOW)
    assert a == shadow.score_episode(_facts(), 0, NOW)
    assert a.reasons == ("NEVER_RECALLED",)
    b, c = shadow.score_episode(_facts(), 1, NOW), shadow.score_episode(_facts(), 3, NOW)
    assert a.score < b.score < c.score and b.reasons == ("RECALLED_ONCE",) and c.reasons == ("REPEATED_RECALL",)
    old = shadow.score_episode(_facts(days=200), 0, NOW)
    assert old.score < a.score and "AGED" in old.reasons
    hot = shadow.score_episode(_facts(salience=0.9, arousal=0.8), 0, NOW)
    assert {"HIGH_SALIENCE", "EMOTIONAL"} <= set(hot.reasons)
    assert all(0.0 <= s.score <= 1.0 for s in (a, b, c, old, hot))


def _write_experience(root: Path, name: str, episode: str, *, lifecycle: str = "ACTIVE", salience: float = 0.3) -> None:
    directory = root / "records" / name
    directory.mkdir(parents=True)
    record = {
        "lifecycle": lifecycle,
        "source_episode_id": episode,
        "created_at": (NOW - timedelta(days=2)).isoformat(),
        "subjective_salience": salience.hex(),
        "post_appraisal_emotion": {"arousal": (0.8).hex(), "valence": (-0.1).hex()},
    }
    (directory / "0.json").write_text(json.dumps({"record": record}), encoding="utf-8")


def _snapshot(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


def test_report_prints_counts_only_and_writes_nothing(tmp_path: Path) -> None:
    experience = tmp_path / "experience"
    _write_experience(experience, "experience-1", "episode-aaa")
    _write_experience(experience, "experience-2", "episode-bbb", salience=0.9)
    _write_experience(experience, "experience-3", "episode-ccc", lifecycle="SUPERSEDED")
    (experience / "records" / "experience-4").mkdir()
    (experience / "records" / "experience-4" / "0.json").write_text("not json " + SENTINEL)
    ledger = RecallLedger(tmp_path / "l.sqlite3")
    ledger.append_turn(
        event_id="e1",
        context_id="c",
        event_sequence=1,
        items=[
            RecallItem(SourceKind.HISTORY, Domain.EPISODIC, "episode-aaa", 0),
            RecallItem(SourceKind.WM_EVIDENCE, Domain.EPISODIC, "episode-aaa", 0),
        ],
    )
    ledger.append_turn(event_id="e2", context_id="c", event_sequence=2, items=[RecallItem(SourceKind.HISTORY, Domain.EPISODIC, "episode-aaa", 0)])
    before = _snapshot(tmp_path)
    scores, skipped = shadow.compute(experience, tmp_path / "l.sqlite3", NOW)
    assert {s.episode_id: s.recall_count for s in scores} == {"episode-aaa": 2, "episode-bbb": 0}  # distinct turns, not rows
    assert dict(skipped) == {"not_active": 1, "unreadable": 1}
    text = "\n".join(shadow.summarize(scores))
    assert "episodes scored: 2" in text and "episode-" not in text and SENTINEL not in text
    assert _snapshot(tmp_path) == before  # nothing changed, no shadow file made
    assert not (tmp_path / "shadow.sqlite3").exists()


def test_snapshot_appends_only_to_the_shadow_file_and_is_append_only(tmp_path: Path) -> None:
    experience = tmp_path / "experience"
    _write_experience(experience, "experience-1", "episode-aaa")
    RecallLedger(tmp_path / "l.sqlite3")
    ledger_before, exp_before = (tmp_path / "l.sqlite3").read_bytes(), _snapshot(experience)
    scores, _ = shadow.compute(experience, tmp_path / "l.sqlite3", NOW)
    one = shadow.append_evaluation(tmp_path / "shadow.sqlite3", scores, 0, NOW, max_page_count=1024)
    two = shadow.append_evaluation(tmp_path / "shadow.sqlite3", scores, 0, NOW, max_page_count=1024)
    assert (one, two) == (1, 2)
    assert (tmp_path / "l.sqlite3").read_bytes() == ledger_before and _snapshot(experience) == exp_before
    assert stat.S_IMODE((tmp_path / "shadow.sqlite3").stat().st_mode) == 0o600
    eval_id, stored = shadow.stored_scores(tmp_path / "shadow.sqlite3")
    assert eval_id == 2 and stored == scores
    with sqlite3.connect(tmp_path / "shadow.sqlite3") as connection:
        for statement in ("UPDATE shadow_scores SET score = 0", "DELETE FROM shadow_scores", "DELETE FROM evaluations"):
            with pytest.raises(sqlite3.DatabaseError):
                connection.execute(statement)


def test_cli_check_report_snapshot_shadow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    base["memory"]["persist_directory"] = str(tmp_path / "chroma")
    base["recall_ledger"] = {
        "enabled": True,
        "path": str(tmp_path / "led/l.sqlite3"),
        "shadow_path": str(tmp_path / "led/s.sqlite3"),
        "max_page_count": 1024,
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(base), encoding="utf-8")
    _write_experience(tmp_path / "experience", "experience-1", "episode-aaa")
    RecallLedger(tmp_path / "led/l.sqlite3").record_turn(event_id="e1", context_id="c", event_sequence=1, items=[])
    for command in ("check", "report", "snapshot", "shadow"):
        assert shadow.run(["--config", str(config), command], now=NOW) == 0
    out = capsys.readouterr().out
    assert "turns: 1" in out and "episodes scored: 1" in out and "appended evaluation 1" in out and "stored evaluation: 1" in out
    assert "episode-aaa" not in out
