"""Tests for scripts/chat_question_rate.py (#518): numbers-only, read-only measurement on a synthetic DB."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sqlite3

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "chat_question_rate", Path(__file__).resolve().parents[1] / "scripts" / "chat_question_rate.py")
assert _SPEC is not None and _SPEC.loader is not None
cqr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cqr)

SCHEMA = """
CREATE TABLE chat_sessions (session_id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE chat_turns (turn_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
                         content TEXT NOT NULL, episode_id TEXT, created_at TEXT NOT NULL);
"""
SECRET = "ひみつの一言ZZQ"


def make_db(path: Path, turns: list[tuple[str, str, str, str]]) -> Path:
    """turns: (session, role, content, created_at)."""

    connection = sqlite3.connect(path)
    connection.executescript(SCHEMA)
    for session in {turn[0] for turn in turns}:
        connection.execute("INSERT INTO chat_sessions VALUES (?, 't', 'x', 'x')", (session,))
    connection.executemany("INSERT INTO chat_turns (session_id, role, content, created_at) VALUES (?, ?, ?, ?)", turns)
    connection.commit()
    connection.close()
    return path


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = cqr.main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_question_variants_counted_and_statements_not(tmp_path, capsys):
    replies = [f"{SECRET}ですね。それは？", f"{SECRET} what?", f"{SECRET}はどうでしょうか", f"{SECRET}ですか。", f"{SECRET}かな",
               f"{SECRET}です。", f"{SECRET}かもしれません。"]
    turns = []
    for index, reply in enumerate(replies):
        turns += [("s", "user", f"u{index}", "2026-12-02T01:00:00+00:00"), ("s", "assistant", reply, "2026-12-02T01:00:01+00:00")]
    code, out, err = run(capsys, str(make_db(tmp_path / "c.sqlite3", turns)))
    assert code == 0
    assert "overall\tquestions=5\treplies=7\tshare=71.4%" in out
    assert SECRET not in out + err


def test_closing_greetings_excluded_from_denominator(tmp_path, capsys):
    turns = [
        ("s", "user", "おやすみ", "2026-12-02T01:00:00+00:00"), ("s", "assistant", f"{SECRET}ですか？", "2026-12-02T01:00:01+00:00"),
        ("s", "user", "hi", "2026-12-02T02:00:00+00:00"), ("s", "assistant", "おやすみなさい。", "2026-12-02T02:00:01+00:00"),
        ("s", "user", "hi", "2026-12-02T03:00:00+00:00"), ("s", "assistant", f"{SECRET}ですか？", "2026-12-02T03:00:01+00:00"),
        ("s", "user", "今日は眠れそうにないという長い話をしていて、おやすみ前の習慣についても色々と考えています", "2026-12-02T04:00:00+00:00"),
        ("s", "assistant", f"{SECRET}です。", "2026-12-02T04:00:01+00:00"),
    ]
    code, out, err = run(capsys, str(make_db(tmp_path / "c.sqlite3", turns)))
    assert code == 0
    assert "assistant_replies\t4" in out and "closing_excluded\t2" in out
    assert "overall\tquestions=1\treplies=2\tshare=50.0%" in out
    assert SECRET not in out + err


def test_before_after_split_by_deploy_and_day_week(tmp_path, capsys):
    # +9 offset: 2026-11-30T14:59Z is 23:59 JST on 11-30 (before); 15:00Z is 12-01 00:00 JST (after, deploy boundary).
    turns = [
        ("s", "user", "a", "2026-11-30T14:00:00+00:00"), ("s", "assistant", "どうですか？", "2026-11-30T14:59:00+00:00"),
        ("s", "user", "b", "2026-11-30T15:00:00+00:00"), ("s", "assistant", "そうです。", "2026-11-30T15:00:00+00:00"),
        ("s", "user", "c", "2026-12-08T00:00:00+00:00"), ("s", "assistant", "どうですか？", "2026-12-08T00:00:01+00:00"),
    ]
    code, out, _ = run(capsys, str(make_db(tmp_path / "c.sqlite3", turns)), "--deploy", "2026-12-01")
    assert code == 0
    assert "before_deploy\tquestions=1\treplies=1\tshare=100.0%" in out
    assert "after_deploy\tquestions=1\treplies=2\tshare=50.0%" in out
    assert "week 2026-11-30\tquestions=1\treplies=2" in out  # Mon 11-30 and Tue 12-01 JST share a week
    assert "week 2026-12-07\tquestions=1\treplies=1" in out
    assert "day 2026-11-30\tquestions=1\treplies=1" in out and "day 2026-12-01\tquestions=0\treplies=1" in out


def test_empty_db(tmp_path, capsys):
    code, out, _ = run(capsys, str(make_db(tmp_path / "c.sqlite3", [])))
    assert code == 0
    assert "assistant_replies\t0" in out and "overall\tquestions=0\treplies=0\tshare=n/a" in out


def test_malformed_db_and_missing_table_fail_without_text(tmp_path, capsys):
    bad = tmp_path / "bad.sqlite3"
    bad.write_bytes((SECRET * 50).encode())
    code, out, err = run(capsys, str(bad))
    assert code == 3 and SECRET not in out + err
    other = tmp_path / "other.sqlite3"
    connection = sqlite3.connect(other)
    connection.execute("CREATE TABLE unrelated (x TEXT)")
    connection.execute("INSERT INTO unrelated VALUES (?)", (SECRET,))
    connection.commit()
    connection.close()
    code, out, err = run(capsys, str(other))
    assert code == 3 and SECRET not in out + err


def test_symlink_directory_and_missing_refused(tmp_path, capsys):
    real = make_db(tmp_path / "c.sqlite3", [("s", "user", SECRET, "2026-12-02T01:00:00+00:00")])
    link = tmp_path / "link.sqlite3"
    link.symlink_to(real)
    for target in (link, tmp_path, tmp_path / "nope.sqlite3"):
        code, out, err = run(capsys, str(target))
        assert code == 3 and out == "" and SECRET not in err


def test_database_is_not_modified_and_unusable_rows_counted(tmp_path, capsys):
    turns = [("s", "user", "a", "x"), ("s", "assistant", f"{SECRET}ですか？", "not-a-date")]
    path = make_db(tmp_path / "c.sqlite3", turns)
    before = path.read_bytes()
    code, out, err = run(capsys, str(path))
    assert code == 0 and "unusable_rows\t1" in out and SECRET not in out + err
    assert path.read_bytes() == before
    assert list(tmp_path.glob("c.sqlite3-*")) == []


def test_bad_arguments_exit_without_text(tmp_path, capsys):
    path = make_db(tmp_path / "c.sqlite3", [])
    assert run(capsys, str(path), "--deploy", "tomorrow")[0] == 3
    assert run(capsys, str(path), "--utc-offset-hours", "99")[0] == 3


def test_a_question_that_mentions_a_day_off_or_a_rest_is_not_a_closing_greeting(tmp_path, capsys):
    turns = [
        ("s", "user", "明日お休みなんだ", "2026-12-02T01:00:00+00:00"),  # mentions a day off: not a goodnight
        ("s", "assistant", "お休みの日は何してた？", "2026-12-02T01:00:01+00:00"),  # a question, not a goodnight
        ("s", "user", "hi", "2026-12-02T02:00:00+00:00"),
        ("s", "assistant", "ゆっくり休めた？", "2026-12-02T02:00:01+00:00"),
        ("s", "user", "おやすみなさい", "2026-12-02T03:00:00+00:00"),  # a real closing greeting
        ("s", "assistant", f"{SECRET}ですか？", "2026-12-02T03:00:01+00:00"),
    ]
    code, out, err = run(capsys, str(make_db(tmp_path / "c.sqlite3", turns)))
    assert code == 0
    assert "closing_excluded\t1" in out and "overall\tquestions=2\treplies=2\tshare=100.0%" in out
    assert cqr.is_closing_greeting("おやすみなさい。") and cqr.is_closing_greeting("また明日ね")
    assert not cqr.is_closing_greeting("お休みの日は何してた？") and not cqr.is_closing_greeting("明日お休みなんだ")


def test_extreme_timestamps_are_counted_as_unusable_not_a_crash(tmp_path, capsys):
    turns = [
        ("s", "user", "u", "2026-12-02T01:00:00+00:00"), ("s", "assistant", f"{SECRET}？", "9999-12-31T23:59:59+00:00"),
        ("s", "user", "u", "2026-12-02T01:00:00+00:00"), ("s", "assistant", f"{SECRET}？", "0001-01-01T00:00:00+00:00"),
        ("s", "user", "u", "2026-12-02T02:00:00+00:00"), ("s", "assistant", f"{SECRET}？", "2026-12-02T02:00:01+00:00"),
    ]
    path = make_db(tmp_path / "c.sqlite3", turns)
    code, out, err = run(capsys, str(path))  # +9: the year-9999 reply cannot be shifted into the offset
    assert code == 0 and "unusable_rows\t1" in out and "overall\tquestions=2\treplies=2" in out
    code, out, err = run(capsys, str(path), "--utc-offset-hours", "-5")  # -5: the year-1 reply cannot
    assert code == 0 and "unusable_rows\t1" in out and "overall\tquestions=2\treplies=2" in out
    assert SECRET not in out + err
    code, out, err = run(capsys, str(path), "--deploy", "9999-12-31T23:59:59+00:00", "--utc-offset-hours", "9")
    assert code == 3 and "Traceback" not in out + err and SECRET not in out + err  # an out-of-range deploy instant is a fixed error, not a traceback


def test_a_wal_mode_copy_is_opened_without_creating_files_next_to_it(tmp_path, capsys):
    path = make_db(tmp_path / "wal.sqlite3", [("s", "user", "u", "2026-12-02T01:00:00+00:00"), ("s", "assistant", f"{SECRET}？", "2026-12-02T01:00:01+00:00")])
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.close()
    for sidecar in ("-wal", "-shm"):  # a plain copy: the sidecars are gone, only the file is kept
        Path(str(path) + sidecar).unlink(missing_ok=True)
    before = sorted(p.name for p in tmp_path.iterdir())
    code, out, err = run(capsys, str(path))
    assert code == 0 and "overall\tquestions=1\treplies=1" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == before  # nothing was created next to the copy


def test_a_path_that_cannot_be_encoded_is_a_fixed_error(tmp_path, capsys):
    code, out, err = run(capsys, "/tmp/\udcff-not-utf8.sqlite3")
    assert code != 0 and "Traceback" not in out + err
