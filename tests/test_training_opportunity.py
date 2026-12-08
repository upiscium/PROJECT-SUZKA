"""#526 stage 1: SUZKA's read-only view of 'is this a good moment to learn'."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
import sqlite3
import subprocess

from test_fastapi_backend import _client, _settings
from test_training_cli import Cli, episode

from suzka.learning import training_opportunity as op
from suzka.learning.training_job_store import JobStore

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)


def iso(minutes_ago: float) -> str:
    return (NOW - timedelta(minutes=minutes_ago)).isoformat()


def many(count: int, minutes_ago: float = 600, *, chars: int = 120) -> list[op.EpisodeFacts]:
    """Distinct, long-enough episodes with their own inputs and openings."""

    return [op.EpisodeFacts(iso(minutes_ago + i), chars, f"in-{minutes_ago}-{i}", f"open-{minutes_ago}-{i}") for i in range(count)]


def ready_inputs(**override):  # type: ignore[no-untyped-def]
    inputs = {"episodes": many(25), "last_training_utc": None, "job_active": False, "last_chat_utc": iso(120),
              "journal_admits": True, "gpu": (20000, 24576), "now": NOW}
    inputs.update(override)
    return inputs


def test_ready_when_nothing_blocks() -> None:
    result = op.assess(**ready_inputs())
    assert result.ready and result.blockers == () and result.new_episodes == 25 and result.usable_new_episodes == 25 and result.gpu_enough is True


def test_each_blocker_is_named_and_alone_enough() -> None:
    assert op.assess(**ready_inputs(job_active=True)).blockers == ("TRAINING_ACTIVE",)
    assert op.assess(**ready_inputs(journal_admits=False)).blockers == ("JOURNAL_SOFT_BAND",)
    assert op.assess(**ready_inputs(last_chat_utc=iso(5))).blockers == ("CHAT_ACTIVE",)
    assert op.assess(**ready_inputs(episodes=many(19))).blockers == ("FEW_NEW_EPISODES",)
    several = op.assess(**ready_inputs(job_active=True, last_chat_utc=iso(1)))
    assert not several.ready and set(several.blockers) == {"TRAINING_ACTIVE", "CHAT_ACTIVE"}


def test_only_episodes_after_the_last_training_count_as_new() -> None:
    times = many(10, minutes_ago=2000) + many(25, minutes_ago=100)
    result = op.assess(**ready_inputs(episodes=times, last_training_utc=iso(1000)))
    assert result.new_episodes == 25 and result.unarchived_episodes == 35 and result.ready
    assert 0.6 < result.days_since_training < 0.8
    assert op.assess(**ready_inputs(episodes=times, last_training_utc=iso(50))).blockers == ("FEW_NEW_EPISODES",)


def test_no_chat_yet_is_not_a_blocker_and_the_gpu_is_reported_not_required() -> None:
    result = op.assess(**ready_inputs(last_chat_utc=None, gpu=(9000, 24576)))
    assert result.ready and result.idle_minutes is None and result.gpu_enough is False  # the Human frees the GPU
    assert op.assess(**ready_inputs(gpu=(None, None))).gpu_enough is None


def test_short_replies_repeated_inputs_and_stock_openings_are_not_counted_as_usable() -> None:
    good = many(18)
    short = many(5, minutes_ago=900, chars=16)  # the smoke-test kind: a reply of 16 characters
    repeat = [op.EpisodeFacts(iso(700 + i), 150, "in-same", f"open-r{i}") for i in range(4)]  # the same input four times
    stock = [op.EpisodeFacts(iso(800 + i), 150, f"in-s{i}", "open-stock") for i in range(5)]  # five replies opening alike
    result = op.assess(**ready_inputs(episodes=good + short + repeat + stock))
    assert result.new_episodes == 32
    assert (result.short_new_episodes, result.repeated_new_episodes, result.stock_opening_new_episodes) == (5, 3, 5)
    assert result.usable_new_episodes == 19  # 18 good + the first of the repeated input; the stock-opening five are left out
    assert result.blockers == ("FEW_NEW_EPISODES",) and not result.ready
    assert op.assess(**ready_inputs(episodes=good + short + repeat + stock + many(1, minutes_ago=1500))).ready  # one more usable: 20


def test_which_copy_of_a_repeated_input_stays_does_not_depend_on_the_order_given() -> None:
    older = op.EpisodeFacts(iso(500), 150, "in-same", "open-old")
    newer = op.EpisodeFacts(iso(100), 150, "in-same", "open-new")
    base = many(19)
    forward = op.assess(**ready_inputs(episodes=base + [older, newer]))
    backward = op.assess(**ready_inputs(episodes=base + [newer, older]))
    assert (forward.usable_new_episodes, forward.repeated_new_episodes) == (backward.usable_new_episodes, backward.repeated_new_episodes) == (20, 1)


def test_a_short_reply_is_only_counted_as_short_even_when_its_input_repeats() -> None:
    probe = [op.EpisodeFacts(iso(50 + i), 10, "in-probe", f"open-p{i}") for i in range(3)]
    result = op.assess(**ready_inputs(episodes=many(20) + probe))
    assert (result.short_new_episodes, result.repeated_new_episodes, result.usable_new_episodes) == (3, 0, 20)


def test_a_stock_opening_needs_four_episodes_to_count_as_stock() -> None:
    three = [op.EpisodeFacts(iso(100 + i), 150, f"in-t{i}", "open-three") for i in range(3)]
    result = op.assess(**ready_inputs(episodes=many(20) + three))
    assert result.stock_opening_new_episodes == 0 and result.usable_new_episodes == 23


def test_facts_keep_lengths_and_hashes_never_text() -> None:
    class Record:
        created_at = iso(5)
        user_input = "Private question about the grandmother"
        response = "Private reply " + "x" * 60

    (fact,) = op.facts_from_records([Record()])
    assert fact.response_chars == len(Record.response) and len(fact.input_key) == 16 and len(fact.opening_key) == 16
    assert "Private" not in repr(fact) and "grandmother" not in repr(fact)
    same = op.facts_from_records([type("R", (), {"created_at": iso(1), "user_input": "  PRIVATE question about the grandmother ", "response": "z" * 50})()])
    assert same[0].input_key == fact.input_key  # normalised: case and spaces do not hide a repeat


def test_the_idle_boundary_is_thirty_minutes() -> None:
    assert op.assess(**ready_inputs(last_chat_utc=iso(29))).blockers == ("CHAT_ACTIVE",)
    assert op.assess(**ready_inputs(last_chat_utc=iso(30))).ready


def test_job_facts_are_read_only_and_a_missing_store_means_no_jobs(tmp_path: Path) -> None:
    assert op.read_job_facts(tmp_path / "none.sqlite3") == (None, False, True)
    root = tmp_path / "training"
    root.mkdir(mode=0o700)
    store_path = root / "jobs.sqlite3"
    JobStore(store_path)  # creates the schema
    assert op.read_job_facts(store_path) == (None, False, True)
    # a read-only connection cannot write: the helper does not even try
    connection = sqlite3.connect(f"{store_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        connection.execute("CREATE TABLE x (a)")
        raise AssertionError("a read-only connection wrote")
    except sqlite3.OperationalError:
        pass
    finally:
        connection.close()


def test_a_store_that_exists_but_cannot_be_read_is_unknown_never_no_job(tmp_path: Path) -> None:
    broken = tmp_path / "jobs.sqlite3"
    broken.write_bytes(b"this is not a sqlite database at all" * 20)
    assert op.read_job_facts(broken) == (None, False, False)
    locked = tmp_path / "sub"
    locked.mkdir()
    (locked / "jobs.sqlite3").write_bytes(b"x")
    locked.chmod(0)  # not even traversable
    try:
        assert op.read_job_facts(locked / "jobs.sqlite3") == (None, False, False)
    finally:
        locked.chmod(0o700)
    result = op.assess(**ready_inputs(job_state_known=False))
    assert not result.ready and result.blockers == ("JOB_STATE_UNKNOWN",) and result.job_state_known is False
    assert any("UNKNOWN (the job store could not be read)" in line for line in op.describe(result))


def test_gpu_memory_parses_nvidia_smi_and_tolerates_its_absence() -> None:
    class Done:
        stdout = "9421, 24576\n"

    assert op.gpu_memory(lambda *a, **k: Done(), lambda: "/x/nvidia-smi") == (9421, 24576)

    def missing(*a, **k):  # type: ignore[no-untyped-def]
        raise FileNotFoundError

    assert op.gpu_memory(missing, lambda: "/x/nvidia-smi") == (None, None)

    class Garbage:
        stdout = "not a number\n"

    assert op.gpu_memory(lambda *a, **k: Garbage(), lambda: "/x/nvidia-smi") == (None, None)

    def slow(*a, **k):  # type: ignore[no-untyped-def]
        raise subprocess.TimeoutExpired("nvidia-smi", 3)

    assert op.gpu_memory(slow, lambda: "/x/nvidia-smi") == (None, None)


def test_nvidia_smi_is_found_off_the_services_short_path_and_its_absence_means_unknown() -> None:
    assert op.find_nvidia_smi(lambda name: "/on/path/nvidia-smi", lambda path: False) == "/on/path/nvidia-smi"
    # not on PATH (a service's PATH is short), but in the NixOS system profile
    assert op.find_nvidia_smi(lambda name: None, lambda path: path == "/run/current-system/sw/bin/nvidia-smi") == "/run/current-system/sw/bin/nvidia-smi"
    assert op.find_nvidia_smi(lambda name: None, lambda path: False) is None
    assert op.gpu_memory(lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")), lambda: None) == (None, None)


def test_describe_prints_counts_and_states_never_text() -> None:
    lines = op.describe(op.assess(**ready_inputs(job_active=True)))
    assert lines[0].startswith("training opportunity: not now") and "TRAINING_ACTIVE" in lines[0]
    assert any("new episodes since the last training: 25; usable 25" in line for line in lines)
    assert any("yours:" in line for line in lines)


def test_the_cli_prints_the_opportunity(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(op, "gpu_memory", lambda *a, **k: (20000, 24576))
    cli = Cli(tmp_path, [episode(i) for i in range(1, 9)])
    assert cli("opportunity") == 0
    text = cli.text()
    assert "training opportunity: not now" in text and "FEW_NEW_EPISODES" in text
    assert "new episodes since the last training: 8; usable 0" in text and "8 short replies" in text and "question number" not in text


def test_the_api_route_reports_the_same_and_is_read_only(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import suzka.api.routes.training as route

    monkeypatch.setattr(route, "gpu_memory", lambda *a, **k: (None, None))
    monkeypatch.chdir(tmp_path)  # the default training root is relative to the working directory
    with _client(tmp_path / "api", settings=_settings(tmp_path / "api")) as client:
        body = client.get("/api/training/opportunity").json()
        assert body["ready"] is False and "FEW_NEW_EPISODES" in body["blockers"]
        assert body["min_new_episodes"] == 20 and body["min_idle_minutes"] == 30 and body["training_job_active"] is False
        assert body["job_state_known"] is True and body["gpu_enough"] is None and body["last_training_utc"] is None
        assert not (tmp_path / ".suzka" / "training").exists()  # looking creates no training root and no job store
        assert client.post("/api/training/opportunity").status_code == 405
