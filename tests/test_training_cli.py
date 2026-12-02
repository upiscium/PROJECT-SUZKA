"""R21c-3 (#525): the Human's training CLI, end to end with the fixture backend and a fake memory reader.

Real stores, bundles, runner, registry under tmp_path.  No model, no GPU, no real memory database."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from suzka.config import Settings, load_settings
from suzka.learning import training_cli as cli
from suzka.memory.memory_schema import EpisodicMemoryRecord

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
REVISION = "a" * 40


class FakeMemory:
    def __init__(self, records: list[EpisodicMemoryRecord]) -> None:
        self.records = records

    def unarchived(self) -> list[EpisodicMemoryRecord]:
        return list(self.records)

    def committed(self, episode_id: str) -> EpisodicMemoryRecord | None:
        return next((r for r in self.records if r.id == episode_id), None)


def episode(index: int, *, arousal: float = 0.1, valence: float = 0.0, user: str | None = None) -> EpisodicMemoryRecord:
    return EpisodicMemoryRecord(
        id=f"ep-{index:03d}", user_input=user or f"question number {index} about topic {index}",
        response=f"answer number {index} with detail {index * 7}",
        emotion_arousal=arousal, emotion_valence=valence, created_at=f"2026-12-0{1 + index % 8}T10:00:00+00:00", context_id=f"ctx-{index}",
    )


def settings_for(tmp_path: Path, **journal: object) -> Settings:
    settings = load_settings(CONFIG_PATH)
    return settings.model_copy(update={
        "adapter_registry": settings.adapter_registry.model_copy(update={
            "path": tmp_path / "adapter_registry.json", "eval_result_dir": tmp_path / "eval_results", "eval_sets": [],
        }),
        "event_journal": settings.event_journal.model_copy(update={"path": tmp_path / "journal" / "journal.jsonl", **journal}),
    })


class Cli:
    def __init__(self, tmp_path: Path, records: list[EpisodicMemoryRecord] | None = None, **journal: object) -> None:
        self.tmp = tmp_path
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.root = tmp_path / "training"
        self.settings = settings_for(tmp_path, **journal)
        self.memory = FakeMemory(records if records is not None else [episode(i, arousal=0.9 if i % 3 == 0 else 0.1) for i in range(1, 9)])
        self.lines: list[str] = []

    def __call__(self, *argv: str) -> int:
        return cli.main(["--training-root", str(self.root), *argv], memory_factory=lambda _s: self.memory,
                        settings_loader=lambda _p: self.settings, out=self.lines.append)

    def text(self) -> str:
        return "\n".join(self.lines)

    def adopt(self, ids: list[str]) -> Path:
        path = self.tmp / "adopt.json"
        path.write_text(json.dumps({"schema": 1, "adopted": [{"episode_id": i, "reason": f"worth learning {i}"} for i in ids]}), encoding="utf-8")
        return path

    def bundle(self, ids: list[str] | None = None) -> str:
        ids = ids or [r.id for r in self.memory.records]
        assert self("build-bundle", "--adopt", str(self.adopt(ids)), "--seed", "7", "--revision", REVISION, "--code-version", "abcdef1") == 0
        return next(line.split(": ")[1].split()[0] for line in self.lines if line.startswith(("created", "exists")))


def test_candidates_list_lengths_only_and_mark_the_sleep_rule(tmp_path: Path) -> None:
    c = Cli(tmp_path, [episode(1, arousal=0.9, user="secret-looking private words"), episode(2)])
    assert c("candidates") == 0
    text = c.text()
    assert "secret-looking" not in text and "answer number" not in text
    assert any(line.startswith("* ep-001") for line in c.lines)
    assert any(line.startswith("  ep-002") for line in c.lines)
    assert "2 unarchived committed episodes" in text


def test_show_prints_one_episode_and_refuses_an_unknown_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = Cli(tmp_path)
    assert c("show", "ep-001") == 0
    assert "question number 1" in c.text()
    assert c("show", "nope") == 1
    assert "no committed episode" in capsys.readouterr().err


def test_adoption_template_has_empty_reasons_and_is_never_overwritten(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = Cli(tmp_path)
    out = tmp_path / "t.json"
    assert c("adoption-template", "--out", str(out), "ep-001", "ep-002") == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == {"schema": 1, "adopted": [{"episode_id": "ep-001", "reason": ""}, {"episode_id": "ep-002", "reason": ""}]}
    assert (out.stat().st_mode & 0o077) == 0
    assert c("adoption-template", "--out", str(out), "ep-003") == 1
    assert "never overwritten" in capsys.readouterr().err
    # the untouched template is not an adoption: empty reasons are refused
    assert c("build-bundle", "--adopt", str(out), "--seed", "1", "--revision", REVISION, "--code-version", "abcdef1") == 1
    assert "refused" in capsys.readouterr().err


def test_build_bundle_is_content_addressed_and_repeatable(tmp_path: Path) -> None:
    c = Cli(tmp_path)
    first = c.bundle()
    second = c.bundle()
    assert first == second and first.startswith("bundle-")
    assert any(line.startswith("exists") for line in c.lines)
    assert "adopted 8" in c.text() and "answer number" not in c.text()


def test_build_bundle_refuses_an_unknown_episode_a_bad_revision_and_a_credential(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = Cli(tmp_path)
    assert c("build-bundle", "--adopt", str(c.adopt(["ep-999"])), "--seed", "1", "--revision", REVISION, "--code-version", "abcdef1") == 1
    assert "not a committed episode" in capsys.readouterr().err
    assert c("build-bundle", "--adopt", str(c.adopt(["ep-001"])), "--seed", "1", "--revision", "main", "--code-version", "abcdef1") == 1
    assert "40-hex" in capsys.readouterr().err
    leaky = Cli(tmp_path / "leaky", [episode(1, user="token ghp_" + "A1b2C3d4E5" * 4)])
    assert leaky("build-bundle", "--adopt", str(leaky.adopt(["ep-001"])), "--seed", "1", "--revision", REVISION, "--code-version", "abcdef1") == 1
    assert "refused" in capsys.readouterr().err


def test_request_run_status_and_import_refuses_fixture(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = Cli(tmp_path)
    bundle = c.bundle()
    assert c("request", bundle, "--key", "k1") == 0
    job_id = c.lines[-1].split()[0]
    assert c("request", bundle, "--key", "k1") == 0 and c.lines[-1].split()[0] == job_id  # idempotent
    assert c("run", job_id, "--backend", "fixture", "--cuda-visible-devices", "") == 0
    assert "COMPLETED" in c.text() and "backend fixture" in c.text()
    assert c("status", job_id) == 0 and "COMPLETED" in c.lines[-1]
    # never allow_fixture from this command
    assert c("import", job_id) == 1
    assert "FIXTURE_REFUSED" in capsys.readouterr().err
    assert not list((c.root / "adapters").glob("adapter-*"))
    assert not (c.tmp / "adapter_registry.json").exists() or "adapter-" not in (c.tmp / "adapter_registry.json").read_text(encoding="utf-8")


def test_run_refuses_when_the_journal_is_in_its_soft_band(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = Cli(tmp_path, max_total_bytes=1000, soft_band_bytes=400)
    journal = c.settings.event_journal.path
    journal.parent.mkdir(parents=True)
    journal.write_bytes(b"x" * 601)  # live bytes above max - soft band
    bundle = c.bundle()
    assert c("request", bundle) == 0
    job_id = c.lines[-1].split()[0]
    assert c("run", job_id, "--backend", "fixture") == 1
    assert "ADMISSION_REFUSED" in capsys.readouterr().err
    journal.write_bytes(b"x" * 600)  # exactly at the line: admitted
    assert c("run", job_id, "--backend", "fixture", "--cuda-visible-devices", "") == 0


def test_journal_live_bytes_counts_the_active_file_and_rotated_segments_only(tmp_path: Path) -> None:
    path = tmp_path / "j.jsonl"
    assert cli.journal_live_bytes(path) == 0
    path.write_bytes(b"a" * 10)
    (tmp_path / "j.jsonl.00000001").write_bytes(b"b" * 5)
    (tmp_path / "j.jsonl.00000002").write_bytes(b"c" * 7)
    (tmp_path / "j.jsonl.bak").write_bytes(b"d" * 100)
    (tmp_path / "j.jsonl-archive").mkdir()
    assert cli.journal_live_bytes(path) == 22


def test_admission_gate_without_a_limit_always_admits(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, max_total_bytes=None, soft_band_bytes=0)
    settings.event_journal.path.parent.mkdir(parents=True)
    settings.event_journal.path.write_bytes(b"x" * 10_000)
    assert cli.admission_gate(settings)() is True


def test_status_with_no_jobs_and_a_missing_job(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = Cli(tmp_path)
    assert c("status") == 0 and c.lines[-1] == "no jobs"
    assert c("status", "job-" + "0" * 32) == 1
    assert "refused" in capsys.readouterr().err


def test_a_world_readable_training_root_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = Cli(tmp_path)
    c.root.mkdir(mode=0o755)
    c.root.chmod(0o755)
    assert c("status") == 1
    assert "private" in capsys.readouterr().err


def test_cancel_reports_a_held_runner_lock_and_a_finished_job(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from suzka.learning.training_job_runner import JobRunner

    c = Cli(tmp_path)
    bundle = c.bundle()
    assert c("request", bundle) == 0
    job_id = c.lines[-1].split()[0]
    assert c("run", job_id, "--backend", "fixture", "--cuda-visible-devices", "") == 0
    assert c("cancel", job_id, "--backend", "fixture") == 1  # COMPLETED: nothing to cancel, and no traceback
    assert "not cancelled" in capsys.readouterr().err
    store = cli._store(cli.Paths(c.root, c.root / "bundles", c.root / "jobs", c.root / "adapters", c.root / "jobs.sqlite3"))
    holder = JobRunner(store, c.root / "jobs", c.root / "bundles", lambda *_: None)  # type: ignore[arg-type,return-value]
    try:
        assert c("cancel", job_id, "--backend", "fixture") == 1
        assert "RUNNER_LOCKED" in capsys.readouterr().err
    finally:
        holder.close()
