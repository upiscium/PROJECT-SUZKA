"""R21c-2 (#525): importing a COMPLETED Training Job as a registry candidate, with its provenance.

Real files under tmp_path, the real adapter registry, the fixture worker run in process.  No model, no GPU."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
from typing import Any

import pytest

from suzka.config import Settings, load_settings
from suzka.learning import AdapterRegistry, AdapterStatus
from suzka.learning import qlora_worker as worker
from suzka.learning.safetensors_header import write_minimal
from suzka.learning.training_import import PROVENANCE_NAME, ImportRefusal, adapter_id_for, import_job
from suzka.learning.training_job_store import JobRefusal, JobState, JobStore, Requester
from suzka.learning.training_result import canonical, describe_adapter
from test_qlora_worker import in_directory, make_bundle

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
PREFIX = "base_model.model.model.language_model.layers.0.self_attn.q_proj"


def settings_for(tmp_path: Path) -> Settings:
    settings = load_settings(CONFIG_PATH)
    return settings.model_copy(update={"adapter_registry": settings.adapter_registry.model_copy(update={
        "path": tmp_path / "adapter_registry.json", "eval_result_dir": tmp_path / "eval_results", "eval_sets": [],
    })})


class Lab:
    """A completed (fixture) job on disk: bundle, job directory with adapter and result.json, store row, registry."""

    def __init__(self, tmp_path: Path, *, weights: bytes | None = None, finish: bool = True) -> None:
        self.tmp = tmp_path
        self.bundle_dir, self.manifest = make_bundle(tmp_path / "bundles")
        self.store = JobStore(tmp_path / "training" / "jobs.sqlite3")
        self.registry = AdapterRegistry(settings_for(tmp_path))
        self.adapters = tmp_path / "adapters"
        self.jobs = tmp_path / "jobs"
        self.job = self.store.request(self.manifest["bundle_id"], Requester.HUMAN)
        self.job_dir = self.jobs / self.job.job_id
        self.job_dir.mkdir(parents=True)
        assert in_directory(self.job_dir, lambda: worker.run(
            ["--bundle", str(self.bundle_dir), "--job-id", self.job.job_id, "--backend", "fixture"])) == 0
        if weights is not None:
            self.rewrite_weights(weights)
        if finish:
            self.complete()

    def rewrite_weights(self, weights: bytes) -> None:
        """Replace the weights AND make result.json describe the new file (a consistent job): only the weights checks can object."""

        adapter = self.job_dir / "adapter"
        (adapter / "adapter_model.safetensors").write_bytes(weights)
        data = json.loads((self.job_dir / "result.json").read_bytes())
        files = describe_adapter(adapter)
        data["adapter"] = {"files": files, "total_bytes": sum(item["bytes"] for item in files.values())}
        (self.job_dir / "result.json").write_bytes(canonical(data))

    def complete(self) -> None:
        raw = (self.job_dir / "result.json").read_bytes()
        self.store.transition(self.job.job_id, JobState.RUNNING, "STARTED", runner=(1, 1, "boot"))
        self.store.transition(self.job.job_id, JobState.COMPLETED, "COMPLETED", exit_code=0, result=(hashlib.sha256(raw).hexdigest(), len(raw)))

    def run(self, **kwargs: Any) -> Any:
        return import_job(self.store, self.jobs, self.tmp / "bundles", self.registry, self.adapters, self.job.job_id,
                          allow_fixture=kwargs.pop("allow_fixture", True), **kwargs)


def adapter_dirs(lab: Lab) -> list[str]:
    """The adapters in the root: the root itself (and its lock file) may exist after a refusal, an adapter must not."""

    return sorted(p.name for p in lab.adapters.iterdir() if p.name.startswith("adapter-")) if lab.adapters.exists() else []


def code_of(function: Any, *args: Any, **kwargs: Any) -> str:
    with pytest.raises(ImportRefusal) as caught:
        function(*args, **kwargs)
    return caught.value.code


def test_a_completed_job_becomes_a_candidate_with_its_provenance(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    imported = lab.run()
    assert imported.created is True and imported.adapter_id == adapter_id_for(lab.job.job_id) and imported.adapter_id.startswith("adapter-")
    assert imported.adapter_dir == lab.adapters / imported.adapter_id and imported.bundle_id == lab.manifest["bundle_id"]
    files = sorted(entry.name for entry in imported.adapter_dir.iterdir())
    assert files == sorted(["adapter_config.json", "adapter_model.safetensors", PROVENANCE_NAME])
    assert stat.S_IMODE(lab.adapters.stat().st_mode) == 0o700 and stat.S_IMODE(imported.adapter_dir.stat().st_mode) == 0o700
    assert all(stat.S_IMODE((imported.adapter_dir / name).stat().st_mode) == 0o600 for name in files)
    entry = lab.registry.lookup(imported.adapter_id)
    assert entry is not None and entry.status is AdapterStatus.CANDIDATE  # never evaluated, approved or activated here
    assert entry.path == str(imported.adapter_dir) and entry.base_model == lab.manifest["base_model"]["id"]
    assert entry.dataset_hash == lab.manifest["manifest_sha256"] and entry.dataset_path.endswith("train.jsonl")
    assert entry.notes.startswith("r21 job=" + lab.job.job_id) and "fixture" in entry.notes  # a fixture import says so
    provenance = json.loads((imported.adapter_dir / PROVENANCE_NAME).read_bytes())
    assert provenance["job_id"] == lab.job.job_id and provenance["bundle_id"] == lab.manifest["bundle_id"]
    assert provenance["bundle_manifest_sha256"] == lab.manifest["manifest_sha256"] and provenance["backend"] == "fixture"
    assert provenance["base_model"] == lab.manifest["base_model"] and provenance["seed"] == lab.manifest["seed"]
    assert hashlib.sha256((imported.adapter_dir / PROVENANCE_NAME).read_bytes()).hexdigest() == imported.provenance_sha256
    assert lab.store.get_import(lab.job.job_id) == (imported.adapter_id, imported.provenance_sha256)


def test_importing_twice_is_a_no_op_and_the_registry_keeps_one_entry(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    first = lab.run()
    again = lab.run()
    assert again.created is False and again.adapter_id == first.adapter_id and again.provenance_sha256 == first.provenance_sha256
    assert [entry.adapter_id for entry in lab.registry.list()] == [first.adapter_id]


def test_a_fixture_result_is_refused_unless_the_caller_says_so(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    assert code_of(lab.run, allow_fixture=False) == "FIXTURE_REFUSED"
    assert lab.registry.list() == [] and adapter_dirs(lab) == [] and lab.store.get_import(lab.job.job_id) is None


def test_only_a_completed_job_can_be_imported(tmp_path: Path) -> None:
    queued = Lab(tmp_path / "a", finish=False)
    assert code_of(queued.run) == "JOB_NOT_COMPLETED"
    failed = Lab(tmp_path / "b", finish=False)
    failed.store.transition(failed.job.job_id, JobState.FAILED, "START_FAILED")
    assert code_of(failed.run) == "JOB_NOT_COMPLETED"


def test_a_job_whose_result_changed_after_it_completed_is_refused(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    with (lab.job_dir / "result.json").open("ab") as handle:
        handle.write(b"\n")  # still valid JSON, no longer the file the runner recorded
    assert code_of(lab.run) == "RESULT_CHANGED"


def test_a_bundle_that_no_longer_verifies_or_an_adapter_that_changed_is_refused(tmp_path: Path) -> None:
    lab = Lab(tmp_path / "a")
    train = lab.bundle_dir / "train.jsonl"
    os.chmod(train, 0o600)
    train.write_bytes(train.read_bytes() + b"x\n")
    assert code_of(lab.run) == "BUNDLE_INVALID"
    other = Lab(tmp_path / "b")
    (other.job_dir / "adapter" / "adapter_config.json").write_text("{}")
    assert code_of(other.run) == "ADAPTER_INVALID"
    assert other.registry.list() == []


def lora(rank: int = 16, prefix: str = PREFIX) -> dict[str, Any]:
    return {f"{prefix}.lora_A.weight": ("F32", [rank, 8], b"\x00" * 4 * rank * 8), f"{prefix}.lora_B.weight": ("F32", [8, rank], b"\x00" * 4 * 8 * rank)}


def weights_bytes(directory: Path, tensors: dict[str, Any]) -> bytes:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "w.safetensors"
    write_minimal(path, tensors)
    return path.read_bytes()


def test_the_weights_file_itself_is_checked_even_for_a_consistent_job(tmp_path: Path) -> None:
    sources = {  # name -> (the weights, the code the importer must answer with)
        "garbage": (lambda: b"not a safetensors file at all", "WEIGHTS_INVALID"),
        "wrong-rank": (lambda: weights_bytes(tmp_path / "w1", lora(4)), "WEIGHTS_NOT_LORA"),
        "vision-tensors": (lambda: weights_bytes(tmp_path / "w2", lora(prefix="base_model.model.model.vision_tower.encoder.0.proj")), "WEIGHTS_NOT_LORA"),
        "not-lora": (lambda: weights_bytes(tmp_path / "w3", {"layers.0.weight": ("F32", [2, 2], b"\x00" * 16)}), "WEIGHTS_NOT_LORA"),
    }
    for name, (make, expected) in sources.items():
        lab = Lab(tmp_path / name, weights=make())
        assert code_of(lab.run) == expected, name
        assert lab.registry.list() == [] and adapter_dirs(lab) == [], name  # nothing was copied or registered


def test_a_crash_between_the_steps_is_completed_by_running_the_import_again(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    real_register = lab.registry.register_candidate

    def crash(**_kwargs: Any) -> Any:
        raise RuntimeError("power cut after the copy")

    lab.registry.register_candidate = crash  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        lab.run()
    assert (lab.adapters / adapter_id_for(lab.job.job_id)).is_dir() and lab.registry.list() == []  # copied, not yet registered
    lab.registry.register_candidate = real_register  # type: ignore[method-assign]
    done = lab.run()  # the same call: the directory is checked, the candidate registered, the import recorded
    assert done.created is False and len(lab.registry.list()) == 1 and lab.store.get_import(lab.job.job_id) is not None

    other = Lab(tmp_path / "second")
    real_record = other.store.record_import

    def crash_record(*_args: Any) -> None:
        raise RuntimeError("power cut after the registry")

    other.store.record_import = crash_record  # type: ignore[method-assign, assignment]
    with pytest.raises(RuntimeError):
        other.run()
    assert len(other.registry.list()) == 1 and other.store.get_import(other.job.job_id) is None
    other.store.record_import = real_record  # type: ignore[method-assign]
    assert other.run().created is False and other.store.get_import(other.job.job_id) is not None
    assert len(other.registry.list()) == 1  # not registered twice


def test_a_directory_or_registry_entry_with_other_content_is_never_overwritten(tmp_path: Path) -> None:
    lab = Lab(tmp_path / "a")
    imported = lab.run()
    other = Lab(tmp_path / "b")
    other.adapters.mkdir(mode=0o700)  # mkdir's mode applies to the leaf only: make the private root first
    target = other.adapters / adapter_id_for(other.job.job_id)
    target.mkdir(mode=0o700)
    (target / "adapter_config.json").write_text("{}")
    assert code_of(other.run) == "ADAPTER_EXISTS_DIFFERENT" and (target / "adapter_config.json").read_text() == "{}"
    third = Lab(tmp_path / "c")
    third.registry.register_candidate(adapter_id=adapter_id_for(third.job.job_id), adapter_path="/elsewhere", dataset_path="/d", dataset_hash="x")
    assert code_of(third.run) == "REGISTRY_CONFLICT"
    changed = imported.adapter_dir / PROVENANCE_NAME
    os.chmod(changed, 0o600)
    changed.write_bytes(b"{}\n")
    assert code_of(lab.run) == "IMPORT_RECORD_INCONSISTENT"  # an imported adapter that was altered is noticed, not re-trusted


def test_the_adapters_root_must_be_private_and_not_a_link(tmp_path: Path) -> None:
    lab = Lab(tmp_path / "a")
    lab.adapters.mkdir(mode=0o755)
    os.chmod(lab.adapters, 0o755)
    assert code_of(lab.run) == "ROOT_INVALID"
    other = Lab(tmp_path / "b")
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    other.adapters.symlink_to(real)
    assert code_of(other.run) == "ROOT_INVALID"


def test_the_job_store_records_an_import_once_and_only_for_a_completed_job(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    adapter = adapter_id_for(lab.job.job_id)
    lab.store.record_import(lab.job.job_id, adapter, "a" * 64)
    lab.store.record_import(lab.job.job_id, adapter, "a" * 64)  # the same values again: a no-op
    with pytest.raises(JobRefusal) as caught:
        lab.store.record_import(lab.job.job_id, adapter, "b" * 64)
    assert caught.value.code == "IMPORT_CONFLICT"
    queued = lab.store.request(lab.manifest["bundle_id"], Requester.HUMAN)
    with pytest.raises(JobRefusal) as caught:
        lab.store.record_import(queued.job_id, "adapter-" + "9" * 32, "c" * 64)
    assert caught.value.code == "JOB_NOT_COMPLETED"
    with pytest.raises(JobRefusal) as caught:
        lab.store.record_import(lab.job.job_id, "../x", "a" * 64)
    assert caught.value.code == "REQUEST_INVALID"
    for sql in ("UPDATE job_imports SET adapter_id = 'adapter-" + "1" * 32 + "'", "DELETE FROM job_imports",
                "INSERT INTO job_imports VALUES ('job-" + "5" * 32 + "', 'adapter-" + "2" * 32 + "', '" + "d" * 64 + "', 't')"):
        connection = sqlite3.connect(lab.store.path, isolation_level=None)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with pytest.raises(sqlite3.DatabaseError):
                connection.execute(sql)
        finally:
            connection.close()


def test_a_version_one_job_store_is_migrated_and_keeps_its_jobs(tmp_path: Path) -> None:
    path = tmp_path / "training" / "jobs.sqlite3"
    store = JobStore(path)
    job = store.request("bundle-" + "a" * 32, Requester.HUMAN)
    connection = sqlite3.connect(path, isolation_level=None)
    for statement in ("DROP TRIGGER job_imports_no_update", "DROP TRIGGER job_imports_no_delete", "DROP TRIGGER job_imports_only_completed",
                      "DROP TABLE job_imports", "PRAGMA user_version = 1"):
        connection.execute(statement)  # what a store made by 21b looked like
    connection.close()
    migrated = JobStore(path)
    assert migrated.get(job.job_id).state is JobState.QUEUED and migrated.get_import(job.job_id) is None
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == 2


def test_the_registry_is_written_whole_or_not_at_all(tmp_path: Path) -> None:
    registry = AdapterRegistry(settings_for(tmp_path))
    registry.register_candidate(adapter_id="adapter-a", adapter_path=tmp_path / "a", dataset_path=tmp_path / "d", dataset_hash="h")
    before = registry.path.read_bytes()
    real = os.replace

    def fail(*_a: Any) -> None:
        raise OSError("disk gone")

    os.replace = fail  # type: ignore[assignment]
    try:
        with pytest.raises(OSError):
            registry.register_candidate(adapter_id="adapter-b", adapter_path=tmp_path / "b", dataset_path=tmp_path / "d", dataset_hash="h")
    finally:
        os.replace = real  # type: ignore[assignment]
    assert registry.path.read_bytes() == before  # the old registry is intact
    assert [item.name for item in tmp_path.iterdir() if item.name.endswith(".tmp")] == []  # and no temporary file is left
    assert [e.adapter_id for e in registry.list()] == ["adapter-a"]


# --------------------------------------------------------------- review follow-up (PR #530)


def test_the_weights_are_checked_on_the_copy_that_is_put_in_place(tmp_path: Path) -> None:
    import suzka.learning.training_import as module

    lab = Lab(tmp_path)
    seen: list[Path] = []
    original = module.read_header

    def spy(path: Path) -> Any:
        seen.append(path)
        return original(path)

    module.read_header = spy  # type: ignore[assignment]
    try:
        lab.run()
    finally:
        module.read_header = original  # type: ignore[assignment]
    assert len(seen) == 2 and seen[0].is_relative_to(lab.jobs)  # early, on the source
    assert seen[1].is_relative_to(lab.adapters) and seen[1].parent.name.startswith(".tmp-")  # authoritatively, on the copy


def test_an_import_already_recorded_is_answered_without_the_job_directory_or_the_bundle(tmp_path: Path) -> None:
    import shutil

    lab = Lab(tmp_path)
    first = lab.run()
    shutil.rmtree(lab.jobs)  # the job directory and the bundle were cleaned up after the import
    for entry in (lab.tmp / "bundles").rglob("*"):
        os.chmod(entry, 0o700)
    shutil.rmtree(lab.tmp / "bundles")
    again = lab.run()
    assert again.created is False and again.adapter_id == first.adapter_id and again.provenance_sha256 == first.provenance_sha256
    (first.adapter_dir / "adapter_config.json").write_text("{}")  # an imported adapter altered afterwards is noticed
    assert code_of(lab.run) == "IMPORT_RECORD_INCONSISTENT"


def test_a_recorded_import_whose_registry_entry_or_provenance_is_gone_is_refused(tmp_path: Path) -> None:
    lab = Lab(tmp_path / "a")
    imported = lab.run()
    os.chmod(imported.adapter_dir / PROVENANCE_NAME, 0o600)
    (imported.adapter_dir / PROVENANCE_NAME).write_bytes(b"{}\n")
    assert code_of(lab.run) == "IMPORT_RECORD_INCONSISTENT"
    other = Lab(tmp_path / "b")
    other.run()
    other.registry.path.write_text(json.dumps({"adapters": []}))  # the registry lost the entry
    assert code_of(other.run) == "IMPORT_RECORD_INCONSISTENT"


def test_the_temporary_directory_of_a_crashed_import_is_removed_by_the_next_one(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    lab.adapters.mkdir(mode=0o700)
    stale = lab.adapters / f".tmp-{adapter_id_for(lab.job.job_id)}-{'0' * 32}"  # left by another process
    stale.mkdir(mode=0o700)
    (stale / "adapter_model.safetensors").write_bytes(b"x" * 1000)
    lab.run()
    assert not stale.exists() and sorted(p.name for p in lab.adapters.iterdir() if p.name.startswith(".tmp-")) == []


def test_a_relative_adapters_root_is_stored_as_an_absolute_path(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    previous = os.getcwd()
    os.chdir(tmp_path)
    try:
        imported = import_job(lab.store, lab.jobs, tmp_path / "bundles", lab.registry, Path("rel-adapters"), lab.job.job_id, allow_fixture=True)
    finally:
        os.chdir(previous)
    entry = lab.registry.lookup(imported.adapter_id)
    assert entry is not None and Path(entry.path).is_absolute() and entry.path == str(tmp_path / "rel-adapters" / imported.adapter_id)


def test_the_import_lock_times_out_and_never_leaks_a_descriptor(tmp_path: Path) -> None:
    import fcntl

    import suzka.learning.training_import as module

    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    holder = os.open(root / ".import.lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(holder, fcntl.LOCK_EX)
    previous = module._lock.TIMEOUT_S  # noqa: SLF001
    module._lock.TIMEOUT_S = 0.3  # type: ignore[misc]  # noqa: SLF001
    try:
        before = len(os.listdir("/proc/self/fd"))
        with pytest.raises(ImportRefusal) as caught:
            module._lock(root).__enter__()  # noqa: SLF001
        assert caught.value.code == "IMPORT_BUSY" and len(os.listdir("/proc/self/fd")) == before
    finally:
        module._lock.TIMEOUT_S = previous  # type: ignore[misc]  # noqa: SLF001
        os.close(holder)


def test_the_registry_keeps_its_permissions_is_written_through_a_link_and_survives_threads(tmp_path: Path) -> None:
    import threading

    registry = AdapterRegistry(settings_for(tmp_path))
    registry.register_candidate(adapter_id="adapter-a", adapter_path=tmp_path / "a", dataset_path=tmp_path / "d", dataset_hash="h")
    os.chmod(registry.path, 0o640)
    registry.register_candidate(adapter_id="adapter-b", adapter_path=tmp_path / "b", dataset_path=tmp_path / "d", dataset_hash="h")
    assert stat.S_IMODE(registry.path.stat().st_mode) == 0o640  # an operator's chmod is kept
    real = tmp_path / "real-registry.json"
    registry.path.rename(real)
    registry.path.symlink_to(real)
    registry.register_candidate(adapter_id="adapter-c", adapter_path=tmp_path / "c", dataset_path=tmp_path / "d", dataset_hash="h")
    assert registry.path.is_symlink() and len(json.loads(real.read_text())["adapters"]) == 3  # written THROUGH the link, as before
    errors: list[BaseException] = []
    entries = registry.list()

    def write() -> None:
        try:
            for _ in range(20):
                registry._write(entries)  # noqa: SLF001
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=write) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and len(registry.list()) == 3  # each thread has its own temporary file: no collision, a valid file
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []
