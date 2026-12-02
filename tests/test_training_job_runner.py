"""R21b (#525): run, cancel and reconcile Training Jobs as supervised child processes.

Real child processes (small ``python -c`` scripts), real process groups, a real bundle under tmp_path.  No model, no GPU."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import pytest

from suzka.learning.training_bundle import BundleSpec, build_bundle, write_bundle
from suzka.learning.training_governance import Adoption, CandidateRecord, govern
from suzka.learning.training_job_runner import JobCommand, JobRunner, boot_id, process_start_ticks
from suzka.learning.training_job_store import JobRefusal, JobState, JobStore, Requester, TrainingJob

REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
WAIT = 20.0


def make_bundle(root: Path) -> str:
    candidates = [
        CandidateRecord(f"episode-{i:03d}", "context-0", f"{i}番目: 川沿いを散歩しました。", f"{i}番目ですね。", {}) for i in range(10)
    ]
    split, not_adopted = govern(candidates, [Adoption(c.episode_id, "Human adopted") for c in candidates], seed=3)
    spec = BundleSpec("google/gemma-4-12B-it", REVISION, 3, {"r": 16, "max_steps": 20}, "6ae06ad")
    bundle = build_bundle(split, spec, not_adopted=not_adopted)
    write_bundle(root, bundle)
    return bundle.bundle_id


def python_command(source: str) -> JobCommand:
    return JobCommand([sys.executable, "-I", "-c", source], {"PATH": os.environ.get("PATH", "")})


class Fixture:
    def __init__(self, tmp_path: Path, source: str = "pass", *, grace_s: float = 1.0) -> None:
        self.tmp = tmp_path
        self.bundle_root = tmp_path / "bundles"
        self.bundle_id = make_bundle(self.bundle_root)
        self.store = JobStore(tmp_path / "training" / "jobs.sqlite3")
        self.calls: list[str] = []
        self.source = source
        self.runner = self.new_runner(grace_s)

    def new_runner(self, grace_s: float = 1.0) -> JobRunner:
        return JobRunner(self.store, self.tmp / "jobs", self.bundle_root, self.command_for, grace_s=grace_s)

    def command_for(self, job: TrainingJob, bundle_dir: Path, job_dir: Path) -> JobCommand:
        assert bundle_dir.name == job.bundle_id and job_dir.name == job.job_id
        self.calls.append(job.job_id)
        return python_command(self.source)

    def queued(self) -> TrainingJob:
        return self.store.request(self.bundle_id, Requester.HUMAN)


def code_of(function: Any, *args: Any, **kwargs: Any) -> str:
    with pytest.raises(JobRefusal) as caught:
        function(*args, **kwargs)
    return caught.value.code


def alive(pid: int) -> bool:
    return process_start_ticks(pid) is not None


def wait_for(path: Path) -> None:
    deadline = time.monotonic() + WAIT
    while not path.exists():
        assert time.monotonic() < deadline, f"{path.name} never appeared"
        time.sleep(0.02)


RESULT = "open('result.json', 'w').write('{\"schema\": 1}')"


def test_a_job_with_a_result_and_exit_zero_completes_and_the_result_is_attributed(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, RESULT)
    job = fx.queued()
    running = fx.runner.start(job.job_id)
    assert running.state is JobState.RUNNING and running.runner_pid is not None and running.runner_boot_id == boot_id()
    done = fx.runner.wait(job.job_id, WAIT)
    assert done.state is JobState.COMPLETED and done.exit_code == 0 and done.result_bytes == len('{"schema": 1}')
    assert done.result_sha256 is not None and len(done.result_sha256) == 64
    assert [e[1] for e in fx.store.events(job.job_id)] == ["QUEUED", "RUNNING", "COMPLETED"]
    assert (tmp_path / "jobs" / job.job_id / "result.json").read_bytes() == b'{"schema": 1}'


def test_the_job_directory_and_its_logs_are_private(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, RESULT)
    job = fx.queued()
    fx.runner.start(job.job_id)
    fx.runner.wait(job.job_id, WAIT)
    directory = tmp_path / "jobs" / job.job_id
    assert directory.stat().st_mode & 0o777 == 0o700 and (tmp_path / "jobs").stat().st_mode & 0o777 == 0o700
    for name in ("stdout.log", "stderr.log"):
        assert (directory / name).stat().st_mode & 0o777 == 0o600


def test_a_nonzero_exit_a_missing_result_and_an_unusable_result_all_fail(tmp_path: Path) -> None:
    cases = {
        "EXIT_NONZERO": "import sys; sys.exit(3)",
        "NO_RESULT": "pass",
        "RESULT_INVALID": "import os; os.symlink('/etc/hostname', 'result.json')",
    }
    for reason, source in cases.items():
        fx = Fixture(tmp_path / reason, source)
        job = fx.queued()
        fx.runner.start(job.job_id)
        done = fx.runner.wait(job.job_id, WAIT)
        assert done.state is JobState.FAILED and done.reason == reason, reason
    big = Fixture(tmp_path / "big", "open('result.json', 'wb').write(b'x' * 70000)")
    job = big.queued()
    big.runner.start(job.job_id)
    assert big.runner.wait(job.job_id, WAIT).reason == "RESULT_INVALID"


def test_a_nonzero_exit_records_the_code(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, "import sys; sys.exit(3)")
    job = fx.queued()
    fx.runner.start(job.job_id)
    assert fx.runner.wait(job.job_id, WAIT).exit_code == 3


def test_a_bundle_that_does_not_verify_never_spawns_anything(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, RESULT)
    train = fx.bundle_root / fx.bundle_id / "train.jsonl"
    os.chmod(train, 0o600)
    train.write_bytes(train.read_bytes() + b"\n")
    job = fx.queued()
    failed = fx.runner.start(job.job_id)
    assert failed.state is JobState.FAILED and failed.reason == "BUNDLE_INVALID"
    assert fx.calls == [] and not (tmp_path / "jobs" / job.job_id).exists()  # no command, no directory
    missing = fx.store.request("bundle-" + "0" * 32, Requester.HUMAN)
    assert fx.runner.start(missing.job_id).reason == "BUNDLE_INVALID"


def test_a_command_that_cannot_be_started_fails_the_job(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    fx.runner.command_for = lambda *_a: JobCommand(["/nonexistent/binary"], {})
    job = fx.queued()
    failed = fx.runner.start(job.job_id)
    assert failed.state is JobState.FAILED and failed.reason == "START_FAILED"


def test_only_one_job_runs_at_a_time_and_a_job_starts_only_from_queued(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, "import time; time.sleep(60)")
    first, second = fx.queued(), fx.queued()
    fx.runner.start(first.job_id)
    assert code_of(fx.runner.start, second.job_id) == "WORKER_BUSY"
    assert code_of(fx.runner.start, first.job_id) == "STATE_CONFLICT"
    fx.runner.cancel(first.job_id)
    fx.source = RESULT
    assert fx.runner.start(second.job_id).state is JobState.RUNNING  # the worker is free again
    fx.runner.wait(second.job_id, WAIT)


def test_cancelling_a_queued_job_never_starts_it(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, RESULT)
    job = fx.queued()
    cancelled = fx.runner.cancel(job.job_id)
    assert cancelled.state is JobState.CANCELLED and cancelled.reason == "CANCELLED_BEFORE_START"
    assert fx.calls == [] and code_of(fx.runner.start, job.job_id) == "STATE_CONFLICT"


def test_cancelling_a_running_job_stops_the_whole_process_group(tmp_path: Path) -> None:
    source = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)'])\n"
        "open('grandchild.pid', 'w').write(str(p.pid))\n"
        "open('ready', 'w').write('1')\n"
        "time.sleep(60)\n"
    )
    fx = Fixture(tmp_path, source)
    job = fx.queued()
    running = fx.runner.start(job.job_id)
    directory = tmp_path / "jobs" / job.job_id
    wait_for(directory / "ready")
    grandchild = int((directory / "grandchild.pid").read_text())
    assert running.runner_pid is not None and alive(running.runner_pid) and alive(grandchild)
    cancelled = fx.runner.cancel(job.job_id)
    assert cancelled.state is JobState.CANCELLED and cancelled.reason == "CANCELLED"
    assert [e[1] for e in fx.store.events(job.job_id)] == ["QUEUED", "RUNNING", "CANCEL_REQUESTED", "CANCELLED"]
    deadline = time.monotonic() + WAIT
    while alive(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive(running.runner_pid) and not alive(grandchild)  # the whole tree is gone, the GPU is free
    assert code_of(fx.runner.cancel, job.job_id) == "ALREADY_TERMINAL"


def test_a_child_that_ignores_sigterm_is_killed_after_the_grace_period(tmp_path: Path) -> None:
    source = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nopen('ready', 'w').write('1')\ntime.sleep(60)\n"
    fx = Fixture(tmp_path, source, grace_s=0.5)
    job = fx.queued()
    running = fx.runner.start(job.job_id)
    wait_for(tmp_path / "jobs" / job.job_id / "ready")
    started = time.monotonic()
    cancelled = fx.runner.cancel(job.job_id)
    assert cancelled.state is JobState.CANCELLED and 0.4 <= time.monotonic() - started < 15.0
    assert running.runner_pid is not None and not alive(running.runner_pid)


def test_a_finished_job_cannot_be_cancelled_and_stays_as_it_ended(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, RESULT)
    job = fx.queued()
    fx.runner.start(job.job_id)
    fx.runner.wait(job.job_id, WAIT)
    assert code_of(fx.runner.cancel, job.job_id) == "ALREADY_TERMINAL"
    assert fx.store.get(job.job_id).state is JobState.COMPLETED


def test_reconcile_stops_a_child_left_by_an_earlier_process_and_fails_the_job(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, "import time; open('ready', 'w').write('1'); time.sleep(60)")
    job = fx.queued()
    running = fx.runner.start(job.job_id)
    wait_for(tmp_path / "jobs" / job.job_id / "ready")
    assert running.runner_pid is not None and alive(running.runner_pid)
    old_handle = fx.runner._children[job.job_id]  # noqa: SLF001 - the old process's Popen: to see HOW the child ended
    assert code_of(fx.new_runner) == "RUNNER_LOCKED"  # the old runner still owns the root: no second supervisor
    fx.runner.close()  # the old process dies: its lock goes away, its child keeps running
    successor = fx.new_runner(grace_s=0.5)  # a "restart": a new runner with no memory of the child
    ended = successor.reconcile()
    assert [(j.job_id, j.state, j.reason) for j in ended] == [(job.job_id, JobState.FAILED, "INTERRUPTED_RESTART")]
    assert old_handle.wait(timeout=WAIT) in (-signal.SIGTERM, -signal.SIGKILL)  # it really was signalled, then reaped
    assert not alive(running.runner_pid)


def test_reconcile_never_signals_a_process_that_only_reuses_the_pid_or_the_boot_id(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    mine = os.getpid()
    ticks = process_start_ticks(mine)
    assert ticks is not None
    cases = [
        (mine, ticks + 1, boot_id()),  # the pid is alive but it is another process (wrong start time)
        (mine, ticks, "00000000-0000-0000-0000-000000000000"),  # another boot
        (999_999_999, 5, boot_id()),  # no such process
        (0, 0, boot_id()),
        (1, 1, boot_id()),  # init is never signalled
    ]
    for index, runner in enumerate(cases):
        store = JobStore(tmp_path / f"r{index}.sqlite3")
        job = store.request(fx.bundle_id, Requester.HUMAN)
        store.transition(job.job_id, JobState.RUNNING, "STARTED", runner=runner)
        ended = JobRunner(store, tmp_path / f"jobs{index}", fx.bundle_root, fx.command_for, grace_s=0.2).reconcile()
        assert [(j.state, j.reason) for j in ended] == [(JobState.FAILED, "INTERRUPTED")], runner
    assert alive(mine) and alive(1)  # still here: nothing was signalled


def test_reconcile_finishes_a_cancel_that_was_pending_and_leaves_terminal_jobs_alone(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    pending = fx.queued()
    fx.store.transition(pending.job_id, JobState.RUNNING, "STARTED", runner=(999_999_999, 5, boot_id()))
    fx.store.transition(pending.job_id, JobState.CANCEL_REQUESTED, "CANCEL_REQUESTED")
    done = fx.queued()
    fx.store.transition(done.job_id, JobState.CANCELLED, "CANCELLED_BEFORE_START")
    ended = fx.runner.reconcile()
    assert [(j.job_id, j.state, j.reason) for j in ended] == [(pending.job_id, JobState.CANCELLED, "CANCELLED")]
    assert fx.store.get(done.job_id).state is JobState.CANCELLED
    assert fx.runner.reconcile() == []  # nothing left to resolve: idempotent


def test_a_restarted_system_is_free_to_run_the_next_job(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, "import time; time.sleep(60)")
    stuck = fx.queued()
    fx.store.transition(stuck.job_id, JobState.RUNNING, "STARTED", runner=(999_999_999, 5, boot_id()))
    nxt = fx.queued()
    assert code_of(fx.runner.start, nxt.job_id) == "WORKER_BUSY"  # the stale RUNNING row blocks the worker...
    fx.runner.reconcile()  # ...until the startup reconcile resolves it
    fx.source = RESULT
    assert fx.runner.start(nxt.job_id).state is JobState.RUNNING
    assert fx.runner.wait(nxt.job_id, WAIT).state is JobState.COMPLETED


def test_directories_no_job_names_are_reported_not_deleted(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, RESULT)
    job = fx.queued()
    fx.runner.start(job.job_id)
    fx.runner.wait(job.job_id, WAIT)
    (tmp_path / "jobs" / ("job-" + "f" * 32)).mkdir()
    assert fx.runner.orphan_directories() == ["job-" + "f" * 32]
    assert (tmp_path / "jobs" / ("job-" + "f" * 32)).is_dir()  # reported only


def test_a_symlinked_jobs_root_is_refused(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(JobRefusal) as caught:
        JobRunner(fx.store, link, fx.bundle_root, fx.command_for)
    assert caught.value.code == "ROOT_INVALID"


def test_a_closed_admission_gate_refuses_a_new_job_but_never_stops_a_running_one(tmp_path: Path) -> None:
    gate = {"open": True}
    fx = Fixture(tmp_path, "import time; time.sleep(60)")
    fx.runner.close()
    fx.runner = JobRunner(fx.store, tmp_path / "jobs", fx.bundle_root, fx.command_for, grace_s=1.0, admission=lambda: gate["open"])
    first, second = fx.queued(), fx.queued()
    fx.runner.start(first.job_id)
    gate["open"] = False  # the soft band
    assert code_of(fx.runner.start, second.job_id) == "ADMISSION_REFUSED"
    assert fx.store.get(second.job_id).state is JobState.QUEUED  # refused, not failed: it can start later
    assert fx.runner.poll(first.job_id).state is JobState.RUNNING  # the running job is not interrupted
    fx.runner.cancel(first.job_id)
    gate["open"] = True
    fx.source = RESULT
    assert fx.runner.start(second.job_id).state is JobState.RUNNING
    fx.runner.wait(second.job_id, WAIT)


# --------------------------------------------------------------------- review follow-up (PR #528)


def test_a_second_runner_on_the_same_root_is_refused_until_the_first_closes(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    assert code_of(fx.new_runner) == "RUNNER_LOCKED"
    fx.runner.close()
    fx.runner.close()  # closing twice is harmless
    fx.new_runner().close()


def test_the_signalling_guards_never_touch_init_this_process_or_a_non_leader(tmp_path: Path) -> None:
    JobRunner._terminate(1, force=True)  # noqa: SLF001
    JobRunner._terminate(0, force=True)  # noqa: SLF001
    JobRunner._terminate(os.getpid(), force=True)  # noqa: SLF001 - this very process: a no-op, the test goes on
    child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(30)"])  # NOT a group leader (same group as us)
    try:
        JobRunner._terminate(child.pid, force=True)  # noqa: SLF001
        time.sleep(0.2)
        assert child.poll() is None  # it was not signalled: its pid does not lead its own group
    finally:
        child.kill()
        child.wait()


def test_a_row_naming_this_very_process_is_resolved_without_signalling_it(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    mine = os.getpid()
    store = JobStore(tmp_path / "self.sqlite3")
    job = store.request(fx.bundle_id, Requester.HUMAN)
    store.transition(job.job_id, JobState.RUNNING, "STARTED", runner=(mine, process_start_ticks(mine) or 1, boot_id()))
    runner = JobRunner(store, tmp_path / "jobs-self", fx.bundle_root, fx.command_for, grace_s=0.2)
    ended = runner.reconcile()  # the identity matches (it IS this process), so it is "found" -- and must not be signalled
    assert [(j.state, j.reason) for j in ended] == [(JobState.FAILED, "INTERRUPTED_RESTART")]
    assert alive(mine)


def test_a_row_with_start_ticks_zero_is_never_trusted_even_if_the_pid_is_alive(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    bystander = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        store = JobStore(tmp_path / "zero.sqlite3")
        job = store.request(fx.bundle_id, Requester.HUMAN)
        store.transition(job.job_id, JobState.RUNNING, "STARTED", runner=(bystander.pid, 0, boot_id()))
        ended = JobRunner(store, tmp_path / "jobs-zero", fx.bundle_root, fx.command_for, grace_s=0.2).reconcile()
        assert [(j.state, j.reason) for j in ended] == [(JobState.FAILED, "INTERRUPTED")]
        assert bystander.poll() is None  # alive: a start time of 0 is never an identity
        init_row = store.request(fx.bundle_id, Requester.HUMAN)
        store.transition(init_row.job_id, JobState.RUNNING, "STARTED", runner=(1, process_start_ticks(1) or 1, boot_id()))
        again = JobRunner(store, tmp_path / "jobs-zero2", fx.bundle_root, fx.command_for, grace_s=0.2).reconcile()
        assert [(j.state, j.reason) for j in again] == [(JobState.FAILED, "INTERRUPTED")]  # pid 1 is never ours
        assert alive(1)
    finally:
        os.killpg(bystander.pid, signal.SIGKILL)
        bystander.wait()


def test_a_grandchild_that_ignores_sigterm_dies_with_the_cancel(tmp_path: Path) -> None:
    source = (
        "import subprocess, sys, time\n"
        "code = 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); open(\"gc.ready\", \"w\").write(\"1\"); time.sleep(60)'\n"
        "p = subprocess.Popen([sys.executable, '-I', '-c', code])\n"
        "open('grandchild.pid', 'w').write(str(p.pid))\n"
        "open('ready', 'w').write('1')\n"
        "time.sleep(60)\n"  # the leader dies of SIGTERM at once; the grandchild ignores it
    )
    fx = Fixture(tmp_path, source, grace_s=1.0)
    job = fx.queued()
    fx.runner.start(job.job_id)
    directory = tmp_path / "jobs" / job.job_id
    wait_for(directory / "ready")
    wait_for(directory / "gc.ready")
    grandchild = int((directory / "grandchild.pid").read_text())
    assert alive(grandchild)
    assert fx.runner.cancel(job.job_id).state is JobState.CANCELLED
    deadline = time.monotonic() + WAIT
    while alive(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive(grandchild)  # the group got a SIGKILL even though the leader had already gone


def test_a_result_that_is_a_fifo_is_invalid_and_never_blocks(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, "import os; os.mkfifo('result.json')")
    job = fx.queued()
    fx.runner.start(job.job_id)
    done = fx.runner.wait(job.job_id, WAIT)
    assert done.state is JobState.FAILED and done.reason == "RESULT_INVALID"


def test_every_way_of_failing_to_start_ends_the_job_failed_not_stuck(tmp_path: Path) -> None:
    fx = Fixture(tmp_path)
    boom = fx.queued()
    fx.runner.command_for = lambda *_a: (_ for _ in ()).throw(RuntimeError("backend bug"))
    assert fx.runner.start(boom.job_id).reason == "START_FAILED"
    fx.runner.command_for = fx.command_for
    taken = fx.queued()
    (tmp_path / "jobs" / taken.job_id).mkdir()  # the directory already exists
    assert fx.runner.start(taken.job_id).reason == "START_FAILED"
    after = fx.queued()
    fx.source = RESULT
    assert fx.runner.start(after.job_id).state is JobState.RUNNING  # nothing is stuck: the worker is free
    fx.runner.wait(after.job_id, WAIT)


def test_a_failed_finalise_is_retried_by_the_next_poll(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, RESULT)
    job = fx.queued()
    fx.runner.start(job.job_id)
    original = fx.runner._finalise  # noqa: SLF001
    calls: list[int] = []

    def flaky(running: TrainingJob, code: int) -> TrainingJob:
        calls.append(code)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        return original(running, code)

    fx.runner._finalise = flaky  # type: ignore[method-assign]  # noqa: SLF001
    deadline = time.monotonic() + WAIT
    with pytest.raises(RuntimeError):
        while time.monotonic() < deadline:
            fx.runner.poll(job.job_id)
            time.sleep(0.05)
    assert fx.store.get(job.job_id).state is JobState.RUNNING and job.job_id in fx.runner._children  # noqa: SLF001
    assert fx.runner.poll(job.job_id).state is JobState.COMPLETED  # the child was not forgotten: the retry finalises it


def test_threads_alive_lists_the_running_children_for_the_termination_proof(tmp_path: Path) -> None:
    fx = Fixture(tmp_path, "import time; open('ready', 'w').write('1'); time.sleep(60)")
    assert fx.runner.threads_alive() == ()
    job = fx.queued()
    fx.runner.start(job.job_id)
    wait_for(tmp_path / "jobs" / job.job_id / "ready")
    assert fx.runner.threads_alive() == (f"training-job:{job.job_id}",)
    fx.runner.cancel(job.job_id)
    assert fx.runner.threads_alive() == ()  # stopped: the proof can pass
