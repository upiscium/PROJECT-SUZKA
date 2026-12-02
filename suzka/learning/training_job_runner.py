"""R21 (#525, unit 21b): run, cancel and reconcile Training Jobs as supervised child processes.

The runner executes a QUEUED job by starting a command (supplied by the backend; the real QLoRA command is 21c) in
its OWN session and process group, so a cancel can stop the whole tree, a crash of this process does not leave the
job's state unknown, and the GPU is freed by the child's exit (the process boundary is the VRAM boundary, #271 / #272).

* **start**: asks the admission gate first (the Journal's soft band refuses a NEW job: ``ADMISSION_REFUSED``, the job
  stays QUEUED, and a job that is already running is never interrupted by the gate), then verifies the bundle (``verify_bundle``); a bundle that fails never spawns anything (the job is
  FAILED ``BUNDLE_INVALID``).  The job directory is private (0700); the child's stdout / stderr go to files in it.
* **poll / wait**: when the child has exited, the job is finalised once: ``COMPLETED`` only for exit 0 AND a result
  file (``result.json``, a regular file of at most 64 KiB, whose digest is recorded); else ``FAILED``.  A job whose
  cancel was requested ends ``CANCELLED`` whatever the exit code.
* **cancel**: QUEUED -> CANCELLED at once; RUNNING -> CANCEL_REQUESTED, SIGTERM to the process group, SIGKILL after
  a grace period, then CANCELLED.  A job that already ended is refused (``ALREADY_TERMINAL``): nothing is undone.
* **reconcile** (run at startup): every RUNNING / CANCEL_REQUESTED job from an earlier process is resolved.  The
  child's identity is the pid AND its start time AND the boot id, so a reused pid is never mistaken for the child
  and an unrelated process is never signalled.  A child that is gone ends FAILED ``INTERRUPTED`` (or CANCELLED if a
  cancel was pending).  A child still alive without a supervisor is stopped and ends FAILED ``INTERRUPTED_RESTART``:
  its result cannot be attributed without an owner, and a retry is a new job.  Directories under the jobs root that
  no job row names are only reported, never deleted.

Linux only (``/proc``).  No model, no GPU, no owner state, no record text: logs are the command's own business.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Final

from suzka.learning.training_bundle import BundleRefusal, verify_bundle
from suzka.learning.training_job_store import (
    ACTIVE,
    MAX_RESULT_BYTES,
    TERMINAL,
    JobRefusal,
    JobState,
    JobStore,
    TrainingJob,
)

RESULT_NAME: Final = "result.json"
BOOT_ID_PATH: Final = Path("/proc/sys/kernel/random/boot_id")
DEFAULT_GRACE_S: Final = 10.0


@dataclass(frozen=True, slots=True)
class JobCommand:
    """What the backend wants run: an argv (no shell) and the child's whole environment."""

    argv: Sequence[str]
    env: Mapping[str, str]


CommandFor = Callable[[TrainingJob, Path, Path], JobCommand]  # (job, verified bundle directory, job directory) -> command


def boot_id() -> str:
    return BOOT_ID_PATH.read_text(encoding="ascii").strip()


def process_start_ticks(pid: int) -> int | None:
    """The process's start time in clock ticks since boot (field 22 of ``/proc/<pid>/stat``), or None if it is gone
    (or only a zombie)."""

    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    try:
        # the command name is in parentheses and may contain spaces: fields after the LAST ')' are the rest
        fields = stat_text.rsplit(")", 1)[1].split()
        if fields[0] in ("Z", "X"):  # a zombie or dead process is not running: it holds nothing and is not "alive"
            return None
        return int(fields[19])  # field 22 of the line: fields[0] is field 3 (the state), so index 22 - 3 = 19
    except (IndexError, ValueError):
        return None


class JobRunner:
    def __init__(
        self, store: JobStore, jobs_root: Path, bundle_root: Path, command_for: CommandFor, *, grace_s: float = DEFAULT_GRACE_S,
        admission: Callable[[], bool] | None = None,
    ) -> None:
        if jobs_root.is_symlink():
            raise JobRefusal("ROOT_INVALID", "the jobs root must not be a symlink")
        self.store = store
        self.jobs_root = jobs_root
        self.bundle_root = bundle_root
        self.command_for = command_for
        self.grace_s = grace_s
        self.admission = admission  # 21c wires the Journal's learning gate here; None admits (tests, tools)
        self._children: dict[str, subprocess.Popen[bytes]] = {}
        jobs_root.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(jobs_root, 0o700)

    # ------------------------------------------------------------------------------------------ start

    def start(self, job_id: str) -> TrainingJob:
        """Start a QUEUED job.  Returns the job (RUNNING, or FAILED if its bundle did not verify or the spawn failed)."""

        job = self.store.get(job_id)
        if job.state is not JobState.QUEUED:
            raise JobRefusal("STATE_CONFLICT", f"the job is {job.state.value}, not QUEUED")
        if self.admission is not None and not self.admission():
            raise JobRefusal("ADMISSION_REFUSED", "the admission gate is closed (soft band): a new job does not start")
        if any(other.state in ACTIVE for other in self.store.list()):
            raise JobRefusal("WORKER_BUSY", "another job is running")
        bundle_dir = self.bundle_root / job.bundle_id
        try:
            verify_bundle(bundle_dir)
        except BundleRefusal:  # a bundle that fails its own checks is never trained on
            return self.store.transition(job_id, JobState.FAILED, "BUNDLE_INVALID", expect=JobState.QUEUED)
        job_dir = self.jobs_root / job_id
        job_dir.mkdir(mode=0o700)
        try:
            command = self.command_for(job, bundle_dir, job_dir)
            stdout = open(job_dir / "stdout.log", "wb")  # noqa: SIM115 - closed below
            stderr = open(job_dir / "stderr.log", "wb")  # noqa: SIM115
            try:
                child = subprocess.Popen(  # noqa: S603 - argv without a shell, from the backend
                    list(command.argv), cwd=job_dir, env=dict(command.env), stdin=subprocess.DEVNULL,
                    stdout=stdout, stderr=stderr, start_new_session=True, close_fds=True,
                )
            finally:
                stdout.close()
                stderr.close()
            os.chmod(job_dir / "stdout.log", 0o600)
            os.chmod(job_dir / "stderr.log", 0o600)
        except (OSError, ValueError, TypeError):
            return self.store.transition(job_id, JobState.FAILED, "START_FAILED", expect=JobState.QUEUED)
        ticks = process_start_ticks(child.pid)
        if ticks is None:  # it already exited: record what we can; poll finalises it
            ticks = 0
        self._children[job_id] = child
        try:
            return self.store.transition(job_id, JobState.RUNNING, "STARTED", expect=JobState.QUEUED, runner=(child.pid, ticks, boot_id()))
        except BaseException:
            self._terminate(child.pid, force=True)
            self._children.pop(job_id, None)
            raise

    # ---------------------------------------------------------------------------------- poll and wait

    def poll(self, job_id: str) -> TrainingJob:
        """Finalise the job if its child has exited; otherwise return it unchanged."""

        job = self.store.get(job_id)
        child = self._children.get(job_id)
        if job.state not in ACTIVE or child is None:
            return job
        code = child.poll()
        if code is None:
            return job
        del self._children[job_id]
        return self._finalise(job, code)

    def wait(self, job_id: str, timeout_s: float) -> TrainingJob:
        deadline = time.monotonic() + timeout_s
        while True:
            job = self.poll(job_id)
            if job.state in TERMINAL or time.monotonic() >= deadline:
                return job
            time.sleep(0.05)

    def _finalise(self, job: TrainingJob, code: int) -> TrainingJob:
        if job.state is JobState.CANCEL_REQUESTED:
            return self.store.transition(job.job_id, JobState.CANCELLED, "CANCELLED", expect=JobState.CANCEL_REQUESTED, exit_code=code)
        if code != 0:
            return self.store.transition(job.job_id, JobState.FAILED, "EXIT_NONZERO", expect=JobState.RUNNING, exit_code=code)
        result = self._read_result(self.jobs_root / job.job_id / RESULT_NAME)
        if result is None:
            return self.store.transition(job.job_id, JobState.FAILED, "NO_RESULT", expect=JobState.RUNNING, exit_code=code)
        if result == "INVALID":
            return self.store.transition(job.job_id, JobState.FAILED, "RESULT_INVALID", expect=JobState.RUNNING, exit_code=code)
        return self.store.transition(job.job_id, JobState.COMPLETED, "COMPLETED", expect=JobState.RUNNING, exit_code=code, result=result)

    @staticmethod
    def _read_result(path: Path) -> tuple[str, int] | str | None:
        """(sha256, size) of a regular, bounded result file; None if there is none; "INVALID" if it is unusable."""

        if not os.path.lexists(path):
            return None
        if path.is_symlink() or not path.is_file():
            return "INVALID"
        if path.stat().st_size > MAX_RESULT_BYTES:
            return "INVALID"
        data = path.read_bytes()
        return hashlib.sha256(data).hexdigest(), len(data)

    # ----------------------------------------------------------------------------------------- cancel

    def cancel(self, job_id: str) -> TrainingJob:
        """Cancel a job.  A terminal job is refused (``ALREADY_TERMINAL``); nothing that finished is undone."""

        job = self.store.get(job_id)
        if job.state in TERMINAL:
            raise JobRefusal("ALREADY_TERMINAL", f"the job is already {job.state.value}")
        if job.state is JobState.QUEUED:
            return self.store.transition(job_id, JobState.CANCELLED, "CANCELLED_BEFORE_START", expect=JobState.QUEUED)
        if job.state is JobState.RUNNING:
            job = self.store.transition(job_id, JobState.CANCEL_REQUESTED, "CANCEL_REQUESTED", expect=JobState.RUNNING)
        child = self._children.get(job_id)
        if child is not None:
            self._stop_child(child)
            self._children.pop(job_id, None)
            return self.store.transition(job_id, JobState.CANCELLED, "CANCELLED", expect=JobState.CANCEL_REQUESTED, exit_code=child.returncode)
        # not our child (an earlier process started it): the identity check decides whether anything is left to stop
        self._stop_orphan(job)
        return self.store.transition(job_id, JobState.CANCELLED, "CANCELLED", expect=JobState.CANCEL_REQUESTED)

    def _stop_child(self, child: subprocess.Popen[bytes]) -> None:
        self._terminate(child.pid, force=False)
        try:
            child.wait(timeout=self.grace_s)
        except subprocess.TimeoutExpired:
            self._terminate(child.pid, force=True)
            child.wait()

    @staticmethod
    def _terminate(pid: int, *, force: bool) -> None:
        if pid <= 1:
            return
        try:
            os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)  # the child leads its own session / group
        except (ProcessLookupError, PermissionError):
            pass

    # -------------------------------------------------------------------------------------- reconcile

    def _is_our_child(self, job: TrainingJob) -> bool:
        """The recorded process is still the SAME process: same boot, same pid, same start time."""

        if job.runner_pid is None or job.runner_pid <= 1 or job.runner_boot_id != boot_id():
            return False
        ticks = process_start_ticks(job.runner_pid)
        return ticks is not None and ticks == job.runner_start_ticks and job.runner_start_ticks != 0

    def _stop_orphan(self, job: TrainingJob) -> bool:
        """Stop a recorded child that is still alive without a supervisor.  True if one was stopped."""

        if job.runner_pid is None or not self._is_our_child(job):
            return False
        self._terminate(job.runner_pid, force=False)
        deadline = time.monotonic() + self.grace_s
        while time.monotonic() < deadline and self._is_our_child(job):
            time.sleep(0.05)
        if self._is_our_child(job):
            self._terminate(job.runner_pid, force=True)
            end = time.monotonic() + 5.0
            while time.monotonic() < end and self._is_our_child(job):
                time.sleep(0.05)
        return True

    def reconcile(self) -> list[TrainingJob]:
        """Resolve every active job left by an earlier process.  Returns the jobs it ended."""

        ended: list[TrainingJob] = []
        for job in self.store.list():
            if job.state not in ACTIVE or job.job_id in self._children:
                continue
            stopped = self._stop_orphan(job)
            if job.state is JobState.CANCEL_REQUESTED:
                ended.append(self.store.transition(job.job_id, JobState.CANCELLED, "CANCELLED", expect=JobState.CANCEL_REQUESTED))
            else:
                reason = "INTERRUPTED_RESTART" if stopped else "INTERRUPTED"
                ended.append(self.store.transition(job.job_id, JobState.FAILED, reason, expect=JobState.RUNNING))
        return ended

    def orphan_directories(self) -> list[str]:
        """Names under the jobs root that no job row names (reported, never deleted)."""

        known = {job.job_id for job in self.store.list()}
        return sorted(entry.name for entry in self.jobs_root.iterdir() if entry.name not in known)


__all__ = ["DEFAULT_GRACE_S", "RESULT_NAME", "JobCommand", "JobRunner", "boot_id", "process_start_ticks"]
