"""R21 (#525, unit 21b): run, cancel and reconcile Training Jobs as supervised child processes.

The runner executes a QUEUED job by starting a command (supplied by the backend; the real QLoRA command is 21c) in
its OWN session and process group, so a cancel can stop the whole tree, a crash of this process does not leave the
job's state unknown, and the GPU is freed by the child's exit (the process boundary is the VRAM boundary, #271 / #272).

* **One runner per jobs root.**  The runner holds an exclusive ``flock`` on ``<jobs_root>/.runner.lock`` for its
  lifetime (``close()`` or the process's death releases it); a second runner on the same root refuses with
  ``RUNNER_LOCKED``.  That is what makes ``reconcile`` safe: when it runs, no other supervisor can own a child.
* **start**: asks the admission gate first (the Journal's soft band refuses a NEW job: ``ADMISSION_REFUSED``, the job
  stays QUEUED, and a job that is already running is never interrupted by the gate), then checks that no other job is
  active, then verifies the bundle (a bundle that fails never spawns anything: FAILED ``BUNDLE_INVALID``).  The job
  directory is private (0700); the child's stdout / stderr go to private files in it.  Any failure to start ends the
  job FAILED ``START_FAILED``; the job never stays QUEUED with a half-made directory.
* **poll / wait**: when the child has exited, the job is finalised once: ``COMPLETED`` only for exit 0 AND a result
  file (``result.json``, a regular file of at most 64 KiB, opened without following links; its digest is recorded);
  else ``FAILED``.  A job whose cancel was requested ends ``CANCELLED`` whatever the exit code.  The runner forgets a
  child only after the job is finalised, so a database error is retried by the next ``poll``.
* **cancel**: QUEUED -> CANCELLED at once; RUNNING -> CANCEL_REQUESTED, SIGTERM to the process group, wait for the
  leader (without reaping it), then SIGKILL to the group once whatever happened (an unreaped leader still holds the
  pid, so the group id cannot belong to anyone else; stragglers that ignored SIGTERM die), reap, CANCELLED.  A job
  that already ended is refused (``ALREADY_TERMINAL``): nothing is undone.
* **reconcile** (run once at startup, by the lock holder): every RUNNING / CANCEL_REQUESTED job from an earlier
  process is resolved.  The child's identity is the pid AND its start time AND the boot id, so a reused pid is never
  mistaken for the child and an unrelated process is never signalled; a group is signalled only if the pid leads its
  own group and is not this process.  A child that is gone ends FAILED ``INTERRUPTED`` (or CANCELLED if a cancel was
  pending).  A child still alive without a supervisor is stopped and ends FAILED ``INTERRUPTED_RESTART``: its result
  cannot be attributed without an owner, and a retry is a new job.  Directories under the jobs root that no job row
  names are only reported, never deleted.  One job that cannot be resolved (a concurrent change) does not stop the rest.

Known limit: a command must not leave processes that outlive its group leader.  If it does, a leader-less group is
not found by ``reconcile`` (the leader is the recorded identity).  21c's command is a single training process.

Linux only (``/proc``).  No model, no GPU, no owner state, no record text: logs are the command's own business.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import stat
import subprocess
import time
from typing import IO, Final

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
LOCK_NAME: Final = ".runner.lock"
BOOT_ID_PATH: Final = Path("/proc/sys/kernel/random/boot_id")
DEFAULT_GRACE_S: Final = 10.0


@dataclass(frozen=True, slots=True)
class JobCommand:
    """What the backend wants run: an argv (no shell) and the child's whole environment."""

    argv: Sequence[str]
    env: Mapping[str, str]


CommandFor = Callable[[TrainingJob, Path, Path], JobCommand]  # (job, verified bundle directory, job directory) -> command


class _InvalidResult(Exception):
    """The result file exists but is not usable (a link, not a regular file, too large, unreadable)."""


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


def _exited_unreaped(pid: int) -> bool:
    """True once the child has exited, WITHOUT reaping it (it keeps holding its pid, so its group id stays its own)."""

    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is not None
    except ChildProcessError:  # already reaped
        return True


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
        self._lock_fd: int | None = os.open(jobs_root / LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(self._lock_fd)
            self._lock_fd = None
            raise JobRefusal("RUNNER_LOCKED", "another runner owns this jobs root") from error

    def threads_alive(self) -> tuple[str, ...]:
        """Names of the supervised training children that are still running (read-only).

        They are processes, not threads, but the supervisor's termination proof (``suzka/api/supervisor.py``) finds
        its owners by this method: a restart must not go on while a training child still runs, and a child that
        has exited but whose job is not yet finalised is no longer alive."""

        return tuple(f"training-job:{job_id}" for job_id, child in list(self._children.items()) if child.poll() is None)

    def close(self) -> None:
        """Release the runner lock (children are NOT stopped: an exiting process leaves them to ``reconcile``)."""

        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    # ------------------------------------------------------------------------------------------ start

    def start(self, job_id: str) -> TrainingJob:
        """Start a QUEUED job.  Returns the job (RUNNING, or FAILED if its bundle did not verify or it could not start)."""

        job = self.store.get(job_id)
        if job.state is not JobState.QUEUED:
            raise JobRefusal("STATE_CONFLICT", f"the job is {job.state.value}, not QUEUED")
        if self.admission is not None and not self.admission():
            raise JobRefusal("ADMISSION_REFUSED", "the admission gate is closed (soft band): a new job does not start")
        if any(other.state in ACTIVE for other in self.store.list_jobs()):
            raise JobRefusal("WORKER_BUSY", "another job is running")
        bundle_dir = self.bundle_root / job.bundle_id
        try:
            verify_bundle(bundle_dir)
        except BundleRefusal:  # a bundle that fails its own checks is never trained on
            return self.store.transition(job_id, JobState.FAILED, "BUNDLE_INVALID", expect=JobState.QUEUED)
        job_dir = self.jobs_root / job_id
        try:
            job_dir.mkdir(mode=0o700)
            command = self.command_for(job, bundle_dir, job_dir)
            with self._private_log(job_dir / "stdout.log") as stdout, self._private_log(job_dir / "stderr.log") as stderr:
                child = subprocess.Popen(  # noqa: S603 - argv without a shell, from the backend
                    list(command.argv), cwd=job_dir, env=dict(command.env), stdin=subprocess.DEVNULL,
                    stdout=stdout, stderr=stderr, start_new_session=True, close_fds=True,
                )
        except Exception:  # noqa: BLE001 - whatever the backend or the filesystem does, the job ends FAILED, not stuck
            return self.store.transition(job_id, JobState.FAILED, "START_FAILED", expect=JobState.QUEUED)
        self._children[job_id] = child
        try:
            ticks = process_start_ticks(child.pid) or 0  # 0: it already exited (reconcile never trusts a 0)
            return self.store.transition(job_id, JobState.RUNNING, "STARTED", expect=JobState.QUEUED, runner=(child.pid, ticks, boot_id()))
        except BaseException:  # the job is not RUNNING in the store: do not leave a child behind
            self._children.pop(job_id, None)
            self._stop_child(child)
            raise

    @staticmethod
    def _private_log(path: Path) -> IO[bytes]:
        return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")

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
        finalised = self._finalise(job, code)
        self._children.pop(job_id, None)  # only after the store accepted it: an error is retried by the next poll
        return finalised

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
        try:
            result = self._read_result(self.jobs_root / job.job_id / RESULT_NAME)
        except _InvalidResult:
            return self.store.transition(job.job_id, JobState.FAILED, "RESULT_INVALID", expect=JobState.RUNNING, exit_code=code)
        if result is None:
            return self.store.transition(job.job_id, JobState.FAILED, "NO_RESULT", expect=JobState.RUNNING, exit_code=code)
        return self.store.transition(job.job_id, JobState.COMPLETED, "COMPLETED", expect=JobState.RUNNING, exit_code=code, result=result)

    @staticmethod
    def _read_result(path: Path) -> tuple[str, int] | None:
        """(sha256, size) of a regular, bounded result file; None if there is none; ``_InvalidResult`` if it is unusable.

        One ``open`` with ``O_NOFOLLOW | O_NONBLOCK``, the type and size taken from the SAME descriptor and a bounded
        read: a link, a FIFO or a file that grows cannot make this follow, block or read more than the limit."""

        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None
        except OSError as error:  # a symlink (ELOOP) or anything else that cannot be opened safely
            raise _InvalidResult from error
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise _InvalidResult
            data = os.read(descriptor, MAX_RESULT_BYTES + 1)
        except OSError as error:
            raise _InvalidResult from error
        finally:
            os.close(descriptor)
        if len(data) > MAX_RESULT_BYTES:
            raise _InvalidResult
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
            cancelled = self.store.transition(job_id, JobState.CANCELLED, "CANCELLED", expect=JobState.CANCEL_REQUESTED, exit_code=child.returncode)
            self._children.pop(job_id, None)
            return cancelled
        # not our child (an earlier process started it): the identity check decides whether anything is left to stop
        self._stop_orphan(job)
        return self.store.transition(job_id, JobState.CANCELLED, "CANCELLED", expect=JobState.CANCEL_REQUESTED)

    def _stop_child(self, child: subprocess.Popen[bytes]) -> None:
        """SIGTERM the group, wait for the leader (unreaped), SIGKILL the group once, reap."""

        if child.returncode is None:
            self._terminate(child.pid, force=False)
            deadline = time.monotonic() + self.grace_s
            while time.monotonic() < deadline and not _exited_unreaped(child.pid):
                time.sleep(0.02)
            self._terminate(child.pid, force=True)  # the leader is still unreaped here: its pid, and so the group id, is ours
        child.wait()

    @staticmethod
    def _terminate(pid: int, *, force: bool) -> None:
        """Signal the process GROUP led by ``pid``.  Never pid <= 1, never this process, and only if ``pid`` leads its group."""

        if pid <= 1 or pid == os.getpid():
            return
        try:
            if os.getpgid(pid) != pid:
                return
            os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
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
        """Stop a recorded child that is still alive without a supervisor.  True if one was found."""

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
        """Resolve every active job left by an earlier process.  Returns the jobs it ended.

        Call it once at startup, by the runner that holds the lock.  A job that changed meanwhile is skipped
        (``STATE_CONFLICT``), the others are still resolved."""

        ended: list[TrainingJob] = []
        for job in self.store.list_jobs():
            if job.state not in ACTIVE or job.job_id in self._children:
                continue
            try:
                stopped = self._stop_orphan(job)
                if job.state is JobState.CANCEL_REQUESTED:
                    ended.append(self.store.transition(job.job_id, JobState.CANCELLED, "CANCELLED", expect=JobState.CANCEL_REQUESTED))
                else:
                    reason = "INTERRUPTED_RESTART" if stopped else "INTERRUPTED"
                    ended.append(self.store.transition(job.job_id, JobState.FAILED, reason, expect=JobState.RUNNING))
            except JobRefusal as refusal:
                if refusal.code != "STATE_CONFLICT":
                    raise
        return ended

    def orphan_directories(self) -> list[str]:
        """Names under the jobs root that no job row names (reported, never deleted; the lock file is not one)."""

        known = {job.job_id for job in self.store.list_jobs()}
        return sorted(entry.name for entry in self.jobs_root.iterdir() if entry.name not in known and entry.name != LOCK_NAME)


__all__ = ["DEFAULT_GRACE_S", "LOCK_NAME", "RESULT_NAME", "JobCommand", "JobRunner", "boot_id", "process_start_ticks"]
