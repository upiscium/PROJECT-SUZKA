"""Does SUZKA see a good moment to learn? (#526, stage 1: read-only.)

Which episodes are learned from stays the Human's (R21 decision 3), and starting a job is still the Human's: this module only
gathers what SUZKA can know about its own state and says whether the moment looks right, and why not.  It reads, never
writes: the job store through a read-only SQLite connection, the memory and the chat log through their readers, the GPU
through ``nvidia-smi`` (absent is fine).

The moment is "ready" when no training job is active, the Journal is below its soft band, the Human has not chatted for a
while, and enough NEW episodes have accumulated since the last completed training.  The GPU is reported, not a condition:
until the inference model can be unloaded on its own (a later stage), freeing the GPU is the Human's step."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
import os
import shutil
import sqlite3
import subprocess
from typing import Final

MIN_NEW_EPISODES: Final = 20
MIN_IDLE_MINUTES: Final = 30
GPU_NEEDED_MIB: Final = 14 * 1024  # what a QLoRA run wanted on the measured model (R21d), with room


@dataclass(frozen=True, slots=True)
class Opportunity:
    ready: bool
    blockers: tuple[str, ...]  # JOB_STATE_UNKNOWN / TRAINING_ACTIVE / JOURNAL_SOFT_BAND / CHAT_ACTIVE / FEW_NEW_EPISODES
    unarchived_episodes: int
    new_episodes: int  # created after the last completed training (all unarchived ones when none ran)
    last_training_utc: str | None
    days_since_training: float | None
    training_job_active: bool
    job_state_known: bool  # False when the job store exists but could not be read
    idle_minutes: float | None  # since the last chat turn; None when there is none
    journal_admits: bool
    gpu_free_mib: int | None
    gpu_total_mib: int | None
    gpu_enough: bool | None  # None when the GPU cannot be read
    checked_at: str


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def read_job_facts(db_path: Path) -> tuple[str | None, bool, bool]:
    """(the last COMPLETED job's ``updated_utc``, whether a job is queued / running / being cancelled, whether the store could
    be READ), through a read-only connection.  A store that does not exist is "no jobs" (readable); one that exists but cannot
    be read (no permission, locked, damaged, a WAL file that cannot be created) is UNKNOWN: it must never look like "no job"."""

    try:
        os.stat(db_path)
    except FileNotFoundError:
        return None, False, True
    except OSError:
        return None, False, False
    try:
        connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
        try:
            last = connection.execute("SELECT max(updated_utc) FROM jobs WHERE state = 'COMPLETED'").fetchone()[0]
            active = connection.execute("SELECT 1 FROM jobs WHERE state IN ('QUEUED','RUNNING','CANCEL_REQUESTED') LIMIT 1").fetchone()
        finally:
            connection.close()
    except (sqlite3.Error, OSError):
        return None, False, False
    return last, active is not None, True


# A service's PATH is short (NixOS keeps nvidia-smi under /run/current-system/sw/bin): look in the usual places as well.
_SMI_DIRS: Final = ("/run/current-system/sw/bin", "/run/opengl-driver/bin", "/usr/local/bin", "/usr/bin", "/bin")


def find_nvidia_smi(which: Callable[[str], str | None] = shutil.which, exists: Callable[[str], bool] = os.path.isfile) -> str | None:
    found = which("nvidia-smi")
    if found:
        return found
    return next((path for path in (f"{directory}/nvidia-smi" for directory in _SMI_DIRS) if exists(path)), None)


def gpu_memory(run: Callable[..., object] = subprocess.run, find: Callable[[], str | None] = find_nvidia_smi) -> tuple[int | None, int | None]:
    """(free MiB, total MiB) of the first GPU, or (None, None) when ``nvidia-smi`` is not there or fails."""

    smi = find()
    if smi is None:
        return None, None
    try:
        result = run([smi, "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                     capture_output=True, text=True, timeout=3.0, check=False)
        line = str(result.stdout).strip().splitlines()[0]  # type: ignore[attr-defined]
        free, total = (int(part.strip()) for part in line.split(","))
    except (OSError, subprocess.SubprocessError, IndexError, ValueError, AttributeError):
        return None, None
    return free, total


def assess(*, episode_times: Iterable[str], last_training_utc: str | None, job_active: bool, last_chat_utc: str | None,
           journal_admits: bool, gpu: tuple[int | None, int | None], now: datetime | None = None, job_state_known: bool = True) -> Opportunity:
    """The pure decision over what was read."""

    now = now or datetime.now(UTC)
    times = [_parse(value) for value in episode_times]
    trained = _parse(last_training_utc)
    new = sum(1 for moment in times if moment is None or trained is None or moment > trained)
    chat = _parse(last_chat_utc)
    idle = None if chat is None else max(0.0, (now - chat).total_seconds() / 60.0)
    blockers = []
    if not job_state_known:  # a job may be running: say so rather than guess "none"
        blockers.append("JOB_STATE_UNKNOWN")
    if job_active:
        blockers.append("TRAINING_ACTIVE")
    if not journal_admits:
        blockers.append("JOURNAL_SOFT_BAND")
    if idle is not None and idle < MIN_IDLE_MINUTES:
        blockers.append("CHAT_ACTIVE")
    if new < MIN_NEW_EPISODES:
        blockers.append("FEW_NEW_EPISODES")
    free, total = gpu
    return Opportunity(
        ready=not blockers, blockers=tuple(blockers), unarchived_episodes=len(times), new_episodes=new,
        last_training_utc=last_training_utc, days_since_training=None if trained is None else (now - trained).total_seconds() / 86400.0,
        training_job_active=job_active, job_state_known=job_state_known, idle_minutes=idle, journal_admits=journal_admits, gpu_free_mib=free, gpu_total_mib=total,
        gpu_enough=None if free is None else free >= GPU_NEEDED_MIB, checked_at=now.isoformat(timespec="seconds"),
    )


def describe(opportunity: Opportunity) -> list[str]:
    """Plain lines for the Human's terminal (counts and states only: never any text)."""

    gpu = "unknown" if opportunity.gpu_free_mib is None else f"{opportunity.gpu_free_mib}/{opportunity.gpu_total_mib} MiB free" \
        + ("" if opportunity.gpu_enough else f" (a run wants about {GPU_NEEDED_MIB} MiB: stop inference first)")
    last = "never" if opportunity.last_training_utc is None else f"{opportunity.last_training_utc[:19]} ({opportunity.days_since_training:.1f} days ago)"
    idle = "no chat yet" if opportunity.idle_minutes is None else f"{opportunity.idle_minutes:.0f} min since the last chat turn"
    return [
        f"training opportunity: {'READY' if opportunity.ready else 'not now'}"
        + ("" if opportunity.ready else f"  ({', '.join(opportunity.blockers)})"),
        f"  new episodes since the last training: {opportunity.new_episodes} (need {MIN_NEW_EPISODES}); unarchived in total {opportunity.unarchived_episodes}",
        f"  last training: {last}; a job is " + ("UNKNOWN (the job store could not be read)" if not opportunity.job_state_known
                                              else "active" if opportunity.training_job_active else "not active"),
        f"  chat: {idle} (need {MIN_IDLE_MINUTES}); journal below its soft band: {'yes' if opportunity.journal_admits else 'no'}",
        f"  GPU: {gpu}",
        "  adopting the episodes and starting the job are yours: training_cli candidates / build-bundle / request / run",
    ]


__all__ = ["GPU_NEEDED_MIB", "MIN_IDLE_MINUTES", "MIN_NEW_EPISODES", "Opportunity", "assess", "describe", "gpu_memory", "read_job_facts"]
