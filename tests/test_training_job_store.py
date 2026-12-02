"""R21b (#525): the persistent Training Job record and its state machine.  A private SQLite file under tmp_path."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
import sqlite3
import stat
from typing import Any

import pytest

from suzka.learning.training_job_store import JobRefusal, JobState, JobStore, Requester

BUNDLE = "bundle-" + "a" * 32
OTHER = "bundle-" + "b" * 32


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 2, 9, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "training" / "jobs.sqlite3", clock=Clock())


def code_of(function: Any, *args: Any, **kwargs: Any) -> str:
    with pytest.raises(JobRefusal) as caught:
        function(*args, **kwargs)
    return caught.value.code


def raw(path: Path, sql: str, *params: Any) -> None:
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(sql, params)
    finally:
        connection.close()


def test_a_request_creates_a_queued_job_with_its_requester_and_an_event(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    job = jobs.request(BUNDLE, Requester.HUMAN)
    assert job.state is JobState.QUEUED and job.requested_by is Requester.HUMAN and job.bundle_id == BUNDLE
    assert job.job_id.startswith("job-") and len(job.job_id) == 36 and job.reason == "REQUESTED"
    assert job.runner_pid is None and job.exit_code is None and job.result_sha256 is None
    assert jobs.events(job.job_id) == [(None, "QUEUED", "REQUESTED")]
    assert [item.job_id for item in jobs.list_jobs()] == [job.job_id]
    assert stat.S_IMODE(jobs.path.stat().st_mode) == 0o600 and stat.S_IMODE(jobs.path.parent.stat().st_mode) == 0o700


def test_requests_are_validated_and_the_idempotency_key_returns_the_same_job(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    for bad in ("", "bundle-xyz", "bundle-" + "A" * 32, "../" + BUNDLE, BUNDLE + "0", None):
        assert code_of(jobs.request, bad, Requester.HUMAN) == "REQUEST_INVALID", bad
    assert code_of(jobs.request, BUNDLE, "SUZKA") == "REQUEST_INVALID"
    assert code_of(jobs.request, BUNDLE, Requester.HUMAN, idempotency_key="has space") == "REQUEST_INVALID"
    first = jobs.request(BUNDLE, Requester.HUMAN, idempotency_key="click-1")
    again = jobs.request(BUNDLE, Requester.HUMAN, idempotency_key="click-1")
    assert again.job_id == first.job_id and len(jobs.list_jobs()) == 1
    assert code_of(jobs.request, OTHER, Requester.HUMAN, idempotency_key="click-1") == "IDEMPOTENCY_CONFLICT"
    assert jobs.request(BUNDLE, Requester.HUMAN).job_id != first.job_id  # no key: a new job (the bundle is reused)


def test_the_state_machine_allows_exactly_the_documented_moves(tmp_path: Path) -> None:
    legal = {
        (JobState.QUEUED, JobState.RUNNING), (JobState.QUEUED, JobState.CANCELLED), (JobState.QUEUED, JobState.FAILED),
        (JobState.RUNNING, JobState.COMPLETED), (JobState.RUNNING, JobState.FAILED), (JobState.RUNNING, JobState.CANCEL_REQUESTED),
        (JobState.CANCEL_REQUESTED, JobState.CANCELLED),
    }
    reach: dict[JobState, list[tuple[JobState, str]]] = {
        JobState.QUEUED: [],
        JobState.RUNNING: [(JobState.RUNNING, "STARTED")],
        JobState.CANCEL_REQUESTED: [(JobState.RUNNING, "STARTED"), (JobState.CANCEL_REQUESTED, "CANCEL_REQUESTED")],
        JobState.COMPLETED: [(JobState.RUNNING, "STARTED"), (JobState.COMPLETED, "COMPLETED")],
        JobState.FAILED: [(JobState.FAILED, "START_FAILED")],
        JobState.CANCELLED: [(JobState.CANCELLED, "CANCELLED_BEFORE_START")],
    }
    count = 0
    for source, steps in reach.items():
        for target in JobState:
            jobs = JobStore(tmp_path / f"sm-{count}.sqlite3")  # a fresh store per pair: no other job is active
            count += 1
            job = jobs.request(BUNDLE, Requester.HUMAN)
            for state, reason in steps:
                jobs.transition(job.job_id, state, reason)
            assert jobs.get(job.job_id).state is source
            if (source, target) in legal:
                assert jobs.transition(job.job_id, target, "CANCELLED").state is target, (source, target)
            else:
                assert code_of(jobs.transition, job.job_id, target, "CANCELLED") == "ILLEGAL_TRANSITION", (source, target)
                assert jobs.get(job.job_id).state is source
    assert count == 36


def test_compare_and_set_unknown_jobs_and_unknown_reasons(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    job = jobs.request(BUNDLE, Requester.HUMAN)
    assert code_of(jobs.transition, job.job_id, JobState.CANCELLED, "CANCELLED", expect=JobState.RUNNING) == "STATE_CONFLICT"
    assert code_of(jobs.transition, "job-" + "0" * 32, JobState.RUNNING, "STARTED") == "JOB_UNKNOWN"
    assert code_of(jobs.transition, job.job_id, JobState.RUNNING, "because") == "REQUEST_INVALID"
    assert code_of(jobs.get, "../etc") == "JOB_UNKNOWN"


def test_only_one_job_can_be_active_and_a_terminal_job_never_changes(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    first, second = jobs.request(BUNDLE, Requester.HUMAN), jobs.request(OTHER, Requester.HUMAN)
    jobs.transition(first.job_id, JobState.RUNNING, "STARTED", runner=(11, 22, "boot"))
    assert code_of(jobs.transition, second.job_id, JobState.RUNNING, "STARTED") == "WORKER_BUSY"
    jobs.transition(first.job_id, JobState.CANCEL_REQUESTED, "CANCEL_REQUESTED")
    assert code_of(jobs.transition, second.job_id, JobState.RUNNING, "STARTED") == "WORKER_BUSY"  # still active
    jobs.transition(first.job_id, JobState.CANCELLED, "CANCELLED", exit_code=-15)
    jobs.transition(second.job_id, JobState.RUNNING, "STARTED", runner=(33, 44, "boot"))
    done = jobs.transition(second.job_id, JobState.COMPLETED, "COMPLETED", exit_code=0, result=("f" * 64, 12))
    assert done.result_sha256 == "f" * 64 and done.result_bytes == 12 and done.exit_code == 0 and done.runner_pid == 33
    assert code_of(jobs.transition, second.job_id, JobState.RUNNING, "STARTED") == "ILLEGAL_TRANSITION"
    assert jobs.events(second.job_id) == [(None, "QUEUED", "REQUESTED"), ("QUEUED", "RUNNING", "STARTED"), ("RUNNING", "COMPLETED", "COMPLETED")]
    assert [job.state for job in jobs.list_jobs(JobState.CANCELLED)] == [JobState.CANCELLED]


def test_the_database_itself_enforces_the_rules_even_for_a_direct_writer(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    job = jobs.request(BUNDLE, Requester.HUMAN)
    other = jobs.request(OTHER, Requester.HUMAN)
    for sql, params in (
        ("UPDATE jobs SET state = 'COMPLETED' WHERE job_id = ?", (job.job_id,)),  # QUEUED -> COMPLETED is not a move
        ("UPDATE jobs SET bundle_id = ? WHERE job_id = ?", (OTHER, job.job_id)),
        ("UPDATE jobs SET requested_by = 'HUMAN', created_utc = 'x' WHERE job_id = ?", (job.job_id,)),
        ("DELETE FROM jobs WHERE job_id = ?", (job.job_id,)),
        ("UPDATE job_events SET reason = 'CANCELLED' WHERE job_id = ?", (job.job_id,)),
        ("DELETE FROM job_events WHERE job_id = ?", (job.job_id,)),
        ("INSERT INTO jobs (job_id, bundle_id, requested_by, state, created_utc, updated_utc, reason) VALUES ('job-" + "1" * 32 + "', ?, 'SUZKA', 'QUEUED', 'a', 'a', 'REQUESTED')", (BUNDLE,)),
        ("UPDATE jobs SET reason = 'because' WHERE job_id = ?", (job.job_id,)),
    ):
        with pytest.raises(sqlite3.DatabaseError):
            raw(jobs.path, sql, *params)
    jobs.transition(job.job_id, JobState.RUNNING, "STARTED")
    jobs.transition(job.job_id, JobState.FAILED, "EXIT_NONZERO", exit_code=1)
    with pytest.raises(sqlite3.DatabaseError):
        raw(jobs.path, "UPDATE jobs SET exit_code = 0 WHERE job_id = ?", job.job_id)  # a terminal row is frozen
    with pytest.raises(sqlite3.DatabaseError):
        raw(jobs.path, "UPDATE jobs SET state = 'RUNNING' WHERE job_id = ? OR job_id = ?", job.job_id, other.job_id)
    assert jobs.get(job.job_id).state is JobState.FAILED and jobs.get(other.job_id).state is JobState.QUEUED


def test_times_come_from_the_injected_clock_and_events_are_ordered(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    job = jobs.request(BUNDLE, Requester.HUMAN)
    moved = jobs.transition(job.job_id, JobState.RUNNING, "STARTED")
    assert job.created_utc == "2026-12-02T09:00:01.000000Z" and job.updated_utc == job.created_utc
    assert moved.updated_utc > moved.created_utc and moved.created_utc == job.created_utc


def test_a_symlinked_store_and_an_unsupported_schema_are_refused(tmp_path: Path) -> None:
    real = tmp_path / "real.sqlite3"
    JobStore(real)
    link = tmp_path / "link.sqlite3"
    link.symlink_to(real)
    assert code_of(JobStore, link) == "STORE_INVALID"
    raw(real, "PRAGMA user_version = 99")
    assert code_of(JobStore, real) == "STORE_INVALID"
    reopened = tmp_path / "again.sqlite3"
    first = JobStore(reopened)
    job = first.request(BUNDLE, Requester.HUMAN)
    assert JobStore(reopened).get(job.job_id).bundle_id == BUNDLE  # reopening keeps the data and does not re-create
    assert os.path.exists(reopened)


# --------------------------------------------------------------------- review follow-up (PR #528)


def test_the_same_idempotency_key_sent_at_once_gives_one_job(tmp_path: Path) -> None:
    import threading

    jobs = store(tmp_path)
    results: list[str] = []
    errors: list[BaseException] = []

    def go() -> None:
        try:
            results.append(JobStore(jobs.path).request(BUNDLE, Requester.HUMAN, idempotency_key="click-1").job_id)
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and len(set(results)) == 1 and len(jobs.list_jobs()) == 1


def test_two_first_starts_at_once_both_get_a_complete_store_and_a_foreign_database_is_refused(tmp_path: Path) -> None:
    import threading

    path = tmp_path / "race" / "jobs.sqlite3"
    errors: list[BaseException] = []

    def go() -> None:
        try:
            JobStore(path).request(BUNDLE, Requester.HUMAN)
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=go) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and len(JobStore(path).list_jobs()) == 6
    foreign = tmp_path / "foreign.sqlite3"
    raw(foreign, "CREATE TABLE something (x TEXT)")
    assert code_of(JobStore, foreign) == "STORE_INVALID"
    assert sqlite3.connect(foreign).execute("PRAGMA user_version").fetchone()[0] == 0  # nothing was added to it
