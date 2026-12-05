"""R23d (#546): real crashes and races.  The application runs in a CHILD process that is killed with SIGKILL at a chosen
point; a second child restarts on the same files.  The invariant at every point: a ``request_id`` commits AT MOST ONCE,
and the client can always end up with exactly one committed reply.  Plus a sweep of cancel timings and a storm of resends
against the in-process application.  No model, no GPU."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from suzka.runtime.chat_turn_store import ChatTurnStore
from test_chat_turns_api import FINAL, BlockingProvider, enabled, episodes, post, wait_for
from test_fastapi_backend import ThinkingProvider, _client

CHILD = Path(__file__).resolve().parent / "chat_turn_crash_child.py"
REPLY = "Visible API answer."


def child(root: Path, *args: str, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.pathsep.join(filter(None, [str(CHILD.parent.parent), os.environ.get("PYTHONPATH", "")]))}
    return subprocess.run([sys.executable, str(CHILD), str(root), *args], capture_output=True, text=True, timeout=timeout, env=env, check=False)


def report(done: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])  # type: ignore[no-any-return]


def disk_state(root: Path) -> tuple[Any, str]:
    """What the dead process left: the turn's row in the index (read directly) and the Journal's text."""

    row = ChatTurnStore(root / "private" / "chat_turns.sqlite3").get("crash-1")
    journal = root / "event_journal.jsonl"
    return row, journal.read_text(encoding="utf-8") if journal.exists() else ""


def crash_then_restart(tmp_path: Path, point: str) -> tuple[dict[str, Any], dict[str, Any], Any, str]:
    root = tmp_path / "subject"
    killed = child(root, "run", point)
    assert killed.returncode == -signal.SIGKILL, (point, killed.returncode, killed.stderr[-1500:])  # it really died at the point
    row, journal = disk_state(root)  # ... and the point is the one claimed (a drifted kill point must not pass unnoticed)
    restarted = report(child(root, "inspect"))
    again = report(child(root, "inspect"))  # a second restart: nothing changes and nothing is committed twice
    return restarted, again, row, journal


@pytest.mark.parametrize(("point", "state_at_death"), [("accept", "QUEUED"), ("model", "RUNNING"), ("prepare", "PREPARED")])
def test_a_crash_before_the_commit_leaves_nothing_and_the_resend_commits_once(tmp_path: Path, point: str, state_at_death: str) -> None:
    restarted, again, row, journal = crash_then_restart(tmp_path, point)
    assert row is not None and row.state.value == state_at_death and row.attempt == 1  # where the process died
    assert "transaction_prepared" not in journal and "transaction_completed" not in journal  # nothing was handed to / committed by the coordinator
    # the START-UP pass (read from the index before any request) already closed the turn: it was never committed
    assert restarted["after_start"] == {"state": "FAILED", "attempt": 1, "reason": "INTERRUPTED", "episode_id": None}, restarted
    assert restarted["before"]["state"] == "FAILED" and restarted["before"]["reason"] == "INTERRUPTED" and restarted["before"]["attempt"] == 1
    # the client resent under the same request_id: attempt 2 completes, and there is exactly one committed reply and one transcript pair
    assert restarted["state"] == "COMPLETED" and restarted["attempt"] == 2 and restarted["response"] == REPLY, restarted
    assert restarted["episodes"] == 1 and restarted["transcript_rows"] == 2
    assert again["state"] == "COMPLETED" and again["attempt"] == 2 and again["episodes"] == 1 and again["response"] == REPLY and again["transcript_rows"] == 2


@pytest.mark.parametrize("point", ["finalize", "complete"])
def test_a_crash_after_the_coordinator_prepared_or_the_runtime_committed_is_completed_not_rerun(tmp_path: Path, point: str) -> None:
    restarted, again, row, journal = crash_then_restart(tmp_path, point)
    assert row is not None and row.state.value == "PREPARED" and row.attempt == 1  # the index never learned the outcome
    assert "transaction_prepared" in journal
    if point == "complete":
        assert "transaction_completed" in journal  # the runtime had already committed
    else:
        assert "transaction_completed" not in journal and "participant_finalized" not in journal  # an in-doubt transaction: prepared, nothing finalized
    # the START-UP pass (runtime recovery first, then the index) completed it from the Journal: no resend, no second run
    after = restarted["after_start"]
    assert after["state"] == "COMPLETED" and after["attempt"] == 1 and after["reason"] == "COMPLETED", restarted
    assert after["episode_id"] is not None and after["episode_id"].startswith("episode-")  # derived by the start-up pass, not by a lazy read
    assert restarted["before"]["state"] == "COMPLETED" and restarted["attempt"] == 1 and restarted["episodes"] == 1
    # and the reply is really readable: the derived episode id names the real episode
    assert restarted["response"] == REPLY and restarted["episode_id"] == after["episode_id"] and restarted["result_unavailable"] is False
    assert again["state"] == "COMPLETED" and again["attempt"] == 1 and again["episodes"] == 1 and again["episode_id"] == restarted["episode_id"]
    if point == "complete":  # the completion hook ran before the crash: the transcript is there exactly once and no start-up pass reran it
        assert restarted["transcript_rows"] == 2 and again["transcript_rows"] == 2


def test_without_a_crash_the_same_child_completes_normally(tmp_path: Path) -> None:
    done = report(child(tmp_path / "subject", "run", "none"))
    assert done["state"] == "COMPLETED" and done["attempt"] == 1 and done["episodes"] == 1 and done["response"] == REPLY


def test_a_storm_of_concurrent_resends_is_one_turn_and_one_episode(tmp_path: Path) -> None:
    with _client(tmp_path, settings=enabled(tmp_path), provider=ThinkingProvider()) as client:
        statuses: list[int] = []
        barrier = threading.Barrier(12)

        def go() -> None:
            barrier.wait()
            statuses.append(post(client, "storm", "same message").status_code)

        threads = [threading.Thread(target=go) for _ in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(statuses) == 12  # every one of the twelve posts really happened
        assert sorted(set(statuses)) in ([200, 202], [202]) and statuses.count(202) == 1  # exactly one request started the turn
        done = wait_for(client, "storm", *FINAL)
        assert done["state"] == "COMPLETED" and done["attempt"] == 1
        assert episodes(client) == 1  # the model committed once, whatever the number of resends


class SlowProvider(ThinkingProvider):
    """A model whose answer takes a controllable moment, so a cancel can land at different points."""

    delay = 0.0

    def generate(self, prompt: str) -> str:
        time.sleep(self.delay)
        return super().generate(prompt)


def test_cancel_at_every_moment_either_commits_once_or_leaves_nothing(tmp_path: Path) -> None:
    provider = SlowProvider()
    offsets = (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.07, 0.1)  # a chat turn takes ~30 ms: dense around it
    with _client(tmp_path, settings=enabled(tmp_path), provider=provider) as client:
        for delay in (0.0, 0.02, 0.05):
            for offset in offsets:
                provider.delay = delay
                before = episodes(client)
                request_id = f"race-{int(delay * 1000)}-{int(offset * 1000)}"
                post(client, request_id, f"message {delay} {offset}")
                time.sleep(offset)
                cancel = client.post(f"/api/chat/turns/{request_id}/cancel")
                assert cancel.status_code in (200, 409), cancel.text  # accepted, or too late: never an error
                final = wait_for(client, request_id, *FINAL)
                gained = episodes(client) - before
                if final["state"] == "COMPLETED":
                    assert gained == 1 and final["result"]["response"] == REPLY  # it committed, completely, once
                    assert cancel.status_code == 409  # ... and then the cancel was refused as too late, never accepted
                else:
                    assert final["state"] == "CANCELLED" and gained == 0 and final["result"] is None, final  # it left nothing behind
                    assert cancel.status_code == 200  # a cancel that was refused as too late never ends in CANCELLED
        # the two ends of the race, decided by construction rather than by timing
        provider.delay = 0.0
        post(client, "settled-first", "x")
        wait_for(client, "settled-first", "COMPLETED")
        assert client.post("/api/chat/turns/settled-first/cancel").status_code == 409  # cancel after the commit: too late
        assert episodes(client) >= 1


def test_a_cancel_while_the_model_runs_and_a_resend_afterwards_never_double_commit(tmp_path: Path) -> None:
    provider = BlockingProvider()
    with _client(tmp_path, settings=enabled(tmp_path), provider=provider) as client:
        post(client, "held", "hold on")
        assert provider.entered.wait(20)
        assert client.post("/api/chat/turns/held/cancel").status_code == 200
        resend = post(client, "held", "hold on")  # a resend while the cancel is pending is the same turn
        assert resend.status_code == 200 and resend.json()["attempt"] == 1 and resend.json()["cancel_requested"] is True
        provider.release.set()
        final = wait_for(client, "held", *FINAL)
        assert final["state"] == "CANCELLED" and episodes(client) == 0
        assert post(client, "held", "hold on").json()["state"] == "CANCELLED" and episodes(client) == 0  # and it stays final
