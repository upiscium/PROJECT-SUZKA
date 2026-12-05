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


def crash_then_restart(tmp_path: Path, point: str) -> tuple[dict[str, Any], dict[str, Any]]:
    root = tmp_path / "subject"
    killed = child(root, "run", point)
    assert killed.returncode == -signal.SIGKILL, (point, killed.returncode, killed.stderr[-1500:])  # it really died at the point
    restarted = report(child(root, "inspect"))
    again = report(child(root, "inspect"))  # a second restart: nothing changes and nothing is committed twice
    return restarted, again


@pytest.mark.parametrize("point", ["accept", "model", "prepare"])
def test_a_crash_before_the_commit_leaves_nothing_and_the_resend_commits_once(tmp_path: Path, point: str) -> None:
    restarted, again = crash_then_restart(tmp_path, point)
    # the turn was never committed: the restart closed it as FAILED, the client resent under the same request_id (attempt 2)
    assert restarted["before"]["state"] == "FAILED" and restarted["before"]["attempt"] == 1, restarted
    assert restarted["state"] == "COMPLETED" and restarted["attempt"] == 2 and restarted["response"] == REPLY, restarted
    assert restarted["episodes"] == 1  # exactly one committed reply for the request_id
    assert again["state"] == "COMPLETED" and again["attempt"] == 2 and again["episodes"] == 1 and again["response"] == REPLY


def test_a_crash_after_the_runtime_committed_but_before_the_index_says_so_is_completed_not_rerun(tmp_path: Path) -> None:
    restarted, again = crash_then_restart(tmp_path, "complete")
    # the Journal says the turn committed: the restart completes it from the Journal (no resend, no second run)
    assert restarted["before"]["state"] == "COMPLETED" and restarted["before"]["attempt"] == 1, restarted
    assert restarted["attempt"] == 1 and restarted["episodes"] == 1
    # and the reply is really readable: the episode id was derived from the Journal's operation digest, and it names the real episode
    assert restarted["response"] == REPLY and restarted["episode_id"].startswith("episode-") and restarted["result_unavailable"] is False
    assert again["state"] == "COMPLETED" and again["attempt"] == 1 and again["episodes"] == 1 and again["episode_id"] == restarted["episode_id"]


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
    with _client(tmp_path, settings=enabled(tmp_path), provider=provider) as client:
        committed = 0
        cancelled = 0
        for index, delay in enumerate([0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12]):
            for offset in (0.0, 0.03, 0.07, 0.15):
                provider.delay = delay
                before = episodes(client)
                request_id = f"race-{index}-{int(offset * 1000)}"
                post(client, request_id, f"message {index} {offset}")
                time.sleep(offset)
                cancel = client.post(f"/api/chat/turns/{request_id}/cancel")
                assert cancel.status_code in (200, 409), cancel.text  # accepted, or too late: never an error
                final = wait_for(client, request_id, *FINAL)
                gained = episodes(client) - before
                if final["state"] == "COMPLETED":
                    committed += 1
                    assert gained == 1 and final["result"]["response"] == REPLY  # it committed, completely, once
                else:
                    cancelled += 1
                    assert final["state"] == "CANCELLED" and gained == 0 and final["result"] is None, final  # it left nothing behind
                    assert cancel.status_code == 200  # a cancel that was refused as too late never ends in CANCELLED
        assert committed + cancelled == 32 and cancelled >= 1 and committed >= 1  # the sweep really covers both sides of the race


def test_a_cancel_while_the_model_runs_and_a_resend_afterwards_never_double_commit(tmp_path: Path) -> None:
    provider = BlockingProvider()
    with _client(tmp_path, settings=enabled(tmp_path), provider=provider) as client:
        post(client, "held", "hold on")
        assert provider.entered.wait(20)
        client.post("/api/chat/turns/held/cancel")
        post(client, "held", "hold on")  # a resend while the cancel is pending is the same turn
        provider.release.set()
        final = wait_for(client, "held", *FINAL)
        assert final["state"] == "CANCELLED" and episodes(client) == 0
        assert post(client, "held", "hold on").json()["state"] == "CANCELLED" and episodes(client) == 0  # and it stays final
