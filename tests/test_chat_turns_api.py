"""R23c-2 (#546): the asynchronous chat-turn API end to end, on the real application (real runtime, Journal, memory, store).

Only the model is a stand-in (the providers of tests/test_fastapi_backend.py).  No GPU."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

from suzka.config import Settings
from test_fastapi_backend import PRIVATE_SENTINEL, FailOnceAfterEmotionProvider, ThinkingProvider, _client, _settings

FINAL = ("COMPLETED", "FAILED", "CANCELLED")


def enabled(tmp_path: Path) -> Settings:
    settings = _settings(tmp_path)
    return settings.model_copy(update={"chat_turns": settings.chat_turns.model_copy(update={"enabled": True, "path": tmp_path / "private" / "chat_turns.sqlite3"})})


def post(client: Any, request_id: str, message: str = "hello", **extra: Any) -> Any:
    return client.post("/api/chat/turns", json={"request_id": request_id, "message": message, "attachments": [], **extra})


def wait_for(client: Any, request_id: str, *states: str, timeout: float = 20.0) -> dict[str, Any]:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        body = client.get(f"/api/chat/turns/{request_id}").json()
        if body["state"] in states:
            return body  # type: ignore[no-any-return]
        time.sleep(0.02)
    raise AssertionError(f"{request_id} never reached {states}: {body}")


def episodes(client: Any) -> int:
    return len(client.app.state.memory_system._get_unarchived_episodic_records())


class BlockingProvider(ThinkingProvider):
    """A model that waits (so a turn can be cancelled while it runs)."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def generate(self, prompt: str) -> str:
        self.entered.set()
        assert self.release.wait(20)
        return super().generate(prompt)


def test_the_feature_is_off_by_default(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        assert post(client, "req-1").status_code == 404
        assert client.get("/api/chat/turns/req-1").status_code == 404
        assert client.post("/api/chat/turns/req-1/cancel").status_code == 404
        assert client.post("/api/chat", json={"message": "still works", "attachments": []}).status_code == 200  # the sync route is untouched


def test_a_turn_runs_to_completion_and_the_reply_is_read_back_from_memory(tmp_path: Path) -> None:
    with _client(tmp_path, settings=enabled(tmp_path), provider=ThinkingProvider()) as client:
        accepted = post(client, "req-1")
        assert accepted.status_code == 202 and accepted.json()["state"] in ("QUEUED", "RUNNING", "COMPLETED")
        done = wait_for(client, "req-1", *FINAL)
        assert done["state"] == "COMPLETED" and done["attempt"] == 1
        assert done["result"]["response"] == "Visible API answer." and done["result"]["episode_id"].startswith("episode-")
        assert PRIVATE_SENTINEL not in json.dumps(done)  # the reply is the visible text, as the synchronous route returns it
        assert episodes(client) == 1


def test_a_resend_is_the_same_turn_and_never_runs_twice(tmp_path: Path) -> None:
    with _client(tmp_path, settings=enabled(tmp_path), provider=ThinkingProvider()) as client:
        post(client, "req-1", "hello")
        first = wait_for(client, "req-1", *FINAL)
        again = post(client, "req-1", "hello")
        assert again.status_code == 200 and again.json()["state"] == "COMPLETED" and again.json()["result"] == first["result"]
        assert episodes(client) == 1  # the model was asked once
        conflict = post(client, "req-1", "a different message")
        assert conflict.status_code == 409 and "another request" in conflict.json()["detail"]
        assert episodes(client) == 1


def test_a_failed_turn_can_be_retried_with_the_same_request_id(tmp_path: Path) -> None:
    with _client(tmp_path, settings=enabled(tmp_path), provider=FailOnceAfterEmotionProvider()) as client:
        post(client, "flaky", "try")
        failed = wait_for(client, "flaky", *FINAL)
        assert failed["state"] == "FAILED" and failed["reason"] == "HANDLER_FAILED" and failed["result"] is None
        assert episodes(client) == 0  # nothing was committed by the failed attempt
        retry = post(client, "flaky", "try")
        assert retry.status_code == 202 and retry.json()["attempt"] == 2
        done = wait_for(client, "flaky", "COMPLETED", "FAILED")
        assert done["state"] == "COMPLETED" and done["attempt"] == 2 and done["result"]["response"] == "Visible API answer."
        assert episodes(client) == 1
        assert PRIVATE_SENTINEL not in json.dumps(done) and PRIVATE_SENTINEL not in client.get("/api/chat/turns/flaky").text


def test_a_running_turn_that_is_cancelled_commits_nothing(tmp_path: Path) -> None:
    provider = BlockingProvider()
    with _client(tmp_path, settings=enabled(tmp_path), provider=provider) as client:
        post(client, "cut", "think hard")
        assert provider.entered.wait(20)
        cancelled = client.post("/api/chat/turns/cut/cancel")
        assert cancelled.status_code == 200 and cancelled.json()["cancel_requested"] is True
        provider.release.set()
        final = wait_for(client, "cut", *FINAL)
        assert final["state"] == "CANCELLED" and final["result"] is None
        assert episodes(client) == 0  # the cancelled turn left no memory behind
        assert post(client, "cut", "think hard").json()["state"] == "CANCELLED"  # a cancelled request_id is final
        assert client.post("/api/chat", json={"message": "the runtime still serves", "attachments": []}).status_code == 200


def test_a_cancel_after_the_turn_committed_is_a_conflict(tmp_path: Path) -> None:
    with _client(tmp_path, settings=enabled(tmp_path), provider=ThinkingProvider()) as client:
        post(client, "done")
        wait_for(client, "done", "COMPLETED")
        assert client.post("/api/chat/turns/done/cancel").status_code == 409
        assert client.post("/api/chat/turns/nothing/cancel").status_code == 404
        assert client.get("/api/chat/turns/nothing").status_code == 404


def test_the_event_stream_ends_at_a_final_state_with_the_result(tmp_path: Path) -> None:
    with _client(tmp_path, settings=enabled(tmp_path), provider=ThinkingProvider()) as client:
        post(client, "streamed")
        events: list[tuple[str, dict[str, Any]]] = []
        with client.stream("GET", "/api/chat/turns/streamed/events") as response:
            assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
            name = ""
            for line in response.iter_lines():
                if line.startswith("event: "):
                    name = line[7:]
                elif line.startswith("data: "):
                    events.append((name, json.loads(line[6:])))
        assert events and all(kind == "turn" for kind, _ in events)
        assert events[-1][1]["state"] == "COMPLETED" and events[-1][1]["result"]["response"] == "Visible API answer."
        states = [body["state"] for _, body in events]
        assert states == sorted(states, key=["QUEUED", "RUNNING", "PREPARED", "COMPLETED"].index)  # only ever forward
        assert client.get("/api/chat/turns/nothing/events").status_code == 404


def test_the_transcript_is_written_when_a_chat_session_is_given(tmp_path: Path) -> None:
    with _client(tmp_path, settings=enabled(tmp_path), provider=ThinkingProvider()) as client:
        session = client.post("/api/chat/sessions", json={"title": "t"}).json()["session_id"]
        post(client, "saved", "remember this", chat_session_id=session)
        wait_for(client, "saved", "COMPLETED")
        deadline = time.monotonic() + 10
        turns: list[Any] = []
        while time.monotonic() < deadline and not turns:
            turns = client.get(f"/api/chat/sessions/{session}").json()["turns"]
            time.sleep(0.02)
        assert [turn["role"] for turn in turns] == ["user", "assistant"] and turns[0]["content"] == "remember this"
        assert post(client, "orphan", "x", chat_session_id="no-such-session").status_code == 404
        assert client.get("/api/chat/turns/orphan").status_code == 404  # refused BEFORE the turn was admitted


def test_bad_requests_are_refused_before_anything_is_recorded(tmp_path: Path) -> None:
    with _client(tmp_path, settings=enabled(tmp_path), provider=ThinkingProvider()) as client:
        assert post(client, "bad id with spaces").status_code == 422
        assert post(client, "-leading-dash").status_code == 422
        assert post(client, "x" * 129).status_code == 422
        assert client.post("/api/chat/turns", json={"message": "no id", "attachments": []}).status_code == 422
        assert client.post("/api/chat/turns", json={"request_id": "a", "message": "", "attachments": []}).status_code == 422
        assert post(client, "att", attachments=[{"type": "image", "url": "http://x"}]).status_code == 422  # schema-only in v1.0
        assert client.post("/api/chat/turns", json={"request_id": "dbg", "message": "x", "attachments": [], "debug": True}).status_code == 422
        assert episodes(client) == 0


def test_a_completed_turn_is_still_there_after_a_restart(tmp_path: Path) -> None:
    settings = enabled(tmp_path)
    with _client(tmp_path, settings=settings, provider=ThinkingProvider()) as client:
        post(client, "durable")
        first = wait_for(client, "durable", "COMPLETED")
    with _client(tmp_path, settings=settings, provider=ThinkingProvider()) as client:  # a new process, the same files
        again = client.get("/api/chat/turns/durable").json()
        assert again["state"] == "COMPLETED" and again["result"] == first["result"]
        assert post(client, "durable").status_code == 200 and episodes(client) == 1  # the resend does not run it again


def test_a_turn_left_unfinished_by_the_previous_process_is_settled_at_start_up(tmp_path: Path) -> None:
    from suzka.runtime.chat_turn_store import ChatTurnStore
    from suzka.runtime.chat_turn_service import request_digest

    settings = enabled(tmp_path)
    store = ChatTurnStore(settings.chat_turns.path)
    store.accept("interrupted", request_digest("lost message", None, {"chat_session_id": None}))  # QUEUED when the "process" died
    with _client(tmp_path, settings=settings, provider=ThinkingProvider()) as client:
        settled = client.get("/api/chat/turns/interrupted").json()
        assert settled["state"] == "FAILED" and settled["reason"] == "INTERRUPTED"
        retry = post(client, "interrupted", "lost message")  # the client resends under the same request_id
        assert retry.status_code == 202 and retry.json()["attempt"] == 2
        assert wait_for(client, "interrupted", *FINAL)["state"] == "COMPLETED"
