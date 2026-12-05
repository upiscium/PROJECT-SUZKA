"""A child process for tests/test_chat_turns_crash.py: the real application, killed with SIGKILL at a chosen point.

    python tests/chat_turn_crash_child.py ROOT run POINT      submit a turn; the process dies at POINT (or finishes)
    python tests/chat_turn_crash_child.py ROOT inspect        restart on the same files, report the turn, resend if it FAILED

POINT: accept (right after the index recorded the turn), model (inside the model call), prepare (right after the turn was
prepared), complete (after the runtime committed it, right before the index would say COMPLETED), none.
Prints one JSON line on stdout.  A test helper, not part of the application."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from test_fastapi_backend import ThinkingProvider, _client, _settings  # noqa: E402

from suzka.runtime.chat_turn_store import ChatTurnStore  # noqa: E402

REQUEST_ID = "crash-1"
MESSAGE = "remember the crash test"


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def settings_for(root: Path):  # type: ignore[no-untyped-def]
    """The test settings with EVERY state path under ``root``: this process has none of the test-suite fixtures that keep a
    relative SubjectHistory out of the checkout, so nothing may be left relative."""

    settings = _settings(root)
    return settings.model_copy(update={
        "chat_turns": settings.chat_turns.model_copy(update={"enabled": True, "path": root / "private" / "chat_turns.sqlite3"}),
        "subject_history": settings.subject_history.model_copy(update={"path": root / "private" / "subject_history" / "subject_history.sqlite3"}),
        "chat_log": settings.chat_log.model_copy(update={"path": root / "private" / "chat_log" / "chat_log.sqlite3"}),
    })


def wait_final(client, request_id: str, timeout: float = 30.0) -> dict:  # type: ignore[no-untyped-def]
    end = time.monotonic() + timeout
    body: dict = {}
    while time.monotonic() < end:
        body = client.get(f"/api/chat/turns/{request_id}").json()
        if body.get("state") in ("COMPLETED", "FAILED", "CANCELLED"):
            return body
        time.sleep(0.02)
    return body


def main() -> None:
    root, mode = Path(sys.argv[1]), sys.argv[2]
    point = sys.argv[3] if len(sys.argv) > 3 else "none"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chdir(root)  # a path that is still relative lands in the test's directory, never in the checkout

    class Provider(ThinkingProvider):
        def generate(self, prompt: str) -> str:
            if mode == "run" and point == "model":
                die()
            return super().generate(prompt)

    if mode == "run":
        accept, prepare, complete = ChatTurnStore.accept, ChatTurnStore.prepare, ChatTurnStore.complete

        def killing_accept(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            out = accept(self, *args, **kwargs)
            if point == "accept":
                die()
            return out

        def killing_prepare(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            out = prepare(self, *args, **kwargs)
            if point == "prepare":
                die()
            return out

        def killing_complete(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if point == "complete":
                die()
            return complete(self, *args, **kwargs)

        ChatTurnStore.accept, ChatTurnStore.prepare, ChatTurnStore.complete = killing_accept, killing_prepare, killing_complete  # type: ignore[method-assign]

    with _client(root, settings=settings_for(root), provider=Provider()) as client:
        if mode == "run":
            client.post("/api/chat/turns", json={"request_id": REQUEST_ID, "message": MESSAGE, "attachments": []})
            body = wait_final(client, REQUEST_ID)
        else:
            body = client.get(f"/api/chat/turns/{REQUEST_ID}").json()
            before = {"state": body.get("state"), "attempt": body.get("attempt"), "reason": body.get("reason")}
            if body.get("state") == "FAILED":  # the client resends under the same request_id
                client.post("/api/chat/turns", json={"request_id": REQUEST_ID, "message": MESSAGE, "attachments": []})
                body = wait_final(client, REQUEST_ID)
            body = {**body, "before": before}
        episodes = client.app.state.memory_system._get_unarchived_episodic_records()
        print(json.dumps({"state": body.get("state"), "attempt": body.get("attempt"), "reason": body.get("reason"), "before": body.get("before"),
                          "response": (body.get("result") or {}).get("response"), "episode_id": (body.get("result") or {}).get("episode_id"),
                          "result_unavailable": body.get("result_unavailable"), "episodes": len(episodes),
                          "episode_responses": sorted(record.response for record in episodes)}))


if __name__ == "__main__":
    main()
