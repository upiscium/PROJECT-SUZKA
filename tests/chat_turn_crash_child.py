"""A child process for tests/test_chat_turns_crash.py: the real application, killed with SIGKILL at a chosen point.

    python tests/chat_turn_crash_child.py ROOT run POINT      submit a turn; the process dies at POINT (or finishes)
    python tests/chat_turn_crash_child.py ROOT inspect        restart on the same files, report the turn, resend if it FAILED

POINT: accept (right after the index recorded the turn), model (inside the model call), prepare (right after the turn was
prepared), finalize (the Journal has the transaction PREPARED, no participant has finalized: an IN-DOUBT transaction),
complete (after the runtime committed it, right before the index would say COMPLETED), none.
Prints one JSON line on stdout.  A test helper, not part of the application: it imports tests/test_fastapi_backend.py (so it
needs pytest and the project's packages: run it with the interpreter and PYTHONPATH of the test run, as the tests do)."""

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
        from suzka.memory.episodic_participant import MemoryEpisodicParticipant

        finalize = MemoryEpisodicParticipant.finalize

        def killing_finalize(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if point == "finalize":
                die()  # the Journal has transaction_prepared and no participant_finalized
            return finalize(self, *args, **kwargs)

        MemoryEpisodicParticipant.finalize = killing_finalize  # type: ignore[method-assign]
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

    session_file = root / "session_id.txt"
    with _client(root, settings=settings_for(root), provider=Provider()) as client:
        # what the START-UP pass did, read from the index itself BEFORE any request (a GET would also repair lazily)
        row = ChatTurnStore(settings_for(root).chat_turns.path).get(REQUEST_ID)
        after_start = None if row is None else {"state": row.state.value, "attempt": row.attempt, "reason": row.reason, "episode_id": row.episode_id}
        if mode == "run":
            session = client.post("/api/chat/sessions", json={"title": "crash"}).json()["session_id"]
            session_file.write_text(session, encoding="utf-8")
            client.post("/api/chat/turns", json={"request_id": REQUEST_ID, "message": MESSAGE, "attachments": [], "chat_session_id": session})
            body = wait_final(client, REQUEST_ID)
        else:
            session = session_file.read_text(encoding="utf-8")
            body = client.get(f"/api/chat/turns/{REQUEST_ID}").json()
            before = {"state": body.get("state"), "attempt": body.get("attempt"), "reason": body.get("reason")}
            if body.get("state") == "FAILED":  # the client resends under the same request_id
                client.post("/api/chat/turns", json={"request_id": REQUEST_ID, "message": MESSAGE, "attachments": [], "chat_session_id": session})
                body = wait_final(client, REQUEST_ID)
            body = {**body, "before": before}
        episodes = client.app.state.memory_system._get_unarchived_episodic_records()
        transcript = client.get(f"/api/chat/sessions/{session}").json()["turns"]
        print(json.dumps({"state": body.get("state"), "attempt": body.get("attempt"), "reason": body.get("reason"), "before": body.get("before"),
                          "after_start": after_start,
                          "response": (body.get("result") or {}).get("response"), "episode_id": (body.get("result") or {}).get("episode_id"),
                          "result_unavailable": body.get("result_unavailable"), "episodes": len(episodes),
                          "episode_responses": sorted(record.response for record in episodes), "transcript_rows": len(transcript)}))


if __name__ == "__main__":
    main()
