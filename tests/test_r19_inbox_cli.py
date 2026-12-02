"""The minimal R19 Inbox reader (``scripts/r19_inbox.py``): list and ack against a fake local HTTP server.
No model, no GPU, no SUZKA process."""

from __future__ import annotations

from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import threading
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
MESSAGE_A = "outbox-" + "a1" * 32
MESSAGE_B = "outbox-" + "a2" * 32
MESSAGE_C = "outbox-" + "b3" * 32


def _cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("r19_inbox_under_test", ROOT / "scripts" / "r19_inbox.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _message(message_id: str, template: str, reason: str, state: str = "PENDING") -> dict[str, Any]:
    return {"message_id": message_id, "template": template, "reason_code": reason, "state": state,
            "created_utc": "2026-12-01T14:17:34Z", "expires_utc": "2026-12-08T14:17:22Z", "acked_utc": None}


class _Server:
    def __init__(self, *, mounted: bool = True) -> None:
        self.mounted = mounted
        self.posts: list[tuple[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def _send(self, status: int, body: Any) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/contexts":
                    self._send(200, {"contexts": [{"context_id": "ctx-aaaaaaaaaaaaaaaa"}, {"id": "ctx-bbbbbbbbbbbbbbbb"}]})
                elif self.path.startswith("/api/r19/inbox/messages"):
                    if not outer.mounted:
                        self._send(404, {"detail": "Not Found"})
                    elif "ctx-aaaa" in self.path:
                        self._send(200, {"as_of_utc": "x", "messages": [
                            _message(MESSAGE_A, "DECISION_ISSUED", "NO_ACTION"),
                            _message(MESSAGE_B, "DECISION_CONFIRMED", "CONFIRMED"),
                        ]})
                    else:
                        self._send(200, {"as_of_utc": "x", "messages": [_message(MESSAGE_C, "DECISION_HELD", "HOLD")]})
                else:
                    self._send(404, None)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                outer.posts.append((self.path, json.loads(self.rfile.read(length))))
                self._send(201, {"result": "COMMITTED", "state": "ACKNOWLEDGED"})

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self) -> _Server:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server() -> Iterator[_Server]:
    with _Server() as running:
        yield running


def test_context_ids_are_found_once_in_order() -> None:
    cli = _cli()
    payload = {"contexts": [{"context_id": "c1"}, {"id": "c2"}, {"context_id": "c1"}], "note": ["c3"]}
    assert cli.context_ids(payload) == ["c1", "c2"]
    assert cli.context_ids({"x": 1}) == [] and cli.context_ids(None) == []


def test_list_prints_the_closed_projection_for_every_context(server: _Server, capsys: pytest.CaptureFixture[str]) -> None:
    assert _cli().main(["--base", server.base, "list"]) == 0
    out = capsys.readouterr().out
    assert "DECISION_ISSUED / NO_ACTION" in out and "DECISION_CONFIRMED / CONFIRMED" in out and "DECISION_HELD / HOLD" in out
    assert out.count("PENDING") == 3 and "ctx-aaaaaaaaaaaa" in out and "ctx-bbbbbbbbbbbb" in out
    assert _cli().main(["--base", server.base, "list", "--context", "ctx-bbbbbbbbbbbbbbbb"]) == 0
    only = capsys.readouterr().out
    assert "DECISION_HELD" in only and "DECISION_ISSUED" not in only


def test_ack_resolves_a_unique_prefix_and_posts_the_closed_body(server: _Server, capsys: pytest.CaptureFixture[str]) -> None:
    assert _cli().main(["--base", server.base, "ack", "outbox-b3", "--yes"]) == 0
    assert capsys.readouterr().out.count("recorded: http 201") == 1
    assert server.posts == [(f"/api/r19/inbox/messages/{MESSAGE_C}/ack", {"context_id": "ctx-bbbbbbbbbbbbbbbb", "status": "ACKNOWLEDGED"})]
    assert _cli().main(["--base", server.base, "ack", "outbox-a1", "--reject", "--yes"]) == 0
    assert server.posts[-1] == (f"/api/r19/inbox/messages/{MESSAGE_A}/ack", {"context_id": "ctx-aaaaaaaaaaaaaaaa", "status": "REJECTED"})


def test_ack_refuses_an_ambiguous_or_unknown_prefix_and_a_declined_confirmation(
    server: _Server, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _cli().main(["--base", server.base, "ack", "outbox-a", "--yes"]) == 1
    assert "ambiguous" in capsys.readouterr().err
    assert _cli().main(["--base", server.base, "ack", "zzz", "--yes"]) == 1
    assert "no message starts" in capsys.readouterr().err
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert _cli().main(["--base", server.base, "ack", "outbox-b3"]) == 1
    assert "cancelled" in capsys.readouterr().err
    assert server.posts == []  # nothing was sent in any of the three cases


def test_a_server_without_r19_and_an_unreachable_server_are_closed_refusals(capsys: pytest.CaptureFixture[str]) -> None:
    with _Server(mounted=False) as off:
        assert _cli().main(["--base", off.base, "list"]) == 1
        assert "not mounted" in capsys.readouterr().err
    assert _cli().main(["--base", "http://127.0.0.1:9", "list"]) == 1
    assert "cannot reach" in capsys.readouterr().err


def test_a_missing_terminal_and_a_non_http_base_are_closed_refusals(
    server: _Server, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_terminal(_prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", no_terminal)
    assert _cli().main(["--base", server.base, "ack", "outbox-b3"]) == 1
    assert "cancelled; nothing was sent" in capsys.readouterr().err
    assert server.posts == []
    for base in ("file:///etc/passwd", "ftp://127.0.0.1/", "127.0.0.1:8000"):
        assert _cli().main(["--base", base, "list"]) == 1
        assert "http:// or https://" in capsys.readouterr().err
