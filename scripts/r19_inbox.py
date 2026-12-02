#!/usr/bin/env python3
"""A minimal reader for the R19 Inbox (stdlib only): list the Outbox messages and acknowledge or reject one.

    python3 -I scripts/r19_inbox.py list                      # every Context's messages, newest first
    python3 -I scripts/r19_inbox.py list --context CONTEXT_ID
    python3 -I scripts/r19_inbox.py ack MESSAGE_ID_PREFIX [--reject] [--context CONTEXT_ID] [--yes]

It only talks to the SUZKA HTTP API (``--base``, default ``http://127.0.0.1:8000``; the routes exist only while
``r19.enabled``).  Authentication and exposure are the API's own (the same as ``/api/chat``); this script adds
nothing and keeps nothing.  It prints the closed projection the API returns (template, reason code, state,
times and the message id) and never any model text.

``ack`` writes one event (``R19_INBOX_ACK``): it asks for a typed ``y`` unless ``--yes`` is given.  A reply to a
message is an ordinary chat turn, not an ACK.  This is the minimal consumer #323 asks for ("a basic Outbox
notification path with response correlation"); it is not a UI.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_BASE = "http://127.0.0.1:8000"
TIMEOUT_S = 30
STATUSES = {"ack": "ACKNOWLEDGED", "reject": "REJECTED"}


class CliError(Exception):
    """A closed, printable reason; the exit code is 1."""


def check_base(base: str) -> str:
    """Only http / https: ``urlopen`` would also open ``file:`` and ``ftp:`` URLs."""

    if urllib.parse.urlsplit(base).scheme not in ("http", "https"):
        raise CliError("--base must be an http:// or https:// URL")
    return base


def call(base: str, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if body is not None else {}
    request = urllib.request.Request(base.rstrip("/") + path, data, headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:  # noqa: S310 - the caller's own API
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        try:
            return error.code, json.loads(error.read().decode() or "null")
        except ValueError:
            return error.code, None
    except urllib.error.URLError as error:
        raise CliError(f"cannot reach {base}: {type(error).__name__}") from error
    except (OSError, http.client.HTTPException) as error:  # TimeoutError, a reset or a short read while reading the reply
        raise CliError(f"the connection to {base} failed: {type(error).__name__}") from error
    except ValueError as error:  # the server answered, but not with JSON (a write may already have been recorded)
        raise CliError(f"unreadable reply from {base}: {type(error).__name__}") from error


def context_ids(payload: Any) -> list[str]:
    """The Context ids found in the ``/api/contexts`` reply (any ``context_id`` / ``id`` string), in order, once."""

    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("context_id", "id") and isinstance(value, str) and 0 < len(value) <= 128:
                    if value not in found:
                        found.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return found


def messages_of(base: str, context_id: str) -> list[dict[str, Any]]:
    quoted = urllib.parse.quote(context_id, safe="")
    status, body = call(base, "GET", f"/api/r19/inbox/messages?context_id={quoted}&limit=50")
    if status == 404:
        raise CliError("the Inbox routes are not mounted (r19.enabled is false on that server)")
    if status != 200 or not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise CliError(f"could not read the Inbox of {context_id[:16]}: http {status}")
    return [item for item in body["messages"] if isinstance(item, dict)]


def gather(base: str, context: str | None) -> list[tuple[str, dict[str, Any]]]:
    if context is not None:
        contexts = [context]
    else:
        status, body = call(base, "GET", "/api/contexts")
        if status != 200:
            raise CliError(f"could not list the Contexts: http {status}")
        contexts = context_ids(body)
    return [(c, m) for c in contexts for m in messages_of(base, c)]


def render(rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = ["context           message           created (UTC)         state          template / reason"]
    for context_id, item in rows:
        lines.append(
            f"{context_id[:16]:<17} {str(item.get('message_id', ''))[:16]:<17} {str(item.get('created_utc', '')):<21} "
            f"{str(item.get('state', '')):<14} {item.get('template')} / {item.get('reason_code')}"
        )
    if not rows:
        lines.append("(no messages)")
    return lines


def resolve(rows: list[tuple[str, dict[str, Any]]], prefix: str) -> tuple[str, str]:
    """The (context id, full message id) whose id starts with ``prefix``; exactly one, else a closed refusal."""

    hits = [(c, str(m["message_id"])) for c, m in rows if isinstance(m.get("message_id"), str) and m["message_id"].startswith(prefix)]
    if not hits:
        raise CliError("no message starts with that prefix")
    if len({m for _c, m in hits}) > 1:
        raise CliError("that prefix is ambiguous; give more characters")
    return hits[0]


def acknowledge(base: str, rows: list[tuple[str, dict[str, Any]]], prefix: str, *, status: str, yes: bool) -> str:
    context_id, message_id = resolve(rows, prefix)
    item = next(m for c, m in rows if m.get("message_id") == message_id and c == context_id)
    print(f"{status} message {message_id[:24]}... ({item.get('template')} / {item.get('reason_code')}, state {item.get('state')})")
    if not yes:
        try:
            answer = input("Type y to send (this writes one R19_INBOX_ACK event): ").strip().lower()
        except (EOFError, KeyboardInterrupt) as error:  # no terminal, or Ctrl-C: nothing was sent
            raise CliError("cancelled; nothing was sent") from error
        if answer != "y":
            raise CliError("cancelled; nothing was sent")
    code, body = call(base, "POST", f"/api/r19/inbox/messages/{urllib.parse.quote(message_id, safe='')}/ack",
                      {"context_id": context_id, "status": status})
    if code not in (200, 201):
        raise CliError(f"not recorded: http {code} {json.dumps(body, ensure_ascii=False)[:200]}")
    return f"recorded: http {code} {json.dumps(body, ensure_ascii=False)[:200]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Minimal R19 Inbox reader (list / ack).")
    parser.add_argument("--base", default=DEFAULT_BASE, help=f"SUZKA API base URL (default {DEFAULT_BASE})")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list the Outbox messages")
    listing.add_argument("--context", help="only this Context id (default: every Context from /api/contexts)")
    ack = sub.add_parser("ack", help="acknowledge (or --reject) one message")
    ack.add_argument("message", help="the message id, or a unique prefix of it")
    ack.add_argument("--reject", action="store_true", help="REJECTED instead of ACKNOWLEDGED")
    ack.add_argument("--context", help="only this Context id")
    ack.add_argument("--yes", action="store_true", help="do not ask for a typed y")
    args = parser.parse_args(argv)
    try:
        check_base(args.base)
        rows = gather(args.base, args.context)
        if args.command == "list":
            print("\n".join(render(rows)))
        else:
            print(acknowledge(args.base, rows, args.message,
                              status=STATUSES["reject" if args.reject else "ack"], yes=args.yes))
    except CliError as error:
        print(f"r19_inbox: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
