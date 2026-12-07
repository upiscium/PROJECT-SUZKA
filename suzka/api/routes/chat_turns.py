"""Durable asynchronous chat turns (R23, #546): submit, look up, follow, cancel.

``POST /api/chat/turns`` records the turn under the client's ``request_id`` and returns at once (202); the turn runs on the
serialized agent runtime exactly like ``POST /api/chat`` (which is unchanged).  ``GET /api/chat/turns/{id}`` reads the state
and, for a COMPLETED turn, the reply (from the memory store, by the committed episode id: the turn index keeps no text).
``GET .../events`` is a minimal Server-Sent Events stream of state changes that ends at a final state; no partial output
is ever sent or stored.  ``POST .../cancel`` stops a waiting or running turn before it commits (``409`` once it has).

Everything returns 404 while ``chat_turns.enabled`` is false (the default)."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import json
import logging
import threading
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from suzka.api.dependencies import open_chat_log
from suzka.api.routes.chat import _save_exchange, _driver, reject_unsupported_attachments
from suzka.api.schemas.chat import ChatTurnRequest, ChatTurnResponse, ChatTurnResultSchema, CommandTicketSchema
from suzka.chat_log import ChatLogUnavailable, ChatSessionNotFound
from suzka.runtime import (
    AgentRuntimeAdmissionBlocked,
    AgentRuntimeDurabilityError,
    AgentRuntimeQueueFull,
    AgentRuntimeStopped,
    ChatContextSelectors,
)
from suzka.runtime.chat_turn_service import ChatTurnService
from suzka.runtime.chat_turn_store import TERMINAL, ChatTurn, ChatTurnRefusal, TurnState

router = APIRouter(prefix="/api", tags=["chat-turns"])
logger = logging.getLogger(__name__)
SSE_POLL_SECONDS = 0.25
SSE_KEEPALIVE_SECONDS = 15.0
SSE_MAX_SECONDS = 600.0
MAX_REMEMBERED_TICKETS = 256
_TICKETS_LOCK = threading.Lock()


def _service(http: Request) -> ChatTurnService:
    service = getattr(http.app.state, "chat_turn_service", None)
    if service is None:
        raise HTTPException(status_code=404, detail="Chat turns are not enabled")
    return service


def _refusal_to_http(refusal: ChatTurnRefusal) -> HTTPException:
    code = refusal.code
    if code == "NOT_FOUND":
        return HTTPException(status_code=404, detail="Chat turn not found")
    if code == "REQUEST_INVALID":
        return HTTPException(status_code=422, detail="Chat turn request is invalid")
    if code in ("IDEMPOTENCY_CONFLICT", "TOO_MANY_ATTEMPTS", "TOO_LATE"):
        return HTTPException(status_code=409, detail={"IDEMPOTENCY_CONFLICT": "That request_id was used for another request",
                                                     "TOO_MANY_ATTEMPTS": "That request_id has failed too many times: use a new one",
                                                     "TOO_LATE": "The turn can no longer be cancelled"}[code])
    logger.warning("chat turn store refused: %s", code)
    return HTTPException(status_code=503, detail="Chat turns are temporarily unavailable")


def _tickets(http: Request) -> OrderedDict[str, Any]:
    """The command tickets of turns completed in THIS process (bounded; created at start-up, or here under a lock)."""

    tickets = getattr(http.app.state, "chat_turn_tickets", None)
    if tickets is None:
        with _TICKETS_LOCK:
            tickets = getattr(http.app.state, "chat_turn_tickets", None)
            if tickets is None:
                tickets = OrderedDict()
                http.app.state.chat_turn_tickets = tickets
    return tickets  # type: ignore[no-any-return]


def _read_result(http: Request, turn: ChatTurn) -> tuple[ChatTurnResultSchema | None, bool]:
    """The reply of a COMPLETED turn, read from the memory store by episode id.  ``(None, True)`` when it cannot be read."""

    if turn.state is not TurnState.COMPLETED:
        return None, False
    if turn.episode_id is None:
        return None, True
    try:
        committed = http.app.state.memory_system.get_committed_episodic(turn.episode_id)
    except Exception:  # noqa: BLE001 - an unreadable memory store never fails a status read
        logger.warning("chat turn result unreadable", exc_info=True)
        return None, True
    if committed is None:
        return None, True
    record = committed.record
    settings = getattr(http.app.state, "settings", None)
    loop = getattr(http.app.state, "main_loop", None)
    return ChatTurnResultSchema(episode_id=record.id, response=record.response, valence=record.emotion_valence,
                                arousal=record.emotion_arousal, experience_id=turn.experience_id,
                                model_id=None if settings is None else settings.model.primary_id,
                                adapter_id=getattr(loop, "adapter_id", None)), False


def _response(http: Request, turn: ChatTurn) -> ChatTurnResponse:
    result, unavailable = _read_result(http, turn)
    ticket = _tickets(http).get(turn.request_id)
    driver = _driver(http)
    return ChatTurnResponse(
        request_id=turn.request_id, attempt=turn.attempt, state=turn.state.value, reason=turn.reason, cancel_requested=turn.cancel_requested,
        created_at=turn.created_utc, updated_at=turn.updated_utc, result=result, result_unavailable=unavailable,
        command_ticket=None if ticket is None else CommandTicketSchema(ticket_id=ticket.ticket_id, kind=ticket.kind.value, status=ticket.status.value),
        incarnation=None if driver is None or ticket is None else (driver.incarnation if driver.active else None),
    )


def _completion_hook(http: Request, request_id: str, message: str, chat_session_id: str | None) -> Any:
    """What the synchronous route does right after a committed turn: write the transcript (display only) and tell the R16
    driver (enqueue only).  Runs once, on the runtime worker, for a turn completed in this process; failures are logged."""

    def hook(turn: ChatTurn, outcome: Any) -> None:
        if chat_session_id is not None:
            try:
                _save_exchange(open_chat_log(http), chat_session_id, message, outcome.value)
            except ChatLogUnavailable:
                logger.warning("chat transcript unavailable; the turn stays unsaved there")
        driver = _driver(http)
        if driver is not None:
            ticket = driver.notify_chat_terminal(outcome, message)
            if ticket is not None:
                tickets = _tickets(http)
                with _TICKETS_LOCK:
                    tickets[request_id] = ticket
                    while len(tickets) > MAX_REMEMBERED_TICKETS:
                        tickets.popitem(last=False)

    return hook


@router.post("/chat/turns", response_model=ChatTurnResponse, status_code=202)
def submit_turn(request: ChatTurnRequest, http: Request, response: Response) -> ChatTurnResponse:
    service = _service(http)
    reject_unsupported_attachments(request)  # type: ignore[arg-type]
    if request.chat_session_id is not None:  # an unknown transcript session fails BEFORE the turn is admitted
        try:
            open_chat_log(http).get_session(request.chat_session_id)
        except ChatSessionNotFound:
            raise HTTPException(status_code=404, detail="Chat session not found") from None
        except ChatLogUnavailable:
            logger.warning("chat transcript unavailable; the turn runs unsaved", exc_info=True)
    try:
        selectors = ChatContextSelectors(context_id=request.context_id, client_session_id=request.client_session_id,
                                         interlocutor_key=request.interlocutor_key)
        turn, started = service.submit(
            request.request_id, request.message, selectors, scope={"chat_session_id": request.chat_session_id},
            on_completed=_completion_hook(http, request.request_id, request.message, request.chat_session_id),
        )
    except ChatTurnRefusal as refusal:
        raise _refusal_to_http(refusal) from None
    except (AgentRuntimeAdmissionBlocked, AgentRuntimeQueueFull, AgentRuntimeStopped):
        raise HTTPException(status_code=503, detail="Agent runtime is temporarily unavailable") from None
    except AgentRuntimeDurabilityError as error:
        if error.outcome_indeterminate:  # as the synchronous route: the event may have been admitted, so do not invite a blind resend
            raise HTTPException(status_code=500, detail="Agent mutation durability is indeterminate") from None
        raise HTTPException(status_code=503, detail="Agent runtime durability is temporarily unavailable") from None
    if not started:
        response.status_code = 200  # a resend: the turn it already is
    return _response(http, turn)


@router.get("/chat/turns/{request_id}", response_model=ChatTurnResponse)
def get_turn(request_id: str, http: Request) -> ChatTurnResponse:
    service = _service(http)
    try:
        turn = service.status(request_id)
    except ChatTurnRefusal as refusal:
        raise _refusal_to_http(refusal) from None
    if turn is None:
        raise HTTPException(status_code=404, detail="Chat turn not found")
    return _response(http, turn)


@router.post("/chat/turns/{request_id}/cancel", response_model=ChatTurnResponse)
def cancel_turn(request_id: str, http: Request) -> ChatTurnResponse:
    service = _service(http)
    try:
        return _response(http, service.cancel(request_id))
    except ChatTurnRefusal as refusal:
        raise _refusal_to_http(refusal) from None


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"


@router.get("/chat/turns/{request_id}/events")
async def turn_events(request_id: str, http: Request) -> StreamingResponse:
    """State changes as Server-Sent Events, ending at a final state.  Polls the index (no thread, no partial output)."""

    service = _service(http)
    try:
        if service.status(request_id) is None:
            raise HTTPException(status_code=404, detail="Chat turn not found")
    except ChatTurnRefusal as refusal:
        raise _refusal_to_http(refusal) from None

    async def stream() -> Any:
        last: tuple[int, str, bool] | None = None
        started = time.monotonic()
        quiet_since = started
        while True:
            try:
                # The reads (SQLite, and for a stranded PREPARED turn the Journal check) run in the application's threadpool, as
                # every synchronous route does: they must never block the event loop that serves every other request.
                turn = await run_in_threadpool(service.status, request_id)
            except Exception:  # noqa: BLE001 - the stream ends cleanly; the client can read the state with GET
                yield _sse("error", {"request_id": request_id, "detail": "the turn could not be read"})
                return
            if turn is None:
                yield _sse("gone", {"request_id": request_id})
                return
            key = (turn.attempt, turn.state.value, turn.cancel_requested)
            if key != last:
                last = key
                quiet_since = time.monotonic()
                try:
                    body = await run_in_threadpool(_response, http, turn)
                except Exception:  # noqa: BLE001 - the stream ends cleanly; the client can read the state with GET
                    yield _sse("error", {"request_id": request_id, "detail": "the turn could not be read"})
                    return
                yield _sse("turn", body.model_dump(mode="json"))
            if turn.state in TERMINAL:
                return
            if await http.is_disconnected():
                return
            now = time.monotonic()
            if now - started > SSE_MAX_SECONDS:
                yield _sse("timeout", {"request_id": request_id})
                return
            if now - quiet_since > SSE_KEEPALIVE_SECONDS:
                quiet_since = now
                yield ": keep-alive\n\n"
            await asyncio.sleep(SSE_POLL_SECONDS)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


__all__ = ["router"]
