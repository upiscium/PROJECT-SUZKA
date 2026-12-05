"""R23 (#546, unit 23b-2): asynchronous chat turns on top of ``AgentRuntime``, indexed by ``ChatTurnStore``.

``submit`` records the turn (idempotent on the client's ``request_id``), hands ONE handler to ``runtime.submit`` and returns
at once; ``status`` reads the index; ``cancel`` asks for a stop.  The runtime, the coordinator, start-up recovery and every
participant are unchanged: this module only wraps the same ``main_loop.chat`` the synchronous route already runs.

The handler (runs on the runtime's worker thread, inside the serialized handler slot):

1. ``store.start`` binds the runtime event (``current_event()``) to the turn.  A turn cancelled while it waited, or replaced
   by a newer attempt, is not startable: the handler leaves WITHOUT calling the model.
2. a cancel checkpoint, then ``main_loop.chat`` (the slow part: the model; it cannot be interrupted, only its result dropped);
3. a cancel checkpoint and ``store.prepare`` with the transaction the coordinator will derive.  This is the ONE moment the
   cancel and the commit race, and the store decides it atomically: a cancel that got there first makes the handler raise
   ``TurnCancelled`` (the runtime's failure checkpoint then restores the committed in-memory state and records the event as
   failed, so a cancelled turn leaves no STATE behind: no memory, experience or session record, the emotion and working memory restored; what remains is the model call itself and a failed event in the Journal, exactly what a model error leaves today); after ``prepare`` a cancel is ``TOO_LATE`` and the turn completes.

When the runtime settles the future, ``_settle`` records the end: COMPLETED with the transaction, CANCELLED, or FAILED.  It
fails a RUNNING turn on its own word (nothing was handed to the coordinator) and a PREPARED one only on the Journal's
(``journal_outcome``, if given); a durability error leaves the turn as it is for the start-up pass
(``chat_turn_recovery.settle_from_journal``).  Nothing here stores or logs message text: only ids, states and reason codes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
import logging
from typing import Any

from suzka.runtime.agent_runtime import (
    AgentEvent,
    AgentEventSource,
    AgentEventType,
    AgentRuntime,
    AgentRuntimeAdmissionBlocked,
    AgentRuntimeDurabilityError,
    AgentRuntimeExecutionError,
    AgentRuntimeQueueFull,
    AgentRuntimeStopped,
)
from suzka.runtime.chat_context import ChatContextSelectors
from suzka.runtime.chat_turn_recovery import JournalOutcome
from suzka.runtime.chat_turn_store import ChatTurn, ChatTurnRefusal, ChatTurnStore, TurnState
from suzka.runtime.transaction_coordinator import TransactionCoordinator

LOGGER = logging.getLogger(__name__)
_ADMISSION_ERRORS = (AgentRuntimeAdmissionBlocked, AgentRuntimeQueueFull, AgentRuntimeStopped, AgentRuntimeDurabilityError)


class TurnCancelled(Exception):
    """Raised inside the handler to stop a turn before anything is handed to the coordinator."""


def request_digest(message: str, selectors: ChatContextSelectors | None, scope: Mapping[str, str | None] | None) -> str:
    """The digest that makes a resend recognisable (same ``request_id``, same request) without keeping any text."""

    document = {
        "message": message,
        "context_id": None if selectors is None else selectors.context_id,
        "client_session_id": None if selectors is None else selectors.client_session_id,
        "interlocutor_key": None if selectors is None else selectors.interlocutor_key,
        "scope": dict(sorted((scope or {}).items())),
    }
    return hashlib.sha256(json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class ChatTurnService:
    def __init__(self, store: ChatTurnStore, runtime: AgentRuntime, main_loop: Any, *,
                 journal_outcome: Callable[[ChatTurn], JournalOutcome] | None = None) -> None:
        self.store = store
        self.runtime = runtime
        self.main_loop = main_loop
        self._journal_outcome = journal_outcome

    # ------------------------------------------------------------------ the client's three actions

    def submit(self, request_id: str, message: str, selectors: ChatContextSelectors | None = None, *,
               scope: Mapping[str, str | None] | None = None,
               on_completed: Callable[[ChatTurn, Any], None] | None = None) -> tuple[ChatTurn, bool]:
        """Accept the turn and start it.  Returns ``(turn, started)``: ``started`` is False for a resend that found the turn
        already known (live, COMPLETED or CANCELLED).  A runtime that cannot take the event (queue full, stopping, durability)
        fails the attempt as ADMISSION_REFUSED (a resend then starts the next attempt) and re-raises for the caller to map.
        ``on_completed(turn, public_result)`` runs once, on the runtime's worker thread, right after the turn is recorded
        COMPLETED in THIS process (the transcript write and the R16 hook of the synchronous route belong here).  It never
        runs for a turn that was completed by a later start-up pass, and a failure in it is logged, never raised.

        (Between ``accept`` and ``runtime.submit`` the turn is QUEUED with no handler yet: a concurrent resend sees ``started``
        False for a turn whose submit may still be refused, and a crash there is closed by the start-up pass.)"""

        turn, created = self.store.accept(request_id, request_digest(message, selectors, scope))
        if not created:
            return turn, False
        try:
            future = self.runtime.submit(AgentEventType.CHAT, AgentEventSource.API_CHAT, self._handler(request_id, turn.attempt, message, selectors))
        except _ADMISSION_ERRORS:
            try:
                self.store.fail(request_id, turn.attempt, "ADMISSION_REFUSED")  # still QUEUED: it never ran
            except ChatTurnRefusal:
                pass  # cancelled in the meantime (final already) or the row moved: the caller still gets the admission error
            except Exception:  # noqa: BLE001 - a store problem must not hide the runtime's refusal
                LOGGER.warning("chat turn %s: the refusal could not be recorded", request_id)
            raise
        future.add_done_callback(lambda done: self._settle(request_id, turn.attempt, done, on_completed))
        return turn, True

    def status(self, request_id: str) -> ChatTurn | None:
        """The turn as the index has it.  A PREPARED turn is first checked against the Journal (when a ``journal_outcome`` was
        given): a commit whose ``complete`` could not be recorded (or a transaction that aborted) is repaired here, not only at
        the next start-up.  OPEN and UNKNOWN stay as they are."""

        turn = self.store.get(request_id)
        if turn is None or turn.state is not TurnState.PREPARED or self._journal_outcome is None or turn.transaction_id is None:
            return turn
        try:
            outcome = self._journal_outcome(turn)
            if outcome is JournalOutcome.COMMITTED:
                return self.store.complete(request_id, turn.attempt, turn.transaction_id)
            if outcome is JournalOutcome.NOT_COMMITTED:
                return self.store.fail(request_id, turn.attempt, "ABORTED", journal_confirmed=True)
        except Exception as error:  # noqa: BLE001 - reading status never fails because the repair did
            LOGGER.warning("chat turn %s: the status check could not repair it (%s)", request_id, type(error).__name__)
        return self.store.get(request_id)

    def cancel(self, request_id: str) -> ChatTurn:
        """Ask for a stop (see ``ChatTurnStore.request_cancel``): a waiting turn is cancelled at once, a running one at its
        next checkpoint, a prepared or finished one is ``TOO_LATE``."""

        return self.store.request_cancel(request_id)

    # ------------------------------------------------------------------ the handler and its settlement

    def _handler(self, request_id: str, attempt: int, message: str, selectors: ChatContextSelectors | None) -> Callable[[], object]:
        def run() -> object:
            event = self.runtime.current_event()
            if event is None:
                raise RuntimeError("a chat turn handler runs on the runtime worker")
            try:
                self.store.start(request_id, attempt, event.event_id)
            except ChatTurnRefusal as refusal:
                if refusal.code in ("ILLEGAL_TRANSITION", "STALE_ATTEMPT"):  # cancelled while it waited, or replaced: do not run
                    raise TurnCancelled from None
                raise
            if self.store.cancel_pending(request_id, attempt):
                raise TurnCancelled
            result = self.main_loop.chat(message, selectors=selectors)
            if self.store.cancel_pending(request_id, attempt):
                raise TurnCancelled  # the model's answer is dropped: nothing was handed to the coordinator
            try:
                self.store.prepare(request_id, attempt, self._transaction_id(event, result))
            except ChatTurnRefusal as refusal:
                if refusal.code in ("CANCEL_REQUESTED", "STALE_ATTEMPT"):  # the cancel won the race
                    raise TurnCancelled from None
                raise
            return result

        return run

    @staticmethod
    def _transaction_id(event: AgentEvent, result: Any) -> str:
        return TransactionCoordinator.derive_transaction_id(event, result.transaction_kind)

    def _settle(self, request_id: str, attempt: int, future: Any, on_completed: Callable[[ChatTurn, Any], None] | None = None) -> None:
        """The runtime's done-callback.  Never raises: a failure here is logged by code and left for the start-up pass."""

        try:
            self._record(request_id, attempt, future, on_completed)
        except Exception as error:  # noqa: BLE001 - a callback must not raise; the start-up settle repairs what this could not
            LOGGER.warning("chat turn %s not settled (%s); the start-up pass will", request_id, type(error).__name__)

    def _record(self, request_id: str, attempt: int, future: Any, on_completed: Callable[[ChatTurn, Any], None] | None) -> None:
        if not future.done():  # a done-callback only gets finished futures; never block the worker on one that is not
            return
        try:
            outcome = future.result()
        except AgentRuntimeExecutionError as error:  # the handler failed before the internal commit
            if isinstance(error.__cause__, TurnCancelled):
                self.store.settle_cancelled(request_id, attempt)
                return
            self._fail_after_handler_error(request_id, attempt)
            return
        except AgentRuntimeDurabilityError as durability:  # the runtime fail-stopped: the Journal decides, at start-up
            if not durability.outcome_indeterminate:  # ...except a turn whose handler never started: it cannot have committed
                turn = self.store.get(request_id)
                if turn is not None and turn.attempt == attempt and turn.state is TurnState.QUEUED:
                    self.store.fail(request_id, attempt, "INTERRUPTED")
            return
        except BaseException:  # cancelled future, interpreter shutdown: nothing to record
            return
        # In production the future's value is the PUBLIC result (the runtime has already materialised it), not the
        # CoordinatedResult: the transaction to complete is the one the handler stored when it prepared the turn.
        turn = self.store.get(request_id)
        if turn is None or turn.attempt != attempt or turn.state is not TurnState.PREPARED or turn.transaction_id is None:
            return
        public = getattr(outcome, "value", None)
        episode_id, experience_id = getattr(public, "episode_id", None), getattr(public, "experience_id", None)
        try:  # the ids of what the turn committed (never text); an id of an unexpected form is left out, not trusted
            done = self.store.complete(request_id, attempt, turn.transaction_id, episode_id=episode_id, experience_id=experience_id)
        except ChatTurnRefusal as refusal:
            if refusal.code != "REQUEST_INVALID":
                raise
            done = self.store.complete(request_id, attempt, turn.transaction_id)
        if on_completed is not None:
            try:
                on_completed(done, public)
            except Exception as error:  # noqa: BLE001 - a hook never fails the turn or the runtime
                LOGGER.warning("chat turn %s: the completion hook failed (%s)", request_id, type(error).__name__)

    def _fail_after_handler_error(self, request_id: str, attempt: int) -> None:
        turn = self.store.get(request_id)
        if turn is None or turn.attempt != attempt:
            return
        if turn.state is TurnState.RUNNING or turn.state is TurnState.QUEUED:
            if turn.cancel_requested:  # the client was told the cancel was accepted: that is how this turn ends, whatever raised
                self.store.settle_cancelled(request_id, attempt)
            else:
                self.store.fail(request_id, attempt, "HANDLER_FAILED")  # nothing was handed to the coordinator
        elif turn.state is TurnState.PREPARED and self._journal_outcome is not None:
            outcome = self._journal_outcome(turn)
            if outcome is JournalOutcome.NOT_COMMITTED:
                self.store.fail(request_id, attempt, "ABORTED", journal_confirmed=True)
            # COMMITTED / OPEN / UNKNOWN: left for the start-up pass, which reads the Journal


__all__ = ["ChatTurnService", "TurnCancelled", "request_digest"]
