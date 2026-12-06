"""Process-local, bounded agent event runtime."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from threading import Condition, Thread, current_thread
from typing import Any, Callable, Generic, TypeVar, cast
from uuid import uuid4

from suzka.limits import MAX_PERSISTED_EVENT_SEQUENCE
from suzka.runtime.thread_liveness import ThreadLedger


class AgentEventType(str, Enum):
    CHAT = "chat"
    DEBUG_CHAT = "debug_chat"
    SLEEP = "sleep"
    ADAPTER_EVALUATE = "adapter_evaluate"
    ADAPTER_UPDATE = "adapter_update"
    CONTEXT_UPDATE = "context_update"
    EMOTION_TICK = "emotion_tick"
    VALUE_GOVERNANCE = "value_governance"
    NARRATIVE_REVIEW = "narrative_review"
    SELF_ATTEMPT_REVIEW = "self_attempt_review"
    MOTIVATION_SOURCE_REVIEW = "motivation_source_review"
    GOAL_PROPOSAL_REVIEW = "goal_proposal_review"
    GOAL_ADOPTION_REVIEW = "goal_adoption_review"
    COMMITMENT_PROPOSAL_REVIEW = "commitment_proposal_review"
    COMMITMENT_ACCEPTANCE_REVIEW = "commitment_acceptance_review"
    PLAN_PREVIEW_REVIEW = "plan_preview_review"
    # #370 D0 §6 / IP-6: the operator's one-time, unique R16 driver activation.
    R16_DRIVER_ACTIVATION = "r16_driver_activation"
    # IP-11 (#379 U2b-S): the subject's own Goal proposal from an INTEREST,
    # and the operator's one-time, unique self-Goal activation marker.
    GOAL_SELF_PROPOSAL_REVIEW = "goal_self_proposal_review"
    R16_SELF_GOAL_ACTIVATION = "r16_self_goal_activation"
    # IP-16a-2 (#411 D1 §1): the R18 forward ActionIntent issue for one review
    # lineage. Refused in the soft band (HP-8) by not being admitted there.
    R18_ACTION_INTENT_ISSUE = "r18_action_intent_issue"
    # IP-16a-3 (#411 D1 §1): the R17 forecast for one terminal forward Intent
    # (or a scan for one without). Refused in the soft band like the Intent.
    R17_EXPECTATION_COMMIT = "r17_expectation_commit"
    # IP-17a (#411 D1 r7 §1-§2): the R18 Policy verdict for one adopted
    # forward Intent (or a scan after a cursor). Refused in the soft band.
    R18_POLICY_COMMIT = "r18_policy_commit"
    # IP-17b (#411 D1 r7 §1 / §3): the challenge written at an operator confirm
    # (refused in the soft band) and its expiry (admitted there, HD-6 (a)).
    R18_CHALLENGE_ISSUE = "r18_challenge_issue"
    R18_APPROVAL_EXPIRE = "r18_approval_expire"
    # IP-17c (#411 D1 r7 §1 / §6): nonce consumption + EXECUTION_CLAIM in ONE
    # R07 event, from an operator confirm. Refused in the soft band (HP-8).
    R18_EXECUTION_CLAIM = "r18_execution_claim"
    # IP-18a (#411 D1 r4 §5-§6): the independent Outcome for one adopted
    # claim. ADMITTED in the soft band (HD-18-1): it records a terminal fact.
    R18_OUTCOME_COMMIT = "r18_outcome_commit"
    # IP-19 (#411 D1 r4 / D-R17 §3 / §4): the R17 comparison and attribution
    # of one terminal forward Outcome, and the positive Feedback that follows
    # it. Both are cognition (HP-8, D-R17 §5): ADMITTED in the soft band.
    R17_ASSESSMENT_COMMIT = "r17_assessment_commit"
    R17_FEEDBACK_COMMIT = "r17_feedback_commit"
    # IP-20a (#411 IP-20 D1 r3 §2): the R19 Wake cognition events. All four
    # are ADMITTED in the soft band (D-R19 §8-5, HP-8); only the Scheduler
    # submits them and only while ``r19.enabled`` (§3-3, §8).
    R19_WAKE_MATERIALIZE = "r19_wake_materialize"
    R19_WAKE_CLAIM = "r19_wake_claim"
    R16_WAKE_REVIEW = "r16_wake_review"
    R19_WAKE_TERMINAL = "r19_wake_terminal"
    # IP-21a (#411 IP-21 D1 r3 §3): the R19 Outbox message and the Inbox ACK.
    # Both are bookkeeping, ADMITTED in the soft band (D-R19 §8-5, HP-8).
    R19_WAKE_COMPLETE = "r19_wake_complete"
    R19_INBOX_ACK = "r19_inbox_ack"


class AgentEventSource(str, Enum):
    """Allowlisted origins that cannot become arbitrary request metadata."""

    API_CHAT = "api.chat"
    API_CHAT_DEBUG = "api.chat.debug"
    API_SLEEP_RUN = "api.sleep.run"
    API_CONTEXT_SUSPEND = "api.contexts.suspend"
    API_CONTEXT_RESUME = "api.contexts.resume"
    API_CONTEXT_CLOSE = "api.contexts.close"
    API_CONTEXT_RELATE = "api.contexts.relate"
    API_VALUES_FREEZE = "api.values.freeze"
    API_VALUES_UNFREEZE = "api.values.unfreeze"
    API_VALUES_SEED_ADOPT = "api.values.seed_adopt"
    API_VALUES_ORIGIN_REVIEW = "api.values.origin_review"
    API_VALUES_ROLLBACK = "api.values.rollback"
    API_ADAPTER_EVALUATE = "api.adapters.evaluate"
    API_ADAPTER_TRIAL = "api.adapters.trial"
    API_ADAPTER_APPROVE = "api.adapters.approve"
    API_ADAPTER_ACTIVATE = "api.adapters.activate"
    API_ADAPTER_REJECT = "api.adapters.reject"
    API_ADAPTER_ACCEPT_EVALUATION = "api.adapters.accept_evaluation"
    API_ADAPTER_ROLLBACK = "api.adapters.rollback"
    RUNTIME_EMOTION_TIMER = "runtime.emotion_timer"
    RUNTIME_NARRATIVE_REVIEW = "runtime.narrative_review"
    RUNTIME_SELF_ATTEMPT_REVIEW = "runtime.self_attempt_review"
    RUNTIME_MOTIVATION_SOURCE_REVIEW = "runtime.motivation_source_review"
    RUNTIME_GOAL_PROPOSAL_REVIEW = "runtime.goal_proposal_review"
    RUNTIME_GOAL_ADOPTION_REVIEW = "runtime.goal_adoption_review"
    RUNTIME_COMMITMENT_PROPOSAL_REVIEW = "runtime.commitment_proposal_review"
    RUNTIME_COMMITMENT_ACCEPTANCE_REVIEW = "runtime.commitment_acceptance_review"
    RUNTIME_PLAN_PREVIEW_REVIEW = "runtime.plan_preview_review"
    API_R16_DRIVER_ACTIVATE = "api.r16.driver.activate"
    RUNTIME_GOAL_SELF_PROPOSAL_REVIEW = "runtime.goal_self_proposal_review"
    API_R16_SELF_GOAL_ACTIVATE = "api.r16.self_goal.activate"
    RUNTIME_R18_ACTION_INTENT_ISSUE = "runtime.r18.action_intent_issue"
    RUNTIME_R17_EXPECTATION_COMMIT = "runtime.r17.expectation_commit"
    RUNTIME_R18_POLICY_COMMIT = "runtime.r18.policy_commit"
    API_R18_APPROVAL = "api.r18.approval"
    RUNTIME_R18_APPROVAL_EXPIRE = "runtime.r18.approval_expire"
    RUNTIME_R18_OUTCOME_COMMIT = "runtime.r18.outcome_commit"
    RUNTIME_R17_ASSESSMENT_COMMIT = "runtime.r17.assessment_commit"
    RUNTIME_R17_FEEDBACK_COMMIT = "runtime.r17.feedback_commit"
    RUNTIME_R19_WAKE_MATERIALIZE = "runtime.r19.wake_materialize"
    RUNTIME_R19_WAKE_CLAIM = "runtime.r19.wake_claim"
    RUNTIME_R16_WAKE_REVIEW = "runtime.r16.wake_review"
    RUNTIME_R19_WAKE_TERMINAL = "runtime.r19.wake_terminal"
    RUNTIME_R19_WAKE_COMPLETE = "runtime.r19.wake_complete"
    API_R19_INBOX_ACK = "api.r19.inbox_ack"


class AgentRuntimeStatus(str, Enum):
    CREATED = "created"
    ACCEPTING = "accepting"
    DRAINING = "draining"
    STOPPED = "stopped"
    FAILED = "failed"


class AgentRuntimeDurabilityPhase(str, Enum):
    ADMISSION = "admission"
    STARTED = "started"
    HANDLER_FAILURE = "handler_failure"
    TRANSACTION_PREPARATION = "transaction_preparation"
    INTERNAL_COMMIT = "internal_commit"
    FINALIZATION = "finalization"
    TERMINAL_COMPLETION = "terminal_completion"


@dataclass(frozen=True, slots=True)
class AgentEvent:
    event_id: str
    event_type: AgentEventType
    source: AgentEventSource
    requested_at: datetime
    processing_sequence: int | None = None


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class AgentEventOutcome(Generic[T]):
    event: AgentEvent
    value: T


class _AgentRuntimeEventError(RuntimeError):
    """Base for admission and execution errors that expose only event metadata."""

    def __init__(self, event: AgentEvent) -> None:
        super().__init__("Agent event could not be processed")
        self.event = event


class AgentRuntimeQueueFull(_AgentRuntimeEventError):
    """The bounded pending queue has no admission capacity."""


class AgentRuntimeAdmissionBlocked(_AgentRuntimeEventError):
    """A bounded pre-admission policy intentionally refused the event."""


class AgentRuntimeStopped(_AgentRuntimeEventError):
    """The runtime is not accepting new events."""


class AgentRuntimeExecutionError(_AgentRuntimeEventError):
    """A handler failed before internal commit; the consumer remains available."""


class AgentRuntimeDurabilityError(_AgentRuntimeEventError):
    """A lifecycle checkpoint failed and the runtime entered fail-stop mode.

    ``outcome_indeterminate`` describes the overall operation response boundary; the
    precise durability boundary is represented by ``phase``.
    """

    def __init__(
        self,
        event: AgentEvent,
        phase: AgentRuntimeDurabilityPhase,
        *,
        outcome_indeterminate: bool,
        failure_type: str | None = None,
        published: bool | None = None,
    ) -> None:
        super().__init__(event)
        self.phase = phase
        self.outcome_indeterminate = outcome_indeterminate
        self.failure_type = failure_type
        self.published = published


@dataclass(slots=True)
class _PendingEvent:
    event: AgentEvent
    handler: Callable[[], object]
    future: Future[AgentEventOutcome[object]]


class AgentRuntime:
    """Execute accepted handlers in FIFO order on one process-local thread."""

    def __init__(
        self,
        queue_capacity: int,
        *,
        initial_sequence: int = 0,
        pre_admission_guard: Callable[[AgentEvent], bool | None] | None = None,
        admission_checkpoint: Callable[[AgentEvent], None] | None = None,
        started_checkpoint: Callable[[AgentEvent], None] | None = None,
        preparation_checkpoint: Callable[[AgentEvent, object], object] | None = None,
        internal_commit_checkpoint: Callable[[AgentEvent], object] | None = None,
        finalization_checkpoint: Callable[[AgentEvent, object], None] | None = None,
        terminal_completion_checkpoint: (
            Callable[[AgentEvent, object], None] | None
        ) = None,
        failure_checkpoint: Callable[[AgentEvent], None] | None = None,
        allow_volatile: bool = False,
    ) -> None:
        if (
            isinstance(queue_capacity, bool)
            or not isinstance(queue_capacity, int)
            or queue_capacity <= 0
        ):
            raise ValueError("queue_capacity must be greater than zero")
        if (
            type(initial_sequence) is not int
            or initial_sequence < 0
            or initial_sequence > MAX_PERSISTED_EVENT_SEQUENCE
        ):
            raise ValueError("initial_sequence must be a bounded non-negative integer")
        self._queue_capacity = queue_capacity
        self._pre_admission_guard = pre_admission_guard
        self._admission_checkpoint = admission_checkpoint
        self._started_checkpoint = started_checkpoint
        self._preparation_checkpoint = preparation_checkpoint
        self._internal_commit_checkpoint = internal_commit_checkpoint
        self._finalization_checkpoint = finalization_checkpoint
        self._terminal_completion_checkpoint = terminal_completion_checkpoint
        self._failure_checkpoint = failure_checkpoint
        self._condition = Condition()
        self._pending: deque[_PendingEvent] = deque()
        self._status = AgentRuntimeStatus.CREATED
        self._worker: Thread | None = None
        self._thread_ledger = ThreadLedger()
        self._sequence = initial_sequence
        self._last_admitted_at: datetime | None = None
        self._admission_in_progress = False
        self._active: tuple[_PendingEvent, AgentEvent] | None = None
        self._handler_event: AgentEvent | None = None
        self._failed_phase: AgentRuntimeDurabilityPhase | None = None
        # F15 DC-5: optional observer of the FAILED transition; unset = no
        # behaviour.  See ``set_on_failed``.
        self._on_failed: Callable[[AgentRuntimeDurabilityPhase], None] | None = None
        self._allow_volatile = allow_volatile
        self._durability_configured = all(
            callback is not None
            for callback in (
                admission_checkpoint,
                started_checkpoint,
                preparation_checkpoint,
                internal_commit_checkpoint,
                finalization_checkpoint,
                terminal_completion_checkpoint,
                failure_checkpoint,
            )
        )

    @property
    def status(self) -> AgentRuntimeStatus:
        with self._condition:
            return self._status

    def pending_count(self) -> int:
        """Admitted events waiting for the worker; read-only (#370 D1 E).

        The R16 driver uses this only to defer U2a while other work is
        queued. It never changes runtime state.
        """

        with self._condition:
            return len(self._pending)

    def is_idle(self) -> bool:
        """True when nothing waits, runs or is being admitted; read-only.

        IP-20a (D1 r3 A-17 / HD-20-6 (a)): ``pending_count`` sees waiting
        events only and ``current_event`` works on the worker thread only, so
        the R19 Scheduler thread could not tell a running handler from an
        empty runtime. This reads the runtime's own state under its condition
        lock and changes nothing. A runtime that is not accepting events is
        never idle (a Wake must not be claimed on it).
        """

        with self._condition:
            return (
                self._status is AgentRuntimeStatus.ACCEPTING
                and not self._pending
                and self._active is None
                and not self._admission_in_progress
            )

    def run_at_idle(self, fn: Callable[[], object], timeout_s: float) -> bool:
        """Run ``fn`` while the runtime is idle and nothing can be admitted.

        F15 DC-6 (D1 sec. 5.4): the HARD band admits no event, so no terminal
        completion ever reaches the compaction that runs there; maintenance
        has to run when the worker is idle.  Waits up to ``timeout_s`` for
        "accepting, nothing pending, nothing active, no admission in progress",
        then runs ``fn`` UNDER the runtime's condition lock: ``submit`` blocks
        for the duration, so no event interleaves with ``fn``.  Lock order is
        the same as ``submit`` (runtime condition, then Journal lock).

        Returns False without running ``fn`` on a timeout or when the runtime
        is not accepting (never started, draining, stopped or failed).  An
        exception ``fn`` raises propagates (the lock is released).  Must not
        be called from the worker thread or from an admission collaborator
        (it would wait for itself)."""

        with self._condition:
            if current_thread() is self._worker:
                raise RuntimeError("run_at_idle cannot run on the runtime worker")

            def idle_or_gone() -> bool:
                return self._status is not AgentRuntimeStatus.ACCEPTING or (
                    not self._pending
                    and self._active is None
                    and not self._admission_in_progress
                )

            if not self._condition.wait_for(idle_or_gone, max(0.0, timeout_s)):
                return False
            if self._status is not AgentRuntimeStatus.ACCEPTING:
                return False
            fn()
            return True

    def current_event(self) -> AgentEvent | None:
        """Return the event only while its handler runs on the worker thread."""

        with self._condition:
            if current_thread() is not self._worker:
                return None
            return self._handler_event

    def start(self) -> None:
        with self._condition:
            if self._status in {
                AgentRuntimeStatus.DRAINING,
                AgentRuntimeStatus.STOPPED,
                AgentRuntimeStatus.FAILED,
            }:
                raise RuntimeError("AgentRuntime cannot be restarted")
            if self._status is AgentRuntimeStatus.ACCEPTING:
                return
            if self._sequence >= MAX_PERSISTED_EVENT_SEQUENCE:
                raise RuntimeError("AgentRuntime processing sequence is exhausted")
            if not self._durability_configured and not self._allow_volatile:
                raise RuntimeError(
                    "AgentRuntime durability lifecycle is not configured"
                )
            self._status = AgentRuntimeStatus.ACCEPTING
            self._worker = Thread(
                target=self._consume,
                name="suzka-agent-runtime",
                daemon=True,
            )
            worker = self._worker
            try:
                worker.start()
            except BaseException:
                self._worker = None
                self._status = AgentRuntimeStatus.CREATED
                raise
            self._thread_ledger.register(worker)

    def set_on_failed(
        self, callback: Callable[[AgentRuntimeDurabilityPhase], None] | None
    ) -> None:
        """Install the FAILED observer (F15 DC-5; ``None`` removes it).

        ``callback(phase)`` runs once per fail-stop, right after the status
        flips, on whichever thread failed the runtime and UNDER the runtime's
        condition lock: it must be non-blocking and must not call back into
        this runtime.  An exception it raises is swallowed.  When the runtime
        is already FAILED the callback runs at once, so a failure that happened
        before installation is not missed.  It never changes the runtime:
        ``start()`` still refuses a FAILED instance."""

        with self._condition:
            self._on_failed = callback
            if callback is not None and self._status is AgentRuntimeStatus.FAILED:
                self._notify_failed_locked(self._failed_phase)

    def _notify_failed_locked(
        self, phase: AgentRuntimeDurabilityPhase | None
    ) -> None:
        callback = self._on_failed
        if callback is None or phase is None:
            return
        try:
            callback(phase)
        except Exception:
            pass

    def threads_alive(self) -> tuple[str, ...]:
        """Names of this runtime's threads that are still alive (read-only;
        remembers a worker that ``shutdown()`` or a failure has forgotten)."""

        return self._thread_ledger.alive()

    def configure_durability(
        self,
        *,
        initial_sequence: int,
        pre_admission_guard: Callable[[AgentEvent], bool | None] | None = None,
        admission_checkpoint: Callable[[AgentEvent], None],
        started_checkpoint: Callable[[AgentEvent], None],
        preparation_checkpoint: Callable[[AgentEvent, object], object],
        internal_commit_checkpoint: Callable[[AgentEvent], object],
        finalization_checkpoint: Callable[[AgentEvent, object], None],
        terminal_completion_checkpoint: Callable[[AgentEvent, object], None],
        failure_checkpoint: Callable[[AgentEvent], None],
    ) -> None:
        """Bind mandatory durable lifecycle collaborators before startup."""

        if (
            type(initial_sequence) is not int
            or initial_sequence < 0
            or initial_sequence > MAX_PERSISTED_EVENT_SEQUENCE
        ):
            raise ValueError("initial_sequence must be a bounded non-negative integer")
        with self._condition:
            if self._status is not AgentRuntimeStatus.CREATED:
                raise RuntimeError(
                    "AgentRuntime durability must be configured before start"
                )
            self._sequence = initial_sequence
            self._pre_admission_guard = pre_admission_guard
            self._admission_checkpoint = admission_checkpoint
            self._started_checkpoint = started_checkpoint
            self._preparation_checkpoint = preparation_checkpoint
            self._internal_commit_checkpoint = internal_commit_checkpoint
            self._finalization_checkpoint = finalization_checkpoint
            self._terminal_completion_checkpoint = terminal_completion_checkpoint
            self._failure_checkpoint = failure_checkpoint
            self._durability_configured = True

    def submit(
        self,
        event_type: AgentEventType,
        source: AgentEventSource,
        handler: Callable[[], T],
    ) -> Future[AgentEventOutcome[T]]:
        if not isinstance(event_type, AgentEventType):
            raise TypeError("event_type must be an AgentEventType")
        if not isinstance(source, AgentEventSource):
            raise TypeError("source must be an AgentEventSource")
        event_id = str(uuid4())
        with self._condition:
            # Bind the shared event time at the same serialized boundary that
            # orders acceptance and FIFO enqueue, not at producer entry.
            event = AgentEvent(
                event_id=event_id,
                event_type=event_type,
                source=source,
                requested_at=datetime.now(timezone.utc),
            )
            future: Future[AgentEventOutcome[T]] = Future()
            pending = _PendingEvent(
                event,
                cast(Callable[[], object], handler),
                cast(Future[AgentEventOutcome[object]], future),
            )
            if self._status is not AgentRuntimeStatus.ACCEPTING:
                raise AgentRuntimeStopped(event)
            if len(self._pending) >= self._queue_capacity:
                raise AgentRuntimeQueueFull(event)
            if self._sequence + len(self._pending) >= MAX_PERSISTED_EVENT_SEQUENCE:
                raise AgentRuntimeAdmissionBlocked(event)
            if (
                self._last_admitted_at is not None
                and event.requested_at < self._last_admitted_at
            ):
                # A backward wall clock is not new ordered event evidence.
                # Refuse before any acceptance collaborator; never clamp time.
                raise AgentRuntimeAdmissionBlocked(event)
            if self._admission_in_progress:
                raise AgentRuntimeAdmissionBlocked(event)
            # The condition uses an RLock: prevent collaborators from recursively
            # admitting an event ahead of the event whose acceptance they inspect.
            self._admission_in_progress = True
            try:
                if self._pre_admission_guard is not None:
                    try:
                        admitted = self._pre_admission_guard(event)
                    except Exception as error:
                        guard_error = self._durability_error(
                            event, AgentRuntimeDurabilityPhase.ADMISSION, error, False
                        )
                        self._fail_stop_locked(
                            phase=AgentRuntimeDurabilityPhase.ADMISSION
                        )
                        raise guard_error
                    if admitted is False:
                        raise AgentRuntimeAdmissionBlocked(event)
                if self._admission_checkpoint is not None:
                    durability_error: AgentRuntimeDurabilityError | None = None
                    try:
                        self._admission_checkpoint(event)
                    except Exception as error:
                        durability_error = self._durability_error(
                            event,
                            AgentRuntimeDurabilityPhase.ADMISSION,
                            error,
                            False,
                        )
                    if durability_error is not None:
                        self._fail_stop_locked(
                            phase=AgentRuntimeDurabilityPhase.ADMISSION
                        )
                        raise durability_error
                self._pending.append(pending)
                self._last_admitted_at = event.requested_at
                self._condition.notify()
            finally:
                self._admission_in_progress = False
        return future

    def shutdown(self) -> None:
        """Stop admission and wait until every accepted event has been handled."""
        with self._condition:
            if self._status is AgentRuntimeStatus.CREATED:
                self._status = AgentRuntimeStatus.STOPPED
                return
            if self._status is AgentRuntimeStatus.ACCEPTING:
                self._status = AgentRuntimeStatus.DRAINING
            worker = self._worker
            self._condition.notify_all()
        if worker is not None and worker is not current_thread():
            worker.join()

    def _invoke_handler(self, pending: _PendingEvent, event: AgentEvent) -> object:
        with self._condition:
            self._handler_event = event
        try:
            return pending.handler()
        finally:
            with self._condition:
                self._handler_event = None

    def _consume(self) -> None:
        while True:
            with self._condition:
                while (
                    not self._pending and self._status is AgentRuntimeStatus.ACCEPTING
                ):
                    self._condition.wait()
                if not self._pending:
                    if self._status is AgentRuntimeStatus.FAILED:
                        self._condition.notify_all()
                        return
                    self._status = AgentRuntimeStatus.STOPPED
                    self._condition.notify_all()
                    return
                if self._sequence >= MAX_PERSISTED_EVENT_SEQUENCE:
                    self._fail_stop_locked(phase=AgentRuntimeDurabilityPhase.STARTED)
                    continue
                pending = self._pending.popleft()
                self._sequence += 1
                event = replace(pending.event, processing_sequence=self._sequence)
                self._active = (pending, event)
            if self._started_checkpoint is not None:
                try:
                    self._started_checkpoint(event)
                except Exception as error:
                    durability_error = self._durability_error(
                        event, AgentRuntimeDurabilityPhase.STARTED, error, False
                    )
                    with self._condition:
                        self._fail_stop_locked(durability_error)
                    return
            with self._condition:
                if self._status is AgentRuntimeStatus.FAILED:
                    self._set_exception(
                        pending.future,
                        AgentRuntimeDurabilityError(
                            event,
                            self._failed_phase or AgentRuntimeDurabilityPhase.ADMISSION,
                            outcome_indeterminate=False,
                        ),
                    )
                    self._finish_active_locked()
                    return
            try:
                value = self._invoke_handler(pending, event)
            except Exception as error:
                if self._failure_checkpoint is not None:
                    try:
                        self._failure_checkpoint(event)
                    except Exception as checkpoint_error:
                        durability_error = self._durability_error(
                            event,
                            AgentRuntimeDurabilityPhase.HANDLER_FAILURE,
                            checkpoint_error,
                            True,
                        )
                        with self._condition:
                            self._fail_stop_locked(durability_error)
                        return
                wrapped = AgentRuntimeExecutionError(event)
                wrapped.__cause__ = error
                self._set_exception(pending.future, wrapped)
                self._finish_active()
            else:
                try:
                    public_value = (
                        self._preparation_checkpoint(event, value)
                        if self._preparation_checkpoint is not None
                        else value
                    )
                except Exception as error:
                    durability_error = self._durability_error(
                        event,
                        AgentRuntimeDurabilityPhase.TRANSACTION_PREPARATION,
                        error,
                        True,
                    )
                    if self._failure_checkpoint is not None:
                        try:
                            self._failure_checkpoint(event)
                        except Exception as checkpoint_error:
                            durability_error = self._durability_error(
                                event,
                                AgentRuntimeDurabilityPhase.TRANSACTION_PREPARATION,
                                checkpoint_error,
                                True,
                            )
                    with self._condition:
                        self._fail_stop_locked(durability_error)
                    return
                try:
                    evidence = (
                        self._internal_commit_checkpoint(event)
                        if self._internal_commit_checkpoint is not None
                        else None
                    )
                except Exception as error:
                    durability_error = self._durability_error(
                        event,
                        AgentRuntimeDurabilityPhase.INTERNAL_COMMIT,
                        error,
                        True,
                    )
                    with self._condition:
                        self._fail_stop_locked(durability_error)
                    return
                for phase, checkpoint in (
                    (
                        AgentRuntimeDurabilityPhase.FINALIZATION,
                        self._finalization_checkpoint,
                    ),
                    (
                        AgentRuntimeDurabilityPhase.TERMINAL_COMPLETION,
                        self._terminal_completion_checkpoint,
                    ),
                ):
                    try:
                        if checkpoint is not None:
                            checkpoint(event, evidence)
                    except Exception as error:
                        durability_error = self._durability_error(
                            event, phase, error, True
                        )
                        with self._condition:
                            self._fail_stop_locked(durability_error)
                        return
                self._set_result(pending.future, AgentEventOutcome(event, public_value))
                self._finish_active()

    @staticmethod
    def _durability_error(
        event: AgentEvent,
        phase: AgentRuntimeDurabilityPhase,
        error: Exception,
        outcome_indeterminate: bool,
    ) -> AgentRuntimeDurabilityError:
        raw_failure_type = type(error).__name__
        failure_type = raw_failure_type if raw_failure_type.isidentifier() else None
        published = getattr(error, "published", None)
        if not isinstance(published, bool):
            published = None
        return AgentRuntimeDurabilityError(
            event,
            phase,
            outcome_indeterminate=outcome_indeterminate,
            failure_type=failure_type,
            published=published,
        )

    def _fail_stop_locked(
        self,
        current_error: AgentRuntimeDurabilityError | None = None,
        *,
        phase: AgentRuntimeDurabilityPhase | None = None,
    ) -> None:
        self._status = AgentRuntimeStatus.FAILED
        failure_phase = phase or (
            current_error.phase
            if current_error is not None
            else AgentRuntimeDurabilityPhase.TERMINAL_COMPLETION
        )
        self._failed_phase = failure_phase
        if self._active is not None and current_error is not None:
            pending, _event = self._active
            self._set_exception(pending.future, current_error)
        while self._pending:
            pending = self._pending.popleft()
            self._set_exception(
                pending.future,
                AgentRuntimeDurabilityError(
                    pending.event,
                    failure_phase,
                    outcome_indeterminate=False,
                ),
            )
        self._condition.notify_all()
        self._notify_failed_locked(failure_phase)

    def _finish_active_locked(self) -> None:
        self._active = None
        self._condition.notify_all()

    def _finish_active(self) -> None:
        with self._condition:
            self._finish_active_locked()

    @staticmethod
    def _set_exception(future: Future[Any], error: BaseException) -> None:
        try:
            future.set_exception(error)
        except InvalidStateError:
            pass

    @staticmethod
    def _set_result(future: Future[Any], result: object) -> None:
        try:
            future.set_result(result)
        except InvalidStateError:
            pass
