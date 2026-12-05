"""R23b-2 (#546): asynchronous chat turns on a real AgentRuntime worker, indexed by a real ChatTurnStore.

A fake main loop stands in for the model (it can block on an Event); everything else is real: the runtime thread, the
submit/Future protocol, ``current_event()``, the store's triggers.  No model, no GPU."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import uuid
from typing import Any, Callable

import pytest

from suzka.runtime import CoordinatedResult, TransactionKind
from suzka.runtime.agent_runtime import (
    AgentRuntime,
    AgentRuntimeDurabilityError,
    AgentRuntimeDurabilityPhase,
    AgentRuntimeExecutionError,
    AgentRuntimeQueueFull,
)
from suzka.runtime.chat_context import ChatContextSelectors
from suzka.runtime.chat_turn_recovery import JournalOutcome
from suzka.runtime.chat_turn_service import ChatTurnService, request_digest
from suzka.runtime.chat_turn_store import ChatTurnRefusal, ChatTurnStore, TurnState
from suzka.runtime.transaction_coordinator import TransactionCoordinator


class FakeMainLoop:
    """``chat`` returns a CoordinatedResult like the real one; a test can make it wait, fail or count."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()  # by default it answers at once
        self.fail_with: Exception | None = None

    def chat(self, message: str, selectors: ChatContextSelectors | None = None) -> CoordinatedResult[str]:
        self.calls.append(message)
        self.entered.set()
        assert self.release.wait(10), "the test never released the model"
        if self.fail_with is not None:
            raise self.fail_with
        return CoordinatedResult("public reply", (SimpleNamespace(),))  # type: ignore[arg-type]


class Rig:
    def __init__(self, tmp_path: Path, capacity: int = 8, journal_outcome: Callable[[Any], JournalOutcome] | None = None,
                 public: Callable[[Any], object] | None = None, episode_id_of: Callable[[Any], str | None] | None = None) -> None:
        self.runtime = AgentRuntime(capacity)
        self.failures: list[object] = []

        def nothing(_event: object) -> None:
            return None

        def failed(event: object) -> None:  # the real server restores the committed state here and appends the FAILED record
            self.failures.append(event)

        self.runtime.configure_durability(  # the real worker thread and Future protocol; the Journal side is a no-op here
            initial_sequence=0, admission_checkpoint=nothing, started_checkpoint=nothing, preparation_checkpoint=lambda _event, value: value if public is None else public(value),
            internal_commit_checkpoint=nothing, finalization_checkpoint=lambda _event, _evidence: None,
            terminal_completion_checkpoint=lambda _event, _evidence: None, failure_checkpoint=failed,
        )
        self.runtime.start()
        self.store = ChatTurnStore(tmp_path / "turns.sqlite3")
        self.loop = FakeMainLoop()
        self.service = ChatTurnService(self.store, self.runtime, self.loop, journal_outcome=journal_outcome, episode_id_of=episode_id_of)

    def wait_state(self, request_id: str, *states: TurnState, timeout: float = 10.0) -> Any:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            turn = self.store.get(request_id)
            if turn is not None and turn.state in states:
                return turn
            time.sleep(0.005)
        raise AssertionError(f"{request_id} never reached {states}: {self.store.get(request_id)}")

    def close(self) -> None:
        self.loop.release.set()
        self.runtime.shutdown()


@pytest.fixture
def rig(tmp_path: Path):  # type: ignore[no-untyped-def]
    value = Rig(tmp_path)
    yield value
    value.close()


def test_a_turn_runs_to_completion_and_a_resend_is_the_same_turn(rig: Rig) -> None:
    turn, started = rig.service.submit("req-1", "hello")
    assert started is True and turn.state is TurnState.QUEUED and turn.attempt == 1
    done = rig.wait_state("req-1", TurnState.COMPLETED)
    assert done.transaction_id is not None and done.event_id is not None and done.attempt == 1
    assert rig.loop.calls == ["hello"]
    again, started_again = rig.service.submit("req-1", "hello")
    assert started_again is False and again == done and rig.loop.calls == ["hello"]  # a resend never runs the model twice
    with pytest.raises(ChatTurnRefusal) as caught:
        rig.service.submit("req-1", "something else")
    assert caught.value.code == "IDEMPOTENCY_CONFLICT"
    assert rig.store.events("req-1") == [(None, "QUEUED", "ACCEPTED"), ("QUEUED", "RUNNING", "STARTED"), ("RUNNING", "PREPARED", "PREPARED"),
                                         ("PREPARED", "COMPLETED", "COMPLETED")]


def test_submit_returns_before_the_model_answers(rig: Rig) -> None:
    rig.loop.release.clear()
    turn, started = rig.service.submit("slow", "think")
    assert started is True and rig.store.get("slow").state in (TurnState.QUEUED, TurnState.RUNNING)  # type: ignore[union-attr]
    assert rig.loop.entered.wait(10)
    assert rig.service.status("slow").state is TurnState.RUNNING  # type: ignore[union-attr]
    rig.loop.release.set()
    rig.wait_state("slow", TurnState.COMPLETED)


def test_a_waiting_turn_that_is_cancelled_never_reaches_the_model(rig: Rig) -> None:
    rig.loop.release.clear()
    rig.service.submit("blocker", "first")
    assert rig.loop.entered.wait(10)  # the worker is busy with the first turn
    rig.service.submit("waiting", "second")
    assert rig.service.cancel("waiting").state is TurnState.CANCELLED
    rig.loop.release.set()
    rig.wait_state("blocker", TurnState.COMPLETED)
    time.sleep(0.2)  # the second handler has had its turn and left
    assert rig.loop.calls == ["first"]  # the model never saw the cancelled turn
    assert rig.store.get("waiting").state is TurnState.CANCELLED  # type: ignore[union-attr]


def test_a_running_turn_that_is_cancelled_drops_its_answer_and_commits_nothing(rig: Rig) -> None:
    rig.loop.release.clear()
    rig.service.submit("running", "think hard")
    assert rig.loop.entered.wait(10)
    flagged = rig.service.cancel("running")
    assert flagged.state is TurnState.RUNNING and flagged.cancel_requested is True
    rig.loop.release.set()
    final = rig.wait_state("running", TurnState.CANCELLED)
    assert final.transaction_id is None  # it never got as far as handing a transaction to the coordinator
    assert rig.store.events("running")[-1] == ("RUNNING", "CANCELLED", "CANCELLED")
    # the cancelled request_id is final: a resend gets the same CANCELLED turn, the model is not asked again
    again, started = rig.service.submit("running", "think hard")
    assert started is False and again.state is TurnState.CANCELLED and rig.loop.calls == ["think hard"]


def test_a_cancel_after_the_turn_is_prepared_is_too_late(rig: Rig) -> None:
    rig.service.submit("done", "hi")
    rig.wait_state("done", TurnState.COMPLETED)
    with pytest.raises(ChatTurnRefusal) as caught:
        rig.service.cancel("done")
    assert caught.value.code == "TOO_LATE"


def test_a_failed_turn_is_failed_and_a_resend_starts_the_next_attempt(rig: Rig) -> None:
    rig.loop.fail_with = RuntimeError("the model fell over")
    rig.service.submit("flaky", "try")
    failed = rig.wait_state("flaky", TurnState.FAILED)
    assert failed.reason == "HANDLER_FAILED" and failed.attempt == 1 and failed.transaction_id is None
    rig.loop.fail_with = None
    second, started = rig.service.submit("flaky", "try")  # the client retries with the SAME request_id
    assert started is True and second.attempt == 2
    done = rig.wait_state("flaky", TurnState.COMPLETED)
    assert done.attempt == 2 and rig.loop.calls == ["try", "try"]
    assert rig.store.events("flaky", 1)[-1] == ("RUNNING", "FAILED", "HANDLER_FAILED")  # attempt 1 stays as it ended


def test_a_runtime_that_cannot_take_the_event_fails_the_attempt_and_a_resend_retries(tmp_path: Path) -> None:
    rig = Rig(tmp_path, capacity=1)
    try:
        rig.loop.release.clear()
        rig.service.submit("running", "a")
        assert rig.loop.entered.wait(10)
        rig.service.submit("queued", "b")  # fills the one queue slot
        with pytest.raises(AgentRuntimeQueueFull):
            rig.service.submit("refused", "c")
        refused = rig.store.get("refused")
        assert refused is not None and refused.state is TurnState.FAILED and refused.reason == "ADMISSION_REFUSED"
        rig.loop.release.set()
        rig.wait_state("queued", TurnState.COMPLETED)
        second, started = rig.service.submit("refused", "c")
        assert started is True and second.attempt == 2
        rig.wait_state("refused", TurnState.COMPLETED)
    finally:
        rig.close()


def test_a_late_callback_of_an_earlier_attempt_cannot_touch_the_new_attempt(rig: Rig) -> None:
    rig.loop.fail_with = RuntimeError("boom")
    rig.service.submit("r", "x")
    rig.wait_state("r", TurnState.FAILED)
    rig.loop.fail_with = None
    rig.loop.entered.clear()  # attempt 1 had set it
    rig.loop.release.clear()
    rig.service.submit("r", "x")  # attempt 2, held at the model
    assert rig.loop.entered.wait(10)
    stale = Future()  # type: ignore[var-annotated]
    stale.set_exception(AgentRuntimeExecutionError(SimpleNamespace(event_id="e", processing_sequence=1)))  # type: ignore[arg-type]
    rig.service._settle("r", 1, stale)  # a callback of attempt 1 arrives late
    live = rig.store.get("r")
    assert live is not None and (live.attempt, live.state) == (2, TurnState.RUNNING)  # untouched
    rig.loop.release.set()
    assert rig.wait_state("r", TurnState.COMPLETED).attempt == 2


def test_settlement_by_future_outcome(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    try:
        def turn_in(state: str, name: str) -> Any:
            rig.store.accept(name, request_digest(name, None, None))
            if state in ("RUNNING", "PREPARED"):
                import uuid
                rig.store.start(name, 1, str(uuid.uuid4()))
            if state == "PREPARED":
                import uuid
                rig.store.prepare(name, 1, str(uuid.uuid4()))
            return rig.store.get(name)

        def settle(name: str, error: BaseException) -> None:
            future: Future = Future()  # type: ignore[type-arg]
            future.set_exception(error)
            rig.service._settle(name, 1, future)

        event = SimpleNamespace(event_id="e", processing_sequence=1)
        # a durability error: the outcome is uncertain, the turn is left for the start-up pass
        turn_in("RUNNING", "durable")
        settle("durable", AgentRuntimeDurabilityError(event, AgentRuntimeDurabilityPhase.INTERNAL_COMMIT, outcome_indeterminate=True))  # type: ignore[arg-type]
        assert rig.store.get("durable").state is TurnState.RUNNING  # type: ignore[union-attr]
        # a handler error on a RUNNING turn fails it; on a PREPARED turn without the Journal's word it is left
        error = AgentRuntimeExecutionError(event)  # type: ignore[arg-type]
        error.__cause__ = RuntimeError("x")
        turn_in("RUNNING", "running")
        settle("running", error)
        assert rig.store.get("running").state is TurnState.FAILED  # type: ignore[union-attr]
        turn_in("PREPARED", "prepared")
        settle("prepared", error)
        assert rig.store.get("prepared").state is TurnState.PREPARED  # type: ignore[union-attr]
        # a callback that cannot record anything does not raise
        unknown: Future = Future()  # type: ignore[type-arg]
        unknown.set_exception(error)
        rig.service._settle("no-such-request", 1, unknown)  # nothing to record: logged, never raised
        rig.service._settle("running", 1, Future())  # type: ignore[type-arg]  # a future that is not done is ignored, never waited on
    finally:
        rig.close()


def test_a_prepared_turn_fails_only_when_the_journal_says_not_committed(tmp_path: Path) -> None:
    import uuid

    outcomes = {"aborted": JournalOutcome.NOT_COMMITTED, "indoubt": JournalOutcome.OPEN, "gone": JournalOutcome.UNKNOWN}
    rig = Rig(tmp_path, journal_outcome=lambda turn: outcomes[turn.request_id])
    try:
        error = AgentRuntimeExecutionError(SimpleNamespace(event_id="e", processing_sequence=1))  # type: ignore[arg-type]
        error.__cause__ = RuntimeError("x")
        for name in outcomes:
            rig.store.accept(name, request_digest(name, None, None))
            rig.store.start(name, 1, str(uuid.uuid4()))
            rig.store.prepare(name, 1, str(uuid.uuid4()))
            future: Future = Future()  # type: ignore[type-arg]
            future.set_exception(error)
            rig.service._settle(name, 1, future)
        assert rig.store.get("aborted").state is TurnState.FAILED and rig.store.get("aborted").reason == "ABORTED"  # type: ignore[union-attr]
        assert rig.store.get("indoubt").state is TurnState.PREPARED  # type: ignore[union-attr]
        assert rig.store.get("gone").state is TurnState.PREPARED  # type: ignore[union-attr]
    finally:
        rig.close()


def test_the_request_digest_recognises_the_same_request_without_keeping_text() -> None:
    selectors = ChatContextSelectors(context_id="ctx", client_session_id=None, interlocutor_key=None)
    one = request_digest("hello", selectors, {"chat_session_id": "s"})
    assert one == request_digest("hello", selectors, {"chat_session_id": "s"})
    assert one != request_digest("hello!", selectors, {"chat_session_id": "s"})
    assert one != request_digest("hello", ChatContextSelectors(context_id="other"), {"chat_session_id": "s"})
    assert one != request_digest("hello", selectors, {"chat_session_id": "t"})
    assert len(one) == 64 and "hello" not in one


def test_the_transaction_a_turn_is_prepared_with_is_the_one_the_coordinator_derives(rig: Rig) -> None:
    rig.service.submit("tx", "check")
    done = rig.wait_state("tx", TurnState.COMPLETED)
    # the runtime numbers events from 1: the first event's transaction is derived from (event id, sequence 1, kind)
    event = SimpleNamespace(event_id=done.event_id, processing_sequence=1)
    expected = TransactionCoordinator.derive_transaction_id(event, TransactionKind.EVENT_MUTATION)  # type: ignore[arg-type]
    assert done.transaction_id == expected


def test_the_runtimes_failure_checkpoint_runs_for_a_cancelled_turn_and_not_for_a_completed_one(rig: Rig) -> None:
    rig.service.submit("ok", "fine")
    done = rig.wait_state("ok", TurnState.COMPLETED)
    assert rig.failures == []  # a completed turn never goes through the failure path
    rig.loop.entered.clear()
    rig.loop.release.clear()
    rig.service.submit("cut", "long")
    assert rig.loop.entered.wait(10)
    rig.service.cancel("cut")
    rig.loop.release.set()
    cancelled = rig.wait_state("cut", TurnState.CANCELLED)
    assert len(rig.failures) == 1  # the hook that restores the committed in-memory state and records the event as failed
    assert rig.failures[0].event_id == cancelled.event_id and rig.failures[0].event_id != done.event_id  # type: ignore[attr-defined]


def test_an_admission_error_is_never_masked_by_a_cancel_that_got_in_between(rig: Rig) -> None:
    real_submit = rig.runtime.submit

    def cancel_then_refuse(*args: Any, **kwargs: Any) -> Any:
        rig.service.cancel("racing")  # the client cancels between accept and the runtime's answer
        raise AgentRuntimeQueueFull(SimpleNamespace(event_id="e", processing_sequence=None))  # type: ignore[arg-type]

    rig.runtime.submit = cancel_then_refuse  # type: ignore[method-assign]
    try:
        with pytest.raises(AgentRuntimeQueueFull):  # the caller still gets the runtime's refusal, to map to 503
            rig.service.submit("racing", "hello")
    finally:
        rig.runtime.submit = real_submit  # type: ignore[method-assign]
    assert rig.store.get("racing").state is TurnState.CANCELLED  # type: ignore[union-attr]  # the cancel stands


def test_a_cancel_the_client_was_told_about_wins_over_a_model_error(rig: Rig) -> None:
    rig.loop.release.clear()
    rig.service.submit("both", "x")
    assert rig.loop.entered.wait(10)
    rig.service.cancel("both")
    rig.loop.fail_with = RuntimeError("the model fell over too")
    rig.loop.release.set()
    final = rig.wait_state("both", TurnState.CANCELLED, TurnState.FAILED)
    assert final.state is TurnState.CANCELLED  # not FAILED: a resend must not re-run a turn whose cancel was accepted
    again, started = rig.service.submit("both", "x")
    assert started is False and again.state is TurnState.CANCELLED and rig.loop.calls == ["x"]


def test_status_repairs_a_prepared_turn_from_the_journal(tmp_path: Path) -> None:
    import uuid

    outcomes = {"committed": JournalOutcome.COMMITTED, "aborted": JournalOutcome.NOT_COMMITTED, "open": JournalOutcome.OPEN, "unknown": JournalOutcome.UNKNOWN}
    rig = Rig(tmp_path, journal_outcome=lambda turn: outcomes[turn.request_id])
    try:
        for name in outcomes:
            rig.store.accept(name, request_digest(name, None, None))
            rig.store.start(name, 1, str(uuid.uuid4()))
            rig.store.prepare(name, 1, str(uuid.uuid4()))
        assert rig.service.status("committed").state is TurnState.COMPLETED  # a commit whose complete() was never recorded
        failed = rig.service.status("aborted")
        assert failed.state is TurnState.FAILED and failed.reason == "ABORTED"  # type: ignore[union-attr]
        assert rig.service.status("open").state is TurnState.PREPARED  # type: ignore[union-attr]
        assert rig.service.status("unknown").state is TurnState.PREPARED  # type: ignore[union-attr]
        assert rig.service.status("nothing") is None
    finally:
        rig.close()


def test_a_fail_stopped_runtime_fails_the_turns_that_never_started_and_leaves_the_others(tmp_path: Path) -> None:
    import uuid

    rig = Rig(tmp_path)
    try:
        event = SimpleNamespace(event_id="e", processing_sequence=None)
        for name in ("queued", "running", "unsure"):
            rig.store.accept(name, request_digest(name, None, None))
        rig.store.start("running", 1, str(uuid.uuid4()))
        rig.store.start("unsure", 1, str(uuid.uuid4()))

        def settle(name: str, indeterminate: bool) -> None:
            future: Future = Future()  # type: ignore[type-arg]
            future.set_exception(AgentRuntimeDurabilityError(event, AgentRuntimeDurabilityPhase.ADMISSION, outcome_indeterminate=indeterminate))  # type: ignore[arg-type]
            rig.service._settle(name, 1, future)

        settle("queued", False)  # the runtime stopped before this handler ever ran: it cannot have committed
        settle("running", False)  # a handler that had started is left to the Journal
        settle("unsure", True)
        failed = rig.store.get("queued")
        assert failed is not None and failed.state is TurnState.FAILED and failed.reason == "INTERRUPTED"
        assert rig.store.get("running").state is TurnState.RUNNING  # type: ignore[union-attr]
        assert rig.store.get("unsure").state is TurnState.RUNNING  # type: ignore[union-attr]
    finally:
        rig.close()


EPISODE = "episode-" + "0123abcd-4567-89ab-cdef-0123456789ab"
EXPERIENCE = "experience-" + "0123abcd-4567-89ab-cdef-0123456789ab"


def test_a_completed_turn_records_the_ids_of_its_public_result_and_runs_the_hook_once(tmp_path: Path) -> None:
    rig = Rig(tmp_path, public=lambda _value: SimpleNamespace(episode_id=EPISODE, experience_id=EXPERIENCE, response="the reply"))
    try:
        seen: list[tuple[Any, Any]] = []
        rig.service.submit("hooked", "hi", on_completed=lambda turn, result: seen.append((turn, result)))
        done = rig.wait_state("hooked", TurnState.COMPLETED)
        deadline = time.monotonic() + 5
        while not seen and time.monotonic() < deadline:
            time.sleep(0.005)
        assert (done.episode_id, done.experience_id) == (EPISODE, EXPERIENCE)  # ids only: the reply text is read from memory by id
        assert len(seen) == 1 and seen[0][1].value.response == "the reply"
        assert seen[0][0].state is TurnState.PREPARED  # the hook runs BEFORE the index says COMPLETED (it is already committed)
        assert seen[0][1].event.event_id == done.event_id  # the hook gets the admitted event too (the R16 driver needs it)
        assert seen[0][1].value.episode_id == EPISODE
        again, started = rig.service.submit("hooked", "hi", on_completed=lambda turn, result: seen.append((turn, result)))
        assert started is False and again.state is TurnState.COMPLETED and len(seen) == 1  # a resend never re-runs the hook
    finally:
        rig.close()


def test_a_result_with_ids_of_an_unexpected_form_still_completes_without_them_and_a_failing_hook_changes_nothing(tmp_path: Path) -> None:
    rig = Rig(tmp_path, public=lambda _value: SimpleNamespace(episode_id="not an id", experience_id=None))
    try:
        calls: list[int] = []

        def broken(turn: Any, result: Any) -> None:
            calls.append(1)
            raise RuntimeError("the transcript write failed")

        rig.service.submit("odd", "hi", on_completed=broken)
        done = rig.wait_state("odd", TurnState.COMPLETED)
        assert done.episode_id is None and done.experience_id is None  # the form check refused the id; the turn is still COMPLETED
        deadline = time.monotonic() + 5
        while not calls and time.monotonic() < deadline:
            time.sleep(0.005)
        assert calls == [1] and rig.store.get("odd").state is TurnState.COMPLETED  # type: ignore[union-attr]
    finally:
        rig.close()


def test_the_hook_does_not_run_for_a_cancelled_or_failed_turn(rig: Rig) -> None:
    seen: list[int] = []
    rig.loop.fail_with = RuntimeError("boom")
    rig.service.submit("bad", "x", on_completed=lambda turn, result: seen.append(1))
    rig.wait_state("bad", TurnState.FAILED)
    rig.loop.fail_with = None
    rig.loop.entered.clear()
    rig.loop.release.clear()
    rig.service.submit("cut", "y", on_completed=lambda turn, result: seen.append(2))
    assert rig.loop.entered.wait(10)
    rig.service.cancel("cut")
    rig.loop.release.set()
    rig.wait_state("cut", TurnState.CANCELLED)
    time.sleep(0.1)
    assert seen == []


def test_one_unexpected_id_is_left_out_without_taking_the_valid_one_with_it(tmp_path: Path) -> None:
    rig = Rig(tmp_path, public=lambda _value: SimpleNamespace(episode_id=EPISODE, experience_id="experience-not-an-id"))
    try:
        rig.service.submit("half", "hi")
        done = rig.wait_state("half", TurnState.COMPLETED)
        assert done.episode_id == EPISODE and done.experience_id is None
    finally:
        rig.close()


def test_the_real_derived_ids_are_accepted(tmp_path: Path) -> None:
    from suzka.memory.episodic_participant import MEMORY_EPISODIC_PARTICIPANT_ID, episodic_episode_id
    from suzka.memory.experience_participant import experience_id_for_event

    transaction = str(uuid.uuid4())
    episode = episodic_episode_id(transaction, MEMORY_EPISODIC_PARTICIPANT_ID, "a" * 64)
    experience = experience_id_for_event(str(uuid.uuid4()), 7)
    rig = Rig(tmp_path, public=lambda _value: SimpleNamespace(episode_id=episode, experience_id=experience))
    try:
        rig.service.submit("real", "hi")
        done = rig.wait_state("real", TurnState.COMPLETED)
        assert (done.episode_id, done.experience_id) == (episode, experience)  # the forms the memory participants really produce
    finally:
        rig.close()


def test_status_does_not_repair_a_turn_whose_own_callback_is_still_to_come_and_repairs_the_rest_with_the_episode_id(tmp_path: Path) -> None:
    rig = Rig(tmp_path, journal_outcome=lambda turn: JournalOutcome.COMMITTED, episode_id_of=lambda turn: EPISODE)
    try:
        for name in ("pending", "orphan"):
            rig.store.accept(name, request_digest(name, None, None))
            rig.store.start(name, 1, str(uuid.uuid4()))
            rig.store.prepare(name, 1, str(uuid.uuid4()))
        with rig.service._pending_lock:
            rig.service._pending.add(("pending", 1))  # its runtime future has not settled in this process
        assert rig.service.status("pending").state is TurnState.PREPARED  # the callback will complete it, WITH the result ids
        repaired = rig.service.status("orphan")  # no pending future: the Journal's word repairs it, with the derived episode id
        assert repaired.state is TurnState.COMPLETED and repaired.episode_id == EPISODE and repaired.experience_id is None
        with rig.service._pending_lock:
            rig.service._pending.discard(("pending", 1))
        assert rig.service.status("pending").state is TurnState.COMPLETED  # once nothing is pending it is repaired like any other
    finally:
        rig.close()


def test_a_wrong_form_episode_id_from_the_repair_hook_is_left_out(tmp_path: Path) -> None:
    rig = Rig(tmp_path, journal_outcome=lambda turn: JournalOutcome.COMMITTED, episode_id_of=lambda turn: "garbage")
    try:
        rig.store.accept("x", request_digest("x", None, None))
        rig.store.start("x", 1, str(uuid.uuid4()))
        rig.store.prepare("x", 1, str(uuid.uuid4()))
        done = rig.service.status("x")
        assert done.state is TurnState.COMPLETED and done.episode_id is None  # type: ignore[union-attr]
    finally:
        rig.close()


def test_a_client_that_sees_completed_also_finds_what_the_hook_did(tmp_path: Path) -> None:
    rig = Rig(tmp_path, public=lambda _value: SimpleNamespace(episode_id=EPISODE, experience_id=None))
    try:
        effects: list[str] = []
        states_in_hook: list[TurnState] = []

        def hook(turn: Any, outcome: Any) -> None:
            states_in_hook.append(rig.store.get("ordered").state)  # type: ignore[union-attr]
            time.sleep(0.2)  # a slow transcript write / driver notification
            effects.append("transcript saved")

        rig.service.submit("ordered", "hi", on_completed=hook)
        rig.wait_state("ordered", TurnState.COMPLETED)
        assert effects == ["transcript saved"]  # COMPLETED was never visible before the hook finished
        assert states_in_hook == [TurnState.PREPARED]
    finally:
        rig.close()


def test_a_request_the_system_rejects_is_a_request_rejected_not_a_model_failure(rig: Rig) -> None:
    from suzka.runtime.context import ContextNotFound

    rig.loop.fail_with = ContextNotFound("no such context")
    rig.service.submit("ctx", "hi", ChatContextSelectors(context_id="missing"))
    failed = rig.wait_state("ctx", TurnState.FAILED)
    assert failed.reason == "REQUEST_REJECTED"  # the synchronous route would have said 404: the client must not retry blindly
    rig.loop.fail_with = RuntimeError("the model")
    rig.service.submit("model", "hi")
    assert rig.wait_state("model", TurnState.FAILED).reason == "HANDLER_FAILED"


def test_an_indeterminate_admission_failure_is_not_recorded_as_a_refusal(rig: Rig) -> None:
    real_submit = rig.runtime.submit
    event = SimpleNamespace(event_id="e", processing_sequence=None)

    def indeterminate(*args: Any, **kwargs: Any) -> Any:
        raise AgentRuntimeDurabilityError(event, AgentRuntimeDurabilityPhase.ADMISSION, outcome_indeterminate=True)  # type: ignore[arg-type]

    def determinate(*args: Any, **kwargs: Any) -> Any:
        raise AgentRuntimeDurabilityError(event, AgentRuntimeDurabilityPhase.ADMISSION, outcome_indeterminate=False)  # type: ignore[arg-type]

    try:
        rig.runtime.submit = indeterminate  # type: ignore[method-assign]
        with pytest.raises(AgentRuntimeDurabilityError):
            rig.service.submit("maybe", "hi")
        assert rig.store.get("maybe").state is TurnState.QUEUED  # type: ignore[union-attr]  # it may have been admitted: the start-up pass decides
        rig.runtime.submit = determinate  # type: ignore[method-assign]
        with pytest.raises(AgentRuntimeDurabilityError):
            rig.service.submit("no", "hi")
        refused = rig.store.get("no")
        assert refused is not None and refused.state is TurnState.FAILED and refused.reason == "ADMISSION_REFUSED"
    finally:
        rig.runtime.submit = real_submit  # type: ignore[method-assign]
