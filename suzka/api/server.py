"""FastAPI startup foundation for PROJECT-SUZKA."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone
from collections import OrderedDict
from typing import Any, cast

import asyncio
import logging

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exception_handlers import (
    request_validation_exception_handler as default_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from suzka.api.routes import (
    adapters,
    chat,
    chat_turns,
    contexts,
    debug,
    memory,
    r16,
    sleep,
    training,
    values,
)
from suzka.api.origin_guard import ApiOriginGuard, OriginGuardConfig
from suzka.api.context_read_model import (
    CommittedContextReadModel,
    PublishedContextView,
)
from suzka.chat_log import ChatLogUnavailable
from suzka.config import Settings, get_settings
from suzka.config.schema import require_approval_binding
from suzka.identity import ValueConflictDefinition
from suzka.learning import AdapterRegistry, SleepCycleManager
from suzka.learning.adapter_serving import attach_active_adapter
from suzka.memory import DualMemorySystem, ExperienceStore
from suzka.models import load_model_provider
from suzka.r15.qualified_proposal import (
    QualifiedNarrativeSourceGate,
    QualifiedProposalUnavailable,
)
from suzka.r16.source_owner import _MotivationSourceOwner, _MotivationSourceUnavailable
from suzka.r16.goal_owner import _GoalSourceOwner, _GoalSourceUnavailable
from suzka.r16.commitment_owner import (
    _CommitmentSourceOwner,
    _CommitmentSourceUnavailable,
)
from suzka.r16.plan_preview import _PlanPreviewOwner, _PlanSourceUnavailable
from suzka.runtime import (
    AgentEvent,
    AgentEventType,
    AgentRuntime,
    AgentRuntimeStatus,
    AgentStateStore,
    AgentStateSnapshotV9,
    CompatibleAgentStateSnapshot,
    EventJournal,
    EventJournalError,
    EventJournalLease,
    EmotionTimer,
    InternalCommitEvidence,
    SuzkaMainLoop,
    StateRecoveryCoordinator,
    StateRecoveryError,
    StateRecoveryResult,
    StateWAL,
    TransactionCoordinator,
    WorkingMemory,
)
from suzka.runtime.agent_state import (
    _domain_belief_system,
    _domain_value_system,
)
from suzka.r16.activation import driver_activation, self_goal_activation
from suzka.r16.history_adoption import (
    HistoryAdoptionError,
    adopted_history_baseline,
    open_or_create_store,
)
from suzka.r16.history_store import SubjectHistoryStore
from suzka.r16.driver import R16Driver, rescan_from, self_goal_targets
from suzka.r16.source_owner import _MotivationSourceRef
from suzka.api.supervisor import (
    ReadyReport,
    SubjectPhaseMiddleware,
    SubjectSupervisor,
    phase_detail,
)
from suzka.runtime.degraded_continuation import DcState, DegradedContinuationStatus
from suzka.runtime.domain_quarantine import DomainQuarantinePolicy
from suzka.runtime.event_journal import EventJournalAdmissionBand
from suzka.delegation.ledger import DelegationLedger
from suzka.delegation.trigger import DelegationTrigger
from suzka.delegation.subagent import SubAgentLimits, SubAgentRunner
from suzka.delegation.watcher import FileWatcher, WatchLimits
from suzka.runtime.hard_band_watcher import HARD_BAND_LOG_NAME, HardBandWatcher
from suzka.runtime.startup_reconciliation import StartupReconciliationCoordinator
from suzka.r16.decision_issuer import _DecisionIssuer
from suzka.r18.intent_issuer import ReviewArtifactIntentIssuerV1
from suzka.r17.expectation_issuer import ExpectationIssuerV1
from suzka.r17.feedback_owner import FeedbackOwnerV1
from suzka.r19.ack_owner import InboxAckOwnerV1
from suzka.r19.claim_owner import WakeClaimOwnerV1
from suzka.r19.outbox_owner import OutboxOwnerV1
from suzka.r19.contracts import WakeTiming
from suzka.r19.inbox_api import mount_inbox_api
from suzka.r19.materializer import WakeMaterializerV1
from suzka.r19.review_owner import WakeReviewOwnerV1
from suzka.r19.scheduler import WakeScheduler
from suzka.r18.approval_api import mount_approval_api
from suzka.r18.approval_owner import ApprovalChallengeOwnerV1
from suzka.r18.executor import ClaimKeys, R18Executor
from suzka.r18.target import TargetCorrupt
from suzka.r18.facts import FactsHolder
from suzka.r18.outcome_owner import OutcomeOwnerV1
from suzka.r18.policy_owner import ReviewArtifactPolicyV1
from suzka.r18.sweep import SweepGate
from suzka.r18.target import new_runtime_instance_id
from suzka.r16.history_reader import SubjectHistoryReader
from suzka.r16.history_attestation import SubjectHistoryAttestationProvider
from suzka.runtime.r15_interpretation_reader import R15InterpretationReader
from suzka.runtime.journal_compaction import (
    JournalCompactionCoordinator,
    JournalCompactionPolicy,
)
from suzka.runtime.wal_rollover import (
    StateWALRolloverCoordinator,
    StateWALRolloverPolicy,
)
from suzka.runtime.semantic_receipt_retention import (
    SemanticReceiptRetentionCoordinator,
)


#: D1 sec. 5.4: the HARD-band watcher polls ``admission_status()`` every 5 s
#: (a module constant so that a test can speed it up).
HARD_BAND_POLL_S = 5.0


def _stop_leftover_owners(app: FastAPI) -> None:
    """A supervised cycle's teardown is a plain sequence: one ``stop()`` that
    raises skips every later one.  Here, on the same (cycle) thread and before
    the Journal is closed, every owner that still has a live thread gets one
    more idempotent ``stop()`` / ``shutdown()``, each in its own try / except,
    producers first and the Runtime last.  A no-op after a clean teardown (no
    owner has a live thread).  A thread that really is stuck stays alive and
    is then reported by the supervisor's stop proof."""

    log = logging.getLogger(__name__)
    owners: list[object] = []
    for owner in list(app.state._state.values()):
        accessor = getattr(owner, "threads_alive", None)
        if not callable(accessor):
            continue
        try:
            alive = accessor()
        except Exception:
            alive = ("unknown",)
        if alive:
            owners.append(owner)
    owners.sort(key=lambda owner: "runtime" in type(owner).__name__.lower())
    for owner in owners:
        stopper = getattr(owner, "stop", None) or getattr(owner, "shutdown", None)
        if not callable(stopper):
            continue
        try:
            stopper()
        except Exception:
            log.warning("leftover stop of %s failed", type(owner).__name__)


def _release_cycle_resources(app: FastAPI) -> None:
    """Idempotent failure-path cleanup of a supervised cycle (D1 sec. 5.3
    item 8): close the SubjectHistory store (the cycle body closes it only on
    a clean teardown) and the Journal with its lease.  Each close is attempted
    on its own; none raises.  Chroma (``DualMemorySystem``) has no ``close``:
    its handles go with the references the supervisor drops (``app.state``
    reset plus ``gc.collect()``)."""

    log = logging.getLogger(__name__)
    store = getattr(app.state, "subject_history_store", None)
    if store is not None:
        try:
            store.close()
        except Exception:
            log.warning("SubjectHistory store did not close cleanly")
    journal = getattr(app.state, "event_journal", None)
    if journal is not None:
        try:
            journal.close()
        except Exception:
            log.warning("EventJournal did not close cleanly")


def _sleep_learning_gate(journal: EventJournal) -> Callable[[], str | None]:
    """Veto Sleep training outside the normal Journal band (IP-4b)."""

    def gate() -> str | None:
        status = journal.admission_status()
        if not status.available:
            return status.reason or "event_journal_admission_unavailable"
        if status.band is EventJournalAdmissionBand.NORMAL:
            return None
        return status.reason or "journal_soft_limit"

    return gate


def _start_chat_turns(app: FastAPI, app_settings: Settings) -> None:
    """R23 (#546): the durable chat-turn service, only when ``chat_turns.enabled``.

    Runs after start-up recovery and BEFORE the runtime starts, so nothing can be admitted meanwhile: old finished turns are
    purged (retention), then every unfinished turn of the previous process is settled from the Journal
    (``settle_from_journal``).  Any failure leaves the feature off for this run (the routes answer 404) and never stops the
    server: the synchronous ``POST /api/chat`` does not depend on it."""

    app.state.chat_turn_service = None
    app.state.chat_turn_tickets = OrderedDict()  # created here, not lazily: the worker and the request threads share it
    settings = app_settings.chat_turns
    if not settings.enabled:
        return
    log = logging.getLogger(__name__)
    try:
        from datetime import UTC, datetime, timedelta

        from suzka.memory.episodic_participant import MEMORY_EPISODIC_PARTICIPANT_ID, episodic_episode_id
        from suzka.runtime.chat_turn_recovery import journal_outcome, settle_from_journal
        from suzka.runtime.chat_turn_service import ChatTurnService
        from suzka.runtime.chat_turn_store import ChatTurnStore

        journal = app.state.event_journal
        cache: dict[str, Any] = {"at": 0.0, "value": None}

        def inspected() -> Any:
            """``journal.inspect()`` reads and verifies the whole Journal: one result serves the two repair callables for a
            couple of seconds (a stale answer only delays a repair by one poll)."""

            import time

            now = time.monotonic()
            if cache["value"] is None or now - cache["at"] > 2.0:
                cache["value"], cache["at"] = journal.inspect(), now
            return cache["value"]

        store = ChatTurnStore(settings.path)
        purged = store.purge_terminal_before(datetime.now(UTC) - timedelta(days=settings.retention_days))
        report = settle_from_journal(store, journal.inspect())

        def outcome_of(turn: Any) -> Any:
            return journal_outcome(inspected(), event_id=turn.event_id, transaction_id=turn.transaction_id)

        def episode_id_of(turn: Any) -> str | None:
            if turn.transaction_id is None:
                return None
            view = inspected()
            for transaction in (*view.completed_transactions, *view.reconciled_transactions):
                if transaction.transaction_id == turn.transaction_id:
                    for requirement in transaction.required_participants:
                        if requirement.participant_id == MEMORY_EPISODIC_PARTICIPANT_ID:
                            return episodic_episode_id(turn.transaction_id, requirement.participant_id, requirement.operation_digest)
            return None

        app.state.chat_turn_service = ChatTurnService(
            store, app.state.agent_runtime, app.state.main_loop, journal_outcome=outcome_of, episode_id_of=episode_id_of
        )
        app.state.chat_turn_settle_report = report
        log.info(
            "chat turns on: purged %d, settled completed=%d failed=%d open=%d unknown=%d conflicted=%d errors=%d",
            purged, len(report.completed), len(report.failed), len(report.open), len(report.unknown), len(report.conflicted), len(report.errors),
        )
    except Exception:
        app.state.chat_turn_service = None
        log.warning("chat turns could not start; the feature stays off for this run", exc_info=True)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the API application from typed settings."""

    app_settings = settings or get_settings()
    # With R18 on, a relative r18.target_path resolves against the process cwd,
    # once, here, before any consumer (executor, owners, issuers, approval) reads
    # it, so all of them see the same absolute path. An absolute path is left
    # untouched, and with R18 off nothing is touched at all (no cwd lookup).
    # In place for a passed Settings, so ``app.state.settings is settings`` still
    # holds; the process-wide cached ``get_settings()`` object is copied first so
    # one app's cwd is never frozen into it.
    if app_settings.r18.enabled and not app_settings.r18.target_path.is_absolute():
        try:
            absolute_target = Path.cwd() / app_settings.r18.target_path
        except OSError as error:
            raise TargetCorrupt(
                "r18.target_path is relative and the current directory is unavailable"
            ) from error
        if settings is None:
            app_settings = app_settings.model_copy()
            app_settings.r18 = app_settings.r18.model_copy()
        app_settings.r18.target_path = absolute_target

    def _start_hard_band_watcher(app: FastAPI) -> None:
        hard_config = app_settings.degraded_continuation
        supervisor = getattr(app.state, "dc_supervisor", None)
        if (
            hard_config.mode != "continue"
            or not hard_config.hard_band_auto_shrink
            or supervisor is None
        ):
            return
        try:
            # A new cycle starts with no HARD overlay: a stale one from the
            # previous cycle must not show up in this cycle's SERVING.
            app.state.dc_status.note_hard_band(None)
            compaction = app.state.journal_compaction
            watcher = HardBandWatcher(
                journal=app.state.event_journal,
                compaction=compaction,
                runtime=app.state.agent_runtime,
                status=app.state.dc_status,
                port=supervisor,
                ladder=hard_config.effective_hard_ladder(
                    compaction.policy.retention_days
                ),
                configured_days=compaction.policy.retention_days,
                t_hard_s=float(hard_config.t_hard_s),
                log_path=(
                    hard_config.resolved_quarantine_dir(app_settings.event_journal.path)
                    / HARD_BAND_LOG_NAME
                ),
                reeval_max_backoff_s=float(hard_config.reeval_max_backoff_s),
                poll_s=HARD_BAND_POLL_S,
                # The join is part of ``T_teardown_max``; normally instant, it
                # takes long only for an in-flight compaction.
                stop_join_s=min(30.0, float(hard_config.t_teardown_max_s) / 8),
            )
            watcher.start()
        except Exception:
            # No watcher: the HARD band stays as it is today.  The subject must
            # not be torn down for a maintenance thread that could not start.
            logging.getLogger(__name__).warning(
                "HARD-band watcher could not start; the ladder is off in this cycle",
                exc_info=True,
            )
            return
        app.state.hard_band_watcher = watcher

    def _start_delegation(app: FastAPI) -> None:
        # Delegation S1 (#430): off by default (no thread, no file).  The Trigger never touches the model or the
        # Runtime, so a failure here only means no one-shot notifications; it never blocks the subject.
        app.state.delegation_trigger = None
        if not app_settings.delegation.enabled:
            return
        try:
            trigger = DelegationTrigger(
                DelegationLedger(app_settings.delegation.path), app_settings.delegation.poll_seconds
            )
            watch = app_settings.delegation_watch
            if watch.enabled:  # S3: the read-only file Watcher rides the Trigger's tick (no thread of its own)
                try:
                    trigger.add_tick_hook(FileWatcher(
                        watch.path, watch.roots, protect=(app_settings.delegation.path,),
                        limits=WatchLimits(watch.per_watch_cap, watch.global_cap, watch.window_seconds, watch.max_hash_bytes),
                    ).tick)
                except Exception:  # a bad watch config costs the Watcher only, never the one-shot Trigger
                    logging.getLogger(__name__).warning("File Watcher could not start; watches are off in this cycle", exc_info=True)
            sub = app_settings.delegation_subagent
            if sub.enabled:  # S4: the stub SubAgent also rides the tick; jobs run on short-lived threads
                try:
                    trigger.add_tick_hook(SubAgentRunner(
                        sub.path, limits=SubAgentLimits(sub.max_concurrent, sub.max_output_bytes)).tick)
                except Exception:  # a bad sub-agent config costs the SubAgent only
                    logging.getLogger(__name__).warning("Sub-agent runner could not start; jobs are off in this cycle", exc_info=True)
            trigger.start()
        except Exception:
            logging.getLogger(__name__).warning(
                "Delegation Trigger could not start; one-shot triggers are off in this cycle", exc_info=True
            )
            return
        app.state.delegation_trigger = trigger

    @asynccontextmanager
    async def _subject_cycle(app: FastAPI) -> AsyncIterator[None]:
        # One start-up / teardown of the subject.  With degraded_continuation
        # mode "refuse" (the default) this IS the app lifespan, unchanged; with
        # "continue" the supervisor runs it once per cycle (F15 DC-5).
        existing_journal = getattr(app.state, "event_journal", None)
        journal_lease: EventJournalLease | None = None
        initial_committed_read_views: object | None = None
        committed_read_view_publisher: Callable[[object], None] | None = None
        try:
            if existing_journal is None:
                journal_lease = EventJournalLease(app_settings.event_journal.path)
                app.state.event_journal = EventJournal(
                    app_settings.event_journal.path,
                    app_settings.event_journal.max_bytes,
                    app_settings.event_journal.retained_files,
                    lease=journal_lease,
                    archive_dir=app_settings.event_journal.archive_dir,
                    max_total_bytes=app_settings.event_journal.max_total_bytes,
                    soft_band_bytes=app_settings.event_journal.soft_band_bytes,
                )
            else:
                if not existing_journal.has_exclusive_authority:
                    raise RuntimeError(
                        "Injected EventJournal has no exclusive authority"
                    )
                app.state.event_journal = existing_journal

            # F15 DC-4 (``mode = "continue"`` only): finish a crashed or
            # restarted domain quarantine FIRST THING, before any store object
            # is constructed and before any reconciliation (empty root + marker).
            dc_config = app_settings.degraded_continuation
            domain_policy: DomainQuarantinePolicy | None = None
            if dc_config.mode == "continue":
                journal_for_policy = app.state.event_journal
                injected_memory = getattr(app.state, "memory_system", None)
                domain_policy = DomainQuarantinePolicy(
                    memory_root=(
                        injected_memory.settings.memory.persist_directory
                        if injected_memory is not None
                        else app_settings.memory.persist_directory
                    ),
                    quarantine_dir=dc_config.resolved_quarantine_dir(
                        app_settings.event_journal.path
                    ),
                    has_exclusive_authority=lambda: (
                        journal_for_policy.has_exclusive_authority
                    ),
                    status=getattr(app.state, "dc_status", None),
                    t_hash_s=float(dc_config.t_hash_s),
                    t_retry_s=float(dc_config.t_retry_s),
                )
                domain_policy.start_cycle()

            configured_value_seeds = tuple(
                seed.to_declaration() for seed in app_settings.values.seeds
            )
            configured_value_conflicts = tuple(
                ValueConflictDefinition(
                    left_value_id=conflict.left_value_id,
                    right_value_id=conflict.right_value_id,
                )
                for conflict in app_settings.values.conflicts
            )
            app.state.agent_state_store = getattr(
                app.state, "agent_state_store", None
            ) or AgentStateStore(
                app_settings.agent_state.path,
                app_settings.emotion.baseline_surprisal,
            )
            app.state.agent_state_store.configure_value_contract(
                configured_value_seeds, configured_value_conflicts
            )
            app.state.state_wal = getattr(app.state, "state_wal", None) or StateWAL(
                app_settings.state_wal.directory
            )
            app.state.state_recovery = StateRecoveryCoordinator(
                app.state.agent_state_store,
                app.state.event_journal,
                app.state.state_wal,
            )
            rollover_policy = getattr(app.state, "state_wal_rollover_policy", None)
            if rollover_policy is not None and not isinstance(
                rollover_policy, StateWALRolloverPolicy
            ):
                raise RuntimeError("Injected StateWAL rollover policy is invalid")
            app.state.state_wal_rollover = StateWALRolloverCoordinator(
                app.state.event_journal,
                app.state.state_wal,
                rollover_policy,
            )
            # Resolve an interrupted StateWAL rollover before any other startup
            # step may append to the Journal (#382 D1 P1-2): roll forward if the
            # manifest was published, otherwise quarantine and abort.
            app.state.state_recovery.resolve_open_wal_rollover()
            startup_journal = app.state.event_journal.inspect()
            journal_schema = startup_journal.schema_version
            if startup_journal.open_wal_rollover is not None:
                raise StateRecoveryError("StateWAL rollover is unresolved")
            app.state.memory_system = getattr(
                app.state, "memory_system", None
            ) or DualMemorySystem(app_settings)
            app.state.semantic_store = app.state.memory_system.semantic_store
            app.state.semantic_receipt_retention = SemanticReceiptRetentionCoordinator(
                app.state.event_journal, app.state.semantic_store
            )
            compaction_policy = getattr(app.state, "journal_compaction_policy", None)
            if compaction_policy is None:
                compaction_policy = JournalCompactionPolicy(
                    app_settings.event_journal.retention_days
                )
            elif not isinstance(compaction_policy, JournalCompactionPolicy):
                raise RuntimeError("Injected Journal compaction policy is invalid")
            injected_main_loop = getattr(app.state, "main_loop", None)
            if injected_main_loop is not None and not isinstance(
                injected_main_loop, SuzkaMainLoop
            ):
                raise RuntimeError("Injected main loop has an invalid type")
            injected_experience_store = getattr(app.state, "experience_store", None)
            if injected_main_loop is not None:
                loop_experience_store = injected_main_loop.experience_store
                if injected_experience_store is None:
                    injected_experience_store = loop_experience_store
                elif injected_experience_store is not loop_experience_store:
                    raise RuntimeError(
                        "Injected main loop and Experience store do not match"
                    )
            if injected_experience_store is None:
                injected_experience_store = ExperienceStore.from_memory_root(
                    app.state.memory_system.settings.memory.persist_directory
                )
            elif not isinstance(injected_experience_store, ExperienceStore):
                raise RuntimeError("Injected Experience store has an invalid type")
            app.state.experience_store = injected_experience_store
            # IP-10: a brand-new Journal has no lineage until its first
            # migration checkpoint; the store is then opened after migration.
            history_deferred = (
                app_settings.subject_history.enabled
                and app.state.event_journal.inspect().journal_lineage_id is None
            )
            app.state.subject_history_store = (
                None
                if history_deferred
                else _open_subject_history(app_settings, app.state.event_journal)
            )
            app.state.journal_compaction = JournalCompactionCoordinator(
                app.state.event_journal,
                compaction_policy,
                app.state.semantic_receipt_retention,
                history_attestation=(
                    None
                    if app.state.subject_history_store is None
                    else SubjectHistoryAttestationProvider(
                        app.state.event_journal, app.state.subject_history_store
                    )
                ),
            )
            app.state.startup_reconciliation = StartupReconciliationCoordinator(
                app.state.event_journal,
                app.state.state_recovery,
                app.state.memory_system,
                app.state.experience_store,
                app.state.semantic_store,
                semantic_checkpoint_covers=(
                    app.state.semantic_receipt_retention.checkpoint_covers
                ),
                history_store=app.state.subject_history_store,
                resolution_policy=domain_policy,
            )
            app.state.startup_reconciliation.resume_prepared_gate_clear()
            participants_consistent = True
            degraded_reason = None
            if journal_schema in {3, 4}:
                participants_consistent, degraded_reason = (
                    app.state.startup_reconciliation.reconcile_open_transactions()
                )
            recovery: StateRecoveryResult | None = None
            if participants_consistent:
                recovery = app.state.state_recovery.prepare_startup()
                journal_schema = app.state.event_journal.inspect().schema_version
                if journal_schema == 2:
                    app.state.event_journal.append_v3_migration_checkpoint()
                    journal_schema = app.state.event_journal.inspect().schema_version
                if journal_schema == 3:
                    # Lazy v3 -> v4 upgrade at the clean R07 boundary reached
                    # by startup recovery (#382 D1 P1-d).
                    app.state.event_journal.append_v4_migration_checkpoint()
                    journal_schema = app.state.event_journal.inspect().schema_version
                if journal_schema != 4:
                    raise StateRecoveryError("Runtime requires EventJournal schema 4")
                if history_deferred:
                    store = _open_subject_history(app_settings, app.state.event_journal)
                    app.state.subject_history_store = store
                    if store is not None:
                        app.state.startup_reconciliation.attach_history_store(store)
                        app.state.journal_compaction.history_attestation = (
                            SubjectHistoryAttestationProvider(
                                app.state.event_journal, store
                            )
                        )
                if recovery.external_reconciliation_required:
                    reconciliation = (
                        app.state.startup_reconciliation.reconcile_recovery_gate(
                            recovery
                        )
                    )
                    recovery = reconciliation.recovery
                    participants_consistent = reconciliation.participants_consistent
                    degraded_reason = reconciliation.degraded_reason
                else:
                    app.state.startup_reconciliation.ensure_adoption_baseline(recovery)
                if participants_consistent:
                    participants_consistent, degraded_reason = (
                        app.state.startup_reconciliation.reconcile_terminal_semantic_projections()
                    )
                if participants_consistent:
                    try:
                        app.state.semantic_receipt_retention.after_terminal_completion()
                    except Exception:
                        participants_consistent = False
                        degraded_reason = "semantic_receipt_retention_unavailable"
                startup_state = recovery
            else:
                if journal_schema not in {3, 4}:
                    raise StateRecoveryError("Degraded startup requires schema 3 or 4")
                startup_state = app.state.state_recovery.inspect_degraded_startup()
            app.state.external_reconciliation_required = (
                recovery.external_reconciliation_required if recovery else False
            ) or not participants_consistent
            app.state.reconciliation_degraded_reason = degraded_reason
            if participants_consistent and recovery is not None:
                # IP-4b: a Journal restarted in the soft or hard band gets one
                # compaction attempt at this clean boundary, before admission
                # is decided; otherwise a hard stop could never compact.
                try:
                    band = app.state.event_journal.admission_status().band
                except EventJournalError:
                    band = None
                if band is not None and band is not EventJournalAdmissionBand.NORMAL:
                    app.state.journal_compaction.maybe_compact()
            retention_status = app.state.event_journal.admission_status()
            app.state.startup_retention_admission_available = retention_status.available
            app.state.startup_retention_reason = retention_status.reason
            snapshot = startup_state.snapshot
            snapshot_hash = startup_state.snapshot_hash

            injected_provider = getattr(app.state, "model_provider", None)
            app.state.model_provider = injected_provider or load_model_provider(app_settings)
            app.state.adapter_registry = getattr(
                app.state, "adapter_registry", None
            ) or AdapterRegistry(app_settings)
            if injected_provider is None:  # R22d: the verified active adapter, or the base model (never a startup failure)
                try:
                    attach_active_adapter(app.state.model_provider, app_settings, app.state.adapter_registry)
                except Exception:  # noqa: BLE001 - attach_active_adapter already contains its own failures; this is the last guard
                    logging.getLogger(__name__).warning("the adapter step failed; serving the base model")
            injected_working_memory = getattr(app.state, "working_memory", None)
            app.state.working_memory = (
                injected_working_memory
                if injected_working_memory is not None
                else WorkingMemory(
                    item_capacity=app_settings.working_memory.item_capacity,
                    projection_max_bytes=app_settings.working_memory.projection_max_bytes,
                )
            )
            app.state.main_loop = getattr(
                app.state, "main_loop", None
            ) or SuzkaMainLoop(
                app_settings,
                app.state.model_provider,
                app.state.memory_system,
                working_memory=app.state.working_memory,
                experience_store=app.state.experience_store,
            )
            if app.state.main_loop.experience_store is not app.state.experience_store:
                raise RuntimeError(
                    "Main loop and Experience store do not match after startup"
                )
            app.state.working_memory = app.state.main_loop.working_memory
            # U5 technical port exists BEFORE v10/v9 snapshot restore.
            app.state.r15_state_port = app.state.main_loop._enable_r15_state_port()
            app.state.agent_state_store.restore_into(app.state.main_loop, snapshot)
            # Only a reconciled, externally terminal AgentState snapshot may
            # initialize public Context GETs. Never seed from a worker's live
            # (potentially speculative) registry at query time. No B capture
            # is installed by G1-P; this projection is NOT G2 source evidence.
            restored_context = app.state.main_loop.context_registry.state
            historical_context = getattr(snapshot, "context_state", None)
            if historical_context is None:
                # Older legal v1/v2 snapshots have no R09 Context root. A
                # clean, empty restored registry is the only public projection.
                if (
                    restored_context.revision != 0
                    or restored_context.frames
                    or restored_context.current_context_id is not None
                    or restored_context.interlocutor_bindings
                ):
                    raise StateRecoveryError("Legacy Context restoration is not empty")
            elif restored_context != historical_context.to_registry_state():
                raise StateRecoveryError("Context bootstrap does not match AgentState")
            initial_context_view = PublishedContextView(
                restored_context,
                snapshot.last_processed_event_sequence,
                snapshot_hash,
            )
            app.state.context_committed_reads = CommittedContextReadModel(
                initial_context_view,
                ready=not app.state.external_reconciliation_required,
            )
            if isinstance(app.state.main_loop, SuzkaMainLoop):
                checkpoint_read_views = getattr(
                    app.state.main_loop,
                    "_committed_read_view_checkpoint",
                    None,
                )
                if not callable(checkpoint_read_views):
                    raise StateRecoveryError(
                        "Main loop committed read-view checkpoint is unavailable"
                    )
                publish_read_views = getattr(
                    app.state.main_loop, "_publish_committed_read_views", None
                )
                if not callable(publish_read_views):
                    raise StateRecoveryError(
                        "Main loop committed read-view publisher is unavailable"
                    )
                committed_read_view_publisher = cast(
                    Callable[[object], None], publish_read_views
                )
                initial_committed_read_views = checkpoint_read_views()
                if initial_committed_read_views is None:
                    raise StateRecoveryError(
                        "Main loop committed read-view checkpoint is invalid"
                    )
            app.state.sleep_cycle_manager = getattr(
                app.state, "sleep_cycle_manager", None
            ) or SleepCycleManager(
                app_settings,
                app.state.memory_system,
                app.state.model_provider,
                app.state.adapter_registry,
            )
        except BaseException:
            if journal_lease is not None:
                journal_lease.close()
            journal = getattr(app.state, "event_journal", None)
            if journal is not None:
                journal.close()
            raise
        committed_snapshot: CompatibleAgentStateSnapshot = snapshot
        committed_snapshot_hash = snapshot_hash
        committed_context_view = initial_context_view
        committed_read_views = initial_committed_read_views
        app.state.transaction_coordinator = TransactionCoordinator(
            app.state.event_journal,
            app.state.state_recovery.verify_internal_commit,
            before_prepare=app.state.semantic_receipt_retention.before_prepare,
            after_participant_finalized=(
                app.state.semantic_receipt_retention.after_participant_finalized
            ),
        )

        def admission_checkpoint(event: AgentEvent) -> None:
            del event

        def pre_admission_guard(event: AgentEvent) -> bool:
            return app.state.event_journal.append_accepted_if_admission_available(event)

        def started_checkpoint(event: AgentEvent) -> None:
            # STARTED append errors occur before any other G1-P callback.
            # Fence the short Journal append against GET admission, so no
            # new READY read can linearize after the append has failed but
            # before AgentRuntime enters FAILED.
            app.state.context_committed_reads.append_started_checkpoint(
                lambda: app.state.event_journal.append_started(event)
            )

        def preparation_checkpoint(event: AgentEvent, value: object) -> object:
            try:
                return app.state.transaction_coordinator.prepare_result(event, value)
            except BaseException:
                # Runtime treats preparation uncertainty as fail-stop; the
                # last public terminal state must not claim healthy freshness.
                app.state.context_committed_reads.degrade()
                raise

        def _r16_owner_for_commit(event: AgentEvent) -> _MotivationSourceOwner | None:
            owner = getattr(app.state, "_motivation_source_owner", None)
            # Legacy injected owners need not support R16, but no R16 mutation
            # may commit unless its exact qualified Source Owner was installed.
            if (
                owner is None
                and event.event_type is AgentEventType.MOTIVATION_SOURCE_REVIEW
            ):
                raise StateRecoveryError("R16 Motivation source owner unavailable")
            return owner

        def _r16_goal_owner_for_commit(event: AgentEvent) -> _GoalSourceOwner | None:
            owner = getattr(app.state, "_goal_source_owner", None)
            if owner is None and event.event_type in {
                AgentEventType.GOAL_PROPOSAL_REVIEW,
                AgentEventType.GOAL_SELF_PROPOSAL_REVIEW,
                AgentEventType.GOAL_ADOPTION_REVIEW,
            }:
                raise StateRecoveryError("R16 Goal Source owner unavailable")
            return owner

        def _r16_commitment_owner_for_commit(
            event: AgentEvent,
        ) -> _CommitmentSourceOwner | None:
            owner = getattr(app.state, "_commitment_source_owner", None)
            if owner is None and event.event_type in {
                AgentEventType.COMMITMENT_PROPOSAL_REVIEW,
                AgentEventType.COMMITMENT_ACCEPTANCE_REVIEW,
            }:
                raise StateRecoveryError("R16 Commitment Source owner unavailable")
            return owner

        def _r16_plan_preview_for_commit(event: AgentEvent) -> _PlanPreviewOwner | None:
            owner = getattr(app.state, "_plan_preview_owner", None)
            if owner is None and event.event_type is AgentEventType.PLAN_PREVIEW_REVIEW:
                raise StateRecoveryError("R16 Plan Preview owner unavailable")
            return owner

        def _r18_intent_issuer_for_commit(
            event: AgentEvent,
        ) -> ReviewArtifactIntentIssuerV1 | None:
            issuer = getattr(app.state, "intent_issuer", None)
            if (
                issuer is None
                and event.event_type is AgentEventType.R18_ACTION_INTENT_ISSUE
            ):
                raise StateRecoveryError("R18 Intent issuer unavailable")
            return issuer

        def _r17_expectation_issuer_for_commit(
            event: AgentEvent,
        ) -> ExpectationIssuerV1 | None:
            issuer = getattr(app.state, "expectation_issuer", None)
            if (
                issuer is None
                and event.event_type is AgentEventType.R17_EXPECTATION_COMMIT
            ):
                raise StateRecoveryError("R17 expectation issuer unavailable")
            return issuer

        def _r17_feedback_owner_for_commit(
            event: AgentEvent,
        ) -> FeedbackOwnerV1 | None:
            owner = getattr(app.state, "feedback_owner", None)
            if owner is None and event.event_type in {
                AgentEventType.R17_ASSESSMENT_COMMIT,
                AgentEventType.R17_FEEDBACK_COMMIT,
            }:
                raise StateRecoveryError("R17 feedback owner unavailable")
            return owner

        # IP-20c: the Wake claim / terminal owner and the Wake review owner.
        def _r19_wake_claim_owner_for_commit(
            event: AgentEvent,
        ) -> WakeClaimOwnerV1 | None:
            owner = getattr(app.state, "wake_claim_owner", None)
            if owner is None and event.event_type in {
                AgentEventType.R19_WAKE_CLAIM,
                AgentEventType.R19_WAKE_TERMINAL,
            }:
                raise StateRecoveryError("R19 Wake claim owner unavailable")
            return owner

        def _r19_wake_review_owner_for_commit(
            event: AgentEvent,
        ) -> WakeReviewOwnerV1 | None:
            owner = getattr(app.state, "wake_review_owner", None)
            if owner is None and event.event_type is AgentEventType.R16_WAKE_REVIEW:
                raise StateRecoveryError("R16 Wake review owner unavailable")
            return owner

        def _r19_wake_outbox_owner_for_commit(
            event: AgentEvent,
        ) -> OutboxOwnerV1 | None:
            owner = getattr(app.state, "wake_outbox_owner", None)
            if owner is None and event.event_type is AgentEventType.R19_WAKE_COMPLETE:
                raise StateRecoveryError("R19 Outbox owner unavailable")
            return owner

        def _r19_wake_materializer_for_commit(
            event: AgentEvent,
        ) -> WakeMaterializerV1 | None:
            owner = getattr(app.state, "wake_materializer", None)
            if owner is None and event.event_type is AgentEventType.R19_WAKE_MATERIALIZE:
                raise StateRecoveryError("R19 Wake materializer unavailable")
            return owner

        # IP-21c: the Inbox ACK owner.
        def _r19_inbox_ack_owner_for_commit(
            event: AgentEvent,
        ) -> InboxAckOwnerV1 | None:
            owner = getattr(app.state, "inbox_ack_owner", None)
            if owner is None and event.event_type is AgentEventType.R19_INBOX_ACK:
                raise StateRecoveryError("R19 Inbox ACK owner unavailable")
            return owner

        def _r18_policy_owner_for_commit(
            event: AgentEvent,
        ) -> ReviewArtifactPolicyV1 | None:
            owner = getattr(app.state, "policy_owner", None)
            if owner is None and event.event_type is AgentEventType.R18_POLICY_COMMIT:
                raise StateRecoveryError("R18 Policy owner unavailable")
            return owner

        def _r18_approval_owner_for_commit(
            event: AgentEvent,
        ) -> ApprovalChallengeOwnerV1 | None:
            owner = getattr(app.state, "approval_owner", None)
            if owner is None and event.event_type in {
                AgentEventType.R18_CHALLENGE_ISSUE,
                AgentEventType.R18_APPROVAL_EXPIRE,
                AgentEventType.R18_EXECUTION_CLAIM,
            }:
                raise StateRecoveryError("R18 Approval owner unavailable")
            return owner

        def _r18_outcome_owner_for_commit(
            event: AgentEvent,
        ) -> OutcomeOwnerV1 | None:
            owner = getattr(app.state, "outcome_owner", None)
            if owner is None and event.event_type is AgentEventType.R18_OUTCOME_COMMIT:
                raise StateRecoveryError("R18 Outcome owner unavailable")
            return owner

        def _clear_r16_source(event: AgentEvent) -> None:
            owner = getattr(app.state, "_motivation_source_owner", None)
            if owner is not None:
                owner._clear(event)
            goal_owner = getattr(app.state, "_goal_source_owner", None)
            if goal_owner is not None:
                goal_owner._clear(event)
            commitment_owner = getattr(app.state, "_commitment_source_owner", None)
            if commitment_owner is not None:
                commitment_owner._clear(event)
            preview_owner = getattr(app.state, "_plan_preview_owner", None)
            if preview_owner is not None:
                preview_owner._clear(event)
            intent_issuer = getattr(app.state, "intent_issuer", None)
            if intent_issuer is not None:
                intent_issuer._clear()
            expectation_issuer = getattr(app.state, "expectation_issuer", None)
            if expectation_issuer is not None:
                expectation_issuer._clear()
            feedback_owner = getattr(app.state, "feedback_owner", None)
            if feedback_owner is not None:
                feedback_owner._clear()
            wake_claim_owner = getattr(app.state, "wake_claim_owner", None)
            if wake_claim_owner is not None:
                wake_claim_owner._clear()
            wake_review_owner = getattr(app.state, "wake_review_owner", None)
            if wake_review_owner is not None:
                wake_review_owner._clear()
            wake_outbox_owner = getattr(app.state, "wake_outbox_owner", None)
            if wake_outbox_owner is not None:
                wake_outbox_owner._clear()
            policy_owner = getattr(app.state, "policy_owner", None)
            if policy_owner is not None:
                policy_owner._clear()
            approval_owner = getattr(app.state, "approval_owner", None)
            if approval_owner is not None:
                approval_owner._clear()
            outcome_owner = getattr(app.state, "outcome_owner", None)
            if outcome_owner is not None:
                outcome_owner._clear()
            # IP-20b: the R19 Wake materializer (None unless installed).
            wake_materializer = getattr(app.state, "wake_materializer", None)
            if wake_materializer is not None:
                wake_materializer._clear()
            # IP-21c: the R19 Inbox ACK owner (None unless installed).
            inbox_ack_owner = getattr(app.state, "inbox_ack_owner", None)
            if inbox_ack_owner is not None:
                inbox_ack_owner._clear()

        def _internal_commit_checkpoint(event: AgentEvent) -> InternalCommitEvidence:
            nonlocal committed_snapshot, committed_snapshot_hash
            nonlocal committed_read_views
            sequence = event.processing_sequence
            assert sequence is not None
            # Before the first WAL mutation, failure is definitively not a
            # committed R15 revision. Restore all domains including U3 now.
            # Once commit_internal_candidate begins, WAL publication may be
            # indeterminate: do NOT roll back a possibly committed revision.
            try:
                source_owner = _r16_owner_for_commit(event)
                if source_owner is not None:
                    source_owner._validate_commit(event)
                goal_owner = _r16_goal_owner_for_commit(event)
                if goal_owner is not None:
                    goal_owner._validate_commit(event)
                commitment_owner = _r16_commitment_owner_for_commit(event)
                if commitment_owner is not None:
                    commitment_owner._validate_commit(event)
                preview_owner = _r16_plan_preview_for_commit(event)
                if preview_owner is not None:
                    preview_owner._validate_commit(event)
                intent_issuer = _r18_intent_issuer_for_commit(event)
                if intent_issuer is not None:
                    intent_issuer._validate_commit(event)
                expectation_issuer = _r17_expectation_issuer_for_commit(event)
                if expectation_issuer is not None:
                    expectation_issuer._validate_commit(event)
                feedback_owner = _r17_feedback_owner_for_commit(event)
                if feedback_owner is not None:
                    feedback_owner._validate_commit(event)
                wake_claim_owner = _r19_wake_claim_owner_for_commit(event)
                if wake_claim_owner is not None:
                    wake_claim_owner._validate_commit(event)
                wake_review_owner = _r19_wake_review_owner_for_commit(event)
                if wake_review_owner is not None:
                    wake_review_owner._validate_commit(event)
                wake_outbox_owner = _r19_wake_outbox_owner_for_commit(event)
                if wake_outbox_owner is not None:
                    wake_outbox_owner._validate_commit(event)
                policy_owner = _r18_policy_owner_for_commit(event)
                if policy_owner is not None:
                    policy_owner._validate_commit(event)
                approval_owner = _r18_approval_owner_for_commit(event)
                if approval_owner is not None:
                    approval_owner._validate_commit(event)
                outcome_owner = _r18_outcome_owner_for_commit(event)
                if outcome_owner is not None:
                    outcome_owner._validate_commit(event)
                wake_materializer = _r19_wake_materializer_for_commit(event)
                if wake_materializer is not None:
                    wake_materializer._validate_commit(event)
                inbox_ack_owner = _r19_inbox_ack_owner_for_commit(event)
                if inbox_ack_owner is not None:
                    inbox_ack_owner._validate_commit(event)
                validate_belief_commit = getattr(
                    app.state.main_loop, "_validate_belief_event_commit", None
                )
                if callable(validate_belief_commit):
                    validate_belief_commit(event)
                app.state.main_loop._validate_value_event_commit(event)
                candidate = app.state.agent_state_store.capture(
                    app.state.main_loop, sequence
                )
                candidate_hash = app.state.agent_state_store.snapshot_hash(candidate)
                prepared_read_views: tuple[object, Callable[[object], None]] | None = (
                    None
                )
                if isinstance(app.state.main_loop, SuzkaMainLoop):
                    assert isinstance(candidate, AgentStateSnapshotV9)
                    value_snapshot = _domain_value_system(
                        candidate.value_state
                    ).snapshot()
                    belief_snapshot = _domain_belief_system(
                        candidate.belief_state
                    ).snapshot()
                    prepare_attention_read_views = getattr(
                        app.state.main_loop,
                        "_prepare_committed_attention_read_views",
                        None,
                    )
                    if not callable(prepare_attention_read_views):
                        raise StateRecoveryError(
                            "Committed Attention read-view hooks are unavailable"
                        )
                    publisher = committed_read_view_publisher
                    if publisher is None:
                        raise StateRecoveryError(
                            "Committed Attention read-view publisher is unavailable"
                        )
                    prepared_read_views = prepare_attention_read_views(
                        value_snapshot,
                        belief_snapshot,
                        candidate.r13_state,
                        candidate.attention_state,
                        retain_selection=True,
                    )
                    if prepared_read_views is None:
                        raise StateRecoveryError(
                            "Committed read views were not prepared"
                        )
                    prepared_read_views = (prepared_read_views, publisher)
            except Exception:
                app.state.agent_state_store.restore_into(
                    app.state.main_loop, committed_snapshot
                )
                raise
            evidence = app.state.state_recovery.commit_internal_candidate(
                event, committed_snapshot, candidate
            )
            if prepared_read_views is not None:
                read_view_bundle, publish_read_views = prepared_read_views
                publish_read_views(read_view_bundle)
                committed_read_views = read_view_bundle
            committed_snapshot = candidate
            committed_snapshot_hash = candidate_hash
            return evidence

        def internal_commit_checkpoint(event: AgentEvent) -> InternalCommitEvidence:
            try:
                return _internal_commit_checkpoint(event)
            except BaseException:
                # A failed or uncertain internal commit cannot leave a READY
                # public view that implies the runtime remains healthy.
                _clear_r16_source(event)
                app.state.context_committed_reads.degrade()
                raise

        def finalization_checkpoint(event: AgentEvent, evidence: object) -> None:
            try:
                if not isinstance(evidence, InternalCommitEvidence):
                    raise StateRecoveryError("Internal commit evidence is unavailable")
                app.state.transaction_coordinator.finalize_event(event, evidence)
            except BaseException:
                _clear_r16_source(event)
                app.state.context_committed_reads.degrade()
                raise

        def terminal_completion_checkpoint(event: AgentEvent, evidence: object) -> None:
            nonlocal committed_context_view
            try:
                if not isinstance(evidence, InternalCommitEvidence):
                    raise StateRecoveryError("Internal commit evidence is unavailable")
                sequence = event.processing_sequence
                if type(sequence) is not int or sequence <= 0:
                    raise StateRecoveryError("Context terminal sequence unavailable")
                if (
                    not isinstance(committed_snapshot, AgentStateSnapshotV9)
                    or evidence.snapshot_sequence != sequence
                    or evidence.snapshot_hash != committed_snapshot_hash
                    or committed_snapshot.last_processed_event_sequence != sequence
                ):
                    raise StateRecoveryError("Context terminal snapshot mismatch")
                # Stage the immutable result before any terminal publication.
                candidate = PublishedContextView(
                    committed_snapshot.context_state.to_registry_state(),
                    sequence,
                    committed_snapshot_hash,
                )
                public_context = app.state.context_committed_reads
                # From this linearization point until the full-view swap,
                # new GETs receive 503. A GET admitted earlier may finish.
                public_context.begin_terminal(
                    event_id=event.event_id,
                    sequence=sequence,
                    expected_previous=committed_context_view,
                )
                app.state.state_recovery.complete_committed_event(event, evidence)
                app.state.semantic_receipt_retention.after_terminal_completion()
                # This atomic swap is before AgentRuntime resolves the future.
                public_context.publish_terminal(
                    event_id=event.event_id,
                    sequence=sequence,
                    candidate=candidate,
                )
                committed_context_view = candidate
                # Ordinary StateWAL rollover at the clean boundary right after
                # terminal completion, in the serial runtime worker (#382 D1
                # P1-4). It never changes state; it only fails closed if a
                # prepared rollover could not be resolved.
                app.state.state_wal_rollover.maybe_rollover()
                # Then, serially, the Journal compaction (#381 D2): archive
                # segments older than the retention window. Never fails the
                # committed turn.
                app.state.journal_compaction.maybe_compact()
            except BaseException:
                app.state.context_committed_reads.degrade()
                raise
            finally:
                _clear_r16_source(event)

        def failure_checkpoint(event: AgentEvent) -> None:
            _clear_r16_source(event)
            public_context = app.state.context_committed_reads
            prior = public_context.begin_handler_restore()
            try:
                app.state.agent_state_store.restore_into(
                    app.state.main_loop, committed_snapshot
                )
                if (
                    committed_read_view_publisher is not None
                    and committed_read_views is not None
                ):
                    committed_read_view_publisher(committed_read_views)
                app.state.event_journal.append_failed(
                    event,
                    committed_snapshot.last_processed_event_sequence,
                    committed_snapshot_hash,
                )
                if (
                    prior is not None
                    and app.state.main_loop.context_registry.state != prior.state
                ):
                    raise StateRecoveryError("Context failure restore diverged")
                # Only a normal pre-commit handler failure re-enables the
                # previous terminal view. A preparation/internal/finalization
                # error has already made the projection permanently DEGRADED.
                public_context.complete_handler_restore(prior)
            except BaseException:
                public_context.degrade()
                raise

        try:
            if getattr(app.state, "agent_runtime", None) is None:
                app.state.agent_runtime = AgentRuntime(
                    app_settings.runtime.queue_capacity,
                    initial_sequence=startup_state.processing_high_water,
                    pre_admission_guard=pre_admission_guard,
                    admission_checkpoint=admission_checkpoint,
                    started_checkpoint=started_checkpoint,
                    preparation_checkpoint=preparation_checkpoint,
                    internal_commit_checkpoint=internal_commit_checkpoint,
                    finalization_checkpoint=finalization_checkpoint,
                    terminal_completion_checkpoint=terminal_completion_checkpoint,
                    failure_checkpoint=failure_checkpoint,
                )
            else:
                app.state.agent_runtime.configure_durability(
                    initial_sequence=startup_state.processing_high_water,
                    pre_admission_guard=pre_admission_guard,
                    admission_checkpoint=admission_checkpoint,
                    started_checkpoint=started_checkpoint,
                    preparation_checkpoint=preparation_checkpoint,
                    internal_commit_checkpoint=internal_commit_checkpoint,
                    finalization_checkpoint=finalization_checkpoint,
                    terminal_completion_checkpoint=terminal_completion_checkpoint,
                    failure_checkpoint=failure_checkpoint,
                )
            app.state.main_loop.bind_runtime(app.state.agent_runtime)
            app.state.sleep_cycle_manager.bind_runtime(app.state.agent_runtime)
            app.state.sleep_cycle_manager.bind_learning_gate(
                _sleep_learning_gate(app.state.event_journal)
            )
            # Internal selection only; no endpoint, CHAT auto-submit or timer.
            # Preserve legacy injected-runtime startup without admitting U2a
            # from an unqualified Journal/Store/Context owner combination.
            try:
                app.state._motivation_source_owner = _MotivationSourceOwner(
                    app.state.main_loop,
                    app.state.agent_runtime,
                    app.state.event_journal,
                    app.state.experience_store,
                    app.state.memory_system,
                    app.state.main_loop.context_registry,
                )
            except _MotivationSourceUnavailable:
                app.state._motivation_source_owner = None
            try:
                source_owner = app.state._motivation_source_owner
                if source_owner is None:
                    raise _GoalSourceUnavailable("Motivation source owner unavailable")
                app.state._goal_source_owner = _GoalSourceOwner(
                    app.state.main_loop,
                    app.state.agent_runtime,
                    app.state.event_journal,
                    source_owner,
                )
            except _GoalSourceUnavailable:
                app.state._goal_source_owner = None
            try:
                source_owner = app.state._motivation_source_owner
                if source_owner is None:
                    raise _CommitmentSourceUnavailable("Motivation owner unavailable")
                app.state._commitment_source_owner = _CommitmentSourceOwner(
                    app.state.main_loop,
                    app.state.agent_runtime,
                    app.state.event_journal,
                    source_owner,
                )
            except _CommitmentSourceUnavailable:
                app.state._commitment_source_owner = None
            try:
                source_owner = app.state._motivation_source_owner
                goal_owner = app.state._goal_source_owner
                commitment_owner = app.state._commitment_source_owner
                if source_owner is None or goal_owner is None or commitment_owner is None:
                    raise _PlanSourceUnavailable("R16 prerequisite owners unavailable")
                app.state._plan_preview_owner = _PlanPreviewOwner(
                    app.state.main_loop,
                    app.state.agent_runtime,
                    app.state.event_journal,
                    source_owner,
                    goal_owner,
                    commitment_owner,
                )
            except _PlanSourceUnavailable:
                app.state._plan_preview_owner = None
            preview_owner = app.state._plan_preview_owner
            try:
                narrative_reader = QualifiedNarrativeSourceGate(
                    app.state.agent_runtime,
                    app.state.event_journal,
                    app.state.experience_store,
                    app.state.memory_system,
                    app.state.main_loop.context_registry,
                )
            except QualifiedProposalUnavailable:
                # Older authorized injected MainLoops can use a distinct
                # Experience storage root. They retain their original
                # functionality, but NEVER gain positive R15 source/admission
                # authority from these mismatched owners. If this instance
                # has a restored subjective revision, refuse startup instead
                # of silently running with unqualified biography.
                if app.state.r15_state_port.narrative.snapshot().revision != 0:
                    raise StateRecoveryError(
                        "Persisted R15 narrative Source owners are inconsistent"
                    ) from None
            else:
                app.state.r15_state_port.narrative._bind_source_gate_for_state(
                    narrative_reader
                )
                # U6 uses the already-authoritative WAL/Runtime, no new owner.
                app.state.r15_state_port._bind_private_read_sources(
                    app.state.agent_state_store, app.state.agent_runtime
                )
            # IP-10: the CommittedDecision issuer exists only with an adopted
            # SubjectHistory store and a bound Plan preview owner; otherwise
            # PLAN_PREVIEW_REVIEW stays the unchanged U3-A preview.
            app.state.decision_issuer = None
            app.state.intent_issuer = None
            app.state.expectation_issuer = None
            app.state.feedback_owner = None
            app.state.wake_claim_owner = None
            app.state.wake_review_owner = None
            app.state.wake_outbox_owner = None
            app.state.policy_owner = None
            app.state.approval_owner = None
            app.state.outcome_owner = None
            app.state.wake_materializer = None
            app.state.wake_scheduler = None
            app.state.r18_executor = None
            # IP-18a: one runtime_instance_id per process; the SweepGate is
            # closed from construction (DISABLED, never opened, with
            # r18.enabled false) and is built BEFORE the Decision issuer.
            runtime_instance_id = new_runtime_instance_id()
            r18_gate = SweepGate(enabled=app_settings.r18.enabled)
            app.state.r18_gate = r18_gate
            # IP-18b: the sweep publishes the target facts here; the Decision
            # issuer reads them (no I/O).
            r18_facts = FactsHolder()
            app.state.r18_facts = r18_facts
            history_store = getattr(app.state, "subject_history_store", None)
            if history_store is not None and preview_owner is not None:
                interpretation_reader = R15InterpretationReader(
                    app.state.r15_state_port
                )
                app.state.decision_issuer = _DecisionIssuer(
                    preview_owner,
                    history_store,
                    app.state.event_journal,
                    app.state.state_recovery,
                    app.state.agent_state_store,
                    interpretation_reader.read,
                    # IP-16b: the ledger reader keys the obligation with the
                    # secret next to the R18 target (read only when the
                    # store holds R17 / R18 data).
                    target_path=app_settings.r18.target_path,
                    # IP-18b: the gate's read-only BLOCKED_TARGET view (with
                    # the 5-minute clear dwell) and the sweep's TargetFacts.
                    blocked_target=r18_gate.blocked_target,
                    target_facts=r18_facts.get,
                )
                preview_owner._bind_issuer(app.state.decision_issuer)
                # IP-16a-2 (#411 D1 §1/§3): the R18 Intent issuer lives beside
                # the Decision issuer. With r18.enabled false it is installed
                # but every event HOLDs R18_DISABLED, and the driver gets no
                # issuer, so it never submits one.
                app.state.intent_issuer = ReviewArtifactIntentIssuerV1(
                    app.state.decision_issuer,
                    app.state.agent_runtime,
                    enabled=app_settings.r18.enabled,
                    target_path=app_settings.r18.target_path,
                    # IP-17a (D1 r7 §3a): the Intent's approval window.
                    approval_window_seconds=app_settings.r18.approval_window_seconds,
                    # IP-18a: the real gate (closed until the sweep ends).
                    admission_gate=r18_gate,
                )
                # IP-16a-3 (#411 D1 §1/§4): the R17 forecast issuer, installed
                # and gated exactly like the Intent issuer.
                app.state.expectation_issuer = ExpectationIssuerV1(
                    app.state.decision_issuer,
                    app.state.agent_runtime,
                    enabled=app_settings.r18.enabled,
                )
                # IP-19 (#367 D-R17 §3/§4): the R17 Assessment / Feedback
                # owner, installed and gated exactly like the forecast issuer.
                app.state.feedback_owner = FeedbackOwnerV1(
                    app.state.decision_issuer,
                    app.state.agent_runtime,
                    enabled=app_settings.r18.enabled,
                )
                # IP-20c (#411 IP-20 D1 r3 §2): the Wake claim / terminal owner
                # and the Wake review owner, installed beside the Decision
                # issuer. With r19.enabled false every event HOLDs
                # R19_DISABLED before anything is read, and no Scheduler
                # exists to submit one (IP-20d).
                _wake_timing = WakeTiming(
                    goal_wake_delay_s=app_settings.r19.goal_wake_delay_s,
                    commitment_wake_delay_s=app_settings.r19.commitment_wake_delay_s,
                    feedback_wake_delay_s=app_settings.r19.feedback_wake_delay_s,
                    deadline_margin_s=app_settings.r19.deadline_margin_s,
                    claim_lease_s=app_settings.r19.claim_lease_s,
                    tick_s=app_settings.r19.tick_s,
                )
                app.state.wake_claim_owner = WakeClaimOwnerV1(
                    app.state.decision_issuer,
                    app.state.agent_runtime,
                    enabled=app_settings.r19.enabled,
                    timing=_wake_timing,
                )
                app.state.wake_review_owner = WakeReviewOwnerV1(
                    app.state.decision_issuer,
                    app.state.agent_runtime,
                    enabled=app_settings.r19.enabled,
                    timing=_wake_timing,
                )
                # IP-21c (IP-21 D1 r3 §3, §5-3): the Inbox ACK owner.  It reads
                # the ContextRegistry only through ``registry.get`` on the
                # runtime thread (no Context is created or selected).
                app.state.inbox_ack_owner = InboxAckOwnerV1(
                    app.state.decision_issuer,
                    app.state.agent_runtime,
                    enabled=app_settings.r19.enabled,
                    timing=_wake_timing,
                    registry=lambda: getattr(
                        getattr(app.state, "main_loop", None), "context_registry", None
                    ),
                )
                # IP-21b: the Outbox owner (R19_WAKE_COMPLETE), built only with
                # r19.enabled; without it no Scheduler exists to submit an event.
                if app_settings.r19.enabled:
                    app.state.wake_outbox_owner = OutboxOwnerV1(
                        app.state.decision_issuer,
                        app.state.agent_runtime,
                        enabled=True,
                        timing=_wake_timing,
                        outbox_ttl_s=app_settings.r19.outbox_ttl_s,
                    )
                # IP-17a (#411 D1 r7 §1/§2): the R18 Policy owner, installed
                # and gated exactly like the Intent issuer.
                app.state.policy_owner = ReviewArtifactPolicyV1(
                    app.state.decision_issuer,
                    app.state.agent_runtime,
                    enabled=app_settings.r18.enabled,
                    target_path=app_settings.r18.target_path,
                    admission_gate=r18_gate,
                )
                # IP-18a (IP-18 D1 r4 §5): the Outcome owner, installed and
                # gated like the others; the executor exists only with
                # r18.enabled (no thread, no target access otherwise).
                app.state.outcome_owner = OutcomeOwnerV1(
                    app.state.policy_owner,
                    app.state.agent_runtime,
                    enabled=app_settings.r18.enabled,
                    target_path=app_settings.r18.target_path,
                )
                # ``r18_executor_enabled`` is a test seam (default True): the
                # IP-12..IP-17 harness runs the owners with no executor and
                # opens the gate by hand. Production never sets it.
                if app_settings.r18.enabled and getattr(
                    app.state, "r18_executor_enabled", True
                ):
                    decision_issuer = app.state.decision_issuer

                    def _notify_outcome() -> None:
                        driver = getattr(app.state, "r16_driver", None)
                        if driver is not None:
                            driver.notify_outcome_committed()

                    def _read_adopted_records() -> Any:
                        return SubjectHistoryReader(
                            app.state.event_journal, decision_issuer._store
                        ).adopted_records()

                    def _read_claim_keys() -> ClaimKeys:
                        reader = SubjectHistoryReader(
                            app.state.event_journal, decision_issuer._store
                        )
                        incarnation = reader.classify().incarnation
                        if not incarnation:
                            # No incarnation: facts would misread this
                            # process' own effects as prior. Fail the sweep.
                            raise RuntimeError("no current incarnation")
                        return ClaimKeys(
                            decision_issuer._store.prior_claims(incarnation),
                            decision_issuer._store.current_claim_keys(incarnation),
                        )

                    app.state.r18_executor = R18Executor(
                        target_path=app_settings.r18.target_path,
                        runtime_instance_id=runtime_instance_id,
                        gate=r18_gate,
                        outcome_owner=app.state.outcome_owner,
                        read_records=_read_adopted_records,
                        has_exclusive_authority=lambda: bool(
                            app.state.event_journal.has_exclusive_authority
                        ),
                        read_claim_keys=_read_claim_keys,
                        facts=r18_facts,
                        # IP-19: an Outcome starts the driver's Assessment /
                        # Feedback chain (late-bound: the driver is built
                        # after the executor; a no-op until it exists).
                        on_outcome=_notify_outcome,
                    )
                elif app_settings.r18.enabled:
                    r18_gate.open()  # the test seam above: no executor, no sweep
                # IP-17b (#411 D1 r7 §1/§3): the Approval owner (challenge
                # issue and expiry).  Its boot id is a fresh UUID per API
                # process (HD-10 (b)): this lifespan.
                app.state.approval_owner = ApprovalChallengeOwnerV1(
                    app.state.policy_owner,
                    app.state.agent_runtime,
                    enabled=app_settings.r18.enabled,
                    ttl_seconds=app_settings.r18.approval_ttl_seconds,
                    admission_gate=r18_gate,
                    runtime_instance_id=runtime_instance_id,
                    on_claimed=(
                        None
                        if app.state.r18_executor is None
                        else app.state.r18_executor.enqueue
                    ),
                )
            if app.state.decision_issuer is not None:
                # IP-20b (IP-20 D1 §8): the Wake materializer, installed beside
                # the issuer. With r19.enabled false every event would HOLD
                # R19_DISABLED before reading anything, and nothing submits one
                # (no Scheduler exists until IP-20d, and none without r19).
                app.state.wake_materializer = WakeMaterializerV1(
                    app.state.decision_issuer,
                    app.state.agent_runtime,
                    enabled=app_settings.r19.enabled,
                    timing=WakeTiming(
                        goal_wake_delay_s=app_settings.r19.goal_wake_delay_s,
                        commitment_wake_delay_s=app_settings.r19.commitment_wake_delay_s,
                        feedback_wake_delay_s=app_settings.r19.feedback_wake_delay_s,
                        deadline_margin_s=app_settings.r19.deadline_margin_s,
                        claim_lease_s=app_settings.r19.claim_lease_s,
                        tick_s=app_settings.r19.tick_s,
                    ),
                    max_age_s=app_settings.r19.materialize_max_age_s,
                )
                # IP-20d (IP-20 D1 r3 §4-1, §8): the Wake Scheduler exists, and its
                # thread starts, only with r19.enabled and every R19 owner
                # installed.  Disabled: None, no thread, no R19 event.
                # ``r19_scheduler_enabled`` is a test seam (default True), like
                # ``r18_executor_enabled``.
                if (
                    app_settings.r19.enabled
                    and getattr(app.state, "r19_scheduler_enabled", True)
                    and app.state.wake_claim_owner is not None
                    and app.state.wake_review_owner is not None
                ):
                    # A Scheduler failure never blocks the subject (PHILOSOPHY):
                    # without it R19 simply does not run.
                    try:
                        app.state.wake_scheduler = WakeScheduler(
                        app.state.agent_runtime,
                        app.state.event_journal,
                        app.state.wake_materializer,
                        app.state.wake_claim_owner,
                        app.state.wake_review_owner,
                        outbox_owner=app.state.wake_outbox_owner,
                        timing=app.state.wake_claim_owner.timing,
                            rescan_s=app_settings.r19.rescan_s,
                        )
                    except Exception:
                        app.state.wake_scheduler = None
                        logging.getLogger(__name__).warning(
                            "R19 Wake Scheduler could not be built; R19 stays idle",
                            exc_info=True,
                        )
            # IP-6b (#370 R20-DRV): the R16 driver exists only with every
            # owner bound; it runs only after the unique activation event.
            if preview_owner is None:
                app.state.r16_driver = None
            else:
                intent_issuer = app.state.intent_issuer
                expectation_issuer = app.state.expectation_issuer
                policy_owner = app.state.policy_owner
                feedback_owner = app.state.feedback_owner
                app.state.r16_driver = R16Driver(
                    app.state.agent_runtime,
                    app.state._motivation_source_owner,
                    app.state._goal_source_owner,
                    app.state._commitment_source_owner,
                    preview_owner,
                    active=driver_activation(app.state.event_journal.inspect())
                    is not None,
                    self_goal_active=self_goal_activation(
                        app.state.event_journal.inspect()
                    )
                    is not None,
                    self_goal_per_incarnation=app_settings.self_goal.per_incarnation,
                    intent_issuer=(
                        intent_issuer
                        if intent_issuer is not None and intent_issuer.enabled
                        else None
                    ),
                    expectation_issuer=(
                        expectation_issuer
                        if expectation_issuer is not None
                        and expectation_issuer.enabled
                        else None
                    ),
                    policy_owner=(
                        policy_owner
                        if policy_owner is not None and policy_owner.enabled
                        else None
                    ),
                    gate=r18_gate if app_settings.r18.enabled else None,
                    feedback_owner=(
                        feedback_owner
                        if feedback_owner is not None and feedback_owner.enabled
                        else None
                    ),
                    # IP-20b / IP-20d: a cause is terminal -> nudge the Scheduler
                    # (non-blocking; None unless the Scheduler exists).
                    on_cause_terminal=(
                        None
                        if app.state.wake_scheduler is None
                        else app.state.wake_scheduler.nudge
                    ),
                )
        except BaseException:
            app.state.event_journal.close()
            raise
        try:
            app.state.emotion_timer = getattr(
                app.state, "emotion_timer", None
            ) or EmotionTimer(
                app.state.agent_runtime,
                app_settings.emotion.timer_interval_seconds,
                app.state.main_loop.emotion_tick,
            )
        except BaseException:
            app.state.agent_runtime.shutdown()
            app.state.event_journal.close()
            raise
        # R23: a service left by an earlier cycle belongs to a runtime and a Journal that are gone; start from none (the routes
        # answer 404) and let ``_start_chat_turns`` build one only where the runtime really starts.
        app.state.chat_turn_service = None
        if (
            not app.state.external_reconciliation_required
            and app.state.startup_retention_admission_available
        ):
            try:
                assert recovery is not None
                # Startup rescan input, read before the runtime starts so no
                # event can interleave (#370 D0 §5; IP-6b review P2-6).
                r16_rescan = (
                    None
                    if app.state.r16_driver is None
                    else rescan_from(
                        app.state.main_loop.export_goal_state(),
                        app.state.main_loop.export_commitment_state(),
                        _self_goal_rescan(app, app_settings),
                    )
                )
                _start_chat_turns(app, app_settings)  # R23: before the runtime accepts anything, after recovery
                app.state.agent_runtime.start()
                app.state.state_recovery.publish_boot_anchor(recovery)
                if app_settings.emotion.timer_enabled:
                    app.state.emotion_timer.start()
                if app.state.r16_driver is not None:
                    app.state.r16_driver.start(r16_rescan)
                # IP-20d: the Wake Scheduler starts after the runtime and the
                # driver; its first tick submits the startup materialize scan.
                if app.state.wake_scheduler is not None:
                    try:
                        app.state.wake_scheduler.start()
                    except Exception:
                        logging.getLogger(__name__).warning(
                            "R19 Wake Scheduler could not start; R19 stays idle",
                            exc_info=True,
                        )
                        app.state.wake_scheduler = None
                # IP-17b (§8): the BOOT_CHANGED expiry scan (r18.enabled only).
                if app.state.approval_owner is not None:
                    app.state.approval_owner.start()
                # IP-18a: the sweep (S1-S5) runs as the executor's first job;
                # the gate stays closed until it ends.
                if app.state.r18_executor is not None:
                    app.state.r18_executor.start()
            except BaseException:
                if getattr(app.state, "wake_scheduler", None) is not None:
                    app.state.wake_scheduler.stop()
                if getattr(app.state, "approval_owner", None) is not None:
                    app.state.approval_owner.stop()
                if getattr(app.state, "r18_executor", None) is not None:
                    app.state.r18_executor.stop()
                if getattr(app.state, "r16_driver", None) is not None:
                    app.state.r16_driver.stop()
                app.state.emotion_timer.stop()
                app.state.agent_runtime.shutdown()
                app.state.event_journal.close()
                raise
        # F15 DC-6: the HARD-band ladder's watcher.  Only with mode "continue"
        # AND hard_band_auto_shrink; otherwise no thread and no key exist and
        # the HARD band behaves as before.  Stopped FIRST in the teardown: it
        # uses the Runtime and the Journal.
        _start_hard_band_watcher(app)
        _start_delegation(app)
        try:
            yield
        finally:
            if getattr(app.state, "delegation_trigger", None) is not None:
                try:
                    app.state.delegation_trigger.stop()
                except Exception:  # stop() joins for a bounded time (busy timeout + grace) and returns even if the thread is stuck; it stays in threads_alive()
                    logging.getLogger(__name__).warning("Delegation Trigger did not stop cleanly", exc_info=True)
            hard_band_watcher = getattr(app.state, "hard_band_watcher", None)
            if hard_band_watcher is not None:
                hard_band_watcher.stop()
            # IP-20d: the Scheduler submits Runtime events, so it stops first.
            if getattr(app.state, "wake_scheduler", None) is not None:
                app.state.wake_scheduler.stop()
            if getattr(app.state, "approval_owner", None) is not None:
                app.state.approval_owner.stop()
            # IP-18a: the executor submits Runtime events, so it stops before
            # the driver and the Runtime.
            if getattr(app.state, "r18_executor", None) is not None:
                app.state.r18_executor.stop()
            # The driver stops and joins before the runtime (#370 D2 P2-3).
            if getattr(app.state, "r16_driver", None) is not None:
                app.state.r16_driver.stop()
            app.state.emotion_timer.stop()
            app.state.chat_turn_service = None  # R23: its runtime and Journal are about to close
            app.state.agent_runtime.shutdown()
            app.state.event_journal.close()
            if getattr(app.state, "subject_history_store", None) is not None:
                app.state.subject_history_store.close()

    dc_settings = app_settings.degraded_continuation
    supervised = dc_settings.mode == "continue"

    @asynccontextmanager
    async def _supervised_cycle(app: FastAPI) -> AsyncIterator[None]:
        """One supervised cycle: the unchanged cycle body plus the mandatory
        failure-path cleanup (D1 sec. 5.3 item 8).  Whatever the body leaves
        open on a failed start or a failed teardown is released here, so a
        refused cycle leaks no descriptor, lease or store."""

        try:
            async with _subject_cycle(app):
                yield
        finally:
            _stop_leftover_owners(app)
            _release_cycle_resources(app)

    def _ready_report(app: FastAPI) -> ReadyReport:
        runtime = getattr(app.state, "agent_runtime", None)
        if getattr(runtime, "status", None) is AgentRuntimeStatus.ACCEPTING:
            return ReadyReport(serving=True)
        base = _health_base()
        return ReadyReport(
            serving=False, reason=base.get("reason") or "agent_runtime_unavailable"
        )

    @asynccontextmanager
    async def _supervised_lifespan(app: FastAPI) -> AsyncIterator[None]:
        supervisor: SubjectSupervisor = app.state.dc_supervisor
        supervisor.start()
        try:
            yield  # at once: /health and the 503 middleware answer from here
        finally:
            # SIGTERM: bounded by T_shutdown_join, and off the server loop.
            await asyncio.get_running_loop().run_in_executor(
                None, supervisor.shutdown
            )

    app = FastAPI(
        title=app_settings.project.name,
        lifespan=_supervised_lifespan if supervised else _subject_cycle,
    )
    app.state.settings = app_settings
    # F15 DC-1: the record behind /health's dc_* fields and /health/dc.  The
    # two health routes close over this object, so reading it needs no
    # app.state.  Only the supervisor (mode "continue") publishes into it.
    dc_status = DegradedContinuationStatus()
    app.state.dc_status = dc_status
    dc_supervisor: SubjectSupervisor | None = None
    if supervised:
        dc_supervisor = SubjectSupervisor(
            app,
            dc_settings,
            dc_status,
            cycle_factory=_supervised_cycle,
            ready_report=_ready_report,
        )
        app.state.dc_supervisor = dc_supervisor

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        """Return bounded validation details without echoing request payloads."""

        is_context_path = request.url.path == "/api/contexts" or (
            request.url.path.startswith("/api/contexts/")
        )
        is_values_path = request.url.path == "/api/values" or (
            request.url.path.startswith("/api/values/")
        )
        if (
            request.url.path not in {"/api/chat", "/api/chat/debug"}
            and not is_context_path
            and not is_values_path
        ):
            return await default_validation_exception_handler(request, error)
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    {
                        "type": str(item.get("type", "validation_error")),
                        "loc": list(item.get("loc", ())),
                        "msg": "Invalid request",
                    }
                    for item in error.errors()
                ]
            },
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Origin/Host guard for /api outside /api/r18 (CSRF / DNS rebinding now
    # that the token layer is gone).  Added after CORS, so it is OUTSIDE it:
    # a refusal carries no CORS headers.  The R18 guard (mounted below) is
    # outside this one and owns /api/r18/*.
    app.add_middleware(
        ApiOriginGuard,
        config=OriginGuardConfig.from_settings(app_settings.api),
        exempt_prefix="/api/r18",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        # ``dc_*`` fields are added only when the degraded-continuation record
        # has something to say; while it is inactive the answer is unchanged.
        if dc_supervisor is None:
            return {**_health_base(), **dc_status.health_fields()}
        return {**_supervised_health_base(dc_supervisor), **dc_status.health_fields()}

    @app.get("/health/dc")
    def health_dc() -> dict[str, str]:
        """Read-only degraded-continuation state.  Touches no ``app.state``
        value, so it answers in every phase (including a failed start)."""

        return dc_status.snapshot()

    def _supervised_health_base(supervisor: SubjectSupervisor) -> dict[str, str]:
        """Mode "continue": computed from the supervisor first; ``app.state``
        is read only while SERVING (a cycle may be tearing it down)."""

        phase = supervisor.phase
        if phase is DcState.SERVING:
            try:
                return _health_base()
            except AttributeError:
                phase = DcState.RESTARTING  # the cycle ended under this request
        reason = phase_detail(phase)
        if phase is DcState.RECONCILING:
            # today's DEGRADED-UP reason, as the cycle reported it
            reason = dc_status.snapshot().get("dc_reason") or reason
        return {
            "status": "degraded",
            "project": app_settings.project.name,
            "reason": reason,
        }

    def _health_base() -> dict[str, str]:
        if app.state.external_reconciliation_required:
            return {
                "status": "degraded",
                "project": app_settings.project.name,
                "reason": app.state.reconciliation_degraded_reason
                or "external_reconciliation_required",
            }
        retention_band: EventJournalAdmissionBand | None
        journal_unreadable = False
        try:
            retention_status = app.state.event_journal.admission_status()
            retention_available = retention_status.available
            retention_band = retention_status.band
        except EventJournalError:
            retention_available = False
            retention_band = None
            journal_unreadable = True
        if (
            not retention_available
            or not app.state.startup_retention_admission_available
        ):
            hard = retention_band is EventJournalAdmissionBand.HARD or (
                app.state.startup_retention_reason == "journal_hard_limit"
            )
            if hard:
                reason = "journal_hard_limit"
            elif journal_unreadable:
                # Not retention: the Journal could not be inspected at all.
                reason = "event_journal_unavailable"
            else:
                reason = "event_journal_retention_exhausted"
            return {
                "status": "degraded",
                "project": app_settings.project.name,
                "reason": reason,
            }
        if app.state.agent_runtime.status is not AgentRuntimeStatus.ACCEPTING:
            return {
                "status": "degraded",
                "project": app_settings.project.name,
                "reason": "agent_runtime_unavailable",
            }
        if retention_band is EventJournalAdmissionBand.SOFT:
            # Cognition continues; DEBUG_CHAT and adapter work are refused,
            # and Sleep skips training (#381 D2 P1-4).
            return {
                "status": "degraded",
                "project": app_settings.project.name,
                "reason": "journal_soft_limit",
            }
        return {"status": "ok", "project": app_settings.project.name}

    app.add_exception_handler(ChatLogUnavailable, _chat_log_unavailable)
    app.include_router(chat.router)
    app.include_router(chat_turns.router)
    app.include_router(contexts.router)
    app.include_router(debug.router)
    app.include_router(memory.router)
    app.include_router(sleep.router)
    app.include_router(training.router)
    app.include_router(adapters.router)
    app.include_router(values.router)
    app.include_router(r16.router)
    # IP-17c (#411 D1 r7 §4): the approval API and its request guards exist
    # only with r18.enabled, and the guard goes AFTER the CORS middleware
    # (outside it) so an OPTIONS preflight is refused before CORS answers.
    # With r18.enabled false nothing is mounted: every /api/r18 path is a 404.
    if app_settings.r18.enabled:
        require_approval_binding(app_settings.api.host, app_settings.r18)
        mount_approval_api(app, app_settings.r18)
    # IP-21c (IP-21 D1 r3 §5-1, A-7): the Inbox routes, on the same server with
    # the chat route's authentication / CORS / exposure, exist only with
    # r19.enabled; otherwise every /api/r19/inbox path is a 404.
    if app_settings.r19.enabled:
        mount_inbox_api(app)

    if dc_supervisor is not None:
        # Outermost (added last): every path except /health and /health/dc is
        # a 503 with the phase while the subject is not SERVING.
        app.add_middleware(SubjectPhaseMiddleware, supervisor=dc_supervisor)
        # Every key set so far (settings, dc_*, the mounts' limits and guard
        # config) belongs to the app, not to a cycle: the reset keeps them.
        dc_supervisor.capture_baseline()

    return app


# No module-level ASGI app: plain imports must not select ambient settings.


def main() -> None:
    """Run the development API server."""

    settings = get_settings()
    uvicorn.run(
        "suzka.api.dev_asgi:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=False,
    )


def _self_goal_rescan(app: FastAPI, app_settings: Settings) -> tuple[Any, ...]:
    """IP-11 rescan (a): read before the runtime starts (#370 D2 P0-1)."""

    marker = self_goal_activation(app.state.event_journal.inspect())
    if marker is None or marker.processing_sequence is None:
        return ()
    store = app.state.experience_store

    def experience_ref(experience_id: str) -> _MotivationSourceRef | None:
        try:
            record = store.load_committed_current(experience_id).record
        except Exception:
            return None
        return _MotivationSourceRef(
            record.source_event_id, record.source_event_sequence, record.source_episode_id
        )

    return self_goal_targets(
        app.state.main_loop.export_motivation_state(),
        app.state.main_loop.export_goal_state(),
        app.state.main_loop.export_commitment_state(),
        experience_ref,
        marker_sequence=marker.processing_sequence,
        min_strength=app_settings.self_goal.min_strength,
        stale_after_hours=app_settings.self_goal.stale_after_hours,
        now=datetime.now(timezone.utc),
    )


def _open_subject_history(
    app_settings: Settings, journal: EventJournal
) -> SubjectHistoryStore | None:
    """IP-9 U4-3: open (or, before adoption, create) the SubjectHistoryDB."""

    settings = app_settings.subject_history
    if not settings.enabled:
        if adopted_history_baseline(journal.inspect()) is not None:
            raise StateRecoveryError(
                "subject.history is adopted; SubjectHistory cannot be disabled"
            )
        return None
    path = settings.path.expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # No realpath: the store refuses a symlinked parent itself (P2-2).
        return open_or_create_store(
            journal,
            path.parent.absolute() / path.name,
            subject_id=app_settings.project.name,
            max_page_count=settings.max_page_count,
            r18_enabled=app_settings.r18.enabled,
            r19_enabled=app_settings.r19.enabled,
            plan_hold_receipts=settings.plan_hold_receipts,
        )
    except (HistoryAdoptionError, OSError) as error:
        raise StateRecoveryError(f"SubjectHistory is unavailable: {error}") from error


async def _chat_log_unavailable(_request: Request, _error: Exception) -> JSONResponse:
    """The display-only Chat transcript store failed; the session routes answer 503."""

    return JSONResponse(status_code=503, content={"detail": "Chat history is unavailable"})


if __name__ == "__main__":
    main()
