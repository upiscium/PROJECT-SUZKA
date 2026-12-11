"""Delegation S1+S2 (#430): the Trigger thread (one-shot delegations and the occurrences of recurring schedules).

Owns: waking up, asking the ledger what is due, and the claim-then-fire of each due delegation.
May: read and write the delegation ledger.
Must not: call a model, a provider, a Tool or the AgentRuntime, or submit any runtime event.  It takes none of them
as an argument; its only effect is a ``notifications`` row.  Firing therefore costs zero inference calls.

Claim before fire: a due delegation is first CLAIMED (a compare-and-set in its own transaction), then FIRED with the
notification row.  A crash between the two leaves CLAIMED; ``start`` runs ``recover`` first, which FAILs it, so a
restart never fires the same delegation twice.  Same thread style as EmotionTimer / WakeScheduler.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from threading import Event, Lock, Thread, current_thread

from suzka.delegation.contracts import ContractRefusal, Reason
from suzka.delegation.ledger import DelegationLedger
from suzka.runtime.thread_liveness import ThreadLedger

_LOG = logging.getLogger(__name__)
_JOIN_GRACE_S = 3.0  # on top of the ledger busy timeout: the longest stop() waits for the thread


class DelegationTrigger:
    def __init__(self, ledger: DelegationLedger, poll_seconds: float) -> None:
        if isinstance(poll_seconds, bool) or not isinstance(poll_seconds, (int, float)) \
                or not math.isfinite(poll_seconds) or poll_seconds <= 0.0:
            raise ValueError("poll_seconds must be finite and greater than zero")
        self._ledger = ledger
        self._poll_seconds = float(poll_seconds)
        self._stop_event = Event()
        self._lock = Lock()
        self._thread: Thread | None = None
        self._thread_ledger = ThreadLedger()
        self._tick_hooks: list[Callable[[], object]] = []
        self._last_error: str | None = None  # the signature of the last logged tick failure (log once per distinct error)

    def start(self) -> None:
        """Recover, then start the thread once; repeated starts do not create threads."""

        with self._lock:
            if self._thread is not None or self._stop_event.is_set():
                return
            self._ledger.recover()
            self._thread = Thread(target=self._run, name="suzka-delegation-trigger", daemon=True)
            try:
                self._thread.start()
            except BaseException:
                self._thread = None
                raise
            self._thread_ledger.register(self._thread)

    def threads_alive(self) -> tuple[str, ...]:
        """Names of this owner's threads that are still alive (read-only)."""

        return self._thread_ledger.alive()

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join(self._ledger._busy_timeout + _JOIN_GRACE_S)
            if thread.is_alive():  # a tick stuck in the ledger: report once and go on; threads_alive() still lists it
                _LOG.warning("delegation trigger thread did not stop in time; continuing the teardown")
        with self._lock:
            if self._thread is thread:
                self._thread = None

    def add_tick_hook(self, hook: Callable[[], object]) -> None:
        """Run ``hook`` once per tick on this thread (S3: the file Watcher).  Register before ``start``.  A failing hook
        is logged (class name only) and never stops the Trigger."""

        self._tick_hooks.append(hook)

    def _run_hooks(self) -> None:
        for hook in self._tick_hooks:
            try:
                hook()
            except Exception as error:
                _LOG.warning("delegation tick hook failed: %s", type(error).__name__)

    def tick(self) -> int:
        """One due check; returns how many delegations fired.  The hooks run last, also when the ledger work raised
        (the exception still propagates; a hook failure never replaces it)."""

        try:
            return self._tick_due()
        finally:
            self._run_hooks()  # after the sweep and fires: slow hashing never delays a due one-shot

    def _tick_due(self) -> int:
        fired = 0
        for delegation_id in self._ledger.sweep().due:
            if not self._ledger.claim(delegation_id):
                continue  # cancelled or claimed by someone else in the meantime
            try:
                self._ledger.fire(delegation_id)
                fired += 1
            except Exception:  # never log text: ids only
                _LOG.warning("delegation %s could not be fired", delegation_id, exc_info=True)
                try:
                    self._ledger.fail(delegation_id, Reason.FIRE_ERROR)
                except ContractRefusal:
                    pass
        return fired

    def _run(self) -> None:
        while not self._stop_event.wait(self._poll_seconds):
            try:
                self.tick()
                self._last_error = None
            except Exception as error:  # a ledger hiccup must not kill the thread; the next tick retries
                signature = f"{type(error).__name__}: {error}"
                if signature != self._last_error:  # no per-poll log spam while the same error persists
                    self._last_error = signature
                    _LOG.warning("delegation tick failed", exc_info=True)


__all__ = ["DelegationTrigger"]
