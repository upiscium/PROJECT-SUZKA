"""R22 (#532, unit 22c): the Human's path from an evaluated adapter to an active one, with rollback.

Every step that moves an adapter forward re-verifies its evidence first, fail-closed:

1. ``accept_evaluation``: the adapter's lineage (22a) and an evaluation record (22b) that PASSES for exactly this adapter,
   provenance, suite and thresholds -> ``trial_active`` ("passed evaluation, awaiting approval"), the record's digest
   pinned in the registry entry.  A failing, missing, altered or foreign record changes nothing.
2. ``approve``: the same checks again, and the record at the pinned path must still be the pinned one -> ``approved``,
   with ``approved_by`` (``human:<login>``) and the time.
3. ``activate``: once more, at the moment of activation -> ``active``; the adapter that was active is archived.
4. ``rollback``: ``active`` -> ``archived`` with a reason; with no active adapter serving runs the base model.

This module is the only caller of the registry's forward transitions.  It is imported by the Human CLI
(``adapter_cli``) and by nothing that a request, a model or SUZKA's own runtime reaches: ``tests/test_adapter_promotion.py``
pins that.  D9: approval and activation are the Human's; this code cannot tell who runs it, so who can run it is the
control (the CLI runs on the host, with the server stopped)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from suzka.learning.adapter_evaluation import EvaluationRefusal, Suite, Thresholds, load_suite, verify_record
from suzka.learning.adapter_lineage import LineageRefusal, verify_for_promotion
from suzka.learning.adapter_registry import AdapterEntry, AdapterRegistry, AdapterStatus

APPROVER_PREFIX: Final = "human:"


class PromotionRefusal(ValueError):
    """A closed refusal; ``code`` names it (evidence refusals carry the inner code)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


class AdapterPromotion:
    def __init__(self, registry: AdapterRegistry, *, serving_model_id: str, serving_revision: str,
                 suite: Suite | None = None, thresholds: Thresholds | None = None) -> None:
        self.registry = registry
        self.serving_model_id = serving_model_id
        self.serving_revision = serving_revision
        self.suite = suite or load_suite()
        self.thresholds = thresholds or Thresholds()

    def _entry(self, adapter_id: str, *expected: AdapterStatus) -> AdapterEntry:
        entry = self.registry.lookup(adapter_id)
        if entry is None:
            raise PromotionRefusal("UNKNOWN_ADAPTER", "no such adapter")
        if entry.status not in expected:
            raise PromotionRefusal("WRONG_STATE", f"the adapter is {entry.status.value}")
        return entry

    def _evidence(self, entry: AdapterEntry, record_path: Path) -> str:
        """Re-verify lineage and the evaluation record; returns the record's digest."""

        try:
            verify_for_promotion(entry, serving_model_id=self.serving_model_id, serving_revision=self.serving_revision)
            record = verify_record(record_path, entry, suite=self.suite, thresholds=self.thresholds)
        except (LineageRefusal, EvaluationRefusal) as refusal:
            raise PromotionRefusal(f"EVIDENCE_{refusal.code}", refusal.detail) from refusal
        if record.base_model_revision != self.serving_revision:
            raise PromotionRefusal("EVIDENCE_BASE_MODEL_MISMATCH", "the evaluation ran on another revision of the base model")
        return record.record_sha256

    def _pinned(self, entry: AdapterEntry) -> str:
        if entry.evaluation_sha256 is None or entry.eval_result_path is None:
            raise PromotionRefusal("EVIDENCE_MISSING", "the entry pins no evaluation record")
        digest = self._evidence(entry, Path(entry.eval_result_path))
        if digest != entry.evaluation_sha256:
            raise PromotionRefusal("EVIDENCE_CHANGED", "the record is not the one the registry pinned")
        return digest

    def accept_evaluation(self, adapter_id: str, record_path: Path) -> AdapterEntry:
        entry = self._entry(adapter_id, AdapterStatus.CANDIDATE)
        digest = self._evidence(entry, record_path)
        try:
            return self.registry.record_evaluation_pass(adapter_id, record_sha256=digest, record_path=record_path.absolute())
        except ValueError as error:
            raise PromotionRefusal("REGISTRY_REFUSED", str(error)[:120]) from error

    def approve(self, adapter_id: str, *, approved_by: str) -> AdapterEntry:
        entry = self._entry(adapter_id, AdapterStatus.TRIAL_ACTIVE)
        self._pinned(entry)
        try:
            return self.registry.mark_approved(adapter_id, approved_by=approved_by)
        except ValueError as error:
            raise PromotionRefusal("REGISTRY_REFUSED", str(error)[:120]) from error

    def activate(self, adapter_id: str) -> AdapterEntry:
        entry = self._entry(adapter_id, AdapterStatus.APPROVED)
        self._pinned(entry)
        try:
            return self.registry.activate_approved(adapter_id)
        except ValueError as error:
            raise PromotionRefusal("REGISTRY_REFUSED", str(error)[:120]) from error

    def rollback(self, adapter_id: str, *, reason: str) -> AdapterEntry:
        self._entry(adapter_id, AdapterStatus.ACTIVE)
        try:
            return self.registry.retire(adapter_id, reason=reason)
        except ValueError as error:
            raise PromotionRefusal("REGISTRY_REFUSED", str(error)[:120]) from error

    def reject(self, adapter_id: str) -> AdapterEntry:
        self._entry(adapter_id, AdapterStatus.CANDIDATE, AdapterStatus.TRIAL_ACTIVE, AdapterStatus.APPROVED)
        try:
            return self.registry.reject(adapter_id)
        except ValueError as error:
            raise PromotionRefusal("REGISTRY_REFUSED", str(error)[:120]) from error


__all__ = ["APPROVER_PREFIX", "AdapterPromotion", "PromotionRefusal"]
