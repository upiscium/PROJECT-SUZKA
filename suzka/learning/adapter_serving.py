"""R22 (#532, unit 22d): what serving loads at start: the ONE active adapter, only if its evidence still holds.

``attach_active_adapter(provider, settings)`` is called once when the server builds its model provider.  It never stops
the server from starting: on anything wrong the provider keeps the BASE model and ``provider.adapter_state`` says why
(``refused:<code>``); the code is logged without any adapter content.

An adapter is attached only if ALL of these hold, checked now:

* the registry holds exactly one entry in state ``active`` (none: nothing to do; more than one: refuse);
* ``model.revision`` is configured (the pinned base revision that serves; unset means no adapter is loaded);
* the entry was approved by a named human on a pinned passing evaluation record: lineage (22a) re-verified for this
  serving model and revision, and the record (22b) at the pinned path is intact, for this adapter and provenance, passes,
  and is the pinned digest;
* the adapter files are COPIED from the verified source into a private temporary directory, each file hashed while it is
  read once and compared with the provenance's digest: the bytes the model loads are exactly the bytes that were verified
  (the source directory can change after the check without effect).

Marking an adapter ``active`` is the Human's (22c); serving only reads it.  Rollback = ``adapter_cli rollback`` and a
restart: with no active adapter the base model serves."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any, Final

from suzka.config import Settings
from suzka.learning.adapter_evaluation import EvaluationRefusal, Thresholds, load_suite, verify_record
from suzka.learning.adapter_lineage import Lineage, LineageRefusal, verify_for_promotion
from suzka.learning.adapter_registry import AdapterEntry, AdapterRegistry, AdapterStatus

LOGGER = logging.getLogger(__name__)
COPY_CHUNK: Final = 1024 * 1024
_APPROVER: Final = re.compile(r"human:[A-Za-z0-9._-]{1,64}")


class ServingRefusal(ValueError):
    """A closed reason an active adapter was not attached."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def _copy_verified(source: Path, lineage: Lineage, target: Path) -> None:
    """Copy every listed file into ``target`` reading each once, refusing if a digest or size differs."""

    for name, digest, size in lineage.adapter_files:
        descriptor = os.open(source / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ServingRefusal("ADAPTER_FILES_CHANGED", f"{name} is not a regular file")
            hasher = hashlib.sha256()
            copied = 0
            out = os.open(target / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(descriptor, "rb", closefd=False) as reader, os.fdopen(out, "wb", closefd=False) as writer:
                    for chunk in iter(lambda: reader.read(COPY_CHUNK), b""):
                        hasher.update(chunk)
                        copied += len(chunk)
                        if copied > size:  # a file that grows while it is read is refused at once, not read to the end
                            raise ServingRefusal("ADAPTER_FILES_CHANGED", f"{name} grew while it was copied")
                        writer.write(chunk)
                    writer.flush()
                    os.fsync(out)
            finally:
                os.close(out)
        finally:
            os.close(descriptor)
        if (hasher.hexdigest(), copied) != (digest, size):
            raise ServingRefusal("ADAPTER_FILES_CHANGED", f"{name} changed while it was copied")


def _verify_active(entry: AdapterEntry, settings: Settings) -> Lineage:
    revision = settings.model.revision
    if revision is None:
        raise ServingRefusal("REVISION_NOT_CONFIGURED", "model.revision is not set")
    if (entry.approved_by is None or not _APPROVER.fullmatch(entry.approved_by) or entry.evaluation_sha256 is None
            or entry.eval_result_path is None):
        raise ServingRefusal("EVIDENCE_MISSING", "the active entry records no named-human approval or evaluation")
    # The suite and thresholds are the defaults, as ``AdapterPromotion`` uses them: an evaluation run with others is
    # refused here (EVIDENCE_RECORD_MISMATCH), which fails closed.  Keep the two in step.
    try:
        lineage = verify_for_promotion(entry, serving_model_id=settings.model.primary_id, serving_revision=revision)
        record = verify_record(Path(entry.eval_result_path), entry, suite=load_suite(), thresholds=Thresholds())
    except (LineageRefusal, EvaluationRefusal) as refusal:
        raise ServingRefusal(f"EVIDENCE_{refusal.code}", refusal.detail) from refusal
    if record.record_sha256 != entry.evaluation_sha256 or record.base_model_revision != revision:
        raise ServingRefusal("EVIDENCE_CHANGED", "the evaluation record is not the pinned one")
    return lineage


def attach_from_verified_copy(provider: Any, entry: AdapterEntry, lineage: Lineage) -> None:
    """Copy the adapter's verified bytes into a private temporary directory and attach THAT to ``provider`` (the same
    path serving uses; the evaluation CLI uses it for the candidate).  Raises ``ServingRefusal`` on a changed file or a
    failed attach (the provider keeps its base layers)."""

    with tempfile.TemporaryDirectory(prefix="suzka-adapter-") as private:
        os.chmod(private, 0o700)
        _copy_verified(Path(entry.path), lineage, Path(private))
        # The directory is removed when this block ends: the provider must read the files during the call and keep no
        # lazy reference to them (PEFT loads safetensors eagerly).
        try:
            provider.attach_verified_adapter(private, entry.adapter_id)
        except Exception as error:  # noqa: BLE001 - a failed attach must leave the base model serving
            raise ServingRefusal("ATTACH_FAILED", type(error).__name__) from error


def attach_active_adapter(provider: Any, settings: Settings, registry: AdapterRegistry | None = None) -> str:
    """Attach the verified active adapter to ``provider`` (if it can take one); returns and records the outcome."""

    if not hasattr(provider, "attach_verified_adapter"):
        return "unsupported"
    state = "none"
    try:
        entries = (registry or AdapterRegistry(settings)).list()
        active = [entry for entry in entries if entry.status is AdapterStatus.ACTIVE]
        if len(active) > 1:
            raise ServingRefusal("MULTIPLE_ACTIVE", f"{len(active)} adapters are active")
        if active:
            entry = active[0]
            lineage = _verify_active(entry, settings)
            attach_from_verified_copy(provider, entry, lineage)
            state = f"loaded:{entry.adapter_id}"
    except Exception as error:  # noqa: BLE001 - whatever goes wrong, serving starts with the base model
        code = error.code if isinstance(error, ServingRefusal) else type(error).__name__
        state = f"refused:{code}"
        LOGGER.warning("active adapter not attached: %s", code)
    try:
        provider.adapter_state = state
    except Exception:  # noqa: BLE001 - a provider that cannot record the state still serves
        LOGGER.warning("the adapter state could not be recorded")
    return state


__all__ = ["ServingRefusal", "attach_active_adapter", "attach_from_verified_copy"]
