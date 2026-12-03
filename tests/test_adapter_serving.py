"""R22d (#532): serving attaches only the one active adapter whose evidence still holds, else the base model.

Real lineage / evaluation / registry under tmp_path; a fake provider records what it was given.  No model, no GPU."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from suzka.config import Settings
from suzka.learning.adapter_promotion import AdapterPromotion
from suzka.learning.adapter_registry import AdapterEntry
from suzka.learning.adapter_serving import attach_active_adapter
from test_adapter_evaluation import Scripted, evaluate, suite, trained
from test_qlora_worker import REVISION


class FakeProvider:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.attached: list[tuple[str, dict[str, str]]] = []
        self.adapter_state = "none"

    def attach_verified_adapter(self, adapter_dir: str | Path, adapter_id: str) -> None:
        if self.fail:
            raise RuntimeError("peft exploded")
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(adapter_dir).iterdir()}
        self.attached.append((adapter_id, files))
        self.dir = Path(adapter_dir)


def settings_for(lab: Any, entry: AdapterEntry, *, revision: str | None = REVISION) -> Settings:
    settings = lab.registry.settings
    return settings.model_copy(update={"model": settings.model.model_copy(update={"primary_id": entry.base_model, "revision": revision})})


def active(tmp_path: Path) -> tuple[Any, AdapterEntry, Path]:
    lab, entry, results = trained(tmp_path)
    _, record_path = evaluate(entry, Scripted(suite), Scripted(suite), results)
    promo = AdapterPromotion(lab.registry, serving_model_id=entry.base_model, serving_revision=REVISION)
    promo.accept_evaluation(entry.adapter_id, record_path)
    promo.approve(entry.adapter_id, approved_by="human:me")
    promo.activate(entry.adapter_id)
    return lab, entry, record_path


def test_no_active_adapter_means_the_base_model(tmp_path: Path) -> None:
    lab, entry, _ = trained(tmp_path)
    provider = FakeProvider()
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "none" and provider.attached == []


def test_the_active_adapter_is_attached_from_a_verified_private_copy(tmp_path: Path) -> None:
    lab, entry, _ = active(tmp_path)
    provider = FakeProvider()
    state = attach_active_adapter(provider, settings_for(lab, entry), lab.registry)
    assert state == f"loaded:{entry.adapter_id}" and provider.adapter_state == state
    (adapter_id, files), = provider.attached
    original = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(entry.path).iterdir() if p.name != "provenance.json"}
    assert adapter_id == entry.adapter_id and files == original  # exactly the verified bytes, and not the provenance
    assert not provider.dir.exists() and str(provider.dir) != entry.path  # a temporary copy, gone afterwards


def test_without_a_configured_revision_nothing_is_loaded(tmp_path: Path) -> None:
    lab, entry, _ = active(tmp_path)
    provider = FakeProvider()
    assert attach_active_adapter(provider, settings_for(lab, entry, revision=None), lab.registry) == "refused:REVISION_NOT_CONFIGURED"
    assert provider.attached == []


def test_another_revision_or_model_than_the_adapter_was_trained_on_is_refused(tmp_path: Path) -> None:
    lab, entry, _ = active(tmp_path)
    provider = FakeProvider()
    assert attach_active_adapter(provider, settings_for(lab, entry, revision="d" * 40), lab.registry) == "refused:EVIDENCE_BASE_MODEL_MISMATCH"
    settings = settings_for(lab, entry)
    other = settings.model_copy(update={"model": settings.model.model_copy(update={"primary_id": "google/other"})})
    assert attach_active_adapter(provider, other, lab.registry) == "refused:EVIDENCE_BASE_MODEL_MISMATCH" and provider.attached == []


def test_changed_weights_a_damaged_record_or_a_missing_approval_are_refused(tmp_path: Path) -> None:
    lab, entry, record_path = active(tmp_path / "a")
    weights = Path(entry.path) / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes() + b"\0")
    provider = FakeProvider()
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "refused:EVIDENCE_ADAPTER_FILES_CHANGED"
    lab, entry, record_path = active(tmp_path / "b")
    record_path.write_bytes(b"{}")
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "refused:EVIDENCE_RECORD_INVALID"
    lab, entry, record_path = active(tmp_path / "c")
    lab.registry._replace(entry.adapter_id, approved_by=None)  # noqa: SLF001 - a hand-edited registry
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "refused:EVIDENCE_MISSING"
    assert provider.attached == []


def test_a_hand_edited_active_fixture_adapter_is_refused(tmp_path: Path) -> None:
    from suzka.learning.adapter_registry import AdapterStatus
    from test_adapter_lineage import imported

    lab, result = imported(tmp_path)  # a fixture adapter, edited into the active state by hand
    lab.registry._replace(result.adapter_id, status=AdapterStatus.ACTIVE, approved_by="human:me", evaluation_sha256="a" * 64, eval_result_path="x")  # noqa: SLF001
    entry = lab.registry.lookup(result.adapter_id)
    assert entry is not None
    provider = FakeProvider()
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "refused:EVIDENCE_NOT_TRAINED" and provider.attached == []


def test_two_active_adapters_are_refused(tmp_path: Path) -> None:
    from suzka.learning.adapter_registry import AdapterStatus

    lab, entry, _ = active(tmp_path)
    lab.registry.register_candidate(adapter_id="adapter-second", adapter_path=tmp_path / "s", dataset_path=tmp_path / "d.jsonl", dataset_hash="h")
    lab.registry._replace("adapter-second", status=AdapterStatus.ACTIVE)  # noqa: SLF001
    provider = FakeProvider()
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "refused:MULTIPLE_ACTIVE" and provider.attached == []


def test_a_failing_attach_leaves_the_base_model_and_a_provider_without_adapters_is_unsupported(tmp_path: Path) -> None:
    lab, entry, _ = active(tmp_path)
    provider = FakeProvider(fail=True)
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "refused:ATTACH_FAILED" and provider.adapter_state == "refused:ATTACH_FAILED"
    assert attach_active_adapter(object(), settings_for(lab, entry), lab.registry) == "unsupported"


def test_the_source_changing_after_verification_cannot_reach_the_model(tmp_path: Path) -> None:
    lab, entry, _ = active(tmp_path)
    original = (Path(entry.path) / "adapter_model.safetensors").read_bytes()

    class Tampering(FakeProvider):
        def attach_verified_adapter(self, adapter_dir: str | Path, adapter_id: str) -> None:
            (Path(entry.path) / "adapter_model.safetensors").write_bytes(b"swapped after the check")  # the source changes now
            assert (Path(adapter_dir) / "adapter_model.safetensors").read_bytes() == original  # the model still sees the verified bytes
            super().attach_verified_adapter(adapter_dir, adapter_id)

    provider = Tampering()
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry).startswith("loaded:")


def test_an_unexpected_error_in_verification_is_a_refusal_never_a_startup_failure(tmp_path: Path) -> None:
    from suzka.learning import adapter_serving

    lab, entry, _ = active(tmp_path)
    provider = FakeProvider()
    original = adapter_serving.verify_for_promotion

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("a garbled header")

    adapter_serving.verify_for_promotion = broken
    try:
        assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "refused:TypeError"
    finally:
        adapter_serving.verify_for_promotion = original
    assert provider.attached == []


def test_a_file_that_changes_or_grows_during_the_copy_is_refused(tmp_path: Path) -> None:
    from suzka.learning.adapter_lineage import read_lineage
    from suzka.learning.adapter_serving import ServingRefusal, _copy_verified

    lab, entry, _ = active(tmp_path)
    lineage = read_lineage(Path(entry.path))
    weights = Path(entry.path) / "adapter_model.safetensors"
    original = weights.read_bytes()
    for changed in (original[:-1] + bytes([original[-1] ^ 1]), original + b"more"):
        weights.write_bytes(changed)
        target = tmp_path / f"copy-{len(changed)}"
        target.mkdir()
        try:
            _copy_verified(Path(entry.path), lineage, target)
        except ServingRefusal as refusal:
            assert refusal.code == "ADAPTER_FILES_CHANGED"
        else:
            raise AssertionError("a changed file was copied")
    weights.write_bytes(original)


def test_a_record_that_is_not_the_pinned_one_or_an_approver_that_is_not_a_named_human_is_refused(tmp_path: Path) -> None:
    lab, entry, _ = active(tmp_path / "a")
    lab.registry._replace(entry.adapter_id, evaluation_sha256="0" * 64)  # noqa: SLF001 - the pin and the record disagree
    provider = FakeProvider()
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "refused:EVIDENCE_CHANGED"
    lab, entry, _ = active(tmp_path / "b")
    lab.registry._replace(entry.adapter_id, approved_by="the-model")  # noqa: SLF001
    assert attach_active_adapter(provider, settings_for(lab, entry), lab.registry) == "refused:EVIDENCE_MISSING"
    assert provider.attached == []


def test_a_failed_adapter_load_leaves_the_base_layers_in_place(tmp_path: Path) -> None:
    import torch
    from peft import LoraConfig

    from suzka.models.transformers_provider import TransformersProvider

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.q_proj(x)

    lab, entry, _ = active(tmp_path)
    broken = tmp_path / "broken"
    broken.mkdir()
    LoraConfig(r=2, target_modules=["q_proj"]).save_pretrained(str(broken))
    (broken / "adapter_model.safetensors").write_bytes(b"not a safetensors file")
    tiny = Tiny()
    provider = TransformersProvider(settings_for(lab, entry), model=tiny, processor=object())
    try:
        provider.attach_verified_adapter(broken, "adapter-x")
    except Exception:  # noqa: BLE001 - the load fails; what matters is what is left
        pass
    else:
        raise AssertionError("a broken adapter loaded")
    assert type(tiny.q_proj) is torch.nn.Linear and provider.model is tiny and provider.adapter_state == "none"
