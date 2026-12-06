"""Adapter lifecycle routes."""

import json
import re
from collections.abc import Callable
from typing import NoReturn

from fastapi import APIRouter, Depends, HTTPException

from suzka.api.dependencies import (
    get_adapter_registry,
    get_agent_runtime,
    get_api_settings,
)
from suzka.api.runtime_execution import execute
from suzka.api.schemas.adapter import (
    AdapterActionRequest,
    AdapterEvaluateRequest,
    AdapterEvaluationListResponse,
    AdapterEvaluationSummary,
    AdapterEvaluateResponse,
    AdapterListResponse,
    AdapterResponse,
)
from suzka.config import Settings
from suzka.learning import (
    AdapterEntry,
    AdapterRegistry,
)
from suzka.learning.adapter_promotion import AdapterPromotion
from suzka.runtime import AgentEventSource, AgentEventType, AgentRuntime


router = APIRouter(
    prefix="/api/adapters", tags=["adapters"]
)

# R22c (#532, D9): moving an adapter forward is the Human's, on verified evidence; a request cannot supply a score or a verdict.
# Evaluating (it runs the model on the GPU) is the CLI's alone (``python -m suzka.learning.adapter_cli evaluate``); accepting a
# record, approving, activating, rolling back and rejecting are also possible from the Adapter page (#538).
_REVISION = re.compile(r"[0-9a-f]{40}")
_RECORD_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\.eval-[0-9a-f]{16}\.json")
# The adapter page is the Human's own (#538): there is no login, the same as the rest of this API.  Whoever approves here is
# recorded as ``human:webui``; the evidence is re-verified in full by ``AdapterPromotion``, whatever the page sends.
APPROVER = "human:webui"

HUMAN_CLI_ONLY = (
    "this step is performed by the Human with the adapter CLI on the host, not through the API"
)


def _human_cli_only() -> NoReturn:
    raise ValueError(HUMAN_CLI_ONLY)


@router.get("", response_model=AdapterListResponse)
def list_adapters(
    registry: AdapterRegistry = Depends(get_adapter_registry),
) -> AdapterListResponse:
    return AdapterListResponse(
        adapters=[adapter_response(entry) for entry in registry.list()]
    )


@router.post("/{adapter_id}/evaluate", response_model=AdapterEvaluateResponse)
def evaluate_adapter(
    adapter_id: str,
    request: AdapterEvaluateRequest,
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterEvaluateResponse:
    try:
        execute(
            runtime,
            AgentEventType.ADAPTER_EVALUATE,
            AgentEventSource.API_ADAPTER_EVALUATE,
            _human_cli_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail=HUMAN_CLI_ONLY)  # unreachable: the step above always refuses


@router.post("/{adapter_id}/trial", response_model=AdapterResponse)
def trial_adapter(
    adapter_id: str,
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    return _human_cli_only_response(runtime, AgentEventSource.API_ADAPTER_TRIAL)


@router.get("/{adapter_id}/evaluations", response_model=AdapterEvaluationListResponse)
def list_evaluations(
    adapter_id: str,
    settings: Settings = Depends(get_api_settings),
    registry: AdapterRegistry = Depends(get_adapter_registry),
) -> AdapterEvaluationListResponse:
    """The evaluation records the Human ran for this adapter (read from the result directory; nothing is trusted from them:
    accepting one re-verifies it in full)."""

    if registry.lookup(adapter_id) is None:
        raise HTTPException(status_code=404, detail="no such adapter")
    return AdapterEvaluationListResponse(
        adapter_id=adapter_id, records=_records(settings, adapter_id), serving_revision=settings.model.revision
    )


@router.post("/{adapter_id}/accept-evaluation", response_model=AdapterResponse)
def accept_evaluation(
    adapter_id: str,
    request: AdapterActionRequest | None = None,
    settings: Settings = Depends(get_api_settings),
    registry: AdapterRegistry = Depends(get_adapter_registry),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    request = request or AdapterActionRequest()

    def handler() -> AdapterEntry:
        names = {record.record for record in _records(settings, adapter_id)}
        if request.record is None or request.record not in names:  # only a record found in the result directory, by name
            raise ValueError("record must be one of this adapter's evaluation records")
        path = settings.adapter_registry.eval_result_dir / request.record
        return _promotion(settings, registry, request.revision).accept_evaluation(adapter_id, path)

    return _run(runtime, AgentEventSource.API_ADAPTER_ACCEPT_EVALUATION, handler)


@router.post("/{adapter_id}/approve", response_model=AdapterResponse)
def approve_adapter(
    adapter_id: str,
    request: AdapterActionRequest | None = None,
    settings: Settings = Depends(get_api_settings),
    registry: AdapterRegistry = Depends(get_adapter_registry),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    request = request or AdapterActionRequest()

    def handler() -> AdapterEntry:
        _confirmed(adapter_id, request)
        return _promotion(settings, registry, request.revision).approve(adapter_id, approved_by=APPROVER)

    return _run(runtime, AgentEventSource.API_ADAPTER_APPROVE, handler)


@router.post("/{adapter_id}/activate", response_model=AdapterResponse)
def activate_adapter(
    adapter_id: str,
    request: AdapterActionRequest | None = None,
    settings: Settings = Depends(get_api_settings),
    registry: AdapterRegistry = Depends(get_adapter_registry),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    request = request or AdapterActionRequest()

    def handler() -> AdapterEntry:
        _confirmed(adapter_id, request)
        return _promotion(settings, registry, request.revision).activate(adapter_id)

    return _run(runtime, AgentEventSource.API_ADAPTER_ACTIVATE, handler)


@router.post("/{adapter_id}/rollback", response_model=AdapterResponse)
def rollback_adapter(
    adapter_id: str,
    request: AdapterActionRequest | None = None,
    settings: Settings = Depends(get_api_settings),
    registry: AdapterRegistry = Depends(get_adapter_registry),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    request = request or AdapterActionRequest()

    def handler() -> AdapterEntry:
        _confirmed(adapter_id, request)
        reason = (request.reason or "").strip()
        if not reason:
            raise ValueError("a reason is required to roll an adapter back")
        return AdapterPromotion(registry, serving_model_id=settings.model.primary_id, serving_revision="0" * 40).rollback(
            adapter_id, reason=reason[:200]
        )

    return _run(runtime, AgentEventSource.API_ADAPTER_ROLLBACK, handler)


@router.post("/{adapter_id}/reject", response_model=AdapterResponse)
def reject_adapter(
    adapter_id: str,
    settings: Settings = Depends(get_api_settings),
    registry: AdapterRegistry = Depends(get_adapter_registry),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    return _run(
        runtime,
        AgentEventSource.API_ADAPTER_REJECT,
        lambda: AdapterPromotion(registry, serving_model_id=settings.model.primary_id, serving_revision="0" * 40).reject(adapter_id),
    )


def _run(runtime: AgentRuntime, source: AgentEventSource, handler: Callable[[], AdapterEntry]) -> AdapterResponse:
    """One admitted ADAPTER_UPDATE event; a refusal (a closed code, never a score) is a plain 400."""

    try:
        return adapter_response(execute(runtime, AgentEventType.ADAPTER_UPDATE, source, handler))
    except ValueError as exc:  # PromotionRefusal is a ValueError
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _human_cli_only_response(runtime: AgentRuntime, source: AgentEventSource) -> AdapterResponse:
    try:
        return adapter_response(execute(runtime, AgentEventType.ADAPTER_UPDATE, source, _human_cli_only))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _confirmed(adapter_id: str, request: AdapterActionRequest) -> None:
    """The Human types the adapter id again, as the CLI asks; a call without it changes nothing."""

    if request.confirm != adapter_id:
        raise ValueError("type the adapter id to confirm")


def _promotion(settings: Settings, registry: AdapterRegistry, revision: str | None) -> AdapterPromotion:
    served = settings.model.revision
    revision = revision or served
    if not revision or not _REVISION.fullmatch(revision):
        raise ValueError("the 40-hex revision of the serving base model is required")
    if served and revision != served:  # the server pins the revision it serves: approve against that one, not another
        raise ValueError("the revision differs from the one this server serves")
    return AdapterPromotion(registry, serving_model_id=settings.model.primary_id, serving_revision=revision)


def _records(settings: Settings, adapter_id: str) -> list[AdapterEvaluationSummary]:
    directory = settings.adapter_registry.eval_result_dir
    records = []
    try:
        names = sorted(path.name for path in directory.glob(f"{adapter_id}.eval-*.json") if path.is_file() and not path.is_symlink())
    except OSError:
        return []
    for name in names:
        if not _RECORD_NAME.fullmatch(name):
            continue
        try:
            data = json.loads((directory / name).read_text(encoding="utf-8"))
            records.append(AdapterEvaluationSummary(
                record=name, overall=str(data["overall"]), verdicts={str(k): str(v) for k, v in dict(data["verdicts"]).items()},
                record_sha256=str(data["record_sha256"]), base_model_revision=str(data["base_model_revision"]),
            ))
        except (OSError, ValueError, KeyError, TypeError):
            continue  # a malformed file is simply not listed
    return records


def adapter_response(entry: AdapterEntry) -> AdapterResponse:
    return AdapterResponse(
        adapter_id=entry.adapter_id,
        base_model=entry.base_model,
        path=entry.path,
        status=entry.status.value,
        dataset_path=entry.dataset_path,
        dataset_hash=entry.dataset_hash,
        eval_score=entry.eval_score,
        eval_result_path=entry.eval_result_path,
        created_at=entry.created_at,
        updated_at=entry.updated_at,
        notes=entry.notes,
        provenance_sha256=entry.provenance_sha256,
        evaluation_sha256=entry.evaluation_sha256,
        approved_by=entry.approved_by,
        retired_reason=entry.retired_reason,
    )
