"""Adapter lifecycle routes."""

from typing import NoReturn

from fastapi import APIRouter, Depends, HTTPException

from suzka.api.dependencies import (
    get_adapter_registry,
    get_agent_runtime,
)
from suzka.api.runtime_execution import execute
from suzka.api.schemas.adapter import (
    AdapterEvaluateRequest,
    AdapterEvaluateResponse,
    AdapterListResponse,
    AdapterResponse,
)
from suzka.learning import (
    AdapterEntry,
    AdapterRegistry,
    AdapterStatus,
)
from suzka.runtime import AgentEventSource, AgentEventType, AgentRuntime


router = APIRouter(
    prefix="/api/adapters", tags=["adapters"]
)

# R22c (#532, D9): evaluating, approving and activating an adapter are the Human's, run with the CLI on the host
# (``python -m suzka.learning.adapter_cli``) on verified evidence.  A request cannot supply a score or a verdict.
HUMAN_CLI_ONLY = (
    "this step is performed by the Human with the adapter CLI on the host, not through the API"
)


def _human_cli_only() -> NoReturn:
    raise ValueError(HUMAN_CLI_ONLY)


def _reject_candidate(registry: AdapterRegistry, adapter_id: str) -> AdapterEntry:
    """A request may only turn down a plain candidate; an adapter that passed evaluation or was approved is the Human's."""

    entry = registry.lookup(adapter_id)
    if entry is not None and entry.status is not AdapterStatus.CANDIDATE:
        raise ValueError(HUMAN_CLI_ONLY)
    return registry.reject(adapter_id)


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
    registry: AdapterRegistry = Depends(get_adapter_registry),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    return _transition(runtime, registry, adapter_id, AdapterStatus.TRIAL_ACTIVE)


@router.post("/{adapter_id}/approve", response_model=AdapterResponse)
def approve_adapter(
    adapter_id: str,
    registry: AdapterRegistry = Depends(get_adapter_registry),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    try:
        return adapter_response(
            execute(
                runtime,
                AgentEventType.ADAPTER_UPDATE,
                AgentEventSource.API_ADAPTER_APPROVE,
                _human_cli_only,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{adapter_id}/activate", response_model=AdapterResponse)
def activate_adapter(
    adapter_id: str,
    registry: AdapterRegistry = Depends(get_adapter_registry),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    try:
        return adapter_response(
            execute(
                runtime,
                AgentEventType.ADAPTER_UPDATE,
                AgentEventSource.API_ADAPTER_ACTIVATE,
                _human_cli_only,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{adapter_id}/reject", response_model=AdapterResponse)
def reject_adapter(
    adapter_id: str,
    registry: AdapterRegistry = Depends(get_adapter_registry),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AdapterResponse:
    return _transition(runtime, registry, adapter_id, AdapterStatus.REJECTED)


def _transition(
    runtime: AgentRuntime,
    registry: AdapterRegistry,
    adapter_id: str,
    status: AdapterStatus,
) -> AdapterResponse:
    source = (
        AgentEventSource.API_ADAPTER_TRIAL
        if status is AdapterStatus.TRIAL_ACTIVE
        else AgentEventSource.API_ADAPTER_REJECT
    )
    try:
        return adapter_response(
            execute(
                runtime,
                AgentEventType.ADAPTER_UPDATE,
                source,
                (lambda: _reject_candidate(registry, adapter_id)) if status is AdapterStatus.REJECTED else _human_cli_only,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
