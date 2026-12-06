"""Adapter API schemas."""

from pydantic import BaseModel, ConfigDict


class AdapterResponse(BaseModel):
    adapter_id: str
    base_model: str
    path: str
    status: str
    dataset_path: str
    dataset_hash: str
    eval_score: float | None = None
    eval_result_path: str | None = None
    created_at: str
    updated_at: str
    notes: str
    provenance_sha256: str | None = None
    evaluation_sha256: str | None = None
    approved_by: str | None = None
    retired_reason: str | None = None


class AdapterListResponse(BaseModel):
    adapters: list[AdapterResponse]


class AdapterEvaluateRequest(BaseModel):
    deterministic_score: float | None = None


class AdapterEvaluateResponse(BaseModel):
    adapter_id: str
    score: float
    decision: str
    result_path: str
    status: str


class AdapterActionRequest(BaseModel):
    """What the Human supplies from the Adapter page (the decision itself is re-verified on the server, never read from here).

    ``revision``: the 40-hex revision of the serving base model (``model.revision`` when the server has one).
    ``confirm``: the adapter id typed again (approve, activate, rollback), as the CLI asks.
    ``record``: the evaluation record's file name (accept-evaluation).  ``reason``: why (rollback)."""

    model_config = ConfigDict(extra="forbid")

    revision: str | None = None
    confirm: str | None = None
    record: str | None = None
    reason: str | None = None


class AdapterEvaluationSummary(BaseModel):
    record: str
    overall: str
    verdicts: dict[str, str]
    record_sha256: str
    base_model_revision: str


class AdapterEvaluationListResponse(BaseModel):
    adapter_id: str
    records: list[AdapterEvaluationSummary]
    serving_revision: str | None = None
