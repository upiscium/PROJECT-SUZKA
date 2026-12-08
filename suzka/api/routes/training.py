"""Training opportunity (#526 stage 1): read-only.  Whether the moment looks right to learn, and why not; starting a job and
choosing what to learn from stay with the Human's CLI."""

from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, Depends, Request

from suzka.api.dependencies import get_api_settings, get_memory_system, open_chat_log
from suzka.api.schemas.training import TrainingOpportunityResponse
from suzka.chat_log import ChatLogUnavailable
from suzka.config import Settings
from suzka.learning.training_cli import DEFAULT_TRAINING_ROOT, admission_gate
from suzka.learning.training_opportunity import (
    MIN_IDLE_MINUTES,
    MIN_NEW_EPISODES,
    assess,
    facts_from_records,
    gpu_memory,
    read_job_facts,
)
from suzka.memory import DualMemorySystem

router = APIRouter(prefix="/api/training", tags=["training"])


@router.get("/opportunity", response_model=TrainingOpportunityResponse)
def training_opportunity(
    request: Request,
    settings: Settings = Depends(get_api_settings),
    memory: DualMemorySystem = Depends(get_memory_system),
) -> TrainingOpportunityResponse:
    last_training, active, known = read_job_facts(Path(DEFAULT_TRAINING_ROOT) / "jobs.sqlite3")
    try:
        last_chat = open_chat_log(request).last_activity()
    except ChatLogUnavailable:
        last_chat = None
    opportunity = assess(
        episodes=facts_from_records(memory._get_unarchived_episodic_records()),  # noqa: SLF001 - what SLEEP itself reads
        last_training_utc=last_training, job_active=active, last_chat_utc=last_chat,
        journal_admits=admission_gate(settings)(), gpu=gpu_memory(), job_state_known=known,
    )
    return TrainingOpportunityResponse(**asdict(opportunity), min_new_episodes=MIN_NEW_EPISODES, min_idle_minutes=MIN_IDLE_MINUTES)
