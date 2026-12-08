"""Training opportunity schema (#526 stage 1): counts and states only, never text."""

from pydantic import BaseModel


class TrainingOpportunityResponse(BaseModel):
    ready: bool
    blockers: list[str]
    unarchived_episodes: int
    new_episodes: int
    usable_new_episodes: int
    short_new_episodes: int
    repeated_new_episodes: int
    stock_opening_new_episodes: int
    last_training_utc: str | None = None
    days_since_training: float | None = None
    training_job_active: bool
    job_state_known: bool
    idle_minutes: float | None = None
    journal_admits: bool
    gpu_free_mib: int | None = None
    gpu_total_mib: int | None = None
    gpu_enough: bool | None = None
    checked_at: str
    min_new_episodes: int
    min_idle_minutes: int
