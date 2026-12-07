"""Chat API schemas."""

from typing import Literal

from pydantic import BaseModel, Field, StrictStr, field_validator

from suzka.identifiers import validate_identifier


class AttachmentSchema(BaseModel):
    type: str = Field(min_length=1)
    url: str | None = None
    name: str | None = None
    content_type: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    attachments: list[AttachmentSchema] = Field(default_factory=list)
    debug: bool = False
    context_id: StrictStr | None = None
    client_session_id: StrictStr | None = None
    interlocutor_key: StrictStr | None = None
    # The Chat screen's transcript session (display only). Unlike
    # client_session_id it never selects a Context.
    chat_session_id: StrictStr | None = None

    @field_validator("context_id", "client_session_id", "interlocutor_key", "chat_session_id")
    @classmethod
    def validate_selector(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return validate_identifier(value)
        except Exception:
            raise ValueError("selector must be a valid opaque identifier") from None


class EmotionSchema(BaseModel):
    valence: float
    arousal: float
    optimal_loss: float


class ModelSchema(BaseModel):
    model_id: str
    adapter_id: str | None = None


class CommandTicketSchema(BaseModel):
    ticket_id: str
    kind: str
    status: str


class ChatResponse(BaseModel):
    episode_id: str
    response: str
    emotion: EmotionSchema
    model: ModelSchema
    # DRV-3 (#370): the turn's Experience, so the Chat screen can offer
    # "review this" / "commit to review this"; None when none was created.
    experience_id: str | None = None
    # IP-6b (#370 D1 2-1): a command turn's ticket, and the server
    # incarnation, so the screen can tell that earlier turns predate a
    # restart (D2 addendum P2-3). Both None while the driver is inactive.
    command_ticket: CommandTicketSchema | None = None
    incarnation: str | None = None
    # Whether this turn was written to the request's chat_session_id
    # transcript; None when no session was given.
    transcript_saved: bool | None = None


class ChatSessionSchema(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str


class ChatSessionListResponse(BaseModel):
    sessions: list[ChatSessionSchema]


class ChatSessionCreateRequest(BaseModel):
    title: StrictStr = Field(default="", max_length=200)


class ChatSessionRenameRequest(BaseModel):
    title: StrictStr = Field(min_length=1, max_length=200)


class ChatLogTurnSchema(BaseModel):
    role: str
    content: str
    episode_id: str | None = None
    created_at: str


class ChatSessionDetailResponse(BaseModel):
    session: ChatSessionSchema
    turns: list[ChatLogTurnSchema]


class CommandTicketStatusResponse(BaseModel):
    status: str
    reason: str | None = None


class ChatTurnRequest(ChatRequest):
    """An asynchronous chat turn (R23): the same request, plus the client's own ``request_id``.

    The ``request_id`` makes a resend (a lost response, a reconnect, a retry) the SAME turn: it is never run twice.  Pick a
    fresh one (a UUID is fine) per message; reuse it only to resend that message."""

    request_id: StrictStr = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
    debug: Literal[False] = False


class ChatTurnResultSchema(BaseModel):
    """What a COMPLETED turn committed, read from the memory store by its episode id (the turn index keeps no text)."""

    episode_id: str
    response: str
    valence: float
    arousal: float
    experience_id: str | None = None
    # What the Chat screen shows next to a reply (the same as the synchronous response's ``model``): the configured base model
    # and the adapter attached right now (not stored per turn: after a restart it is the current one).
    model_id: str | None = None
    adapter_id: str | None = None


class ChatTurnResponse(BaseModel):
    request_id: str
    # 1 for the first run; a resend after a FAILED run starts the next attempt.
    attempt: int
    # QUEUED | RUNNING | PREPARED | COMPLETED | FAILED | CANCELLED (the last three are final)
    state: str
    reason: str
    cancel_requested: bool
    created_at: str
    updated_at: str
    result: ChatTurnResultSchema | None = None
    # A COMPLETED turn whose reply could not be read back (the episode is unknown or the memory store is unavailable).
    result_unavailable: bool = False
    # IP-6b: a command turn's ticket; only for a turn completed in THIS process (tickets live in the driver's memory).
    command_ticket: CommandTicketSchema | None = None
    incarnation: str | None = None
