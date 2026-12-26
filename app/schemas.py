from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.settings import MAX_TEXT_CHARS, MIN_TEXT_CHARS


class PredictRequest(BaseModel):
    """A customer support message to classify."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"text": "I was charged twice for my subscription"}]})

    text: str = Field(..., description="Customer message", max_length=MAX_TEXT_CHARS)

    @field_validator("text")
    @classmethod
    def text_must_be_meaningful(cls, value: str) -> str:
        value = value.strip()
        if len(value) < MIN_TEXT_CHARS:
            raise ValueError(f"text must contain at least {MIN_TEXT_CHARS} non-blank characters")
        if not any(ch.isalpha() for ch in value):
            raise ValueError("text must contain at least one letter")
        return value


class PredictResponse(BaseModel):
    request_id: str
    label: str
    confidence: float
    low_confidence: bool
    probabilities: dict[str, float]
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    app_version: str


class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str
    details: list[dict] | None = None
