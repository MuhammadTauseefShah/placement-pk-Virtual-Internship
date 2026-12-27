"""Pydantic v2 request/response schemas for the matcher API — Week 3, Task 3."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_SKILLS = 100
MAX_RESUME_CHARS = 50_000
MAX_RESUME_BYTES = 50 * 1024  # 50KB
MIN_RESUME_TOKENS_FOR_DIVERSITY_CHECK = 100
MIN_RESUME_UNIQUE_TOKEN_RATIO = 0.05


class MatchRequest(BaseModel):
    """Strictly validated request for POST /api/v1/match."""

    candidate_resume: str = Field(
        ...,
        max_length=MAX_RESUME_CHARS,
        description="Candidate resume text (max 50KB).",
    )
    candidate_years_exp: float = Field(
        ...,
        ge=0,
        le=60,
        description="Years of experience (0 to 60).",
    )
    job_title: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Target job title.",
    )
    required_skills: list[str] = Field(
        ...,
        max_length=MAX_SKILLS,
        description="Must-have skills (max 100 total skills across both lists).",
    )
    preferred_skills: list[str] = Field(
        ...,
        max_length=MAX_SKILLS,
        description="Nice-to-have skills (max 100 total skills across both lists).",
    )

    @field_validator("candidate_resume")
    @classmethod
    def validate_resume_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("candidate_resume must not be blank")

        tokens = re.findall(r"[^\W_]+", value.casefold())
        if not tokens:
            raise ValueError("candidate_resume must contain alphanumeric text")
        if len(tokens) >= MIN_RESUME_TOKENS_FOR_DIVERSITY_CHECK:
            unique_ratio = len(set(tokens)) / len(tokens)
            if unique_ratio < MIN_RESUME_UNIQUE_TOKEN_RATIO:
                raise ValueError("candidate_resume is excessively repetitive")
        return value

    @field_validator("candidate_resume")
    @classmethod
    def validate_resume_size_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_RESUME_BYTES:
            raise ValueError("candidate_resume must not exceed 50KB")
        return value

    @model_validator(mode="after")
    def validate_total_skill_count(self) -> "MatchRequest":
        total = len(self.required_skills) + len(self.preferred_skills)
        if total > MAX_SKILLS:
            raise ValueError(f"total skills must not exceed {MAX_SKILLS}")
        return self


class MatchResponse(BaseModel):
    """Response contract for POST /api/v1/match."""

    score: float = Field(..., ge=0.0, le=100.0)
    matched_required: list[str]
    missing_required: list[str]
    model_version: str
    latency_ms: float = Field(..., ge=0.0)
    request_id: str


class HealthResponse(BaseModel):
    """Response contract for GET /healthz."""

    status: str
    model_version: str
