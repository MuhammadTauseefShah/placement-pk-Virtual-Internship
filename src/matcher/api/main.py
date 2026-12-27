"""
FastAPI microservice — Week 3, Task 3.

Endpoints:
    GET  /healthz       -> {"status": "ok", "model_version": "hybrid-v1.0"}
    POST /api/v1/match  -> explainable hybrid match score

Startup:
    The taxonomy normalizer and HybridMatcher are loaded once inside the
    FastAPI lifespan context manager and stored on ``app.state``. Requests
    reuse the loaded objects instead of re-creating or re-fitting them.
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request

from src.matcher.api.schemas import HealthResponse, MatchRequest, MatchResponse
from src.matcher.ranking.hybrid_matcher import HybridMatcher
from src.matcher.safety.guardrails import prepare_safe_input
from src.matcher.taxonomy.normalizer import extract_skills, load_taxonomy

MODEL_VERSION = "hybrid-v1.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the normalizer and hybrid matcher once at application startup."""
    # Validate/load the taxonomy and warm the cached normalizer patterns once.
    load_taxonomy()
    extract_skills("python")

    matcher = HybridMatcher()
    app.state.matcher = matcher
    app.state.normalizer = extract_skills
    app.state.model_version = MODEL_VERSION
    yield


def _ensure_runtime(app: FastAPI) -> tuple[HybridMatcher, Any]:
    """Return startup-loaded resources; initialize once if lifespan was skipped."""
    matcher = getattr(app.state, "matcher", None)
    normalizer = getattr(app.state, "normalizer", None)
    if matcher is None or normalizer is None:
        load_taxonomy()
        extract_skills("python")
        matcher = HybridMatcher()
        normalizer = extract_skills
        app.state.matcher = matcher
        app.state.normalizer = normalizer
        app.state.model_version = MODEL_VERSION
    return matcher, normalizer


def _experience_band(job_title: str, matcher: HybridMatcher) -> tuple[float, float]:
    """Infer a simple experience band from the job title."""
    title = job_title.lower()
    if any(word in title for word in ("intern", "internship", "trainee")):
        return 0.0, 1.0
    if any(word in title for word in ("junior", "entry", "graduate", "associate")):
        return 0.0, 2.0
    if any(word in title for word in ("senior", "lead", "principal", "staff", "architect")):
        return 5.0, 10.0
    if any(word in title for word in ("mid", "intermediate")):
        return 2.0, 5.0
    experience_cfg = matcher.config["experience"]
    return float(experience_cfg["default_min_years"]), float(experience_cfg["default_max_years"])


def _build_job_description(payload: MatchRequest) -> str:
    return " ".join(
        part
        for part in (
            payload.job_title,
            "Required skills:",
            ", ".join(payload.required_skills),
            "Preferred skills:",
            ", ".join(payload.preferred_skills),
        )
        if part
    )


app = FastAPI(
    title="Placement.pk Explainable Resume Matcher API",
    version="1.0.0",
    description="Hybrid skill + TF-IDF matching microservice for Week 3 Task 3.",
    lifespan=lifespan,
)


@app.get("/healthz", response_model=HealthResponse, tags=["health"])
async def healthz(request: Request) -> HealthResponse:
    """Health check endpoint."""
    _ensure_runtime(request.app)
    return HealthResponse(
        status="ok",
        model_version=getattr(request.app.state, "model_version", MODEL_VERSION),
    )


@app.post("/api/v1/match", response_model=MatchResponse, tags=["matching"])
async def match(payload: MatchRequest, request: Request) -> MatchResponse:
    """Compute an explainable hybrid match score for one candidate/job pair."""
    matcher, normalizer = _ensure_runtime(request.app)

    started = time.perf_counter()

    safe_resume = prepare_safe_input(payload.candidate_resume).sanitized_text
    normalized = normalizer(safe_resume)
    candidate_skills = (
        normalized.get("canonical_skills", [])
        if isinstance(normalized, dict)
        else []
    )

    min_years, max_years = _experience_band(payload.job_title, matcher)
    candidate = {
        "skills": candidate_skills,
        "resume_text": safe_resume,
        "years_exp": payload.candidate_years_exp,
    }
    job = {
        "required_skills": payload.required_skills,
        "preferred_skills": payload.preferred_skills,
        "description": _build_job_description(payload),
        "min_years": min_years,
        "max_years": max_years,
    }

    result = matcher.score(candidate, job)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    request_id = f"req_{uuid.uuid4().hex[:6]}"

    return MatchResponse(
        score=round(float(result["final_score"]), 1),
        matched_required=sorted(result["matched_required"]),
        missing_required=sorted(result["missing_required"]),
        model_version=getattr(request.app.state, "model_version", MODEL_VERSION),
        latency_ms=latency_ms,
        request_id=request_id,
    )


__all__ = ["app", "lifespan", "MODEL_VERSION"]
