"""Pydantic v1 request and response schemas with strict input validation."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, validator


class GuardrailScanRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=15000)
    response: Optional[str] = Field(default="", max_length=15000)
    retrieved_contexts: List[str] = Field(default_factory=list, max_items=20)
    redact_pii: bool = True

    @validator("prompt")
    def prompt_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Prompt must not be empty or whitespace.")
        return v


class GuardrailFinding(BaseModel):
    category: str
    severity: str
    rule: str
    snippet: str


class GuardrailScanResponse(BaseModel):
    blocked: bool
    injection_risk: float
    pii_count: int
    policy_violations: int
    redacted_prompt: str
    redacted_response: str
    findings: List[GuardrailFinding]
    evaluation: Optional[Dict[str, Any]] = None
    latency_ms: float


class EvalCaseInput(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=5000)
    retrieved_contexts: List[str] = Field(..., min_items=1, max_items=15)
    expected_answer: str = Field(..., min_length=1, max_length=5000)
    reference_response: str = Field(..., min_length=1, max_length=5000)
    tags: List[str] = Field(default_factory=list, max_items=10)


class CreateSuiteRequest(BaseModel):
    name: str = Field(..., min_length=3, max_length=120)
    domain: str = Field(..., min_length=2, max_length=60)
    description: str = Field(..., min_length=5, max_length=500)
    cases: List[EvalCaseInput] = Field(..., min_items=1, max_items=50)


class TriggerRunRequest(BaseModel):
    suite_id: str = Field(..., min_length=1, max_length=64)
    run_name: str = Field(..., min_length=2, max_length=120)
    model_name: str = Field(default="gemini-2.0-flash", min_length=2, max_length=80)
    prompt_version: str = Field(default="v2.1-grounded", min_length=1, max_length=40)
    retrieval_strategy: str = Field(default="hybrid_rrf", min_length=2, max_length=40)
    judge_mode: str = Field(default="deterministic", regex="^(deterministic|gemini_llm)$")
    simulation_profile: str = Field(
        default="grounded",
        regex="^(grounded|hallucination_prone|unsafe_unfiltered|custom)$",
    )
    custom_responses: Optional[Dict[str, str]] = None


class CompareRunsRequest(BaseModel):
    baseline_run_id: str = Field(..., min_length=1, max_length=64)
    candidate_run_id: str = Field(..., min_length=1, max_length=64)
    min_faithfulness: float = Field(default=0.75, ge=0.0, le=1.0)
    max_hallucination_rate: float = Field(default=0.20, ge=0.0, le=1.0)
    max_regression_delta: float = Field(default=-0.03, ge=-1.0, le=0.0)


class RetrievalQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    strategy: str = Field(default="hybrid_rrf", regex="^(bm25|tfidf|hybrid_rrf)$")
    top_k: int = Field(default=5, ge=1, le=10)
