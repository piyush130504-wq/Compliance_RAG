from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

DocType = Literal["regulation", "policy", "questionnaire"]


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    doc_ids: Optional[list[str]] = Field(None, description="Restrict retrieval to these documents")
    top_k: Optional[int] = Field(None, ge=1, le=20)


class Citation(BaseModel):
    id: str
    doc_id: str
    doc_name: str
    page: int
    section: str
    score: float
    snippet: str


class GuardrailReport(BaseModel):
    passed: bool
    flags: list[str] = []
    grounding_score: Optional[float] = None


class AnswerResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    confidence: float
    citations: list[Citation]
    retrieved: int
    guardrails: GuardrailReport
    latency_ms: float
    disclaimer: str = "Automated draft based solely on the ingested documents; not legal advice. Verify against the cited sources."


class EvalItem(BaseModel):
    id: str
    question: str
    answerable: bool = True
    gold_evidence: list[str] = []      # substrings that must appear in a relevant chunk
    expected_keywords: list[str] = []  # substrings the answer should contain


class EvalRequest(BaseModel):
    items: list[EvalItem]
    k: int = Field(5, ge=1, le=20)
