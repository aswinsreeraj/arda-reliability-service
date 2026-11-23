"""HTTP Request and Response schemas for the Reliability Service REST API."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class EvaluateReliabilityHttpRequest(BaseModel):
    """Incoming HTTP request to evaluate reliability of an agent decision."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: UUID = Field(..., description="Multi-tenant UUID identifier")
    agent_id: UUID = Field(..., description="Agent UUID identifier")
    case_description: str = Field(
        ..., min_length=1, description="Case text description to retrieve against"
    )
    proposed_decision: str = Field(
        ..., min_length=1, description="Proposed action ('APPROVE' or 'REJECT')"
    )
    retrieval_mode: str = Field(
        default="approximate", description="Retrieval mode: 'approximate' or 'exact'"
    )
    min_reliability_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional custom minimum reliability threshold override",
    )


class ReferenceNeighborResponse(BaseModel):
    """Retrieved reference evidence item."""

    example_id: str
    label: str
    source: str
    case_description: str
    similarity_score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluateReliabilityHttpResponse(BaseModel):
    """Reliability evaluation result response schema."""

    decision: str = Field(..., description="Gate decision: 'PASS' or 'ESCALATE'")
    proposed_decision: str
    raw_score: float = Field(..., ge=0.0, le=1.0)
    agreement: float = Field(..., ge=0.0, le=1.0)
    density_factor: float = Field(..., ge=0.0, le=1.0)
    coverage_factor: float = Field(..., ge=0.0, le=1.0)
    evidence_count: int = Field(..., ge=0)
    matching_evidence_count: int = Field(..., ge=0)
    conflicting_evidence_count: int = Field(..., ge=0)
    evaluation_reason: str
    reason_code: str
    threshold_used: float
    is_calibrated: bool
    calibrated_confidence: float | None = None
    calibration_version: str | None = None
    retrieved_evidence: list[ReferenceNeighborResponse] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Service health response."""

    status: str = "ok"
    version: str = "0.1.0"
