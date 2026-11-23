"""Unit and API tests for the Reliability Service FastAPI HTTP interface.

Tests valid scoring requests, schema validation, missing fields, invalid payloads,
internal dependency errors, and HTTP status codes using FastAPI TestClient.
"""

from __future__ import annotations

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from arda_reliability_service.application.use_cases.evaluate_reliability import (
    EvaluateReliabilityUseCase,
)
from arda_reliability_service.domain.exceptions import (
    ReliabilityEvaluationError,
)
from arda_reliability_service.domain.value_objects import (
    EvaluationReasonCode,
    GateDecision,
    ReferenceNeighbor,
    ReliabilityEvaluationResult,
)
from arda_reliability_service.infrastructure.http.app import create_app
from arda_reliability_service.infrastructure.http.schemas import (
    EvaluateReliabilityHttpResponse,
    HealthResponse,
)


@pytest.fixture
def mock_use_case() -> AsyncMock:
    """Fixture providing a mock EvaluateReliabilityUseCase."""
    return AsyncMock(spec=EvaluateReliabilityUseCase)


@pytest.fixture
def sample_result() -> ReliabilityEvaluationResult:
    """Fixture providing a realistic positive ReliabilityEvaluationResult."""
    return ReliabilityEvaluationResult(
        decision=GateDecision.PASS,
        proposed_decision="APPROVE",
        raw_score=0.88,
        agreement=1.0,
        density_factor=0.90,
        coverage_factor=0.98,
        evidence_count=3,
        matching_evidence_count=3,
        conflicting_evidence_count=0,
        evaluation_reason="All precedent evidence strongly corroborates proposed APPROVE decision.",
        reason_code=EvaluationReasonCode.RELIABILITY_THRESHOLD_MET.value,
        threshold_used=0.65,
        retrieved_evidence=[
            ReferenceNeighbor(
                example_id="ref-001",
                label="APPROVE",
                source="synthetic",
                case_description="Customer dispute for undamaged item returned",
                similarity_score=0.96,
                metadata={"category": "refund"},
            ),
            ReferenceNeighbor(
                example_id="ref-002",
                label="APPROVE",
                source="synthetic",
                case_description="Merchant dispute for verified return receipt",
                similarity_score=0.92,
                metadata={"category": "refund"},
            ),
        ],
        metadata={"retrieval_mode": "approximate_hnsw", "top_k": 5},
        calibrated_confidence=0.94,
        is_calibrated=True,
        calibration_version="v1.0.0",
    )


@pytest.fixture
def client(mock_use_case: AsyncMock) -> TestClient:
    """TestClient configured with the mock use case."""
    app = create_app(evaluate_use_case=mock_use_case)
    return TestClient(app)


class TestHttpHealthEndpoint:
    """Tests for GET /health."""

    def test_health_check_returns_200(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data
        # Validate schema
        HealthResponse.model_validate(data)


class TestHttpEvaluateEndpointValidRequests:
    """Tests for valid evaluation requests."""

    def test_valid_approve_request_pass(
        self,
        client: TestClient,
        mock_use_case: AsyncMock,
        sample_result: ReliabilityEvaluationResult,
    ) -> None:
        mock_use_case.execute.return_value = sample_result

        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute case regarding refund return status.",
            "proposed_decision": "APPROVE",
            "retrieval_mode": "approximate",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_200_OK

        body = response.json()
        validated = EvaluateReliabilityHttpResponse.model_validate(body)
        assert validated.decision == "PASS"
        assert validated.proposed_decision == "APPROVE"
        assert validated.raw_score == 0.88
        assert validated.is_calibrated is True
        assert validated.calibrated_confidence == 0.94
        assert len(validated.retrieved_evidence) == 2
        assert validated.retrieved_evidence[0].example_id == "ref-001"

    def test_valid_reject_request_escalate(
        self,
        client: TestClient,
        mock_use_case: AsyncMock,
    ) -> None:
        escalate_result = ReliabilityEvaluationResult(
            decision=GateDecision.ESCALATE,
            proposed_decision="REJECT",
            raw_score=0.35,
            agreement=0.50,
            density_factor=0.70,
            coverage_factor=1.0,
            evidence_count=4,
            matching_evidence_count=2,
            conflicting_evidence_count=2,
            evaluation_reason="Conflicting historical precedent warrants human escalation.",
            reason_code=EvaluationReasonCode.CONFLICTING_EVIDENCE.value,
            threshold_used=0.65,
            retrieved_evidence=[],
            metadata={},
            calibrated_confidence=None,
            is_calibrated=False,
        )
        mock_use_case.execute.return_value = escalate_result

        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "Dispute case with contradictory merchant evidence.",
            "proposed_decision": "REJECT",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["decision"] == "ESCALATE"
        assert data["reason_code"] == EvaluationReasonCode.CONFLICTING_EVIDENCE.value


class TestHttpEvaluateEndpointPayloadValidation:
    """Tests for payload validation errors, missing fields, and bad input (400 and 422)."""

    def test_missing_tenant_id_returns_422(self, client: TestClient) -> None:
        payload = {
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute text",
            "proposed_decision": "APPROVE",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        assert response.json()["error"] == "validation_error"

    def test_missing_agent_id_returns_422(self, client: TestClient) -> None:
        payload = {
            "tenant_id": str(uuid4()),
            "case_description": "Valid dispute text",
            "proposed_decision": "APPROVE",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_missing_case_description_returns_422(self, client: TestClient) -> None:
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "proposed_decision": "APPROVE",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_missing_proposed_decision_returns_422(self, client: TestClient) -> None:
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute text",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_invalid_uuid_returns_422(self, client: TestClient) -> None:
        payload = {
            "tenant_id": "not-a-valid-uuid",
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute text",
            "proposed_decision": "APPROVE",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_extra_forbidden_fields_returns_422(self, client: TestClient) -> None:
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute text",
            "proposed_decision": "APPROVE",
            "malicious_extra_field": "injected",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_invalid_proposed_decision_returns_400(self, client: TestClient) -> None:
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute text",
            "proposed_decision": "MAYBE",  # Not in {'APPROVE', 'REJECT'}
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_400_BAD_REQUEST
        body = response.json()
        assert "Invalid proposed_decision 'MAYBE'" in body["detail"]

    def test_empty_case_description_returns_422(self, client: TestClient) -> None:
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "",
            "proposed_decision": "APPROVE",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_whitespace_case_description_returns_400(self, client: TestClient) -> None:
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "    ",
            "proposed_decision": "APPROVE",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_out_of_bounds_custom_threshold_returns_422(
        self, client: TestClient
    ) -> None:
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute text",
            "proposed_decision": "APPROVE",
            "min_reliability_threshold": 1.5,  # Must be <= 1.0
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


class TestHttpEvaluateEndpointInternalFailures:
    """Tests for internal dependency failures and error handling (500 and 503)."""

    def test_use_case_not_initialized_returns_503(self) -> None:
        # App created with None use case
        app = create_app(evaluate_use_case=None)
        uninit_client = TestClient(app)
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute text",
            "proposed_decision": "APPROVE",
        }
        response = uninit_client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

    def test_database_or_retrieval_failure_returns_500(
        self,
        client: TestClient,
        mock_use_case: AsyncMock,
    ) -> None:
        mock_use_case.execute.side_effect = ReliabilityEvaluationError(
            "Evaluation failed for agent: connection to PostgreSQL lost"
        )
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute text",
            "proposed_decision": "APPROVE",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert response.json()["error"] == "evaluation_error"
        assert "connection to PostgreSQL lost" in response.json()["message"]

    def test_unexpected_runtime_exception_returns_500(
        self,
        client: TestClient,
        mock_use_case: AsyncMock,
    ) -> None:
        mock_use_case.execute.side_effect = RuntimeError(
            "Fatal crash in inference subsystem"
        )
        payload = {
            "tenant_id": str(uuid4()),
            "agent_id": str(uuid4()),
            "case_description": "Valid dispute text",
            "proposed_decision": "APPROVE",
        }
        response = client.post("/api/v1/reliability/evaluate", json=payload)
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert "Evaluation failed" in response.json()["detail"]
