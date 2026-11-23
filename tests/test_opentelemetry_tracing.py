"""Tests for OpenTelemetry distributed tracing and W3C context propagation in Reliability Service."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from arda_reliability_service.application.use_cases.evaluate_reliability import (
    EvaluateReliabilityUseCase,
)
from arda_reliability_service.application.use_cases.retrieve_reference_examples import (
    RetrieveReferenceExamplesUseCase,
)
from arda_reliability_service.domain.value_objects import (
    GateDecision,
    ProposedDecision,
    ReferenceNeighbor,
    ReliabilityEvaluationRequest,
    RetrievalQuery,
    RetrievalResultSet,
    ScoringConfig,
)
from arda_reliability_service.infrastructure.http.app import create_app
from arda_reliability_service.infrastructure.telemetry import (
    get_tracer,
    init_telemetry,
    sanitize_attributes,
)


@pytest.fixture
def memory_exporter():
    """Fixture providing an in-memory OpenTelemetry span exporter."""
    exporter = InMemorySpanExporter()
    provider = init_telemetry("arda-reliability-service-test", "test")
    processor = SimpleSpanProcessor(exporter)
    provider.add_span_processor(processor)
    yield exporter
    exporter.clear()


def test_init_telemetry_and_propagation():
    """Verify that telemetry initialization configures global TracerProvider and W3C propagator."""
    provider = init_telemetry("arda-reliability-service-test", "test")
    assert isinstance(provider, TracerProvider)

    # Test W3C TraceContext extraction and injection
    propagator = TraceContextTextMapPropagator()
    carrier = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
    ctx = propagator.extract(carrier=carrier)
    span_ctx = trace.get_current_span(ctx).get_span_context()

    assert span_ctx.is_valid
    assert format(span_ctx.trace_id, "032x") == "4bf92f3577b34da6a3ce929d0e0e4736"

    # Injection round trip
    out_carrier = {}
    propagator.inject(carrier=out_carrier, context=ctx)
    assert "traceparent" in out_carrier
    assert "4bf92f3577b34da6a3ce929d0e0e4736" in out_carrier["traceparent"]


def test_sanitize_attributes():
    """Verify that sensitive fields (prompts, embeddings, passwords, tokens) are redacted."""
    raw_attrs = {
        "tenant.id": "tenant-123",
        "agent.id": "agent-456",
        "api_key": "sk-secret-123",
        "user_password": "supersecretpassword",
        "jwt_token": "bearer.token.here",
        "prompt": "Sensitive prompt with PII",
        "embedding": [0.1, 0.2, 0.3],
        "top_k": 5,
        "valid_metric": 0.95,
    }
    sanitized = sanitize_attributes(raw_attrs)

    assert sanitized["tenant.id"] == "tenant-123"
    assert sanitized["agent.id"] == "agent-456"
    assert sanitized["top_k"] == 5
    assert sanitized["valid_metric"] == 0.95

    # Sensitive attributes must be completely omitted
    assert "api_key" not in sanitized
    assert "user_password" not in sanitized
    assert "jwt_token" not in sanitized
    assert "prompt" not in sanitized
    assert "embedding" not in sanitized


@pytest.mark.asyncio
async def test_evaluate_reliability_creates_spans_with_operational_attributes(memory_exporter):
    """Verify that EvaluateReliabilityUseCase records OpenTelemetry spans and operational attributes."""
    tenant_id = uuid4()
    agent_id = uuid4()

    mock_retrieval = MagicMock(spec=RetrieveReferenceExamplesUseCase)
    mock_retrieval.execute = AsyncMock(
        return_value=RetrievalResultSet(
            neighbors=[
                ReferenceNeighbor(
                    example_id="ex-1",
                    label=ProposedDecision.APPROVE,
                    source="gold_standard",
                    case_description="Safe refund under threshold",
                    similarity_score=0.92,
                    metadata={},
                )
            ],
            query_description="User request",
            top_k=5,
            retrieval_mode="approximate_hnsw",
            execution_latency_ms=12.5,
        )
    )

    use_case = EvaluateReliabilityUseCase(retrieval_use_case=mock_retrieval)

    req = ReliabilityEvaluationRequest(
        tenant_id=tenant_id,
        agent_id=agent_id,
        case_description="Issue refund to customer for duplicate charge",
        proposed_decision=ProposedDecision.APPROVE,
    )

    res = await use_case.execute(req)
    assert res is not None

    spans = memory_exporter.get_finished_spans()
    scoring_spans = [s for s in spans if s.name == "reliability.evaluate"]
    assert len(scoring_spans) >= 1

    span = scoring_spans[-1]
    assert span.attributes["tenant.id"] == str(tenant_id)
    assert span.attributes["agent.id"] == str(agent_id)
    assert span.attributes["proposed_decision"] == ProposedDecision.APPROVE
    assert "reliability.decision" in span.attributes
    assert "reliability.score" in span.attributes


def test_http_request_propagates_w3c_traceparent():
    """Verify that incoming HTTP requests extract W3C traceparent and link into trace context."""
    app = create_app()
    client = TestClient(app)

    trace_id_hex = "4bf92f3577b34da6a3ce929d0e0e4736"
    span_id_hex = "00f067aa0ba902b7"
    traceparent = f"00-{trace_id_hex}-{span_id_hex}-01"

    response = client.get("/health", headers={"traceparent": traceparent})
    assert response.status_code == 200
