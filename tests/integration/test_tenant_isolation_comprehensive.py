"""Comprehensive multi-tenant isolation and security boundary tests for Reliability Service.

Verifies:
1. Database Query Isolation (pgvector exact and approximate retrieval).
2. Cross-tenant case_id independence (same case_id in distinct tenants).
3. Target deletion isolation (delete_all_for_agent does not affect foreign tenants).
4. Service boundary isolation: gRPC ReliabilityGateHandler.
5. Service boundary isolation: FastAPI HTTP REST evaluate endpoint.
6. Human feedback ingestion pipeline multi-tenant isolation.
"""

from __future__ import annotations

import math
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import grpc
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from arda_reliability_service.application.ports.embedding_provider import (
    EmbeddingProviderPort,
)
from arda_reliability_service.application.use_cases.evaluate_reliability import (
    EvaluateReliabilityUseCase,
)
from arda_reliability_service.application.use_cases.ingest_human_feedback import (
    HumanFeedbackIngestionOutcome,
    IngestHumanFeedbackUseCase,
)
from arda_reliability_service.domain.entities import ReferenceExample
from arda_reliability_service.domain.value_objects import (
    EvaluationReasonCode,
    GateDecision,
    ReferenceNeighbor,
    ReliabilityEvaluationRequest,
    ReliabilityEvaluationResult,
    ScoringConfig,
)
from arda_reliability_service.infrastructure.database.connection import DatabaseManager
from arda_reliability_service.infrastructure.database.pg_feedback_repository import (
    PgHumanFeedbackRepository,
)
from arda_reliability_service.infrastructure.database.pgvector_repository import (
    PgVectorReferenceExampleRepository,
)
from arda_reliability_service.infrastructure.grpc.generated import reliability_pb2
from arda_reliability_service.infrastructure.grpc.handler import ReliabilityGateHandler
from arda_reliability_service.infrastructure.http.app import create_app


def _make_unit_vector(dim: int, non_zero_idx: int, val: float = 1.0) -> list[float]:
    """Helper to generate a unit vector with a non-zero index."""
    vec = [0.0] * dim
    vec[non_zero_idx] = val
    return vec


def _make_normalized_vector(dim: int, values_dict: dict[int, float]) -> list[float]:
    """Helper to generate a normalized dense vector from specific coordinate values."""
    vec = [0.0] * dim
    for idx, v in values_dict.items():
        vec[idx] = v
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


class MockEmbeddingProvider(EmbeddingProviderPort):
    """Deterministic mock embedding provider."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return "mock-embedder-384"

    def generate_embedding(self, text: str, is_query: bool = False) -> list[float]:
        h = abs(hash(text)) % self._dim
        return _make_unit_vector(self._dim, h)

    def generate_embeddings_batch(
        self, texts: list[str], is_query: bool = False
    ) -> list[list[float]]:
        return [self.generate_embedding(t, is_query) for t in texts]


class FakeServicerContext:
    """Mock gRPC servicer context capturing status code and details."""

    def __init__(self) -> None:
        self.aborted = False
        self.code: grpc.StatusCode | None = None
        self.details: str | None = None

    async def abort(self, code: grpc.StatusCode, details: str) -> None:
        self.aborted = True
        self.code = code
        self.details = details
        raise grpc.RpcError(f"RPC Aborted [{code.name}]: {details}")


@pytest_asyncio.fixture
async def db_manager() -> AsyncGenerator[DatabaseManager]:
    """Yields a database manager and disposes connections on teardown."""
    manager = DatabaseManager()
    yield manager
    await manager.dispose()


# ---------------------------------------------------------------------------
# 1. Database Query Isolation (pgvector)
# ---------------------------------------------------------------------------


class TestDatabaseTenantIsolation:
    """Tests multi-tenant isolation at the database query boundary."""

    @pytest.mark.asyncio
    async def test_pgvector_exact_and_approximate_retrieval_isolation(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        """Tenant B must never retrieve Tenant A's reference precedents."""
        tenant_a = uuid4()
        tenant_b = uuid4()
        agent_id = uuid4()

        async with db_manager.session() as session:
            repo = PgVectorReferenceExampleRepository(session)

            # Store high-value confidential financial precedent for Tenant A
            ex_a = ReferenceExample(
                example_id="confidential-precedent-a",
                tenant_id=tenant_a,
                agent_id=agent_id,
                case_description="Confidential high-value wire transfer approval precedent",
                label="APPROVE",
                source="human_expert",
                embedding=_make_unit_vector(384, 5),
            )
            await repo.save(ex_a)

            # 1. Tenant A retrieves own precedent: should succeed with high similarity
            res_a = await repo.retrieve_exact(
                query_embedding=_make_unit_vector(384, 5),
                tenant_id=tenant_a,
                agent_id=agent_id,
                top_k=5,
            )
            assert len(res_a) == 1
            assert res_a[0].example_id == "confidential-precedent-a"
            assert res_a[0].similarity_score > 0.99

            # 2. Cross-Tenant Query: Tenant B queries with identical embedding and agent_id
            res_b_exact = await repo.retrieve_exact(
                query_embedding=_make_unit_vector(384, 5),
                tenant_id=tenant_b,
                agent_id=agent_id,
                top_k=5,
            )
            assert len(res_b_exact) == 0, (
                "Tenant B exact query must return 0 records from Tenant A"
            )

            # 3. Cross-Tenant Query: Tenant B approximate HNSW query
            res_b_hnsw = await repo.retrieve_approximate(
                query_embedding=_make_unit_vector(384, 5),
                tenant_id=tenant_b,
                agent_id=agent_id,
                top_k=5,
                ef_search=40,
            )
            assert len(res_b_hnsw) == 0, (
                "Tenant B approximate HNSW query must return 0 records from Tenant A"
            )

            # 4. Cross-Tenant get_by_example_id
            got_b = await repo.get_by_example_id(
                tenant_b, agent_id, "confidential-precedent-a"
            )
            assert got_b is None, "Tenant B must not retrieve Tenant A's example by ID"

            # Cleanup
            await repo.delete_all_for_agent(tenant_id=tenant_a, agent_id=agent_id)

    @pytest.mark.asyncio
    async def test_cross_tenant_shared_case_id_collision_independence(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        """Two tenants can store reference examples with the exact same case_id independently."""
        tenant_a = uuid4()
        tenant_b = uuid4()
        agent_id = uuid4()
        shared_case_id = "shared-dispute-001"

        async with db_manager.session() as session:
            repo = PgVectorReferenceExampleRepository(session)

            # Tenant A approves the transaction
            ex_a = ReferenceExample(
                example_id=shared_case_id,
                tenant_id=tenant_a,
                agent_id=agent_id,
                case_description="Disputed transaction tenant A",
                label="APPROVE",
                embedding=_make_unit_vector(384, 10),
            )
            await repo.save(ex_a)

            # Tenant B rejects the transaction under same case_id
            ex_b = ReferenceExample(
                example_id=shared_case_id,
                tenant_id=tenant_b,
                agent_id=agent_id,
                case_description="Disputed transaction tenant B",
                label="REJECT",
                embedding=_make_unit_vector(384, 11),
            )
            await repo.save(ex_b)

            # Verify Tenant A gets APPROVE
            fetched_a = await repo.get_by_example_id(tenant_a, agent_id, shared_case_id)
            assert fetched_a is not None
            assert fetched_a.label == "APPROVE"
            assert fetched_a.tenant_id == tenant_a

            # Verify Tenant B gets REJECT
            fetched_b = await repo.get_by_example_id(tenant_b, agent_id, shared_case_id)
            assert fetched_b is not None
            assert fetched_b.label == "REJECT"
            assert fetched_b.tenant_id == tenant_b

            # Cleanup
            await repo.delete_all_for_agent(tenant_id=tenant_a, agent_id=agent_id)
            await repo.delete_all_for_agent(tenant_id=tenant_b, agent_id=agent_id)

    @pytest.mark.asyncio
    async def test_tenant_delete_isolation(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        """Deleting all records for Tenant B must not affect Tenant A's records."""
        tenant_a = uuid4()
        tenant_b = uuid4()
        agent_id = uuid4()

        async with db_manager.session() as session:
            repo = PgVectorReferenceExampleRepository(session)

            # Store examples in Tenant A and Tenant B
            await repo.save(
                ReferenceExample(
                    example_id="preserve-a",
                    tenant_id=tenant_a,
                    agent_id=agent_id,
                    case_description="Must be preserved",
                    label="APPROVE",
                    embedding=_make_unit_vector(384, 20),
                )
            )
            await repo.save(
                ReferenceExample(
                    example_id="delete-b",
                    tenant_id=tenant_b,
                    agent_id=agent_id,
                    case_description="Target for deletion",
                    label="REJECT",
                    embedding=_make_unit_vector(384, 21),
                )
            )

            # Delete Tenant B
            deleted_b = await repo.delete_all_for_agent(
                tenant_id=tenant_b, agent_id=agent_id
            )
            assert deleted_b == 1

            # Assert Tenant A remains completely intact
            preserved = await repo.get_by_example_id(tenant_a, agent_id, "preserve-a")
            assert preserved is not None
            assert preserved.example_id == "preserve-a"

            # Cleanup
            await repo.delete_all_for_agent(tenant_id=tenant_a, agent_id=agent_id)


# ---------------------------------------------------------------------------
# 2. Service Boundary Isolation: gRPC ReliabilityGateHandler
# ---------------------------------------------------------------------------


class TestGRPCServiceBoundaryIsolation:
    """Verifies tenant isolation at the gRPC transport and service boundary."""

    @pytest.mark.asyncio
    async def test_grpc_gate_enforces_tenant_scoped_use_case_delegation(self) -> None:
        """The gRPC handler passes tenant_id strictly into the use case and respects tenant isolation."""
        tenant_a = uuid4()
        tenant_b = uuid4()
        agent_id = uuid4()

        mock_use_case = AsyncMock(spec=EvaluateReliabilityUseCase)

        # Tenant A returns PASS with corroborating evidence
        result_tenant_a = ReliabilityEvaluationResult(
            decision=GateDecision.PASS,
            proposed_decision="APPROVE",
            raw_score=0.92,
            agreement=1.0,
            density_factor=0.95,
            coverage_factor=0.98,
            evidence_count=5,
            matching_evidence_count=5,
            conflicting_evidence_count=0,
            evaluation_reason="Corroborated by 5 precedents",
            reason_code=EvaluationReasonCode.RELIABILITY_THRESHOLD_MET.value,
            threshold_used=0.85,
            retrieved_evidence=[
                ReferenceNeighbor(
                    example_id="precedent-a-1",
                    label="APPROVE",
                    source="synthetic",
                    case_description="Precedent A 1",
                    similarity_score=0.97,
                ),
            ],
        )

        # Tenant B returns ESCALATE (insufficient evidence / cold-start)
        result_tenant_b = ReliabilityEvaluationResult(
            decision=GateDecision.ESCALATE,
            proposed_decision="APPROVE",
            raw_score=0.0,
            agreement=0.0,
            density_factor=0.0,
            coverage_factor=0.0,
            evidence_count=0,
            matching_evidence_count=0,
            conflicting_evidence_count=0,
            evaluation_reason="Insufficient reference precedents in tenant domain",
            reason_code=EvaluationReasonCode.COLD_START_INSUFFICIENT_EVIDENCE.value,
            threshold_used=0.85,
            retrieved_evidence=[],
        )

        async def fake_evaluate(*args, **kwargs) -> ReliabilityEvaluationResult:
            req: ReliabilityEvaluationRequest = kwargs.get("request") or args[0]
            if req.tenant_id == tenant_a:
                return result_tenant_a
            elif req.tenant_id == tenant_b:
                return result_tenant_b
            raise ValueError(f"Unknown tenant: {req.tenant_id}")

        mock_use_case.execute = AsyncMock(side_effect=fake_evaluate)

        handler = ReliabilityGateHandler(
            evaluate_use_case=mock_use_case,
            config=ScoringConfig(min_reliability_threshold=0.85),
        )

        # 1. Tenant A invokes Gate
        ctx_a = FakeServicerContext()
        req_a = reliability_pb2.GateRequest(
            tenant_id=str(tenant_a),
            agent_id=str(agent_id),
            case_description="Approve corporate loan application",
            proposed_decision="APPROVE",
        )
        resp_a = await handler.Gate(req_a, ctx_a)  # type: ignore[arg-type]
        assert resp_a.outcome == reliability_pb2.GateOutcome.GATE_OUTCOME_PASS
        assert resp_a.confidence == 0.92
        assert (
            resp_a.reason_code == EvaluationReasonCode.RELIABILITY_THRESHOLD_MET.value
        )

        # 2. Tenant B invokes Gate with identical case_description
        ctx_b = FakeServicerContext()
        req_b = reliability_pb2.GateRequest(
            tenant_id=str(tenant_b),
            agent_id=str(agent_id),
            case_description="Approve corporate loan application",
            proposed_decision="APPROVE",
        )
        resp_b = await handler.Gate(req_b, ctx_b)  # type: ignore[arg-type]
        assert (
            resp_b.outcome == reliability_pb2.GateOutcome.GATE_OUTCOME_REVIEW_REQUIRED
        )
        assert resp_b.confidence == 0.0
        assert (
            resp_b.reason_code
            == EvaluationReasonCode.COLD_START_INSUFFICIENT_EVIDENCE.value
        )

    @pytest.mark.asyncio
    async def test_grpc_gate_invalid_or_missing_tenant_id_aborts_with_invalid_argument(
        self,
    ) -> None:
        """The gRPC handler rejects requests with missing or invalid tenant_id."""
        mock_use_case = AsyncMock(spec=EvaluateReliabilityUseCase)
        handler = ReliabilityGateHandler(
            evaluate_use_case=mock_use_case,
            config=ScoringConfig(),
        )

        # Missing tenant_id
        ctx = FakeServicerContext()
        req = reliability_pb2.GateRequest(
            tenant_id="",
            agent_id=str(uuid4()),
            case_description="Loan check",
            proposed_decision="APPROVE",
        )
        with pytest.raises(grpc.RpcError) as exc_info:
            await handler.Gate(req, ctx)  # type: ignore[arg-type]
        assert ctx.code == grpc.StatusCode.INVALID_ARGUMENT
        assert "tenant_id" in str(exc_info.value)

        # Malformed non-UUID tenant_id
        ctx2 = FakeServicerContext()
        req2 = reliability_pb2.GateRequest(
            tenant_id="invalid-non-uuid-string",
            agent_id=str(uuid4()),
            case_description="Loan check",
            proposed_decision="APPROVE",
        )
        with pytest.raises(grpc.RpcError) as exc_info2:
            await handler.Gate(req2, ctx2)  # type: ignore[arg-type]
        assert ctx2.code == grpc.StatusCode.INVALID_ARGUMENT
        assert "valid UUID" in str(exc_info2.value)


# ---------------------------------------------------------------------------
# 3. Service Boundary Isolation: HTTP REST API
# ---------------------------------------------------------------------------


class TestHTTPServiceBoundaryIsolation:
    """Verifies tenant isolation at the HTTP REST API boundary."""

    def test_http_evaluate_endpoint_tenant_isolation(self) -> None:
        """HTTP evaluate endpoint strictly evaluates within the caller's tenant context."""
        tenant_a = uuid4()
        tenant_b = uuid4()
        agent_id = uuid4()

        mock_use_case = AsyncMock(spec=EvaluateReliabilityUseCase)

        def mock_eval_fn(*args, **kwargs) -> ReliabilityEvaluationResult:
            req: ReliabilityEvaluationRequest = kwargs.get("request") or args[0]
            if req.tenant_id == tenant_a:
                return ReliabilityEvaluationResult(
                    decision=GateDecision.PASS,
                    proposed_decision="APPROVE",
                    raw_score=0.91,
                    agreement=1.0,
                    density_factor=0.92,
                    coverage_factor=0.95,
                    evidence_count=3,
                    matching_evidence_count=3,
                    conflicting_evidence_count=0,
                    evaluation_reason="Tenant A precedents corroborate proposed decision",
                    reason_code=EvaluationReasonCode.RELIABILITY_THRESHOLD_MET.value,
                    threshold_used=0.75,
                    retrieved_evidence=[
                        ReferenceNeighbor(
                            example_id="tenant-a-evidence-1",
                            label="APPROVE",
                            source="synthetic",
                            case_description="Precedent A",
                            similarity_score=0.96,
                        ),
                    ],
                )
            else:
                return ReliabilityEvaluationResult(
                    decision=GateDecision.ESCALATE,
                    proposed_decision="APPROVE",
                    raw_score=0.0,
                    agreement=0.0,
                    density_factor=0.0,
                    coverage_factor=0.0,
                    evidence_count=0,
                    matching_evidence_count=0,
                    conflicting_evidence_count=0,
                    evaluation_reason="No precedents found for Tenant B",
                    reason_code=EvaluationReasonCode.COLD_START_INSUFFICIENT_EVIDENCE.value,
                    threshold_used=0.75,
                    retrieved_evidence=[],
                )

        mock_use_case.execute = AsyncMock(side_effect=mock_eval_fn)

        app = create_app(mock_use_case)
        client = TestClient(app)

        # 1. Tenant A evaluation
        resp_a = client.post(
            "/api/v1/reliability/evaluate",
            json={
                "tenant_id": str(tenant_a),
                "agent_id": str(agent_id),
                "case_description": "Approve mortgage refinance application",
                "proposed_decision": "APPROVE",
            },
        )
        assert resp_a.status_code == 200
        body_a = resp_a.json()
        assert body_a["decision"] == "PASS"
        assert body_a["evidence_count"] == 3
        assert body_a["retrieved_evidence"][0]["example_id"] == "tenant-a-evidence-1"

        # 2. Tenant B evaluation with same input
        resp_b = client.post(
            "/api/v1/reliability/evaluate",
            json={
                "tenant_id": str(tenant_b),
                "agent_id": str(agent_id),
                "case_description": "Approve mortgage refinance application",
                "proposed_decision": "APPROVE",
            },
        )
        assert resp_b.status_code == 200
        body_b = resp_b.json()
        assert body_b["decision"] == "ESCALATE"
        assert body_b["evidence_count"] == 0
        assert len(body_b["retrieved_evidence"]) == 0


# ---------------------------------------------------------------------------
# 4. Human Feedback Ingestion Multi-Tenant Isolation
# ---------------------------------------------------------------------------


class TestFeedbackIngestionTenantIsolation:
    """Verifies that human resolution feedback ingestion maintains strict tenant boundaries."""

    @pytest.mark.asyncio
    async def test_feedback_ingestion_tenant_isolation(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        """Feedback ingested for Tenant A is not visible or queryable by Tenant B."""
        tenant_a = uuid4()
        tenant_b = uuid4()
        agent_id = uuid4()
        case_id = "fb-case-isolation-100"

        embedder = MockEmbeddingProvider()

        async with db_manager.session() as session:
            repo = PgHumanFeedbackRepository(session)
            use_case = IngestHumanFeedbackUseCase(repo, embedder)

            # Ingest feedback for Tenant A
            now_iso = datetime.now(UTC).isoformat()
            evt_a = {
                "event_id": str(uuid4()),
                "event_type": "arda.reliability.human_resolution",
                "event_version": "v1",
                "tenant_id": str(tenant_a),
                "agent_id": str(agent_id),
                "case_id": case_id,
                "original_case_description": "Dispute on recurring subscription billing",
                "proposed_decision": "APPROVE",
                "human_decision": "APPROVE",
                "resolution_reason": "Refund approved per customer agreement terms",
                "reviewer_id": "rev-a-1",
                "resolved_at": now_iso,
            }
            res_a = await use_case.execute(evt_a)
            assert res_a.outcome == HumanFeedbackIngestionOutcome.PROCESSED
            await session.commit()

            # Retrieve via Tenant A: succeeds
            ref_a = await repo.get_reference_example(tenant_a, agent_id, case_id)
            assert ref_a is not None
            assert ref_a.label == "APPROVE"
            assert ref_a.tenant_id == tenant_a

            # Retrieve via Tenant B: returns None
            ref_b = await repo.get_reference_example(tenant_b, agent_id, case_id)
            assert ref_b is None, "Tenant B must not see Tenant A's ingested reference"

            # Cleanup
            await repo.delete_all_for_agent(tenant_a, agent_id)
            await session.commit()
