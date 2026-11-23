"""Comprehensive database integration tests for pgvector reference repository.

Tests:
- Reference-example single and batch insertion.
- Retrieval from pgvector using exact cosine and approximate HNSW index.
- Strict tenant-scoped reference retrieval (cross-tenant isolation).
- Duplicate handling and idempotent upserting.
- Database failure and transaction rollback behavior.
"""

from __future__ import annotations

import math
from collections.abc import AsyncGenerator
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text

from arda_reliability_service.domain.entities import ReferenceExample
from arda_reliability_service.domain.value_objects import RetrievalQuery
from arda_reliability_service.infrastructure.database.connection import DatabaseManager
from arda_reliability_service.infrastructure.database.pgvector_repository import (
    PgVectorReferenceExampleRepository,
)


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


@pytest_asyncio.fixture
async def db_manager() -> AsyncGenerator[DatabaseManager]:
    """Yields a database manager and disposes connections on teardown."""
    manager = DatabaseManager()
    yield manager
    await manager.dispose()


@pytest_asyncio.fixture
async def test_scope(
    db_manager: DatabaseManager,
) -> AsyncGenerator[tuple[PgVectorReferenceExampleRepository, UUID, UUID]]:
    """Provides an isolated (tenant_id, agent_id) scope, cleaning up after each test."""
    tenant_id = uuid4()
    agent_id = uuid4()

    async with db_manager.session() as session:
        repo = PgVectorReferenceExampleRepository(session)
        yield repo, tenant_id, agent_id
        await repo.delete_all_for_agent(tenant_id=tenant_id, agent_id=agent_id)


class TestPgVectorDatabaseIntegration:
    """Integration test suite executing against PostgreSQL and pgvector."""

    @pytest.mark.asyncio
    async def test_single_and_batch_insertion(
        self,
        test_scope: tuple[PgVectorReferenceExampleRepository, UUID, UUID],
    ) -> None:
        repo, tenant_id, agent_id = test_scope

        # 1. Single insertion
        ex1 = ReferenceExample(
            example_id="integ-ref-001",
            tenant_id=tenant_id,
            agent_id=agent_id,
            case_description="Single insert dispute precedent",
            label="APPROVE",
            source="synthetic",
            embedding=_make_unit_vector(384, 0),
        )
        saved = await repo.save(ex1)
        assert saved.example_id == "integ-ref-001"

        fetched = await repo.get_by_example_id(tenant_id, agent_id, "integ-ref-001")
        assert fetched is not None
        assert fetched.label == "APPROVE"
        assert fetched.case_description == "Single insert dispute precedent"

        # 2. Batch insertion
        batch = [
            ReferenceExample(
                example_id="integ-ref-002",
                tenant_id=tenant_id,
                agent_id=agent_id,
                case_description="Batch insert dispute item A",
                label="APPROVE",
                source="synthetic",
                embedding=_make_unit_vector(384, 1),
            ),
            ReferenceExample(
                example_id="integ-ref-003",
                tenant_id=tenant_id,
                agent_id=agent_id,
                case_description="Batch insert dispute item B",
                label="REJECT",
                source="synthetic",
                embedding=_make_unit_vector(384, 2),
            ),
        ]
        ids = await repo.save_batch(batch)
        assert len(ids) == 2

        count = await repo.count(tenant_id, agent_id)
        assert count == 3

    @pytest.mark.asyncio
    async def test_pgvector_retrieval_exact_and_hnsw(
        self,
        test_scope: tuple[PgVectorReferenceExampleRepository, UUID, UUID],
    ) -> None:
        repo, tenant_id, agent_id = test_scope

        # Populate with 3 distinct directional vectors
        ex_target = ReferenceExample(
            example_id="ref-target",
            tenant_id=tenant_id,
            agent_id=agent_id,
            case_description="Target dispute case matching query direction",
            label="APPROVE",
            embedding=_make_normalized_vector(384, {0: 0.9, 1: 0.1}),
        )
        ex_other = ReferenceExample(
            example_id="ref-other",
            tenant_id=tenant_id,
            agent_id=agent_id,
            case_description="Unrelated dispute case",
            label="REJECT",
            embedding=_make_normalized_vector(384, {2: 0.9, 3: 0.1}),
        )
        await repo.save_batch([ex_target, ex_other])

        query = RetrievalQuery(
            tenant_id=tenant_id,
            agent_id=agent_id,
            case_description="Query close to target",
            top_k=2,
        )
        query_vec = _make_normalized_vector(384, {0: 0.95, 1: 0.05})

        # 1. Exact cosine scan
        exact_results = await repo.retrieve_exact(
            query_embedding=query_vec,
            tenant_id=tenant_id,
            agent_id=agent_id,
            top_k=query.top_k,
        )
        assert len(exact_results) == 2
        assert exact_results[0].example_id == "ref-target"
        assert exact_results[0].similarity_score > exact_results[1].similarity_score
        assert exact_results[0].similarity_score > 0.95

        # 2. Approximate HNSW scan
        hnsw_results = await repo.retrieve_approximate(
            query_embedding=query_vec,
            tenant_id=tenant_id,
            agent_id=agent_id,
            top_k=query.top_k,
            ef_search=query.ef_search,
        )
        assert len(hnsw_results) >= 1
        assert hnsw_results[0].example_id == "ref-target"

    @pytest.mark.asyncio
    async def test_tenant_scoped_reference_retrieval(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        tenant_a = uuid4()
        tenant_b = uuid4()
        agent_id = uuid4()

        async with db_manager.session() as session:
            repo = PgVectorReferenceExampleRepository(session)

            # Store precedent under Tenant A
            ex_tenant_a = ReferenceExample(
                example_id="tenant-a-ex-1",
                tenant_id=tenant_a,
                agent_id=agent_id,
                case_description="Confidential dispute data for Tenant A",
                label="APPROVE",
                embedding=_make_unit_vector(384, 0),
            )
            await repo.save(ex_tenant_a)

            # Query using Tenant B credentials
            query_tenant_b = RetrievalQuery(
                tenant_id=tenant_b,
                agent_id=agent_id,
                case_description="Query attempt by Tenant B",
                top_k=5,
            )
            results_b = await repo.retrieve_exact(
                query_embedding=_make_unit_vector(384, 0),
                tenant_id=tenant_b,
                agent_id=agent_id,
                top_k=query_tenant_b.top_k,
            )

            # Strict isolation: Tenant B must see 0 results from Tenant A
            assert len(results_b) == 0

            # Cleanup
            await repo.delete_all_for_agent(tenant_id=tenant_a, agent_id=agent_id)

    @pytest.mark.asyncio
    async def test_duplicate_handling_and_upsert(
        self,
        test_scope: tuple[PgVectorReferenceExampleRepository, UUID, UUID],
    ) -> None:
        repo, tenant_id, agent_id = test_scope

        # Initial insert
        ex_initial = ReferenceExample(
            example_id="dup-ref-001",
            tenant_id=tenant_id,
            agent_id=agent_id,
            case_description="Initial description version 1",
            label="APPROVE",
            embedding=_make_unit_vector(384, 0),
        )
        await repo.save(ex_initial)
        assert await repo.count(tenant_id, agent_id) == 1

        # Re-insert same example_id with updated label and description
        ex_updated = ReferenceExample(
            example_id="dup-ref-001",
            tenant_id=tenant_id,
            agent_id=agent_id,
            case_description="Updated description version 2 after audit",
            label="REJECT",
            embedding=_make_unit_vector(384, 1),
        )
        await repo.save_batch([ex_updated], on_conflict_do_update=True)

        # Count must remain 1 (no duplicates created)
        assert await repo.count(tenant_id, agent_id) == 1

        # Fetched record must have the updated fields
        fetched = await repo.get_by_example_id(tenant_id, agent_id, "dup-ref-001")
        assert fetched is not None
        assert fetched.label == "REJECT"
        assert fetched.case_description == "Updated description version 2 after audit"

    @pytest.mark.asyncio
    async def test_database_failure_behavior_and_rollback(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        tenant_id = uuid4()
        agent_id = uuid4()

        # Test transaction rollback on failure
        with pytest.raises(Exception):  # noqa: B017
            async with db_manager.session() as session:
                repo = PgVectorReferenceExampleRepository(session)
                valid_ex = ReferenceExample(
                    example_id="rollback-ref-001",
                    tenant_id=tenant_id,
                    agent_id=agent_id,
                    case_description="Valid record before crash",
                    label="APPROVE",
                    embedding=_make_unit_vector(384, 0),
                )
                await repo.save(valid_ex)

                # Execute an invalid raw query causing a transaction error
                await session.execute(text("SELECT * FROM non_existent_table_xyz;"))

        # Verify that rollback prevented valid_ex from being committed
        async with db_manager.session() as session:
            repo = PgVectorReferenceExampleRepository(session)
            count = await repo.count(tenant_id, agent_id)
            assert count == 0
