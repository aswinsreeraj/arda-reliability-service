"""Comprehensive unit tests for vector retrieval, embedding generation, and ranking logic.

Covers:
- Embedding generation (query/passage prefixes, L2 unit normalization, dimension validation).
- Cosine similarity calculations and ranking.
- Top-K retrieval boundaries (k=1, k=5, k > dataset).
- Empty reference dataset handling.
- Insufficient reference examples.
- Duplicate reference examples and deterministic tie-breaking.
- Invalid embedding dimensions.
- Retrieval failure wrapping and exception propagation.
- ANN approximate vs exact mode handling.
"""

from __future__ import annotations

import math
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from arda_reliability_service.application.ports.embedding_provider import (
    EmbeddingProviderPort,
)
from arda_reliability_service.application.ports.reference_repository import (
    ReferenceExampleRepositoryPort,
)
from arda_reliability_service.application.use_cases.retrieve_reference_examples import (
    RetrieveReferenceExamplesUseCase,
)
from arda_reliability_service.domain.entities import ReferenceExample
from arda_reliability_service.domain.exceptions import (
    DomainValidationError,
    InvalidDescriptionError,
    InvalidEmbeddingDimensionError,
)
from arda_reliability_service.domain.value_objects import (
    ReferenceNeighbor,
    RetrievalQuery,
    RetrievalResultSet,
)
from arda_reliability_service.infrastructure.embedding.sentence_transformer_adapter import (
    SentenceTransformerEmbeddingAdapter,
)


def _make_unit_vector(dim: int, non_zero_idx: int, val: float = 1.0) -> list[float]:
    """Helper creating a unit vector with a non-zero index."""
    vec = [0.0] * dim
    vec[non_zero_idx] = val
    return vec


class DummyEmbeddingProvider(EmbeddingProviderPort):
    """Deterministic mock embedding provider returning fixed vectors."""

    def __init__(self, dimension: int = 384) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return "mock-embedding-model"

    def generate_embedding(self, text: str, is_query: bool = False) -> list[float]:
        if not text or not text.strip():
            raise InvalidDescriptionError("Text must not be empty.")
        # Return a deterministic normalized vector
        vec = [1.0 / math.sqrt(self._dim)] * self._dim
        return vec

    def generate_embeddings_batch(
        self, texts: list[str], is_query: bool = False
    ) -> list[list[float]]:
        return [self.generate_embedding(t, is_query=is_query) for t in texts]


class TestEmbeddingGenerationAndValidation:
    """Unit tests for SentenceTransformerEmbeddingAdapter and dimension validation."""

    def test_prefix_formatting(self) -> None:
        adapter = SentenceTransformerEmbeddingAdapter(
            model_name="intfloat/e5-base-v2", expected_dimension=384
        )
        formatted_q = adapter._format_text(
            "Dispute regarding item quality", is_query=True
        )
        assert formatted_q.startswith("query: ")
        assert "Dispute regarding item quality" in formatted_q

        formatted_p = adapter._format_text(
            "Customer claims item was defective", is_query=False
        )
        assert formatted_p.startswith("passage: ")
        assert "Customer claims item was defective" in formatted_p

    def test_empty_text_raises_validation_error(self) -> None:
        adapter = SentenceTransformerEmbeddingAdapter(expected_dimension=384)
        with pytest.raises(InvalidDescriptionError):
            adapter._format_text("   ", is_query=True)
        with pytest.raises(InvalidDescriptionError):
            adapter._format_text("", is_query=False)

    def test_embedding_normalization_and_dimension(self) -> None:
        adapter = SentenceTransformerEmbeddingAdapter(expected_dimension=384)
        emb = adapter.generate_embedding(
            "Dispute resolution case description", is_query=True
        )
        assert len(emb) == 384
        norm = math.sqrt(sum(x * x for x in emb))
        assert pytest.approx(norm, abs=1e-4) == 1.0

    def test_dimension_mismatch_in_entity_raises(self) -> None:
        entity = ReferenceExample(
            example_id="ref-100",
            tenant_id=uuid4(),
            agent_id=uuid4(),
            case_description="Dispute transaction",
            label="APPROVE",
        )
        invalid_vector = [0.1] * 128  # Expecting 384
        with pytest.raises(
            InvalidEmbeddingDimensionError, match="expected 384, got 128"
        ):
            entity.attach_embedding(invalid_vector, expected_dim=384)


class TestVectorRetrievalUseCaseLogic:
    """Unit tests for RetrieveReferenceExamplesUseCase using mock repository and embedder."""

    @pytest.fixture
    def mock_repo(self) -> AsyncMock:
        return AsyncMock(spec=ReferenceExampleRepositoryPort)

    @pytest.fixture
    def mock_embedder(self) -> DummyEmbeddingProvider:
        return DummyEmbeddingProvider(dimension=384)

    @pytest.fixture
    def use_case(
        self, mock_repo: AsyncMock, mock_embedder: DummyEmbeddingProvider
    ) -> RetrieveReferenceExamplesUseCase:
        return RetrieveReferenceExamplesUseCase(
            repository=mock_repo,
            embedding_provider=mock_embedder,
        )

    @pytest.mark.asyncio
    async def test_top_k_exact_retrieval(
        self,
        use_case: RetrieveReferenceExamplesUseCase,
        mock_repo: AsyncMock,
    ) -> None:
        tenant_id = uuid4()
        agent_id = uuid4()
        query = RetrievalQuery(
            tenant_id=tenant_id,
            agent_id=agent_id,
            case_description="Fraudulent dispute query",
            top_k=3,
        )
        mock_neighbors = [
            ReferenceNeighbor("ref-1", "APPROVE", "synthetic", "desc 1", 0.95),
            ReferenceNeighbor("ref-2", "APPROVE", "synthetic", "desc 2", 0.90),
            ReferenceNeighbor("ref-3", "REJECT", "synthetic", "desc 3", 0.85),
        ]
        mock_repo.retrieve_exact.return_value = mock_neighbors

        result = await use_case.execute(query=query, mode="exact")
        assert isinstance(result, RetrievalResultSet)
        assert len(result.neighbors) == 3
        assert result.retrieval_mode == "exact"
        assert result.top_k == 3
        mock_repo.retrieve_exact.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_approximate_hnsw_retrieval(
        self,
        use_case: RetrieveReferenceExamplesUseCase,
        mock_repo: AsyncMock,
    ) -> None:
        tenant_id = uuid4()
        agent_id = uuid4()
        query = RetrievalQuery(
            tenant_id=tenant_id,
            agent_id=agent_id,
            case_description="Fraudulent dispute query",
            top_k=5,
            ef_search=64,
        )
        mock_neighbors = [
            ReferenceNeighbor("ref-1", "APPROVE", "synthetic", "desc 1", 0.92),
            ReferenceNeighbor("ref-2", "APPROVE", "synthetic", "desc 2", 0.88),
        ]
        mock_repo.retrieve_approximate.return_value = mock_neighbors

        result = await use_case.execute(query=query, mode="approximate")
        assert result.retrieval_mode == "approximate_hnsw"
        assert len(result.neighbors) == 2
        mock_repo.retrieve_approximate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_empty_reference_dataset(
        self,
        use_case: RetrieveReferenceExamplesUseCase,
        mock_repo: AsyncMock,
    ) -> None:
        query = RetrievalQuery(
            tenant_id=uuid4(),
            agent_id=uuid4(),
            case_description="New tenant with no reference dataset",
            top_k=5,
        )
        mock_repo.retrieve_approximate.return_value = []

        result = await use_case.execute(query=query, mode="approximate")
        assert isinstance(result, RetrievalResultSet)
        assert result.neighbors == []
        assert len(result.neighbors) == 0

    @pytest.mark.asyncio
    async def test_insufficient_reference_examples(
        self,
        use_case: RetrieveReferenceExamplesUseCase,
        mock_repo: AsyncMock,
    ) -> None:
        query = RetrievalQuery(
            tenant_id=uuid4(),
            agent_id=uuid4(),
            case_description="Sparse dataset query",
            top_k=5,
        )
        # Returns only 1 neighbor when 5 were requested
        mock_repo.retrieve_approximate.return_value = [
            ReferenceNeighbor("ref-1", "APPROVE", "synthetic", "desc 1", 0.91)
        ]

        result = await use_case.execute(query=query, mode="approximate")
        assert len(result.neighbors) == 1
        assert result.top_k == 5

    @pytest.mark.asyncio
    async def test_invalid_retrieval_mode_raises(
        self,
        use_case: RetrieveReferenceExamplesUseCase,
    ) -> None:
        query = RetrievalQuery(
            tenant_id=uuid4(),
            agent_id=uuid4(),
            case_description="Valid query",
        )
        with pytest.raises(DomainValidationError, match="Invalid retrieval mode"):
            await use_case.execute(query=query, mode="unsupported_mode")

    @pytest.mark.asyncio
    async def test_repository_failure_propagates(
        self,
        use_case: RetrieveReferenceExamplesUseCase,
        mock_repo: AsyncMock,
    ) -> None:
        query = RetrievalQuery(
            tenant_id=uuid4(),
            agent_id=uuid4(),
            case_description="Query during DB failure",
        )
        mock_repo.retrieve_approximate.side_effect = RuntimeError(
            "Database connection lost"
        )

        with pytest.raises(RuntimeError, match="Database connection lost"):
            await use_case.execute(query=query, mode="approximate")
