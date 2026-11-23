"""Tests for benchmark data generation, configuration, recall calculations, and execution."""

from __future__ import annotations

import math
from uuid import UUID

import numpy as np
import pytest

from arda_reliability_service.benchmark.config import BenchmarkConfig, HnswConfig
from arda_reliability_service.benchmark.generator import SyntheticDatasetGenerator
from arda_reliability_service.benchmark.metrics import (
    calculate_recall_at_k,
    compute_latency_stats,
    compute_qps,
)
from arda_reliability_service.infrastructure.database.connection import DatabaseManager


class TestSyntheticDataGeneration:
    """Unit tests for synthetic dataset generator consistency and properties."""

    def test_embedding_dimensions_and_unit_normalization(self) -> None:
        """Verify embeddings match the target dimension and have L2 norm == 1.0."""
        gen = SyntheticDatasetGenerator(dimension=384, seed=42)
        embeddings = gen.generate_embeddings_batch(100)

        assert embeddings.shape == (100, 384)
        assert embeddings.dtype == np.float32

        # Check L2 norms are within float precision of 1.0
        norms = np.linalg.norm(embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_reproducibility_with_seed(self) -> None:
        """Verify identical seed produces identical embeddings."""
        gen1 = SyntheticDatasetGenerator(dimension=128, seed=123)
        gen2 = SyntheticDatasetGenerator(dimension=128, seed=123)

        e1 = gen1.generate_embeddings_batch(50)
        e2 = gen2.generate_embeddings_batch(50)

        np.testing.assert_array_equal(e1, e2)

    def test_cluster_semantic_cohesion(self) -> None:
        """Verify that embeddings within the same cluster have higher cosine similarity than across clusters."""
        gen = SyntheticDatasetGenerator(dimension=64, num_clusters=4, cluster_dispersion=0.1, seed=42)

        # Generate 20 items from cluster 0 and 20 from cluster 1
        c0 = gen.generate_embeddings_batch(20, cluster_assignment=[0] * 20)
        c1 = gen.generate_embeddings_batch(20, cluster_assignment=[1] * 20)

        intra_sim = np.dot(c0, c0.T)
        # Average off-diagonal similarity in cluster 0
        np.fill_diagonal(intra_sim, np.nan)
        mean_intra = np.nanmean(intra_sim)

        # Inter-cluster similarity between cluster 0 and cluster 1
        inter_sim = np.dot(c0, c1.T)
        mean_inter = np.mean(inter_sim)

        assert mean_intra > mean_inter, (
            f"Intra-cluster similarity ({mean_intra:.3f}) should exceed inter-cluster similarity ({mean_inter:.3f})"
        )

    def test_records_streaming_batching(self) -> None:
        """Verify stream generation yields correct batch counts and complete record schema."""
        gen = SyntheticDatasetGenerator(dimension=16, seed=99)
        tenant_id = UUID("00000000-0000-0000-0000-000000000001")
        agent_id = UUID("00000000-0000-0000-0000-000000000002")

        batches = list(gen.generate_records_stream(count=250, tenant_id=tenant_id, agent_id=agent_id, batch_size=100))

        assert len(batches) == 3
        assert len(batches[0]) == 100
        assert len(batches[1]) == 100
        assert len(batches[2]) == 50

        first_record = batches[0][0]
        assert first_record["example_id"] == "bench-ref-00000001"
        assert first_record["tenant_id"] == tenant_id
        assert first_record["agent_id"] == agent_id
        assert first_record["status"] == "active"
        assert len(first_record["embedding"]) == 16
        assert "category" in first_record["metadata"]


class TestRecallAndMetricCalculation:
    """Unit tests for Recall@K and latency statistics."""

    def test_perfect_recall(self) -> None:
        """Identical result sets should yield 100% recall."""
        ann = ["id1", "id2", "id3", "id4", "id5"]
        exact = ["id1", "id2", "id3", "id4", "id5"]
        assert calculate_recall_at_k(ann, exact, k=5) == 1.0
        assert calculate_recall_at_k(ann, exact, k=3) == 1.0

    def test_zero_recall(self) -> None:
        """Completely disjoint result sets should yield 0% recall."""
        ann = ["idA", "idB", "idC"]
        exact = ["idX", "idY", "idZ"]
        assert calculate_recall_at_k(ann, exact, k=3) == 0.0

    def test_partial_recall_and_order_insensitivity_within_k(self) -> None:
        """Recall@K is set-based: permutation within top-K does not penalize recall."""
        ann = ["id2", "id1", "id3", "id9", "id8"]
        exact = ["id1", "id2", "id3", "id4", "id5"]
        # Intersection of top 3 is {id1, id2, id3} -> 3/3 = 1.0
        assert calculate_recall_at_k(ann, exact, k=3) == 1.0
        # Intersection of top 5 is {id1, id2, id3} -> 3/5 = 0.6
        assert calculate_recall_at_k(ann, exact, k=5) == 0.6

    def test_invalid_k_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="positive integer"):
            calculate_recall_at_k(["id1"], ["id1"], k=0)

    def test_latency_stats_computation(self) -> None:
        lats = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        stats = compute_latency_stats(lats)

        assert stats["mean"] == 55.0
        assert stats["p50"] == 55.0
        assert stats["min"] == 10.0
        assert stats["max"] == 100.0
        assert stats["p95"] == 95.5
        assert stats["p99"] == 99.1

    def test_compute_qps(self) -> None:
        assert compute_qps(100, 2.0) == 50.0
        assert compute_qps(0, 1.0) == 0.0
        assert compute_qps(50, 0.0) == 0.0


class TestBenchmarkConfiguration:
    """Unit tests for configuration validation."""

    def test_hnsw_config_validation(self) -> None:
        cfg = HnswConfig(m=16, ef_construction=64, ef_search=32)
        assert cfg.m == 16
        assert cfg.ef_construction == 64
        assert cfg.ef_search == 32
        assert "m=16_efc=64_efs=32" in cfg.name

        with pytest.raises(ValueError, match="Invalid m"):
            HnswConfig(m=0)

        with pytest.raises(ValueError, match="Invalid ef_construction"):
            HnswConfig(ef_construction=-1)

        with pytest.raises(ValueError, match="Invalid ef_search"):
            HnswConfig(ef_search=0)

    def test_benchmark_config_validation(self) -> None:
        cfg = BenchmarkConfig(dataset_size=1000)
        cfg.validate()

        with pytest.raises(ValueError, match="dataset_size"):
            BenchmarkConfig(dataset_size=0).validate()

        with pytest.raises(ValueError, match="dimension"):
            BenchmarkConfig(dimension=-1).validate()


@pytest.mark.benchmark
@pytest.mark.asyncio
async def test_micro_benchmark_runner_integration() -> None:
    """Integration smoke test: executes exact vs ANN on a micro dataset in the live database."""
    from arda_reliability_service.benchmark.runner import PgvectorBenchmarkRunner
    from arda_reliability_service.config import get_settings

    settings = get_settings()
    dm = DatabaseManager(settings)

    # Use micro scale 200 rows for fast test verification
    cfg = BenchmarkConfig(
        dataset_size=200,
        dimension=384,
        k_values=[1, 3, 5],
        query_count=5,
        batch_size=100,
        tenant_id=UUID("00000000-0000-0000-0000-0000000000ee"),
        agent_id=UUID("00000000-0000-0000-0000-0000000000ff"),
    )
    runner = PgvectorBenchmarkRunner(config=cfg, db_manager=dm)

    # Ingest micro dataset
    ingest_res = await runner.ingest_dataset()
    assert ingest_res["total_inserted"] == 200

    # Test query execution
    queries = runner.generator.generate_query_embeddings(5)
    ann_res = await runner.benchmark_ann_scale(queries, ef_search=64)

    assert ann_res["scale"] == 200
    assert "recall_at_1" in ann_res["recalls"]
    assert "recall_at_5" in ann_res["recalls"]
    assert ann_res["recalls"]["recall_at_5"] >= 80.0  # Micro scale should easily achieve high recall
    assert ann_res["ann_retrieval"]["latencies_ms"]["mean"] > 0.0

    await dm.dispose()
