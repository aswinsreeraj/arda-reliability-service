"""Runner for pgvector HNSW ANN and exact retrieval scalability benchmarking."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert

from arda_reliability_service.benchmark.config import BenchmarkConfig, HnswConfig
from arda_reliability_service.benchmark.generator import SyntheticDatasetGenerator
from arda_reliability_service.benchmark.metrics import (
    calculate_recall_at_k,
    compute_latency_stats,
    compute_qps,
)
from arda_reliability_service.infrastructure.database.connection import DatabaseManager
from arda_reliability_service.infrastructure.database.models import (
    ReferenceExampleModel,
)


class PgvectorBenchmarkRunner:
    """Orchestrates pgvector ANN vs exact benchmarks, tuning, and profiling."""

    def __init__(
        self,
        config: BenchmarkConfig,
        db_manager: DatabaseManager,
    ) -> None:
        self.config = config
        self.db_manager = db_manager
        self.generator = SyntheticDatasetGenerator(
            dimension=config.dimension,
            seed=config.seed,
        )

    async def ingest_dataset(self, drop_index: bool = False) -> dict[str, Any]:
        """Ingest the target benchmark dataset into PostgreSQL reference_examples."""
        t0 = time.perf_counter()
        total_inserted = 0

        async with self.db_manager.session() as s:
            # Drop HNSW index during bulk ingestion only if explicitly requested
            if drop_index:
                await s.execute(text("DROP INDEX IF EXISTS idx_reference_examples_hnsw_cosine;"))

            for batch in self.generator.generate_records_stream(
                count=self.config.dataset_size,
                tenant_id=self.config.tenant_id,
                agent_id=self.config.agent_id,
                batch_size=self.config.batch_size,
            ):
                stmt = insert(ReferenceExampleModel).values(batch)
                stmt = stmt.on_conflict_do_update(
                    index_elements=["tenant_id", "agent_id", "example_id"],
                    set_={
                        "case_description": stmt.excluded.case_description,
                        "label": stmt.excluded.label,
                        "metadata": stmt.excluded.metadata,
                        "embedding": stmt.excluded.embedding,
                        "updated_at": stmt.excluded.updated_at,
                    },
                )
                await s.execute(stmt)
                total_inserted += len(batch)

        duration = time.perf_counter() - t0
        ingest_rate = total_inserted / duration if duration > 0 else 0.0

        return {
            "total_inserted": total_inserted,
            "duration_seconds": round(duration, 2),
            "records_per_second": round(ingest_rate, 1),
        }

    async def get_storage_stats(self) -> dict[str, Any]:
        """Measure database table and index sizes."""
        async with self.db_manager.session() as s:
            tbl_res = await s.execute(
                text("SELECT pg_relation_size('reference_examples');")
            )
            tbl_bytes = tbl_res.scalar_one()

            idx_res = await s.execute(
                text("SELECT pg_relation_size('idx_reference_examples_hnsw_cosine');")
            )
            idx_bytes = idx_res.scalar_one()

            pretty_res = await s.execute(
                text(
                    """
                    SELECT
                        pg_size_pretty(pg_relation_size('reference_examples')) AS table_size,
                        pg_size_pretty(pg_relation_size('idx_reference_examples_hnsw_cosine')) AS index_size,
                        pg_size_pretty(pg_total_relation_size('reference_examples')) AS total_size;
                    """
                )
            )
            row = pretty_res.mappings().one()

            # Cache hit ratio
            cache_res = await s.execute(
                text(
                    """
                    SELECT
                        sum(heap_blks_hit) / nullif(sum(heap_blks_hit) + sum(heap_blks_read), 0) AS cache_hit_ratio
                    FROM pg_statio_user_tables
                    WHERE relname = 'reference_examples';
                    """
                )
            )
            cache_ratio = cache_res.scalar_one() or 1.0

        return {
            "table_bytes": tbl_bytes,
            "index_bytes": idx_bytes,
            "table_size_pretty": row["table_size"],
            "index_size_pretty": row["index_size"],
            "total_size_pretty": row["total_size"],
            "cache_hit_ratio": round(float(cache_ratio), 4),
        }

    async def build_hnsw_index(self, m: int, ef_construction: int) -> dict[str, Any]:
        """Rebuild the HNSW index with given m and ef_construction parameters."""
        async with self.db_manager.session() as s:
            t0 = time.perf_counter()
            await s.execute(text("SET maintenance_work_mem = '64MB';"))
            await s.execute(text("SET max_parallel_maintenance_workers = 0;"))
            await s.execute(text("DROP INDEX IF EXISTS idx_reference_examples_hnsw_cosine;"))
            await s.execute(
                text(
                    f"""
                    CREATE INDEX idx_reference_examples_hnsw_cosine
                    ON reference_examples USING hnsw (embedding vector_cosine_ops)
                    WITH (m = {m}, ef_construction = {ef_construction});
                    """
                )
            )
            build_time = time.perf_counter() - t0

            size_res = await s.execute(
                text("SELECT pg_relation_size('idx_reference_examples_hnsw_cosine');")
            )
            idx_bytes = size_res.scalar_one()

            pretty_res = await s.execute(
                text("SELECT pg_size_pretty(pg_relation_size('idx_reference_examples_hnsw_cosine'));")
            )
            idx_pretty = pretty_res.scalar_one()

        return {
            "m": m,
            "ef_construction": ef_construction,
            "build_time_seconds": round(build_time, 2),
            "index_bytes": idx_bytes,
            "index_size_pretty": idx_pretty,
        }

    async def run_single_query(
        self,
        query_vec: list[float],
        k: int,
        exact: bool = False,
        ef_search: int = 64,
    ) -> tuple[list[str], float]:
        """Execute a single vector retrieval query, returning (example_ids, latency_ms)."""
        vec_str = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"

        async with self.db_manager.session() as s:
            if exact:
                await s.execute(text("SET LOCAL enable_indexscan = off;"))
                await s.execute(text("SET LOCAL enable_bitmapscan = off;"))
            else:
                await s.execute(text("SET LOCAL enable_seqscan = off;"))
                await s.execute(text(f"SET LOCAL hnsw.ef_search = {int(ef_search)};"))
                await s.execute(text("SET LOCAL hnsw.iterative_scan = strict_order;"))

            t0 = time.perf_counter()
            res = await s.execute(
                text(
                    f"""
                    SELECT example_id
                    FROM reference_examples
                    WHERE tenant_id = :tenant_id
                      AND agent_id = :agent_id
                      AND status = 'active'
                    ORDER BY embedding <=> '{vec_str}'::vector ASC
                    LIMIT :top_k;
                    """
                ),
                {
                    "tenant_id": self.config.tenant_id,
                    "agent_id": self.config.agent_id,
                    "top_k": k,
                },
            )
            rows = res.scalars().all()
            latency_ms = (time.perf_counter() - t0) * 1000.0

        return list(rows), latency_ms

    async def compute_exact_ground_truth(
        self,
        queries: list[list[float]],
        max_k: int,
    ) -> tuple[dict[int, list[str]], list[float]]:
        """Compute exact nearest-neighbor search baseline for all queries."""
        ground_truth: dict[int, list[str]] = {}
        exact_latencies: list[float] = []

        async with self.db_manager.session() as s:
            await s.execute(text("SET LOCAL enable_indexscan = off;"))
            await s.execute(text("SET LOCAL enable_bitmapscan = off;"))

            for q_idx, q_vec in enumerate(queries):
                vec_str = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"
                t0 = time.perf_counter()
                res = await s.execute(
                    text(
                        f"""
                        SELECT example_id
                        FROM reference_examples
                        WHERE tenant_id = :tenant_id
                          AND agent_id = :agent_id
                          AND status = 'active'
                        ORDER BY embedding <=> '{vec_str}'::vector ASC
                        LIMIT :top_k;
                        """
                    ),
                    {
                        "tenant_id": self.config.tenant_id,
                        "agent_id": self.config.agent_id,
                        "top_k": max_k,
                    },
                )
                rows = list(res.scalars().all())
                latency_ms = (time.perf_counter() - t0) * 1000.0
                ground_truth[q_idx] = rows
                exact_latencies.append(latency_ms)

        return ground_truth, exact_latencies

    async def benchmark_ann_scale(
        self,
        queries: list[list[float]],
        ef_search: int = 64,
    ) -> dict[str, Any]:
        """Benchmark ANN retrieval against exact baseline for the current dataset scale."""
        max_k = max(self.config.k_values)

        # 1. Exact Ground Truth Baseline
        t0_exact = time.perf_counter()
        exact_gt, exact_latencies = await self.compute_exact_ground_truth(queries, max_k=max_k)
        exact_duration = time.perf_counter() - t0_exact
        exact_stats = compute_latency_stats(exact_latencies)
        exact_qps = compute_qps(len(queries), exact_duration)

        # 2. ANN Retrieval
        t0_ann = time.perf_counter()
        ann_latencies: list[float] = []
        recalls_by_k: dict[int, list[float]] = {k: [] for k in self.config.k_values}

        async with self.db_manager.session() as s:
            await s.execute(text("SET LOCAL enable_seqscan = off;"))
            await s.execute(text(f"SET LOCAL hnsw.ef_search = {int(ef_search)};"))
            await s.execute(text("SET LOCAL hnsw.iterative_scan = strict_order;"))

            for q_idx, q_vec in enumerate(queries):
                vec_str = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"
                t0 = time.perf_counter()
                res = await s.execute(
                    text(
                        f"""
                        SELECT example_id
                        FROM reference_examples
                        WHERE tenant_id = :tenant_id
                          AND agent_id = :agent_id
                          AND status = 'active'
                        ORDER BY embedding <=> '{vec_str}'::vector ASC
                        LIMIT :top_k;
                        """
                    ),
                    {
                        "tenant_id": self.config.tenant_id,
                        "agent_id": self.config.agent_id,
                        "top_k": max_k,
                    },
                )
                ann_results = list(res.scalars().all())
                latency_ms = (time.perf_counter() - t0) * 1000.0
                ann_latencies.append(latency_ms)

                # Compute recall for each K
                for k in self.config.k_values:
                    rec = calculate_recall_at_k(ann_results, exact_gt[q_idx], k=k)
                    recalls_by_k[k].append(rec)

        ann_duration = time.perf_counter() - t0_ann
        ann_stats = compute_latency_stats(ann_latencies)
        ann_qps = compute_qps(len(queries), ann_duration)

        # Average recall per K
        mean_recalls = {
            f"recall_at_{k}": round(float(sum(recalls_by_k[k]) / len(recalls_by_k[k])) * 100.0, 2)
            for k in self.config.k_values
        }

        speedup = (
            round(exact_stats["mean"] / ann_stats["mean"], 2)
            if ann_stats["mean"] > 0
            else 0.0
        )

        return {
            "scale": self.config.dataset_size,
            "ef_search": ef_search,
            "exact_baseline": {
                "latencies_ms": exact_stats,
                "qps": exact_qps,
            },
            "ann_retrieval": {
                "latencies_ms": ann_stats,
                "qps": ann_qps,
            },
            "recalls": mean_recalls,
            "speedup_factor": speedup,
        }

    async def tune_hnsw_parameters(
        self,
        queries: list[list[float]],
    ) -> list[dict[str, Any]]:
        """Evaluate HNSW tuning across combinations of m, ef_construction, and ef_search."""
        max_k = max(self.config.k_values)
        exact_gt, _ = await self.compute_exact_ground_truth(queries, max_k=max_k)

        tuning_records: list[dict[str, Any]] = []

        for cfg in self.config.hnsw_configs:
            # Build index with specific m and ef_construction
            build_info = await self.build_hnsw_index(cfg.m, cfg.ef_construction)

            for ef_s in self.config.ef_search_values:
                ann_latencies: list[float] = []
                recalls_by_k: dict[int, list[float]] = {k: [] for k in self.config.k_values}

                t0 = time.perf_counter()
                async with self.db_manager.session() as s:
                    await s.execute(text("SET LOCAL enable_seqscan = off;"))
                    await s.execute(text(f"SET LOCAL hnsw.ef_search = {int(ef_s)};"))
                    await s.execute(text("SET LOCAL hnsw.iterative_scan = strict_order;"))

                    for q_idx, q_vec in enumerate(queries):
                        vec_str = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"
                        t_query_0 = time.perf_counter()
                        res = await s.execute(
                            text(
                                f"""
                                SELECT example_id
                                FROM reference_examples
                                WHERE tenant_id = :tenant_id
                                  AND agent_id = :agent_id
                                  AND status = 'active'
                                ORDER BY embedding <=> '{vec_str}'::vector ASC
                                LIMIT :top_k;
                                """
                            ),
                            {
                                "tenant_id": self.config.tenant_id,
                                "agent_id": self.config.agent_id,
                                "top_k": max_k,
                            },
                        )
                        ann_results = list(res.scalars().all())
                        lat = (time.perf_counter() - t_query_0) * 1000.0
                        ann_latencies.append(lat)

                        for k in self.config.k_values:
                            rec = calculate_recall_at_k(ann_results, exact_gt[q_idx], k=k)
                            recalls_by_k[k].append(rec)

                duration = time.perf_counter() - t0
                stats = compute_latency_stats(ann_latencies)
                qps = compute_qps(len(queries), duration)

                recalls = {
                    f"recall_at_{k}": round(float(sum(recalls_by_k[k]) / len(recalls_by_k[k])) * 100.0, 2)
                    for k in self.config.k_values
                }

                tuning_records.append(
                    {
                        "config_name": cfg.name,
                        "m": cfg.m,
                        "ef_construction": cfg.ef_construction,
                        "ef_search": ef_s,
                        "build_time_s": build_info["build_time_seconds"],
                        "index_size_pretty": build_info["index_size_pretty"],
                        "index_bytes": build_info["index_bytes"],
                        "qps": qps,
                        "latencies_ms": stats,
                        "recalls": recalls,
                    }
                )

        # Restore default index: m=16, ef_construction=64
        await self.build_hnsw_index(m=16, ef_construction=64)
        return tuning_records

    async def benchmark_concurrency(
        self,
        queries: list[list[float]],
        k: int = 5,
        ef_search: int = 64,
    ) -> list[dict[str, Any]]:
        """Measure retrieval throughput (QPS) and latency under concurrent worker load."""
        concurrency_results: list[dict[str, Any]] = []

        async def worker(task_queries: list[list[float]]) -> list[float]:
            lats = []
            for q_vec in task_queries:
                _, lat = await self.run_single_query(q_vec, k=k, exact=False, ef_search=ef_search)
                lats.append(lat)
            return lats

        for concurrency in self.config.concurrency_levels:
            # Distribute queries across workers
            subsets = [queries[i::concurrency] for i in range(concurrency)]

            t0 = time.perf_counter()
            tasks = [worker(subset) for subset in subsets if subset]
            results_nested = await asyncio.gather(*tasks)
            total_duration = time.perf_counter() - t0

            all_lats: list[float] = [lat for worker_lats in results_nested for lat in worker_lats]
            stats = compute_latency_stats(all_lats)
            qps = compute_qps(len(all_lats), total_duration)

            concurrency_results.append(
                {
                    "concurrency": concurrency,
                    "total_queries": len(all_lats),
                    "duration_seconds": round(total_duration, 3),
                    "qps": qps,
                    "latencies_ms": stats,
                }
            )

        return concurrency_results

    async def profile_bottlenecks(self) -> dict[str, Any]:
        """Profile and isolate pipeline bottlenecks: embedding, connection, database query."""
        from arda_reliability_service.infrastructure.embedding.sentence_transformer_adapter import (
            SentenceTransformerEmbeddingAdapter,
        )

        sample_text = (
            "Cardholder reports duplicate charge of $142.50 at Amazon Web Services "
            "due to terminal processing timeout error."
        )

        # 1. Embedding Inference (SentenceTransformer)
        adapter = SentenceTransformerEmbeddingAdapter(
            model_name="BAAI/bge-small-en-v1.5",
            expected_dimension=384,
            device="auto",
        )

        # Cold embedding
        t0 = time.perf_counter()
        cold_emb = adapter.generate_embedding(sample_text, is_query=True)
        cold_embed_ms = (time.perf_counter() - t0) * 1000.0

        # Warm embeddings (20 iterations)
        embed_times: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            adapter.generate_embedding(sample_text, is_query=True)
            embed_times.append((time.perf_counter() - t0) * 1000.0)
        embed_stats = compute_latency_stats(embed_times)

        # 2. Connection Pool Checkout
        conn_times: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            async with self.db_manager.session():
                conn_times.append((time.perf_counter() - t0) * 1000.0)
        conn_stats = compute_latency_stats(conn_times)

        # 3. Database Execution Time (pgvector HNSW)
        _, db_lat_ms = await self.run_single_query(cold_emb, k=5, exact=False, ef_search=64)

        # 4. EXPLAIN ANALYZE profile
        vec_str = "[" + ",".join(f"{x:.6f}" for x in cold_emb) + "]"
        async with self.db_manager.session() as s:
            await s.execute(text("SET LOCAL hnsw.ef_search = 64;"))
            await s.execute(text("SET LOCAL hnsw.iterative_scan = strict_order;"))
            plan_res = await s.execute(
                text(
                    f"""
                    EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)
                    SELECT example_id
                    FROM reference_examples
                    WHERE tenant_id = '{self.config.tenant_id}'
                      AND agent_id = '{self.config.agent_id}'
                      AND status = 'active'
                    ORDER BY embedding <=> '{vec_str}'::vector ASC
                    LIMIT 5;
                    """
                )
            )
            plan_json = plan_res.scalar_one()[0]

        plan_node = plan_json["Plan"]
        plan_exec_time = plan_json.get("Execution Time", 0.0)

        return {
            "cold_embedding_ms": round(cold_embed_ms, 2),
            "warm_embedding_ms": embed_stats,
            "connection_checkout_ms": conn_stats,
            "ann_query_latency_ms": round(db_lat_ms, 2),
            "plan_execution_time_ms": round(plan_exec_time, 3),
            "plan_node_type": plan_node.get("Node Type"),
            "index_name": plan_node.get("Index Name", "None"),
            "shared_hit_blocks": plan_node.get("Shared Hit Blocks", 0),
            "shared_read_blocks": plan_node.get("Shared Read Blocks", 0),
        }
