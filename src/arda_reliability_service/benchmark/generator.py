"""Synthetic dataset generation for pgvector scalability benchmarking."""

from __future__ import annotations

import random
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import numpy as np

MERCHANTS = [
    "Amazon Web Services",
    "Microsoft Cloud",
    "Apple Store",
    "Google Play",
    "Netflix",
    "Spotify Premium",
    "Uber Rides",
    "Lyft Inc",
    "DoorDash",
    "Delta Air Lines",
    "Hilton Hotels",
    "Marriott International",
    "Target Corp",
    "Walmart Supercenter",
    "Home Depot",
    "Best Buy Electronics",
    "Steam Games",
    "Shell Oil",
    "Chevron Gas",
    "Starbucks Coffee",
]

CATEGORIES = [
    "unauthorized_transaction",
    "duplicate_billing",
    "non_delivery_merchandise",
    "subscription_canceled",
    "credit_not_processed",
    "incorrect_amount",
]


class SyntheticDatasetGenerator:
    """Generates synthetic, structurally realistic reference examples and dense embeddings."""

    def __init__(
        self,
        dimension: int = 384,
        num_clusters: int = 12,
        cluster_dispersion: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.dimension = dimension
        self.num_clusters = num_clusters
        self.cluster_dispersion = cluster_dispersion
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.py_rng = random.Random(seed)

        # Generate cluster centroids on the unit sphere
        raw_centers = self.rng.standard_normal((num_clusters, dimension))
        norms = np.linalg.norm(raw_centers, axis=1, keepdims=True)
        self.cluster_centers = raw_centers / norms

    def generate_embeddings_batch(
        self,
        count: int,
        cluster_assignment: list[int] | None = None,
    ) -> np.ndarray:
        """Generate count unit-normalized embeddings with cluster structure."""
        if cluster_assignment is None:
            cluster_idx = self.rng.integers(0, self.num_clusters, size=count)
        else:
            cluster_idx = np.array(cluster_assignment, dtype=np.int64)

        chosen_centers = self.cluster_centers[cluster_idx]
        noise = self.rng.standard_normal((count, self.dimension)) * self.cluster_dispersion
        vectors = chosen_centers + noise
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Normalize to unit length for cosine similarity
        return (vectors / norms).astype(np.float32)

    def generate_records_stream(
        self,
        count: int,
        tenant_id: UUID,
        agent_id: UUID,
        batch_size: int = 1000,
    ) -> Iterator[list[dict[str, Any]]]:
        """Stream generated benchmark records in batches to keep memory bounded."""
        now = datetime.now(UTC)
        total_yielded = 0

        while total_yielded < count:
            current_batch_size = min(batch_size, count - total_yielded)
            embeddings = self.generate_embeddings_batch(current_batch_size)

            batch: list[dict[str, Any]] = []
            for i in range(current_batch_size):
                idx = total_yielded + i + 1
                label = "APPROVE" if idx % 2 == 0 else "REJECT"
                category = CATEGORIES[idx % len(CATEGORIES)]
                merchant = self.py_rng.choice(MERCHANTS)
                amount = round(self.py_rng.uniform(10.0, 2500.0), 2)

                case_description = (
                    f"Cardholder filed dispute of ${amount:.2f} with {merchant} categorized under {category}. "
                    f"Transaction timestamp logged in settlement batch. Dispute outcome adjudicated as {label}."
                )

                record = {
                    "example_id": f"bench-ref-{idx:08d}",
                    "tenant_id": tenant_id,
                    "agent_id": agent_id,
                    "case_description": case_description,
                    "label": label,
                    "source": "benchmark",
                    "status": "active",
                    "metadata": {
                        "category": category,
                        "dispute_amount": amount,
                        "merchant": merchant,
                        "benchmark_index": idx,
                    },
                    "embedding": embeddings[i].tolist(),
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "model_version": "v1.5",
                    "created_at": now,
                    "updated_at": now,
                }
                batch.append(record)

            total_yielded += current_batch_size
            yield batch

    def generate_query_embeddings(self, count: int) -> list[list[float]]:
        """Generate test query embeddings aligned with the reference dataset distribution."""
        embeddings = self.generate_embeddings_batch(count)
        return embeddings.tolist()
