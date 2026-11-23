"""Configuration and dataclasses for pgvector ANN benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID


@dataclass(frozen=True)
class HnswConfig:
    """HNSW index and search parameter configuration."""

    m: int = 16
    ef_construction: int = 64
    ef_search: int = 64
    name: str = ""

    def __post_init__(self) -> None:
        if self.m <= 0 or self.m > 100:
            raise ValueError(f"Invalid m={self.m}. Must be between 2 and 100.")
        if self.ef_construction <= 0 or self.ef_construction > 1000:
            raise ValueError(
                f"Invalid ef_construction={self.ef_construction}. Must be positive."
            )
        if self.ef_search <= 0 or self.ef_search > 1000:
            raise ValueError(f"Invalid ef_search={self.ef_search}. Must be positive.")
        if not self.name:
            object.__setattr__(
                self,
                "name",
                f"m={self.m}_efc={self.ef_construction}_efs={self.ef_search}",
            )


@dataclass
class BenchmarkConfig:
    """Global configuration for a pgvector benchmarking run."""

    dataset_size: int = 10_000
    dimension: int = 384
    k_values: list[int] = field(default_factory=lambda: [1, 3, 5, 10, 20])
    query_count: int = 50
    batch_size: int = 1000
    seed: int = 42

    # Dedicated benchmark tenant and agent partitions to avoid touching production data
    tenant_id: UUID = UUID("00000000-0000-0000-0000-0000000000bb")
    agent_id: UUID = UUID("00000000-0000-0000-0000-000000000002")

    # Tuning configurations
    hnsw_configs: list[HnswConfig] = field(
        default_factory=lambda: [
            HnswConfig(m=16, ef_construction=32, ef_search=64, name="Config-A (m=16, ef_c=32)"),
            HnswConfig(m=16, ef_construction=64, ef_search=64, name="Config-B (m=16, ef_c=64) [Default]"),
            HnswConfig(m=24, ef_construction=128, ef_search=64, name="Config-C (m=24, ef_c=128)"),
            HnswConfig(m=32, ef_construction=128, ef_search=64, name="Config-D (m=32, ef_c=128)"),
        ]
    )

    ef_search_values: list[int] = field(default_factory=lambda: [16, 32, 64, 128])
    concurrency_levels: list[int] = field(default_factory=lambda: [1, 5, 10, 20])

    def validate(self) -> None:
        """Validate configuration settings."""
        if self.dataset_size <= 0:
            raise ValueError(f"dataset_size must be positive, got {self.dataset_size}")
        if self.dimension <= 0:
            raise ValueError(f"dimension must be positive, got {self.dimension}")
        if self.query_count <= 0:
            raise ValueError(f"query_count must be positive, got {self.query_count}")
        if not self.k_values or any(k <= 0 for k in self.k_values):
            raise ValueError(f"k_values must be non-empty positive integers, got {self.k_values}")
