"""Configuration settings for ARDA Reliability Service."""

from __future__ import annotations

import ssl
from functools import lru_cache
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from arda_reliability_service.domain.value_objects import ScoringConfig


def _build_asyncpg_url_and_args(
    raw_url: str,
    *,
    default_ssl_mode: str = "",
    statement_cache_size_override: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Normalize a Postgres DSN for SQLAlchemy+asyncpg and derive connect_args.

    Strips libpq-specific query params (sslmode, channel_binding) that asyncpg rejects in DSNs,
    maps sslmode to asyncpg's `ssl` argument, and disables prepared-statement caching on PgBouncer
    `-pooler` endpoints.
    """
    parts = urlsplit(raw_url.strip())
    scheme = parts.scheme
    if scheme in ("postgres", "postgresql"):
        scheme = "postgresql+asyncpg"

    query_pairs = parse_qsl(parts.query, keep_blank_values=True)
    filtered_pairs: list[tuple[str, str]] = []
    ssl_mode = default_ssl_mode.strip().lower()
    for k, v in query_pairs:
        lk = k.lower()
        if lk == "sslmode":
            ssl_mode = v.strip().lower()
        elif lk == "channel_binding":
            # asyncpg uses TLS natively; channel_binding is libpq-specific
            continue
        else:
            filtered_pairs.append((k, v))

    clean_url = urlunsplit(
        (scheme, parts.netloc, parts.path, urlencode(filtered_pairs), parts.fragment)
    )

    connect_args: dict[str, Any] = {}
    if ssl_mode in ("verify-full", "verify-ca"):
        ctx = ssl.create_default_context()
        if ssl_mode == "verify-ca":
            ctx.check_hostname = False
        connect_args["ssl"] = ctx
    elif ssl_mode in ("require", "prefer", "allow"):
        connect_args["ssl"] = "require"

    host = (parts.hostname or "").lower()
    if statement_cache_size_override is not None:
        connect_args["statement_cache_size"] = statement_cache_size_override
    elif "-pooler" in host:
        # Neon PgBouncer runs in transaction mode and forbids persistent prepared statements
        connect_args["statement_cache_size"] = 0

    return clean_url, connect_args


class Settings(BaseSettings):
    """Central configuration for database, embeddings, and vector retrieval."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL & pgvector
    database_url: str | None = Field(
        default=None,
        description="Optional full PostgreSQL URL (pooled) overriding host/port/user/db settings",
    )
    database_direct_url: str | None = Field(
        default=None,
        description="Optional direct PostgreSQL URL for Alembic migrations (bypasses PgBouncer)",
    )
    postgres_host: str = Field(default="127.0.0.1", description="PostgreSQL host")
    postgres_port: int = Field(default=5433, description="PostgreSQL port")
    postgres_db: str = Field(default="arda_reliability", description="Database name")
    postgres_user: str = Field(default="arda_user", description="Database user")
    postgres_password: str = Field(
        default="arda_password", description="Database password"
    )
    db_ssl_mode: str = Field(
        default="",
        description="Optional SSL mode ('', 'disable', 'require', 'verify-ca', 'verify-full')",
    )
    db_statement_cache_size: int | None = Field(
        default=None,
        description="Override asyncpg statement_cache_size (defaults to 0 when host uses '-pooler')",
    )

    # Pool settings (bounded defaults for managed Postgres / Neon)
    db_pool_size: int = Field(default=5, description="Connection pool size")
    db_max_overflow: int = Field(default=2, description="Max overflow connections")
    db_pool_timeout: int = Field(
        default=30, description="Connection pool timeout in seconds"
    )
    db_pool_recycle_seconds: int = Field(
        default=300, description="Recycle idle connections after this many seconds"
    )

    # Embedding settings
    embedding_model_name: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="SentenceTransformers model identifier",
    )
    embedding_dimension: int = Field(
        default=384,
        description="Expected embedding vector dimension",
    )
    embedding_device: str = Field(
        default="auto",
        description="Inference device: 'cuda', 'cpu', or 'auto'",
    )
    embedding_batch_size: int = Field(
        default=32,
        description="Batch size for embedding generation",
    )

    # Retrieval settings
    default_retrieval_top_k: int = Field(
        default=5,
        description="Default number of nearest neighbors to retrieve",
    )
    hnsw_ef_search: int = Field(
        default=64,
        description="Default HNSW ef_search parameter for approximate queries",
    )

    # gRPC Server Settings
    grpc_host: str = Field(
        default="0.0.0.0",
        description="gRPC server bind host",
    )
    grpc_port: int = Field(
        default=50051,
        description="gRPC server bind port",
    )
    grpc_max_workers: int = Field(
        default=10,
        description="Maximum worker threads for gRPC server",
    )
    grpc_max_message_length_mb: int = Field(
        default=16,
        description="Maximum gRPC message size in megabytes",
    )
    grpc_grace_period_seconds: float = Field(
        default=5.0,
        description="Grace period in seconds for graceful shutdown",
    )

    # Redpanda / Kafka Messaging Settings
    redpanda_brokers: str = Field(
        default="127.0.0.1:19092",
        description="Comma-separated bootstrap broker addresses",
    )
    redpanda_topic: str = Field(
        default="arda.human-resolutions.v1",
        description="Topic for authoritative human feedback resolution events",
    )
    redpanda_consumer_group: str = Field(
        default="arda-reliability-feedback-group",
        description="Consumer group identifier for feedback ingestion",
    )
    redpanda_dlq_topic: str = Field(
        default="arda.human-resolutions.dlq",
        description="Dead-letter queue topic for invalid or exhausted messages",
    )
    redpanda_max_retries: int = Field(
        default=3,
        description="Maximum transient retry attempts before dead-letter routing",
    )
    redpanda_retry_backoff_base_seconds: float = Field(
        default=0.5,
        description="Base backoff duration in seconds for transient retries",
    )
    redpanda_auto_offset_reset: str = Field(
        default="earliest",
        description="Offset reset strategy: 'earliest' or 'latest'",
    )
    redpanda_trusted_producers: list[str] = Field(
        default=[
            "arda.human-review-service",
            "arda.gateway.review-worker",
            "arda.workflow-engine",
        ],
        description="Allowed trusted event producer service identities",
    )
    redpanda_producer_secret: str = Field(
        default="arda-producer-secret-default",
        description="Shared secret for authenticating trusted event producers",
    )
    redpanda_producer_secrets: dict[str, dict[str, str]] = Field(
        default_factory=lambda: {
            "arda.human-review-service": {
                "v1": "arda-producer-secret-default",
            },
            "arda.gateway.review-worker": {
                "v1": "arda-producer-secret-default",
            },
            "arda.workflow-engine": {
                "v1": "arda-producer-secret-default",
            },
        },
        description="Per-producer key rotation map: producer_id -> {key_id: secret}",
    )
    redpanda_max_event_age_seconds: float = Field(
        default=300.0,
        description="Maximum allowed event age in seconds for freshness and replay defense",
    )
    redpanda_clock_skew_tolerance_seconds: float = Field(
        default=60.0,
        description="Permitted clock skew tolerance in seconds for future event timestamps",
    )
    redpanda_enforce_producer_auth: bool = Field(
        default=True,
        description="Whether to strictly enforce producer authentication and reviewer screening",
    )

    # Provisional Reliability Scoring & Gate Thresholds
    # Note: These values represent experimental defaults for precedent evaluation
    # and should be calibrated against domain-specific operational data before production deployment.
    reliability_min_neighbor_count: int = Field(
        default=3,
        description="Minimum relevant neighbors required to avoid cold-start escalation",
    )
    reliability_min_similarity_threshold: float = Field(
        default=0.70,
        description="Cosine similarity floor below which a neighbor is considered irrelevant noise",
    )
    reliability_min_coverage_threshold: float = Field(
        default=0.50,
        description="Minimum evidence coverage factor required to qualify for PASS",
    )
    reliability_min_density_threshold: float = Field(
        default=0.40,
        description="Minimum evidence density factor required to qualify for PASS",
    )
    reliability_min_agreement_threshold: float = Field(
        default=0.60,
        description="Minimum precedent agreement factor required to qualify for PASS",
    )
    reliability_min_threshold: float = Field(
        default=0.65,
        description="Minimum raw reliability score required to qualify for PASS",
    )
    reliability_conflict_penalty_weight: float = Field(
        default=0.50,
        description="Penalty weight applied to coverage when relevant precedents conflict",
    )
    reliability_conflict_veto_similarity: float = Field(
        default=0.95,
        description="Extreme similarity threshold above which any conflicting neighbor triggers veto escalation",
    )
    reliability_density_peak_weight: float = Field(
        default=0.50,
        description="Weight given to top-1 neighbor similarity vs average cohort similarity in density",
    )
    reliability_weighting_strategy: str = Field(
        default="similarity_weighted",
        description="Precedent agreement weighting: 'similarity_weighted' or 'unweighted'",
    )

    def model_post_init(self, context: object, /) -> None:
        """Validate scoring configuration during application startup."""
        super().model_post_init(context)
        # Validate that scoring config parameters satisfy domain invariants
        self.get_scoring_config()

    def get_scoring_config(self) -> ScoringConfig:
        """Construct validated domain ScoringConfig from application settings."""
        return ScoringConfig(
            min_neighbor_count=self.reliability_min_neighbor_count,
            min_similarity_threshold=self.reliability_min_similarity_threshold,
            min_coverage_threshold=self.reliability_min_coverage_threshold,
            min_density_threshold=self.reliability_min_density_threshold,
            min_agreement_threshold=self.reliability_min_agreement_threshold,
            min_reliability_threshold=self.reliability_min_threshold,
            conflict_penalty_weight=self.reliability_conflict_penalty_weight,
            conflict_veto_similarity=self.reliability_conflict_veto_similarity,
            density_peak_weight=self.reliability_density_peak_weight,
            top_k=self.default_retrieval_top_k,
            ef_search=self.hnsw_ef_search,
            weighting_strategy=self.reliability_weighting_strategy,
        )

    def _fallback_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}@"
            f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def async_database_url(self) -> str:
        """Construct async PostgreSQL connection string for asyncpg."""
        raw = self.database_url or self._fallback_dsn()
        url, _ = _build_asyncpg_url_and_args(
            raw,
            default_ssl_mode=self.db_ssl_mode,
            statement_cache_size_override=self.db_statement_cache_size,
        )
        return url

    @property
    def async_connect_args(self) -> dict[str, Any]:
        """Return asyncpg connect_args (TLS and PgBouncer prepared-statement settings)."""
        raw = self.database_url or self._fallback_dsn()
        _, args = _build_asyncpg_url_and_args(
            raw,
            default_ssl_mode=self.db_ssl_mode,
            statement_cache_size_override=self.db_statement_cache_size,
        )
        return args

    @property
    def async_direct_database_url(self) -> str:
        """Construct direct async PostgreSQL URL for Alembic migrations."""
        raw = self.database_direct_url or self.database_url or self._fallback_dsn()
        url, _ = _build_asyncpg_url_and_args(
            raw,
            default_ssl_mode=self.db_ssl_mode,
            statement_cache_size_override=0,
        )
        return url

    @property
    def direct_connect_args(self) -> dict[str, Any]:
        """Return asyncpg connect_args for direct migrations."""
        raw = self.database_direct_url or self.database_url or self._fallback_dsn()
        _, args = _build_asyncpg_url_and_args(
            raw,
            default_ssl_mode=self.db_ssl_mode,
            statement_cache_size_override=0,
        )
        return args

    @property
    def sync_database_url(self) -> str:
        """Construct sync PostgreSQL connection string for Alembic/psycopg."""
        raw = self.database_direct_url or self.database_url or self._fallback_dsn()
        if raw.startswith("postgresql+asyncpg://"):
            return "postgresql://" + raw[len("postgresql+asyncpg://") :]
        return raw


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton application settings."""
    return Settings()
