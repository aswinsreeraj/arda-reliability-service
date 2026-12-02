"""Unit tests for Neon / PostgreSQL DSN normalization and pool defaults."""

from __future__ import annotations

import ssl

from arda_reliability_service.config import Settings


def test_default_bounded_pool_settings() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.db_pool_size == 5
    assert s.db_max_overflow == 2
    assert s.db_pool_recycle_seconds == 300
    assert s.async_database_url == (
        "postgresql+asyncpg://arda_user:arda_password@127.0.0.1:5433/arda_reliability"
    )
    assert s.async_connect_args == {}


def test_neon_pooler_url_normalization_and_statement_cache_zero() -> None:
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=(
            "postgresql://u:p@ep-cool-pooler.us-east-1.aws.neon.tech:5432/"
            "arda_reliability?sslmode=require&channel_binding=require"
        ),
        database_direct_url=(
            "postgresql://u:p@ep-cool.us-east-1.aws.neon.tech:5432/"
            "arda_reliability?sslmode=verify-full"
        ),
    )

    assert s.async_database_url == (
        "postgresql+asyncpg://u:p@ep-cool-pooler.us-east-1.aws.neon.tech:5432/arda_reliability"
    )
    assert s.async_connect_args == {
        "ssl": "require",
        "statement_cache_size": 0,
    }

    assert s.async_direct_database_url == (
        "postgresql+asyncpg://u:p@ep-cool.us-east-1.aws.neon.tech:5432/arda_reliability"
    )
    direct_args = s.direct_connect_args
    assert isinstance(direct_args["ssl"], ssl.SSLContext)
    assert direct_args["ssl"].check_hostname is True
    assert direct_args["statement_cache_size"] == 0
