from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from sqlalchemy import text

from arda_reliability_service.config import get_settings
from arda_reliability_service.infrastructure.database.connection import DatabaseManager
from arda_reliability_service.infrastructure.embedding.sentence_transformer_adapter import (
    SentenceTransformerEmbeddingAdapter,
)
from arda_reliability_service.infrastructure.grpc.server import create_grpc_server
from arda_reliability_service.infrastructure.messaging.consumer import (
    RedpandaFeedbackConsumer,
)
from arda_reliability_service.infrastructure.telemetry import init_telemetry

logger = logging.getLogger(__name__)

DB_PING_DURATION_SECONDS = Histogram(
    "arda_reliability_db_ping_duration_seconds",
    "Latency of database readiness checks in seconds.",
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
DB_PING_FAILURES_TOTAL = Counter(
    "arda_reliability_db_ping_failures_total",
    "Total failed database readiness checks.",
)
DB_POOL_SIZE = Gauge(
    "arda_reliability_db_pool_size",
    "Configured SQLAlchemy connection pool size.",
)
DB_POOL_CHECKED_IN = Gauge(
    "arda_reliability_db_pool_checked_in",
    "Current idle checked-in connections in pool.",
)
DB_POOL_CHECKED_OUT = Gauge(
    "arda_reliability_db_pool_checked_out",
    "Current active checked-out connections in pool.",
)
DB_POOL_OVERFLOW = Gauge(
    "arda_reliability_db_pool_overflow",
    "Current overflow connections in pool.",
)


def _refresh_db_pool_metrics(dm: DatabaseManager) -> None:
    stats = dm.pool_metrics()
    DB_POOL_SIZE.set(stats["size"])
    DB_POOL_CHECKED_IN.set(stats["checked_in"])
    DB_POOL_CHECKED_OUT.set(stats["checked_out"])
    DB_POOL_OVERFLOW.set(stats["overflow"])


def _start_ops_http_server(
    port: int,
    loop: asyncio.AbstractEventLoop,
    dm: DatabaseManager,
    ready_state: dict[str, Any],
) -> ThreadingHTTPServer:
    """Start lightweight HTTP server exposing /metrics, /healthz, and /readyz."""

    class OpsHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy per-probe access logs
            return

        def _write_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/metrics":
                _refresh_db_pool_metrics(dm)
                data = generate_latest()
                self.send_response(200)
                self.send_header("Content-Type", CONTENT_TYPE_LATEST)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if self.path in ("/healthz", "/health"):
                self._write_json(200, {"status": "ok"})
                return

            if self.path == "/readyz":
                if not ready_state.get("model_ready", False):
                    self._write_json(
                        503, {"status": "not_ready", "error": "embedding model loading"}
                    )
                    return

                async def _ping_db() -> None:
                    async with dm.engine.connect() as conn:
                        await conn.execute(text("SELECT 1"))

                started = time.perf_counter()
                try:
                    fut = asyncio.run_coroutine_threadsafe(_ping_db(), loop)
                    fut.result(timeout=4.0)
                    DB_PING_DURATION_SECONDS.observe(time.perf_counter() - started)
                except Exception as exc:  # noqa: BLE001
                    DB_PING_DURATION_SECONDS.observe(time.perf_counter() - started)
                    DB_PING_FAILURES_TOTAL.inc()
                    self._write_json(
                        503, {"status": "not_ready", "error": f"database error: {exc}"}
                    )
                    return

                self._write_json(200, {"status": "ready"})
                return

            self._write_json(404, {"error": "not_found"})

    httpd = ThreadingHTTPServer(("0.0.0.0", port), OpsHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


async def serve() -> None:
    """Run the gRPC server and Redpanda feedback consumer with graceful shutdown."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    init_telemetry(
        service_name="arda-reliability-service",
        environment=os.getenv("ARDA_ENV", "production"),
    )
    settings = get_settings()
    dm = DatabaseManager(settings=settings)
    embedder = SentenceTransformerEmbeddingAdapter(
        model_name=settings.embedding_model_name,
        device=settings.embedding_device,
        expected_dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
    )

    ready_state: dict[str, Any] = {"model_ready": False}
    loop = asyncio.get_running_loop()
    metrics_port = int(os.getenv("METRICS_PORT", "8081"))
    ops_server: ThreadingHTTPServer | None = None
    try:
        ops_server = _start_ops_http_server(metrics_port, loop, dm, ready_state)
        logger.info(
            "Ops HTTP server listening on http://0.0.0.0:%d (/metrics, /healthz, /readyz)",
            metrics_port,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to start ops HTTP server on port %d: %s", metrics_port, exc)

    server, dm = create_grpc_server(
        settings=settings,
        db_manager=dm,
        embedding_adapter=embedder,
    )
    await server.start()

    # Warm up embedding model in background thread so readiness probe flips only after model load
    try:
        await asyncio.to_thread(embedder._get_model)
        ready_state["model_ready"] = True
        logger.info("Embedding model %s loaded and ready.", settings.embedding_model_name)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load embedding model %s: %s", settings.embedding_model_name, exc)

    consumer = RedpandaFeedbackConsumer(
        session_factory=dm.session_factory,
        embedding_provider=embedder,
        settings=settings,
    )
    consumer_started = False
    try:
        await consumer.start()
        consumer_started = True
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Redpanda feedback consumer failed to start (gRPC server will continue running): %s",
            exc,
        )

    stop_event = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Signal handling on Windows / restricted threads
            pass

    try:
        await stop_event.wait()
    finally:
        if consumer_started:
            await consumer.stop()
        await server.stop(grace=settings.grpc_grace_period_seconds)
        if ops_server is not None:
            ops_server.shutdown()
            ops_server.server_close()
        await dm.dispose()


def main() -> None:
    """CLI entrypoint configured in pyproject.toml."""
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        logger.info("Service shutdown completed.")
    except SystemExit:
        logger.info("Service shutdown completed.")


if __name__ == "__main__":
    main()
