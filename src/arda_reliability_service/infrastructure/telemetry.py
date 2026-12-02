"""OpenTelemetry configuration and distributed tracing instrumentation for ARDA Reliability Service."""

from __future__ import annotations

import logging
import os
from typing import Any

from opentelemetry import trace
from opentelemetry.propagate import set_global_textmap
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

logger = logging.getLogger(__name__)

# Sensitive keys that must be strictly redacted from span attributes
SENSITIVE_KEYS = {
    "password",
    "token",
    "secret",
    "api_key",
    "apikey",
    "access_token",
    "jwt",
    "authorization",
    "prompt",
    "case_description",
    "embedding",
    "raw_payload",
}

_provider_initialized = False


def init_telemetry(
    service_name: str = "arda-reliability-service",
    environment: str = "development",
    version: str = "0.1.0",
) -> TracerProvider:
    """Initialize OpenTelemetry TracerProvider and global W3C textmap propagator."""
    global _provider_initialized
    if _provider_initialized:
        provider = trace.get_tracer_provider()
        if isinstance(provider, TracerProvider):
            return provider

    resource = Resource.create(
        {
            "service.name": service_name,
            "environment": environment,
            "service.version": version,
        }
    )

    provider = TracerProvider(resource=resource)

    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            traces_endpoint = otlp_endpoint.rstrip("/")
            if not traces_endpoint.endswith("/v1/traces"):
                traces_endpoint = f"{traces_endpoint}/v1/traces"
            exporter = OTLPSpanExporter(endpoint=traces_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info("Configured OTLP HTTP span exporter: %s", traces_endpoint)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to configure OTLP span exporter: %s", exc)

    trace.set_tracer_provider(provider)

    # Set W3C TraceContext as the global text map propagator
    set_global_textmap(TraceContextTextMapPropagator())

    _provider_initialized = True
    logger.info(
        "OpenTelemetry tracing initialized for %s (environment=%s)",
        service_name,
        environment,
    )
    return provider


def get_tracer(name: str = "arda-reliability-service") -> trace.Tracer:
    """Return an OpenTelemetry Tracer instance."""
    return trace.get_tracer(name)


def sanitize_attributes(attributes: dict[str, Any]) -> dict[str, Any]:
    """Filter out sensitive keys (secrets, tokens, prompts, raw embeddings) from span attributes."""
    sanitized: dict[str, Any] = {}
    for k, v in attributes.items():
        lower_k = k.lower().replace("-", "_").replace(".", "_")
        if any(secret in lower_k for secret in SENSITIVE_KEYS):
            continue
        if isinstance(v, (str, int, float, bool)):
            sanitized[k] = v
        elif v is not None:
            sanitized[k] = str(v)
    return sanitized
