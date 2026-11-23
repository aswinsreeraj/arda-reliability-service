"""FastAPI HTTP application exposing the Reliability Service REST API."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from prometheus_fastapi_instrumentator import Instrumentator

from arda_reliability_service.application.use_cases.evaluate_reliability import (
    EvaluateReliabilityUseCase,
)
from arda_reliability_service.config import Settings, get_settings
from arda_reliability_service.infrastructure.telemetry import init_telemetry
from arda_reliability_service.domain.exceptions import (
    DomainValidationError,
    InvalidDescriptionError,
    InvalidProposedDecisionError,
    ReliabilityEvaluationError,
)
from arda_reliability_service.domain.value_objects import (
    ReliabilityEvaluationRequest,
    ScoringConfig,
)
from arda_reliability_service.infrastructure.http.schemas import (
    EvaluateReliabilityHttpRequest,
    EvaluateReliabilityHttpResponse,
    HealthResponse,
    ReferenceNeighborResponse,
)

logger = logging.getLogger(__name__)


def create_app(
    evaluate_use_case: EvaluateReliabilityUseCase | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application for ARDA Reliability Service."""
    cfg = settings or get_settings()
    init_telemetry(service_name="arda-reliability-service", environment="production")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.evaluate_use_case = evaluate_use_case
        app.state.settings = cfg
        yield

    app = FastAPI(
        title="ARDA Reliability Service",
        description="Precedent-retrieval based reliability adjudication and confidence calibration",
        version="0.1.0",
        lifespan=lifespan,
    )
    FastAPIInstrumentor.instrument_app(app)
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
    app.state.evaluate_use_case = evaluate_use_case
    app.state.settings = cfg

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning("HTTP request payload validation error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "validation_error",
                "message": "Invalid request payload schema or missing required fields.",
                "details": exc.errors(),
            },
        )

    @app.exception_handler(DomainValidationError)
    async def domain_validation_exception_handler(
        request: Request, exc: DomainValidationError
    ) -> JSONResponse:
        logger.warning("Domain validation error in HTTP API: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": "bad_request",
                "message": str(exc),
            },
        )

    @app.exception_handler(ReliabilityEvaluationError)
    async def evaluation_error_handler(
        request: Request, exc: ReliabilityEvaluationError
    ) -> JSONResponse:
        logger.error("Reliability evaluation failure in HTTP API: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "evaluation_error",
                "message": str(exc),
            },
        )

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health() -> HealthResponse:
        """Health check endpoint."""
        return HealthResponse(status="ok", version="0.1.0")

    @app.post(
        "/api/v1/reliability/evaluate",
        response_model=EvaluateReliabilityHttpResponse,
        status_code=status.HTTP_200_OK,
        tags=["Evaluation"],
    )
    async def evaluate_reliability(
        payload: EvaluateReliabilityHttpRequest,
        request: Request,
    ) -> EvaluateReliabilityHttpResponse:
        """Evaluate reliability of an agent decision based on precedent retrieval."""
        use_case = getattr(request.app.state, "evaluate_use_case", None)
        if use_case is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Reliability evaluation use case is not initialized.",
            )

        try:
            domain_request = ReliabilityEvaluationRequest(
                tenant_id=payload.tenant_id,
                agent_id=payload.agent_id,
                case_description=payload.case_description,
                proposed_decision=payload.proposed_decision,
            )
        except (InvalidDescriptionError, InvalidProposedDecisionError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        custom_cfg: ScoringConfig | None = None
        if payload.min_reliability_threshold is not None:
            custom_cfg = ScoringConfig(
                min_reliability_threshold=payload.min_reliability_threshold
            )

        try:
            result = await use_case.execute(
                request=domain_request,
                retrieval_mode=payload.retrieval_mode,
                custom_config=custom_cfg,
            )
        except DomainValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except ReliabilityEvaluationError:
            raise
        except Exception:
            logger.exception("Reliability evaluation execution error")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Evaluation failed due to internal error.",
            ) from None

        evidence_items = [
            ReferenceNeighborResponse(
                example_id=n.example_id,
                label=n.label,
                source=n.source,
                case_description=n.case_description,
                similarity_score=n.similarity_score,
                metadata=n.metadata,
            )
            for n in result.retrieved_evidence
        ]

        return EvaluateReliabilityHttpResponse(
            decision=result.decision.value,
            proposed_decision=result.proposed_decision,
            raw_score=result.raw_score,
            agreement=result.agreement,
            density_factor=result.density_factor,
            coverage_factor=result.coverage_factor,
            evidence_count=result.evidence_count,
            matching_evidence_count=result.matching_evidence_count,
            conflicting_evidence_count=result.conflicting_evidence_count,
            evaluation_reason=result.evaluation_reason,
            reason_code=result.reason_code,
            threshold_used=result.threshold_used,
            is_calibrated=result.is_calibrated,
            calibrated_confidence=result.calibrated_confidence,
            calibration_version=result.calibration_version,
            retrieved_evidence=evidence_items,
            metadata=result.metadata,
        )

    return app
