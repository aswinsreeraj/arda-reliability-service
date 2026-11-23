"""Comprehensive unit tests for confidence calibration components and lookup models.

Covers:
- Calibration table generation (from observations, from bins).
- Calibration lookup (bin selection, boundary values).
- Empty calibration data handling.
- Boundary values (0.0, 1.0, clamped values).
- Invalid calibration inputs (out of bounds, NaN, negative).
- Platt scaling mathematics and logit clamping.
- Isotonic regression piecewise linear interpolation.
- Expected behavior when calibration data is unavailable.
- Integration with EvaluateReliabilityUseCase.
"""

from __future__ import annotations

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from arda_reliability_service.application.use_cases.evaluate_reliability import (
    EvaluateReliabilityUseCase,
)
from arda_reliability_service.application.use_cases.retrieve_reference_examples import (
    RetrieveReferenceExamplesUseCase,
)
from arda_reliability_service.domain.calibration import (
    CalibrationBin,
    CalibrationTable,
    CalibrationUnavailableError,
    InvalidCalibrationInputError,
    IsotonicCalibrator,
    PlattCalibrator,
    UnavailableCalibrator,
)
from arda_reliability_service.domain.exceptions import DomainValidationError
from arda_reliability_service.domain.value_objects import (
    GateDecision,
    ReferenceNeighbor,
    ReliabilityEvaluationRequest,
    RetrievalResultSet,
)


class TestCalibrationTableGenerationAndLookup:
    """Tests for CalibrationTable generation, bin indexing, and empirical lookup."""

    def test_table_generation_from_observations(self) -> None:
        raw_scores = [0.1, 0.15, 0.35, 0.55, 0.75, 0.85, 0.95]
        labels = [0, 0, 1, 1, 1, 1, 1]
        table = CalibrationTable.from_observations(
            raw_scores=raw_scores, labels=labels, n_bins=5, version="v1.0-test"
        )
        assert table.version == "v1.0-test"
        assert table.calibrator_type == "table"
        assert table.is_fitted is True
        assert len(table.bins) == 5

    def test_table_lookup_exact_bins(self) -> None:
        bins = [
            CalibrationBin(
                lower=0.0, upper=0.5, calibrated_value=0.20, sample_count=10
            ),
            CalibrationBin(
                lower=0.5, upper=0.8, calibrated_value=0.75, sample_count=15
            ),
            CalibrationBin(
                lower=0.8, upper=1.0, calibrated_value=0.95, sample_count=20
            ),
        ]
        table = CalibrationTable(bins=bins, version="v1.0")

        # Lower bin
        assert table.lookup(0.25) == 0.20
        # Middle bin
        assert table.lookup(0.65) == 0.75
        # Upper bin
        assert table.lookup(0.90) == 0.95

    def test_table_lookup_boundary_values(self) -> None:
        bins = [
            CalibrationBin(lower=0.0, upper=0.5, calibrated_value=0.20),
            CalibrationBin(lower=0.5, upper=1.0, calibrated_value=0.90),
        ]
        table = CalibrationTable(bins=bins)

        # Exact 0.0
        assert table.lookup(0.0) == 0.20
        # Exact 1.0
        assert table.lookup(1.0) == 0.90
        # Interior boundary 0.5
        assert table.lookup(0.5) in {0.20, 0.90}

    def test_empty_calibration_data_raises(self) -> None:
        with pytest.raises(DomainValidationError, match="must not be empty"):
            CalibrationTable(bins=[])

        with pytest.raises(DomainValidationError, match="must not be empty"):
            CalibrationTable.from_observations(raw_scores=[], labels=[], n_bins=5)

    def test_invalid_calibration_input_raises(self) -> None:
        bins = [CalibrationBin(lower=0.0, upper=1.0, calibrated_value=0.5)]
        table = CalibrationTable(bins=bins)

        with pytest.raises(InvalidCalibrationInputError):
            table.lookup(-0.01)

        with pytest.raises(InvalidCalibrationInputError):
            table.lookup(1.01)

        with pytest.raises(InvalidCalibrationInputError):
            table.lookup(float("nan"))

    def test_table_serialization_round_trip(self) -> None:
        bins = [
            CalibrationBin(lower=0.0, upper=0.5, calibrated_value=0.25, sample_count=5),
            CalibrationBin(
                lower=0.5, upper=1.0, calibrated_value=0.85, sample_count=10
            ),
        ]
        table = CalibrationTable(bins=bins, version="v2.1")
        json_str = table.to_json()
        restored = CalibrationTable.from_json(json_str)

        assert restored.version == "v2.1"
        assert len(restored.bins) == 2
        assert restored.lookup(0.25) == 0.25
        assert restored.lookup(0.75) == 0.85


class TestPlattCalibratorMathematics:
    """Tests for Platt scaling calibrator."""

    def test_platt_sigmoid_calculation(self) -> None:
        # P(s) = 1 / (1 + exp(-(a * s + b)))
        # For a = 4.0, b = -2.0, at s = 0.5: logit = 4.0 * 0.5 - 2.0 = 0.0 -> P = 1 / (1 + 1) = 0.5
        platt = PlattCalibrator(a=4.0, b=-2.0, version="v1.0")
        assert platt.calibrate(0.5) == 0.50

    def test_platt_boundary_values(self) -> None:
        platt = PlattCalibrator(a=10.0, b=-5.0)
        # s = 0.0 -> logit = -5.0 -> P = 1 / (1 + exp(5.0)) ≈ 0.0067
        p_zero = platt.calibrate(0.0)
        assert 0.0 <= p_zero <= 0.01

        # s = 1.0 -> logit = +5.0 -> P = 1 / (1 + exp(-5.0)) ≈ 0.9933
        p_one = platt.calibrate(1.0)
        assert 0.99 <= p_one <= 1.0

    def test_platt_extreme_logit_clamping(self) -> None:
        # Enormous slope that would overflow standard exp without clamping
        platt = PlattCalibrator(a=1000.0, b=-500.0)
        assert platt.calibrate(1.0) == 1.0
        assert platt.calibrate(0.0) == 0.0

    def test_platt_invalid_input_raises(self) -> None:
        platt = PlattCalibrator(a=2.0, b=0.0)
        with pytest.raises(InvalidCalibrationInputError):
            platt.calibrate(-0.5)
        with pytest.raises(InvalidCalibrationInputError):
            platt.calibrate(1.5)
        with pytest.raises(InvalidCalibrationInputError):
            platt.calibrate(float("nan"))


class TestIsotonicCalibratorInterpolation:
    """Tests for non-parametric Isotonic regression calibrator."""

    def test_knot_interpolation_and_clipping(self) -> None:
        x_knots = [0.0, 0.4, 0.7, 1.0]
        y_knots = [0.1, 0.3, 0.8, 0.95]
        iso = IsotonicCalibrator(x_knots=x_knots, y_knots=y_knots)

        # Exact knot match
        assert iso.calibrate(0.0) == 0.10
        assert iso.calibrate(0.4) == 0.30
        assert iso.calibrate(0.7) == 0.80
        assert iso.calibrate(1.0) == 0.95

        # Midpoint interpolation between 0.4 and 0.7 (midpoint = 0.55 -> y = 0.3 + 0.5 * 0.5 = 0.55)
        assert pytest.approx(iso.calibrate(0.55), abs=1e-3) == 0.55

    def test_empty_or_mismatched_knots_raises(self) -> None:
        with pytest.raises(DomainValidationError):
            IsotonicCalibrator(x_knots=[], y_knots=[])

        with pytest.raises(DomainValidationError):
            IsotonicCalibrator(x_knots=[0.0, 1.0], y_knots=[0.5])

    def test_non_monotonic_knots_raises(self) -> None:
        with pytest.raises(DomainValidationError, match="monotonically sorted"):
            IsotonicCalibrator(x_knots=[0.5, 0.2], y_knots=[0.2, 0.8])


class TestUnavailableCalibratorBehavior:
    """Tests verifying that unavailable calibration fails explicitly rather than fabricating confidence."""

    def test_unavailable_calibrator_properties(self) -> None:
        calibrator = UnavailableCalibrator(reason="Model training in progress")
        assert calibrator.is_fitted is False
        assert calibrator.version == "none"
        assert calibrator.calibrator_type == "unavailable"

    def test_unavailable_calibrator_raises_on_calibrate(self) -> None:
        calibrator = UnavailableCalibrator()
        with pytest.raises(CalibrationUnavailableError):
            calibrator.calibrate(0.75)


class TestUseCaseCalibrationIntegration:
    """Tests verifying EvaluateReliabilityUseCase behavior with fitted, absent, and failing calibrators."""

    @pytest.fixture
    def mock_retrieval(self) -> AsyncMock:
        mock = AsyncMock(spec=RetrieveReferenceExamplesUseCase)
        mock.execute.return_value = RetrievalResultSet(
            neighbors=[
                ReferenceNeighbor("ref-1", "APPROVE", "synthetic", "desc 1", 0.95),
                ReferenceNeighbor("ref-2", "APPROVE", "synthetic", "desc 2", 0.90),
                ReferenceNeighbor("ref-3", "APPROVE", "synthetic", "desc 3", 0.85),
            ],
            query_description="Dispute case",
            top_k=3,
            retrieval_mode="approximate_hnsw",
            execution_latency_ms=1.5,
        )
        return mock

    @pytest.mark.asyncio
    async def test_use_case_with_fitted_calibrator(
        self, mock_retrieval: AsyncMock
    ) -> None:
        calibrator = PlattCalibrator(a=4.0, b=-2.0, version="v1.2.0")
        use_case = EvaluateReliabilityUseCase(
            retrieval_use_case=mock_retrieval,
            calibrator=calibrator,
        )
        req = ReliabilityEvaluationRequest(
            tenant_id=uuid4(),
            agent_id=uuid4(),
            case_description="Valid dispute",
            proposed_decision="APPROVE",
        )
        result = await use_case.execute(req)

        assert result.is_calibrated is True
        assert result.calibrated_confidence is not None
        assert 0.0 <= result.calibrated_confidence <= 1.0
        assert result.calibration_version == "v1.2.0"

    @pytest.mark.asyncio
    async def test_use_case_without_calibrator(self, mock_retrieval: AsyncMock) -> None:
        use_case = EvaluateReliabilityUseCase(
            retrieval_use_case=mock_retrieval,
            calibrator=None,
        )
        req = ReliabilityEvaluationRequest(
            tenant_id=uuid4(),
            agent_id=uuid4(),
            case_description="Valid dispute",
            proposed_decision="APPROVE",
        )
        result = await use_case.execute(req)

        assert result.is_calibrated is False
        assert result.calibrated_confidence is None
        assert result.calibration_version is None
        # Raw score and decision must remain intact
        assert result.raw_score > 0.0
        assert result.decision in {GateDecision.PASS, GateDecision.ESCALATE}

    @pytest.mark.asyncio
    async def test_use_case_with_unavailable_calibrator_falls_back(
        self, mock_retrieval: AsyncMock
    ) -> None:
        use_case = EvaluateReliabilityUseCase(
            retrieval_use_case=mock_retrieval,
            calibrator=UnavailableCalibrator(),
        )
        req = ReliabilityEvaluationRequest(
            tenant_id=uuid4(),
            agent_id=uuid4(),
            case_description="Valid dispute",
            proposed_decision="APPROVE",
        )
        result = await use_case.execute(req)

        assert result.is_calibrated is False
        assert result.calibrated_confidence is None
