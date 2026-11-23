"""Comprehensive unit tests for reliability scoring components and decision policy.

Covers:
- Agreement calculation (unweighted, similarity-weighted, boundary cases, empty/invalid inputs).
- Density factor calculation (cohort similarity distribution, peak blending, floor clamping).
- Coverage factor calculation (sample size penalty, clarity penalty, conflict weighting).
- Combined reliability score ($R = A \times D \times C$, multiplicative veto property, boundary values).
- Decision policy 6-stage hierarchy (cold start, coverage floor, density floor, contrastive veto, agreement floor, threshold check).
"""

from __future__ import annotations

import pytest

from arda_reliability_service.domain.exceptions import (
    InvalidProposedDecisionError,
)
from arda_reliability_service.domain.scoring_engine import (
    ReliabilityDecisionEngine,
    ReliabilityScoringEngine,
)
from arda_reliability_service.domain.value_objects import (
    EvaluationReasonCode,
    GateDecision,
    ReferenceNeighbor,
    ReliabilityScore,
    ScoringConfig,
)


def _make_neighbor(
    example_id: str,
    label: str,
    similarity: float,
    case_desc: str = "Test dispute case description",
) -> ReferenceNeighbor:
    """Helper to construct deterministic ReferenceNeighbor."""
    return ReferenceNeighbor(
        example_id=example_id,
        label=label,
        source="synthetic",
        case_description=case_desc,
        similarity_score=similarity,
    )


class TestAgreementCalculationComprehensive:
    """Detailed unit tests for agreement calculation."""

    @pytest.fixture
    def engine(self) -> ReliabilityScoringEngine:
        return ReliabilityScoringEngine()

    @pytest.fixture
    def config(self) -> ScoringConfig:
        return ScoringConfig()

    def test_unanimous_agreement_returns_one(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.98),
            _make_neighbor("ref-2", "APPROVE", 0.92),
            _make_neighbor("ref-3", "APPROVE", 0.88),
        ]
        score = engine.calculate_agreement(neighbors, "APPROVE", config)
        assert score == 1.0

    def test_unanimous_conflict_returns_zero(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        neighbors = [
            _make_neighbor("ref-1", "REJECT", 0.98),
            _make_neighbor("ref-2", "REJECT", 0.92),
            _make_neighbor("ref-3", "REJECT", 0.88),
        ]
        score = engine.calculate_agreement(neighbors, "APPROVE", config)
        assert score == 0.0

    def test_empty_neighbors_returns_zero(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        assert engine.calculate_agreement([], "APPROVE", config) == 0.0

    def test_similarity_weighted_vs_unweighted(
        self, engine: ReliabilityScoringEngine
    ) -> None:
        # 1 APPROVE at 0.90, 2 REJECT at 0.70
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.90),
            _make_neighbor("ref-2", "REJECT", 0.70),
            _make_neighbor("ref-3", "REJECT", 0.70),
        ]
        # Unweighted: 1 / 3 = 0.3333
        cfg_unweighted = ScoringConfig(weighting_strategy="unweighted")
        score_unweighted = engine.calculate_agreement(
            neighbors, "APPROVE", cfg_unweighted
        )
        assert pytest.approx(score_unweighted, abs=1e-4) == 1.0 / 3.0

        # Weighted: 0.90 / (0.90 + 0.70 + 0.70) = 0.90 / 2.30 ≈ 0.3913
        cfg_weighted = ScoringConfig(weighting_strategy="similarity_weighted")
        score_weighted = engine.calculate_agreement(neighbors, "APPROVE", cfg_weighted)
        expected_weighted = 0.90 / (0.90 + 0.70 + 0.70)
        assert pytest.approx(score_weighted, abs=1e-4) == expected_weighted
        assert score_weighted > score_unweighted

    @pytest.mark.parametrize(
        "label,proposed,expected",
        [
            ("APPROVE", "APPROVE", 1.0),
            ("REJECT", "APPROVE", 0.0),
            ("APPROVE", "REJECT", 0.0),
            ("REJECT", "REJECT", 1.0),
        ],
    )
    def test_single_neighbor_agreement_symmetry(
        self,
        engine: ReliabilityScoringEngine,
        config: ScoringConfig,
        label: str,
        proposed: str,
        expected: float,
    ) -> None:
        neighbors = [_make_neighbor("ref-1", label, 0.90)]
        assert engine.calculate_agreement(neighbors, proposed, config) == expected

    def test_invalid_proposed_decision_raises(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        neighbors = [_make_neighbor("ref-1", "APPROVE", 0.90)]
        with pytest.raises(InvalidProposedDecisionError):
            engine.calculate_agreement(neighbors, "INVALID_ACTION", config)


class TestDensityCalculationComprehensive:
    """Detailed unit tests for density calculation."""

    @pytest.fixture
    def engine(self) -> ReliabilityScoringEngine:
        return ReliabilityScoringEngine()

    @pytest.fixture
    def config(self) -> ScoringConfig:
        return ScoringConfig(
            min_similarity_threshold=0.70,
            density_peak_weight=0.50,
        )

    def test_empty_neighbors_returns_zero(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        assert engine.calculate_density([], config) == 0.0

    def test_all_below_similarity_floor_returns_zero(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.69),
            _make_neighbor("ref-2", "APPROVE", 0.65),
            _make_neighbor("ref-3", "APPROVE", 0.50),
        ]
        assert engine.calculate_density(neighbors, config) == 0.0

    def test_perfect_similarity_density(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        # All neighbors at 1.0 similarity -> normalized = (1.0 - 0.70)/(1.0 - 0.70) = 1.0
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 1.0),
            _make_neighbor("ref-2", "APPROVE", 1.0),
            _make_neighbor("ref-3", "APPROVE", 1.0),
        ]
        density = engine.calculate_density(neighbors, config)
        assert pytest.approx(density, abs=1e-4) == 1.0

    def test_density_mathematical_blending(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        # Floor s_min = 0.70, range = 0.30
        # s1 = 1.00 -> r1 = (1.00 - 0.70) / 0.30 = 1.0
        # s2 = 0.85 -> r2 = (0.85 - 0.70) / 0.30 = 0.5
        # s3 = 0.70 -> r3 = (0.70 - 0.70) / 0.30 = 0.0
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 1.00),
            _make_neighbor("ref-2", "APPROVE", 0.85),
            _make_neighbor("ref-3", "APPROVE", 0.70),
        ]
        # r_top = 1.0
        # r_mean = (1.0 + 0.5 + 0.0) / 3 = 0.5
        # density = 0.5 * r_top + 0.5 * r_mean = 0.5 * 1.0 + 0.5 * 0.5 = 0.75
        density = engine.calculate_density(neighbors, config)
        assert pytest.approx(density, abs=1e-4) == 0.75

    @pytest.mark.parametrize(
        "sim_scores,expected_density",
        [
            ([0.85, 0.85, 0.85], 0.50),  # (0.85 - 0.70)/0.30 = 0.50
            ([0.70, 0.70, 0.70], 0.00),  # at floor -> 0.0
            (
                [0.925, 0.775],
                0.4167,
            ),  # r_top = 0.75, r2 = 0.25, mean = 0.50, blend = 0.625, q = 2/3 -> 0.4167
        ],
    )
    def test_density_cohort_variations(
        self,
        engine: ReliabilityScoringEngine,
        config: ScoringConfig,
        sim_scores: list[float],
        expected_density: float,
    ) -> None:
        neighbors = [
            _make_neighbor(f"ref-{i}", "APPROVE", s) for i, s in enumerate(sim_scores)
        ]
        assert (
            pytest.approx(engine.calculate_density(neighbors, config), abs=1e-4)
            == expected_density
        )


class TestCoverageCalculationComprehensive:
    """Detailed unit tests for coverage factor calculation."""

    @pytest.fixture
    def engine(self) -> ReliabilityScoringEngine:
        return ReliabilityScoringEngine()

    @pytest.fixture
    def config(self) -> ScoringConfig:
        return ScoringConfig(
            min_neighbor_count=3,
            min_similarity_threshold=0.70,
            conflict_penalty_weight=0.50,
        )

    def test_empty_evidence_zero_coverage(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        assert engine.calculate_coverage([], "APPROVE", config) == 0.0

    def test_sample_size_penalty(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        # 1 neighbor out of min 3 -> ratio = 1/3, clarity = 1.0 -> coverage = 1/3 ≈ 0.3333
        neighbors = [_make_neighbor("ref-1", "APPROVE", 0.90)]
        coverage = engine.calculate_coverage(neighbors, "APPROVE", config)
        assert pytest.approx(coverage, abs=1e-4) == 1.0 / 3.0

        # 2 neighbors -> ratio = 2/3 ≈ 0.6667
        neighbors_2 = [
            _make_neighbor("ref-1", "APPROVE", 0.90),
            _make_neighbor("ref-2", "APPROVE", 0.85),
        ]
        assert (
            pytest.approx(
                engine.calculate_coverage(neighbors_2, "APPROVE", config), abs=1e-4
            )
            == 2.0 / 3.0
        )

    def test_conflict_clarity_penalty(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        # 3 neighbors: 2 APPROVE, 1 REJECT
        # adequacy = 3 / 3 = 1.0, relevance_ratio = 3 / 3 = 1.0
        # conflict_rate = (2.0 * min(2, 1)) / 3 = 2 / 3
        # clarity = 1.0 - (0.50 * (2 / 3)) = 1.0 - 0.3333 = 0.6667
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.90),
            _make_neighbor("ref-2", "APPROVE", 0.85),
            _make_neighbor("ref-3", "REJECT", 0.80),
        ]
        coverage = engine.calculate_coverage(neighbors, "APPROVE", config)
        expected = 1.0 * (1.0 - 0.50 * (2.0 / 3.0))
        assert pytest.approx(coverage, abs=1e-4) == expected

    def test_weak_neighbors_below_similarity_floor_ignored(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        # 3 neighbors, but all below 0.70 floor -> relevant_count = 0 -> coverage = 0.0
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.65),
            _make_neighbor("ref-2", "APPROVE", 0.60),
            _make_neighbor("ref-3", "APPROVE", 0.55),
        ]
        assert engine.calculate_coverage(neighbors, "APPROVE", config) == 0.0


class TestMultiplicativeVetoScoreAggregation:
    """Tests that Combined Reliability Score satisfies the strict multiplicative veto property:
    R = Agreement * Density * Coverage.
    """

    @pytest.fixture
    def engine(self) -> ReliabilityScoringEngine:
        return ReliabilityScoringEngine()

    @pytest.fixture
    def config(self) -> ScoringConfig:
        return ScoringConfig()

    def test_zero_agreement_vetoes_total_score(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        # High density, full coverage, but 100% conflicting evidence -> R must be exactly 0.0
        neighbors = [
            _make_neighbor("ref-1", "REJECT", 0.99),
            _make_neighbor("ref-2", "REJECT", 0.95),
            _make_neighbor("ref-3", "REJECT", 0.92),
        ]
        score = engine.calculate_score(neighbors, "APPROVE", config)
        assert score.agreement == 0.0
        assert score.raw_score == 0.0

    def test_zero_density_vetoes_total_score(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        # All below similarity floor -> density = 0.0 -> R must be 0.0
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.50),
            _make_neighbor("ref-2", "APPROVE", 0.45),
            _make_neighbor("ref-3", "APPROVE", 0.40),
        ]
        score = engine.calculate_score(neighbors, "APPROVE", config)
        assert score.density_factor == 0.0
        assert score.raw_score == 0.0

    def test_zero_coverage_vetoes_total_score(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        # Empty evidence -> coverage = 0.0 -> R must be 0.0
        score = engine.calculate_score([], "APPROVE", config)
        assert score.coverage_factor == 0.0
        assert score.raw_score == 0.0

    def test_deterministic_multiplication(
        self, engine: ReliabilityScoringEngine, config: ScoringConfig
    ) -> None:
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.95),
            _make_neighbor("ref-2", "APPROVE", 0.85),
            _make_neighbor("ref-3", "APPROVE", 0.80),
        ]
        score = engine.calculate_score(neighbors, "APPROVE", config)
        assert score.raw_score == pytest.approx(
            score.agreement * score.density_factor * score.coverage_factor, abs=1e-4
        )
        assert 0.0 <= score.raw_score <= 1.0


class TestDecisionEngineHierarchy:
    """Verifies the 6-stage operational gate decision hierarchy."""

    @pytest.fixture
    def decision_engine(self) -> ReliabilityDecisionEngine:
        return ReliabilityDecisionEngine()

    @pytest.fixture
    def config(self) -> ScoringConfig:
        return ScoringConfig(
            min_neighbor_count=3,
            min_similarity_threshold=0.70,
            min_coverage_threshold=0.50,
            min_density_threshold=0.40,
            min_agreement_threshold=0.60,
            min_reliability_threshold=0.65,
            conflict_veto_similarity=0.95,
        )

    def test_stage_1_cold_start(
        self, decision_engine: ReliabilityDecisionEngine, config: ScoringConfig
    ) -> None:
        # Only 2 relevant neighbors when min_neighbor_count=3
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.90),
            _make_neighbor("ref-2", "APPROVE", 0.85),
        ]
        score = ReliabilityScore(
            agreement=1.0, density_factor=0.8, coverage_factor=0.6, raw_score=0.48
        )
        decision, code, reason = decision_engine.evaluate(
            score, neighbors, "APPROVE", config
        )
        assert decision == GateDecision.ESCALATE
        assert code == EvaluationReasonCode.COLD_START_INSUFFICIENT_EVIDENCE.value
        assert len(reason) > 0

    def test_stage_2_coverage_floor(
        self, decision_engine: ReliabilityDecisionEngine, config: ScoringConfig
    ) -> None:
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.90),
            _make_neighbor("ref-2", "APPROVE", 0.85),
            _make_neighbor("ref-3", "APPROVE", 0.80),
        ]
        # Coverage factor 0.35 < min_coverage_threshold 0.50
        score = ReliabilityScore(
            agreement=1.0, density_factor=0.8, coverage_factor=0.35, raw_score=0.28
        )
        decision, code, reason = decision_engine.evaluate(
            score, neighbors, "APPROVE", config
        )
        assert decision == GateDecision.ESCALATE
        assert code == EvaluationReasonCode.INSUFFICIENT_COVERAGE.value
        assert len(reason) > 0

    def test_stage_3_density_floor(
        self, decision_engine: ReliabilityDecisionEngine, config: ScoringConfig
    ) -> None:
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.90),
            _make_neighbor("ref-2", "APPROVE", 0.85),
            _make_neighbor("ref-3", "APPROVE", 0.80),
        ]
        # Density factor 0.30 < min_density_threshold 0.40
        score = ReliabilityScore(
            agreement=1.0, density_factor=0.30, coverage_factor=0.8, raw_score=0.24
        )
        decision, code, reason = decision_engine.evaluate(
            score, neighbors, "APPROVE", config
        )
        assert decision == GateDecision.ESCALATE
        assert code == EvaluationReasonCode.WEAK_EVIDENCE_DENSITY.value
        assert len(reason) > 0

    def test_stage_4_contrastive_veto(
        self, decision_engine: ReliabilityDecisionEngine, config: ScoringConfig
    ) -> None:
        # A conflicting neighbor at 0.96 >= conflict_veto_similarity 0.95
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.98),
            _make_neighbor("ref-2", "APPROVE", 0.97),
            _make_neighbor("ref-3", "REJECT", 0.96),
        ]
        score = ReliabilityScore(
            agreement=0.67, density_factor=0.85, coverage_factor=0.85, raw_score=0.48
        )
        decision, code, reason = decision_engine.evaluate(
            score, neighbors, "APPROVE", config
        )
        assert decision == GateDecision.ESCALATE
        assert code == EvaluationReasonCode.HIGH_SIMILARITY_CONFLICT.value
        assert len(reason) > 0

    def test_stage_5_agreement_floor(
        self, decision_engine: ReliabilityDecisionEngine, config: ScoringConfig
    ) -> None:
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.85),
            _make_neighbor("ref-2", "REJECT", 0.80),
            _make_neighbor("ref-3", "REJECT", 0.75),
        ]
        # Agreement 0.50 < min_agreement_threshold 0.60
        score = ReliabilityScore(
            agreement=0.50, density_factor=0.60, coverage_factor=0.70, raw_score=0.21
        )
        decision, code, reason = decision_engine.evaluate(
            score, neighbors, "APPROVE", config
        )
        assert decision == GateDecision.ESCALATE
        assert code == EvaluationReasonCode.CONFLICTING_EVIDENCE.value
        assert len(reason) > 0

    def test_stage_6_score_below_threshold(
        self, decision_engine: ReliabilityDecisionEngine, config: ScoringConfig
    ) -> None:
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.80),
            _make_neighbor("ref-2", "APPROVE", 0.75),
            _make_neighbor("ref-3", "APPROVE", 0.72),
        ]
        # Agreement 1.0, density 0.45, coverage 0.80 -> raw_score = 0.36 < min_reliability_threshold 0.65
        score = ReliabilityScore(
            agreement=1.0, density_factor=0.45, coverage_factor=0.80, raw_score=0.36
        )
        decision, code, reason = decision_engine.evaluate(
            score, neighbors, "APPROVE", config
        )
        assert decision == GateDecision.ESCALATE
        assert code == EvaluationReasonCode.SCORE_BELOW_THRESHOLD.value
        assert len(reason) > 0

    def test_all_stages_pass(
        self, decision_engine: ReliabilityDecisionEngine, config: ScoringConfig
    ) -> None:
        neighbors = [
            _make_neighbor("ref-1", "APPROVE", 0.95),
            _make_neighbor("ref-2", "APPROVE", 0.90),
            _make_neighbor("ref-3", "APPROVE", 0.85),
        ]
        score = ReliabilityScore(
            agreement=1.0, density_factor=0.80, coverage_factor=1.0, raw_score=0.80
        )
        decision, code, reason = decision_engine.evaluate(
            score, neighbors, "APPROVE", config
        )
        assert decision == GateDecision.PASS
        assert code == EvaluationReasonCode.RELIABILITY_THRESHOLD_MET.value
        assert len(reason) > 0
