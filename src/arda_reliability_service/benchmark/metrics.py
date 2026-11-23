"""Metric computation for ANN retrieval benchmarking."""

from __future__ import annotations

import numpy as np


def calculate_recall_at_k(
    ann_results: list[str],
    exact_results: list[str],
    k: int,
) -> float:
    """Calculate Recall@K: fraction of exact top-K nearest neighbors retrieved by ANN.

    Formula:
        Recall@K = |ANN[:K] ∩ Exact[:K]| / K

    Parameters:
        ann_results: List of example IDs returned by ANN search, ordered by distance asc.
        exact_results: List of example IDs returned by exact search, ordered by distance asc.
        k: The cutoff rank K.

    Returns:
        Float value between 0.0 and 1.0 representing recall fraction.
    """
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")

    # Slice top-K candidates
    ann_k = set(ann_results[:k])
    exact_k = set(exact_results[:k])

    if not exact_k:
        return 1.0 if not ann_k else 0.0

    intersection = ann_k.intersection(exact_k)
    return len(intersection) / float(k)


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute comprehensive latency statistics from raw latency observations in milliseconds."""
    if not latencies_ms:
        return {
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0,
        }

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
        "std": round(float(np.std(arr)), 3),
    }


def compute_qps(total_queries: int, duration_seconds: float) -> float:
    """Calculate Queries Per Second (QPS)."""
    if duration_seconds <= 0:
        return 0.0
    return round(float(total_queries) / duration_seconds, 2)
