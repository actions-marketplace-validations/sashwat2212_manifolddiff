"""SPD manifold metrics, extrinsic baselines, and bootstrap uncertainty estimators."""

from __future__ import annotations

from manifolddiff.metrics.baselines import (
    divergence_gap,
    linear_cka,
    rbf_cka,
    rsa_similarity,
)
from manifolddiff.metrics.bootstrap import bootstrap_ci
from manifolddiff.metrics.spd import (
    SPDMetricsResult,
    aggregate_msa,
    compare_spd_metrics,
    generalized_eigenvalues,
    regularize_spd,
)

__all__ = [
    "SPDMetricsResult",
    "aggregate_msa",
    "bootstrap_ci",
    "compare_spd_metrics",
    "divergence_gap",
    "generalized_eigenvalues",
    "linear_cka",
    "rbf_cka",
    "regularize_spd",
    "rsa_similarity",
]
