"""Pullback metric engines and 3-tier AD dispatcher for ManifoldDiff."""

from __future__ import annotations

from manifolddiff.engines.continuous import (
    BasisMethod,
    LayerActivationCapture,
    SimpleLinearSSM,
    build_tangent_basis,
    compute_continuous_pullback,
    extract_sequence_pullback,
)
from manifolddiff.engines.dispatcher import (
    ADBackendName,
    CentralFDBackend,
    ExactDualJVPBackend,
    LocalVJPBackend,
    TangentResult,
    compute_tangents,
    select_ad_backend,
)
from manifolddiff.engines.statistical import compute_statistical_pullback

__all__ = [
    "ADBackendName",
    "BasisMethod",
    "CentralFDBackend",
    "ExactDualJVPBackend",
    "LayerActivationCapture",
    "LocalVJPBackend",
    "SimpleLinearSSM",
    "TangentResult",
    "build_tangent_basis",
    "compute_continuous_pullback",
    "compute_statistical_pullback",
    "compute_tangents",
    "extract_sequence_pullback",
    "select_ad_backend",
]
