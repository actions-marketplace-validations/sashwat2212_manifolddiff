"""GPU and reference kernels for ManifoldDiff."""

from __future__ import annotations

from manifolddiff.kernels.fisher_rao_triton import (
    FisherRaoBackend,
    fisher_rao_pullback,
    fisher_rao_reference,
    is_triton_available,
)

__all__ = [
    "FisherRaoBackend",
    "fisher_rao_pullback",
    "fisher_rao_reference",
    "is_triton_available",
]
