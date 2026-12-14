"""Deterministic bootstrap confidence intervals for per-sample metric estimates."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

_MAX_VECTORIZED_ELEMENTS = 10_000_000


def _to_1d_float64_cpu(values: Sequence[float] | torch.Tensor) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            msg = f"values tensor must be 1D, got {values.ndim}D"
            raise ValueError(msg)
        data = values.detach().to(device="cpu", dtype=torch.float64)
    else:
        data = torch.tensor(list(values), dtype=torch.float64)

    if data.numel() == 0:
        msg = "values must be non-empty"
        raise ValueError(msg)
    if not bool(torch.isfinite(data).all().item()):
        msg = "values must contain only finite numbers"
        raise ValueError(msg)
    return data


def bootstrap_ci(
    values: Sequence[float] | torch.Tensor,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a deterministic percentile bootstrap confidence interval for the mean."""
    if n_resamples < 1:
        msg = f"n_resamples must be >= 1, got {n_resamples}"
        raise ValueError(msg)
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        msg = f"alpha must be strictly between 0 and 1, got {alpha}"
        raise ValueError(msg)

    data = _to_1d_float64_cpu(values)
    n_samples = int(data.numel())
    if n_samples == 1:
        single = float(data[0].item())
        return single, single

    generator = torch.Generator(device="cpu").manual_seed(seed)

    if n_resamples * n_samples <= _MAX_VECTORIZED_ELEMENTS:
        indices = torch.randint(0, n_samples, (n_resamples, n_samples), generator=generator)
        resample_means = data[indices].mean(dim=1)
    else:
        chunk_size = max(1, _MAX_VECTORIZED_ELEMENTS // n_samples)
        chunks: list[torch.Tensor] = []
        remaining = n_resamples
        while remaining > 0:
            batch = min(chunk_size, remaining)
            indices = torch.randint(0, n_samples, (batch, n_samples), generator=generator)
            chunks.append(data[indices].mean(dim=1))
            remaining -= batch
        resample_means = torch.cat(chunks, dim=0)

    probs = torch.tensor([alpha / 2.0, 1.0 - alpha / 2.0], dtype=torch.float64)
    quantiles = torch.quantile(resample_means, probs)
    ci_low = float(quantiles[0].item())
    ci_high = float(quantiles[1].item())
    return ci_low, ci_high
