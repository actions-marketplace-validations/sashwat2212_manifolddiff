"""Extrinsic representation similarity baselines (Linear CKA, RBF CKA, RSA) in float64."""

from __future__ import annotations

import math
from typing import Literal

import torch

_EXPECTED_NDIM = 2
_MIN_SAMPLES = 2
_NORM_EPS = 1e-15


def _validate_representations(
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != _EXPECTED_NDIM or y.ndim != _EXPECTED_NDIM:
        msg = f"x and y must be 2D tensors, got {x.ndim}D and {y.ndim}D"
        raise ValueError(msg)
    if x.shape[0] != y.shape[0]:
        msg = f"x and y must have the same number of samples, got {x.shape[0]} and {y.shape[0]}"
        raise ValueError(msg)
    if x.shape[0] < _MIN_SAMPLES:
        msg = f"At least {_MIN_SAMPLES} samples are required, got {x.shape[0]}"
        raise ValueError(msg)
    return x.to(dtype=torch.float64), y.to(dtype=torch.float64)


def _frobenius_norm(tensor: torch.Tensor) -> float:
    return float(torch.sqrt(torch.sum(tensor * tensor)).item())


def _double_center_gram(gram: torch.Tensor) -> torch.Tensor:
    row_mean = gram.mean(dim=1, keepdim=True)
    col_mean = gram.mean(dim=0, keepdim=True)
    grand_mean = gram.mean()
    return gram - row_mean - col_mean + grand_mean


def _centered_gram_cosine(kc: torch.Tensor, lc: torch.Tensor) -> float:
    norm_k = _frobenius_norm(kc)
    norm_l = _frobenius_norm(lc)
    if norm_k <= _NORM_EPS or norm_l <= _NORM_EPS:
        return 0.0
    score = float((torch.sum(kc * lc) / (norm_k * norm_l)).item())
    return min(max(score, 0.0), 1.0)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute Linear CKA via double-centered Gram Frobenius cosine in float64."""
    xf, yf = _validate_representations(x, y)
    xc = xf - xf.mean(dim=0, keepdim=True)
    yc = yf - yf.mean(dim=0, keepdim=True)
    kc = _double_center_gram(xc @ xc.T)
    lc = _double_center_gram(yc @ yc.T)
    return _centered_gram_cosine(kc, lc)


def _rbf_gram(reps: torch.Tensor, sigma: float | None) -> torch.Tensor:
    dists = torch.cdist(reps, reps, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    if sigma is None:
        n_samples = reps.shape[0]
        triu_idx = torch.triu_indices(n_samples, n_samples, offset=1, device=reps.device)
        pair_dists = dists[triu_idx[0], triu_idx[1]]
        bandwidth = float(torch.median(pair_dists).item())
        if bandwidth <= _NORM_EPS:
            return torch.ones((n_samples, n_samples), dtype=torch.float64, device=reps.device)
    else:
        bandwidth = sigma

    return torch.exp(-(dists * dists) / (2.0 * bandwidth * bandwidth))


def rbf_cka(x: torch.Tensor, y: torch.Tensor, sigma: float | None = None) -> float:
    """Compute RBF Kernel CKA in float64 using median heuristic when ``sigma is None``."""
    if sigma is not None and (not math.isfinite(sigma) or sigma <= 0.0):
        msg = f"sigma must be strictly positive and finite, got {sigma}"
        raise ValueError(msg)

    xf, yf = _validate_representations(x, y)
    kc = _double_center_gram(_rbf_gram(xf, sigma=sigma))
    lc = _double_center_gram(_rbf_gram(yf, sigma=sigma))
    return _centered_gram_cosine(kc, lc)


def _pearson_corr_1d(u: torch.Tensor, v: torch.Tensor) -> float:
    uc = u - u.mean()
    vc = v - v.mean()
    norm_u = _frobenius_norm(uc)
    norm_v = _frobenius_norm(vc)
    if norm_u <= _NORM_EPS or norm_v <= _NORM_EPS:
        return 0.0
    corr = float((torch.dot(uc, vc) / (norm_u * norm_v)).item())
    return min(max(corr, -1.0), 1.0)


def _average_ranks_1d(values: torch.Tensor) -> torch.Tensor:
    """Assign 0-based average ranks to a 1D float64 tensor with exact tie handling."""
    n = int(values.numel())
    sorted_vals, order = torch.sort(values)
    is_new = torch.ones(n, dtype=torch.bool, device=values.device)
    if n > 1:
        is_new[1:] = sorted_vals[1:] != sorted_vals[:-1]
    group_starts = torch.nonzero(is_new, as_tuple=False).squeeze(1)
    last_idx = torch.tensor([n - 1], dtype=group_starts.dtype, device=values.device)
    group_ends = torch.cat([group_starts[1:] - 1, last_idx])
    avg_ranks = 0.5 * (group_starts.to(torch.float64) + group_ends.to(torch.float64))
    group_ids = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
    ranks = torch.empty(n, dtype=torch.float64, device=values.device)
    ranks[order] = avg_ranks[group_ids]
    return ranks


def rsa_similarity(
    x: torch.Tensor,
    y: torch.Tensor,
    method: Literal["pearson", "spearman"] = "spearman",
) -> float:
    """Compute RSA correlation between flattened centered sample covariance matrices."""
    if method not in ("pearson", "spearman"):
        msg = f"method must be 'pearson' or 'spearman', got {method!r}"
        raise ValueError(msg)

    xf, yf = _validate_representations(x, y)
    n_samples = xf.shape[0]
    xc = xf - xf.mean(dim=0, keepdim=True)
    yc = yf - yf.mean(dim=0, keepdim=True)
    cov_x = (xc @ xc.T) / float(n_samples - 1)
    cov_y = (yc @ yc.T) / float(n_samples - 1)

    flat_x = cov_x.reshape(-1)
    flat_y = cov_y.reshape(-1)

    if method == "pearson":
        return _pearson_corr_1d(flat_x, flat_y)

    return _pearson_corr_1d(_average_ranks_1d(flat_x), _average_ranks_1d(flat_y))


def divergence_gap(cka_val: float, msa_sim: float) -> float:
    """Return the CKA-vs-MSA divergence gap ``cka_val - msa_sim``."""
    return float(cka_val - msa_sim)
