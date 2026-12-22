"""Symmetric positive-definite (SPD) manifold metrics in strict float64 precision."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

_EXPECTED_MATRIX_NDIM = 2
_TRACE_DEGENERATE_THRESHOLD = 1e-15
_EIGVAL_FLOOR_SCALE = 1e-12
_MIN_FALLBACK_SCALE = 1e-12
_MAX_TOP_GEN_EIGVALS = 16

_linalg_eigh = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]",
    torch.linalg.eigh,  # pyright: ignore[reportUnknownMemberType]
)
_linalg_eigvalsh = cast(
    "Callable[[torch.Tensor], torch.Tensor]",
    torch.linalg.eigvalsh,  # pyright: ignore[reportUnknownMemberType]
)
_linalg_cholesky_ex = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]",
    torch.linalg.cholesky_ex,  # pyright: ignore[reportUnknownMemberType]
)
_linalg_solve_triangular = cast(
    "Callable[..., torch.Tensor]",
    torch.linalg.solve_triangular,  # pyright: ignore[reportUnknownMemberType]
)
_linalg_svd = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]",
    torch.linalg.svd,  # pyright: ignore[reportUnknownMemberType]
)


@dataclass(frozen=True)
class SPDMetricsResult:
    """Intrinsic Riemannian and SPD comparison metrics between two pullback tensors."""

    msa_distance: float
    msa_similarity: float
    hilbert_distance: float
    airm_distance: float
    log_euclid_distance: float
    bures_w_distance: float
    cond_a: float
    cond_b: float
    logdet_a: float
    logdet_b: float
    eff_rank_a: float
    eff_rank_b: float
    top_gen_eigvals: tuple[float, ...]
    degenerate_flag: bool


def _validate_square_matrix(matrix: torch.Tensor, name: str = "matrix") -> int:
    if matrix.ndim != _EXPECTED_MATRIX_NDIM:
        msg = f"{name} must be a 2D tensor, got {matrix.ndim}D"
        raise ValueError(msg)
    rows, cols = matrix.shape
    if rows != cols or rows == 0:
        msg = f"{name} must be a non-empty square matrix, got shape {tuple(matrix.shape)}"
        raise ValueError(msg)
    return rows


def _frobenius_norm(tensor: torch.Tensor) -> float:
    return float(torch.sqrt(torch.sum(tensor * tensor)).item())


def regularize_spd(matrix: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, bool]:
    """Symmetrize and apply scale-preserving Tikhonov regularization in float64.

    Returns ``(G_eps, degenerate_flag)`` where
    ``G_eps = G + eps * (tr(G) / k) * I_k`` for non-degenerate matrices, or a
    strictly positive-definite identity-scaled fallback when ``tr(G) < 1e-15``
    or non-finite entries are present.
    """
    dim = _validate_square_matrix(matrix)
    if eps < 0.0 or not math.isfinite(eps):
        msg = f"eps must be finite and non-negative, got {eps}"
        raise ValueError(msg)

    sym = matrix.to(dtype=torch.float64)
    sym = 0.5 * (sym + sym.T)
    eye = torch.eye(dim, dtype=torch.float64, device=sym.device)

    is_finite = bool(torch.isfinite(sym).all().item())
    trace_val = float(torch.trace(sym).item()) if is_finite else math.nan

    if not is_finite or not math.isfinite(trace_val) or trace_val < _TRACE_DEGENERATE_THRESHOLD:
        fallback_scale = max(eps, _MIN_FALLBACK_SCALE)
        return fallback_scale * eye, True

    reg = sym + (eps * trace_val / dim) * eye
    reg = 0.5 * (reg + reg.T)
    return reg, False


def _safe_spd_eigh(
    matrix: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Compute symmetric eigendecomposition with positive floor-clamping."""
    evals, evecs = _linalg_eigh(matrix)
    max_eig = float(evals[-1].item())
    if not math.isfinite(max_eig) or max_eig <= _TRACE_DEGENERATE_THRESHOLD:
        dim = matrix.shape[0]
        fallback_val = max(eps, _MIN_FALLBACK_SCALE)
        return (
            torch.full((dim,), fallback_val, dtype=torch.float64, device=matrix.device),
            torch.eye(dim, dtype=torch.float64, device=matrix.device),
            True,
        )

    clamped = False
    if float(evals[0].item()) <= 0.0:
        floor = max(_EIGVAL_FLOOR_SCALE * max_eig, _MIN_FALLBACK_SCALE * _EIGVAL_FLOOR_SCALE)
        evals = torch.clamp(evals, min=floor)
        clamped = True

    return evals, evecs, clamped


def _cholesky_generalized_eigvals(
    a_reg: torch.Tensor,
    b_reg: torch.Tensor,
) -> torch.Tensor | None:
    """Attempt Cholesky whitening B = L L^T and symmetric eigvalsh."""
    chol, info = _linalg_cholesky_ex(b_reg)
    if int(info.item()) != 0 or not bool(torch.isfinite(chol).all().item()):
        return None

    try:
        whitened_left = _linalg_solve_triangular(chol, a_reg, upper=False)
        whitened = _linalg_solve_triangular(chol, whitened_left.T, upper=False).T
        whitened = 0.5 * (whitened + whitened.T)
        if not bool(torch.isfinite(whitened).all().item()):
            return None
        eigvals = _linalg_eigvalsh(whitened)
    except RuntimeError:
        return None

    if not bool(torch.isfinite(eigvals).all().item()) or float(eigvals[0].item()) <= 0.0:
        return None

    return eigvals


def _eigh_fallback_generalized_eigvals(
    a_reg: torch.Tensor,
    b_reg: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, bool]:
    """Solve generalized eigenproblem via symmetric eigh floor-clamping."""
    evals_b, evecs_b, deg_b = _safe_spd_eigh(b_reg, eps=eps)
    max_b = float(evals_b[-1].item())
    floor_b = _EIGVAL_FLOOR_SCALE * max_b
    clamped_b = bool(torch.any(evals_b < floor_b).item())
    evals_b_clamped = torch.clamp(evals_b, min=floor_b)
    inv_sqrt_b = (evecs_b * evals_b_clamped.rsqrt().unsqueeze(0)) @ evecs_b.T

    whitened = inv_sqrt_b @ a_reg @ inv_sqrt_b
    whitened = 0.5 * (whitened + whitened.T)
    eigvals = _linalg_eigvalsh(whitened)

    max_eig = float(eigvals[-1].item())
    if not math.isfinite(max_eig) or max_eig <= _TRACE_DEGENERATE_THRESHOLD:
        return torch.ones_like(eigvals), True

    floor_gen = _EIGVAL_FLOOR_SCALE * max_eig
    clamped_gen = float(eigvals[0].item()) <= 0.0 or bool(torch.any(eigvals < floor_gen).item())
    clamped = torch.clamp(eigvals, min=floor_gen)
    return clamped, (deg_b or clamped_b or clamped_gen)


def _solve_generalized_regularized(
    a_reg: torch.Tensor,
    b_reg: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, bool]:
    """Solve A v = lambda B v for regularized float64 SPD matrices, descending."""
    eigvals_asc = _cholesky_generalized_eigvals(a_reg, b_reg)
    degenerate = False
    if eigvals_asc is None:
        eigvals_asc, degenerate = _eigh_fallback_generalized_eigvals(a_reg, b_reg, eps=eps)

    eigvals_desc = torch.flip(eigvals_asc, dims=(0,))
    return eigvals_desc, degenerate


def generalized_eigenvalues(
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, bool]:
    """Solve ``A v = lambda B v`` in float64 returning descending positive eigenvalues.

    Attempts Cholesky whitening ``B = L L^T`` with ``torch.linalg.eigvalsh``
    first and falls back to symmetric ``eigh`` floor-clamping on ill-conditioned
    or rank-deficient inputs without raising ``LinAlgError`` or producing NaN/Inf.
    """
    dim_a = _validate_square_matrix(a, name="a")
    dim_b = _validate_square_matrix(b, name="b")
    if dim_a != dim_b:
        msg = f"Matrix shapes must match, got {tuple(a.shape)} and {tuple(b.shape)}"
        raise ValueError(msg)

    a_reg, deg_a = regularize_spd(a, eps=eps)
    b_reg, deg_b = regularize_spd(b, eps=eps)
    eigvals, deg_solve = _solve_generalized_regularized(a_reg, b_reg, eps=eps)
    return eigvals, (deg_a or deg_b or deg_solve)


def _matrix_spectral_stats(evals: torch.Tensor) -> tuple[float, float, float]:
    """Compute (condition_number, logdet, participation_ratio) from positive eigenvalues."""
    cond = float((evals[-1] / evals[0]).item())
    logdet = float(torch.sum(torch.log(evals)).item())
    sum_s = float(torch.sum(evals).item())
    sum_s_sq = float(torch.sum(evals * evals).item())
    eff_rank = (sum_s * sum_s) / sum_s_sq if sum_s_sq > 0.0 else 0.0
    return cond, logdet, eff_rank


def _bures_wasserstein_from_eigh(
    evals_a: torch.Tensor,
    evecs_a: torch.Tensor,
    evals_b: torch.Tensor,
    evecs_b: torch.Tensor,
) -> float:
    """Compute cancellation-free Bures-Wasserstein distance via Procrustes SVD.

    Uses the exact identity ``d_BW(A, B) = ||A^{1/2} - B^{1/2} V U^T||_F``
    where ``A^{1/2} B^{1/2} = U Sigma V^T``, avoiding catastrophic cancellation
    when ``A`` and ``B`` are close or identical.
    """
    sqrt_a = (evecs_a * torch.sqrt(evals_a).unsqueeze(0)) @ evecs_a.T
    sqrt_b = (evecs_b * torch.sqrt(evals_b).unsqueeze(0)) @ evecs_b.T
    u_mat, _, vh_mat = _linalg_svd(sqrt_a @ sqrt_b)
    align = vh_mat.T @ u_mat.T
    return _frobenius_norm(sqrt_a - sqrt_b @ align)


def compare_spd_metrics(
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-5,
    *,
    include_baselines: bool = True,
) -> SPDMetricsResult:
    """Compute spectral-ratio (MSA), Hilbert, AIRM, Log-Euclidean, and Bures-W metrics."""
    dim_a = _validate_square_matrix(a, name="a")
    dim_b = _validate_square_matrix(b, name="b")
    if dim_a != dim_b:
        msg = f"Matrix shapes must match, got {tuple(a.shape)} and {tuple(b.shape)}"
        raise ValueError(msg)

    a_reg, deg_a = regularize_spd(a, eps=eps)
    b_reg, deg_b = regularize_spd(b, eps=eps)
    gen_eigs, deg_solve = _solve_generalized_regularized(a_reg, b_reg, eps=eps)

    lam_max = float(gen_eigs[0].item())
    lam_min = float(gen_eigs[-1].item())
    ratio = min(max(lam_min / lam_max, 0.0), 1.0)
    msa_similarity = math.sqrt(ratio)
    msa_distance = min(max(1.0 - msa_similarity, 0.0), 1.0)
    hilbert_distance = max(0.0, math.log(lam_max / lam_min))

    evals_a, evecs_a, deg_ea = _safe_spd_eigh(a_reg, eps=eps)
    evals_b, evecs_b, deg_eb = _safe_spd_eigh(b_reg, eps=eps)

    if include_baselines:
        airm_distance = _frobenius_norm(torch.log(gen_eigs))
        log_a = (evecs_a * torch.log(evals_a).unsqueeze(0)) @ evecs_a.T
        log_b = (evecs_b * torch.log(evals_b).unsqueeze(0)) @ evecs_b.T
        log_euclid_distance = _frobenius_norm(log_a - log_b)
        bures_w_distance = _bures_wasserstein_from_eigh(evals_a, evecs_a, evals_b, evecs_b)
    else:
        airm_distance = 0.0
        log_euclid_distance = 0.0
        bures_w_distance = 0.0

    cond_a, logdet_a, eff_rank_a = _matrix_spectral_stats(evals_a)
    cond_b, logdet_b, eff_rank_b = _matrix_spectral_stats(evals_b)
    top_count = min(int(gen_eigs.numel()), _MAX_TOP_GEN_EIGVALS)
    top_eigs = tuple(float(gen_eigs[idx].item()) for idx in range(top_count))

    return SPDMetricsResult(
        msa_distance=msa_distance,
        msa_similarity=msa_similarity,
        hilbert_distance=hilbert_distance,
        airm_distance=airm_distance,
        log_euclid_distance=log_euclid_distance,
        bures_w_distance=bures_w_distance,
        cond_a=cond_a,
        cond_b=cond_b,
        logdet_a=logdet_a,
        logdet_b=logdet_b,
        eff_rank_a=eff_rank_a,
        eff_rank_b=eff_rank_b,
        top_gen_eigvals=top_eigs,
        degenerate_flag=(deg_a or deg_b or deg_solve or deg_ea or deg_eb),
    )


def aggregate_msa(
    sample_distances: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Aggregate per-sample spectral-ratio distances into ``(msa_distance, msa_similarity)``.

    Uses unweighted Monte Carlo averaging (Algorithm 2) when ``weights is None``,
    or weighted numerical cubature (Algorithm 1) when non-negative weights are provided.
    """
    if sample_distances.ndim != 1 or sample_distances.numel() == 0:
        msg = "sample_distances must be a non-empty 1D tensor"
        raise ValueError(msg)

    dists = sample_distances.to(dtype=torch.float64)
    if not bool(torch.isfinite(dists).all().item()):
        msg = "sample_distances must contain only finite values"
        raise ValueError(msg)

    if weights is None:
        raw_dist = float(dists.mean().item())
    else:
        w = weights.to(dtype=torch.float64, device=dists.device)
        if w.shape != dists.shape:
            msg = f"weights shape {tuple(w.shape)} must match sample_distances {tuple(dists.shape)}"
            raise ValueError(msg)
        if not bool(torch.isfinite(w).all().item()) or bool(torch.any(w < 0.0).item()):
            msg = "weights must be finite and non-negative"
            raise ValueError(msg)
        weight_sum = float(w.sum().item())
        if weight_sum <= 0.0:
            msg = "weights must sum to a strictly positive value"
            raise ValueError(msg)
        raw_dist = float((torch.sum(w * dists) / weight_sum).item())

    msa_distance = min(max(raw_dist, 0.0), 1.0)
    msa_similarity = 1.0 - msa_distance
    return msa_distance, msa_similarity
