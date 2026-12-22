"""Vocabulary-chunked fused Fisher-Rao pullback metric (PyTorch reference + lazy Triton CUDA)."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Literal, Protocol, cast

import torch

FisherRaoBackend = Literal["auto", "triton", "torch"]

_TRITON_MAX_BLOCK_K = 128
_TRITON_MIN_BLOCK_K = 16
_TRITON_TILE_V = 128
_MIN_DENOM = 1e-30


class _TritonLauncher(Protocol):
    """Callable grid launcher returned by ``triton.jit(fn)[grid]``."""

    def __call__(self, *args: object, **kwargs: object) -> object: ...


class _TritonCompiledKernel(Protocol):
    """Compiled Triton JIT function supporting ``kernel[grid](...)`` dispatch."""

    def __getitem__(self, grid: tuple[int, ...]) -> _TritonLauncher: ...


_compiled_triton_kernel: _TritonCompiledKernel | None = None


def is_triton_available() -> bool:
    """Return ``True`` when Triton is installed and a CUDA device is available."""
    return bool(torch.cuda.is_available() and importlib.util.find_spec("triton") is not None)


def _get_compiled_triton_kernel() -> _TritonCompiledKernel:
    """Lazily import the compiled Triton GPU DSL kernel on first CUDA use."""
    global _compiled_triton_kernel  # noqa: PLW0603
    if _compiled_triton_kernel is None:
        kernel_mod = importlib.import_module("manifolddiff.kernels._triton_kernel")
        _compiled_triton_kernel = cast("_TritonCompiledKernel", kernel_mod.fisher_rao_tile_kernel)
    return _compiled_triton_kernel


def _validate_inputs(
    hidden: torch.Tensor,
    tangents: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    chunk_size: int,
) -> tuple[int, int, int, int]:
    """Validate tensor shapes and return ``(batch_size, d_model, vocab_size, k)``."""
    if chunk_size <= 0:
        msg = f"chunk_size must be positive, got {chunk_size}."
        raise ValueError(msg)
    if hidden.ndim != 2:  # noqa: PLR2004
        msg = f"hidden must have shape (B, d), got {tuple(hidden.shape)}."
        raise ValueError(msg)
    if tangents.ndim != 3:  # noqa: PLR2004
        msg = f"tangents must have shape (B, d, k), got {tuple(tangents.shape)}."
        raise ValueError(msg)
    if lm_head_weight.ndim != 2:  # noqa: PLR2004
        msg = f"lm_head_weight must have shape (V, d), got {tuple(lm_head_weight.shape)}."
        raise ValueError(msg)

    batch_size, d_model = int(hidden.shape[0]), int(hidden.shape[1])
    vocab_size, weight_d = int(lm_head_weight.shape[0]), int(lm_head_weight.shape[1])
    k_dim = int(tangents.shape[2])

    if int(tangents.shape[0]) != batch_size or int(tangents.shape[1]) != d_model:
        msg = (
            f"tangents shape {tuple(tangents.shape)} does not match "
            f"hidden shape ({batch_size}, {d_model})."
        )
        raise ValueError(msg)
    if weight_d != d_model:
        msg = f"lm_head_weight second dim ({weight_d}) must match hidden dim ({d_model})."
        raise ValueError(msg)
    if k_dim <= 0 or vocab_size <= 0:
        msg = f"vocab_size ({vocab_size}) and probes k ({k_dim}) must be positive."
        raise ValueError(msg)
    if lm_head_bias is not None and (
        lm_head_bias.ndim != 1 or int(lm_head_bias.shape[0]) != vocab_size
    ):
        msg = f"lm_head_bias must have shape ({vocab_size},), got {tuple(lm_head_bias.shape)}."
        raise ValueError(msg)

    return batch_size, d_model, vocab_size, k_dim


def _finalize_covariance_fp64(
    running_l: torch.Tensor,
    running_mu: torch.Tensor,
    running_second: torch.Tensor,
) -> torch.Tensor:
    """Compute symmetrized ``G_FR = (S / l) - mu @ mu^T`` in ``torch.float64``."""
    inv_l = 1.0 / running_l.to(torch.float64).clamp_min(_MIN_DENOM)
    mu = running_mu.to(torch.float64) * inv_l.unsqueeze(-1)
    second = running_second.to(torch.float64) * inv_l.unsqueeze(-1).unsqueeze(-1)
    metric = second - torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(-2))
    return 0.5 * (metric + metric.transpose(-1, -2))


def fisher_rao_reference(
    hidden: torch.Tensor,
    tangents: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Compute exact vocabulary-chunked Fisher-Rao pullback metric in pure PyTorch.

    Streams vocabulary tiles of size ``chunk_size`` with online log-sum-exp softmax and
    Chan's centered ``torch.float64`` covariance accumulation so ``(B, V, k)`` is never
    materialized in memory and peaked logits never suffer catastrophic cancellation.

    Args:
        hidden: Hidden representation tensor of shape ``(B, d)``.
        tangents: Hidden tangent tensor of shape ``(B, d, k)``.
        lm_head_weight: Unembedding projection matrix of shape ``(V, d)``.
        lm_head_bias: Optional unembedding bias vector of shape ``(V,)``.
        chunk_size: Vocabulary streaming tile size (default ``4096``).

    Returns:
        Symmetrized Fisher-Rao pullback metric tensor of shape ``(B, k, k)`` in
        ``torch.float64``.

    """
    batch_size, _, vocab_size, k_dim = _validate_inputs(
        hidden,
        tangents,
        lm_head_weight,
        lm_head_bias,
        chunk_size,
    )

    device = hidden.device
    matmul_dtype = (
        torch.float64
        if torch.float64 in {hidden.dtype, tangents.dtype, lm_head_weight.dtype}
        else torch.float32
    )
    with torch.no_grad():
        h_mat = hidden.detach().to(device=device, dtype=matmul_dtype)
        t_mat = tangents.detach().to(device=device, dtype=matmul_dtype)

        running_max = torch.full((batch_size,), float("-inf"), device=device, dtype=torch.float64)
        running_l = torch.zeros((batch_size,), device=device, dtype=torch.float64)
        running_mu = torch.zeros((batch_size, k_dim), device=device, dtype=torch.float64)
        running_cov = torch.zeros(
            (batch_size, k_dim, k_dim),
            device=device,
            dtype=torch.float64,
        )

        for v_start in range(0, vocab_size, chunk_size):
            v_end = min(v_start + chunk_size, vocab_size)
            w_tile = lm_head_weight[v_start:v_end].detach().to(device=device, dtype=matmul_dtype)

            z_tile = torch.matmul(h_mat, w_tile.transpose(0, 1))
            if lm_head_bias is not None:
                bias_tile = (
                    lm_head_bias[v_start:v_end].detach().to(device=device, dtype=matmul_dtype)
                )
                z_tile = z_tile + bias_tile.unsqueeze(0)

            dz_tile = torch.matmul(w_tile.unsqueeze(0), t_mat)  # (B, v_len, k)

            z_f64 = z_tile.to(torch.float64)
            dz_f64 = dz_tile.to(torch.float64)

            tile_max = z_f64.max(dim=1).values
            tile_weights = torch.exp(z_f64 - tile_max.unsqueeze(1))
            tile_l = tile_weights.sum(dim=1)
            tile_l_safe = tile_l.clamp_min(_MIN_DENOM)

            tile_mu = torch.sum(tile_weights.unsqueeze(-1) * dz_f64, dim=1) / tile_l_safe.unsqueeze(
                -1
            )
            dz_centered = dz_f64 - tile_mu.unsqueeze(1)
            weighted_centered = tile_weights.unsqueeze(-1) * dz_centered
            tile_cov = torch.matmul(weighted_centered.transpose(-1, -2), dz_centered)

            new_max = torch.maximum(running_max, tile_max)
            alpha_run = torch.where(
                torch.isinf(running_max),
                torch.zeros_like(running_max),
                torch.exp(running_max - new_max),
            )
            alpha_tile = torch.exp(tile_max - new_max)

            l1 = running_l * alpha_run
            l2 = tile_l * alpha_tile
            l_new = l1 + l2
            l_new_safe = l_new.clamp_min(_MIN_DENOM)

            delta = tile_mu - running_mu
            mu_new = running_mu + (l2 / l_new_safe).unsqueeze(-1) * delta
            cross_weight = (l1 * l2) / l_new_safe
            cross_term = cross_weight.unsqueeze(-1).unsqueeze(-1) * torch.matmul(
                delta.unsqueeze(-1),
                delta.unsqueeze(-2),
            )
            cov_new = (
                running_cov * alpha_run.unsqueeze(-1).unsqueeze(-1)
                + tile_cov * alpha_tile.unsqueeze(-1).unsqueeze(-1)
                + cross_term
            )

            running_max = new_max
            running_l = l_new
            running_mu = mu_new
            running_cov = cov_new

        metric = running_cov / running_l.clamp_min(_MIN_DENOM).unsqueeze(-1).unsqueeze(-1)
        return 0.5 * (metric + metric.transpose(-1, -2))


def _next_power_of_two(value: int) -> int:
    """Return the smallest power of two ``>= value``."""
    return 1 << (value - 1).bit_length()


def _fisher_rao_triton_cuda(
    hidden: torch.Tensor,
    tangents: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Execute the vocabulary-chunked Fisher-Rao pullback using the fused Triton tile kernel."""
    batch_size, _, vocab_size, k_dim = _validate_inputs(
        hidden,
        tangents,
        lm_head_weight,
        lm_head_bias,
        chunk_size,
    )
    if k_dim > _TRITON_MAX_BLOCK_K:
        return fisher_rao_reference(
            hidden,
            tangents,
            lm_head_weight,
            lm_head_bias=lm_head_bias,
            chunk_size=chunk_size,
        )

    kernel = _get_compiled_triton_kernel()
    block_k = max(_TRITON_MIN_BLOCK_K, _next_power_of_two(k_dim))
    device = hidden.device

    with torch.no_grad():
        h_f32 = hidden.detach().to(device=device, dtype=torch.float32).contiguous()
        t_f32 = tangents.detach().to(device=device, dtype=torch.float32).contiguous()

        running_max = torch.full((batch_size,), float("-inf"), device=device, dtype=torch.float32)
        running_l = torch.zeros((batch_size,), device=device, dtype=torch.float32)
        running_mu = torch.zeros((batch_size, k_dim), device=device, dtype=torch.float32)
        running_second = torch.zeros(
            (batch_size, k_dim, k_dim),
            device=device,
            dtype=torch.float32,
        )

        for v_start in range(0, vocab_size, chunk_size):
            v_end = min(v_start + chunk_size, vocab_size)
            w_tile = lm_head_weight[v_start:v_end].detach().to(device=device, dtype=torch.float32)

            z_tile = torch.matmul(h_f32, w_tile.transpose(0, 1))
            if lm_head_bias is not None:
                bias_tile = (
                    lm_head_bias[v_start:v_end].detach().to(device=device, dtype=torch.float32)
                )
                z_tile = z_tile + bias_tile.unsqueeze(0)
            z_tile = z_tile.contiguous()

            dz_tile = torch.matmul(w_tile.unsqueeze(0), t_f32).contiguous()
            v_len = int(z_tile.shape[1])

            kernel[(batch_size,)](
                z_tile,
                dz_tile,
                running_max,
                running_l,
                running_mu,
                running_second,
                z_tile.stride(0),
                z_tile.stride(1),
                dz_tile.stride(0),
                dz_tile.stride(1),
                dz_tile.stride(2),
                running_mu.stride(0),
                running_mu.stride(1),
                running_second.stride(0),
                running_second.stride(1),
                running_second.stride(2),
                v_len,
                k_dim,
                block_v=_TRITON_TILE_V,
                block_k=block_k,
            )

        return _finalize_covariance_fp64(running_l, running_mu, running_second)


def fisher_rao_pullback(  # noqa: PLR0913
    hidden: torch.Tensor,
    tangents: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    chunk_size: int = 4096,
    backend: FisherRaoBackend = "auto",
) -> torch.Tensor:
    """Compute vocabulary-chunked Fisher-Rao pullback, dispatching to Triton on CUDA if available.

    Args:
        hidden: Hidden state tensor of shape ``(B, d)``.
        tangents: Hidden tangent tensor of shape ``(B, d, k)``.
        lm_head_weight: Unembedding weight matrix of shape ``(V, d)``.
        lm_head_bias: Optional unembedding bias vector of shape ``(V,)``.
        chunk_size: Vocabulary chunk size (default ``4096``).
        backend: Execution backend (``"auto"``, ``"triton"``, or ``"torch"``).

    Returns:
        Symmetrized Fisher-Rao pullback metric tensor of shape ``(B, k, k)`` in
        ``torch.float64``.

    """
    use_triton = (
        backend in {"auto", "triton"}
        and hidden.is_cuda
        and tangents.is_cuda
        and lm_head_weight.is_cuda
        and is_triton_available()
    )
    if use_triton:
        return _fisher_rao_triton_cuda(
            hidden,
            tangents,
            lm_head_weight,
            lm_head_bias=lm_head_bias,
            chunk_size=chunk_size,
        )
    return fisher_rao_reference(
        hidden,
        tangents,
        lm_head_weight,
        lm_head_bias=lm_head_bias,
        chunk_size=chunk_size,
    )
