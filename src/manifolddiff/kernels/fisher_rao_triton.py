"""Vocabulary-chunked fused Fisher-Rao pullback metric (PyTorch reference + lazy Triton CUDA)."""

from __future__ import annotations

import importlib
import importlib.util
from typing import TYPE_CHECKING, Literal, Protocol, cast

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

FisherRaoBackend = Literal["auto", "triton", "torch"]

_TRITON_MAX_BLOCK_K = 128
_TRITON_MIN_BLOCK_K = 16
_TRITON_TILE_V = 128
_MIN_DENOM = 1e-30


class _TritonExpr(Protocol):
    """Minimal static typing protocol for Triton tensor expressions inside JIT kernels."""

    def __add__(self, other: object) -> _TritonExpr: ...
    def __radd__(self, other: object) -> _TritonExpr: ...
    def __sub__(self, other: object) -> _TritonExpr: ...
    def __mul__(self, other: object) -> _TritonExpr: ...
    def __rmul__(self, other: object) -> _TritonExpr: ...
    def __lt__(self, other: object) -> _TritonExpr: ...
    def __le__(self, other: object) -> _TritonExpr: ...
    def __and__(self, other: object) -> _TritonExpr: ...
    def __getitem__(self, key: object) -> _TritonExpr: ...
    def to(self, dtype: object) -> _TritonExpr: ...


class _TritonLauncher(Protocol):
    """Callable grid launcher returned by ``triton.jit(fn)[grid]``."""

    def __call__(self, *args: object, **kwargs: object) -> object: ...


class _TritonCompiledKernel(Protocol):
    """Compiled Triton JIT function supporting ``kernel[grid](...)`` dispatch."""

    def __getitem__(self, grid: tuple[int, ...]) -> _TritonLauncher: ...


if TYPE_CHECKING:

    class tl:  # noqa: N801
        """Static typing shim for lazily imported ``triton.language``."""

        type constexpr = int  # noqa: PYI042
        float32: object

        @staticmethod
        def program_id(axis: int) -> _TritonExpr:
            """Return Triton program ID along ``axis``."""
            ...

        @staticmethod
        def arange(start: int, end: int) -> _TritonExpr:
            """Return Triton contiguous integer range."""
            ...

        @staticmethod
        def load(
            pointer: object,
            *,
            mask: object = None,
            other: object = None,
        ) -> _TritonExpr:
            """Load masked values from global memory."""
            ...

        @staticmethod
        def store(pointer: object, value: object, *, mask: object = None) -> None:
            """Store masked values to global memory."""
            ...

        @staticmethod
        def max(x: _TritonExpr, axis: int) -> _TritonExpr:
            """Compute max reduction along ``axis``."""
            ...

        @staticmethod
        def sum(x: _TritonExpr, axis: int) -> _TritonExpr:
            """Compute sum reduction along ``axis``."""
            ...

        @staticmethod
        def exp(x: _TritonExpr) -> _TritonExpr:
            """Compute elementwise exponential."""
            ...

        @staticmethod
        def maximum(x: _TritonExpr, y: _TritonExpr) -> _TritonExpr:
            """Compute elementwise maximum."""
            ...

        @staticmethod
        def where(condition: object, x: object, y: object) -> _TritonExpr:
            """Select elements conditionally."""
            ...

        @staticmethod
        def trans(x: _TritonExpr) -> _TritonExpr:
            """Transpose a 2D Triton block."""
            ...

        @staticmethod
        def dot(a: _TritonExpr, b: _TritonExpr) -> _TritonExpr:
            """Matrix multiply two 2D Triton blocks."""
            ...

else:
    tl = None


_compiled_triton_kernel: _TritonCompiledKernel | None = None


def is_triton_available() -> bool:
    """Return ``True`` when Triton is installed and a CUDA device is available."""
    return bool(torch.cuda.is_available() and importlib.util.find_spec("triton") is not None)


def _fisher_rao_tile_kernel(  # noqa: PLR0913, PLR0917
    z_ptr: _TritonExpr,
    dz_ptr: _TritonExpr,
    m_ptr: _TritonExpr,
    l_ptr: _TritonExpr,
    mu_ptr: _TritonExpr,
    s_ptr: _TritonExpr,
    stride_zb: int,
    stride_zv: int,
    stride_dzb: int,
    stride_dzv: int,
    stride_dzk: int,
    stride_mub: int,
    stride_muk: int,
    stride_sb: int,
    stride_sk1: int,
    stride_sk2: int,
    v_len: int,
    k_dim: int,
    block_v: tl.constexpr,
    block_k: tl.constexpr,
) -> None:
    """Fused online softmax + first/second moment tile accumulation in FP32 SRAM.

    Compiled lazily with ``triton.jit`` only when Triton and CUDA are available.
    """
    pid_b = tl.program_id(0)
    offs_k = tl.arange(0, block_k)
    mask_k = offs_k < k_dim

    run_m = tl.load(m_ptr + pid_b).to(tl.float32)
    run_l = tl.load(l_ptr + pid_b).to(tl.float32)

    mu_ptrs = mu_ptr + pid_b * stride_mub + offs_k * stride_muk
    run_mu = tl.load(mu_ptrs, mask=mask_k, other=0.0).to(tl.float32)

    s_ptrs = s_ptr + pid_b * stride_sb + offs_k[:, None] * stride_sk1 + offs_k[None, :] * stride_sk2
    mask_kk = mask_k[:, None] & mask_k[None, :]
    run_s = tl.load(s_ptrs, mask=mask_kk, other=0.0).to(tl.float32)

    for v_start in range(0, v_len, block_v):
        offs_v = v_start + tl.arange(0, block_v)
        mask_v = offs_v < v_len

        z = tl.load(
            z_ptr + pid_b * stride_zb + offs_v * stride_zv,
            mask=mask_v,
            other=-float("inf"),
        ).to(tl.float32)
        tile_m = tl.max(z, axis=0)
        new_m = tl.maximum(run_m, tile_m)
        alpha = tl.where(run_m <= -float("inf"), 0.0, tl.exp(run_m - new_m))
        weights = tl.where(mask_v, tl.exp(z - new_m), 0.0)

        dz_ptrs = (
            dz_ptr
            + pid_b * stride_dzb
            + offs_v[:, None] * stride_dzv
            + offs_k[None, :] * stride_dzk
        )
        dz = tl.load(dz_ptrs, mask=mask_v[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        weighted_dz = weights[:, None] * dz

        run_l = run_l * alpha + tl.sum(weights, axis=0)
        run_mu = run_mu * alpha + tl.sum(weighted_dz, axis=0)
        run_s = run_s * alpha + tl.dot(tl.trans(weighted_dz), dz)
        run_m = new_m

    tl.store(m_ptr + pid_b, run_m)
    tl.store(l_ptr + pid_b, run_l)
    tl.store(mu_ptrs, run_mu, mask=mask_k)
    tl.store(s_ptrs, run_s, mask=mask_kk)


def _get_compiled_triton_kernel() -> _TritonCompiledKernel:
    """Lazily import Triton and compile :func:`_fisher_rao_tile_kernel` on first CUDA use."""
    global _compiled_triton_kernel, tl  # noqa: PLW0603
    if _compiled_triton_kernel is None:
        triton_mod = importlib.import_module("triton")
        tl_mod = importlib.import_module("triton.language")
        tl = cast("type[tl]", tl_mod)
        jit_fn = cast("Callable[[object], _TritonCompiledKernel]", triton_mod.jit)
        _compiled_triton_kernel = jit_fn(_fisher_rao_tile_kernel)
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
    FP32 accumulators so ``(B, V, k)`` is never materialized in memory.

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
    with torch.no_grad():
        h_f32 = hidden.detach().to(device=device, dtype=torch.float32)
        t_f32 = tangents.detach().to(device=device, dtype=torch.float32)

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

            dz_tile = torch.matmul(w_tile.unsqueeze(0), t_f32)  # (B, v_len, k)

            tile_max = z_tile.max(dim=1).values
            new_max = torch.maximum(running_max, tile_max)
            alpha = torch.where(
                torch.isinf(running_max),
                torch.zeros_like(running_max),
                torch.exp(running_max - new_max),
            )
            weights = torch.exp(z_tile - new_max.unsqueeze(1))

            running_l = running_l * alpha + weights.sum(dim=1)
            weighted_dz = weights.unsqueeze(-1) * dz_tile
            running_mu = running_mu * alpha.unsqueeze(-1) + weighted_dz.sum(dim=1)
            tile_second = torch.matmul(weighted_dz.transpose(-1, -2), dz_tile)
            running_second = running_second * alpha.unsqueeze(-1).unsqueeze(-1) + tile_second
            running_max = new_max

        return _finalize_covariance_fp64(running_l, running_mu, running_second)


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
