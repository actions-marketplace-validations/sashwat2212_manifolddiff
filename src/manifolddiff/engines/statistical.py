"""Engine B: Statistical manifold (Fisher-Rao) pullback metric for LLMs and LoRAs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from manifolddiff.engines.dispatcher import ADBackendName, compute_tangents
from manifolddiff.kernels.fisher_rao_triton import FisherRaoBackend, fisher_rao_pullback

if TYPE_CHECKING:
    from collections.abc import Callable


def compute_statistical_pullback(  # noqa: PLR0913
    hidden_fn: Callable[[torch.Tensor], torch.Tensor],
    lm_head_weight: torch.Tensor,
    x: torch.Tensor,
    basis: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    is_quantized: bool = False,
    seq_len: int = 1,
    chunk_size: int = 4096,
    backend: FisherRaoBackend = "auto",
    force_ad: ADBackendName | Literal["auto"] = "auto",
    audit_fd: bool = False,
) -> tuple[torch.Tensor, ADBackendName, bool]:
    """Compute the Fisher-Rao pullback metric over the next-token categorical simplex.

    Combines the 3-tier AD dispatcher (:func:`~manifolddiff.engines.dispatcher.compute_tangents`)
    with the vocabulary-chunked Fisher-Rao kernel
    (:func:`~manifolddiff.kernels.fisher_rao_triton.fisher_rao_pullback`).

    Args:
        hidden_fn: Map from input embedding/residual ``x`` to final hidden state of shape
            ``(d_model,)`` or ``(B, d_model)``.
        lm_head_weight: Unembedding projection matrix of shape ``(V, d_model)``.
        x: Input point ``(d_in,)`` or batch ``(B, ..., d_in)``.
        basis: Orthonormal local tangent basis of shape ``(d_in, k)``.
        lm_head_bias: Optional unembedding bias of shape ``(V,)``.
        is_quantized: Whether ``hidden_fn`` contains quantized/non-AD weights.
        seq_len: Sequence length used by the AD routing heuristic.
        chunk_size: Vocabulary tile size for Fisher-Rao streaming.
        backend: Fisher-Rao kernel backend (``"auto"``, ``"triton"``, or ``"torch"``).
        force_ad: Optional AD backend override.
        audit_fd: Whether to audit ``h`` vs ``h/2`` step convergence under ``central_fd``.

    Returns:
        Tuple ``(metric_float64, ad_backend, fd_warning)`` where ``metric_float64`` has
        shape ``(k, k)`` for 1D ``hidden`` or ``(B, k, k)`` for batched ``hidden``.

    """
    if lm_head_weight.ndim != 2:  # noqa: PLR2004
        msg = f"lm_head_weight must be 2D (V, d_model), got shape {tuple(lm_head_weight.shape)}."
        raise ValueError(msg)

    with torch.inference_mode():
        hidden = hidden_fn(x)

    if hidden.ndim not in {1, 2}:
        msg = (
            "hidden_fn must return a 1D (d_model,) or 2D (B, d_model) tensor, "
            f"got shape {tuple(hidden.shape)}."
        )
        raise ValueError(msg)

    d_model = int(hidden.shape[-1])
    if int(lm_head_weight.shape[1]) != d_model:
        msg = (
            f"lm_head_weight hidden dim ({int(lm_head_weight.shape[1])}) does not match "
            f"hidden_fn output dim ({d_model})."
        )
        raise ValueError(msg)

    tangent_result = compute_tangents(
        hidden_fn,
        x,
        basis,
        is_quantized=is_quantized,
        seq_len=seq_len,
        d_out=d_model,
        force_backend=force_ad,
        audit_fd=audit_fd,
    )

    unbatched = hidden.ndim == 1
    if unbatched:
        hidden_b = hidden.unsqueeze(0)
        tangents_b = tangent_result.tangents.unsqueeze(0)
    else:
        hidden_b = hidden
        tangents_b = tangent_result.tangents

    metric_b = fisher_rao_pullback(
        hidden_b,
        tangents_b,
        lm_head_weight,
        lm_head_bias=lm_head_bias,
        chunk_size=chunk_size,
        backend=backend,
    )
    metric = metric_b.squeeze(0) if unbatched else metric_b
    return metric, tangent_result.backend, tangent_result.fd_warning
