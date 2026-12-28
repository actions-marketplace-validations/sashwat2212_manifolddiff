from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
import torch

from manifolddiff.kernels.fisher_rao_triton import (
    fisher_rao_pullback,
    fisher_rao_reference,
    is_triton_available,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_eigvalsh = cast(
    "Callable[[torch.Tensor], torch.Tensor]",
    getattr(torch.linalg, "eigvalsh"),  # noqa: B009
)


def _dense_analytical_fisher_rao(
    hidden: torch.Tensor,
    tangents: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Naive dense FP64 oracle that materializes (B, V, k) for small toy vocabs."""
    h64 = hidden.to(torch.float64)
    t64 = tangents.to(torch.float64)
    w64 = lm_head_weight.to(torch.float64)

    logits = h64 @ w64.T
    if lm_head_bias is not None:
        logits = logits + lm_head_bias.to(torch.float64).unsqueeze(0)
    probs = torch.softmax(logits, dim=-1)  # (B, V)
    dz = torch.einsum("bdk,vd->bvk", t64, w64)  # (B, V, k)
    mu = torch.einsum("bv,bvk->bk", probs, dz)  # (B, k)
    centered = dz - mu.unsqueeze(1)
    metric = torch.einsum("bv,bvi,bvj->bij", probs, centered, centered)
    return 0.5 * (metric + metric.transpose(-1, -2))


def test_fisher_rao_reference_matches_dense_analytical_toy_vocab() -> None:
    gen = torch.Generator().manual_seed(101)
    batch_size, d_model, vocab_size, k = 3, 24, 512, 16
    hidden = torch.randn(batch_size, d_model, generator=gen, dtype=torch.float32)
    tangents = torch.randn(batch_size, d_model, k, generator=gen, dtype=torch.float32) * 0.5
    lm_head_weight = torch.randn(vocab_size, d_model, generator=gen, dtype=torch.float32) * 0.3
    lm_head_bias = torch.randn(vocab_size, generator=gen, dtype=torch.float32) * 0.2

    expected = _dense_analytical_fisher_rao(hidden, tangents, lm_head_weight, lm_head_bias)
    actual = fisher_rao_reference(
        hidden,
        tangents,
        lm_head_weight,
        lm_head_bias=lm_head_bias,
        chunk_size=128,
    )

    assert actual.dtype == torch.float64
    assert actual.shape == (batch_size, k, k)
    assert torch.allclose(actual, actual.transpose(-1, -2), atol=1e-12)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)

    # PSD check
    eigvals = _eigvalsh(actual)
    assert float(eigvals.min().item()) >= -1e-7


def test_fisher_rao_reference_non_power_of_two_boundary_tiles() -> None:
    gen = torch.Generator().manual_seed(202)
    batch_size, d_model, vocab_size, k = 4, 19, 1003, 7
    hidden = torch.randn(batch_size, d_model, generator=gen, dtype=torch.float32)
    tangents = torch.randn(batch_size, d_model, k, generator=gen, dtype=torch.float32)
    lm_head_weight = torch.randn(vocab_size, d_model, generator=gen, dtype=torch.float32) * 0.4

    expected = _dense_analytical_fisher_rao(hidden, tangents, lm_head_weight)
    actual = fisher_rao_reference(
        hidden,
        tangents,
        lm_head_weight,
        chunk_size=128,
    )

    assert actual.shape == (batch_size, k, k)
    assert actual.dtype == torch.float64
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_fisher_rao_reference_extreme_logit_stability() -> None:
    # Large logit magnitude tests online log-sum-exp rescaling (no NaN/Inf overflow)
    gen = torch.Generator().manual_seed(303)
    hidden = torch.randn(2, 16, generator=gen) * 15.0
    tangents = torch.randn(2, 16, 5, generator=gen) * 0.2
    lm_head_weight = torch.randn(300, 16, generator=gen)

    expected = _dense_analytical_fisher_rao(hidden, tangents, lm_head_weight)
    actual = fisher_rao_reference(hidden, tangents, lm_head_weight, chunk_size=64)

    assert torch.isfinite(actual).all()
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_fisher_rao_pullback_inference_mode_and_dispatch() -> None:
    gen = torch.Generator().manual_seed(404)
    hidden = torch.randn(2, 12, generator=gen)
    tangents = torch.randn(2, 12, 6, generator=gen)
    lm_head_weight = torch.randn(257, 12, generator=gen) * 0.2

    with torch.inference_mode():
        ref = fisher_rao_pullback(hidden, tangents, lm_head_weight, chunk_size=64, backend="torch")
        auto = fisher_rao_pullback(hidden, tangents, lm_head_weight, chunk_size=64, backend="auto")
        triton_fb = fisher_rao_pullback(
            hidden,
            tangents,
            lm_head_weight,
            chunk_size=64,
            backend="triton",
        )

    assert isinstance(is_triton_available(), bool)
    assert torch.allclose(ref, auto, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ref, triton_fb, atol=1e-4, rtol=1e-4)


def test_fisher_rao_reference_validates_shapes() -> None:
    hidden = torch.randn(2, 8)
    tangents = torch.randn(2, 8, 4)
    lm_head = torch.randn(32, 8)

    with pytest.raises(ValueError, match="chunk_size"):
        fisher_rao_reference(hidden, tangents, lm_head, chunk_size=0)

    with pytest.raises(ValueError, match="hidden"):
        fisher_rao_reference(torch.randn(8), tangents, lm_head)

    with pytest.raises(ValueError, match="tangents"):
        fisher_rao_reference(hidden, torch.randn(3, 8, 4), lm_head)

    with pytest.raises(ValueError, match="lm_head_bias"):
        fisher_rao_reference(hidden, tangents, lm_head, lm_head_bias=torch.randn(10))


def test_fisher_rao_reference_peaked_logits_no_cancellation() -> None:
    # One dominant logit (p_0 ~ 1) with large shared tangent offset and tiny spread:
    # one-pass E[X^2] - E[X]^2 in FP32 suffers catastrophic cancellation -> negative eigenvalues.
    gen = torch.Generator().manual_seed(505)
    vocab_size, d_model, k = 512, 8, 6
    hidden = torch.zeros(2, d_model, dtype=torch.float32)
    hidden[:, 0] = 20.0
    lm_head_weight = torch.randn(vocab_size, d_model, generator=gen, dtype=torch.float32) * 0.01
    lm_head_weight[:, 0] = 0.0
    lm_head_bias = torch.zeros(vocab_size, dtype=torch.float32)
    lm_head_bias[0] = 12.0  # forces softmax(z)[0] ~ 0.99999

    tangents = torch.randn(2, d_model, k, generator=gen, dtype=torch.float32) * 0.01
    tangents[:, 1, :] += 100.0  # huge common offset across vocab

    expected = _dense_analytical_fisher_rao(hidden, tangents, lm_head_weight, lm_head_bias)
    actual = fisher_rao_reference(
        hidden,
        tangents,
        lm_head_weight,
        lm_head_bias=lm_head_bias,
        chunk_size=64,
    )

    eigvals = _eigvalsh(actual)
    assert float(eigvals.min().item()) >= -1e-12
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_fisher_rao_reference_logit_shift_and_chunk_size_invariance() -> None:
    gen = torch.Generator().manual_seed(606)
    batch_size, d_model, vocab_size, k = 3, 16, 257, 8
    hidden = torch.randn(batch_size, d_model, generator=gen, dtype=torch.float32)
    tangents = torch.randn(batch_size, d_model, k, generator=gen, dtype=torch.float32) * 0.4
    lm_head_weight = torch.randn(vocab_size, d_model, generator=gen, dtype=torch.float32) * 0.3
    lm_head_bias = torch.randn(vocab_size, generator=gen, dtype=torch.float32) * 0.2

    base = fisher_rao_reference(
        hidden,
        tangents,
        lm_head_weight,
        lm_head_bias=lm_head_bias,
        chunk_size=64,
    )
    shifted = fisher_rao_reference(
        hidden,
        tangents,
        lm_head_weight,
        lm_head_bias=lm_head_bias + 75.0,
        chunk_size=64,
    )
    assert torch.allclose(shifted, base, atol=1e-6, rtol=1e-6)

    for chunk_size in (17, 128, 512):
        tiled = fisher_rao_reference(
            hidden,
            tangents,
            lm_head_weight,
            lm_head_bias=lm_head_bias,
            chunk_size=chunk_size,
        )
        assert torch.allclose(tiled, base, atol=1e-6, rtol=1e-6)


def test_fisher_rao_reference_quadratic_tangent_scaling_and_zero_tangents() -> None:
    gen = torch.Generator().manual_seed(707)
    hidden = torch.randn(2, 12, generator=gen, dtype=torch.float32)
    tangents = torch.randn(2, 12, 6, generator=gen, dtype=torch.float32)
    lm_head_weight = torch.randn(193, 12, generator=gen, dtype=torch.float32) * 0.25

    base = fisher_rao_reference(hidden, tangents, lm_head_weight, chunk_size=48)
    alpha = 2.5
    scaled = fisher_rao_reference(hidden, tangents * alpha, lm_head_weight, chunk_size=48)
    zeros = fisher_rao_reference(hidden, torch.zeros_like(tangents), lm_head_weight, chunk_size=48)

    assert torch.allclose(scaled, base * (alpha**2), atol=1e-6, rtol=1e-6)
    assert torch.allclose(zeros, torch.zeros_like(base), atol=1e-12)
