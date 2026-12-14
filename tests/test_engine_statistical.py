from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad

from manifolddiff.engines.continuous import build_tangent_basis
from manifolddiff.engines.dispatcher import (
    CentralFDBackend,
    ExactDualJVPBackend,
    LocalVJPBackend,
    TangentResult,
    compute_tangents,
    select_ad_backend,
)
from manifolddiff.engines.statistical import compute_statistical_pullback

if TYPE_CHECKING:
    from collections.abc import Callable

_eigvalsh = cast(
    "Callable[[torch.Tensor], torch.Tensor]",
    getattr(torch.linalg, "eigvalsh"),  # noqa: B009
)
_unpack_dual = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]",
    getattr(forward_ad, "unpack_dual"),  # noqa: B009
)


def test_select_ad_backend_routing_matrix() -> None:
    assert select_ad_backend(is_quantized=True, seq_len=128, d_out=64, probes=16) == "central_fd"
    assert (
        select_ad_backend(is_quantized=False, seq_len=128, d_out=64, probes=16) == "exact_dual_jvp"
    )
    assert (
        select_ad_backend(is_quantized=False, seq_len=512, d_out=16, probes=16) == "exact_dual_jvp"
    )
    assert select_ad_backend(is_quantized=False, seq_len=128, d_out=8, probes=16) == "local_vjp"
    assert select_ad_backend(is_quantized=False, seq_len=1024, d_out=8, probes=16) == "local_vjp"
    assert select_ad_backend(is_quantized=False, seq_len=1024, d_out=64, probes=16) == "central_fd"
    assert (
        select_ad_backend(
            is_quantized=False,
            seq_len=128,
            d_out=64,
            probes=16,
            force_backend="local_vjp",
        )
        == "local_vjp"
    )


def test_all_three_ad_backends_agree_on_smooth_map() -> None:
    gen = torch.Generator().manual_seed(3)
    mlp = nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 8)).to(torch.float64)
    x = torch.randn(2, 6, generator=gen, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=4, method="qr", seed=3)

    res_jvp = ExactDualJVPBackend().compute(mlp, x, basis)
    res_vjp = LocalVJPBackend().compute(mlp, x, basis)
    res_fd = CentralFDBackend(audit_convergence=True).compute(mlp, x, basis)

    assert isinstance(res_jvp, TangentResult)
    assert res_jvp.backend == "exact_dual_jvp"
    assert res_vjp.backend == "local_vjp"
    assert res_fd.backend == "central_fd"
    assert res_jvp.tangents.shape == (2, 8, 4)
    assert res_vjp.tangents.shape == (2, 8, 4)
    assert res_fd.tangents.shape == (2, 8, 4)

    assert torch.allclose(res_jvp.tangents, res_vjp.tangents, atol=1e-7, rtol=1e-6)
    assert torch.allclose(res_jvp.tangents, res_fd.tangents, atol=1e-4, rtol=1e-4)
    assert res_fd.fd_rel_error is not None
    assert res_fd.fd_rel_error < 1e-3
    assert res_fd.fd_warning is False


def test_dispatcher_falls_back_to_central_fd_on_not_implemented_error() -> None:
    gen = torch.Generator().manual_seed(9)
    weight = torch.randn(8, 5, generator=gen, dtype=torch.float64)
    x = torch.randn(5, generator=gen, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=3, method="qr", seed=9)

    def no_forward_ad_fn(t: torch.Tensor) -> torch.Tensor:
        _, tangent = _unpack_dual(t)
        if tangent is not None:
            msg = "simulated missing forward AD kernel"
            raise NotImplementedError(msg)
        return weight @ t

    res = compute_tangents(
        no_forward_ad_fn,
        x,
        basis,
        is_quantized=False,
        seq_len=32,
        d_out=8,
        audit_fd=True,
    )
    assert res.backend == "central_fd"
    expected = weight @ basis
    assert torch.allclose(res.tangents, expected, atol=1e-5, rtol=1e-5)
    assert res.fd_warning is False


def test_central_fd_emits_warning_when_step_not_converged() -> None:
    # Highly oscillatory function sin(5000 * x) where h = 1e-3 * rms(x) aliases strongly
    x = torch.ones(4, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=2, method="qr", seed=1)

    def oscillatory(t: torch.Tensor) -> torch.Tensor:
        return torch.sin(5000.0 * t)

    res = CentralFDBackend(audit_convergence=True).compute(oscillatory, x, basis)
    assert res.backend == "central_fd"
    assert res.fd_rel_error is not None
    assert res.fd_rel_error > 0.05
    assert res.fd_warning is True


def test_compute_statistical_pullback_matches_analytical_fisher() -> None:
    gen = torch.Generator().manual_seed(21)
    batch_size, d_in, d_model, vocab_size, k = 2, 6, 8, 128, 4
    hidden_net = nn.Sequential(nn.Linear(d_in, 12), nn.GELU(), nn.Linear(12, d_model))
    lm_head_weight = torch.randn(vocab_size, d_model, generator=gen) * 0.25
    lm_head_bias = torch.randn(vocab_size, generator=gen) * 0.1
    x = torch.randn(batch_size, d_in, generator=gen)
    basis = build_tangent_basis(x, probes=k, method="qr", seed=21)

    metric, ad_backend, fd_warning = compute_statistical_pullback(
        hidden_net,
        lm_head_weight,
        x,
        basis,
        lm_head_bias=lm_head_bias,
        seq_len=64,
        chunk_size=32,
        backend="torch",
    )
    assert ad_backend == "exact_dual_jvp"
    assert fd_warning is False
    assert metric.shape == (batch_size, k, k)
    assert metric.dtype == torch.float64

    # Verify against explicit dense Fisher-Rao on log_softmax
    metric_fd, fd_backend, _ = compute_statistical_pullback(
        hidden_net,
        lm_head_weight,
        x,
        basis,
        lm_head_bias=lm_head_bias,
        is_quantized=True,
        seq_len=64,
        chunk_size=32,
        backend="torch",
        audit_fd=True,
    )
    assert fd_backend == "central_fd"
    assert torch.allclose(metric, metric_fd, atol=1e-3, rtol=1e-3)


def test_compute_statistical_pullback_inference_mode_and_unbatched() -> None:
    gen = torch.Generator().manual_seed(42)
    hidden_net = nn.Linear(5, 7)
    lm_head = torch.randn(64, 7, generator=gen) * 0.2
    x = torch.randn(5, generator=gen)
    basis = build_tangent_basis(x, probes=3, method="qr", seed=42)

    with torch.inference_mode():
        metric, backend, fd_warn = compute_statistical_pullback(
            hidden_net,
            lm_head,
            x,
            basis,
            chunk_size=17,
        )

    assert backend == "exact_dual_jvp"
    assert fd_warn is False
    assert metric.shape == (3, 3)
    assert metric.dtype == torch.float64
    assert torch.allclose(metric, metric.T, atol=1e-10)
    eigvals = _eigvalsh(metric)
    assert float(eigvals.min().item()) >= -1e-10
    assert float(eigvals.max().item()) > 0.0

    with pytest.raises(ValueError, match="lm_head_weight"):
        compute_statistical_pullback(hidden_net, torch.randn(64, 99), x, basis)


def test_compute_tangents_routes_to_local_vjp_and_handles_constant_fn() -> None:
    gen = torch.Generator().manual_seed(55)
    weight = torch.randn(2, 6, generator=gen, dtype=torch.float64)
    x = torch.randn(6, generator=gen, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=4, method="qr", seed=55)

    def narrow_map(t: torch.Tensor) -> torch.Tensor:
        return weight @ t

    res = compute_tangents(narrow_map, x, basis, seq_len=64)
    assert res.backend == "local_vjp"
    assert res.tangents.shape == (2, 4)
    assert torch.allclose(res.tangents, weight @ basis, atol=1e-10)

    const = torch.ones(2, dtype=torch.float64)

    def const_map(_t: torch.Tensor) -> torch.Tensor:
        return const

    res_const = compute_tangents(const_map, x, basis, force_backend="local_vjp")
    assert torch.allclose(res_const.tangents, torch.zeros(2, 4, dtype=torch.float64), atol=1e-12)
