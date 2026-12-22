from __future__ import annotations

from typing import cast

import pytest
import torch
from torch import nn

from manifolddiff.engines.continuous import (
    LayerActivationCapture,
    SimpleLinearSSM,
    build_tangent_basis,
    compute_continuous_pullback,
    extract_sequence_pullback,
)


def test_build_tangent_basis_qr_orthonormal_and_deterministic() -> None:
    x = torch.randn(12, dtype=torch.float64)
    basis_a = build_tangent_basis(x, probes=5, method="qr", seed=123)
    basis_b = build_tangent_basis(x, probes=5, method="qr", seed=123)
    basis_c = build_tangent_basis(x, probes=5, method="qr", seed=456)

    assert basis_a.shape == (12, 5)
    assert basis_a.dtype == torch.float64
    assert torch.allclose(basis_a, basis_b, atol=1e-12)
    assert not torch.allclose(basis_a, basis_c)

    gram = basis_a.T @ basis_a
    assert torch.allclose(gram, torch.eye(5, dtype=torch.float64), atol=1e-12)


def test_build_tangent_basis_pca_captures_dominant_subspace() -> None:
    gen = torch.Generator().manual_seed(7)
    coeffs = torch.randn(64, 3, generator=gen, dtype=torch.float64)
    directions = torch.eye(8, dtype=torch.float64)[:3]  # span of first 3 coords
    dataset = coeffs @ directions + 1e-4 * torch.randn(64, 8, generator=gen, dtype=torch.float64)
    x = dataset[0]

    basis = build_tangent_basis(x, probes=3, method="pca", dataset=dataset)
    assert basis.shape == (8, 3)
    assert torch.allclose(basis.T @ basis, torch.eye(3, dtype=torch.float64), atol=1e-10)
    # Energy in trailing 5 coordinates should be negligible
    assert float(basis[3:].abs().max()) < 1e-2


def test_build_tangent_basis_custom_orthonormalizes_and_validates() -> None:
    x = torch.zeros(6, dtype=torch.float64)
    raw = torch.tensor(
        [
            [2.0, 0.0],
            [0.0, 3.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    basis = build_tangent_basis(x, probes=2, method="custom", custom_basis=raw)
    assert basis.shape == (6, 2)
    assert torch.allclose(basis.T @ basis, torch.eye(2, dtype=torch.float64), atol=1e-12)

    with pytest.raises(ValueError, match="probes"):
        build_tangent_basis(x, probes=7, method="qr")

    with pytest.raises(ValueError, match="dataset"):
        build_tangent_basis(x, probes=2, method="pca")

    with pytest.raises(ValueError, match="custom_basis"):
        build_tangent_basis(x, probes=2, method="custom")


def test_continuous_pullback_exact_linear_map() -> None:
    gen = torch.Generator().manual_seed(11)
    weight = torch.randn(9, 6, generator=gen, dtype=torch.float64)
    bias = torch.randn(9, generator=gen, dtype=torch.float64)
    x = torch.randn(6, generator=gen, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=4, method="qr", seed=11)

    def linear_map(t: torch.Tensor) -> torch.Tensor:
        return weight @ t + bias

    metric = compute_continuous_pullback(linear_map, x, basis)
    expected_jac = weight @ basis
    expected_metric = expected_jac.T @ expected_jac

    assert metric.dtype == torch.float64
    assert metric.shape == (4, 4)
    assert torch.allclose(metric, metric.T, atol=1e-12)
    assert torch.allclose(metric, expected_metric, atol=1e-6, rtol=1e-6)


def test_continuous_pullback_exact_quadratic_map() -> None:
    # f(x) = [x^T Q_1 x, x^T Q_2 x, ..., x^T Q_m x], df_i/dx = (Q_i + Q_i^T) x
    gen = torch.Generator().manual_seed(29)
    d_in, d_out, k = 5, 4, 3
    q_mats = torch.randn(d_out, d_in, d_in, generator=gen, dtype=torch.float64)
    q_sym = 0.5 * (q_mats + q_mats.transpose(-1, -2))
    x = torch.randn(d_in, generator=gen, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=k, method="qr", seed=29)

    def quad_map(t: torch.Tensor) -> torch.Tensor:
        return torch.einsum("mij,i,j->m", q_sym, t, t)

    metric = compute_continuous_pullback(quad_map, x, basis)
    # Analytical Jacobian row m is 2 * (Q_sym[m] @ x)
    jac_exact = 2.0 * torch.einsum("mij,j->mi", q_sym, x) @ basis
    expected = jac_exact.T @ jac_exact

    assert metric.dtype == torch.float64
    assert torch.allclose(metric, expected, atol=1e-6, rtol=1e-6)


def test_continuous_pullback_batched_and_inference_mode_safe() -> None:
    gen = torch.Generator().manual_seed(5)
    layer = nn.Sequential(nn.Linear(6, 10), nn.Tanh(), nn.Linear(10, 5))
    x = torch.randn(3, 6, generator=gen)
    basis = build_tangent_basis(x, probes=4, method="qr", seed=5)

    metric_normal = compute_continuous_pullback(layer, x, basis)
    with torch.inference_mode():
        metric_infer = compute_continuous_pullback(layer, x, basis)

    assert metric_normal.shape == (3, 4, 4)
    assert metric_normal.dtype == torch.float64
    assert torch.allclose(metric_normal, metric_infer, atol=1e-6, rtol=1e-6)
    assert float(metric_normal.diagonal(dim1=-2, dim2=-1).min()) > 0.0


def test_layer_activation_capture_cleans_hooks_on_success_and_error() -> None:
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3))
    x = torch.randn(2, 4)

    with LayerActivationCapture(model, ["0", "2"]) as cap:
        _ = model(x)
        assert set(cap.activations.keys()) == {"0", "2"}
        assert cap.activations["0"].shape == (2, 6)
        assert cap.activations["2"].shape == (2, 3)
        assert cap.active_hooks == 2

    assert cap.active_hooks == 0
    for mod in model.modules():
        hooks = cast("dict[int, object]", getattr(mod, "_forward_hooks"))  # noqa: B009
        assert len(hooks) == 0

    class BoomLayer(nn.Module):
        def forward(self, _inp: torch.Tensor) -> torch.Tensor:
            msg = "intentional failure"
            raise RuntimeError(msg)

    failing_model = nn.Sequential(nn.Linear(4, 6), BoomLayer())
    with (
        pytest.raises(RuntimeError, match="intentional failure"),
        LayerActivationCapture(failing_model, ["0"]) as cap_fail,
    ):
        _ = failing_model(x)

    assert cap_fail.active_hooks == 0
    for mod in failing_model.modules():
        hooks = cast("dict[int, object]", getattr(mod, "_forward_hooks"))  # noqa: B009
        assert len(hooks) == 0


def test_simple_linear_ssm_and_gru_pullback_extraction() -> None:
    gen = torch.Generator().manual_seed(17)
    d_in, d_state, seq_len, k = 4, 8, 6, 3
    ssm = SimpleLinearSSM(d_input=d_in, d_state=d_state)
    gru = nn.GRU(input_size=d_in, hidden_size=d_state, batch_first=True)
    x = torch.randn(2, seq_len, d_in, generator=gen)
    basis = build_tangent_basis(x, probes=k, method="qr", seed=17)

    out_ssm = ssm(x)
    assert out_ssm.shape == (2, seq_len, d_state)
    assert torch.isfinite(out_ssm).all()

    g_ssm = extract_sequence_pullback(ssm, x, basis)
    g_gru = extract_sequence_pullback(gru, x, basis)

    assert g_ssm.shape == (2, k, k)
    assert g_gru.shape == (2, k, k)
    assert g_ssm.dtype == torch.float64
    assert g_gru.dtype == torch.float64
    assert torch.allclose(g_ssm, g_ssm.transpose(-1, -2), atol=1e-10)
    assert torch.allclose(g_gru, g_gru.transpose(-1, -2), atol=1e-10)
    assert float(torch.sum(g_ssm * g_ssm).item()) > 0.0
    assert float(torch.sum(g_gru * g_gru).item()) > 0.0

    # Also verify unbatched 2D sequence input (seq_len, d_in)
    x_unbatched = x[0]
    g_ssm_2d = extract_sequence_pullback(ssm, x_unbatched, basis)
    assert g_ssm_2d.shape == (k, k)
    assert torch.allclose(g_ssm_2d, g_ssm[0], atol=1e-5, rtol=1e-5)


def test_layer_activation_capture_unknown_layer_raises_key_error() -> None:
    model = nn.Sequential(nn.Linear(4, 4))
    with (
        pytest.raises(KeyError, match="missing_layer"),
        LayerActivationCapture(model, ["missing_layer"]),
    ):
        pass


def test_continuous_pullback_constant_map_returns_zero_metric() -> None:
    x = torch.randn(4, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=2, method="qr", seed=1)
    const = torch.ones(5, dtype=torch.float64)

    def constant_fn(_t: torch.Tensor) -> torch.Tensor:
        return const

    metric = compute_continuous_pullback(constant_fn, x, basis)
    assert metric.shape == (2, 2)
    assert metric.dtype == torch.float64
    assert torch.allclose(metric, torch.zeros(2, 2, dtype=torch.float64), atol=1e-12)


def test_continuous_4d_image_tangent_basis_and_pca_multidim() -> None:
    gen = torch.Generator().manual_seed(77)
    images = torch.randn(10, 3, 8, 8, generator=gen, dtype=torch.float64)
    probes = 12  # deliberately > W=8 to verify spatial flattening (C*H*W = 192)
    basis_qr = build_tangent_basis(images, probes=probes, method="qr", seed=77)
    assert basis_qr.shape == (3 * 8 * 8, probes)
    assert torch.allclose(basis_qr.T @ basis_qr, torch.eye(probes, dtype=torch.float64), atol=1e-10)

    basis_pca = build_tangent_basis(images[0:1], probes=6, method="pca", dataset=images)
    assert basis_pca.shape == (3 * 8 * 8, 6)
    assert torch.allclose(basis_pca.T @ basis_pca, torch.eye(6, dtype=torch.float64), atol=1e-10)

    # 3D sequence PCA also succeeds without crashing
    seqs = torch.randn(5, 4, 6, generator=gen, dtype=torch.float64)
    basis_seq_pca = build_tangent_basis(seqs[0:1], probes=4, method="pca", dataset=seqs)
    assert basis_seq_pca.shape == (6, 4)

    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1).to(torch.float64)
    g_batched = compute_continuous_pullback(conv, images[:3], basis_qr)
    assert g_batched.shape == (3, probes, probes)
    assert torch.allclose(g_batched, g_batched.transpose(-1, -2), atol=1e-10)
    assert float(g_batched.diagonal(dim1=-2, dim2=-1).min().item()) > 0.0
