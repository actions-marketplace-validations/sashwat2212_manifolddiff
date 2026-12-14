# ruff: noqa: INP001
"""Self-contained reproduction of core arXiv:2603.28764 (MSA) geometric properties."""

from __future__ import annotations

import copy
import time

import torch
from torch import nn

from manifolddiff.engines.continuous import (
    SimpleLinearSSM,
    build_tangent_basis,
    compute_continuous_pullback,
    extract_sequence_pullback,
)

_MIN_TRACE = 1e-15
_EIG_FLOOR_RATIO = 1e-12


def _regularize_metric(metric: torch.Tensor, damping: float) -> torch.Tensor:
    g64 = metric.to(torch.float64)
    g64 = 0.5 * (g64 + g64.transpose(-1, -2))
    k_dim = int(g64.shape[-1])
    trace = float(torch.trace(g64).item())
    if trace < _MIN_TRACE:
        return g64 + damping * torch.eye(k_dim, device=g64.device, dtype=torch.float64)
    return g64 + (damping * trace / k_dim) * torch.eye(
        k_dim,
        device=g64.device,
        dtype=torch.float64,
    )


def spectral_ratio_distance(
    metric_a: torch.Tensor,
    metric_b: torch.Tensor,
    *,
    damping: float = 1e-5,
) -> float:
    """Compute float64 spectral-ratio distance d_SR(A, B) = 1 - sqrt(lambda_min / lambda_max)."""
    reg_a = _regularize_metric(metric_a, damping)
    reg_b = _regularize_metric(metric_b, damping)

    try:
        chol_b = torch.linalg.cholesky(reg_b)
        inv_l_a = torch.linalg.solve_triangular(chol_b, reg_a, upper=False)
        whitened = torch.linalg.solve_triangular(
            chol_b,
            inv_l_a.transpose(-1, -2),
            upper=False,
        ).transpose(-1, -2)
        whitened = 0.5 * (whitened + whitened.transpose(-1, -2))
        eigvals = torch.linalg.eigvalsh(whitened)
    except RuntimeError:
        evals_b, evecs_b = torch.linalg.eigh(reg_b)
        floor = _EIG_FLOOR_RATIO * max(float(evals_b[-1].item()), _MIN_TRACE)
        inv_sqrt_b = (evecs_b * evals_b.clamp_min(floor).rsqrt()) @ evecs_b.T
        whitened = inv_sqrt_b @ reg_a @ inv_sqrt_b
        whitened = 0.5 * (whitened + whitened.transpose(-1, -2))
        eigvals = torch.linalg.eigvalsh(whitened)

    lam_min = max(float(eigvals[0].item()), _MIN_TRACE)
    lam_max = max(float(eigvals[-1].item()), lam_min)
    ratio = min(max(lam_min / lam_max, 0.0), 1.0)
    return float(1.0 - ratio**0.5)


def mean_msa_distance(metrics_a: torch.Tensor, metrics_b: torch.Tensor) -> float:
    """Average d_SR across a batch of pullback metric tensors."""
    dists = [
        spectral_ratio_distance(metrics_a[idx], metrics_b[idx])
        for idx in range(int(metrics_a.shape[0]))
    ]
    return sum(dists) / len(dists)


def run_invariance_experiment() -> float:
    torch.manual_seed(42)
    mlp = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 10)).to(torch.float64)
    q_orth, _ = torch.linalg.qr(torch.randn(10, 10, dtype=torch.float64))
    scale = 7.3

    samples = torch.randn(8, 6, dtype=torch.float64)
    basis = build_tangent_basis(samples, probes=4, method="qr", seed=42)

    g_orig = compute_continuous_pullback(mlp, samples, basis)
    g_transformed = compute_continuous_pullback(
        lambda x: scale * (mlp(x) @ q_orth.T),
        samples,
        basis,
    )
    return mean_msa_distance(g_orig, g_transformed)


def _target_fn(x: torch.Tensor) -> torch.Tensor:
    y0 = torch.sin(2.0 * x[:, 0]) + x[:, 1] * x[:, 2]
    y1 = torch.cos(2.0 * x[:, 1]) - x[:, 0] * x[:, 3]
    y2 = torch.tanh(x[:, 0] + x[:, 2] - x[:, 3])
    return torch.stack((y0, y1, y2), dim=-1)


class _ScaledMLP(nn.Module):
    def __init__(self, init_scale: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.Tanh(),
            nn.Linear(32, 16),
            nn.Tanh(),
        )
        self.head = nn.Linear(16, 3)
        with torch.no_grad():
            for param in self.parameters():
                param.mul_(init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def _train_mlp(  # noqa: PLR0913
    model: _ScaledMLP,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    lr: float,
    steps: int,
    output_alpha: float = 1.0,
) -> None:
    init_model = copy.deepcopy(model)
    for param in init_model.parameters():
        param.requires_grad = False

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        with torch.no_grad():
            y0 = init_model(x_train)
        pred = output_alpha * (model(x_train) - y0)
        loss = torch.mean((pred - y_train) ** 2)
        loss.backward()
        opt.step()


def run_rich_vs_lazy_experiment() -> tuple[float, float, float]:
    torch.manual_seed(123)
    x_train = torch.randn(128, 4)
    y_train = _target_fn(x_train)
    x_eval = torch.randn(12, 4)
    basis = build_tangent_basis(x_eval, probes=4, method="qr", seed=123)

    torch.manual_seed(7)
    lazy_model = _ScaledMLP(init_scale=1.0)
    lazy_init = copy.deepcopy(lazy_model)
    _train_mlp(lazy_model, x_train, y_train, lr=5e-5, steps=120, output_alpha=200.0)

    torch.manual_seed(7)
    rich_model = _ScaledMLP(init_scale=0.2)
    rich_init = copy.deepcopy(rich_model)
    _train_mlp(rich_model, x_train, y_train, lr=3e-2, steps=150, output_alpha=1.0)

    g_lazy_init = compute_continuous_pullback(lazy_init.encoder, x_eval, basis)
    g_lazy_trained = compute_continuous_pullback(lazy_model.encoder, x_eval, basis)
    g_rich_init = compute_continuous_pullback(rich_init.encoder, x_eval, basis)
    g_rich_trained = compute_continuous_pullback(rich_model.encoder, x_eval, basis)

    d_lazy_drift = mean_msa_distance(g_lazy_init, g_lazy_trained)
    d_rich_drift = mean_msa_distance(g_rich_init, g_rich_trained)
    d_rich_vs_lazy = mean_msa_distance(g_rich_trained, g_lazy_trained)
    return d_lazy_drift, d_rich_drift, d_rich_vs_lazy


def run_gru_vs_ssm_experiment() -> tuple[float, float]:
    torch.manual_seed(99)
    d_in, d_state, seq_len, k_dim = 4, 12, 10, 4
    gru = nn.GRU(input_size=d_in, hidden_size=d_state, batch_first=True)
    ssm = SimpleLinearSSM(d_input=d_in, d_state=d_state)

    q_orth, _ = torch.linalg.qr(torch.randn(d_state, d_state))

    class _RotatedSSM(nn.Module):
        def __init__(self, base: SimpleLinearSSM, rot: torch.Tensor) -> None:
            super().__init__()
            self.base = base
            self.rot = rot

        def forward(self, seq: torch.Tensor) -> torch.Tensor:
            return self.base(seq) @ self.rot.T

    ssm_rot = _RotatedSSM(ssm, q_orth)

    x_seq = torch.randn(8, seq_len, d_in)
    basis = build_tangent_basis(x_seq, probes=k_dim, method="qr", seed=99)

    g_gru = extract_sequence_pullback(gru, x_seq, basis)
    g_ssm = extract_sequence_pullback(ssm, x_seq, basis)
    g_ssm_rot = extract_sequence_pullback(ssm_rot, x_seq, basis)

    d_self_rot = mean_msa_distance(g_ssm, g_ssm_rot)
    d_gru_vs_ssm = mean_msa_distance(g_gru, g_ssm)
    return d_self_rot, d_gru_vs_ssm


def main() -> None:
    t0 = time.perf_counter()

    d_inv = run_invariance_experiment()
    d_lazy_drift, d_rich_drift, d_rich_vs_lazy = run_rich_vs_lazy_experiment()
    d_ssm_rot, d_gru_vs_ssm = run_gru_vs_ssm_experiment()

    elapsed = time.perf_counter() - t0

    print("=== arXiv:2603.28764 (MSA) Core Geometry Reproduction ===")
    print(f"(a) Orthogonal + Positive Scale Invariance d_SR : {d_inv:.3e} (expect ~0)")
    print(f"(b) Lazy MLP init->trained drift d_SR           : {d_lazy_drift:.4f}")
    print(f"(b) Rich MLP init->trained drift d_SR           : {d_rich_drift:.4f}")
    print(f"(b) Rich vs. Lazy trained separation d_SR       : {d_rich_vs_lazy:.4f}")
    print(f"(c) SimpleLinearSSM rotated self-check d_SR     : {d_ssm_rot:.3e} (expect ~0)")
    print(f"(c) Continuous GRU vs. SimpleLinearSSM d_SR     : {d_gru_vs_ssm:.4f}")
    print(f"Elapsed wall time                               : {elapsed:.2f}s")

    if d_inv > 1e-8:  # noqa: PLR2004
        msg = f"Invariance check failed: d_SR={d_inv}"
        raise RuntimeError(msg)
    if d_rich_drift <= d_lazy_drift:
        msg = f"Expected rich drift ({d_rich_drift}) > lazy drift ({d_lazy_drift})"
        raise RuntimeError(msg)
    if d_ssm_rot > 1e-5:  # noqa: PLR2004
        msg = f"SSM rotation invariance failed: d_SR={d_ssm_rot}"
        raise RuntimeError(msg)
    if d_gru_vs_ssm <= 0.1:  # noqa: PLR2004
        msg = f"Expected GRU vs SSM separation > 0.1, got {d_gru_vs_ssm}"
        raise RuntimeError(msg)


if __name__ == "__main__":
    main()
