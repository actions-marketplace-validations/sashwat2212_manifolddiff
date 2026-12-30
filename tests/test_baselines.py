from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, cast

import pytest
import scipy.stats
import torch

import manifolddiff.metrics.bootstrap as bootstrap_mod
from manifolddiff.metrics import (
    bootstrap_ci,
    compare_spd_metrics,
    divergence_gap,
    linear_cka,
    rbf_cka,
    rsa_similarity,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_linalg_qr = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]",
    torch.linalg.qr,  # pyright: ignore[reportUnknownMemberType]
)


def _random_representations(n: int, dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((n, dim), generator=gen, dtype=torch.float64)


def _orthogonal_matrix(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    q, _ = _linalg_qr(mat)
    return q


class TestLinearCka:
    def test_identity_symmetry_and_invariances(self) -> None:
        x = _random_representations(32, 12, seed=1)
        y = _random_representations(32, 8, seed=2)
        q = _orthogonal_matrix(12, seed=3)
        shift = torch.linspace(-5.0, 5.0, steps=12, dtype=torch.float64)

        assert linear_cka(x, x) == pytest.approx(1.0, abs=1e-12)
        assert linear_cka(x.to(torch.float32), x.to(torch.float32)) == pytest.approx(1.0, abs=1e-6)
        assert linear_cka(x, y) == pytest.approx(linear_cka(y, x), abs=1e-12)
        assert 0.0 <= linear_cka(x, y) <= 1.0

        # Orthogonal, isotropic scaling, and translation invariance
        assert linear_cka(x, x @ q) == pytest.approx(1.0, abs=1e-12)
        assert linear_cka(x, 7.5 * x) == pytest.approx(1.0, abs=1e-12)
        assert linear_cka(x, x + shift) == pytest.approx(1.0, abs=1e-12)

        # Different ambient dimension via zero-padding
        x_padded = torch.cat([x, torch.zeros((32, 6), dtype=torch.float64)], dim=1)
        assert linear_cka(x, x_padded) == pytest.approx(1.0, abs=1e-12)

    def test_degenerate_constant_returns_zero(self) -> None:
        x = torch.ones((16, 4), dtype=torch.float64)
        y = _random_representations(16, 4, seed=10)
        assert linear_cka(x, y) == 0.0

    def test_invalid_shapes_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"same number of samples"):
            linear_cka(torch.ones((10, 4)), torch.ones((9, 4)))
        with pytest.raises(ValueError, match=r"At least 2 samples"):
            linear_cka(torch.ones((1, 4)), torch.ones((1, 4)))
        with pytest.raises(ValueError, match=r"2D tensors"):
            linear_cka(torch.ones((4,)), torch.ones((4,)))


class TestRbfCka:
    def test_identity_symmetry_and_invariances(self) -> None:
        x = _random_representations(24, 10, seed=4)
        y = _random_representations(24, 6, seed=5)
        q = _orthogonal_matrix(10, seed=6)
        shift = torch.full((10,), 12.0, dtype=torch.float64)

        assert rbf_cka(x, x) == pytest.approx(1.0, abs=1e-12)
        assert rbf_cka(x, x, sigma=2.5) == pytest.approx(1.0, abs=1e-12)
        assert rbf_cka(x, y) == pytest.approx(rbf_cka(y, x), abs=1e-12)
        assert 0.0 <= rbf_cka(x, y) <= 1.0

        # Median heuristic makes RBF CKA invariant to orthogonal, isotropic scale, and shift
        assert rbf_cka(x, x @ q) == pytest.approx(1.0, abs=1e-12)
        assert rbf_cka(x, 3.25 * x) == pytest.approx(1.0, abs=1e-12)
        assert rbf_cka(x, x + shift) == pytest.approx(1.0, abs=1e-12)

    def test_invalid_sigma_and_constant_inputs(self) -> None:
        x = _random_representations(10, 4, seed=7)
        with pytest.raises(ValueError, match=r"strictly positive"):
            rbf_cka(x, x, sigma=0.0)
        with pytest.raises(ValueError, match=r"strictly positive"):
            rbf_cka(x, x, sigma=-1.0)

        const = torch.zeros((10, 4), dtype=torch.float64)
        assert rbf_cka(const, x) == 0.0


class TestRsaSimilarity:
    @pytest.mark.parametrize("method", ["spearman", "pearson"])
    def test_identity_symmetry_and_invariances(
        self,
        method: Literal["pearson", "spearman"],
    ) -> None:
        x = _random_representations(20, 8, seed=8)
        y = _random_representations(20, 6, seed=9)
        q = _orthogonal_matrix(8, seed=10)
        shift = torch.arange(8, dtype=torch.float64)

        assert rsa_similarity(x, x, method=method) == pytest.approx(1.0, abs=1e-12)
        assert rsa_similarity(x, y, method=method) == pytest.approx(
            rsa_similarity(y, x, method=method), abs=1e-12
        )
        inv_tol = 1e-4 if method == "spearman" else 1e-12
        assert rsa_similarity(x, x @ q, method=method) == pytest.approx(1.0, abs=inv_tol)
        assert rsa_similarity(x, 4.0 * x, method=method) == pytest.approx(1.0, abs=inv_tol)
        assert rsa_similarity(x, x + shift, method=method) == pytest.approx(1.0, abs=inv_tol)

    def test_spearman_matches_scipy_with_ties(self) -> None:
        x = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]],
            dtype=torch.float64,
        )
        y = torch.tensor(
            [[0.0, 1.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [0.0, 1.0]],
            dtype=torch.float64,
        )
        xc = x - x.mean(dim=0, keepdim=True)
        yc = y - y.mean(dim=0, keepdim=True)
        cov_x = (xc @ xc.T) / 4.0
        cov_y = (yc @ yc.T) / 4.0

        sp_res = cast(
            "tuple[float, float]",
            scipy.stats.spearmanr(  # pyright: ignore[reportUnknownMemberType]
                cov_x.reshape(-1).numpy(),
                cov_y.reshape(-1).numpy(),
            ),
        )
        expected = float(sp_res[0])
        assert rsa_similarity(x, y, method="spearman") == pytest.approx(expected, abs=1e-12)

    def test_constant_input_and_invalid_method(self) -> None:
        const = torch.ones((12, 4), dtype=torch.float64)
        x = _random_representations(12, 4, seed=11)
        assert rsa_similarity(const, x, method="pearson") == 0.0
        assert rsa_similarity(const, x, method="spearman") == 0.0

        bad_method = cast("Literal['pearson', 'spearman']", "kendall")
        with pytest.raises(ValueError, match=r"method must be"):
            rsa_similarity(x, x, method=bad_method)


class TestDivergenceGap:
    def test_cka_vs_msa_blind_spot_positive_gap(self) -> None:
        gen = torch.Generator().manual_seed(42)
        n = 64
        dominant = 10.0 * torch.randn((n, 6), generator=gen, dtype=torch.float64)
        minor = 0.05 * torch.randn((n, 2), generator=gen, dtype=torch.float64)
        x = torch.cat([dominant, minor], dim=1)
        y = torch.cat([dominant, 20.0 * minor], dim=1)

        cka_val = linear_cka(x, y)
        g_a = torch.diag(
            torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
        )
        g_b = torch.diag(
            torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 400.0, 400.0], dtype=torch.float64)
        )
        spd_res = compare_spd_metrics(g_a, g_b, eps=1e-6)
        gap = divergence_gap(cka_val, spd_res.msa_similarity)

        assert cka_val > 0.95
        assert spd_res.msa_similarity < 0.1
        assert gap == pytest.approx(cka_val - spd_res.msa_similarity, abs=1e-12)
        assert gap > 0.85


class TestBootstrapCi:
    def test_determinism_and_sequence_tensor_parity(self) -> None:
        vals_list = [0.1, 0.25, 0.3, 0.45, 0.6, 0.72, 0.81, 0.9]
        vals_tensor = torch.tensor(vals_list, dtype=torch.float64)

        ci_a = bootstrap_ci(vals_list, n_resamples=500, alpha=0.05, seed=123)
        ci_b = bootstrap_ci(vals_tensor, n_resamples=500, alpha=0.05, seed=123)

        assert ci_a == ci_b
        assert ci_a[0] <= sum(vals_list) / len(vals_list) <= ci_a[1]

    def test_chunked_bootstrap_matches_vectorized(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vals = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8]
        ci_vec = bootstrap_ci(vals, n_resamples=120, alpha=0.05, seed=77)
        monkeypatch.setattr(bootstrap_mod, "_MAX_VECTORIZED_ELEMENTS", 200)
        ci_chunked = bootstrap_ci(vals, n_resamples=120, alpha=0.05, seed=77)
        assert ci_chunked[0] == pytest.approx(ci_vec[0], abs=1e-12)
        assert ci_chunked[1] == pytest.approx(ci_vec[1], abs=1e-12)

    def test_monotonic_shrinking_ci_width_with_sample_size(self) -> None:
        gen = torch.Generator().manual_seed(99)
        population = torch.randn((2500,), generator=gen, dtype=torch.float64)

        low_small, high_small = bootstrap_ci(population[:25], n_resamples=1000, seed=42)
        low_med, high_med = bootstrap_ci(population[:250], n_resamples=1000, seed=42)
        low_large, high_large = bootstrap_ci(population[:2500], n_resamples=1000, seed=42)

        width_small = high_small - low_small
        width_med = high_med - low_med
        width_large = high_large - low_large

        assert width_small > width_med > width_large > 0.0

    def test_constant_and_single_element_inputs(self) -> None:
        assert bootstrap_ci([0.5, 0.5, 0.5], n_resamples=200, seed=7) == (0.5, 0.5)
        assert bootstrap_ci([0.3], n_resamples=200, seed=7) == (0.3, 0.3)

    def test_invalid_bootstrap_inputs_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"non-empty"):
            bootstrap_ci([])
        with pytest.raises(ValueError, match=r"must be 1D"):
            bootstrap_ci(torch.ones((2, 2)))
        with pytest.raises(ValueError, match=r"finite"):
            bootstrap_ci([0.1, math.nan])
        with pytest.raises(ValueError, match=r"n_resamples"):
            bootstrap_ci([0.1, 0.2], n_resamples=0)
        with pytest.raises(ValueError, match=r"alpha"):
            bootstrap_ci([0.1, 0.2], alpha=0.0)
        with pytest.raises(ValueError, match=r"alpha"):
            bootstrap_ci([0.1, 0.2], alpha=1.0)

    def test_ci_width_monotonic_in_alpha_and_affine_equivariant(self) -> None:
        gen = torch.Generator().manual_seed(314)
        vals = torch.randn((120,), generator=gen, dtype=torch.float64)

        ci_99 = bootstrap_ci(vals, n_resamples=800, alpha=0.01, seed=42)
        ci_95 = bootstrap_ci(vals, n_resamples=800, alpha=0.05, seed=42)
        ci_80 = bootstrap_ci(vals, n_resamples=800, alpha=0.20, seed=42)

        assert ci_99[0] <= ci_95[0] <= ci_80[0] <= ci_80[1] <= ci_95[1] <= ci_99[1]
        assert (ci_99[1] - ci_99[0]) > (ci_95[1] - ci_95[0]) > (ci_80[1] - ci_80[0])

        scale, shift = 3.5, -1.25
        ci_affine = bootstrap_ci(vals * scale + shift, n_resamples=800, alpha=0.05, seed=42)
        assert ci_affine[0] == pytest.approx(ci_95[0] * scale + shift, abs=1e-12)
        assert ci_affine[1] == pytest.approx(ci_95[1] * scale + shift, abs=1e-12)
