from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import scipy.linalg
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from manifolddiff.metrics import (
    SPDMetricsResult,
    aggregate_msa,
    compare_spd_metrics,
    generalized_eigenvalues,
    regularize_spd,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_linalg_qr = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]",
    torch.linalg.qr,  # pyright: ignore[reportUnknownMemberType]
)
_linalg_eigvalsh = cast(
    "Callable[[torch.Tensor], torch.Tensor]",
    torch.linalg.eigvalsh,  # pyright: ignore[reportUnknownMemberType]
)
_linalg_inv = cast(
    "Callable[[torch.Tensor], torch.Tensor]",
    torch.linalg.inv,  # pyright: ignore[reportUnknownMemberType]
)


def _make_spd(dim: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    spd = mat @ mat.T + 0.25 * torch.eye(dim, dtype=torch.float64)
    return scale * spd


def _make_orthogonal(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    q, _ = _linalg_qr(mat)
    return q


def _scipy_gen_eigvals_desc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    raw = cast(
        "np.ndarray[tuple[int], np.dtype[np.float64]]",
        scipy.linalg.eigh(  # pyright: ignore[reportUnknownMemberType]
            a.numpy(),
            b.numpy(),
            eigvals_only=True,
        ),
    )
    ordered = [float(val) for val in np.asarray(raw, dtype=np.float64)[::-1]]
    return torch.tensor(ordered, dtype=torch.float64)


@st.composite
def _spd_matrix_strategy(draw: st.DrawFn, dim: int) -> torch.Tensor:
    values = draw(
        st.lists(
            st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
            min_size=dim * dim,
            max_size=dim * dim,
        )
    )
    jitter = draw(st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False))
    mat = torch.tensor(values, dtype=torch.float64).reshape(dim, dim)
    return mat @ mat.T + jitter * torch.eye(dim, dtype=torch.float64)


class TestRegularizeSpd:
    def test_symmetrizes_and_casts_to_float64(self) -> None:
        raw = torch.tensor([[2.0, 1.0], [3.0, 4.0]], dtype=torch.float32)
        reg, degenerate = regularize_spd(raw, eps=1e-5)

        assert not degenerate
        assert reg.dtype == torch.float64
        expected_sym = torch.tensor([[2.0, 2.0], [2.0, 4.0]], dtype=torch.float64)
        expected = expected_sym + (1e-5 * 6.0 / 2.0) * torch.eye(2, dtype=torch.float64)
        assert torch.allclose(reg, expected, atol=1e-12, rtol=1e-12)
        assert torch.allclose(reg, reg.T, atol=0.0)

    def test_zero_matrix_returns_degenerate_fallback(self) -> None:
        zeros = torch.zeros((4, 4), dtype=torch.float64)
        reg, degenerate = regularize_spd(zeros, eps=1e-5)

        assert degenerate
        assert reg.dtype == torch.float64
        assert torch.isfinite(reg).all()
        eigvals = _linalg_eigvalsh(reg)
        assert bool((eigvals > 0.0).all().item())

    def test_non_finite_matrix_returns_degenerate_fallback(self) -> None:
        bad = torch.eye(3, dtype=torch.float64)
        bad[0, 1] = float("nan")
        reg, degenerate = regularize_spd(bad, eps=1e-5)

        assert degenerate
        assert torch.isfinite(reg).all()
        assert bool((_linalg_eigvalsh(reg) > 0.0).all().item())

    @pytest.mark.parametrize(
        ("tensor", "eps"),
        [
            (torch.ones((3,), dtype=torch.float64), 1e-5),
            (torch.ones((2, 3), dtype=torch.float64), 1e-5),
            (torch.empty((0, 0), dtype=torch.float64), 1e-5),
            (torch.eye(2, dtype=torch.float64), -1e-5),
        ],
    )
    def test_invalid_inputs_raise_value_error(self, tensor: torch.Tensor, eps: float) -> None:
        with pytest.raises(ValueError, match=r"must be"):
            regularize_spd(tensor, eps=eps)


class TestGeneralizedEigenvaluesAndMetrics:
    @pytest.mark.parametrize("dim", [2, 4, 8, 16, 24])
    def test_matches_scipy_generalized_eigh(self, dim: int) -> None:
        a = _make_spd(dim, seed=100 + dim)
        b = _make_spd(dim, seed=200 + dim)
        eps = 1e-5

        eigvals, degenerate = generalized_eigenvalues(a, b, eps=eps)
        a_reg, _ = regularize_spd(a, eps=eps)
        b_reg, _ = regularize_spd(b, eps=eps)
        scipy_eigs = _scipy_gen_eigvals_desc(a_reg, b_reg)

        assert not degenerate
        assert eigvals.dtype == torch.float64
        assert torch.allclose(eigvals, scipy_eigs, atol=1e-10, rtol=1e-10)
        assert bool(torch.all(eigvals[:-1] >= eigvals[1:]).item())

    def test_exact_diagonal_analytical_oracle(self) -> None:
        a_diag = torch.tensor([1.0, 4.0, 16.0], dtype=torch.float64)
        b_diag = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float64)
        a = torch.diag(a_diag)
        b = torch.diag(b_diag)

        result = compare_spd_metrics(a, b, eps=0.0)
        assert isinstance(result, SPDMetricsResult)
        assert not result.degenerate_flag

        expected_eigs = (16.0, 2.0, 0.5)
        assert len(result.top_gen_eigvals) == 3
        assert result.top_gen_eigvals == pytest.approx(expected_eigs, rel=1e-12, abs=1e-12)

        lam_max, lam_min = 16.0, 0.5
        expected_sim = math.sqrt(lam_min / lam_max)
        expected_dist = 1.0 - expected_sim
        expected_hilbert = math.log(lam_max / lam_min)
        expected_airm = math.sqrt(sum(math.log(v) ** 2 for v in expected_eigs))
        expected_log_euclid = math.sqrt(
            sum(
                (math.log(float(x)) - math.log(float(y))) ** 2
                for x, y in zip(a_diag, b_diag, strict=True)
            )
        )
        expected_bw = math.sqrt(
            sum(
                (math.sqrt(float(x)) - math.sqrt(float(y))) ** 2
                for x, y in zip(a_diag, b_diag, strict=True)
            )
        )

        assert result.msa_distance == pytest.approx(expected_dist, abs=1e-12)
        assert result.msa_similarity == pytest.approx(expected_sim, abs=1e-12)
        assert result.hilbert_distance == pytest.approx(expected_hilbert, abs=1e-12)
        assert result.msa_distance == pytest.approx(
            1.0 - math.exp(-result.hilbert_distance / 2.0), abs=1e-12
        )
        assert result.airm_distance == pytest.approx(expected_airm, abs=1e-12)
        assert result.log_euclid_distance == pytest.approx(expected_log_euclid, abs=1e-12)
        assert result.bures_w_distance == pytest.approx(expected_bw, abs=1e-12)

        assert result.cond_a == pytest.approx(16.0, abs=1e-12)
        assert result.cond_b == pytest.approx(2.0, abs=1e-12)
        assert result.logdet_a == pytest.approx(math.log(64.0), abs=1e-12)
        assert result.logdet_b == pytest.approx(math.log(4.0), abs=1e-12)
        assert result.eff_rank_a == pytest.approx((21.0**2) / (1.0 + 16.0 + 256.0), abs=1e-12)
        assert result.eff_rank_b == pytest.approx((5.0**2) / (4.0 + 4.0 + 1.0), abs=1e-12)

    def test_top_gen_eigvals_caps_at_16(self) -> None:
        a = _make_spd(24, seed=11)
        b = _make_spd(24, seed=22)
        res = compare_spd_metrics(a, b)
        assert len(res.top_gen_eigvals) == 16
        assert all(
            res.top_gen_eigvals[i] >= res.top_gen_eigvals[i + 1]
            for i in range(len(res.top_gen_eigvals) - 1)
        )

    def test_shape_mismatch_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"shapes must match"):
            generalized_eigenvalues(torch.eye(3), torch.eye(4))
        with pytest.raises(ValueError, match=r"shapes must match"):
            compare_spd_metrics(torch.eye(3), torch.eye(4))


class TestSpdPropertiesHypothesis:
    @settings(max_examples=40, deadline=None)
    @given(
        a=_spd_matrix_strategy(dim=4),
        b=_spd_matrix_strategy(dim=4),
        c=_spd_matrix_strategy(dim=4),
        scale=st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False),
        rot_seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_metric_axioms_and_invariances(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        scale: float,
        rot_seed: int,
    ) -> None:
        res_aa = compare_spd_metrics(a, a)
        res_ab = compare_spd_metrics(a, b)
        res_ba = compare_spd_metrics(b, a)
        res_bc = compare_spd_metrics(b, c)
        res_ac = compare_spd_metrics(a, c)

        # Boundedness
        assert 0.0 <= res_ab.msa_distance <= 1.0
        assert 0.0 <= res_ab.msa_similarity <= 1.0
        assert res_ab.msa_distance + res_ab.msa_similarity == pytest.approx(1.0, abs=1e-12)
        assert res_ab.hilbert_distance >= 0.0
        assert res_ab.airm_distance >= 0.0
        assert res_ab.log_euclid_distance >= 0.0
        assert res_ab.bures_w_distance >= 0.0
        assert 1.0 - 1e-12 <= res_ab.eff_rank_a <= 4.0 + 1e-12
        assert res_ab.cond_a >= 1.0 - 1e-12

        # Identity
        assert res_aa.msa_distance == pytest.approx(0.0, abs=1e-10)
        assert res_aa.msa_similarity == pytest.approx(1.0, abs=1e-10)
        assert res_aa.hilbert_distance == pytest.approx(0.0, abs=1e-10)
        assert res_aa.airm_distance == pytest.approx(0.0, abs=1e-10)
        assert res_aa.log_euclid_distance == pytest.approx(0.0, abs=1e-10)
        assert res_aa.bures_w_distance == pytest.approx(0.0, abs=1e-10)

        # Symmetry
        assert res_ab.msa_distance == pytest.approx(res_ba.msa_distance, abs=1e-10)
        assert res_ab.hilbert_distance == pytest.approx(res_ba.hilbert_distance, abs=1e-10)
        assert res_ab.airm_distance == pytest.approx(res_ba.airm_distance, abs=1e-10)
        assert res_ab.log_euclid_distance == pytest.approx(res_ba.log_euclid_distance, abs=1e-10)
        assert res_ab.bures_w_distance == pytest.approx(res_ba.bures_w_distance, abs=1e-10)

        # Conformal / scale invariance
        res_scaled = compare_spd_metrics(scale * a, b)
        assert res_scaled.msa_distance == pytest.approx(res_ab.msa_distance, abs=1e-10)
        assert res_scaled.hilbert_distance == pytest.approx(res_ab.hilbert_distance, abs=1e-10)

        # Orthogonal conjugation invariance
        q = _make_orthogonal(4, seed=rot_seed)
        res_rot = compare_spd_metrics(q.T @ a @ q, q.T @ b @ q)
        assert res_rot.msa_distance == pytest.approx(res_ab.msa_distance, abs=1e-10)
        assert res_rot.hilbert_distance == pytest.approx(res_ab.hilbert_distance, abs=1e-10)
        assert res_rot.airm_distance == pytest.approx(res_ab.airm_distance, abs=1e-10)

        # Triangle inequality
        assert res_ac.msa_distance <= res_ab.msa_distance + res_bc.msa_distance + 1e-10


class TestDegeneracyAndFallbacks:
    @pytest.mark.parametrize("eps", [1e-5, 0.0])
    def test_rank_one_matrices_no_nan_inf_or_linalg_error(self, eps: float) -> None:
        v1 = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float64)
        v2 = torch.tensor([[4.0], [-1.0], [0.5], [2.0]], dtype=torch.float64)
        a = v1 @ v1.T
        b = v2 @ v2.T

        result = compare_spd_metrics(a, b, eps=eps)
        assert 0.0 <= result.msa_distance <= 1.0
        assert 0.0 <= result.msa_similarity <= 1.0
        for value in (
            result.msa_distance,
            result.msa_similarity,
            result.hilbert_distance,
            result.airm_distance,
            result.log_euclid_distance,
            result.bures_w_distance,
            result.cond_a,
            result.cond_b,
            result.logdet_a,
            result.logdet_b,
            result.eff_rank_a,
            result.eff_rank_b,
            *result.top_gen_eigvals,
        ):
            assert math.isfinite(value)

    def test_zero_matrices_set_degenerate_flag_and_stay_finite(self) -> None:
        z = torch.zeros((6, 6), dtype=torch.float64)
        a = _make_spd(6, seed=7)

        res_zz = compare_spd_metrics(z, z)
        assert res_zz.degenerate_flag
        assert res_zz.msa_distance == pytest.approx(0.0, abs=1e-12)
        assert res_zz.msa_similarity == pytest.approx(1.0, abs=1e-12)

        res_za = compare_spd_metrics(z, a)
        assert res_za.degenerate_flag
        assert math.isfinite(res_za.msa_distance)
        assert math.isfinite(res_za.bures_w_distance)

    def test_indefinite_matrix_forces_eigh_fallback_without_error(self) -> None:
        a = torch.diag(torch.tensor([10.0, 1.0, 0.1, -1e-2], dtype=torch.float64))
        b = torch.diag(torch.tensor([5.0, 2.0, 0.2, -1e-2], dtype=torch.float64))

        res = compare_spd_metrics(a, b, eps=0.0)
        assert res.degenerate_flag is True
        assert 0.0 <= res.msa_distance <= 1.0
        assert math.isfinite(res.hilbert_distance)
        assert math.isfinite(res.airm_distance)
        assert math.isfinite(res.log_euclid_distance)
        assert math.isfinite(res.bures_w_distance)


class TestAggregateMsa:
    def test_monte_carlo_mean(self) -> None:
        dists = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
        msa_dist, msa_sim = aggregate_msa(dists)
        assert msa_dist == pytest.approx(0.25, abs=1e-12)
        assert msa_sim == pytest.approx(0.75, abs=1e-12)

    def test_cubature_weighted_average(self) -> None:
        dists = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        weights = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64)
        msa_dist, msa_sim = aggregate_msa(dists, weights=weights)
        assert msa_dist == pytest.approx(0.5, abs=1e-12)
        assert msa_sim == pytest.approx(0.5, abs=1e-12)

    def test_invalid_aggregate_inputs_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"non-empty 1D"):
            aggregate_msa(torch.empty((0,), dtype=torch.float64))
        with pytest.raises(ValueError, match=r"non-empty 1D"):
            aggregate_msa(torch.zeros((2, 2), dtype=torch.float64))
        with pytest.raises(ValueError, match=r"finite"):
            aggregate_msa(torch.tensor([0.1, float("nan")], dtype=torch.float64))
        with pytest.raises(ValueError, match=r"must match"):
            aggregate_msa(
                torch.tensor([0.1, 0.2], dtype=torch.float64),
                weights=torch.tensor([1.0], dtype=torch.float64),
            )
        with pytest.raises(ValueError, match=r"non-negative"):
            aggregate_msa(
                torch.tensor([0.1, 0.2], dtype=torch.float64),
                weights=torch.tensor([1.0, -0.5], dtype=torch.float64),
            )
        with pytest.raises(ValueError, match=r"strictly positive"):
            aggregate_msa(
                torch.tensor([0.1, 0.2], dtype=torch.float64),
                weights=torch.tensor([0.0, 0.0], dtype=torch.float64),
            )


class TestRiemannianGroupInvariances:
    """Verify GL(k) congruence, inversion, and non-finite input invariants of SPD metrics."""

    @pytest.mark.parametrize(("dim", "seed"), [(4, 11), (6, 29), (8, 53)])
    def test_gl_congruence_and_inversion_invariance(self, dim: int, seed: int) -> None:
        a = _make_spd(dim, seed=seed)
        b = _make_spd(dim, seed=seed + 100)

        gen = torch.Generator().manual_seed(seed + 200)
        # Non-orthogonal invertible P in GL(k) (well-conditioned via diagonal shift)
        p_mat = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
        p_mat = p_mat + (dim + 1.0) * torch.eye(dim, dtype=torch.float64)

        base = compare_spd_metrics(a, b, eps=0.0)
        congruent = compare_spd_metrics(p_mat.T @ a @ p_mat, p_mat.T @ b @ p_mat, eps=0.0)
        inverted = compare_spd_metrics(_linalg_inv(a), _linalg_inv(b), eps=0.0)

        # GL(k) congruence invariance holds for d_SR, Hilbert projective, and AIRM
        assert congruent.msa_distance == pytest.approx(base.msa_distance, abs=1e-9)
        assert congruent.hilbert_distance == pytest.approx(base.hilbert_distance, abs=1e-9)
        assert congruent.airm_distance == pytest.approx(base.airm_distance, abs=1e-9)

        # Matrix inversion invariance holds for d_SR, Hilbert, AIRM, and Log-Euclidean
        assert inverted.msa_distance == pytest.approx(base.msa_distance, abs=1e-9)
        assert inverted.hilbert_distance == pytest.approx(base.hilbert_distance, abs=1e-9)
        assert inverted.airm_distance == pytest.approx(base.airm_distance, abs=1e-9)
        assert inverted.log_euclid_distance == pytest.approx(base.log_euclid_distance, abs=1e-9)

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_entries_set_degenerate_flag_and_return_finite_metrics(
        self,
        bad_value: float,
    ) -> None:
        a = _make_spd(4, seed=42)
        b = _make_spd(4, seed=43)
        a[1, 2] = bad_value

        res = compare_spd_metrics(a, b)
        assert res.degenerate_flag is True
        assert 0.0 <= res.msa_distance <= 1.0
        assert 0.0 <= res.msa_similarity <= 1.0
        assert math.isfinite(res.hilbert_distance)
        assert math.isfinite(res.airm_distance)
        assert math.isfinite(res.log_euclid_distance)
        assert math.isfinite(res.bures_w_distance)
