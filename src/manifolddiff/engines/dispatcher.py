"""3-Tier Automatic Differentiation dispatcher for neural tangent computation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import torch
from torch.autograd import forward_ad
from torch.nn.attention import SDPBackend, sdpa_kernel

if TYPE_CHECKING:
    from collections.abc import Callable

ADBackendName = Literal["exact_dual_jvp", "local_vjp", "central_fd"]
_MAX_EXACT_JVP_SEQ_LEN = 512
_MIN_RMS_FLOOR = 1e-6
_FD_WARNING_THRESHOLD = 0.05
_FD_REL_STEP = 1e-3
_NORM_EPS = 1e-12

_make_dual = cast(
    "Callable[[torch.Tensor, torch.Tensor], torch.Tensor]",
    getattr(forward_ad, "make_dual"),  # noqa: B009
)
_unpack_dual = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]",
    getattr(forward_ad, "unpack_dual"),  # noqa: B009
)


@dataclass(frozen=True)
class TangentResult:
    """Container for projected directional derivatives and AD provenance."""

    tangents: torch.Tensor
    backend: ADBackendName
    fd_rel_error: float | None = None
    fd_warning: bool = False


def select_ad_backend(
    is_quantized: bool,  # noqa: FBT001
    seq_len: int,
    d_out: int,
    probes: int,
    force_backend: ADBackendName | Literal["auto"] = "auto",
) -> ADBackendName:
    """Select the optimal differentiation backend for the given model and shape regime.

    Routing policy:
      1. Quantized / non-AD layers -> ``"central_fd"``
      2. ``seq_len <= 512`` and ``d_out >= probes`` -> ``"exact_dual_jvp"``
      3. ``d_out < probes`` -> ``"local_vjp"``
      4. Otherwise (long sequence with large output dim) -> ``"central_fd"``
    """
    if seq_len < 0:
        msg = f"seq_len must be non-negative, got {seq_len}."
        raise ValueError(msg)
    if d_out <= 0:
        msg = f"d_out must be positive, got {d_out}."
        raise ValueError(msg)
    if probes <= 0:
        msg = f"probes must be positive, got {probes}."
        raise ValueError(msg)

    if force_backend != "auto":
        return force_backend
    if is_quantized:
        return "central_fd"
    if seq_len <= _MAX_EXACT_JVP_SEQ_LEN and d_out >= probes:
        return "exact_dual_jvp"
    if d_out < probes:
        return "local_vjp"
    return "central_fd"


def _validate_x_and_basis(x: torch.Tensor, basis: torch.Tensor) -> tuple[bool, bool]:
    """Validate ``x`` and ``basis`` shapes and return ``(batched, broadcast_last_dim)``."""
    if basis.ndim != 2 or int(basis.shape[1]) <= 0:  # noqa: PLR2004
        msg = f"basis must be 2D with probes > 0, got shape {tuple(basis.shape)}."
        raise ValueError(msg)

    basis_rows = int(basis.shape[0])
    if x.ndim == 1:
        if basis_rows != int(x.shape[0]):
            msg = f"basis rows ({basis_rows}) must match x length ({int(x.shape[0])})."
            raise ValueError(msg)
        return False, False
    if basis_rows == int(x.shape[-1]):
        return True, True
    sample_numel = math.prod(int(dim) for dim in x.shape[1:])
    if basis_rows == sample_numel:
        return True, False
    if basis_rows == x.numel():
        return False, False
    msg = (
        f"basis rows ({basis_rows}) must match x.shape[-1] ({int(x.shape[-1])}), "
        f"per-sample size ({sample_numel}), or x.numel() ({x.numel()})."
    )
    raise ValueError(msg)


def _expand_probe(
    x: torch.Tensor,
    probe_vec: torch.Tensor,
    *,
    batched: bool,
    broadcast_last_dim: bool,
) -> torch.Tensor:
    """Expand a probe column to match ``x.shape``."""
    if x.ndim == 1:
        return probe_vec
    if broadcast_last_dim:
        view_shape = (1,) * (x.ndim - 1) + (int(x.shape[-1]),)
        return probe_vec.view(view_shape).expand_as(x)
    if batched:
        sample_view = (1, *(int(dim) for dim in x.shape[1:]))
        return probe_vec.reshape(sample_view).expand_as(x)
    return probe_vec.reshape(x.shape)


def _flatten_output(y: torch.Tensor, *, batched: bool, batch_size: int) -> torch.Tensor:
    """Flatten output tensor to ``(d_out,)`` or ``(batch, d_out)``."""
    if batched:
        return y.reshape(batch_size, -1)
    return y.reshape(-1)


class ExactDualJVPBackend:
    """Tier 1 backend: exact forward-mode dual JVP under math SDPA."""

    def compute(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
    ) -> TangentResult:
        """Compute exact tangents via ``sdpa_kernel(MATH)`` + ``forward_ad.dual_level()``."""
        batched, broadcast_last_dim = _validate_x_and_basis(x, basis)
        probes = int(basis.shape[1])
        batch_size = int(x.shape[0]) if batched else 1

        cols: list[torch.Tensor] = []
        with (
            torch.inference_mode(mode=False),
            torch.no_grad(),
            sdpa_kernel(SDPBackend.MATH),
            forward_ad.dual_level(),
        ):
            x_primal = x.detach().clone()
            basis_local = basis.detach().to(device=x.device, dtype=x.dtype).clone()

            for j in range(probes):
                tangent_in = _expand_probe(
                    x_primal,
                    basis_local[:, j],
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
                dual_in = _make_dual(x_primal, tangent_in)
                dual_out = fn(dual_in)
                primal_out, tangent_out = _unpack_dual(dual_out)
                if tangent_out is None:
                    tangent_out = torch.zeros_like(primal_out)
                cols.append(_flatten_output(tangent_out, batched=batched, batch_size=batch_size))

        tangents = torch.stack(cols, dim=-1)
        return TangentResult(tangents=tangents, backend="exact_dual_jvp")


class LocalVJPBackend:
    """Tier 2 backend: reverse-mode VJP over output coordinates (FlashAttention-safe)."""

    def compute(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
    ) -> TangentResult:
        """Compute exact tangents by pulling back each output coordinate via reverse AD."""
        batched, broadcast_last_dim = _validate_x_and_basis(x, basis)
        batch_size = int(x.shape[0]) if batched else 1

        with torch.inference_mode(mode=False), torch.enable_grad():
            x_req = x.detach().clone()
            x_req.requires_grad = True
            basis_local = basis.detach().to(device=x.device, dtype=x.dtype)
            y = fn(x_req)
            y_flat = _flatten_output(y, batched=batched, batch_size=batch_size)
            d_out = int(y_flat.shape[-1])
            probes = int(basis_local.shape[1])

            if not y_flat.requires_grad:
                zero_shape = (batch_size, d_out, probes) if batched else (d_out, probes)
                zeros = torch.zeros(zero_shape, device=y_flat.device, dtype=y_flat.dtype)
                return TangentResult(tangents=zeros, backend="local_vjp")

            rows: list[torch.Tensor] = []
            for coord in range(d_out):
                grad_out = torch.zeros_like(y_flat)
                if batched:
                    grad_out[:, coord] = 1.0
                else:
                    grad_out[coord] = 1.0

                grad_result = cast(
                    "tuple[torch.Tensor | None, ...]",
                    torch.autograd.grad(
                        y_flat,
                        x_req,
                        grad_outputs=grad_out,
                        retain_graph=coord < d_out - 1,
                        allow_unused=True,
                    ),
                )
                grad_x_opt = grad_result[0]
                grad_x = torch.zeros_like(x_req) if grad_x_opt is None else grad_x_opt

                if batched and broadcast_last_dim:
                    d_in = int(x_req.shape[-1])
                    grad_summed = grad_x.reshape(batch_size, -1, d_in).sum(dim=1)
                    row = torch.matmul(grad_summed, basis_local)
                elif batched:
                    grad_per_sample = grad_x.reshape(batch_size, -1)
                    row = torch.matmul(grad_per_sample, basis_local)
                else:
                    row = torch.matmul(grad_x.reshape(-1), basis_local)
                rows.append(row.detach())

        tangents = torch.stack(rows, dim=-2)
        return TangentResult(tangents=tangents, backend="local_vjp")


class CentralFDBackend:
    """Tier 3 backend: RMS-scaled central finite differences with optional convergence audit."""

    def __init__(
        self,
        *,
        rel_step: float = _FD_REL_STEP,
        audit_convergence: bool = False,
        warning_threshold: float = _FD_WARNING_THRESHOLD,
    ) -> None:
        """Configure step size scaling and convergence audit thresholds."""
        if rel_step <= 0.0:
            msg = f"rel_step must be positive, got {rel_step}."
            raise ValueError(msg)
        if warning_threshold <= 0.0:
            msg = f"warning_threshold must be positive, got {warning_threshold}."
            raise ValueError(msg)
        self._rel_step = rel_step
        self._audit_convergence = audit_convergence
        self._warning_threshold = warning_threshold

    def _eval_step(  # noqa: PLR0913
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
        step: float,
        *,
        batched: bool,
        broadcast_last_dim: bool,
    ) -> torch.Tensor:
        probes = int(basis.shape[1])
        batch_size = int(x.shape[0]) if batched else 1
        inv_two_h = 0.5 / step

        cols: list[torch.Tensor] = []
        for j in range(probes):
            direction = _expand_probe(
                x,
                basis[:, j],
                batched=batched,
                broadcast_last_dim=broadcast_last_dim,
            )
            delta = direction * step
            y_pos = fn(x + delta)
            y_neg = fn(x - delta)
            if y_pos.dtype in {torch.float16, torch.bfloat16}:
                diff = (y_pos.to(torch.float32) - y_neg.to(torch.float32)) * inv_two_h
            else:
                diff = (y_pos - y_neg) * inv_two_h
            cols.append(_flatten_output(diff, batched=batched, batch_size=batch_size))
        return torch.stack(cols, dim=-1)

    def _compute_fd_step(  # noqa: PLR0913
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
        rms: float,
        *,
        batched: bool,
        broadcast_last_dim: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
        """Evaluate FD perturbations in float32 where supported, else ULP-safe fallback."""
        base_step = self._rel_step * max(rms, _MIN_RMS_FLOOR)
        if x.dtype in {torch.float16, torch.bfloat16}:
            eps_dtype = float(torch.finfo(x.dtype).eps)
            ulp_step = 2.0 * eps_dtype * math.sqrt(float(basis.shape[0])) * max(rms, _MIN_RMS_FLOOR)
            safe_step = max(base_step, ulp_step)
            x_f32 = x.detach().to(torch.float32)
            basis_f32 = basis.detach().to(device=x.device, dtype=torch.float32)
            try:
                tangents_h = self._eval_step(
                    fn,
                    x_f32,
                    basis_f32,
                    base_step,
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
            except RuntimeError:
                basis_native = basis.detach().to(device=x.device, dtype=x.dtype)
                tangents_h = self._eval_step(
                    fn,
                    x,
                    basis_native,
                    safe_step,
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
                return x, basis_native, safe_step, tangents_h

            # If fn internally downcast float32 inputs to bfloat16/float16 (e.g. Linear4bit),
            # base_step can underflow ULP to exact zero; retry with ULP-safe step if non-zero.
            if float(tangents_h.abs().max().item()) == 0.0 and safe_step > base_step:
                tangents_safe = self._eval_step(
                    fn,
                    x_f32,
                    basis_f32,
                    safe_step,
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
                if float(tangents_safe.abs().max().item()) > 0.0:
                    return x_f32, basis_f32, safe_step, tangents_safe
            return x_f32, basis_f32, base_step, tangents_h

        basis_local = basis.detach().to(device=x.device, dtype=x.dtype)
        tangents_h = self._eval_step(
            fn,
            x,
            basis_local,
            base_step,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
        )
        return x, basis_local, base_step, tangents_h

    def compute(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
    ) -> TangentResult:
        """Compute central finite-difference tangents with optional ``h`` vs. ``h/2`` audit."""
        batched, broadcast_last_dim = _validate_x_and_basis(x, basis)

        with torch.inference_mode():
            x_f64 = x.detach().to(torch.float64)
            rms = math.sqrt(float(torch.mean(x_f64 * x_f64).item()))
            x_eval, basis_eval, step, tangents_h = self._compute_fd_step(
                fn,
                x,
                basis,
                rms,
                batched=batched,
                broadcast_last_dim=broadcast_last_dim,
            )

            if not self._audit_convergence:
                return TangentResult(
                    tangents=tangents_h,
                    backend="central_fd",
                    fd_rel_error=None,
                    fd_warning=False,
                )

            tangents_half = self._eval_step(
                fn,
                x_eval,
                basis_eval,
                step * 0.5,
                batched=batched,
                broadcast_last_dim=broadcast_last_dim,
            )
            diff_f64 = (tangents_h - tangents_half).to(torch.float64)
            ref_f64 = tangents_half.to(torch.float64)
            diff_norm = math.sqrt(float(torch.sum(diff_f64 * diff_f64).item()))
            ref_norm = math.sqrt(float(torch.sum(ref_f64 * ref_f64).item()))
            rel_err = 0.0 if diff_norm == 0.0 else diff_norm / max(ref_norm, _NORM_EPS)
            return TangentResult(
                tangents=tangents_h,
                backend="central_fd",
                fd_rel_error=rel_err,
                fd_warning=rel_err > self._warning_threshold,
            )


def compute_tangents(  # noqa: PLR0913
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    basis: torch.Tensor,
    *,
    is_quantized: bool = False,
    seq_len: int = 1,
    d_out: int | None = None,
    force_backend: ADBackendName | Literal["auto"] = "auto",
    audit_fd: bool = False,
) -> TangentResult:
    """Dispatch tangent computation across the 3-tier AD stack with automatic FD fallback."""
    batched, _ = _validate_x_and_basis(x, basis)
    probes = int(basis.shape[1])

    if d_out is None:
        with torch.inference_mode():
            primal = fn(x)
            batch_size = int(x.shape[0]) if batched else 1
            flat_primal = _flatten_output(primal, batched=batched, batch_size=batch_size)
            inferred_d_out = int(flat_primal.shape[-1])
    else:
        inferred_d_out = d_out

    backend = select_ad_backend(
        is_quantized,
        seq_len=seq_len,
        d_out=inferred_d_out,
        probes=probes,
        force_backend=force_backend,
    )

    if backend == "exact_dual_jvp":
        try:
            return ExactDualJVPBackend().compute(fn, x, basis)
        except NotImplementedError:
            return CentralFDBackend(audit_convergence=audit_fd).compute(fn, x, basis)
    if backend == "local_vjp":
        return LocalVJPBackend().compute(fn, x, basis)
    return CentralFDBackend(audit_convergence=audit_fd).compute(fn, x, basis)
