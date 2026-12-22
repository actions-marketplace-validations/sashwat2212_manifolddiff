"""Engine A: Continuous Riemannian pullback metric computation and sequence helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, Self, cast

import torch
from torch import nn
from torch.autograd import forward_ad
from torch.nn.attention import SDPBackend, sdpa_kernel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from types import TracebackType

    from torch.utils.hooks import RemovableHandle

BasisMethod = Literal["qr", "pca", "custom"]
_MIN_RANK_DIAG = 1e-10

_linalg_qr = cast(
    "Callable[..., tuple[torch.Tensor, torch.Tensor]]",
    getattr(torch.linalg, "qr"),  # noqa: B009
)
_linalg_svd = cast(
    "Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]",
    getattr(torch.linalg, "svd"),  # noqa: B009
)
_make_dual = cast(
    "Callable[[torch.Tensor, torch.Tensor], torch.Tensor]",
    getattr(forward_ad, "make_dual"),  # noqa: B009
)
_unpack_dual = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]",
    getattr(forward_ad, "unpack_dual"),  # noqa: B009
)


def _orthonormalize_qr(matrix: torch.Tensor) -> torch.Tensor:
    """Orthonormalize columns in float64 with deterministic canonical R-diagonal signs."""
    q_mat, r_mat = _linalg_qr(matrix.to(torch.float64), mode="reduced")
    diag_r = torch.diagonal(r_mat)
    if float(diag_r.abs().min().item()) < _MIN_RANK_DIAG:
        msg = "Tangent basis columns are rank-deficient and cannot be orthonormalized."
        raise ValueError(msg)
    signs = torch.where(diag_r >= 0.0, 1.0, -1.0)
    return q_mat * signs


def _build_pca_basis(dataset: torch.Tensor | None, d_in: int, probes: int) -> torch.Tensor:
    if dataset is None:
        msg = "dataset must be provided when method='pca'."
        raise ValueError(msg)
    if dataset.ndim < 2:  # noqa: PLR2004
        msg = f"dataset must have at least 2 dimensions, got {tuple(dataset.shape)}."
        raise ValueError(msg)
    if dataset.ndim == 2:  # noqa: PLR2004
        flat_dataset = dataset
    elif dataset.ndim == 3 and int(dataset.shape[-1]) == d_in:  # noqa: PLR2004
        flat_dataset = dataset.reshape(-1, d_in)
    else:
        flat_dataset = dataset.reshape(int(dataset.shape[0]), -1)

    if int(flat_dataset.shape[1]) != d_in:
        msg = f"dataset feature dim ({int(flat_dataset.shape[1])}) does not match d_in ({d_in})."
        raise ValueError(msg)
    if int(flat_dataset.shape[0]) < probes:
        msg = (
            f"dataset has {int(flat_dataset.shape[0])} samples, "
            f"fewer than requested probes={probes}."
        )
        raise ValueError(msg)
    data_f64 = flat_dataset.detach().to(device="cpu", dtype=torch.float64)
    centered = data_f64 - data_f64.mean(dim=0, keepdim=True)
    _, _, vh = _linalg_svd(centered, full_matrices=False)
    return vh[:probes].T.contiguous()


def _build_custom_basis(
    custom_basis: torch.Tensor | None,
    d_in: int,
    probes: int,
) -> torch.Tensor:
    if custom_basis is None:
        msg = "custom_basis must be provided when method='custom'."
        raise ValueError(msg)
    if custom_basis.ndim != 2 or tuple(custom_basis.shape) != (d_in, probes):  # noqa: PLR2004
        msg = f"custom_basis must have shape ({d_in}, {probes}), got {tuple(custom_basis.shape)}."
        raise ValueError(msg)
    return _orthonormalize_qr(custom_basis.detach().to(device="cpu", dtype=torch.float64))


def _infer_tangent_dim(x: torch.Tensor) -> int:
    """Return tangent space dimension: ``C*H*W`` for >=4D spatial inputs, else ``x.shape[-1]``."""
    if x.ndim >= 4:  # noqa: PLR2004
        return math.prod(int(dim) for dim in x.shape[1:])
    return int(x.shape[-1])


def build_tangent_basis(  # noqa: PLR0913
    x: torch.Tensor,
    probes: int,
    method: BasisMethod = "qr",
    *,
    seed: int = 42,
    dataset: torch.Tensor | None = None,
    custom_basis: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construct an orthonormal local tangent basis ``V_p`` of shape ``(d_in, probes)``.

    Args:
        x: Reference point tensor of shape ``(d_in,)``, ``(B, d_in)``, ``(B, T, d_in)``,
            or ``(B, C, H, W)``.
        probes: Number of orthonormal tangent directions ``k`` (``1 <= k <= d_in``).
        method: Basis construction strategy: ``"qr"``, ``"pca"``, or ``"custom"``.
        seed: Deterministic seed used when ``method == "qr"``.
        dataset: Calibration tensor compatible with ``x`` required when ``method == "pca"``.
        custom_basis: User-supplied basis of shape ``(d_in, probes)`` when ``method == "custom"``.

    Returns:
        Orthonormal matrix ``V_p`` of shape ``(d_in, probes)`` on ``x.device`` with
        ``V_p.T @ V_p == I_k``.

    """
    if x.ndim < 1:
        msg = f"x must have at least 1 dimension, got shape {tuple(x.shape)}."
        raise ValueError(msg)

    d_in = _infer_tangent_dim(x)
    if probes <= 0 or probes > d_in:
        msg = f"probes must satisfy 1 <= probes <= d_in ({d_in}), got {probes}."
        raise ValueError(msg)

    target_dtype = x.dtype if x.is_floating_point() else torch.float32

    if method == "qr":
        gen = torch.Generator(device="cpu").manual_seed(seed)
        raw = torch.randn((d_in, probes), generator=gen, dtype=torch.float64)
        basis_f64 = _orthonormalize_qr(raw)
    elif method == "pca":
        basis_f64 = _build_pca_basis(dataset, d_in, probes)
    elif method == "custom":
        basis_f64 = _build_custom_basis(custom_basis, d_in, probes)
    else:
        msg = f"Unsupported tangent basis method: {method!r}."
        raise ValueError(msg)

    return basis_f64.to(device=x.device, dtype=target_dtype)


def _make_probe_tangent(
    x: torch.Tensor,
    probe_vec: torch.Tensor,
    *,
    batched: bool,
    broadcast_last_dim: bool,
) -> torch.Tensor:
    """Broadcast or reshape a single probe vector to match ``x.shape``."""
    if x.ndim == 1:
        return probe_vec
    if broadcast_last_dim:
        view_shape = (1,) * (x.ndim - 1) + (int(x.shape[-1]),)
        return probe_vec.view(view_shape).expand_as(x)
    if batched:
        sample_view = (1, *(int(dim) for dim in x.shape[1:]))
        return probe_vec.reshape(sample_view).expand_as(x)
    return probe_vec.reshape(x.shape)


def _resolve_pullback_layout(
    x: torch.Tensor,
    basis: torch.Tensor,
    chunk_size: int,
) -> tuple[bool, bool, int]:
    if basis.ndim != 2 or int(basis.shape[1]) <= 0:  # noqa: PLR2004
        msg = f"basis must be 2D with probes > 0, got shape {tuple(basis.shape)}."
        raise ValueError(msg)
    if chunk_size <= 0:
        msg = f"chunk_size must be positive, got {chunk_size}."
        raise ValueError(msg)

    basis_rows = int(basis.shape[0])
    probes = int(basis.shape[1])

    if x.ndim == 1:
        if basis_rows != int(x.shape[0]):
            msg = f"basis rows ({basis_rows}) must match x length ({int(x.shape[0])})."
            raise ValueError(msg)
        return False, False, probes
    if basis_rows == int(x.shape[-1]):
        return True, True, probes
    sample_numel = math.prod(int(dim) for dim in x.shape[1:])
    if basis_rows == sample_numel:
        return True, False, probes
    if basis_rows == x.numel():
        return False, False, probes
    msg = (
        f"basis rows ({basis_rows}) must match x.shape[-1] ({int(x.shape[-1])}), "
        f"per-sample size ({sample_numel}), or x.numel() ({x.numel()})."
    )
    raise ValueError(msg)


def compute_continuous_pullback(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    basis: torch.Tensor,
    *,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Compute the exact continuous Riemannian pullback metric ``G_phi(p) = J^T J``.

    Uses forward-mode dual numbers (`torch.autograd.forward_ad.dual_level`) with chunked
    probe evaluation and returns the symmetrized Gram matrix in ``torch.float64``.

    Args:
        fn: Differentiable representation map evaluated at ``x``.
        x: Input point ``(d_in,)`` or batch ``(B, ..., d_in)``.
        basis: Orthonormal tangent basis of shape ``(d_in, k)`` (or ``(x.numel(), k)``).
        chunk_size: Number of tangent probes processed per chunk.

    Returns:
        Symmetrized pullback metric tensor in ``torch.float64`` with shape ``(k, k)``
        for unbatched input or ``(B, k, k)`` for batched input.

    """
    batched, broadcast_last_dim, probes = _resolve_pullback_layout(x, basis, chunk_size)
    jacobian_chunks: list[torch.Tensor] = []

    with (
        torch.inference_mode(mode=False),
        torch.no_grad(),
        sdpa_kernel(SDPBackend.MATH),
        forward_ad.dual_level(),
    ):
        x_primal = x.detach().clone()
        basis_local = basis.detach().to(device=x.device, dtype=x.dtype).clone()

        for start in range(0, probes, chunk_size):
            end = min(start + chunk_size, probes)
            chunk_cols: list[torch.Tensor] = []
            for j in range(start, end):
                tangent_in = _make_probe_tangent(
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

                if batched:
                    flat_tan = tangent_out.reshape(int(x_primal.shape[0]), -1)
                else:
                    flat_tan = tangent_out.reshape(-1)
                chunk_cols.append(flat_tan.to(torch.float64))

            jacobian_chunks.append(torch.stack(chunk_cols, dim=-1))

    jacobian = torch.cat(jacobian_chunks, dim=-1)
    metric = torch.matmul(jacobian.transpose(-1, -2), jacobian)
    return 0.5 * (metric + metric.transpose(-1, -2))


class LayerActivationCapture:
    """Context manager capturing named module activations with guaranteed hook cleanup."""

    def __init__(
        self,
        model: nn.Module,
        layer_names: Sequence[str],
        *,
        detach: bool = False,
    ) -> None:
        """Initialize hook targets for ``model``.

        Args:
            model: PyTorch module to instrument.
            layer_names: Module paths as returned by ``model.named_modules()``.
            detach: Whether to detach captured tensors (keep ``False`` under forward AD).

        """
        self._model = model
        self._layer_names = tuple(layer_names)
        self._detach = detach
        self._handles: list[RemovableHandle] = []
        self.activations: dict[str, torch.Tensor] = {}

    @property
    def active_hooks(self) -> int:
        """Number of currently registered forward hooks."""
        return len(self._handles)

    def _remove_all_hooks(self) -> None:
        try:
            for handle in self._handles:
                handle.remove()
        finally:
            self._handles.clear()

    def _make_hook(self, layer_key: str) -> Callable[..., None]:
        def _hook(
            _mod: nn.Module,
            _inputs: tuple[object, ...],
            output: object,
        ) -> None:
            tensor_obj: object = (
                cast("tuple[object, ...]", output)[0] if isinstance(output, tuple) else output
            )
            if not isinstance(tensor_obj, torch.Tensor):
                msg = (
                    f"Layer {layer_key!r} produced non-Tensor output of type "
                    f"{type(tensor_obj).__name__}."
                )
                raise TypeError(msg)
            self.activations[layer_key] = tensor_obj.detach() if self._detach else tensor_obj

        return _hook

    def __enter__(self) -> Self:
        """Register forward hooks on all requested named modules."""
        named_iter = cast("Iterable[tuple[str, nn.Module]]", self._model.named_modules())
        named_modules = dict(named_iter)
        missing = [name for name in self._layer_names if name not in named_modules]
        if missing:
            msg = f"Unknown layer name: {missing[0]!r}."
            raise KeyError(msg)

        self.activations.clear()
        try:
            for name in self._layer_names:
                module = named_modules[name]
                self._handles.append(module.register_forward_hook(self._make_hook(name)))
        except Exception:
            self._remove_all_hooks()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Unregister all forward hooks unconditionally."""
        self._remove_all_hooks()


class SimpleLinearSSM(nn.Module):
    """Pure-PyTorch diagonal S4D/LRU-style continuous-input recurrent layer.

    Uses real-valued 2x2 rotational-damped diagonal state blocks (equivalent to a
    complex diagonal linear recurrence inside the unit disk) so it requires zero
    ``nvcc`` build dependencies and works natively with forward-mode AD on CPU, MPS,
    and CUDA.
    """

    def __init__(
        self,
        d_input: int,
        d_state: int,
        d_output: int | None = None,
        *,
        r_min: float = 0.7,
        r_max: float = 0.99,
    ) -> None:
        """Initialize the diagonal linear state-space recurrence."""
        super().__init__()
        if d_input <= 0 or d_state <= 0:
            msg = f"d_input ({d_input}) and d_state ({d_state}) must be positive."
            raise ValueError(msg)

        out_dim = d_state if d_output is None else d_output
        if out_dim <= 0:
            msg = f"d_output ({out_dim}) must be positive."
            raise ValueError(msg)

        self.d_input = d_input
        self.d_state = d_state
        self.d_output = out_dim

        # Polar parameterization of stable diagonal eigenvalues r * exp(i * theta)
        u_r = torch.rand(d_state)
        r_init = torch.sqrt(u_r * (r_max**2 - r_min**2) + r_min**2)
        self.nu_log = nn.Parameter(torch.log(-torch.log(r_init)))
        self.theta_log = nn.Parameter(torch.log(torch.rand(d_state) * math.pi + 1e-3))

        self.b_re = nn.Linear(d_input, d_state, bias=False)
        self.b_im = nn.Linear(d_input, d_state, bias=False)
        self.out_proj = nn.Linear(2 * d_state, out_dim)
        self.skip_proj = nn.Linear(d_input, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the linear recurrence over ``(seq_len, d_in)`` or ``(batch, seq_len, d_in)``."""
        unbatched = x.ndim == 2  # noqa: PLR2004
        if unbatched:
            seq = x.unsqueeze(0)
        elif x.ndim == 3:  # noqa: PLR2004
            seq = x
        else:
            msg = f"Expected 2D or 3D sequence tensor, got shape {tuple(x.shape)}."
            raise ValueError(msg)

        batch_size, seq_len, _ = seq.shape
        radius = torch.exp(-torch.exp(self.nu_log))
        theta = torch.exp(self.theta_log)
        a_re = radius * torch.cos(theta)
        a_im = radius * torch.sin(theta)
        gamma = torch.sqrt((1.0 - radius * radius).clamp_min(1e-6))

        u_re = self.b_re(seq) * gamma
        u_im = self.b_im(seq) * gamma

        h_re = torch.zeros(batch_size, self.d_state, device=seq.device, dtype=seq.dtype)
        h_im = torch.zeros(batch_size, self.d_state, device=seq.device, dtype=seq.dtype)

        states: list[torch.Tensor] = []
        for step in range(seq_len):
            next_re = a_re * h_re - a_im * h_im + u_re[:, step, :]
            next_im = a_im * h_re + a_re * h_im + u_im[:, step, :]
            h_re, h_im = next_re, next_im
            states.append(torch.cat((h_re, h_im), dim=-1))

        stacked = torch.stack(states, dim=1)
        out = self.out_proj(stacked) + self.skip_proj(seq)
        return out.squeeze(0) if unbatched else out


def extract_sequence_pullback(
    model: nn.Module,
    x: torch.Tensor,
    basis: torch.Tensor,
    *,
    time_index: int = -1,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Extract the continuous pullback metric from a GRU or ``SimpleLinearSSM`` at ``time_index``.

    Args:
        model: Sequence module returning either ``output`` or ``(output, state)`` (e.g. ``nn.GRU``).
        x: Continuous input sequence of shape ``(seq_len, d_in)`` or ``(batch, seq_len, d_in)``.
        basis: Orthonormal tangent basis of shape ``(d_in, k)``.
        time_index: Sequence step whose hidden representation is pulled back (default last step).
        chunk_size: Probe chunk size passed to :func:`compute_continuous_pullback`.

    Returns:
        Pullback metric tensor in ``torch.float64``.

    """
    unbatched = x.ndim == 2  # noqa: PLR2004
    seq_input = x.unsqueeze(0) if unbatched else x

    def _sequence_repr(seq_in: torch.Tensor) -> torch.Tensor:
        raw_out: object = model(seq_in)
        seq_obj: object = (
            cast("tuple[object, ...]", raw_out)[0] if isinstance(raw_out, tuple) else raw_out
        )
        if not isinstance(seq_obj, torch.Tensor):
            msg = f"Expected Tensor sequence output, got {type(seq_obj).__name__}."
            raise TypeError(msg)
        return seq_obj[:, time_index, :]

    metric = compute_continuous_pullback(_sequence_repr, seq_input, basis, chunk_size=chunk_size)
    return metric.squeeze(0) if unbatched else metric
