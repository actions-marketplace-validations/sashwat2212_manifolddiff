"""High-level Python SDK orchestrating ManifoldDiff checkpoint geometry comparisons."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from manifolddiff import __version__
from manifolddiff.engines.continuous import (
    BasisMethod,
    LayerActivationCapture,
    SimpleLinearSSM,
    build_tangent_basis,
    compute_continuous_pullback,
)
from manifolddiff.engines.dispatcher import ADBackendName, compute_tangents
from manifolddiff.engines.statistical import compute_statistical_pullback
from manifolddiff.io.schema import (
    SCHEMA_VERSION,
    DiffReport,
    LayerMetricsRecord,
    ProvenanceMetadata,
    SampleMetricsRecord,
)
from manifolddiff.metrics.baselines import (
    divergence_gap,
    linear_cka,
    rbf_cka,
    rsa_similarity,
)
from manifolddiff.metrics.bootstrap import bootstrap_ci
from manifolddiff.metrics.spd import SPDMetricsResult, aggregate_msa, compare_spd_metrics

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

EngineMode = Literal["continuous", "statistical"]
BaselineMode = Literal["all", "cka", "none"]
DemoStudyName = Literal["rich-vs-lazy", "rnn-vs-ssm"]

_logger = logging.getLogger("manifolddiff")
_MAX_EXACT_JVP_SEQ_LEN = 512
_AD_RANK: dict[ADBackendName, int] = {
    "exact_dual_jvp": 0,
    "local_vjp": 1,
    "central_fd": 2,
}


def _pick_ad_backend(ad_a: ADBackendName, ad_b: ADBackendName) -> ADBackendName:
    return ad_a if _AD_RANK[ad_a] >= _AD_RANK[ad_b] else ad_b


@dataclass(frozen=True, slots=True)
class DiffConfig:
    """Configuration for a ManifoldDiff comparison run."""

    engine: EngineMode = "continuous"
    probes: int = 16
    seed: int = 42
    damping_eps: float = 1e-5
    basis_method: BasisMethod = "qr"
    force_ad: ADBackendName | Literal["auto"] = "auto"
    baselines: BaselineMode = "all"
    seq_len: int = 1
    audit_fd: bool = True
    chunk_size: int = 4096
    bootstrap_resamples: int = 200
    study_id: str = "manifolddiff-study"
    title: str = "ManifoldDiff Geometry Report"
    description: str = ""
    model_a_id: str = "model_a"
    model_a_revision: str = "local"
    model_b_id: str = "model_b"
    model_b_revision: str = "local"


def _detect_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out or "unknown"


def _detect_triton_version() -> str:
    try:
        return metadata.version("triton")
    except metadata.PackageNotFoundError:
        return "not-installed"


def _make_layer_fn(model: nn.Module, layer_name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    def _forward(x: torch.Tensor) -> torch.Tensor:
        with LayerActivationCapture(model, [layer_name]) as cap:
            _ = model(x)
            return cap.activations[layer_name]

    return _forward


def _collect_layer_activations(
    model: nn.Module,
    layer_name: str,
    inputs: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad(), LayerActivationCapture(model, [layer_name]) as cap:
        _ = model(inputs)
        act = cap.activations[layer_name]
    return act.detach().reshape(inputs.shape[0], -1)


@dataclass(frozen=True, slots=True)
class _StatisticalPair:
    lm_head_a: torch.Tensor | None
    lm_head_b: torch.Tensor | None
    lm_head_bias_a: torch.Tensor | None
    lm_head_bias_b: torch.Tensor | None
    is_quantized_a: bool
    is_quantized_b: bool


def _continuous_pullback_via_dispatcher(
    fn: Callable[[torch.Tensor], torch.Tensor],
    sample_x: torch.Tensor,
    basis: torch.Tensor,
    *,
    is_quantized: bool,
    config: DiffConfig,
) -> tuple[torch.Tensor, ADBackendName, bool]:
    use_fast_jvp = (
        config.force_ad in {"auto", "exact_dual_jvp"}
        and not is_quantized
        and config.seq_len <= _MAX_EXACT_JVP_SEQ_LEN
    )
    if use_fast_jvp:
        try:
            g_mat = compute_continuous_pullback(fn, sample_x, basis)
            if g_mat.ndim == 3:  # noqa: PLR2004
                g_mat = g_mat.squeeze(0)
        except NotImplementedError:
            pass
        else:
            return g_mat, "exact_dual_jvp", False

    tan_res = compute_tangents(
        fn,
        sample_x,
        basis,
        is_quantized=is_quantized,
        seq_len=config.seq_len,
        force_backend=config.force_ad,
        audit_fd=config.audit_fd,
    )
    jac = tan_res.tangents
    if jac.ndim == 3:  # noqa: PLR2004
        jac = jac.squeeze(0)
    jac_f64 = jac.to(torch.float64)
    metric = torch.matmul(jac_f64.transpose(-1, -2), jac_f64)
    return 0.5 * (metric + metric.transpose(-1, -2)), tan_res.backend, tan_res.fd_warning


def _compute_sample_pair(
    fns: tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]],
    sample_x: torch.Tensor,
    basis: torch.Tensor,
    config: DiffConfig,
    stat: _StatisticalPair,
) -> tuple[SPDMetricsResult, ADBackendName, bool]:
    fn_a, fn_b = fns
    if config.engine == "statistical":
        if stat.lm_head_a is None or stat.lm_head_b is None:
            msg = "engine='statistical' requires both lm_head_a and lm_head_b tensors."
            raise ValueError(msg)
        g_a, ad_a, warn_a = compute_statistical_pullback(
            fn_a,
            stat.lm_head_a,
            sample_x,
            basis,
            lm_head_bias=stat.lm_head_bias_a,
            is_quantized=stat.is_quantized_a,
            seq_len=config.seq_len,
            chunk_size=config.chunk_size,
            force_ad=config.force_ad,
            audit_fd=config.audit_fd,
        )
        g_b, ad_b, warn_b = compute_statistical_pullback(
            fn_b,
            stat.lm_head_b,
            sample_x,
            basis,
            lm_head_bias=stat.lm_head_bias_b,
            is_quantized=stat.is_quantized_b,
            seq_len=config.seq_len,
            chunk_size=config.chunk_size,
            force_ad=config.force_ad,
            audit_fd=config.audit_fd,
        )
        chosen_ad = _pick_ad_backend(ad_a, ad_b)
        fd_warn = warn_a or warn_b
        g_a_mat = g_a.squeeze(0) if g_a.ndim == 3 else g_a  # noqa: PLR2004
        g_b_mat = g_b.squeeze(0) if g_b.ndim == 3 else g_b  # noqa: PLR2004
    else:
        g_a_mat, ad_a, warn_a = _continuous_pullback_via_dispatcher(
            fn_a,
            sample_x,
            basis,
            is_quantized=stat.is_quantized_a,
            config=config,
        )
        g_b_mat, ad_b, warn_b = _continuous_pullback_via_dispatcher(
            fn_b,
            sample_x,
            basis,
            is_quantized=stat.is_quantized_b,
            config=config,
        )
        chosen_ad = _pick_ad_backend(ad_a, ad_b)
        fd_warn = warn_a or warn_b

    return (
        compare_spd_metrics(
            g_a_mat,
            g_b_mat,
            eps=config.damping_eps,
            include_baselines=(config.baselines == "all"),
        ),
        chosen_ad,
        fd_warn,
    )


def diff_modules(  # noqa: PLR0913, PLR0915
    model_a: nn.Module,
    model_b: nn.Module,
    inputs: torch.Tensor,
    layer_names: Sequence[str],
    config: DiffConfig | None = None,
    *,
    lm_head_a: torch.Tensor | None = None,
    lm_head_b: torch.Tensor | None = None,
    lm_head_bias_a: torch.Tensor | None = None,
    lm_head_bias_b: torch.Tensor | None = None,
    is_quantized_a: bool = False,
    is_quantized_b: bool = False,
) -> DiffReport:
    """Compute layerwise intrinsic MSA and extrinsic baselines between two PyTorch modules."""
    cfg = config or DiffConfig()
    if inputs.ndim < 2 or inputs.shape[0] < 2:  # noqa: PLR2004
        msg = "inputs must have shape (N, ...) with N >= 2 calibration samples."
        raise ValueError(msg)
    if not layer_names:
        msg = "layer_names must contain at least one named module."
        raise ValueError(msg)

    model_a.eval()
    model_b.eval()
    n_samples = int(inputs.shape[0])
    layer_records: list[LayerMetricsRecord] = []
    sample_records: list[SampleMetricsRecord] = []
    overall_ad: ADBackendName = "exact_dual_jvp"

    for layer_idx, layer_name in enumerate(layer_names):
        display_layer = layer_name or "root"
        fn_a = _make_layer_fn(model_a, layer_name)
        fn_b = _make_layer_fn(model_b, layer_name)

        if cfg.baselines == "none":
            cka_lin = 0.0
            cka_r = 0.0
            rsa_val = 0.0
        else:
            act_a = _collect_layer_activations(model_a, layer_name, inputs)
            act_b = _collect_layer_activations(model_b, layer_name, inputs)
            cka_lin = linear_cka(act_a, act_b)
            if cfg.baselines == "cka":
                cka_r = 0.0
                rsa_val = 0.0
            else:
                cka_r = rbf_cka(act_a, act_b)
                rsa_val = rsa_similarity(act_a, act_b, method="spearman")

        spd_results: list[SPDMetricsResult] = []
        layer_ad: ADBackendName = "exact_dual_jvp"
        layer_fd_warned = False
        for sample_idx in range(n_samples):
            sample_x = inputs[sample_idx : sample_idx + 1]
            basis = build_tangent_basis(
                sample_x,
                probes=cfg.probes,
                method=cfg.basis_method,
                seed=cfg.seed + layer_idx * 1009 + sample_idx,
                dataset=inputs if cfg.basis_method == "pca" else None,
            )
            res, sample_ad, fd_warn = _compute_sample_pair(
                (fn_a, fn_b),
                sample_x,
                basis,
                cfg,
                _StatisticalPair(
                    lm_head_a=lm_head_a,
                    lm_head_b=lm_head_b,
                    lm_head_bias_a=lm_head_bias_a,
                    lm_head_bias_b=lm_head_bias_b,
                    is_quantized_a=is_quantized_a,
                    is_quantized_b=is_quantized_b,
                ),
            )
            spd_results.append(res)
            layer_ad = _pick_ad_backend(layer_ad, sample_ad)
            overall_ad = _pick_ad_backend(overall_ad, sample_ad)
            if fd_warn and not layer_fd_warned:
                layer_fd_warned = True
                _logger.warning(
                    "Central-FD convergence audit exceeded 5%% relative drift on layer %s "
                    "(sample %d).",
                    display_layer,
                    sample_idx,
                    extra={"event": "ad.fd_warning", "layer": display_layer},
                )

            sample_records.append(
                SampleMetricsRecord(
                    study_id=cfg.study_id,
                    sample_idx=sample_idx,
                    layer_idx=layer_idx,
                    layer_name=display_layer,
                    msa_distance=res.msa_distance,
                    msa_similarity=res.msa_similarity,
                    hilbert_distance=res.hilbert_distance,
                    cond_a=res.cond_a,
                    cond_b=res.cond_b,
                    degenerate_flag=res.degenerate_flag,
                )
            )

        _logger.debug(
            "Completed layer %s using AD backend %s",
            display_layer,
            layer_ad,
            extra={"event": "layer.complete", "layer": display_layer, "ad_backend": layer_ad},
        )

        sample_dists = [r.msa_distance for r in spd_results]
        msa_dist, msa_sim = aggregate_msa(torch.tensor(sample_dists, dtype=torch.float64))
        ci_low, ci_high = bootstrap_ci(
            sample_dists,
            n_resamples=cfg.bootstrap_resamples,
            seed=cfg.seed + layer_idx,
        )
        n_eig = min(len(r.top_gen_eigvals) for r in spd_results)
        mean_eigvals = [
            float(sum(r.top_gen_eigvals[i] for r in spd_results) / n_samples) for i in range(n_eig)
        ]

        div_gap = 0.0 if cfg.baselines == "none" else divergence_gap(cka_lin, msa_sim)
        layer_records.append(
            LayerMetricsRecord(
                study_id=cfg.study_id,
                layer_idx=layer_idx,
                layer_name=display_layer,
                msa_distance=msa_dist,
                msa_similarity=msa_sim,
                msa_ci_low=ci_low,
                msa_ci_high=ci_high,
                hilbert_distance=float(sum(r.hilbert_distance for r in spd_results) / n_samples),
                cka_linear=cka_lin,
                cka_rbf=cka_r,
                rsa_spearman=rsa_val,
                divergence_gap=div_gap,
                airm_distance=float(sum(r.airm_distance for r in spd_results) / n_samples),
                log_euclid_distance=float(
                    sum(r.log_euclid_distance for r in spd_results) / n_samples
                ),
                bures_w_distance=float(sum(r.bures_w_distance for r in spd_results) / n_samples),
                cond_a=float(sum(r.cond_a for r in spd_results) / n_samples),
                cond_b=float(sum(r.cond_b for r in spd_results) / n_samples),
                logdet_a=float(sum(r.logdet_a for r in spd_results) / n_samples),
                logdet_b=float(sum(r.logdet_b for r in spd_results) / n_samples),
                eff_rank_a=float(sum(r.eff_rank_a for r in spd_results) / n_samples),
                eff_rank_b=float(sum(r.eff_rank_b for r in spd_results) / n_samples),
                top_gen_eigvals=mean_eigvals,
                ad_backend=layer_ad,
                degenerate_flag=any(r.degenerate_flag for r in spd_results),
            )
        )

    provenance = ProvenanceMetadata(
        schema_version=SCHEMA_VERSION,
        manifolddiff_version=__version__,
        git_sha=_detect_git_sha(),
        pytorch_version=torch.__version__,
        triton_version=_detect_triton_version(),
        device=str(inputs.device),
        dtype=str(inputs.dtype),
        seed=cfg.seed,
        engine=cfg.engine,
        ad_backend=overall_ad,
        damping_eps=cfg.damping_eps,
        probe_count=cfg.probes,
        sample_count=n_samples,
        model_a_id=cfg.model_a_id,
        model_a_revision=cfg.model_a_revision,
        model_b_id=cfg.model_b_id,
        model_b_revision=cfg.model_b_revision,
        created_at_utc=datetime.now(tz=UTC).isoformat(),
    )

    return DiffReport(
        study_id=cfg.study_id,
        title=cfg.title,
        description=cfg.description,
        provenance=provenance,
        layers=layer_records,
        samples=sample_records,
    )


def _train_regime_mlp(
    *,
    init_scale: float,
    lr: float,
    steps: int,
    seed: int,
) -> nn.Sequential:
    gen = torch.Generator().manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(6, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 1),
    )
    with torch.no_grad():
        for module in net:
            if isinstance(module, nn.Linear):
                module.weight.normal_(0.0, init_scale / (module.in_features**0.5), generator=gen)
                module.bias.zero_()
    x_train = torch.randn(96, 6, generator=gen)
    y_train = (x_train[:, 0] * x_train[:, 1] - 0.5 * x_train[:, 2] ** 2).unsqueeze(-1)
    params = list(net.parameters())
    for _ in range(steps):
        loss = nn.functional.mse_loss(net(x_train), y_train)
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for param, grad in zip(params, grads, strict=True):
                param.sub_(grad, alpha=lr)
    net.eval()
    return net


def run_demo_study(  # noqa: PLR0913
    study: DemoStudyName,
    *,
    probes: int | None = None,
    samples: int = 12,
    seed: int = 42,
    damping_eps: float = 1e-5,
    baselines: BaselineMode = "all",
) -> DiffReport:
    """Run a fast built-in arXiv:2603.28764 demonstration study locally on CPU/MPS."""
    gen = torch.Generator().manual_seed(seed)
    if study == "rich-vs-lazy":
        resolved_probes = 6 if probes is None else probes
        rich = _train_regime_mlp(init_scale=0.15, lr=0.2, steps=80, seed=seed)
        lazy = _train_regime_mlp(init_scale=3.0, lr=0.005, steps=80, seed=seed)
        inputs = torch.randn(samples, 6, generator=gen)
        cfg = DiffConfig(
            engine="continuous",
            probes=resolved_probes,
            seed=seed,
            damping_eps=damping_eps,
            baselines=baselines,
            study_id="paper-repro-rich-vs-lazy",
            title="Rich vs. Lazy Training Regime (arXiv:2603.28764)",
            description=(
                "Intrinsic geometry divergence between feature-learning (rich) and "
                "NTK-like (lazy) MLPs trained on a quadratic task."
            ),
            model_a_id="mlp-rich",
            model_b_id="mlp-lazy",
        )
        return diff_modules(rich, lazy, inputs, layer_names=["0", "2"], config=cfg)

    resolved_probes = 4 if probes is None else probes

    class _GRUWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rnn = nn.GRU(input_size=4, hidden_size=12, batch_first=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.rnn(x)
            return out[:, -1, :]

    class _SSMWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ssm = SimpleLinearSSM(d_input=4, d_state=12)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.ssm(x)
            return out[:, -1, :]

    gru = _GRUWrapper()
    ssm = _SSMWrapper()
    seq_inputs = torch.randn(samples, 5, 4, generator=gen)
    cfg = DiffConfig(
        engine="continuous",
        probes=resolved_probes,
        seed=seed,
        damping_eps=damping_eps,
        baselines=baselines,
        study_id="paper-repro-rnn-vs-ssm",
        title="Continuous GRU vs. Linear SSM (arXiv:2603.28764)",
        description=(
            "Pullback geometry comparison between a nonlinear GRU and a pure-PyTorch "
            "diagonal rotational-damped Linear SSM."
        ),
        model_a_id="gru-12d",
        model_b_id="s4d-lru-12d",
    )
    return diff_modules(gru, ssm, seq_inputs, layer_names=[""], config=cfg)
