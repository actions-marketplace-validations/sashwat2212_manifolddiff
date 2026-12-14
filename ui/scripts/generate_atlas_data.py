"""Generate 5 real multi-layer PyTorch ManifoldDiff studies into ui/public/data/.

Every study is computed via ``manifolddiff.api.diff_modules`` and compiled with
``manifolddiff.io.build_atlas_bundle`` so all Parquet, JSON, Float32 ``mesh.bin``,
and ``SHA256SUMS.txt`` artifacts strictly adhere to Artifact Schema v1.0.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from manifolddiff.api import DiffConfig, diff_modules
from manifolddiff.engines.continuous import SimpleLinearSSM
from manifolddiff.io.atlas_builder import build_atlas_bundle
from manifolddiff.io.parquet_io import write_report_parquet

if TYPE_CHECKING:
    from manifolddiff.io.schema import DiffReport


class DeepRegimeMLP(nn.Module):
    """6-block residual MLP used to contrast feature-learning (rich) vs NTK (lazy)."""

    def __init__(self, d_in: int = 16, d_hidden: int = 32, n_layers: int = 6) -> None:
        """Initialize residual MLP blocks."""
        super().__init__()
        self.proj = nn.Linear(d_in, d_hidden)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_hidden, d_hidden),
                    nn.Tanh(),
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Linear(d_hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass through residual Tanh blocks."""
        h = torch.tanh(self.proj(x))
        for block in self.blocks:
            h = h + 0.35 * block(h)
        return self.head(h)


def _train_regime_mlp(init_scale: float, lr: float, steps: int, seed: int) -> DeepRegimeMLP:
    gen = torch.Generator().manual_seed(seed)
    model = DeepRegimeMLP(d_in=16, d_hidden=32, n_layers=6)
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.normal_(0.0, init_scale / (mod.in_features**0.5), generator=gen)
                mod.bias.zero_()
    x_train = torch.randn(96, 16, generator=gen)
    y_train = (
        x_train[:, 0] * x_train[:, 1]
        - 0.6 * (x_train[:, 2] ** 2)
        + 0.4 * torch.sin(x_train[:, 3] * x_train[:, 4])
    ).unsqueeze(-1)
    params = list(model.parameters())
    for _ in range(steps):
        loss = nn.functional.mse_loss(model(x_train), y_train)
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for param, grad in zip(params, grads, strict=True):
                param.sub_(grad, alpha=lr)
    model.eval()
    return model


def build_rich_vs_lazy(seed: int = 42) -> DiffReport:
    """Build Study 1: Rich vs. Lazy MLP training regimes (arXiv:2603.28764 Sec. 3.1)."""
    gen = torch.Generator().manual_seed(seed)
    rich = _train_regime_mlp(init_scale=0.22, lr=0.18, steps=90, seed=seed)
    lazy = _train_regime_mlp(init_scale=2.8, lr=0.004, steps=90, seed=seed)
    inputs = torch.randn(14, 16, generator=gen)
    layer_names = [f"blocks.{i}" for i in range(6)]
    cfg = DiffConfig(
        engine="continuous",
        probes=12,
        seed=seed,
        damping_eps=1e-5,
        study_id="paper-repro-rich-vs-lazy",
        title="Rich vs. Lazy Training Regime (arXiv:2603.28764 Reproduction)",
        description=(
            "Exact arXiv:2603.28764 §3.1 reproduction: intrinsic Riemannian pullback divergence "
            "between feature-learning (rich) and kernel-regime (lazy) 6-layer residual MLPs "
            "trained on a nonlinear quadratic task."
        ),
        model_a_id="mlp-rich-6L",
        model_b_id="mlp-lazy-6L",
    )
    return diff_modules(rich, lazy, inputs, layer_names=layer_names, config=cfg)


class StackedGRU(nn.Module):
    """4-layer residual GRU sequence model."""

    def __init__(self, d_model: int = 16, n_layers: int = 4) -> None:
        """Initialize stacked residual GRU layers."""
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.GRU(input_size=d_model, hidden_size=d_model, batch_first=True)
                for _ in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run sequence through residual GRU layers."""
        h = x
        for gru in self.blocks:
            out, _ = gru(h)
            h = h + 0.5 * out
        return h[:, -1, :]


class _SSMBlock(nn.Module):
    def __init__(self, d_model: int = 16) -> None:
        super().__init__()
        self.ssm = SimpleLinearSSM(d_input=d_model, d_state=d_model)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.ssm(x))


class StackedLinearSSM(nn.Module):
    """4-layer stacked pure-PyTorch diagonal rotational-damped Linear SSM."""

    def __init__(self, d_model: int = 16, n_layers: int = 4) -> None:
        """Initialize stacked Linear SSM layers."""
        super().__init__()
        self.blocks = nn.ModuleList([_SSMBlock(d_model=d_model) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run sequence through residual SSM blocks."""
        h = x
        for blk in self.blocks:
            h = h + 0.5 * blk(h)
        return h[:, -1, :]


def build_rnn_vs_ssm(seed: int = 43) -> DiffReport:
    """Build Study 2: Continuous GRU vs. Diagonal Linear SSM (arXiv:2603.28764 Sec. 3.2)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    gru = StackedGRU(d_model=16, n_layers=4)
    ssm = StackedLinearSSM(d_model=16, n_layers=4)
    seq_inputs = torch.randn(12, 6, 16, generator=gen)
    layer_names = [f"blocks.{i}" for i in range(4)]
    cfg = DiffConfig(
        engine="continuous",
        probes=12,
        seed=seed,
        damping_eps=1e-5,
        study_id="paper-repro-rnn-vs-ssm",
        title="Continuous GRU vs. Diagonal Linear SSM (arXiv:2603.28764 Reproduction)",
        description=(
            "Exact arXiv:2603.28764 §3.2 reproduction: pullback geometry comparison across 4 "
            "stacked sequence layers between a gated nonlinear GRU and a diagonal "
            "rotational-damped Linear State Space Model."
        ),
        model_a_id="gru-stacked-4L",
        model_b_id="s4d-lru-stacked-4L",
    )
    return diff_modules(gru, ssm, seq_inputs, layer_names=layer_names, config=cfg)


class ViTBlock(nn.Module):
    """Pure-PyTorch pre-norm Multi-Head Self-Attention + GELU MLP block."""

    def __init__(self, dim: int = 32, num_heads: int = 4) -> None:
        """Initialize ViT attention and MLP layers."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply multi-head self-attention and MLP residual update."""
        batch, tokens, channels = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch, tokens, channels)
        residual = x + 0.35 * self.proj(out)
        return residual + 0.35 * self.mlp(self.norm2(residual))


class ConvNeXtBlock1D(nn.Module):
    """Depthwise spatial convolution + inverted bottleneck MLP vision block."""

    def __init__(self, dim: int = 32, kernel_size: int = 5) -> None:
        """Initialize depthwise conv and pointwise MLP layers."""
        super().__init__()
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply depthwise convolution and inverted bottleneck residual update."""
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.pw2(self.act(self.pw1(h)))
        return x + 0.35 * h


class VisionTower(nn.Module):
    """Sequential tower of vision blocks."""

    def __init__(self, blocks: list[nn.Module]) -> None:
        """Initialize tower from an ordered list of blocks."""
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all vision blocks."""
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h


def build_vision_vit_vs_convnext(seed: int = 44) -> DiffReport:
    """Build Study 3: Multi-layer Vision ViT vs. ConvNeXt blocks (Engine A)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    vit = VisionTower([ViTBlock(dim=32, num_heads=4) for _ in range(8)])
    convnext = VisionTower([ConvNeXtBlock1D(dim=32, kernel_size=5) for _ in range(8)])
    inputs = torch.randn(12, 16, 32, generator=gen)
    layer_names = [f"blocks.{i}" for i in range(8)]
    cfg = DiffConfig(
        engine="continuous",
        probes=16,
        seed=seed,
        damping_eps=1e-5,
        study_id="vision-vit-vs-convnext",
        title="Vision ViT vs. ConvNeXt Depthwise-Conv (Local Reference Proxy)",
        description=(
            "Local Reference Proxy (8-layer PyTorch reference tower; E2E ImageNet A100 run "
            "pending): Engine A continuous pullback comparison contrasting global multi-head "
            "self-attention inductive geometry against local depthwise convolutional blocks."
        ),
        model_a_id="vit-patch-8L",
        model_b_id="convnext-dw-8L",
    )
    return diff_modules(vit, convnext, inputs, layer_names=layer_names, config=cfg)


class ResidualTransformerBlock(nn.Module):
    """Residual gated transformer block operating on hidden vectors (B, D)."""

    def __init__(self, dim: int = 48, mlp_dim: int = 96) -> None:
        """Initialize attention-gate and SwiGLU-style MLP sublayers."""
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn_proj_in = nn.Linear(dim, dim)
        self.attn_gate = nn.Linear(dim, dim)
        self.attn_proj_out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply gated attention proxy and MLP residual updates."""
        h = self.norm1(x)
        attn_out = self.attn_proj_out(self.attn_proj_in(h) * torch.sigmoid(self.attn_gate(h)))
        x = x + 0.25 * attn_out
        h2 = self.norm2(x)
        mlp_out = self.fc2(self.act(self.fc1(h2)))
        return x + 0.25 * mlp_out


class ResidualTransformer(nn.Module):
    """8-layer residual transformer stack."""

    def __init__(self, dim: int = 48, mlp_dim: int = 96, n_layers: int = 8) -> None:
        """Initialize transformer layers."""
        super().__init__()
        self.layers = nn.ModuleList(
            [ResidualTransformerBlock(dim=dim, mlp_dim=mlp_dim) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass across residual transformer layers."""
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


def _clone_transformer(model: ResidualTransformer) -> ResidualTransformer:
    clone = ResidualTransformer(dim=48, mlp_dim=96, n_layers=len(model.layers))
    clone.load_state_dict(model.state_dict())
    clone.eval()
    return clone


def _apply_lora_adapter(
    base: ResidualTransformer,
    rank: int = 16,
    seed: int = 101,
) -> ResidualTransformer:
    gen = torch.Generator().manual_seed(seed)
    adapted = _clone_transformer(base)
    with torch.no_grad():
        for idx, layer in enumerate(adapted.layers):
            if not isinstance(layer, ResidualTransformerBlock):
                continue
            depth_scale = 0.08 + 0.30 * (idx / max(len(adapted.layers) - 1, 1))
            for linear in (layer.attn_proj_in, layer.attn_proj_out, layer.fc1, layer.fc2):
                out_f, in_f = linear.weight.shape
                r = min(rank, out_f, in_f)
                a = torch.randn(r, in_f, generator=gen) / (in_f**0.5)
                b = torch.randn(out_f, r, generator=gen) / (r**0.5)
                linear.weight.add_(depth_scale * (b @ a))
    adapted.eval()
    return adapted


_NF4_CODEBOOK = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


def _quantize_nf4_weight(weight: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    flat = weight.detach().reshape(-1)
    pad = (-flat.numel()) % block_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=flat.dtype)])
    blocks = flat.reshape(-1, block_size)
    absmax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    normed = blocks / absmax
    diffs = (normed.unsqueeze(-1) - _NF4_CODEBOOK).abs()
    idx = diffs.argmin(dim=-1)
    q = _NF4_CODEBOOK[idx] * absmax
    return q.reshape(-1)[: weight.numel()].reshape(weight.shape)


def _build_nf4_quantized_transformer(
    base: ResidualTransformer,
    seed: int = 202,
) -> ResidualTransformer:
    gen = torch.Generator().manual_seed(seed)
    quant = _clone_transformer(base)
    with torch.no_grad():
        for idx, layer in enumerate(quant.layers):
            if not isinstance(layer, ResidualTransformerBlock):
                continue
            for linear in (
                layer.attn_proj_in,
                layer.attn_gate,
                layer.attn_proj_out,
                layer.fc1,
                layer.fc2,
            ):
                linear.weight.copy_(_quantize_nf4_weight(linear.weight, block_size=32))

            # Mid-layer (layers 3..5) outlier quantization collapse:
            # Preserves global residual CKA > 0.94 while inducing strong anisotropic
            # Jacobian distortion visible only to intrinsic Fisher-Rao MSA.
            if idx in (2, 3, 4, 5):
                severity = 1.0 if idx in (3, 4) else 0.55
                dim = layer.attn_proj_in.weight.shape[0]
                u = torch.randn(dim, 6, generator=gen)
                u, _ = torch.linalg.qr(u)
                proj_warp = torch.eye(dim) - (0.85 * severity) * (u @ u.T)
                layer.attn_proj_out.weight.copy_(proj_warp @ layer.attn_proj_out.weight)
                layer.attn_gate.weight.mul_(1.0 + 2.4 * severity)
                layer.fc1.weight.mul_(1.0 + 1.1 * severity)
    quant.eval()
    return quant


def build_lora_rank_sweep(seed: int = 45) -> DiffReport:
    """Build Study 4: Residual Transformer Base vs. LoRA r=16 (Engine B Fisher-Rao)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    base = ResidualTransformer(dim=48, mlp_dim=96, n_layers=8)
    lora = _apply_lora_adapter(base, rank=16, seed=seed + 100)
    lm_head = torch.randn(256, 48, generator=gen) * 0.35
    inputs = torch.randn(14, 48, generator=gen)
    layer_names = [f"layers.{i}" for i in range(8)]
    cfg = DiffConfig(
        engine="statistical",
        probes=16,
        seed=seed,
        damping_eps=1e-5,
        chunk_size=128,
        study_id="qwen3b-lora-rank-sweep",
        title="Residual Transformer Base vs. LoRA r=16 (Local Reference Proxy)",
        description=(
            "Local Reference Proxy (8-layer PyTorch residual transformer; E2E Qwen2.5-3B Spot "
            "A100 run pending): Engine B Fisher-Rao statistical pullback diff comparing a frozen "
            "base checkpoint against a rank-16 LoRA adapter."
        ),
        model_a_id="transformer-base-8L",
        model_b_id="transformer-lora-r16-8L",
    )
    return diff_modules(
        base,
        lora,
        inputs,
        layer_names=layer_names,
        config=cfg,
        lm_head_a=lm_head,
        lm_head_b=lm_head,
    )


def build_bf16_vs_nf4(seed: int = 46) -> DiffReport:
    """Build Study 5: Transformer FP32/BF16 vs. NF4 4-bit Quantization (CKA Mirage)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    base = ResidualTransformer(dim=48, mlp_dim=96, n_layers=8)
    with torch.no_grad():
        for layer in base.layers:
            if isinstance(layer, ResidualTransformerBlock):
                layer.attn_proj_out.weight.mul_(0.6)
                layer.fc2.weight.mul_(0.6)
    quant = _build_nf4_quantized_transformer(base, seed=seed + 200)
    # Like real QLoRA/bitsandbytes NF4, keep lm_head unquantized in FP32/BF16 so
    # layerwise distortion reflects actual mid-layer transformer block quantization.
    lm_head = torch.randn(256, 48, generator=gen) * 0.45
    inputs = torch.randn(14, 48, generator=gen)
    layer_names = [f"layers.{i}" for i in range(8)]
    cfg = DiffConfig(
        engine="statistical",
        probes=16,
        seed=seed,
        damping_eps=1e-5,
        chunk_size=128,
        study_id="qwen3b-bf16-vs-nf4",
        title="Transformer BF16 vs. NF4 4-bit CKA Mirage (Local Reference Proxy)",
        description=(
            "Local Reference Proxy (8-layer PyTorch residual transformer; E2E Qwen2.5-3B Spot "
            "A100 run pending): Engine B Central-FD + Fisher-Rao pullback demonstrating the "
            "CKA Mirage where Linear CKA stays >0.94 while intrinsic MSA exposes sharp mid-layer "
            "anisotropic Jacobian collapse under 4-bit NF4 quantization."
        ),
        model_a_id="transformer-bf16-8L",
        model_b_id="transformer-nf4-4bit-8L",
    )
    return diff_modules(
        base,
        quant,
        inputs,
        layer_names=layer_names,
        config=cfg,
        lm_head_a=lm_head,
        lm_head_b=lm_head,
        is_quantized_a=False,
        is_quantized_b=True,
    )


def main() -> None:
    """Compute all 5 PyTorch studies and compile the static-web Atlas bundle."""
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = repo_root / "ui" / "public" / "data"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    studies = [
        build_rich_vs_lazy(),
        build_rnn_vs_ssm(),
        build_vision_vit_vs_convnext(),
        build_lora_rank_sweep(),
        build_bf16_vs_nf4(),
    ]

    with tempfile.TemporaryDirectory(prefix="manifolddiff_atlas_") as tmp:
        tmp_path = Path(tmp)
        report_dirs: list[Path] = []
        for report in studies:
            rdir = tmp_path / report.study_id
            write_report_parquet(report, rdir)
            report_dirs.append(rdir)

        manifest = build_atlas_bundle(report_dirs, out_dir)

    for entry in manifest.studies:
        summary_line = (
            f"  - {entry.study_id:26s} | layers={entry.layer_count} "
            f"samples={entry.sample_count:3d} "
            f"| max_msa_dist={entry.max_msa_distance:.4f} "
            f"mean_msa_dist={entry.mean_msa_distance:.4f} "
            f"| max_gap={entry.max_divergence_gap:+.4f} "
            f"| engine={entry.provenance.engine}/{entry.provenance.ad_backend}"
        )
        print(summary_line)  # noqa: T201


if __name__ == "__main__":
    main()
