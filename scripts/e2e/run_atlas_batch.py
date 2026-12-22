"""Preemption-resilient E2E Spot GPU batch orchestrator for ManifoldDiff Flagship Studies."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import inspect
import json
import logging
import os
import re
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import torch
from torch import nn

from manifolddiff.api import DiffConfig, diff_modules, run_demo_study
from manifolddiff.hf_adapter import HFModelSpec, diff_hf_models, load_hf_model
from manifolddiff.io.atlas_builder import build_atlas_bundle
from manifolddiff.io.parquet_io import write_report_parquet
from scripts.e2e.e2e_killswitch import (
    E2EKillSwitchConfig,
    TerminationResult,
    terminate_e2e_node,
    upload_dir_to_hf,
    upload_dir_to_r2,
    zero_resource_audit_checklist,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import FrameType

    from manifolddiff.io.schema import DiffReport

logger = logging.getLogger(__name__)

DINOV3_MODEL_ID: Final[str] = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINOV2_FALLBACK_ID: Final[str] = "facebook/dinov2-base"
CONVNEXT_MODEL_ID: Final[str] = "facebook/convnext-base-224"
QWEN_BASE_MODEL_ID: Final[str] = "Qwen/Qwen2.5-3B"
QWEN_INSTRUCT_MODEL_ID: Final[str] = "Qwen/Qwen2.5-3B-Instruct"
_SYNTHETIC_LORA_MARKER: Final[str] = "peft-lora-r16"
_DEFAULT_LIVE_PROBES: Final[int] = 16
_DEFAULT_LIVE_SAMPLES: Final[int] = 16
_DEFAULT_LIVE_MAX_LAYERS: Final[int] = 8
_DEFAULT_LIVE_SEQ_LEN: Final[int] = 64
_DEFAULT_LORA_RANK: Final[int] = 16

FLAGSHIP_STUDY_IDS: Final[tuple[str, ...]] = (
    "paper-repro-rich-vs-lazy",
    "paper-repro-rnn-vs-ssm",
    "vision-vit-vs-convnext",
    "qwen3b-lora-rank-sweep",
    "qwen3b-bf16-vs-nf4",
    "qwen3b-base-vs-instruct",
)

COMPLETION_MARKER_NAME: Final[str] = ".completed.json"
_HTTP_OK: Final[int] = 200
_DRY_RUN_SAMPLES: Final[int] = 8
_DRY_RUN_PROBES: Final[int] = 4
_HF_REPO_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$"
)


class PreemptionError(Exception):
    """Raised when Spot SIGTERM preemption is signalled during batch execution."""


@dataclass(frozen=True, slots=True)
class BatchRunSummary:
    """Outcome summary returned by :func:`run_batch`."""

    out_dir: Path
    dry_run: bool
    completed_studies: list[str]
    skipped_studies: list[str]
    preempted: bool
    atlas_manifest_path: Path | None
    verified_checksum_count: int
    r2_uploaded_keys: list[str]
    hf_upload_message: str | None
    termination_result: TerminationResult | None
    elapsed_s: float


def _validate_hf_repo_id(repo_id: str) -> str:
    """Strictly validate a Hugging Face ``repo_id`` against path traversal and URL injection."""
    if (
        not repo_id
        or repo_id != repo_id.strip()
        or ".." in repo_id
        or not _HF_REPO_ID_RE.fullmatch(repo_id)
    ):
        msg = f"Invalid Hugging Face repo_id: {repo_id!r}"
        raise ValueError(msg)
    return repo_id


def _default_hf_access_checker(repo_id: str, hf_token: str) -> bool:
    """Check whether ``repo_id`` is accessible with ``hf_token`` via HF Hub REST API."""
    clean_repo_id = _validate_hf_repo_id(repo_id)
    url = f"https://huggingface.co/api/models/{clean_repo_id}"
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
        msg = f"Refusing non-HuggingFace access check URL: {url!r}"
        raise ValueError(msg)
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {hf_token}",
            "Accept": "application/json",
            "User-Agent": "manifolddiff-e2e-batch/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:  # noqa: S310
            if int(resp.status) != _HTTP_OK:
                return False
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False

    return not (isinstance(payload, dict) and payload.get("gated") and payload.get("disabled"))


def resolve_vision_pair(
    hf_token: str | None,
    *,
    access_checker: Callable[[str, str], bool] | None = None,
) -> tuple[str, str]:
    """Select DINOv3 vs ConvNeXt when ``hf_token`` has access, else ungated DINOv2 fallback."""
    if hf_token is None or not hf_token.strip():
        return DINOV2_FALLBACK_ID, CONVNEXT_MODEL_ID

    checker = _default_hf_access_checker if access_checker is None else access_checker
    try:
        if checker(DINOV3_MODEL_ID, hf_token.strip()):
            return DINOV3_MODEL_ID, CONVNEXT_MODEL_ID
    except Exception:  # noqa: BLE001
        logger.warning(
            "Gated access check failed for %s; falling back to ungated %s.",
            DINOV3_MODEL_ID,
            DINOV2_FALLBACK_ID,
        )
    return DINOV2_FALLBACK_ID, CONVNEXT_MODEL_ID


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256sums(sums_file: Path, base_dir: Path) -> int:
    """Verify every SHA-256 entry in ``sums_file`` relative to ``base_dir``."""
    lines = [line for line in sums_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        msg = f"Checksum manifest {sums_file} is empty."
        raise RuntimeError(msg)
    for line in lines:
        expected_hex, rel_path = line.split("  ", maxsplit=1)
        target = base_dir / rel_path
        if not target.is_file():
            msg = f"Checksum target missing: {target}"
            raise RuntimeError(msg)
        actual_hex = _sha256_file(target)
        if actual_hex != expected_hex:
            msg = f"SHA-256 mismatch for {target}: expected {expected_hex}, got {actual_hex}"
            raise RuntimeError(msg)
    return len(lines)


def _is_study_completed(study_dir: Path, study_id: str) -> bool:
    marker_path = study_dir / COMPLETION_MARKER_NAME
    layers_path = study_dir / "layers.parquet"
    if not marker_path.is_file() or not layers_path.is_file():
        return False
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("study_id") == study_id


def _write_completion_marker(study_dir: Path, study_id: str, *, dry_run: bool) -> Path:
    marker_path = study_dir / COMPLETION_MARKER_NAME
    tmp_path = study_dir / f"{COMPLETION_MARKER_NAME}.tmp.{os.getpid()}"
    payload = {
        "study_id": study_id,
        "dry_run": dry_run,
        "completed_at_utc": datetime.now(tz=UTC).isoformat(),
        "layers_sha256": _sha256_file(study_dir / "layers.parquet"),
    }
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(marker_path)
    return marker_path


class _CompactViTProxy(nn.Module):
    """Compact multi-stage ViT-like proxy (patch projection + self-attention) for dry-run."""

    def __init__(self, d_model: int = 16) -> None:
        super().__init__()
        self.patch_proj = nn.Linear(12, d_model)
        self.stage0 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU())
        self.stage1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU())
        self.stage2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 48) -> 4 tokens of dim 12
        tokens = x.reshape(x.shape[0], 4, 12)
        h = self.patch_proj(tokens)
        scores = torch.matmul(h, h.transpose(-1, -2)) / (h.shape[-1] ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        h = h + torch.matmul(attn_weights, h)
        h = self.stage0(h.mean(dim=1))
        h = h + self.stage1(h)
        return self.stage2(h)


class _CompactConvNeXtProxy(nn.Module):
    """Compact multi-stage ConvNeXt-like proxy (depthwise conv + pointwise MLP) for dry-run."""

    def __init__(self, d_model: int = 16) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, d_model, kernel_size=2, stride=1, padding=0)
        self.stage0 = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
        )
        self.stage2 = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        img = x.reshape(x.shape[0], 3, 4, 4)
        h = self.stem(img)
        h = h + self.stage0(h)
        h = h + self.stage1(h)
        pooled = h.mean(dim=(-2, -1))
        return self.stage2(pooled)


class _ResidualBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.35 * self.fc2(self.act(self.fc1(self.norm(x))))


class _CompactResidualLM(nn.Module):
    """Compact 3-layer residual transformer-proxy stack exposing ``layer0``..``layer2``."""

    def __init__(self, d_model: int = 16) -> None:
        super().__init__()
        self.layer0 = _ResidualBlock(d_model)
        self.layer1 = _ResidualBlock(d_model)
        self.layer2 = _ResidualBlock(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer0(x)
        h = self.layer1(h)
        return self.layer2(h)


class _SimulatedNF4Wrapper(nn.Module):
    """Simulates 4-bit blockwise quantization warp on intermediate hidden states."""

    def __init__(self, base: _CompactResidualLM, levels: int = 15) -> None:
        super().__init__()
        self.base = base
        self.levels = levels
        self.layer0 = self._wrap_block(base.layer0, scale_jitter=0.04)
        self.layer1 = self._wrap_block(base.layer1, scale_jitter=0.18)
        self.layer2 = self._wrap_block(base.layer2, scale_jitter=0.12)

    def _wrap_block(self, block: _ResidualBlock, *, scale_jitter: float) -> nn.Module:
        levels = self.levels

        class _QuantBlock(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = block(x)
                max_abs = out.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
                step = (2.0 * max_abs) / float(levels)
                quant = torch.round(out / step) * step
                return (1.0 - scale_jitter) * out + scale_jitter * quant

        return _QuantBlock()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer0(x)
        h = self.layer1(h)
        return self.layer2(h)


def _clone_with_lora_delta(base: _CompactResidualLM, rank: int, seed: int) -> _CompactResidualLM:
    gen = torch.Generator().manual_seed(seed)
    clone = _CompactResidualLM(d_model=base.layer0.fc1.in_features)
    clone.load_state_dict(base.state_dict())
    with torch.no_grad():
        for idx, block in enumerate((clone.layer0, clone.layer1, clone.layer2)):
            out_f, in_f = block.fc2.weight.shape
            lora_a = torch.randn((rank, in_f), generator=gen) * (0.15 / (rank**0.5))
            lora_b = torch.randn((out_f, rank), generator=gen) * (0.15 * (idx + 1))
            block.fc2.weight.add_(lora_b @ lora_a)
    clone.eval()
    return clone


def _run_dry_vision_study(seed: int) -> DiffReport:
    torch.manual_seed(seed)
    vit = _CompactViTProxy(d_model=16).eval()
    conv = _CompactConvNeXtProxy(d_model=16).eval()
    gen = torch.Generator().manual_seed(seed + 101)
    inputs = torch.randn((_DRY_RUN_SAMPLES, 48), generator=gen)
    model_a, model_b = resolve_vision_pair(None)
    cfg = DiffConfig(
        engine="continuous",
        probes=_DRY_RUN_PROBES,
        seed=seed,
        study_id="vision-vit-vs-convnext",
        title="Vision Inductive Geometry: ViT vs. ConvNeXt (Dry-Run Proxy)",
        description=(
            "Compact multi-layer ViT vs. ConvNeXt continuous pullback geometry proxy "
            f"(ungated target pair: {model_a} vs {model_b})."
        ),
        model_a_id=f"{model_a}#dry-run-proxy",
        model_b_id=f"{model_b}#dry-run-proxy",
    )
    return diff_modules(vit, conv, inputs, layer_names=["stage0", "stage1", "stage2"], config=cfg)


def _run_dry_lora_study(seed: int) -> DiffReport:
    torch.manual_seed(seed + 202)
    d_model = 16
    vocab = 96
    base = _CompactResidualLM(d_model=d_model).eval()
    lora = _clone_with_lora_delta(base, rank=4, seed=seed + 203)
    gen = torch.Generator().manual_seed(seed + 204)
    lm_head = torch.randn((vocab, d_model), generator=gen) * 0.25
    inputs = torch.randn((_DRY_RUN_SAMPLES, d_model), generator=gen)
    cfg = DiffConfig(
        engine="statistical",
        probes=_DRY_RUN_PROBES,
        seed=seed,
        chunk_size=32,
        study_id="qwen3b-lora-rank-sweep",
        title="Qwen2.5-3B Base vs. LoRA Rank Sweep (Dry-Run Proxy)",
        description="Compact multi-layer statistical Fisher-Rao pullback comparing Base vs. LoRA.",
        model_a_id="Qwen/Qwen2.5-3B#dry-run-proxy",
        model_b_id="Qwen/Qwen2.5-3B-LoRA-r16#dry-run-proxy",
    )
    return diff_modules(
        base,
        lora,
        inputs,
        layer_names=["layer0", "layer1", "layer2"],
        config=cfg,
        lm_head_a=lm_head,
        lm_head_b=lm_head,
    )


def _run_dry_nf4_study(seed: int) -> DiffReport:
    torch.manual_seed(seed + 303)
    d_model = 16
    vocab = 96
    bf16_proxy = _CompactResidualLM(d_model=d_model).eval()
    nf4_proxy = _SimulatedNF4Wrapper(bf16_proxy, levels=15).eval()
    gen = torch.Generator().manual_seed(seed + 304)
    lm_head = torch.randn((vocab, d_model), generator=gen) * 0.25
    inputs = torch.randn((_DRY_RUN_SAMPLES, d_model), generator=gen)
    cfg = DiffConfig(
        engine="statistical",
        probes=_DRY_RUN_PROBES,
        seed=seed,
        chunk_size=32,
        study_id="qwen3b-bf16-vs-nf4",
        title="Qwen2.5-3B BF16 vs. NF4 Quantization Warp (Dry-Run Proxy)",
        description=(
            "Compact multi-layer Fisher-Rao pullback with Central-FD for simulated NF4 quant."
        ),
        model_a_id="Qwen/Qwen2.5-3B-BF16#dry-run-proxy",
        model_b_id="Qwen/Qwen2.5-3B-NF4#dry-run-proxy",
    )
    return diff_modules(
        bf16_proxy,
        nf4_proxy,
        inputs,
        layer_names=["layer0", "layer1", "layer2"],
        config=cfg,
        lm_head_a=lm_head,
        lm_head_b=lm_head,
        is_quantized_b=True,
    )


def _run_dry_instruct_study(seed: int) -> DiffReport:
    torch.manual_seed(seed + 404)
    d_model = 16
    vocab = 96
    base = _CompactResidualLM(d_model=d_model).eval()
    instruct = _clone_with_lora_delta(base, rank=8, seed=seed + 405)
    gen = torch.Generator().manual_seed(seed + 406)
    lm_head_a = torch.randn((vocab, d_model), generator=gen) * 0.25
    lm_head_b = lm_head_a + 0.05 * torch.randn((vocab, d_model), generator=gen)
    inputs = torch.randn((_DRY_RUN_SAMPLES, d_model), generator=gen)
    cfg = DiffConfig(
        engine="statistical",
        probes=_DRY_RUN_PROBES,
        seed=seed,
        chunk_size=32,
        study_id="qwen3b-base-vs-instruct",
        title="Qwen2.5-3B Base vs. Instruct Alignment (Dry-Run Proxy)",
        description=(
            "Compact multi-layer Fisher-Rao pullback mapping post-training alignment shifts."
        ),
        model_a_id="Qwen/Qwen2.5-3B#dry-run-proxy",
        model_b_id="Qwen/Qwen2.5-3B-Instruct#dry-run-proxy",
    )
    return diff_modules(
        base,
        instruct,
        inputs,
        layer_names=["layer0", "layer1", "layer2"],
        config=cfg,
        lm_head_a=lm_head_a,
        lm_head_b=lm_head_b,
    )


@dataclass(frozen=True, slots=True)
class _LiveStudyOptions:
    """Execution parameters for live Hugging Face GPU studies."""

    probes: int = _DEFAULT_LIVE_PROBES
    samples: int = _DEFAULT_LIVE_SAMPLES
    max_layers: int = _DEFAULT_LIVE_MAX_LAYERS
    seq_len: int = _DEFAULT_LIVE_SEQ_LEN
    lora_adapter: str | None = None
    model_loader: Callable[..., nn.Module] | None = None


def _call_loader(
    loader: Callable[..., nn.Module],
    spec: HFModelSpec,
    *,
    task: str,
) -> nn.Module:
    if loader is load_hf_model:
        resolved_task = (
            "causal-lm" if task == "causal-lm" else "vision" if task == "vision" else "auto"
        )
        return load_hf_model(spec, task=resolved_task)
    try:
        params = inspect.signature(loader).parameters
    except (TypeError, ValueError):
        return loader(spec)
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw or "task" in params:
        return loader(spec, task=task)
    return loader(spec)


def _apply_deterministic_lora(
    model: nn.Module,
    *,
    rank: int,
    seed: int,
    allow_linear_fallback: bool,
) -> nn.Module:
    """Attach a deterministic rank-r PEFT LoRA adapter (or linear fallback in test mode)."""
    try:
        peft_mod = importlib.import_module("peft")
    except ModuleNotFoundError as exc:
        if not allow_linear_fallback:
            msg = (
                "Applying deterministic PEFT LoraConfig(r=16) requires optional dependency 'peft'. "
                "Install with: uv sync --extra hf --extra quant"
            )
            raise ImportError(msg) from exc
        cloned = copy.deepcopy(model)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for name, mod in cloned.named_modules():
                if isinstance(mod, nn.Linear) and not name.endswith("lm_head"):
                    out_f, in_f = mod.weight.shape
                    eff_rank = min(rank, out_f, in_f)
                    lora_a = torch.randn((eff_rank, in_f), generator=gen, dtype=torch.float32) * (
                        0.15 / (eff_rank**0.5)
                    )
                    lora_b = (
                        torch.randn((out_f, eff_rank), generator=gen, dtype=torch.float32) * 0.15
                    )
                    delta = (lora_b @ lora_a).to(device=mod.weight.device, dtype=mod.weight.dtype)
                    mod.weight.add_(delta)
        cloned.eval()
        return cloned

    lora_config_cls = cast("Callable[..., object]", peft_mod.LoraConfig)
    get_peft_model = cast(
        "Callable[[nn.Module, object], nn.Module]",
        peft_mod.get_peft_model,
    )
    linear_leaf_names = {
        name.rsplit(".", maxsplit=1)[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and not name.endswith("lm_head")
    }
    preferred = [t for t in ("q_proj", "v_proj") if t in linear_leaf_names]
    target_modules = preferred or sorted(linear_leaf_names)[:2]
    if not target_modules:
        msg = "Cannot attach deterministic PEFT LoRA: model has no non-lm_head nn.Linear layers."
        raise ValueError(msg)

    lora_cfg = lora_config_cls(
        r=rank,
        lora_alpha=rank * 2,
        target_modules=target_modules,
        lora_dropout=0.0,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                noise = torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.02
                param.copy_(noise.to(device=param.device, dtype=param.dtype))
    peft_model.eval()
    return peft_model


def _run_live_vision_study(seed: int, opts: _LiveStudyOptions) -> DiffReport:
    model_a, model_b = resolve_vision_pair(os.environ.get("HF_TOKEN"))
    return diff_hf_models(
        HFModelSpec(repo_or_path=model_a, dtype="float32"),
        HFModelSpec(repo_or_path=model_b, dtype="float32"),
        engine="continuous",
        max_layers=opts.max_layers,
        probes=opts.probes,
        samples=opts.samples,
        seed=seed,
        study_id="vision-vit-vs-convnext",
        title="Vision Inductive Geometry: ViT vs. ConvNeXt",
        description=f"Continuous pullback geometry comparing {model_a} against {model_b}.",
        model_loader=opts.model_loader,
    )


def _run_live_instruct_study(seed: int, opts: _LiveStudyOptions) -> DiffReport:
    return diff_hf_models(
        HFModelSpec(repo_or_path=QWEN_BASE_MODEL_ID),
        HFModelSpec(repo_or_path=QWEN_INSTRUCT_MODEL_ID),
        engine="statistical",
        max_layers=opts.max_layers,
        probes=opts.probes,
        samples=opts.samples,
        seq_len=opts.seq_len,
        seed=seed,
        study_id="qwen3b-base-vs-instruct",
        title="Qwen2.5-3B Base vs. Instruct Alignment",
        description="Statistical Fisher-Rao pullback mapping post-training alignment shifts.",
        model_loader=opts.model_loader,
    )


def _run_live_nf4_study(seed: int, opts: _LiveStudyOptions) -> DiffReport:
    return diff_hf_models(
        HFModelSpec(repo_or_path=QWEN_BASE_MODEL_ID, dtype="bfloat16"),
        HFModelSpec(repo_or_path=QWEN_BASE_MODEL_ID, quantize_nf4=True, dtype="bfloat16"),
        engine="statistical",
        max_layers=opts.max_layers,
        probes=opts.probes,
        samples=opts.samples,
        seq_len=opts.seq_len,
        seed=seed,
        study_id="qwen3b-bf16-vs-nf4",
        title="Qwen2.5-3B BF16 vs. NF4 Quantization Warp",
        description=(
            "Statistical Fisher-Rao pullback comparing BF16 vs. bitsandbytes NF4 "
            "with CentralFDBackend auto-routing."
        ),
        model_loader=opts.model_loader,
    )


def _run_live_lora_study(seed: int, opts: _LiveStudyOptions) -> DiffReport:
    base_spec = HFModelSpec(repo_or_path=QWEN_BASE_MODEL_ID)
    if opts.lora_adapter is not None:
        lora_spec = HFModelSpec(repo_or_path=QWEN_BASE_MODEL_ID, lora_adapter=opts.lora_adapter)
        return diff_hf_models(
            base_spec,
            lora_spec,
            engine="statistical",
            max_layers=opts.max_layers,
            probes=opts.probes,
            samples=opts.samples,
            seq_len=opts.seq_len,
            seed=seed,
            study_id="qwen3b-lora-rank-sweep",
            title=f"Qwen2.5-3B Base vs. LoRA ({opts.lora_adapter})",
            description="Statistical Fisher-Rao pullback comparing Base vs. PEFT LoRA adapter.",
            model_loader=opts.model_loader,
        )

    lora_spec = HFModelSpec(
        repo_or_path=QWEN_BASE_MODEL_ID,
        lora_adapter=_SYNTHETIC_LORA_MARKER,
    )
    underlying_loader = load_hf_model if opts.model_loader is None else opts.model_loader

    def _lora_loader(spec: HFModelSpec, *, task: str = "causal-lm") -> nn.Module:
        if spec.lora_adapter == _SYNTHETIC_LORA_MARKER:
            loaded_base = _call_loader(underlying_loader, base_spec, task=task)
            return _apply_deterministic_lora(
                loaded_base,
                rank=_DEFAULT_LORA_RANK,
                seed=seed,
                allow_linear_fallback=opts.model_loader is not None,
            )
        return _call_loader(underlying_loader, spec, task=task)

    return diff_hf_models(
        base_spec,
        lora_spec,
        engine="statistical",
        max_layers=opts.max_layers,
        probes=opts.probes,
        samples=opts.samples,
        seq_len=opts.seq_len,
        seed=seed,
        study_id="qwen3b-lora-rank-sweep",
        title="Qwen2.5-3B Base vs. LoRA Rank-16 Sweep",
        description=(
            "Statistical Fisher-Rao pullback comparing Base vs. "
            "deterministic PEFT LoraConfig(r=16)."
        ),
        model_loader=_lora_loader,
    )


def _run_study(
    study_id: str,
    *,
    dry_run: bool,
    seed: int,
    live_opts: _LiveStudyOptions | None = None,
) -> DiffReport:
    if study_id == "paper-repro-rich-vs-lazy":
        return run_demo_study(
            "rich-vs-lazy",
            probes=_DRY_RUN_PROBES if dry_run else 6,
            samples=_DRY_RUN_SAMPLES if dry_run else 32,
            seed=seed,
        )
    if study_id == "paper-repro-rnn-vs-ssm":
        return run_demo_study(
            "rnn-vs-ssm",
            probes=_DRY_RUN_PROBES if dry_run else 4,
            samples=_DRY_RUN_SAMPLES if dry_run else 32,
            seed=seed,
        )

    if dry_run:
        dry_dispatch: dict[str, Callable[[int], DiffReport]] = {
            "vision-vit-vs-convnext": _run_dry_vision_study,
            "qwen3b-lora-rank-sweep": _run_dry_lora_study,
            "qwen3b-bf16-vs-nf4": _run_dry_nf4_study,
            "qwen3b-base-vs-instruct": _run_dry_instruct_study,
        }
        if study_id in dry_dispatch:
            return dry_dispatch[study_id](seed)
        msg = f"Unknown study_id: {study_id!r}"
        raise ValueError(msg)

    opts = live_opts if live_opts is not None else _LiveStudyOptions()
    live_dispatch: dict[str, Callable[[int, _LiveStudyOptions], DiffReport]] = {
        "vision-vit-vs-convnext": _run_live_vision_study,
        "qwen3b-lora-rank-sweep": _run_live_lora_study,
        "qwen3b-bf16-vs-nf4": _run_live_nf4_study,
        "qwen3b-base-vs-instruct": _run_live_instruct_study,
    }
    if study_id in live_dispatch:
        return live_dispatch[study_id](seed, opts)
    msg = f"Unknown study_id: {study_id!r}"
    raise ValueError(msg)


def _build_killswitch_config(*, dry_run: bool) -> E2EKillSwitchConfig | None:
    try:
        return E2EKillSwitchConfig.from_env()
    except ValueError:
        if dry_run:
            return E2EKillSwitchConfig(
                api_key="dry-run-key",
                auth_token="dry-run-token",  # noqa: S106
                project_id="dry-run-project",
                node_id="dry-run-node",
            )
        logger.exception("E2E kill-switch environment variables missing in live mode!")
        return None


def _sync_directory(  # noqa: PLR0913
    directory: Path,
    *,
    r2_prefix: str | None,
    hf_repo: str | None,
    hf_path_in_repo: str | None = None,
    hf_ignore_patterns: Sequence[str] | None = None,
    dry_run: bool,
) -> tuple[list[str], str | None]:
    keys = upload_dir_to_r2(directory, r2_prefix, dry_run=dry_run) if r2_prefix else []
    hf_msg: str | None = None
    if hf_repo:
        hf_msg = upload_dir_to_hf(
            directory,
            hf_repo,
            path_in_repo=hf_path_in_repo,
            ignore_patterns=hf_ignore_patterns,
            dry_run=dry_run,
        )
    return keys, hf_msg


def run_batch(  # noqa: C901, PLR0912, PLR0913, PLR0915
    *,
    out_dir: Path,
    study_ids: Sequence[str] = FLAGSHIP_STUDY_IDS,
    dry_run: bool = False,
    seed: int = 42,
    r2_prefix: str | None = "manifolddiff-atlas",
    hf_repo: str | None = None,
    allow_poweroff_fallback: bool = True,
    lora_adapter: str | None = None,
    model_loader: Callable[..., nn.Module] | None = None,
    probes: int = _DEFAULT_LIVE_PROBES,
    samples: int = _DEFAULT_LIVE_SAMPLES,
    max_layers: int = _DEFAULT_LIVE_MAX_LAYERS,
    seq_len: int = _DEFAULT_LIVE_SEQ_LEN,
) -> BatchRunSummary:
    """Run flagship ManifoldDiff studies with atomic per-study checkpoints & kill-switch."""
    t0 = time.perf_counter()
    unknown = [sid for sid in study_ids if sid not in FLAGSHIP_STUDY_IDS]
    if unknown:
        msg = f"Unknown flagship study ID(s): {', '.join(unknown)}"
        raise ValueError(msg)

    live_opts = _LiveStudyOptions(
        probes=probes,
        samples=samples,
        max_layers=max_layers,
        seq_len=seq_len,
        lora_adapter=lora_adapter,
        model_loader=model_loader,
    )
    clean_r2_prefix = r2_prefix.rstrip("/") if r2_prefix else None

    reports_root = out_dir / "reports"
    atlas_dir = out_dir / "atlas"
    reports_root.mkdir(parents=True, exist_ok=True)

    completed_studies: list[str] = []
    skipped_studies: list[str] = []
    uploaded_r2_keys: list[str] = []
    last_hf_msg: str | None = None
    preempted = False
    atlas_manifest_path: Path | None = None
    verified_checksum_count = 0
    termination_result: TerminationResult | None = None

    preempt_flag = {"triggered": False}

    def _handle_sigterm(signum: int, _frame: FrameType | None) -> None:
        preempt_flag["triggered"] = True
        logger.warning(
            "Received signal %d (Spot preemption). Flushing artifacts and exiting.",
            signum,
        )
        msg = f"Preempted by signal {signum}"
        raise PreemptionError(msg)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        completed_dirs: list[Path] = []
        for study_id in study_ids:
            if preempt_flag["triggered"]:
                preempted = True
                break

            study_dir = reports_root / study_id
            if _is_study_completed(study_dir, study_id):
                logger.info(
                    "Skipping completed study %s (found %s).",
                    study_id,
                    COMPLETION_MARKER_NAME,
                )
                skipped_studies.append(study_id)
                completed_dirs.append(study_dir)
                continue

            logger.info("Running study %s (dry_run=%s, seed=%d)...", study_id, dry_run, seed)
            report = _run_study(study_id, dry_run=dry_run, seed=seed, live_opts=live_opts)
            write_report_parquet(report, study_dir)
            _write_completion_marker(study_dir, study_id, dry_run=dry_run)
            completed_studies.append(study_id)
            completed_dirs.append(study_dir)

            keys, hf_msg = _sync_directory(
                study_dir,
                r2_prefix=f"{clean_r2_prefix}/reports/{study_id}" if clean_r2_prefix else None,
                hf_repo=hf_repo,
                hf_path_in_repo=f"reports/{study_id}",
                hf_ignore_patterns=(COMPLETION_MARKER_NAME, f"{COMPLETION_MARKER_NAME}.tmp.*"),
                dry_run=dry_run,
            )
            uploaded_r2_keys.extend(keys)
            if hf_msg is not None:
                last_hf_msg = hf_msg

        if completed_dirs and not preempted:
            manifest = build_atlas_bundle(completed_dirs, atlas_dir)
            atlas_manifest_path = atlas_dir / "manifest.json"
            verified_checksum_count = verify_sha256sums(atlas_dir / "SHA256SUMS.txt", atlas_dir)
            for entry in manifest.studies:
                study_atlas_dir = atlas_dir / entry.study_id
                verify_sha256sums(study_atlas_dir / "SHA256SUMS.txt", study_atlas_dir)
            keys, hf_msg = _sync_directory(
                atlas_dir,
                r2_prefix=f"{clean_r2_prefix}/atlas" if clean_r2_prefix else None,
                hf_repo=hf_repo,
                hf_path_in_repo="atlas",
                dry_run=dry_run,
            )
            uploaded_r2_keys.extend(keys)
            if hf_msg is not None:
                last_hf_msg = hf_msg
    except PreemptionError:
        preempted = True
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if reports_root.is_dir():
            try:
                keys, hf_msg = _sync_directory(
                    reports_root,
                    r2_prefix=f"{clean_r2_prefix}/checkpoint-final" if clean_r2_prefix else None,
                    hf_repo=hf_repo,
                    hf_path_in_repo="checkpoint-final",
                    hf_ignore_patterns=(
                        COMPLETION_MARKER_NAME,
                        f"{COMPLETION_MARKER_NAME}.tmp.*",
                        f"*/{COMPLETION_MARKER_NAME}",
                        f"*/{COMPLETION_MARKER_NAME}.tmp.*",
                    ),
                    dry_run=dry_run,
                )
                uploaded_r2_keys.extend(keys)
                if hf_msg is not None:
                    last_hf_msg = hf_msg
            except Exception:
                logger.exception("Final checkpoint sync failed during teardown.")

        ks_cfg = _build_killswitch_config(dry_run=dry_run)
        if ks_cfg is not None:
            termination_result = terminate_e2e_node(
                ks_cfg,
                dry_run=dry_run,
                allow_poweroff_fallback=allow_poweroff_fallback and not dry_run,
            )
        zero_resource_audit_checklist()

    elapsed_s = time.perf_counter() - t0
    return BatchRunSummary(
        out_dir=out_dir,
        dry_run=dry_run,
        completed_studies=completed_studies,
        skipped_studies=skipped_studies,
        preempted=preempted,
        atlas_manifest_path=atlas_manifest_path,
        verified_checksum_count=verified_checksum_count,
        r2_uploaded_keys=uploaded_r2_keys,
        hf_upload_message=last_hf_msg,
        termination_result=termination_result,
        elapsed_s=elapsed_s,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preemption-resilient ManifoldDiff E2E Networks Spot GPU batch runner.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./e2e_artifacts"),
        help="Output directory for reports/ and compiled atlas/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast local PyTorch proxy studies, dry-run R2/HF sync, and dry-run kill-switch.",
    )
    parser.add_argument(
        "--studies",
        nargs="+",
        default=list(FLAGSHIP_STUDY_IDS),
        choices=list(FLAGSHIP_STUDY_IDS),
        help="Subset of flagship studies to execute.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--r2-prefix",
        type=str,
        default="manifolddiff-atlas",
        help="Cloudflare R2 object key prefix.",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional Hugging Face dataset repo ID (e.g. user/manifolddiff-atlas).",
    )
    parser.add_argument(
        "--lora-adapter",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter repo/path for qwen3b-lora-rank-sweep.",
    )
    parser.add_argument(
        "--no-poweroff-fallback",
        action="store_true",
        help="Disable Layer-2 `sudo -n poweroff` fallback if Layer-1 E2E API fails.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    summary = run_batch(
        out_dir=args.out,
        study_ids=args.studies,
        dry_run=bool(args.dry_run),
        seed=int(args.seed),
        r2_prefix=str(args.r2_prefix),
        hf_repo=args.hf_repo,
        allow_poweroff_fallback=not bool(args.no_poweroff_fallback),
        lora_adapter=args.lora_adapter,
    )
    print(
        f"Batch finished in {summary.elapsed_s:.2f}s | "
        f"completed={len(summary.completed_studies)} skipped={len(summary.skipped_studies)} "
        f"preempted={summary.preempted} verified_sha256={summary.verified_checksum_count}"
    )
    return 143 if summary.preempted else 0


if __name__ == "__main__":
    sys.exit(main())
