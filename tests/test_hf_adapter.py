"""Tests for Hugging Face / PEFT / NF4 adapter and CLI integration."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
from torch import nn
from typer.testing import CliRunner

from manifolddiff import HFModelSpec, diff_hf_models
from manifolddiff.cli import app
from manifolddiff.hf_adapter import (
    discover_layers,
    extract_lm_head_bias,
    extract_lm_head_weight,
    load_hf_model,
)
from manifolddiff.io.safe_loader import SafeLoadPolicy, UnsafeCheckpointError

if TYPE_CHECKING:
    from pathlib import Path

    from manifolddiff.io.schema import DiffReport

_runner = CliRunner()


class _FakeTransformerBlock(nn.Module):
    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model * 2, d_model)
        with torch.no_grad():
            self.fc1.weight.normal_(0.0, 0.25, generator=gen)
            self.fc1.bias.zero_()
            self.fc2.weight.normal_(0.0, 0.25, generator=gen)
            self.fc2.bias.zero_()

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        out = hidden_states + 0.3 * self.fc2(self.act(self.fc1(self.norm(hidden_states))))
        return (out, None)


class _FakeQwenBackbone(nn.Module):
    def __init__(self, d_model: int, num_layers: int, seed: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_FakeTransformerBlock(d_model, seed + idx) for idx in range(num_layers)]
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        h = inputs_embeds
        for layer in self.layers:
            h, _ = layer(h)
        return h


class _FakeCausalLM(nn.Module):
    """Duck-typed HF CausalLM exposing model.layers.*, inputs_embeds, and get_output_embeddings."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        d_model: int = 16,
        vocab_size: int = 64,
        num_layers: int = 6,
        seed: int = 1,
        use_get_output_embeddings: bool = True,
        is_loaded_in_4bit: bool = False,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed + 500)
        self.config = SimpleNamespace(
            hidden_size=d_model,
            vocab_size=vocab_size,
            architectures=["Qwen2ForCausalLM"],
        )
        self.model = _FakeQwenBackbone(d_model, num_layers, seed)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.normal_(0.0, 0.2, generator=gen)
        self._use_getter = use_get_output_embeddings
        self.is_loaded_in_4bit = is_loaded_in_4bit

    def get_output_embeddings(self) -> nn.Module | None:
        return self.lm_head if self._use_getter else None

    def forward(
        self,
        inputs_embeds: torch.Tensor | None = None,
        *,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        _ = use_cache
        if inputs_embeds is None:
            msg = "inputs_embeds is required"
            raise ValueError(msg)
        hidden = self.model(inputs_embeds)
        return SimpleNamespace(logits=self.lm_head(hidden), last_hidden_state=hidden)


class _FakeViTLayer(nn.Module):
    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.proj.weight.normal_(0.0, 0.25, generator=gen)
            self.proj.bias.zero_()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + 0.2 * torch.tanh(self.proj(x)),)


class _FakeViTEncoder(nn.Module):
    def __init__(self, num_layers: int, seed: int) -> None:
        super().__init__()
        self.layer = nn.ModuleList([_FakeViTLayer(12, seed + idx) for idx in range(num_layers)])


class _FakeViTModel(nn.Module):
    """Duck-typed HF ViT/DINOv2 exposing encoder.layer.* and taking pixel_values."""

    def __init__(self, image_size: int = 16, num_layers: int = 6, seed: int = 10) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_size=image_size, num_channels=3)
        self.patch_embed = nn.Conv2d(3, 12, kernel_size=4, stride=4)
        self.encoder = _FakeViTEncoder(num_layers, seed)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        h = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        for blk in self.encoder.layer:
            out = cast("tuple[torch.Tensor]", blk(h))
            h = out[0]
        return SimpleNamespace(last_hidden_state=h)


class _FakeConvNeXtEncoder(nn.Module):
    def __init__(self, num_stages: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        stages: list[nn.Module] = []
        for _ in range(num_stages):
            dw = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8)
            pw = nn.Conv2d(8, 8, kernel_size=1)
            with torch.no_grad():
                dw.weight.normal_(0.0, 0.25, generator=gen)
                pw.weight.normal_(0.0, 0.25, generator=gen)
            stages.append(nn.Sequential(dw, nn.GELU(), pw))
        self.stages = nn.ModuleList(stages)


class _FakeConvNeXtModel(nn.Module):
    """Duck-typed HF ConvNeXt exposing encoder.stages.* and taking pixel_values."""

    def __init__(self, image_size: int = 16, num_stages: int = 4, seed: int = 20) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_size=image_size, num_channels=3)
        self.stem = nn.Conv2d(3, 8, kernel_size=2, stride=2)
        self.encoder = _FakeConvNeXtEncoder(num_stages, seed)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        h = self.stem(pixel_values)
        for stage in self.encoder.stages:
            delta = cast("torch.Tensor", stage(h))
            h = h + 0.2 * delta
        return SimpleNamespace(last_hidden_state=h)


def test_hf_model_spec_defaults_and_validation() -> None:
    spec = HFModelSpec(repo_or_path="Qwen/Qwen2.5-3B")
    assert spec.revision == "main"
    assert spec.lora_adapter is None
    assert spec.quantize_nf4 is False
    assert spec.dtype == "bfloat16"
    assert spec.policy == SafeLoadPolicy()

    with pytest.raises(ValueError, match="repo_or_path"):
        HFModelSpec(repo_or_path="   ")
    with pytest.raises(ValueError, match="revision"):
        HFModelSpec(repo_or_path="org/model", revision="")
    with pytest.raises(ValueError, match="lora_adapter"):
        HFModelSpec(repo_or_path="org/model", lora_adapter="  ")


def test_discover_layers_canonical_patterns_subsampling_and_fallback() -> None:
    # 1. model.layers.* with numerical ordering and even subsampling (24 -> 4)
    lm_deep = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=24, seed=1)
    discovered = discover_layers(lm_deep, max_layers=4)
    assert len(discovered) == 4
    assert discovered[0] == "model.layers.0"
    assert discovered[-1] == "model.layers.23"
    assert discovered == ["model.layers.0", "model.layers.8", "model.layers.15", "model.layers.23"]

    # 2. transformer.h.*
    gpt = nn.Module()
    transformer = nn.Module()
    transformer.h = nn.ModuleList([nn.Linear(4, 4) for _ in range(5)])
    gpt.transformer = transformer
    assert discover_layers(gpt, max_layers=12) == [f"transformer.h.{i}" for i in range(5)]

    # 3. encoder.layer.* and encoder.stages.*
    vit = _FakeViTModel(num_layers=6)
    assert discover_layers(vit, max_layers=3) == [
        "encoder.layer.0",
        "encoder.layer.2",
        "encoder.layer.5",
    ]
    conv = _FakeConvNeXtModel(num_stages=4)
    assert discover_layers(conv, max_layers=8) == [f"encoder.stages.{i}" for i in range(4)]

    # 4. blocks.*
    blk_net = nn.Module()
    blk_net.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])
    assert discover_layers(blk_net, max_layers=12) == ["blocks.0", "blocks.1", "blocks.2"]

    # 5. Fallback to nn.Linear / nn.Conv2d (excluding lm_head when other layers exist)
    mlp = nn.Module()
    mlp.fc1 = nn.Linear(4, 8)
    mlp.fc2 = nn.Linear(8, 8)
    mlp.lm_head = nn.Linear(8, 16)
    assert discover_layers(mlp, max_layers=12) == ["fc1", "fc2"]

    # 6. Validation errors
    with pytest.raises(ValueError, match="max_layers"):
        discover_layers(lm_deep, max_layers=0)
    with pytest.raises(ValueError, match="discover"):
        discover_layers(nn.Module(), max_layers=4)


def test_extract_lm_head_weight_non_mutating_and_variants() -> None:
    lm_via_getter = _FakeCausalLM(d_model=12, vocab_size=40, use_get_output_embeddings=True)
    w_before = lm_via_getter.lm_head.weight.detach().clone()
    extracted = extract_lm_head_weight(lm_via_getter)
    assert extracted is not None
    assert extracted.shape == (40, 12)
    assert torch.equal(extracted, w_before)
    assert torch.equal(lm_via_getter.lm_head.weight, w_before)

    lm_via_attr = _FakeCausalLM(d_model=12, vocab_size=40, use_get_output_embeddings=False)
    extracted_attr = extract_lm_head_weight(lm_via_attr)
    assert extracted_attr is not None
    assert extracted_attr.shape == (40, 12)

    vit = _FakeViTModel()
    assert extract_lm_head_weight(vit) is None


def test_load_hf_model_enforces_policy_and_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsafe_spec = HFModelSpec(
        repo_or_path="org/model",
        policy=SafeLoadPolicy(use_safetensors=False, allow_unsafe_pickle=False),
    )
    with pytest.raises(UnsafeCheckpointError, match="use_safetensors"):
        load_hf_model(unsafe_spec)

    real_import = importlib.import_module

    def _missing_transformers(name: str, package: str | None = None) -> object:
        if name == "transformers":
            raise ModuleNotFoundError(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_transformers)
    with pytest.raises(ImportError, match="uv sync --extra hf --extra quant"):
        load_hf_model(HFModelSpec(repo_or_path="org/model"))


def test_load_hf_model_passes_safe_kwargs_peft_and_nf4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module
    recorded_calls: list[dict[str, object]] = []
    fake_lm = _FakeCausalLM(d_model=8, vocab_size=16, num_layers=2)

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> SimpleNamespace:
            recorded_calls.append({"fn": "AutoConfig", "repo": repo, "kwargs": kwargs})
            return SimpleNamespace(architectures=["Qwen2ForCausalLM"], vocab_size=16)

    class _FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> nn.Module:
            recorded_calls.append({"fn": "AutoModelForCausalLM", "repo": repo, "kwargs": kwargs})
            return fake_lm

    class _FakeBnBConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(base: nn.Module, adapter_id: str, **kwargs: object) -> nn.Module:
            recorded_calls.append({"fn": "PeftModel", "adapter_id": adapter_id, "kwargs": kwargs})
            return base

    fake_transformers = SimpleNamespace(
        AutoConfig=_FakeAutoConfig,
        AutoModelForCausalLM=_FakeAutoModelForCausalLM,
        AutoModel=_FakeAutoModelForCausalLM,
        BitsAndBytesConfig=_FakeBnBConfig,
    )
    fake_peft = SimpleNamespace(PeftModel=_FakePeftModel)
    fake_bnb = SimpleNamespace(__version__="0.44.0")
    fake_registry: dict[str, object] = {
        "transformers": fake_transformers,
        "peft": fake_peft,
        "bitsandbytes": fake_bnb,
    }

    def _fake_import_all(name: str, package: str | None = None) -> object:
        if name in fake_registry:
            return fake_registry[name]
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import_all)

    spec_warn = HFModelSpec(
        repo_or_path="Qwen/Qwen2.5-3B",
        revision="rev1",
        lora_adapter="org/qwen-lora",
        quantize_nf4=True,
        dtype="float32",
        policy=SafeLoadPolicy(trust_remote_code=True),
    )
    with pytest.warns(UserWarning, match="trust_remote_code"):
        loaded = load_hf_model(spec_warn, task="auto", device="cpu")

    assert loaded is fake_lm
    causal_call = next(c for c in recorded_calls if c["fn"] == "AutoModelForCausalLM")
    assert isinstance(causal_call["kwargs"], dict)
    causal_kwargs = cast("dict[str, object]", causal_call["kwargs"])
    assert causal_kwargs["use_safetensors"] is True
    assert causal_kwargs["trust_remote_code"] is True
    assert causal_kwargs["revision"] == "rev1"
    quant_cfg = causal_kwargs["quantization_config"]
    assert isinstance(quant_cfg, _FakeBnBConfig)
    assert quant_cfg.kwargs["bnb_4bit_quant_type"] == "nf4"
    peft_call = next(c for c in recorded_calls if c["fn"] == "PeftModel")
    assert peft_call["adapter_id"] == "org/qwen-lora"
    peft_kwargs = cast("dict[str, object]", peft_call["kwargs"])
    assert peft_kwargs["use_safetensors"] is True


def test_diff_hf_models_statistical_and_nf4_central_fd_routing() -> None:
    model_a = _FakeCausalLM(d_model=16, vocab_size=64, num_layers=6, seed=10)
    model_b = _FakeCausalLM(d_model=16, vocab_size=64, num_layers=6, seed=99)

    def _loader(spec: HFModelSpec) -> nn.Module:
        return model_a if spec.repo_or_path == "Qwen/Base" else model_b

    spec_a = HFModelSpec(repo_or_path="Qwen/Base", dtype="float32")
    spec_b = HFModelSpec(repo_or_path="Qwen/NF4", quantize_nf4=True, dtype="float32")

    report = diff_hf_models(
        spec_a,
        spec_b,
        engine="auto",
        max_layers=3,
        probes=4,
        samples=4,
        seq_len=4,
        seed=42,
        model_loader=_loader,
    )
    assert report.provenance.engine == "statistical"
    assert report.provenance.ad_backend == "central_fd"
    assert len(report.layers) == 3
    assert [layer.layer_name for layer in report.layers] == [
        "model.layers.0",
        "model.layers.2",
        "model.layers.5",
    ]
    assert all(layer.ad_backend == "central_fd" for layer in report.layers)
    assert report.max_msa_distance() > 0.0

    # Identical models with non-quantized specs route to exact_dual_jvp and give ~0 distance
    spec_same = HFModelSpec(repo_or_path="Qwen/Base", dtype="float32")
    same_report = diff_hf_models(
        spec_a,
        spec_same,
        engine="auto",
        max_layers=2,
        probes=4,
        samples=4,
        seq_len=3,
        seed=42,
        model_loader=_loader,
    )
    assert same_report.provenance.engine == "statistical"
    assert same_report.provenance.ad_backend == "exact_dual_jvp"
    for layer in same_report.layers:
        assert layer.msa_distance == pytest.approx(0.0, abs=1e-5)


def test_diff_hf_models_vision_heterogeneous_continuous_auto() -> None:
    vit = _FakeViTModel(image_size=16, num_layers=6, seed=11)
    conv = _FakeConvNeXtModel(image_size=16, num_stages=4, seed=22)

    def _loader(spec: HFModelSpec) -> nn.Module:
        return vit if "dinov2" in spec.repo_or_path else conv

    report = diff_hf_models(
        HFModelSpec(repo_or_path="facebook/dinov2-base", dtype="float32"),
        HFModelSpec(repo_or_path="facebook/convnext-base-224", dtype="float32"),
        engine="auto",
        max_layers=4,
        probes=4,
        samples=4,
        seed=7,
        study_id="vision-vit-vs-convnext",
        model_loader=_loader,
    )
    assert report.study_id == "vision-vit-vs-convnext"
    assert report.provenance.engine == "continuous"
    assert len(report.layers) == 4
    assert report.max_msa_distance() > 0.0


def test_diff_hf_models_rejects_unsafe_policy_even_with_custom_loader() -> None:
    lm = _FakeCausalLM(d_model=8, vocab_size=16, num_layers=2)
    unsafe = HFModelSpec(
        repo_or_path="org/unsafe",
        policy=SafeLoadPolicy(use_safetensors=False, allow_unsafe_pickle=False),
    )

    def _return_lm(_spec: HFModelSpec) -> nn.Module:
        return lm

    with pytest.raises(UnsafeCheckpointError, match="use_safetensors"):
        diff_hf_models(
            unsafe,
            HFModelSpec(repo_or_path="org/safe"),
            probes=2,
            samples=2,
            model_loader=_return_lm,
        )


def test_cli_diff_hf_models_flags_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Missing model_b when only model_a is given fails cleanly with exit code 1
    res_one = _runner.invoke(app, ["diff", "org/model-a"])
    assert res_one.exit_code == 1

    # 2. Missing transformers extra produces clear actionable error & exit code 1
    def _raise_import_error(*_args: object, **_kwargs: object) -> object:
        msg = (
            "Loading Hugging Face models requires optional extras: uv sync --extra hf --extra quant"
        )
        raise ImportError(msg)

    monkeypatch.setattr("manifolddiff.cli.diff_hf_models", _raise_import_error)
    res_missing = _runner.invoke(
        app,
        [
            "diff",
            "Qwen/Qwen2.5-3B",
            "Qwen/Qwen2.5-3B-Instruct",
            "--engine",
            "statistical",
            "--quantize-b",
            "nf4",
            "--lora-b",
            "org/lora",
            "--layers",
            "model.layers.0,model.layers.1",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert res_missing.exit_code == 1
    assert "uv sync --extra hf --extra quant" in " ".join(res_missing.output.split())

    # 3. Real CLI invocation with patched diff_hf_models writing Parquet + HTML
    lm_a = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=1)
    lm_b = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=2)
    captured_specs: list[tuple[HFModelSpec, HFModelSpec, list[str] | None]] = []

    def _run_with_fake_loader(  # noqa: PLR0913
        spec_a: HFModelSpec,
        spec_b: HFModelSpec,
        *,
        engine: str = "auto",
        layer_names: list[str] | None = None,
        probes: int = 8,
        samples: int = 16,
        seed: int = 42,
        damping_eps: float = 1e-5,
    ) -> DiffReport:
        captured_specs.append((spec_a, spec_b, layer_names))
        resolved = (
            "continuous"
            if engine == "continuous"
            else "statistical"
            if engine == "statistical"
            else "auto"
        )

        def _pick_lm(spec: HFModelSpec) -> nn.Module:
            return lm_a if spec.repo_or_path == "Qwen/A" else lm_b

        return diff_hf_models(
            spec_a,
            spec_b,
            engine=resolved,
            layer_names=layer_names,
            probes=probes,
            samples=samples,
            seed=seed,
            damping_eps=damping_eps,
            model_loader=_pick_lm,
        )

    monkeypatch.setattr("manifolddiff.cli.diff_hf_models", _run_with_fake_loader)
    out_dir = tmp_path / "hf-cli-out"
    res_ok = _runner.invoke(
        app,
        [
            "diff",
            "Qwen/A",
            "Qwen/B",
            "--engine",
            "auto",
            "--quantize-b",
            "nf4",
            "--lora-b",
            "org/lora-b",
            "--layers",
            "model.layers.0,model.layers.1",
            "--allow-unsafe-pickle",
            "--trust-remote-code",
            "--probes",
            "2",
            "--samples",
            "2",
            "--out",
            str(out_dir),
            "--html",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert (out_dir / "layers.parquet").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.html").is_file()
    assert len(captured_specs) == 1
    spec_a_seen, spec_b_seen, layers_seen = captured_specs[0]
    assert spec_a_seen.repo_or_path == "Qwen/A"
    assert spec_a_seen.policy.allow_unsafe_pickle is True
    assert spec_a_seen.policy.trust_remote_code is True
    assert spec_a_seen.policy.use_safetensors is False
    assert spec_b_seen.quantize_nf4 is True
    assert spec_b_seen.lora_adapter == "org/lora-b"
    assert layers_seen == ["model.layers.0", "model.layers.1"]


def test_hf_adapter_extracts_lm_head_bias_and_resolves_peft_layers() -> None:
    base = _FakeCausalLM(d_model=10, vocab_size=32, num_layers=3, seed=5)
    base.lm_head = nn.Linear(10, 32, bias=True)
    with torch.no_grad():
        base.lm_head.bias.fill_(0.25)

    extracted_bias = extract_lm_head_bias(base)
    assert extracted_bias is not None
    assert extracted_bias.shape == (32,)
    assert torch.allclose(extracted_bias, torch.full((32,), 0.25))

    # Wrap model_b in a PeftModel-like base_model.model hierarchy
    class _FakePeftWrapper(nn.Module):
        def __init__(self, inner: _FakeCausalLM) -> None:
            super().__init__()
            self.base_model = nn.Module()
            self.base_model.model = inner

        def get_base_model(self) -> nn.Module:
            return cast("nn.Module", self.base_model.model)

        def forward(
            self,
            inputs_embeds: torch.Tensor | None = None,
            *,
            use_cache: bool = False,
        ) -> SimpleNamespace:
            inner = cast("_FakeCausalLM", self.base_model.model)
            return inner(inputs_embeds=inputs_embeds, use_cache=use_cache)

    inner_b = _FakeCausalLM(d_model=10, vocab_size=32, num_layers=3, seed=9)
    inner_b.lm_head = nn.Linear(10, 32, bias=True)
    peft_like = _FakePeftWrapper(inner_b)

    def _loader(spec: HFModelSpec) -> nn.Module:
        return peft_like if spec.lora_adapter else base

    # Explicit --layers without base_model.model. prefix must resolve cleanly
    rep_explicit = diff_hf_models(
        HFModelSpec(repo_or_path="Qwen/Base", dtype="float32"),
        HFModelSpec(repo_or_path="Qwen/Base", lora_adapter="org/lora", dtype="float32"),
        engine="statistical",
        layer_names=["model.layers.0", "model.layers.2"],
        probes=4,
        samples=3,
        seq_len=600,  # > 512 verifies seq_len forwarding to AD dispatcher -> central_fd
        seed=42,
        model_loader=_loader,
    )
    assert [layer.layer_name for layer in rep_explicit.layers] == [
        "model.layers.0",
        "model.layers.2",
    ]
    assert rep_explicit.provenance.ad_backend == "central_fd"

    # Auto-discovery aligns base_model.model.* cleanly without stage_0 mismatches
    rep_auto = diff_hf_models(
        HFModelSpec(repo_or_path="Qwen/Base", dtype="float32"),
        HFModelSpec(repo_or_path="Qwen/Base", lora_adapter="org/lora", dtype="float32"),
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=8,
        seed=42,
        model_loader=_loader,
    )
    assert [layer.layer_name for layer in rep_auto.layers] == ["model.layers.0", "model.layers.2"]
