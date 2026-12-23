"""Hugging Face, PEFT LoRA, and bitsandbytes NF4 model loading and diff adapters."""

from __future__ import annotations

import importlib
import inspect
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Self, cast

import torch
from torch import nn

from manifolddiff.api import BaselineMode, DiffConfig, EngineMode, diff_modules
from manifolddiff.io.safe_loader import (
    SafeLoadPolicy,
    UnsafeCheckpointError,
    hf_load_kwargs,
    validate_checkpoint_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from torch.utils.hooks import RemovableHandle

    from manifolddiff.io.schema import DiffReport

DTypeName = Literal["bfloat16", "float16", "float32"]
TaskMode = Literal["auto", "causal-lm", "vision"]
AdapterEngineMode = Literal["auto", "continuous", "statistical"]
Modality = Literal["causal-lm", "vision"]

_INSTALL_HINT: Final[str] = "uv sync --extra hf --extra quant"
_DEFAULT_IMAGE_SIZE: Final[int] = 224
_DEFAULT_NUM_CHANNELS: Final[int] = 3
_DTYPE_MAP: Final[dict[DTypeName, torch.dtype]] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_CANONICAL_BLOCK_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^(?:.+\.)?model\.layers\.(\d+)$"),
    re.compile(r"^(?:.+\.)?transformer\.h\.(\d+)$"),
    re.compile(r"^(?:.+\.)?encoder\.layer\.(\d+)$"),
    re.compile(r"^(?:.+\.)?stages\.(\d+)$"),
    re.compile(r"^(?:.+\.)?blocks\.(\d+)$"),
)
_SLUG_SAFE_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class HFModelSpec:
    """Immutable specification for loading a Hugging Face model, LoRA, or NF4 checkpoint."""

    repo_or_path: str
    revision: str = "main"
    lora_adapter: str | None = None
    quantize_nf4: bool = False
    dtype: DTypeName = "bfloat16"
    policy: SafeLoadPolicy = field(default_factory=SafeLoadPolicy)

    def __post_init__(self) -> None:
        """Validate non-empty identifiers and supported dtype at construction time."""
        if not self.repo_or_path.strip():
            msg = "repo_or_path must be a non-empty Hugging Face repo ID or local path."
            raise ValueError(msg)
        if not self.revision.strip():
            msg = "revision must be a non-empty Git ref or commit SHA."
            raise ValueError(msg)
        if self.lora_adapter is not None and not self.lora_adapter.strip():
            msg = "lora_adapter, when provided, must be a non-empty repo ID or local path."
            raise ValueError(msg)
        if self.dtype not in _DTYPE_MAP:
            msg = f"Unsupported dtype {self.dtype!r}; choose 'bfloat16', 'float16', or 'float32'."
            raise ValueError(msg)


def _even_subsample(items: Sequence[str], max_items: int) -> list[str]:
    """Deterministically subsample an ordered sequence to at most ``max_items`` entries."""
    if max_items < 1:
        msg = f"max_layers must be >= 1, got {max_items}."
        raise ValueError(msg)
    count = len(items)
    if count <= max_items:
        return list(items)
    if max_items == 1:
        return [items[-1]]

    selected: list[str] = []
    seen: set[int] = set()
    for step in range(max_items):
        idx = round(step * (count - 1) / (max_items - 1))
        if idx not in seen:
            seen.add(idx)
            selected.append(items[idx])
    return selected


def discover_layers(model: nn.Module, *, max_layers: int = 12) -> list[str]:
    """Auto-discover canonical transformer or vision block layers from ``model``.

    Searches canonical Hugging Face block hierarchies in priority order
    (``model.layers.*``, ``transformer.h.*``, ``encoder.layer.*``, ``stages.*``,
    ``blocks.*``), evenly subsampling up to ``max_layers`` when deeper. Falls back
    to non-empty named ``nn.Linear`` / ``nn.Conv2d`` modules if no canonical blocks exist.
    """
    if max_layers < 1:
        msg = f"max_layers must be >= 1, got {max_layers}."
        raise ValueError(msg)

    named_modules = list(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))

    for pattern in _CANONICAL_BLOCK_PATTERNS:
        matches: list[tuple[int, int, str]] = []
        for name, _mod in named_modules:
            if not name:
                continue
            hit = pattern.match(name)
            if hit is not None:
                depth = name.count(".")
                matches.append((depth, int(hit.group(1)), name))
        if matches:
            min_depth = min(depth for depth, _, _ in matches)
            shallowest = sorted(
                ((idx, name) for depth, idx, name in matches if depth == min_depth),
                key=lambda item: item[0],
            )
            return _even_subsample([name for _, name in shallowest], max_layers)

    fallback_all = [
        name for name, mod in named_modules if name and isinstance(mod, (nn.Linear, nn.Conv2d))
    ]
    non_head = [
        name for name in fallback_all if name != "lm_head" and not name.endswith(".lm_head")
    ]
    chosen = non_head or fallback_all
    if not chosen:
        msg = (
            "Could not discover any canonical block, nn.Linear, or nn.Conv2d layers in model. "
            "Pass explicit layer_names instead."
        )
        raise ValueError(msg)
    return _even_subsample(chosen, max_layers)


def _extract_2d_weight(obj: object) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor) and obj.ndim == 2:  # noqa: PLR2004
        return obj.detach()
    weight = getattr(obj, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 2:  # noqa: PLR2004
        return weight.detach()
    return None


def _extract_1d_bias(obj: object) -> torch.Tensor | None:
    bias = getattr(obj, "bias", None)
    if isinstance(bias, torch.Tensor) and bias.ndim == 1:
        return bias.detach()
    return None


def extract_lm_head_bias(model: nn.Module) -> torch.Tensor | None:
    """Extract the optional ``(V,)`` unembedding bias vector without mutating model weights."""
    candidates: list[object] = [model]
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        inner = getattr(base_model, "model", None)
        if inner is not None:
            candidates.append(inner)

    for candidate in candidates:
        getter = getattr(candidate, "get_output_embeddings", None)
        if callable(getter):
            emb = getter()
            bias = _extract_1d_bias(emb)
            if bias is not None:
                return bias
        lm_head = getattr(candidate, "lm_head", None)
        bias = _extract_1d_bias(lm_head)
        if bias is not None:
            return bias
    return None


def extract_lm_head_weight(model: nn.Module) -> torch.Tensor | None:
    """Extract the ``(V, d_model)`` unembedding matrix without mutating model weights."""
    candidates: list[object] = [model]
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        inner = getattr(base_model, "model", None)
        if inner is not None:
            candidates.append(inner)

    for candidate in candidates:
        getter = getattr(candidate, "get_output_embeddings", None)
        if callable(getter):
            emb = getter()
            weight = _extract_2d_weight(emb)
            if weight is not None:
                return weight
        lm_head = getattr(candidate, "lm_head", None)
        weight = _extract_2d_weight(lm_head)
        if weight is not None:
            return weight
    return None


def _resolve_device(device: str) -> str:
    cleaned = device.strip()
    if not cleaned:
        msg = "device must be a non-empty PyTorch device string or 'auto'."
        raise ValueError(msg)
    if cleaned != "auto":
        return cleaned
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _validate_hf_policy(spec: HFModelSpec) -> dict[str, bool]:
    policy = spec.policy
    if not policy.use_safetensors and not policy.allow_unsafe_pickle:
        msg = (
            "Refusing use_safetensors=False without allow_unsafe_pickle=True for Hugging Face "
            "model loading (CWE-502 pickle protection)."
        )
        raise UnsafeCheckpointError(msg)

    local_path = Path(spec.repo_or_path)
    if local_path.is_file():
        validate_checkpoint_path(local_path, policy)

    if spec.lora_adapter is not None:
        adapter_path = Path(spec.lora_adapter)
        if adapter_path.is_file():
            validate_checkpoint_path(adapter_path, policy)
        elif (
            adapter_path.is_dir()
            and policy.use_safetensors
            and not policy.allow_unsafe_pickle
            and (adapter_path / "adapter_model.bin").is_file()
            and not (adapter_path / "adapter_model.safetensors").is_file()
        ):
            msg = (
                f"Blocked legacy pickle LoRA adapter in {adapter_path} under default "
                "SafeLoadPolicy (CWE-502). Provide adapter_model.safetensors or pass "
                "--allow-unsafe-pickle."
            )
            raise UnsafeCheckpointError(msg)

    return hf_load_kwargs(policy)


def _import_optional(module_name: str, purpose: str) -> object:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        msg = (
            f"{purpose} requires optional dependency {module_name!r}. Install with: {_INSTALL_HINT}"
        )
        raise ImportError(msg) from exc


def _require_attr(obj: object, attr: str) -> object:
    value: object = getattr(obj, attr, None)
    if value is None:
        msg = f"Expected attribute {attr!r} on {type(obj).__name__}."
        raise AttributeError(msg)
    return value


def _resolve_hf_model_class(
    transformers_mod: object,
    spec: HFModelSpec,
    task: TaskMode,
) -> object:
    if task == "causal-lm":
        return _require_attr(transformers_mod, "AutoModelForCausalLM")
    if task == "vision":
        return _require_attr(transformers_mod, "AutoModel")

    auto_config = _require_attr(transformers_mod, "AutoConfig")
    from_pretrained_cfg = cast(
        "Callable[..., object]",
        _require_attr(auto_config, "from_pretrained"),
    )
    cfg = from_pretrained_cfg(
        spec.repo_or_path,
        revision=spec.revision,
        trust_remote_code=spec.policy.trust_remote_code,
    )
    architectures = getattr(cfg, "architectures", None) or ()
    is_causal = any(
        isinstance(arch, str) and (arch.endswith(("ForCausalLM", "LMHeadModel")))
        for arch in architectures
    )
    if not is_causal and getattr(cfg, "vocab_size", None) is not None:
        is_causal = getattr(cfg, "image_size", None) is None
    attr_name = "AutoModelForCausalLM" if is_causal else "AutoModel"
    return _require_attr(transformers_mod, attr_name)


def load_hf_model(
    spec: HFModelSpec,
    *,
    task: TaskMode = "auto",
    device: str = "auto",
) -> nn.Module:
    """Load a Hugging Face model with optional PEFT LoRA adapter and bitsandbytes NF4 quantization.

    Strictly enforces :func:`manifolddiff.io.safe_loader.hf_load_kwargs` (CWE-502 protection)
    and lazily imports ``transformers``, ``peft``, and ``bitsandbytes`` so the core package
    remains 100% CPU/macOS portable.
    """
    load_kwargs = _validate_hf_policy(spec)
    resolved_device = _resolve_device(device)
    torch_dtype = _DTYPE_MAP[spec.dtype]

    transformers_mod = _import_optional("transformers", "Loading Hugging Face models")

    from_pretrained_kwargs: dict[str, object] = {
        "revision": spec.revision,
        "torch_dtype": torch_dtype,
        "use_safetensors": load_kwargs["use_safetensors"],
        "trust_remote_code": load_kwargs["trust_remote_code"],
    }

    if spec.quantize_nf4:
        _import_optional("bitsandbytes", "NF4 quantization")
        bnb_cls = cast(
            "Callable[..., object]",
            _require_attr(transformers_mod, "BitsAndBytesConfig"),
        )
        from_pretrained_kwargs["quantization_config"] = bnb_cls(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        if resolved_device == "cuda":
            from_pretrained_kwargs["device_map"] = "auto"

    model_cls = _resolve_hf_model_class(transformers_mod, spec, task)
    from_pretrained = cast("Callable[..., nn.Module]", _require_attr(model_cls, "from_pretrained"))
    model = from_pretrained(spec.repo_or_path, **from_pretrained_kwargs)

    if not spec.quantize_nf4:
        model = model.to(resolved_device)

    if spec.lora_adapter is not None:
        peft_mod = _import_optional("peft", "Loading PEFT LoRA adapters")
        peft_cls = _require_attr(peft_mod, "PeftModel")
        peft_loader = cast("Callable[..., nn.Module]", _require_attr(peft_cls, "from_pretrained"))
        model = peft_loader(
            model,
            spec.lora_adapter,
            is_trainable=False,
            use_safetensors=load_kwargs["use_safetensors"],
            trust_remote_code=load_kwargs["trust_remote_code"],
        )

    model.eval()
    return model


class _TapModule(nn.Module):
    """Identity tap module registered under a canonical layer name for hook capture."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _NamespaceModule(nn.Module):
    """Lightweight container used to mirror dotted canonical layer names without mutating models."""


def _extract_tensor_output(output: object, layer_name: str) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple):
        items = cast("tuple[object, ...]", output)
        if items and isinstance(items[0], torch.Tensor):
            return items[0]
        msg = f"Layer {layer_name!r} produced tuple without a leading Tensor output."
        raise TypeError(msg)
    last_hidden: object = getattr(output, "last_hidden_state", None)
    if isinstance(last_hidden, torch.Tensor):
        return last_hidden
    msg = (
        f"Layer {layer_name!r} produced unsupported output type {type(output).__name__}; "
        "expected Tensor, tuple[Tensor, ...], or ModelOutput with last_hidden_state."
    )
    raise TypeError(msg)


def _forward_signature_flags(model: nn.Module) -> tuple[bool, bool, bool]:
    target: nn.Module = model
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        try:
            base_candidate = get_base()
        except Exception:  # noqa: BLE001
            base_candidate = None
        if isinstance(base_candidate, nn.Module):
            target = base_candidate
    try:
        params = inspect.signature(target.forward).parameters
    except (TypeError, ValueError):
        return False, False, False
    return (
        "inputs_embeds" in params,
        "pixel_values" in params,
        "use_cache" in params,
    )


def _resolve_layer_target(named_inner: dict[str, nn.Module], layer_name: str) -> str:
    """Resolve an explicit or auto-discovered layer path, handling PEFT ``base_model`` wrappers."""
    if layer_name in named_inner:
        return layer_name
    for prefix in ("base_model.model.", "base_model."):
        prefixed = f"{prefix}{layer_name}"
        if prefixed in named_inner:
            return prefixed
        if layer_name.startswith(prefix):
            stripped = layer_name.removeprefix(prefix)
            if stripped in named_inner:
                return stripped
    msg = f"Target layer {layer_name!r} not found in model."
    raise KeyError(msg)


class _HFContinuousAdapter(nn.Module):
    """Non-mutating continuous-input adapter bridging HF models into ``diff_modules``.

    For causal LMs, block layers (e.g. ``model.layers.*``) expose raw residual-stream hidden
    states prior to any final RMSNorm/LayerNorm; pass ``model.norm`` in ``layer_names`` to
    evaluate post-norm representations directly.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        layer_map: Sequence[tuple[str, str]],
        modality: Modality,
        reduce_last_token: bool,
        prefix_embeds: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        # Store wrapped model in a plain list so PyTorch does not duplicate its submodules
        # under our canonical tap namespace.
        self._wrapped_models: list[nn.Module] = [model]
        self._modality: Modality = modality
        self._reduce_last_token = reduce_last_token
        self._prefix_embeds = prefix_embeds
        self._accepts_inputs_embeds, self._accepts_pixel_values, self._accepts_use_cache = (
            _forward_signature_flags(model)
        )
        first_float_param = next(
            (p for p in model.parameters() if p.is_floating_point()),
            None,
        )
        self._target_device: torch.device | None = (
            first_float_param.device if first_float_param is not None else None
        )
        self._target_dtype: torch.dtype | None = (
            first_float_param.dtype if first_float_param is not None else None
        )

        named_inner = dict(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
        self._targets: list[tuple[str, nn.Module, _TapModule]] = []
        for canonical_name, target_name in layer_map:
            resolved_target = _resolve_layer_target(named_inner, target_name)
            tap = _TapModule()
            self._register_tap(canonical_name, tap)
            self._targets.append((resolved_target, named_inner[resolved_target], tap))

    def _register_tap(self, canonical_name: str, tap: _TapModule) -> None:
        parts = canonical_name.split(".")
        parent: nn.Module = self
        for part in parts[:-1]:
            existing = parent._modules.get(part)  # noqa: SLF001
            if existing is None:
                ns = _NamespaceModule()
                parent.add_module(part, ns)
                parent = ns
            else:
                parent = existing
        parent.add_module(parts[-1], tap)

    def train(self, mode: bool = True) -> Self:  # noqa: FBT001, FBT002
        """Propagate train/eval mode to both tap modules and the wrapped HF model."""
        super().train(mode)
        self._wrapped_models[0].train(mode)
        return self

    def _run_underlying(self, x: torch.Tensor) -> object:
        model = self._wrapped_models[0]
        if x.is_floating_point() and (
            (self._target_dtype is not None and x.dtype != self._target_dtype)
            or (self._target_device is not None and x.device != self._target_device)
        ):
            x = x.to(
                device=self._target_device or x.device,
                dtype=self._target_dtype or x.dtype,
            )
        if self._modality == "causal-lm":
            last_tok = x.unsqueeze(1) if x.ndim == 2 else x  # noqa: PLR2004
            if self._prefix_embeds is not None and x.ndim == 2:  # noqa: PLR2004
                prefix = self._prefix_embeds.to(device=x.device, dtype=x.dtype).expand(
                    int(x.shape[0]), -1, -1
                )
                embeds = torch.cat((prefix, last_tok), dim=1)
            else:
                embeds = last_tok
            if self._accepts_inputs_embeds:
                kwargs: dict[str, object] = {"inputs_embeds": embeds}
                if self._accepts_use_cache:
                    kwargs["use_cache"] = False
                return model(**kwargs)
            return model(embeds)

        if self._accepts_pixel_values:
            return model(pixel_values=x)
        return model(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a continuous forward pass while routing hooked layer outputs through tap modules."""
        handles: list[RemovableHandle] = []
        last_captured: list[torch.Tensor] = []

        def _make_tap_hook(
            target_name: str,
            tap_mod: _TapModule,
        ) -> Callable[[nn.Module, tuple[object, ...], object], None]:
            def _hook(_mod: nn.Module, _inp: tuple[object, ...], output: object) -> None:
                tensor = _extract_tensor_output(output, target_name)
                if self._reduce_last_token and tensor.ndim == 3:  # noqa: PLR2004
                    tensor = tensor[:, -1, :]
                tapped = tap_mod(tensor)
                last_captured.append(tapped)

            return _hook

        try:
            for target_name, target_mod, tap_mod in self._targets:
                handles.append(
                    target_mod.register_forward_hook(_make_tap_hook(target_name, tap_mod))
                )
            raw_out = self._run_underlying(x)
        finally:
            for handle in handles:
                handle.remove()

        if last_captured:
            return last_captured[-1]
        return _extract_tensor_output(raw_out, "root")


def _has_quantized_modules(model: nn.Module) -> bool:
    if bool(getattr(model, "is_loaded_in_4bit", False)) or bool(
        getattr(model, "is_loaded_in_8bit", False)
    ):
        return True
    for mod in model.modules():
        cls_name = type(mod).__name__.lower()
        if "4bit" in cls_name or "8bit" in cls_name:
            return True
    return False


def _infer_model_device_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    for param in model.parameters():
        if param.is_floating_point():
            return param.device, param.dtype
    for buf in model.buffers():
        if buf.is_floating_point():
            return buf.device, buf.dtype
    return torch.device("cpu"), torch.float32


def _infer_hidden_dim(model: nn.Module, lm_head: torch.Tensor | None) -> int | None:
    if lm_head is not None:
        return int(lm_head.shape[1])
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            emb = getter()
        except NotImplementedError:
            emb = None
        if emb is not None:
            weight = _extract_2d_weight(emb)
            if weight is not None:
                return int(weight.shape[1])
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "n_embd", "d_model"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            return int(mod.in_features)
    return None


def _infer_image_shape(model_a: nn.Module, model_b: nn.Module) -> tuple[int, int, int]:
    channels = _DEFAULT_NUM_CHANNELS
    height = _DEFAULT_IMAGE_SIZE
    width = _DEFAULT_IMAGE_SIZE
    for model in (model_a, model_b):
        cfg = getattr(model, "config", None)
        if cfg is None:
            continue
        cfg_ch = getattr(cfg, "num_channels", None)
        if isinstance(cfg_ch, int) and cfg_ch > 0:
            channels = cfg_ch
        img_size = getattr(cfg, "image_size", None)
        if isinstance(img_size, int) and img_size > 0:
            height = img_size
            width = img_size
            break
        if isinstance(img_size, (tuple, list)):
            dims = cast("Sequence[object]", img_size)
            if len(dims) == 2 and isinstance(dims[0], int) and isinstance(dims[1], int):  # noqa: PLR2004
                height, width = dims[0], dims[1]
                break
    return channels, height, width


def _is_causal_lm_model(model: nn.Module, lm_head: torch.Tensor | None) -> bool:
    if lm_head is not None:
        return True
    if callable(getattr(model, "get_input_embeddings", None)):
        return True
    cfg = getattr(model, "config", None)
    return getattr(cfg, "vocab_size", None) is not None and getattr(cfg, "image_size", None) is None


def _strip_peft_prefix(name: str) -> str:
    for prefix in ("base_model.model.", "base_model."):
        if name.startswith(prefix):
            return name.removeprefix(prefix)
    return name


def _align_layers(
    model_a: nn.Module,
    model_b: nn.Module,
    layer_names: Sequence[str] | None,
    max_layers: int,
) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    if layer_names is not None:
        if not layer_names:
            msg = "layer_names, when provided, must contain at least one layer name."
            raise ValueError(msg)
        canonical = list(layer_names)
        pairs = [(name, name) for name in canonical]
        return canonical, pairs, pairs

    layers_a = discover_layers(model_a, max_layers=max_layers)
    layers_b = discover_layers(model_b, max_layers=max_layers)
    if layers_a == layers_b:
        pairs = [(name, name) for name in layers_a]
        return layers_a, pairs, pairs

    stripped_a = [_strip_peft_prefix(name) for name in layers_a]
    stripped_b = [_strip_peft_prefix(name) for name in layers_b]
    if stripped_a == stripped_b:
        map_a = list(zip(stripped_a, layers_a, strict=True))
        map_b = list(zip(stripped_a, layers_b, strict=True))
        return stripped_a, map_a, map_b

    n_aligned = min(len(layers_a), len(layers_b))
    sub_a = _even_subsample(layers_a, n_aligned)
    sub_b = _even_subsample(layers_b, n_aligned)
    canonical = [
        f"stage_{idx} ({a.replace('.', '/')} vs {b.replace('.', '/')})"
        for idx, (a, b) in enumerate(zip(sub_a, sub_b, strict=True))
    ]
    map_a = list(zip(canonical, sub_a, strict=True))
    map_b = list(zip(canonical, sub_b, strict=True))
    return canonical, map_a, map_b


def _invoke_model_loader(
    loader: Callable[..., nn.Module],
    spec: HFModelSpec,
    *,
    task: TaskMode,
) -> nn.Module:
    if loader is load_hf_model:
        return load_hf_model(spec, task=task)
    try:
        params = inspect.signature(loader).parameters
    except (TypeError, ValueError):
        return loader(spec)
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw or "task" in params:
        return loader(spec, task=task)
    return loader(spec)


def _format_model_id(spec: HFModelSpec) -> str:
    label = spec.repo_or_path
    if spec.lora_adapter:
        label = f"{label}+lora:{spec.lora_adapter}"
    if spec.quantize_nf4:
        label = f"{label}[nf4]"
    return label


def _default_study_id(spec_a: HFModelSpec, spec_b: HFModelSpec) -> str:
    part_a = _SLUG_SAFE_RE.sub("-", spec_a.repo_or_path.strip("/")).strip("-")
    part_b = _SLUG_SAFE_RE.sub("-", spec_b.repo_or_path.strip("/")).strip("-")
    raw = f"hf-{part_a}-vs-{part_b}"
    return raw[:120]


def _resolve_engine_mode(
    engine: AdapterEngineMode,
    lm_head_a: torch.Tensor | None,
    lm_head_b: torch.Tensor | None,
) -> EngineMode:
    if engine == "auto":
        return "statistical" if (lm_head_a is not None and lm_head_b is not None) else "continuous"
    if engine == "statistical":
        if lm_head_a is None or lm_head_b is None:
            msg = (
                "engine='statistical' requires both models to expose an lm_head unembedding weight."
            )
            raise ValueError(msg)
        return "statistical"
    if engine == "continuous":
        return "continuous"
    msg = f"Unsupported engine {engine!r}; choose 'auto', 'continuous', or 'statistical'."
    raise ValueError(msg)


def _build_calibration_inputs(  # noqa: PLR0913
    model_a: nn.Module,
    model_b: nn.Module,
    *,
    modality: Modality,
    lm_head_a: torch.Tensor | None,
    lm_head_b: torch.Tensor | None,
    samples: int,
    seq_len: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if modality == "causal-lm":
        d_in_a = _infer_hidden_dim(model_a, lm_head_a)
        d_in_b = _infer_hidden_dim(model_b, lm_head_b)
        if d_in_a is None:
            msg = "Unable to infer embedding hidden dimension for model_a."
            raise ValueError(msg)
        if d_in_b is not None and d_in_a != d_in_b:
            msg = f"Embedding dimension mismatch between model_a ({d_in_a}) and model_b ({d_in_b})."
            raise ValueError(msg)
        scale = 1.0 / math.sqrt(float(d_in_a))
        inputs = (torch.randn((samples, d_in_a), generator=gen, dtype=torch.float32) * scale).to(
            device=device,
            dtype=dtype,
        )
        prefix: torch.Tensor | None = None
        if seq_len > 1:
            prefix = (
                torch.randn((1, seq_len - 1, d_in_a), generator=gen, dtype=torch.float32) * scale
            ).to(device=device, dtype=dtype)
        return inputs, prefix

    channels, height, width = _infer_image_shape(model_a, model_b)
    images = torch.randn(
        (samples, channels, height, width),
        generator=gen,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    return images, None


def diff_hf_models(  # noqa: PLR0913
    spec_a: HFModelSpec,
    spec_b: HFModelSpec,
    *,
    engine: AdapterEngineMode = "auto",
    layer_names: Sequence[str] | None = None,
    max_layers: int = 8,
    probes: int = 16,
    samples: int = 16,
    seq_len: int = 64,
    seed: int = 42,
    damping_eps: float = 1e-5,
    baselines: BaselineMode = "all",
    study_id: str | None = None,
    title: str | None = None,
    description: str = "",
    model_loader: Callable[..., nn.Module] | None = None,
) -> DiffReport:
    """Load two Hugging Face models and compute a Schema v1.0 intrinsic geometry DiffReport."""
    if samples < 2:  # noqa: PLR2004
        msg = f"samples must be >= 2, got {samples}."
        raise ValueError(msg)
    if probes < 1:
        msg = f"probes must be >= 1, got {probes}."
        raise ValueError(msg)
    if seq_len < 1:
        msg = f"seq_len must be >= 1, got {seq_len}."
        raise ValueError(msg)
    if damping_eps <= 0.0:
        msg = f"damping_eps must be > 0, got {damping_eps}."
        raise ValueError(msg)

    loader = load_hf_model if model_loader is None else model_loader
    if model_loader is not None:
        _validate_hf_policy(spec_a)
        _validate_hf_policy(spec_b)

    task_hint: TaskMode = "causal-lm" if engine == "statistical" else "auto"
    model_a = _invoke_model_loader(loader, spec_a, task=task_hint).eval()
    model_b = _invoke_model_loader(loader, spec_b, task=task_hint).eval()

    lm_head_a = extract_lm_head_weight(model_a)
    lm_head_b = extract_lm_head_weight(model_b)
    lm_head_bias_a = extract_lm_head_bias(model_a)
    lm_head_bias_b = extract_lm_head_bias(model_b)
    resolved_engine = _resolve_engine_mode(engine, lm_head_a, lm_head_b)

    is_vision_pair = _forward_signature_flags(model_a)[1] or _forward_signature_flags(model_b)[1]
    modality: Modality = (
        "vision"
        if (resolved_engine == "continuous" and is_vision_pair)
        else (
            "causal-lm"
            if resolved_engine == "statistical" or _is_causal_lm_model(model_a, lm_head_a)
            else "vision"
        )
    )
    device, dtype = _infer_model_device_dtype(model_a)
    inputs, prefix_embeds = _build_calibration_inputs(
        model_a,
        model_b,
        modality=modality,
        lm_head_a=lm_head_a,
        lm_head_b=lm_head_b,
        samples=samples,
        seq_len=seq_len,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    canonical_layers, map_a, map_b = _align_layers(model_a, model_b, layer_names, max_layers)
    reduce_last = resolved_engine == "statistical"
    adapter_a = _HFContinuousAdapter(
        model_a,
        layer_map=map_a,
        modality=modality,
        reduce_last_token=reduce_last,
        prefix_embeds=prefix_embeds,
    )
    adapter_b = _HFContinuousAdapter(
        model_b,
        layer_map=map_b,
        modality=modality,
        reduce_last_token=reduce_last,
        prefix_embeds=prefix_embeds,
    )

    is_quant_a = spec_a.quantize_nf4 or _has_quantized_modules(model_a)
    is_quant_b = spec_b.quantize_nf4 or _has_quantized_modules(model_b)

    chunk_size = 4096
    if resolved_engine == "statistical" and lm_head_a is not None:
        chunk_size = min(4096, int(lm_head_a.shape[0]))
        lm_head_a = lm_head_a.to(device=device, dtype=dtype)
        if lm_head_b is not None:
            lm_head_b = lm_head_b.to(device=device, dtype=dtype)
        if lm_head_bias_a is not None:
            lm_head_bias_a = lm_head_bias_a.to(device=device, dtype=dtype)
        if lm_head_bias_b is not None:
            lm_head_bias_b = lm_head_bias_b.to(device=device, dtype=dtype)

    cfg = DiffConfig(
        engine=resolved_engine,
        probes=probes,
        seed=seed,
        damping_eps=damping_eps,
        baselines=baselines,
        seq_len=seq_len,
        chunk_size=chunk_size,
        study_id=study_id or _default_study_id(spec_a, spec_b),
        title=title or f"{_format_model_id(spec_a)} vs. {_format_model_id(spec_b)}",
        description=description,
        model_a_id=_format_model_id(spec_a),
        model_a_revision=spec_a.revision,
        model_b_id=_format_model_id(spec_b),
        model_b_revision=spec_b.revision,
    )

    return diff_modules(
        adapter_a,
        adapter_b,
        inputs,
        layer_names=canonical_layers,
        config=cfg,
        lm_head_a=lm_head_a if resolved_engine == "statistical" else None,
        lm_head_b=lm_head_b if resolved_engine == "statistical" else None,
        lm_head_bias_a=lm_head_bias_a if resolved_engine == "statistical" else None,
        lm_head_bias_b=lm_head_bias_b if resolved_engine == "statistical" else None,
        is_quantized_a=is_quant_a,
        is_quantized_b=is_quant_b,
    )
