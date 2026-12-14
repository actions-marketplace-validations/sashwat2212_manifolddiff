"""Misuse-resistant safe checkpoint loading with CWE-502 pickle protection."""

from __future__ import annotations

import importlib
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

import torch

if TYPE_CHECKING:
    from pathlib import Path

UNSAFE_PICKLE_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle"}
)
SAFETENSORS_SUFFIXES: Final[frozenset[str]] = frozenset({".safetensors"})


class UnsafeCheckpointError(ValueError):
    """Raised when a checkpoint load violates the active SafeLoadPolicy."""


@dataclass(frozen=True, slots=True)
class SafeLoadPolicy:
    """Security policy governing checkpoint and Hugging Face model loading.

    Defaults enforce the secure path (pit of success):
    - ``use_safetensors=True``
    - ``weights_only=True``
    - ``trust_remote_code=False``
    - ``allow_unsafe_pickle=False``
    """

    use_safetensors: bool = True
    weights_only: bool = True
    trust_remote_code: bool = False
    allow_unsafe_pickle: bool = False

    def __post_init__(self) -> None:
        """Reject dangerous configuration cliffs at construction time."""
        if not self.weights_only and not self.allow_unsafe_pickle:
            msg = (
                "Refusing weights_only=False without explicit allow_unsafe_pickle=True "
                "(CWE-502 pickle RCE protection)."
            )
            raise UnsafeCheckpointError(msg)


def _validate_symlink_target(path: Path, policy: SafeLoadPolicy) -> None:
    """Reject symlinks escaping their parent directory or spoofing checkpoint suffixes."""
    resolved = path.resolve(strict=False)
    parent_dir = path.parent.resolve(strict=False)
    if not resolved.is_relative_to(parent_dir):
        msg = f"Blocked symlink checkpoint {path.name!r} escaping parent directory ({parent_dir})."
        raise UnsafeCheckpointError(msg)
    if resolved.suffix.lower() != path.suffix.lower():
        validate_checkpoint_path(resolved, policy)


def validate_checkpoint_path(path: Path, policy: SafeLoadPolicy) -> None:
    """Validate a checkpoint file path against ``policy`` before deserialization."""
    if not policy.weights_only and not policy.allow_unsafe_pickle:
        msg = (
            "Refusing weights_only=False without explicit allow_unsafe_pickle=True "
            "(CWE-502 pickle RCE protection)."
        )
        raise UnsafeCheckpointError(msg)

    if path.is_symlink():
        _validate_symlink_target(path, policy)

    suffix = path.suffix.lower()

    if policy.trust_remote_code:
        warnings.warn(
            "trust_remote_code=True is enabled; remote repository Python code will execute.",
            UserWarning,
            stacklevel=2,
        )

    if suffix in SAFETENSORS_SUFFIXES:
        return

    if suffix in UNSAFE_PICKLE_SUFFIXES:
        if policy.use_safetensors and not policy.allow_unsafe_pickle:
            msg = (
                f"Blocked pickle-based checkpoint {path.name!r} (suffix {suffix!r}) "
                "under default SafeLoadPolicy (CWE-502). Convert weights to .safetensors, "
                "or explicitly pass SafeLoadPolicy(use_safetensors=False, weights_only=True) "
                "or allow_unsafe_pickle=True / --allow-unsafe-pickle if you trust the source."
            )
            raise UnsafeCheckpointError(msg)
        if policy.allow_unsafe_pickle:
            warnings.warn(
                f"Loading pickle-based checkpoint {path.name!r} with allow_unsafe_pickle=True. "
                "Only load checkpoints from fully trusted sources.",
                UserWarning,
                stacklevel=2,
            )
        return

    if policy.use_safetensors and not policy.allow_unsafe_pickle:
        msg = (
            f"Unsupported checkpoint suffix {suffix!r} for {path.name!r} under safe "
            "safetensors-only policy. Use a .safetensors file or explicitly override policy."
        )
        raise UnsafeCheckpointError(msg)


def _load_safetensors_file(path: Path) -> dict[str, torch.Tensor]:
    try:
        st_torch = importlib.import_module("safetensors.torch")
    except ModuleNotFoundError as exc:
        msg = (
            "Loading .safetensors checkpoints requires the 'safetensors' package. "
            "Install it via `uv add safetensors` or `pip install manifolddiff[hf]`."
        )
        raise RuntimeError(msg) from exc

    load_file = st_torch.load_file
    loaded = cast("dict[str, torch.Tensor]", load_file(str(path), device="cpu"))
    return _validate_tensor_state_dict(loaded, path)


def _validate_tensor_state_dict(payload: object, path: Path) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        msg = (
            f"Checkpoint {path.name!r} did not deserialize to a tensor state_dict mapping "
            f"(got {type(payload).__name__})."
        )
        raise UnsafeCheckpointError(msg)
    state_dict: dict[str, torch.Tensor] = {}
    raw_mapping = cast("dict[object, object]", payload)
    for key, val in raw_mapping.items():
        if not isinstance(key, str) or not isinstance(val, torch.Tensor):
            msg = (
                f"Checkpoint {path.name!r} contains non-tensor state_dict entry "
                f"key={key!r} ({type(val).__name__})."
            )
            raise UnsafeCheckpointError(msg)
        state_dict[key] = val
    return state_dict


def safe_load_state_dict(
    path: Path,
    policy: SafeLoadPolicy | None = None,
) -> dict[str, torch.Tensor]:
    """Safely load a tensor ``state_dict`` from ``path`` according to ``policy``."""
    active_policy = policy if policy is not None else SafeLoadPolicy()
    validate_checkpoint_path(path, active_policy)

    if not path.exists():
        msg = f"Checkpoint file not found: {path}"
        raise FileNotFoundError(msg)
    if not path.is_file():
        msg = f"Checkpoint path is not a regular file: {path}"
        raise UnsafeCheckpointError(msg)

    if path.suffix.lower() in SAFETENSORS_SUFFIXES:
        return _load_safetensors_file(path)

    if active_policy.weights_only:
        loaded: object = torch.load(path, map_location="cpu", weights_only=True)
    else:
        if not active_policy.allow_unsafe_pickle:
            msg = (
                "Refusing weights_only=False without explicit allow_unsafe_pickle=True "
                "(CWE-502 pickle RCE protection)."
            )
            raise UnsafeCheckpointError(msg)
        loaded = torch.load(path, map_location="cpu", weights_only=False)

    return _validate_tensor_state_dict(loaded, path)


def hf_load_kwargs(policy: SafeLoadPolicy | None = None) -> dict[str, bool]:
    """Return safe Hugging Face ``from_pretrained`` keyword arguments for ``policy``."""
    active_policy = policy if policy is not None else SafeLoadPolicy()
    if active_policy.trust_remote_code:
        warnings.warn(
            "hf_load_kwargs: trust_remote_code=True allows executing remote Python code.",
            UserWarning,
            stacklevel=2,
        )
    if active_policy.allow_unsafe_pickle:
        warnings.warn(
            "hf_load_kwargs: allow_unsafe_pickle=True relaxes pickle deserialization guards.",
            UserWarning,
            stacklevel=2,
        )
    return {
        "use_safetensors": active_policy.use_safetensors,
        "trust_remote_code": active_policy.trust_remote_code,
    }
