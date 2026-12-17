"""ManifoldDiff: Intrinsic geometry git diff for neural checkpoints, LoRAs & quantized models."""

from __future__ import annotations

__all__ = [
    "DiffConfig",
    "HFModelSpec",
    "__version__",
    "diff_hf_models",
    "diff_modules",
    "run_demo_study",
]

__version__ = "0.1.2"

from manifolddiff.api import DiffConfig, diff_modules, run_demo_study
from manifolddiff.hf_adapter import HFModelSpec, diff_hf_models
