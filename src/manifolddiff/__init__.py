"""ManifoldDiff: Intrinsic geometry git diff for neural checkpoints, LoRAs & quantized models."""

from __future__ import annotations

__all__ = ["DiffConfig", "__version__", "diff_modules", "run_demo_study"]

__version__ = "0.1.0"

from manifolddiff.api import DiffConfig, diff_modules, run_demo_study
