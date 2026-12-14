"""Command-line interface for ManifoldDiff."""

from __future__ import annotations

import platform
import sys
from importlib import metadata

import torch
import typer
from rich.console import Console
from rich.table import Table

from manifolddiff import __version__

app = typer.Typer(
    name="manifolddiff",
    help=(
        "Python / PyTorch / Triton intrinsic geometry git diff for neural checkpoints, "
        "LoRA adapters, and quantized models (NeurIPS 2026 MSA)."
    ),
    no_args_is_help=True,
)
_console = Console()


def _triton_version() -> str:
    try:
        return metadata.version("triton")
    except metadata.PackageNotFoundError:
        return "not installed (CPU/MPS ReferencePyTorchBackend active)"


@app.command("verify-env")
def verify_env() -> None:
    """Inspect Python, PyTorch, CUDA/MPS, and Triton runtime capabilities."""
    table = Table(title=f"ManifoldDiff v{__version__} Environment")
    table.add_column("Component", style="cyan", no_wrap=True)
    table.add_column("Status", style="green")

    table.add_row(
        "Python", f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    table.add_row("Platform", f"{platform.system()} ({platform.machine()})")
    table.add_row("PyTorch", torch.__version__)
    table.add_row("CUDA Available", str(torch.cuda.is_available()))
    table.add_row("MPS Available", str(torch.backends.mps.is_available()))
    table.add_row("Triton", _triton_version())
    _console.print(table)


@app.command("version")
def version() -> None:
    """Print ManifoldDiff version."""
    _console.print(f"manifolddiff {__version__}")
