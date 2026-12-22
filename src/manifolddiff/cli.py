"""Command-line interface for ManifoldDiff."""

from __future__ import annotations

import json
import platform
import sys
from enum import StrEnum
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from manifolddiff import __version__
from manifolddiff.api import BaselineMode, DemoStudyName, run_demo_study
from manifolddiff.hf_adapter import AdapterEngineMode, HFModelSpec, diff_hf_models
from manifolddiff.io.atlas_builder import (
    MAX_STATIC_ASSET_BYTES,
    AssetSizeLimitError,
    build_atlas_bundle,
)
from manifolddiff.io.html_report import write_html_report
from manifolddiff.io.parquet_io import (
    read_report_json,
    read_report_parquet,
    write_report_parquet,
)
from manifolddiff.io.safe_loader import SafeLoadPolicy, UnsafeCheckpointError
from manifolddiff.logging import LogFormat, configure_logging

if TYPE_CHECKING:
    from manifolddiff.io.schema import DiffReport

app = typer.Typer(
    name="manifolddiff",
    help=(
        "Python / PyTorch / Triton intrinsic geometry git diff for neural checkpoints, "
        "LoRA adapters, and quantized models (NeurIPS 2026 MSA)."
    ),
    no_args_is_help=True,
)
atlas_app = typer.Typer(
    name="atlas",
    help="Build static-web Model Geometry Atlas bundles.",
    no_args_is_help=True,
)
app.add_typer(atlas_app, name="atlas")

_console = Console()
_err_console = Console(stderr=True)


class ExportFormat(StrEnum):
    """Supported report export formats."""

    JSON = "json"
    HTML = "html"


class EngineChoice(StrEnum):
    """Supported geometry diff engine selections."""

    AUTO = "auto"
    CONTINUOUS = "continuous"
    STATISTICAL = "statistical"


class QuantizeChoice(StrEnum):
    """Supported quantization modes for model_b."""

    NONE = "none"
    NF4 = "nf4"


class BaselineChoice(StrEnum):
    """Supported baseline similarity computation modes."""

    ALL = "all"
    CKA = "cka"
    NONE = "none"


class LogFormatChoice(StrEnum):
    """Supported structured log formats written to stderr."""

    TEXT = "text"
    JSON = "json"


@app.callback()
def main(
    ctx: typer.Context,
    *,
    log_format: Annotated[
        LogFormatChoice,
        typer.Option(
            "--log-format",
            case_sensitive=False,
            help="Structured log format written to stderr: text or json.",
        ),
    ] = LogFormatChoice.TEXT,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Enable verbose debug logging to stderr.",
        ),
    ] = False,
) -> None:
    """Configure global observability options before dispatching subcommands."""
    selected_format: LogFormat = "json" if log_format is LogFormatChoice.JSON else "text"
    logger = configure_logging(selected_format, verbose=verbose)
    logger.debug(
        "CLI command invoked",
        extra={"event": "cli.invoke", "subcommand": ctx.invoked_subcommand},
    )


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


def _parse_layer_list(raw_layers: str | None) -> list[str] | None:
    if raw_layers is None:
        return None
    parsed = [item.strip() for item in raw_layers.split(",") if item.strip()]
    if not parsed:
        msg = "--layers must contain at least one non-empty comma-separated module name."
        raise ValueError(msg)
    return parsed


@app.command("diff")
def diff_command(  # noqa: PLR0913
    model_a: Annotated[
        str | None,
        typer.Argument(
            help="Optional Hugging Face repo ID or local path for Model A.",
        ),
    ] = None,
    model_b: Annotated[
        str | None,
        typer.Argument(
            help="Optional Hugging Face repo ID or local path for Model B.",
        ),
    ] = None,
    *,
    demo_study: Annotated[
        str,
        typer.Option(
            "--demo-study",
            help="Built-in arXiv:2603.28764 study to run: rich-vs-lazy or rnn-vs-ssm.",
        ),
    ] = "rich-vs-lazy",
    engine: Annotated[
        EngineChoice,
        typer.Option(
            "--engine",
            case_sensitive=False,
            help="Geometry engine: auto, continuous, or statistical.",
        ),
    ] = EngineChoice.AUTO,
    layers: Annotated[
        str | None,
        typer.Option(
            "--layers",
            help="Optional comma-separated list of named layers to compare.",
        ),
    ] = None,
    lora_b: Annotated[
        str | None,
        typer.Option(
            "--lora-b",
            help="Optional PEFT LoRA adapter repo ID or local path applied to model_b.",
        ),
    ] = None,
    quantize_b: Annotated[
        QuantizeChoice,
        typer.Option(
            "--quantize-b",
            case_sensitive=False,
            help="Optional quantization mode for model_b: none or nf4.",
        ),
    ] = QuantizeChoice.NONE,
    allow_unsafe_pickle: Annotated[
        bool,
        typer.Option(
            "--allow-unsafe-pickle",
            help="Allow legacy pickle (.bin/.pt) checkpoint deserialization (CWE-502 opt-in).",
        ),
    ] = False,
    trust_remote_code: Annotated[
        bool,
        typer.Option(
            "--trust-remote-code",
            help="Allow executing remote Hugging Face repository Python code (opt-in).",
        ),
    ] = False,
    probes: Annotated[
        int | None,
        typer.Option(
            "--probes",
            min=2,
            max=128,
            help=(
                "Number of orthonormal tangent probes k (defaults to 8 for checkpoints, "
                "or study default for --demo-study)."
            ),
        ),
    ] = None,
    samples: Annotated[
        int,
        typer.Option("--samples", min=2, help="Number of calibration samples N."),
    ] = 16,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic RNG seed."),
    ] = 42,
    damping: Annotated[
        float,
        typer.Option("--damping", min=0.0, help="Scale-preserving Tikhonov damping epsilon."),
    ] = 1e-5,
    baselines: Annotated[
        BaselineChoice,
        typer.Option(
            "--baselines",
            case_sensitive=False,
            help="Baseline similarity metrics to compute: all, cka, or none.",
        ),
    ] = BaselineChoice.ALL,
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for Parquet, JSON, and optional HTML."),
    ] = Path("reports/diff"),
    html: Annotated[
        bool,
        typer.Option("--html", help="Also emit a zero-CDN self-contained report.html."),
    ] = False,
    fail_on_msa_distance: Annotated[
        float | None,
        typer.Option(
            "--fail-on-msa-distance",
            min=0.0,
            max=1.0,
            help="Exit with code 2 if max layer msa_distance exceeds this threshold.",
        ),
    ] = None,
) -> None:
    """Run an intrinsic geometry diff and write Schema v1.0 Parquet/JSON artifacts."""
    if (model_a is None) != (model_b is None):
        _err_console.print(
            "Both MODEL_A and MODEL_B must be provided together, or omit both to run --demo-study."
        )
        raise typer.Exit(code=1)

    baseline_mode: BaselineMode = (
        "none"
        if baselines is BaselineChoice.NONE
        else "cka"
        if baselines is BaselineChoice.CKA
        else "all"
    )

    if model_a is not None and model_b is not None:
        try:
            parsed_layers = _parse_layer_list(layers)
            policy = SafeLoadPolicy(
                use_safetensors=not allow_unsafe_pickle,
                weights_only=not allow_unsafe_pickle,
                trust_remote_code=trust_remote_code,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
            spec_a = HFModelSpec(repo_or_path=model_a, policy=policy)
            spec_b = HFModelSpec(
                repo_or_path=model_b,
                lora_adapter=lora_b,
                quantize_nf4=quantize_b is QuantizeChoice.NF4,
                policy=policy,
            )
            engine_mode: AdapterEngineMode = (
                "continuous"
                if engine is EngineChoice.CONTINUOUS
                else "statistical"
                if engine is EngineChoice.STATISTICAL
                else "auto"
            )
            resolved_probes = 8 if probes is None else probes
            if baseline_mode == "all":
                report = diff_hf_models(
                    spec_a,
                    spec_b,
                    engine=engine_mode,
                    layer_names=parsed_layers,
                    probes=resolved_probes,
                    samples=samples,
                    seed=seed,
                    damping_eps=damping,
                )
            else:
                report = diff_hf_models(
                    spec_a,
                    spec_b,
                    engine=engine_mode,
                    layer_names=parsed_layers,
                    probes=resolved_probes,
                    samples=samples,
                    seed=seed,
                    damping_eps=damping,
                    baselines=baseline_mode,
                )
        except (ImportError, UnsafeCheckpointError, ValueError, KeyError) as exc:
            _err_console.print(f"ManifoldDiff failed: {exc}")
            raise typer.Exit(code=1) from exc
    else:
        if demo_study not in ("rich-vs-lazy", "rnn-vs-ssm"):
            _err_console.print(
                f"Unsupported --demo-study '{demo_study}'. Choose 'rich-vs-lazy' or 'rnn-vs-ssm'."
            )
            raise typer.Exit(code=1)

        study_name: DemoStudyName = "rich-vs-lazy" if demo_study == "rich-vs-lazy" else "rnn-vs-ssm"
        try:
            report = run_demo_study(
                study_name,
                probes=probes,
                samples=samples,
                seed=seed,
                damping_eps=damping,
                baselines=baseline_mode,
            )
        except ValueError as exc:
            _err_console.print(f"ManifoldDiff failed: {exc}")
            raise typer.Exit(code=1) from exc

    layers_path, _, summary_path = write_report_parquet(report, out)
    if html:
        write_html_report(report, out / "report.html")

    _console.print(
        f"Wrote {report.study_id} ({len(report.layers)} layers, "
        f"max d_SR={report.max_msa_distance():.4f}) -> {layers_path} & {summary_path}"
    )

    if fail_on_msa_distance is not None:
        max_msa = report.max_msa_distance()
        if max_msa > fail_on_msa_distance:
            _err_console.print(
                f"CI gate failed: max msa_distance {max_msa:.4f} > "
                f"threshold {fail_on_msa_distance:.4f}."
            )
            raise typer.Exit(code=2)


def _load_report_file(report_path: Path) -> DiffReport:
    if report_path.suffix.lower() == ".json":
        return read_report_json(report_path)
    return read_report_parquet(report_path)


@app.command("inspect")
def inspect_report(
    report_file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to a Schema v1.0 layers.parquet or summary.json/report.json file.",
        ),
    ],
    *,
    top: Annotated[
        int | None,
        typer.Option(
            "--top",
            min=1,
            help="Show only the top-N most distorted layers (sorted by descending msa_distance).",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output for CI scripting."),
    ] = False,
    fail_on_msa_distance: Annotated[
        float | None,
        typer.Option(
            "--fail-on-msa-distance",
            min=0.0,
            max=1.0,
            help="Exit with code 2 if max layer msa_distance exceeds this threshold.",
        ),
    ] = None,
) -> None:
    """Inspect layerwise MSA, CKA, Divergence Gap, and Hilbert distance from a report."""
    try:
        report = _load_report_file(report_file)
    except (ValueError, TypeError, OSError) as exc:
        _err_console.print(f"Failed to read report {report_file}: {exc}")
        raise typer.Exit(code=1) from exc
    selected_layers = (
        report.top_distorted_layers(count=top)
        if top is not None
        else sorted(report.layers, key=lambda rec: rec.layer_idx)
    )

    if json_output:
        payload = {
            "study_id": report.study_id,
            "title": report.title,
            "max_msa_distance": report.max_msa_distance(),
            "mean_msa_distance": report.mean_msa_distance(),
            "max_divergence_gap": report.max_divergence_gap(),
            "layers": [rec.model_dump(mode="json") for rec in selected_layers],
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        table = Table(title=f"ManifoldDiff Inspect — {report.study_id}")
        table.add_column("Idx", justify="right")
        table.add_column("Layer", style="cyan")
        table.add_column("MSA Dist", justify="right")
        table.add_column("MSA Sim", justify="right")
        table.add_column("CKA Lin", justify="right")
        table.add_column("Div Gap", justify="right")
        table.add_column("Hilbert", justify="right")
        for rec in selected_layers:
            table.add_row(
                str(rec.layer_idx),
                rec.layer_name,
                f"{rec.msa_distance:.4f}",
                f"{rec.msa_similarity:.4f}",
                f"{rec.cka_linear:.4f}",
                f"{rec.divergence_gap:+.4f}",
                f"{rec.hilbert_distance:.4f}",
            )
        _console.print(table)

    if fail_on_msa_distance is not None:
        max_msa = report.max_msa_distance()
        if max_msa > fail_on_msa_distance:
            _err_console.print(
                f"CI gate failed: max msa_distance {max_msa:.4f} > "
                f"threshold {fail_on_msa_distance:.4f}."
            )
            raise typer.Exit(code=2)


@app.command("export")
def export_report(
    report_file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to a Schema v1.0 layers.parquet or JSON report.",
        ),
    ],
    export_format: Annotated[
        ExportFormat,
        typer.Option("--format", case_sensitive=False, help="Output format: json or html."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Destination file path."),
    ],
) -> None:
    """Export a saved Parquet or JSON report as standalone JSON or zero-CDN HTML."""
    try:
        report = _load_report_file(report_file)
    except (ValueError, TypeError, OSError) as exc:
        _err_console.print(f"Failed to read report {report_file}: {exc}")
        raise typer.Exit(code=1) from exc
    if export_format is ExportFormat.HTML:
        written = write_html_report(report, out)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        written = out
    _console.print(f"Exported {export_format.value} report to {written}")


@atlas_app.command("build")
def atlas_build(
    report_dirs: Annotated[
        list[Path],
        typer.Argument(
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            help="One or more ManifoldDiff report directories containing layers.parquet.",
        ),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for the static-web Atlas bundle."),
    ],
    max_bytes: Annotated[
        int,
        typer.Option(
            "--max-bytes",
            min=1,
            help="Hard per-file byte limit (default 20 MiB for Cloudflare Static Assets).",
        ),
    ] = MAX_STATIC_ASSET_BYTES,
) -> None:
    """Compile report directories into a static-web Atlas bundle with SHA-256 sums."""
    try:
        manifest = build_atlas_bundle(report_dirs, out, max_bytes=max_bytes)
    except AssetSizeLimitError as exc:
        _err_console.print(f"Atlas build failed: {exc}")
        raise typer.Exit(code=1) from exc

    _console.print(
        f"Built Atlas bundle with {manifest.study_count} studies at {out / 'manifest.json'}"
    )
