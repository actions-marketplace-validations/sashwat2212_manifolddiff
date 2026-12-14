"""Benchmark Triton vs chunked PyTorch vs naive dense Fisher-Rao pullback."""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch

from manifolddiff.kernels.fisher_rao_triton import (
    fisher_rao_pullback,
    fisher_rao_reference,
    is_triton_available,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_BYTES_PER_MIB: Final[float] = 1024.0 * 1024.0
_PARITY_ATOL: Final[float] = 1e-4
_PARITY_RTOL: Final[float] = 1e-4


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Structured timing, memory, and numerical parity summary for Fisher-Rao kernels."""

    device: str
    triton_active: bool
    batch_size: int
    vocab_size: int
    hidden_dim: int
    probes: int
    chunk_size: int
    warmup_iters: int
    bench_iters: int
    triton_ms: float
    chunked_ms: float
    naive_ms: float
    triton_peak_mb: float
    chunked_peak_mb: float
    naive_peak_mb: float
    chunked_aux_theoretical_mb: float
    naive_aux_theoretical_mb: float
    memory_reduction_ratio: float
    max_abs_diff_triton_vs_ref: float
    max_abs_diff_ref_vs_naive: float
    parity_ok: bool


def fisher_rao_naive_dense(
    hidden: torch.Tensor,
    tangents: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> torch.Tensor:
    """Naive baseline materializing full ``(B, V, k)`` logit tangents in memory."""
    with torch.no_grad():
        h_f32 = hidden.detach().to(dtype=torch.float32)
        t_f32 = tangents.detach().to(dtype=torch.float32)
        w_f32 = lm_head_weight.detach().to(dtype=torch.float32)

        logits = torch.matmul(h_f32, w_f32.transpose(0, 1))  # (B, V)
        probs = torch.softmax(logits, dim=-1)  # (B, V)
        dz = torch.matmul(w_f32.unsqueeze(0), t_f32)  # (B, V, k)

        weighted_dz = probs.unsqueeze(-1) * dz
        mu = weighted_dz.sum(dim=1)  # (B, k)
        second = torch.matmul(weighted_dz.transpose(-1, -2), dz)  # (B, k, k)

        mu64 = mu.to(torch.float64)
        metric = second.to(torch.float64) - torch.matmul(mu64.unsqueeze(-1), mu64.unsqueeze(-2))
        return 0.5 * (metric + metric.transpose(-1, -2))


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _resolve_device(requested: str, *, dry_run: bool) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if dry_run:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _time_and_measure_peak(
    fn: Callable[[], torch.Tensor],
    *,
    device: torch.device,
    warmup: int,
    iters: int,
) -> tuple[torch.Tensor, float, float]:
    """Run warmup + timed iterations, returning ``(last_output, mean_ms, peak_mb)``."""
    out: torch.Tensor | None = None
    for _ in range(warmup):
        out = fn()
    _sync_device(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
        _sync_device(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
        peak_mb = float(torch.cuda.max_memory_allocated(device)) / _BYTES_PER_MIB
    else:
        tracemalloc.start()
        try:
            t0 = time.perf_counter()
            for _ in range(iters):
                out = fn()
            _sync_device(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        peak_mb = float(peak_bytes) / _BYTES_PER_MIB

    if out is None:
        msg = "Benchmark requires at least 1 timed iteration."
        raise ValueError(msg)
    return out, elapsed_ms, peak_mb


def format_markdown_table(result: BenchmarkResult) -> str:
    """Render :class:`BenchmarkResult` as a GitHub-flavored Markdown report."""
    triton_label = "Triton CUDA Fused" if result.triton_active else "Triton (CPU/MPS Ref Fallback)"
    lines = [
        "### Fisher-Rao Pullback Benchmark",
        "",
        (
            f"- **Device:** `{result.device}` | **Triton Active:** `{result.triton_active}` | "
            f"**Shape:** `B={result.batch_size}, V={result.vocab_size}, "
            f"d={result.hidden_dim}, k={result.probes}, chunk_size={result.chunk_size}`"
        ),
        (
            f"- **Parity (`atol=1e-4, rtol=1e-4`):** `{'PASS' if result.parity_ok else 'FAIL'}` "
            f"(triton vs ref max diff: `{result.max_abs_diff_triton_vs_ref:.3e}`, "
            f"ref vs naive max diff: `{result.max_abs_diff_ref_vs_naive:.3e}`)"
        ),
        (
            f"- **Theoretical Aux Buffer Savings:** `{result.naive_aux_theoretical_mb:.2f} MiB` -> "
            f"`{result.chunked_aux_theoretical_mb:.2f} MiB` "
            f"(`{result.memory_reduction_ratio:.1f}x` lower)"
        ),
        "",
        (
            "| Backend | Mean Latency (ms) | Measured Peak Mem (MiB) "
            "| Theoretical Aux `(B,V,k)` (MiB) |"
        ),
        "| :--- | ---: | ---: | ---: |",
        (
            f"| {triton_label} | {result.triton_ms:.3f} | "
            f"{result.triton_peak_mb:.2f} | {result.chunked_aux_theoretical_mb:.2f} |"
        ),
        (
            f"| PyTorch Chunked Reference | {result.chunked_ms:.3f} | "
            f"{result.chunked_peak_mb:.2f} | {result.chunked_aux_theoretical_mb:.2f} |"
        ),
        (
            f"| Naive Dense `(B, V, k)` | {result.naive_ms:.3f} | "
            f"{result.naive_peak_mb:.2f} | {result.naive_aux_theoretical_mb:.2f} |"
        ),
    ]
    return "\n".join(lines) + "\n"


def run_benchmark(  # noqa: PLR0913
    *,
    batch_size: int | None = None,
    vocab_size: int | None = None,
    hidden_dim: int | None = None,
    probes: int | None = None,
    chunk_size: int | None = None,
    warmup: int = 2,
    iters: int | None = None,
    device: str = "auto",
    dry_run: bool = False,
    seed: int = 42,
) -> BenchmarkResult:
    """Benchmark Triton, chunked PyTorch, and naive dense Fisher-Rao pullback."""
    resolved_device = _resolve_device(device, dry_run=dry_run)
    b_dim = batch_size if batch_size is not None else (2 if dry_run else 4)
    v_dim = vocab_size if vocab_size is not None else (4096 if dry_run else 32768)
    d_dim = hidden_dim if hidden_dim is not None else (128 if dry_run else 1024)
    k_dim = probes if probes is not None else (16 if dry_run else 32)
    c_size = chunk_size if chunk_size is not None else (512 if dry_run else 4096)
    n_iters = iters if iters is not None else (3 if dry_run else 5)

    if n_iters < 1:
        msg = f"iters must be >= 1, got {n_iters}."
        raise ValueError(msg)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden = (torch.randn((b_dim, d_dim), generator=gen) * 0.2).to(resolved_device)
    tangents = (torch.randn((b_dim, d_dim, k_dim), generator=gen) * 0.2).to(resolved_device)
    lm_head = (torch.randn((v_dim, d_dim), generator=gen) * 0.2).to(resolved_device)

    triton_out, triton_ms, triton_peak_mb = _time_and_measure_peak(
        lambda: fisher_rao_pullback(
            hidden,
            tangents,
            lm_head,
            chunk_size=c_size,
            backend="triton",
        ),
        device=resolved_device,
        warmup=warmup,
        iters=n_iters,
    )
    ref_out, chunked_ms, chunked_peak_mb = _time_and_measure_peak(
        lambda: fisher_rao_reference(
            hidden,
            tangents,
            lm_head,
            chunk_size=c_size,
        ),
        device=resolved_device,
        warmup=warmup,
        iters=n_iters,
    )
    naive_out, naive_ms, naive_peak_mb = _time_and_measure_peak(
        lambda: fisher_rao_naive_dense(hidden, tangents, lm_head),
        device=resolved_device,
        warmup=warmup,
        iters=n_iters,
    )

    diff_triton_ref = float((triton_out - ref_out).abs().max().item())
    diff_ref_naive = float((ref_out - naive_out).abs().max().item())
    parity_ok = bool(
        torch.allclose(triton_out, ref_out, atol=_PARITY_ATOL, rtol=_PARITY_RTOL)
        and torch.allclose(ref_out, naive_out, atol=_PARITY_ATOL, rtol=_PARITY_RTOL)
    )
    if not parity_ok:
        msg = (
            "Fisher-Rao numerical parity failed: "
            f"triton_vs_ref={diff_triton_ref:.3e}, ref_vs_naive={diff_ref_naive:.3e}"
        )
        raise RuntimeError(msg)

    eff_chunk = min(v_dim, c_size)
    naive_aux_mb = float(b_dim * v_dim * k_dim * 4) / _BYTES_PER_MIB
    chunked_aux_mb = float(b_dim * eff_chunk * k_dim * 4) / _BYTES_PER_MIB
    reduction_ratio = naive_aux_mb / max(chunked_aux_mb, 1e-9)

    return BenchmarkResult(
        device=str(resolved_device),
        triton_active=bool(resolved_device.type == "cuda" and is_triton_available()),
        batch_size=b_dim,
        vocab_size=v_dim,
        hidden_dim=d_dim,
        probes=k_dim,
        chunk_size=c_size,
        warmup_iters=warmup,
        bench_iters=n_iters,
        triton_ms=triton_ms,
        chunked_ms=chunked_ms,
        naive_ms=naive_ms,
        triton_peak_mb=triton_peak_mb,
        chunked_peak_mb=chunked_peak_mb,
        naive_peak_mb=naive_peak_mb,
        chunked_aux_theoretical_mb=chunked_aux_mb,
        naive_aux_theoretical_mb=naive_aux_mb,
        memory_reduction_ratio=reduction_ratio,
        max_abs_diff_triton_vs_ref=diff_triton_ref,
        max_abs_diff_ref_vs_naive=diff_ref_naive,
        parity_ok=parity_ok,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Triton vs chunked PyTorch vs naive dense Fisher-Rao pullback.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size B.")
    parser.add_argument("--vocab-size", type=int, default=None, help="Vocabulary size V.")
    parser.add_argument("--hidden-dim", type=int, default=None, help="Hidden dimension d.")
    parser.add_argument("--probes", type=int, default=None, help="Tangent probe count k.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Vocabulary tile size.")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations.")
    parser.add_argument("--iters", type=int, default=None, help="Timed iterations.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Execution device.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast CPU/MPS-friendly dimensions to verify parity and reporting locally.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown output path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_benchmark(
        batch_size=args.batch_size,
        vocab_size=args.vocab_size,
        hidden_dim=args.hidden_dim,
        probes=args.probes,
        chunk_size=args.chunk_size,
        warmup=int(args.warmup),
        iters=args.iters,
        device=str(args.device),
        dry_run=bool(args.dry_run),
        seed=int(args.seed),
    )

    md_report = format_markdown_table(result)
    json_report = json.dumps(asdict(result), indent=2, sort_keys=True) + "\n"
    print(md_report)
    print(json_report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_report, encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_report, encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
