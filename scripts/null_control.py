# ruff: noqa: INP001
"""Null-control and sensitivity checks for the ManifoldDiff Fisher-Rao (statistical) engine.

Answers one question: when two models are *known* to be the same (or nearly so), does
``msa_distance`` come out near zero, and does it grow smoothly with the size of a known
perturbation? Covers calm outputs, confident (peaked-softmax) outputs, and bf16.

Usage: .venv/bin/python scripts/null_control.py [--out docs/benchmarks/null_control.json]
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from manifolddiff.api import DiffConfig, diff_modules

D_MODEL = 256
VOCAB = 4096
N_LAYERS = 4


class Block(nn.Module):
    """Pre-norm residual MLP block."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x))))


class TinyLM(nn.Module):
    """Small residual stack used as the controlled test model."""

    def __init__(self, d: int = D_MODEL, n_layers: int = N_LAYERS, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
        self.blocks = nn.ModuleList([Block(d) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x)


@dataclass
class Row:
    """One result row."""

    name: str
    mean_msa_distance: float
    max_msa_distance: float
    mean_cka: float
    per_layer: list[float]
    top_token_prob: float | None = None


def _perturbed(model: nn.Module, rel_sigma: float, seed: int) -> nn.Module:
    out = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in out.parameters():
            if p.ndim >= 2:  # noqa: PLR2004
                scale = rel_sigma * float(p.std())
                p.add_(torch.randn(p.shape, generator=gen).to(p.dtype) * scale)
    return out


def _top_prob(model: nn.Module, head: torch.Tensor, x: torch.Tensor) -> float:
    with torch.no_grad():
        logits = model(x).float() @ head.float().T
        return float(torch.softmax(logits, dim=-1).max(dim=-1).values.mean())


def _run(  # noqa: PLR0913
    name: str,
    models: tuple[nn.Module, nn.Module],
    heads: tuple[torch.Tensor, torch.Tensor],
    x: torch.Tensor,
    *,
    quant_b: bool = False,
    probes: int = 16,
    report_top_prob: bool = False,
) -> Row:
    model_a, model_b = models
    head_a, head_b = heads
    layers = [f"blocks.{i}" for i in range(N_LAYERS)]
    cfg = DiffConfig(engine="statistical", probes=probes, seed=42, study_id=name)
    rep = diff_modules(
        model_a,
        model_b,
        x,
        layers,
        cfg,
        lm_head_a=head_a,
        lm_head_b=head_b,
        is_quantized_b=quant_b,
    )
    dists = [lr.msa_distance for lr in rep.layers]
    ckas = [lr.cka_linear for lr in rep.layers]
    return Row(
        name,
        sum(dists) / len(dists),
        max(dists),
        sum(ckas) / len(ckas),
        [round(d, 4) for d in dists],
        _top_prob(model_a, head_a, x) if report_top_prob else None,
    )


def _head(scale: float) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1)
    return torch.randn(VOCAB, D_MODEL, generator=gen) * scale


def main() -> None:
    """Run the full null-control suite and print and save the results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/benchmarks/null_control.json")
    ap.add_argument("--samples", type=int, nargs="+", default=[4, 16, 64])
    args = ap.parse_args()

    rows: list[Row] = []
    base = TinyLM(seed=0).eval()
    head = _head(0.05)
    gx = torch.Generator().manual_seed(7)

    def inputs(n: int) -> torch.Tensor:
        return torch.randn(n, D_MODEL, generator=gx)

    x16 = inputs(16)
    pair = (base, base)
    heads = (head, head)

    # Calm outputs (head scale 0.05): the metric should be well behaved.
    rows.append(_run("N1 self vs self (exact_dual_jvp both)", pair, heads, x16))
    rows.append(_run("N2 self vs self (A exact JVP, B central-FD)", pair, heads, x16, quant_b=True))
    rows.append(
        _run(
            "N3 self vs self (lm_head rounded via bf16)",
            pair,
            (head, head.bfloat16().float()),
            x16,
        )
    )
    for sigma in (1e-4, 1e-3, 1e-2, 1e-1, 3e-1):
        noisy = _perturbed(base, sigma, seed=11).eval()
        rows.append(_run(f"D noise sigma={sigma:g}x weight std", (base, noisy), heads, x16))
    rows.extend(
        _run(
            f"D noise sigma={sigma:g}x, B via central-FD",
            (base, _perturbed(base, sigma, seed=11).eval()),
            heads,
            x16,
            quant_b=True,
        )
        for sigma in (1e-3, 1e-1)
    )
    rows.append(_run("P independent init", (base, TinyLM(seed=99).eval()), heads, x16))
    for n in args.samples:
        xn = inputs(n)
        noisy = _perturbed(base, 1e-2, seed=11).eval()
        rows.append(_run(f"S null central-FD, N={n}", pair, heads, xn, quant_b=True))
        rows.append(_run(f"S noise 1e-2, N={n}", (base, noisy), heads, xn))
    rows.extend(
        _run(f"K probes={k} self central-FD", pair, heads, x16, quant_b=True, probes=k)
        for k in (4, 16, 64)
    )

    # Confident outputs: larger lm_head scale makes the softmax peaked, like a real LLM.
    for scale in (0.5, 2.0, 5.0):
        h = _head(scale)
        hs = (h, h)
        tag = f"head scale {scale:g}"
        rows.append(
            _run(
                f"C {tag}: self vs self (B central-FD)",
                pair,
                hs,
                x16,
                quant_b=True,
                report_top_prob=True,
            )
        )
        for sigma in (1e-2, 1e-1):
            noisy = _perturbed(base, sigma, seed=11).eval()
            rows.append(_run(f"C {tag}: noise {sigma:g}", (base, noisy), hs, x16))

    # bf16 models and inputs on the calm head.
    base_bf = TinyLM(seed=0).eval().bfloat16()
    noisy_bf = _perturbed(TinyLM(seed=0).eval(), 1e-2, seed=11).eval().bfloat16()
    head_bf = head.bfloat16()
    hbf = (head_bf, head_bf)
    xb = x16.bfloat16()
    rows.append(_run("B bf16 self vs self (exact JVP)", (base_bf, base_bf), hbf, xb))
    rows.append(
        _run("B bf16 self vs self (B central-FD)", (base_bf, base_bf), hbf, xb, quant_b=True)
    )
    rows.append(_run("B bf16 noise 1e-2 (exact JVP)", (base_bf, noisy_bf), hbf, xb))
    rows.append(
        _run("B bf16 noise 1e-2 (B central-FD)", (base_bf, noisy_bf), hbf, xb, quant_b=True)
    )

    print(f"{'case':56s} {'mean d_SR':>10s} {'max d_SR':>9s} {'mean CKA':>9s} {'top p':>6s}")
    for r in rows:
        top = f"{r.top_token_prob:6.3f}" if r.top_token_prob is not None else "      "
        print(
            f"{r.name:56s} {r.mean_msa_distance:10.4f} {r.max_msa_distance:9.4f} "
            f"{r.mean_cka:9.4f} {top}"
        )
    with Path(args.out).open("w", encoding="utf-8") as fh:
        json.dump([asdict(r) for r in rows], fh, indent=2)


if __name__ == "__main__":
    main()
