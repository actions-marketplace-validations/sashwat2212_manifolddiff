# ruff: noqa: INP001, PLR0913, PLR0917
"""Null-control and sensitivity checks for the ManifoldDiff Fisher-Rao (statistical) engine.

Answers one question: when two models are *known* to be the same (or nearly so), does
``msa_distance`` come out near zero, and does it grow smoothly with the size of a known
perturbation? Run before trusting any real-checkpoint result.

Usage: .venv/bin/python scripts/null_control.py [--out docs/benchmarks/null_control.json]
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from manifolddiff.api import DiffConfig, diff_modules

D_MODEL = 256
VOCAB = 4096
N_LAYERS = 4


class Block(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x))))


class TinyLM(nn.Module):
    def __init__(self, d: int = D_MODEL, n_layers: int = N_LAYERS, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.blocks = nn.ModuleList([Block(d) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x)


@dataclass
class Row:
    name: str
    mean_msa_distance: float
    max_msa_distance: float
    mean_cka: float
    per_layer: list[float]


def _perturbed(model: nn.Module, rel_sigma: float, seed: int) -> nn.Module:
    out = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in out.parameters():
            if p.ndim >= 2:  # noqa: PLR2004
                scale = rel_sigma * float(p.std())
                p.add_(torch.randn(p.shape, generator=gen) * scale)
    return out


def _run(
    name: str,
    a: nn.Module,
    b: nn.Module,
    head_a: torch.Tensor,
    head_b: torch.Tensor,
    x: torch.Tensor,
    *,
    quant_b: bool = False,
    probes: int = 16,
) -> Row:
    layers = [f"blocks.{i}" for i in range(N_LAYERS)]
    cfg = DiffConfig(engine="statistical", probes=probes, seed=42, study_id=name)
    rep = diff_modules(
        a,
        b,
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
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/benchmarks/null_control.json")
    ap.add_argument("--samples", type=int, nargs="+", default=[4, 16, 64])
    args = ap.parse_args()

    rows: list[Row] = []
    base = TinyLM(seed=0).eval()
    head = torch.randn(VOCAB, D_MODEL, generator=torch.Generator().manual_seed(1)) * 0.05
    gx = torch.Generator().manual_seed(7)

    def inputs(n: int) -> torch.Tensor:
        return torch.randn(n, D_MODEL, generator=gx)

    x16 = inputs(16)

    # N1: identical model, identical AD backend. Must be ~0 (plumbing check).
    rows.append(_run("N1 self vs self (exact_dual_jvp both)", base, base, head, head, x16))
    # N2: identical model, B forced through the central-FD path (what NF4 uses).
    rows.append(
        _run(
            "N2 self vs self (A exact JVP, B central-FD)", base, base, head, head, x16, quant_b=True
        )
    )
    # N3: same weights, different float64 round trip of the lm_head only.
    rows.append(
        _run(
            "N3 self vs self (lm_head rounded via bf16)",
            base,
            base,
            head,
            head.bfloat16().float(),
            x16,
        )
    )
    # Dose-response: known weight noise.
    for sigma in (1e-4, 1e-3, 1e-2, 1e-1, 3e-1):
        b = _perturbed(base, sigma, seed=11).eval()
        rows.append(_run(f"D noise sigma={sigma:g}x weight std", base, b, head, head, x16))
    # Same noise, central-FD path on B.
    for sigma in (1e-3, 1e-1):
        b = _perturbed(base, sigma, seed=11).eval()
        rows.append(
            _run(
                f"D noise sigma={sigma:g}x, B via central-FD",
                base,
                b,
                head,
                head,
                x16,
                quant_b=True,
            )
        )
    # Positive control: independent init.
    other = TinyLM(seed=99).eval()
    rows.append(_run("P independent init", base, other, head, head, x16))
    # Sample-count sensitivity on a self-vs-self-FD null and a small-noise case.
    for n in args.samples:
        xn = inputs(n)
        rows.append(_run(f"S null central-FD, N={n}", base, base, head, head, xn, quant_b=True))
        b = _perturbed(base, 1e-2, seed=11).eval()
        rows.append(_run(f"S noise 1e-2, N={n}", base, b, head, head, xn))
    # Probe-count sensitivity.
    rows.extend(
        _run(
            f"K probes={k} self central-FD",
            base,
            base,
            head,
            head,
            x16,
            quant_b=True,
            probes=k,
        )
        for k in (4, 16, 64)
    )

    print(f"{'case':58s} {'mean d_SR':>10s} {'max d_SR':>9s} {'mean CKA':>9s}")
    for r in rows:
        print(
            f"{r.name:58s} {r.mean_msa_distance:10.4f} {r.max_msa_distance:9.4f} {r.mean_cka:9.4f}"
        )
    with Path(args.out).open("w", encoding="utf-8") as fh:
        json.dump([r.__dict__ for r in rows], fh, indent=2)


if __name__ == "__main__":
    main()
