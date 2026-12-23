# ManifoldDiff Documentation

**Intrinsic Geometry `git diff` for Neural Checkpoints, LoRA Adapters & Quantized Models**  
*Python / PyTorch / Triton implementation & interactive 3D Web Atlas for NeurIPS 2026 Best Paper **Metric Similarity Analysis (MSA)** (`arXiv:2603.28764`).*

- **Live 3D Model Geometry Atlas (`$0/mo`):** [https://manifolddiff-atlas.sashwat2212.workers.dev](https://manifolddiff-atlas.sashwat2212.workers.dev)
- **GitHub Repository:** [https://github.com/sashwat2212/manifolddiff](https://github.com/sashwat2212/manifolddiff)
- **PyPI:** `pip install manifolddiff`
- **Google Colab Quickstart:** [Open in Colab](https://colab.research.google.com/github/sashwat2212/manifolddiff/blob/main/notebooks/quickstart_colab.ipynb)

![ManifoldDiff Social Card](assets/og-card.png)

## Quickstart

```bash
pip install manifolddiff
manifolddiff verify-env
manifolddiff diff --demo-study rich-vs-lazy --out ./runs/rich-vs-lazy
manifolddiff inspect ./runs/rich-vs-lazy/layers.parquet
```

## Key Highlights (NVIDIA L4 Verified)

| Study | Checkpoints | Mean CKA | Max $d_{\mathrm{SR}}$ | Max CKA Blind-Spot Gap |
|---|---|---:|---:|---:|
| `qwen3b-bf16-vs-nf4` | `Qwen/Qwen2.5-3B` BF16 vs. 4-bit NF4 (`fp32` compute) | 0.8671 | **0.9676** | **+0.8390** |
| `qwen3b-base-vs-instruct` | `Qwen/Qwen2.5-3B` vs. `Instruct` | 0.8647 | **0.8750** | **+0.7897** |
| `qwen3b-lora-rank-sweep` | `Qwen/Qwen2.5-3B` vs. PEFT LoRA `r=16` | 0.6739 | **0.9121** | **+0.6891** |
| `vision-vit-vs-convnext` | `facebook/dinov2-base` vs. `convnext-base-224` | 0.8674 | **0.7645** | **+0.6176** |

## Documentation Map
- **[Mathematics & Paper Verification](math_verification.md)** — Exact equations from `arXiv:2603.28764` (`d_SR`, Theorem 2.2, Fisher-Rao pullback).
- **[Triton CUDA Benchmarks (NVIDIA L4)](benchmarks/triton_l4_128k.md)** — `31.2x` aux HBM reduction at `V=128k`, `2.25x–2.38x` faster than Chan FP64 chunked PyTorch, parity `PASS`.
- **[Security & Supply-Chain Audit](security/phase4-security-report.md)** — `ast-grep`, Semgrep (`9/9` rulesets, `0` TPs), sharp-edges remediations, `0` CVEs.
- **[Architecture & Solution Design](03_architecture_and_solution_design.md)** — Dual engines, 3-tier AD dispatcher, static-first 3D Atlas, and DuckDB-WASM architecture.
