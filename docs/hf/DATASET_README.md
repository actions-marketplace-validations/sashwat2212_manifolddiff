---
license: apache-2.0
task_categories:
  - feature-extraction
  - text-generation
tags:
  - neurips-2026
  - metric-similarity-analysis
  - riemannian-geometry
  - fisher-rao
  - quantization
  - lora
  - mechanistic-interpretability
  - pytorch
  - triton
pretty_name: ManifoldDiff NVIDIA L4 Model Geometry Atlas Data
---

# ManifoldDiff — NVIDIA L4 Model Geometry Atlas Dataset

Six SHA-256 verified **Metric Similarity Analysis (MSA)** checkpoint geometry studies computed on **NVIDIA L4 (24 GB VRAM, CUDA 12.8)** using `manifolddiff` (`arXiv:2603.28764`).

## Included Studies

| Study ID | Checkpoints | Engine / AD Tier | Mean CKA | Max $d_{\mathrm{SR}}$ | Max Blind-Spot Gap |
|---|---|---|---:|---:|---:|
| `qwen3b-bf16-vs-nf4` | `Qwen/Qwen2.5-3B` BF16 vs. 4-bit NF4 (`fp32` compute) | `statistical` / `central_fd` | 0.8671 | **0.9676** | **+0.8390** |
| `qwen3b-base-vs-instruct` | `Qwen/Qwen2.5-3B` vs. `Instruct` | `statistical` / `exact_dual_jvp` | 0.8647 | **0.8750** | **+0.7897** |
| `qwen3b-lora-rank-sweep` | `Qwen/Qwen2.5-3B` vs. PEFT LoRA `r=16` | `statistical` / `exact_dual_jvp` | 0.6739 | **0.9121** | **+0.6891** |
| `vision-vit-vs-convnext` | `facebook/dinov2-base` vs. `convnext-base-224` | `continuous` / `exact_dual_jvp` | 0.8674 | **0.7645** | **+0.6176** |
| `paper-repro-rich-vs-lazy` | Rich vs. Lazy Regime MLP (Sec. 4.1) | `continuous` / `exact_dual_jvp` | 0.7617 | **0.9814** | **+0.6111** |
| `paper-repro-rnn-vs-ssm` | Continuous RNN vs. Linear SSM (Sec. 4.2) | `continuous` / `exact_dual_jvp` | 0.6334 | **0.6532** | **+0.2866** |

## Files per Study
- `layers.parquet` — Schema v1.0 layerwise `cka_linear`, `msa_similarity`, `msa_distance` ($d_{\mathrm{SR}}$), `divergence_gap`, `hilbert_distance`, `airm_distance`, `log_euclid_distance`, `bures_w_distance`, and bootstrap 95% CIs.
- `samples.parquet` — Sample-level pullback conditioning & distance telemetry.
- `summary.json` — Tier-0 provenance & layer summary.
- `mesh.bin` — Binary Float32 3D manifold mesh for the [Live 3D Atlas](https://manifolddiff-atlas.sashwat2212.workers.dev).
- `SHA256SUMS.txt` — Deterministic integrity checksums.

## Citation
- Software: https://github.com/sashwat2212/manifolddiff (`pip install manifolddiff`)
- Foundational Paper: Cayco-Gajic & Pellegrino, *Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds*, NeurIPS 2026 (`arXiv:2603.28764`).
