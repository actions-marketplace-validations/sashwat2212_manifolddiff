# ManifoldDiff

**Intrinsic Geometry `git diff` for Neural Checkpoints, LoRA Adapters & Quantized Models**  
*Python / PyTorch / Triton implementation & interactive 3D Web Atlas for NeurIPS 2026 Best Paper **Metric Similarity Analysis (MSA)** (`arXiv:2603.28764`).*

[![CI](https://github.com/sashwat2212/manifolddiff/actions/workflows/ci.yml/badge.svg)](https://github.com/sashwat2212/manifolddiff/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/manifolddiff.svg)](https://pypi.org/project/manifolddiff/)
[![PyPI downloads](https://img.shields.io/pypi/dm/manifolddiff.svg)](https://pypistats.org/packages/manifolddiff)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sashwat2212/manifolddiff/blob/main/notebooks/quickstart_colab.ipynb)
[![Live Atlas](https://img.shields.io/badge/Live_Atlas-Cloudflare_Edge-f38020.svg)](https://manifolddiff-atlas.sashwat2212.workers.dev)
[![Docs](https://img.shields.io/badge/Docs-GitHub_Pages-2563eb.svg)](https://sashwat2212.github.io/manifolddiff/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Live 3D Model Geometry Atlas (`$0/mo` Cloudflare Global Edge):** [`https://manifolddiff-atlas.sashwat2212.workers.dev`](https://manifolddiff-atlas.sashwat2212.workers.dev) · **Documentation:** [`https://sashwat2212.github.io/manifolddiff/`](https://sashwat2212.github.io/manifolddiff/)

[![ManifoldDiff 3D Model Geometry Atlas — Qwen2.5-3B BF16 vs 4-bit NF4 on NVIDIA L4](docs/assets/atlas-preview.png)](https://manifolddiff-atlas.sashwat2212.workers.dev)

> **Note:** `ManifoldDiff` is an independent Python / PyTorch / Triton ML systems library for comparing neural network checkpoint geometries—distinct from Julia's automatic differentiation package `JuliaManifolds/ManifoldDiff.jl`.

---

## Why ManifoldDiff?

Standard similarity checks like **CKA** and **RSA** compare extrinsic Euclidean embeddings. As proven in the **NeurIPS 2026 Best Paper** (*Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds*, Cayco-Gajic & Pellegrino, `arXiv:2603.28764`), two checkpoints can share **>0.99 CKA** while experiencing severe **intrinsic Riemannian geometry distortion** after LoRA fine-tuning, INT4/NF4 quantization, or post-training alignment.

On a real NVIDIA L4 run comparing `Qwen/Qwen2.5-3B` (BF16) against its 4-bit NF4 quantized counterpart (`float32` compute), early layer `model.layers.0` remains well-aligned (**CKA `0.9987`**, **MSA Sim `0.8719`**), while by deep layer `model.layers.30`, **Linear CKA still reports `0.9230`** as **Fisher-Rao MSA Similarity collapses to `0.0840`** ($d_{\mathrm{SR}} = 0.9160$, peaking at $d_{\mathrm{SR}} = 0.9676$ at `model.layers.10` — a **`+0.8390` CKA blind-spot gap**).

`ManifoldDiff` turns MSA into a production ML systems toolkit:
- **Engine A (Continuous Riemannian Pullback):** Exact JVP & Hutchinson pullback metrics $G_\varphi(p) = J_\varphi(p)^\top J_\varphi(p)$ for vision (`DINOv2` vs. `ConvNeXt`), diffusion latents, and continuous-input RNN vs. S4D/SSM dynamics.
- **Engine B (Statistical Manifold Fisher-Rao Mode for LLMs/LoRAs/INT4):** Exact Fisher-Rao pullbacks over next-token probability simplexes via a **3-tier AD dispatcher** (`exact_dual_jvp` → `local_vjp` → `central_fd`, FlashAttention & NF4/INT4 safe) and a **vocabulary-chunked fused `@triton.jit` kernel** (`2.00 MiB` auxiliary buffer vs. `62.50 MiB` naive dense at $V = 128\text{k}$).
- **Strict `float64` SPD Geometry & Baselines:** Bounded Spectral-Ratio Pseudodistance $d_{\mathrm{SR}} = 1 - \sqrt{\lambda_m / \lambda_1} \in [0, 1]$, MSA Similarity ($1 - d_{\mathrm{SR}}$), Hilbert projective distance, Linear/RBF CKA, RSA, AIRM, Log-Euclidean, and Bures-Wasserstein with bootstrap CIs.
- **Safe-by-Default Loading:** Enforces `safetensors`, `weights_only=True`, symlink escape guards, and `trust_remote_code=False` by default.
- **Zero-Server-Cost 3D "Model Geometry Atlas":** Static-first Three.js + lazy single-threaded DuckDB-WASM observatory (`0` bytes WASM on initial load) with 100% offline **Drop-Your-Own `.parquet`/`.json`** report inspection.

---

## Live NVIDIA L4 Flagship Atlas Results

All 6 studies below were computed on **NVIDIA L4 (24 GB VRAM, CUDA 12.8)**, SHA-256 verified (`31/31` artifacts), and are live for interactive 3D inspection at [`https://manifolddiff-atlas.sashwat2212.workers.dev`](https://manifolddiff-atlas.sashwat2212.workers.dev):

| Study | Checkpoints | Engine / AD Tier | Layers | Mean CKA | Mean $d_{\mathrm{SR}}$ | Max $d_{\mathrm{SR}}$ | Max CKA Blind-Spot Gap |
|---|---|---|---:|---:|---:|---:|---:|
| `qwen3b-bf16-vs-nf4` | `Qwen/Qwen2.5-3B` BF16 vs. 4-bit NF4 (`fp32` compute) | `statistical` / `central_fd` | 8 | 0.8671 | 0.8101 | **0.9676** | **+0.8390** |
| `qwen3b-base-vs-instruct` | `Qwen/Qwen2.5-3B` vs. `Instruct` | `statistical` / `exact_dual_jvp` | 8 | 0.8647 | 0.7106 | **0.8750** | **+0.7897** |
| `qwen3b-lora-rank-sweep` | `Qwen/Qwen2.5-3B` vs. PEFT LoRA `r=16` | `statistical` / `exact_dual_jvp` | 8 | 0.6739 | 0.7382 | **0.9121** | **+0.6891** |
| `vision-vit-vs-convnext` | `facebook/dinov2-base` vs. `convnext-base-224` | `continuous` / `exact_dual_jvp` | 4 | 0.8674 | 0.4259 | **0.7645** | **+0.6176** |
| `paper-repro-rich-vs-lazy` | Rich vs. Lazy Regime MLP (NeurIPS Sec. 4.1) | `continuous` / `exact_dual_jvp` | 2 | 0.7617 | 0.8124 | **0.9814** | **+0.6111** |
| `paper-repro-rnn-vs-ssm` | Continuous RNN vs. Linear SSM (NeurIPS Sec. 4.2) | `continuous` / `exact_dual_jvp` | 1 | 0.6334 | 0.6532 | **0.6532** | **+0.2866** |

---

## Live NVIDIA L4 Triton CUDA Benchmarks

Measured on NVIDIA L4 (`torch 2.11.0+cu128`, `triton 3.6.0`, `chunk_size=4096`, `atol=1e-4, rtol=1e-4`, IEEE fp32 accumulation vs. Chan `float64` chunked reference):

| Shape | Backend | Mean Latency | Peak VRAM | Aux `(B,V,k)` Buffer | Parity vs. Ref |
|---|---|---:|---:|---:|---|
| `B=4, V=32768, d=2048, k=32` | **Triton CUDA Fused** | **7.245 ms** (`2.38×` vs. chunked) | **269.27 MiB** | **2.00 MiB** (`8.0×` lower) | **PASS** (`6.658e-05`) |
| `B=4, V=32768, d=2048, k=32` | PyTorch Chunked Ref (Chan FP64) | 17.252 ms | 291.63 MiB | 2.00 MiB | — |
| `B=4, V=32768, d=2048, k=32` | Naive Dense `(B,V,k)` | 10.168 ms | 330.25 MiB | 16.00 MiB | PASS (`5.670e-05`) |
| `B=2, V=128000, d=2048, k=64` | **Triton CUDA Fused** | **26.559 ms** (`2.25×` vs. chunked) | **1013.27 MiB** | **2.00 MiB** (`31.2×` lower) | **PASS** (`3.114e-04`) |
| `B=2, V=128000, d=2048, k=64` | PyTorch Chunked Ref (Chan FP64) | 59.685 ms | 1035.62 MiB | 2.00 MiB | — |
| `B=2, V=128000, d=2048, k=64` | Naive Dense `(B,V,k)` | 29.590 ms | 1180.28 MiB | 62.50 MiB | PASS (`2.856e-04`) |

Full benchmark JSON & Markdown reports: [`docs/benchmarks/triton_l4_32k.md`](docs/benchmarks/triton_l4_32k.md) and [`docs/benchmarks/triton_l4_128k.md`](docs/benchmarks/triton_l4_128k.md).

---

## High-Level Architecture

```mermaid
flowchart LR
    CLI["manifolddiff CLI / SDK<br/>(Engine A + Engine B + Triton)"] --> SPD["float64 SPD Solver<br/>d_SR · MSA · CKA · RSA"]
    SPD --> Bundle["Atlas Bundle Builder<br/>summary.json · mesh.bin · Parquet"]
    Bundle --> CF["Cloudflare Workers Static Assets<br/>$0/mo · Unlimited Reads · 0 Workers"]
    CF --> UI["3D Model Geometry Atlas<br/>Three.js + Lazy DuckDB-WASM + Offline Drop-Zone"]
```

---

## Quickstart

### Install from PyPI

```bash
pip install manifolddiff
# Optional Hugging Face / PEFT / BitsAndBytes extras:
pip install "manifolddiff[hf]"
```

### Run Paper Reproduction & Generate a Local Atlas Bundle

```bash
# Verify environment, torch/triton backends, and SPD solver
manifolddiff verify-env

# Reproduce the NeurIPS 2026 rich-vs-lazy experiment & emit Parquet + JSON report
manifolddiff diff --demo-study rich-vs-lazy --out ./runs/rich-vs-lazy

# Inspect layerwise MSA vs CKA in the terminal (supports .parquet or .json)
manifolddiff inspect ./runs/rich-vs-lazy/layers.parquet

# Structured JSON logging for CI pipelines
manifolddiff --log-format json verify-env
```

### Python SDK

```python
import torch
from manifolddiff import DiffConfig, diff_modules

cfg = DiffConfig(engine="continuous", probes=16, seed=42, study_id="my-diff")
report = diff_modules(
    model_a,
    model_b,
    inputs=probe_batch,
    layer_names=["layer1", "layer2"],
    config=cfg,
)
print(report.summary_dict())
```

### GitHub Action (CI Geometry Regression Gate)

Drop `ManifoldDiff` into any LoRA fine-tuning or quantization workflow to fail PRs when intrinsic geometry collapses (`d_SR`) and post a CKA-vs-MSA summary table:

```yaml
- uses: sashwat2212/manifolddiff@v0.2.0
  with:
    model-a: Qwen/Qwen2.5-3B
    model-b: Qwen/Qwen2.5-3B
    quantize-b: nf4
    fail-on-msa-distance: "0.85"
    install-hf-extras: "true"
    post-pr-comment: "true"
```

### Local Development & Verification

```bash
uv sync --all-groups
uv run ruff check .
uv run pyright
uv run ty check src/
uv run pytest -q
```

---

## Security & Hardening

- **Static & Structural Analysis:** `0` findings across `ast-grep` (8 custom rules) and `0` true positives across Semgrep `run-all` (`9` rulesets including `p/security-audit`, `p/secrets`, `p/bandit`, `p/github-actions`, and `trailofbits/semgrep-rules`).
- **Supply Chain:** `0` known CVEs across `43` direct and `337` registry-verified transitive dependencies (`Python`, `ui/`, `edge/`).
- **CI/CD Hardening:** SHA-pinned GitHub Actions, PyPI OIDC Trusted Publishing (zero long-lived API tokens), non-root multi-stage container (`uid=10001`), `0` `actionlint` errors, `0` `zizmor` findings.
- Full report: [`docs/security/phase4-security-report.md`](docs/security/phase4-security-report.md).

---

## Documentation

- [00_master_charter_and_scope.md](docs/00_master_charter_and_scope.md) — Charter, Problem Statement & Scope
- [01_brd.md](docs/01_brd.md) — Business Requirements Document
- [02_frd_and_nfr.md](docs/02_frd_and_nfr.md) — Functional & Non-Functional Requirements
- [03_architecture_and_solution_design.md](docs/03_architecture_and_solution_design.md) — System Architecture & Solution Design
- [04_implementation_and_work_plan.md](docs/04_implementation_and_work_plan.md) — Implementation Plan & Closure Criteria
- [05_handoffs_and_cockpit_playbook.md](docs/05_handoffs_and_cockpit_playbook.md) — Handoffs & Cockpit Playbook
- [06_marketing_and_gtm_playbook.md](docs/06_marketing_and_gtm_playbook.md) — Marketing & GTM Playbook
- [math_verification.md](docs/math_verification.md) — Primary `arXiv:2603.28764` Equation Verification Record
- [operator_setup_guide.md](docs/operator_setup_guide.md) — Cloudflare, PyPI OIDC & E2E GPU Operator Guide

---

## Citation

If you use `ManifoldDiff` in research or engineering benchmarks, please cite both this software (see [CITATION.cff](CITATION.cff)) and the foundational NeurIPS 2026 Best Paper:

```bibtex
@inproceedings{caycogajic2026msa,
  title={Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds},
  author={Cayco-Gajic, N. Alex and Pellegrino, Arthur},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026},
  eprint={2603.28764},
  archivePrefix={arXiv}
}
```

## Related ML Systems Projects

- **[`loraspec`](https://github.com/sashwat2212/loraspec)** ([PyPI](https://pypi.org/project/loraspec/)) — Pre-flight Grassmann/SVD subspace collision auditor, factorized `KnOTS` alignment merger, and `@triton.jit` Top-k `Arrow-SGMV` multi-LoRA serving engine.
- **[`dasv`](https://github.com/sashwat2212/dasv)** ([PyPI](https://pypi.org/project/dasv/)) — Pre-flight adversarial security, construct-validity, and RLVR policy-gradient signal auditor for RL post-training environments.

## License

Licensed under the [Apache License 2.0](LICENSE).
