# ManifoldDiff

**Intrinsic Geometry `git diff` for Neural Checkpoints, LoRA Adapters & Quantized Models**  
*Python / PyTorch / Triton implementation & interactive 3D Web Atlas for NeurIPS 2026 Best Paper **Metric Similarity Analysis (MSA)** (`arXiv:2603.28764`).*

**Live 3D Model Geometry Atlas (`$0/mo` Cloudflare Global Edge):** [`https://manifolddiff-atlas.sashwat2212.workers.dev`](https://manifolddiff-atlas.sashwat2212.workers.dev)

> **Note:** `ManifoldDiff` is an independent Python / PyTorch / Triton ML systems library for comparing neural network checkpoint geometries—distinct from Julia's automatic differentiation package `JuliaManifolds/ManifoldDiff.jl`.

---

## Why ManifoldDiff?

Standard similarity checks like **CKA** and **RSA** compare extrinsic Euclidean embeddings. As proven in the **NeurIPS 2026 Best Paper** (*Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds*, Cayco-Gajic & Pellegrino, `arXiv:2603.28764`), two checkpoints can share **>0.95 CKA** while experiencing severe **intrinsic Riemannian geometry distortion** after LoRA fine-tuning, INT4/NF4 quantization, or post-training alignment.

`ManifoldDiff` turns MSA into a production ML systems toolkit:
- **Engine A (Continuous Riemannian Pullback):** Exact JVP & Hutchinson pullback metrics $G_\varphi(p) = J_\varphi(p)^\top J_\varphi(p)$ for vision (ViT/ConvNeXt), diffusion latents, and continuous-input RNN vs. S4D/SSM dynamics.
- **Engine B (Statistical Manifold Fisher-Rao Mode for LLMs/LoRAs/INT4):** Exact Fisher-Rao pullbacks over next-token probability simplexes via a **3-tier AD dispatcher** (FlashAttention & NF4/INT4 safe) and a **vocabulary-chunked fused `@triton.jit` kernel** (`<15 MB` auxiliary HBM at $V=128\text{k}$).
- **Strict `float64` SPD Geometry & Baselines:** Bounded Spectral-Ratio Pseudodistance $d_{\mathrm{SR}} = 1 - \sqrt{\lambda_m / \lambda_1} \in [0, 1]$, MSA Similarity ($1 - d_{\mathrm{SR}}$), Hilbert projective distance, Linear/RBF CKA, RSA, AIRM, Log-Euclidean, and Bures-Wasserstein.
- **Safe-by-Default Loading:** Enforces `safetensors`, `weights_only=True`, and `trust_remote_code=False` by default.
- **Zero-Server-Cost 3D "Model Geometry Atlas":** Static-first Three.js + lazy single-threaded DuckDB-WASM observatory with 100% offline **Drop-Your-Own `.parquet`/`.json`** report inspection.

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

## Quickstart (Development — Phase 0)

```bash
uv sync --all-groups
uv run manifolddiff verify-env
uv run pytest -q
```

---

## Planning & Architecture Documentation

- [00_master_charter_and_scope.md](docs/00_master_charter_and_scope.md) — Charter, Problem Statement & Scope
- [01_brd.md](docs/01_brd.md) — Business Requirements Document
- [02_frd_and_nfr.md](docs/02_frd_and_nfr.md) — Functional & Non-Functional Requirements
- [03_architecture_and_solution_design.md](docs/03_architecture_and_solution_design.md) — System Architecture & Solution Design
- [04_implementation_and_work_plan.md](docs/04_implementation_and_work_plan.md) — 14-Day Implementation Plan & Closure Criteria
- [05_handoffs_and_cockpit_playbook.md](docs/05_handoffs_and_cockpit_playbook.md) — Handoffs & Cockpit Playbook
- [06_marketing_and_gtm_playbook.md](docs/06_marketing_and_gtm_playbook.md) — Marketing & GTM Playbook
- [math_verification.md](docs/math_verification.md) — Primary `arXiv:2603.28764` Equation Verification Record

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

## License

Licensed under the [Apache License 2.0](LICENSE).
