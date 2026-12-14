# Business Requirements Document (BRD) — `ManifoldDiff`

> **Document ID:** `MDIFF-BRD-001` | **Version:** `1.0` | **Status:** Draft for Approval  
> **Parent Index:** [00_master_charter_and_scope.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/00_master_charter_and_scope.md)

---

## 1. Executive Summary & Business Rationale

On **December 8, 2026**, NeurIPS 2026 awarded one of its five Main Track Best Paper prizes to *Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds* (`arXiv:2603.28764`, ENS–PSL), introducing **Metric Similarity Analysis (MSA)**. While the paper proves mathematically and empirically that standard similarity checks (CKA, RSA) miss catastrophic internal geometric distortion, **no production-grade Python library, GPU kernel, or interactive web observatory exists** to run MSA on real-world PyTorch, Hugging Face, LoRA, or quantized checkpoints.

`ManifoldDiff` seizes this immediate post-NeurIPS first-mover window (Dec 14–28, 2026) to become the **canonical open-source Python/PyTorch/Triton implementation and interactive Web Observatory** for intrinsic checkpoint geometry diffing—establishing senior/staff-level ML systems authority for the author's open-source portfolio while incurring **$0/mo recurring hosting cost**.

---

## 2. Business Objectives

| ID | Objective | Measurable Outcome | Target Date |
| :--- | :--- | :--- | :--- |
| **BO-1** | **Establish First-Mover OSS Ownership** | Publish `manifolddiff` `v0.1.0` on GitHub & PyPI as the first production-grade MSA library for real checkpoints (explicitly differentiated from Julia's `ManifoldDiff.jl`). | Dec 28, 2026 |
| **BO-2** | **Demonstrate Staff-Level ML Systems Depth** | Ship verified custom `@triton.jit` vocabulary-chunked Fisher-Rao kernel + 3-tier AD dispatcher + `float64` SPD solver + reproducible paper benchmarks. | Dec 24, 2026 |
| **BO-3** | **Deliver Viral, Crash-Proof Public Web Demo** | Launch the live 3D "Model Geometry Atlas" on Cloudflare Workers Static Assets sustaining 200+ concurrent RPS (`hey` load test) with `0` 429/5xx errors at `$0/mo`. | Dec 26, 2026 |
| **BO-4** | **Strengthen Cohesive Engineering Portfolio** | Position `ManifoldDiff` as the natural geometric verification companion to `loraspec` (LoRA/Triton/vLLM) and `DASV`, backed by a publication-grade portfolio case study. | Dec 28, 2026 |
| **BO-5** | **Strict Financial Discipline** | Maintain `$0/mo` recurring infrastructure cost and `≤ ₹500 INR` total one-time E2E Networks Spot GPU spend (including 18% GST). | Continuous |

---

## 3. Target Personas & Jobs-to-be-Done (JTBD)

| Persona | Profile | Core Pain Point | Value Delivered by `ManifoldDiff` |
| :--- | :--- | :--- | :--- |
| **P1: ML Systems / Inference Engineer** | Quantizes models (NF4/INT4/AWQ), merges LoRAs, tunes Triton/vLLM stacks | Perplexity looks fine after INT4 quantization or LoRA merge, yet production edge cases silently degrade; CKA stays >0.95 | One-line `manifolddiff diff` pinpoints exact transformer layers where intrinsic Fisher-Rao geometry collapsed, with Triton GPU speed |
| **P2: Applied AI / Post-Training Researcher** | Trains SFT/DPO/RL models or compares ViT/ConvNeXt/SSM architectures | Wants to run NeurIPS 2026 MSA (`arXiv:2603.28764`) without hand-coding unstable JVP/generalized-eigenvalue scripts | Pip-installable SDK with exact $d_{\text{SR}}$, Hilbert, CKA, RSA, AIRM, Log-Euclidean, and Bures-Wasserstein baselines + Parquet provenance |
| **P3: Technical Recruiter / Staff Hiring Manager / CTO** | Evaluates engineering rigor via GitHub, live URLs, and LinkedIn posts | Sees hundreds of thin LLM wrappers; needs instant proof of systems depth, math rigor, and production craftsmanship | Opens live 3D Atlas URL in `<500 ms` on phone/laptop, reads clean architecture + Triton benchmarks + CI/security badges |
| **P4: Open-Source Practitioner (Privacy-Sensitive)** | Works on proprietary fine-tuned weights that cannot leave corporate laptops | Cannot upload private checkpoints to third-party web tools | Runs `manifolddiff diff` offline locally, then drags-and-drops the compact `.parquet` report into the browser Atlas (100% client-side DuckDB-WASM, zero upload) |

---

## 4. Competitive Landscape & White-Space Justification

| Existing Tool / Repo | What It Does | Gap `ManifoldDiff` Fills |
| :--- | :--- | :--- |
| `arXiv:2603.28764` (ENS–PSL) | NeurIPS 2026 Best Paper defining MSA | No production PyPI package, no HF/LoRA/INT4 integration, no Triton kernel, no interactive web explorer |
| `JuliaManifolds/ManifoldDiff.jl` | Julia AD/differentiation on Riemannian manifolds | Different language (Julia) and domain (general differential calculus, not neural checkpoint diffing) |
| `geomstats` / `geoopt` | General Riemannian manifold primitives & optimizers | No pullback Jacobian/Fisher-Rao extractors for PyTorch/HF models, no CKA-vs-MSA diffing CLI |
| `cka` / `torch-cka` / `rsatoolbox` | Extrinsic Euclidean representation similarity | Blind to intrinsic local geometry warping; lacks statistical manifold Fisher-Rao pullback |

---

## 5. Portfolio Synergy (`loraspec` + `DASV` + `ManifoldDiff`)

- **`loraspec` ("Laurel Spec"):** Covers PyTorch/Triton/LoRA/vLLM systems engineering. **`ManifoldDiff`** directly extends this credibility by answering *"What did that LoRA rank (`r=4, 16, 64`) or quantization pass actually do to the base model's internal geometry?"* — reusing and advancing Triton kernel engineering expertise.
- **`DASV`:** *(Exact 1-line positioning slot reserved — to be filled upon user confirmation of `DASV`'s domain so cross-links highlight complementary breadth without overlap.)*

---

## 6. Success Metrics & KPIs (30 Days Post-Launch)

| Category | Metric | Target (Good) | Stretch (Breakout) | Measurement Source |
| :--- | :--- | :---: | :---: | :--- |
| **Adoption** | GitHub Stars | 150+ | 500+ | GitHub Insights |
| **Adoption** | PyPI Downloads (`manifolddiff`) | 500+ | 2,500+ | `pypistats` |
| **Engagement** | Unique Visitors to Live 3D Atlas URL | 2,000+ | 15,000+ | Cloudflare Web Analytics (privacy-first) |
| **Social Reach** | Combined X + LinkedIn Impressions | 25,000+ | 150,000+ | Native X / LinkedIn analytics |
| **Reliability** | Live Atlas Availability & Error Rate | `99.99%` / `0%` 5xx/429 | `100%` under viral spike | Cloudflare Dashboard + `hey` report |
| **Engineering** | Test Coverage / Type Safety / Security | `≥85%` core cov · `0` pyright errors · `0` high/crit Semgrep TPs | `≥90%` cov + Triton ≥3× speedup vs eager | GitHub Actions CI |
| **Budget** | Total Spent (Infra + E2E GPU) | `$0/mo` + `≤ ₹500` one-time | `$0/mo` + `≤ ₹330` one-time | E2E Billing + Cloudflare Billing |

---

## 7. Budget & Financial Constraints

| Cost Center | Approved Budget | Hard Guardrail |
| :--- | :--- | :--- |
| **Web Hosting & CDN** (Cloudflare Workers Static Assets) | **$0 / month** | Stay strictly on Free tier (unlimited static reqs/bandwidth, `≤25 MiB`/file, `≤20k` files) |
| **Artifact Object Storage** (Cloudflare R2 + HF Datasets) | **$0 / month** | `<10 GB` total storage; immutable caching; `$0` egress |
| **Optional Write API** (CF Worker + Upstash + D1) | **$0 / month** | Never on read path; strict `HTTP 429` graceful degrade |
| **E2E Networks GPU Batch** (Existing Credits Only) | **≤ ₹500 INR** (incl. 18% GST) | Target 3–4 hrs Spot A100-80G (~₹66/hr + 18% GST ≈ ₹234–₹312); mandatory 2-layer API termination kill-switch + post-job zero-volume audit |
| **Domain Name** | **$0** (`*.workers.dev`) or user's existing domain | No mandatory new domain purchase |

---

## 8. Business & Technical Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation Strategy |
| :--- | :--- | :---: | :---: | :--- |
| **R-01** | Official ENS–PSL authors release their own MSA code before Dec 28 | Medium | Medium | Differentiate on **production engineering**: HF/PEFT/INT4 adapters, Triton fused Fisher-Rao kernel, CLI + Parquet schema, and interactive 3D Web Atlas + Drop-Your-Own-Report |
| **R-02** | Launch-day traffic spike crashes live URL (Worker 100k/day or Redis 500k/mo limit) | High (if poorly designed) | Critical | **Static-First Read Path:** zero Worker/Redis calls on page load; 100% static CDN + client-side DuckDB-WASM/Three.js |
| **R-03** | E2E Spot GPU preempted mid-batch or left billing orphaned block storage | Medium | High | Per-study checkpoint upload via Python `boto3` to R2/HF + E2E REST API `terminate_node` in `trap EXIT` + mandatory MyAccount console zero-volume check |
| **R-04** | Exact constant discrepancy with `arXiv:2603.28764` PDF LaTeX | Medium | High | First action in Phase 0: fetch `arxiv.org/html/2603.28764` via `context-mode` to lock every equation & constant before writing unit test oracles |
| **R-05** | `torch.func.jvp` fails on FlashAttention / INT4 models | High (verified) | High | 3-Tier AD Dispatcher (`ExactDualJVP` w/ `SDPBackend.MATH` → `LocalVJP` → `CentralFD` with convergence audit) |
| **R-06** | Name collision confusion with Julia's `ManifoldDiff.jl` | Medium | Low | Explicit disambiguation subtitle on GitHub, PyPI, README, OpenGraph cards, and all social posts |
| **R-07** | Meta DINOv3 HF gated repo causes `401/403` on Spot GPU | High (if unauthed) | Medium | Check `HF_TOKEN` & license acceptance in Phase 0; pre-configure 100% ungated `dinov2-base` vs. `convnext-base-224` fallback |
