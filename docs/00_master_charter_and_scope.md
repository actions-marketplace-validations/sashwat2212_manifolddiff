# `ManifoldDiff` — Executive Charter, Problem Statement, Scope & Master Planning Index

> **Project Slug:** `manifolddiff` (PyPI & GitHub — verified available as of Dec 14, 2026)  
> **Tagline:** *Intrinsic Geometry `git diff` for Neural Checkpoints, LoRA Adapters & Quantized Models*  
> **Research Anchor:** *Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds* (`arXiv:2603.28764`, ENS–PSL — N. Alex Cayco-Gajic & Arthur Pellegrino; **NeurIPS 2026 Best Paper Award + Oral**)  
> **Disambiguation:** Independent Python / PyTorch / Triton ML systems library & interactive web observatory — distinct from Julia's automatic differentiation package `JuliaManifolds/ManifoldDiff.jl`.  
> **Target Release:** `v0.1.0` (14-Day Sprint: **Dec 15 – Dec 28, 2026**)  
> **Recurring Infrastructure Cost:** **$0/mo** | **One-Time GPU Batch Cap:** **≤ ₹500 INR** (existing E2E Networks credits only, incl. 18% GST)

---

## 1. Master Planning Suite Index

Every document below is production-ready and designed to move verbatim into `~/projects/manifolddiff/docs/` upon Phase 0 repository initialization:

| # | Document | Purpose | File Link |
| :--- | :--- | :--- | :--- |
| **00** | **Executive Charter & Scope** *(this doc)* | Problem statement, approach, full scope, non-goals, milestone summary | [00_master_charter_and_scope.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/00_master_charter_and_scope.md) |
| **01** | **Business Requirements Document (BRD)** | Strategic rationale, portfolio fit (`loraspec` + `DASV`), personas, KPIs, budget, risk register | [01_brd.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/01_brd.md) |
| **02** | **FRD & Non-Functional Requirements** | Complete Functional Requirements (`FR-001`–`FR-038`), NFRs (`NFR-001`–`NFR-024`), security & OSS governance | [02_frd_and_nfr.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/02_frd_and_nfr.md) |
| **03** | **System Architecture & Solution Design** | Math spec (`arXiv:2603.28764`), 3-tier AD dispatcher, chunked Triton Fisher-Rao kernel, Parquet v1.0, 3D Atlas UI, $0 Cloudflare stack, E2E 2-layer kill-switch | [03_architecture_and_solution_design.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/03_architecture_and_solution_design.md) |
| **04** | **Implementation Plan, Work Plan & Closure** | Phases 0–5, 14-day schedule, WBS, Spec-Kit → Beads epic graph, DoR/DoD, Go/No-Go gate, closure criteria | [04_implementation_and_work_plan.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/04_implementation_and_work_plan.md) |
| **05** | **Handoffs & Agentic Cockpit Playbook** | Phase handoff contracts, `.ai/handoff.md` template, Apple M5 16 GB `cmux`/`wt` topology, full skills & plugins matrix | [05_handoffs_and_cockpit_playbook.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/05_handoffs_and_cockpit_playbook.md) |
| **06** | **Marketing, Distribution & GTM Playbook** | Pre-launch teasers, 30s video storyboard, X/LinkedIn/HN/Reddit/HF launch scripts, author outreach, `gtm-kit` workflow, portfolio case study | [06_marketing_and_gtm_playbook.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/06_marketing_and_gtm_playbook.md) |

---

## 2. Problem Statement

ML teams routinely deploy **LoRA adapters, INT4/NF4 quantized checkpoints, pruned weights, and RL/post-trained models** after checking only coarse downstream accuracy, perplexity, or linear representation metrics like **CKA (Centered Kernel Alignment)** and **RSA (Representational Similarity Analysis)**.

Those standard checks have a severe blind spot proven by the **NeurIPS 2026 Best Paper** (`arXiv:2603.28764`):
1. **CKA and RSA are purely extrinsic/Euclidean** — two checkpoints can exhibit **>0.95 CKA similarity** and near-identical validation loss while having **dramatically warped internal Riemannian geometry** (collapsed local curvature, altered geodesic distances, fragile decision boundaries, or lost inductive biases).
2. **Existing geometry libraries do not bridge research to production checkpoints:**
   - No official `arXiv:2603.28764` production package exists on PyPI or GitHub.
   - General manifold libraries (`geomstats`) operate on abstract arrays, not Hugging Face / PyTorch / PEFT / `bitsandbytes` checkpoints, and lack fused GPU kernels or FlashAttention/INT4 differentiation fallbacks.
   - Naive Jacobian-vector pullback ($\partial h / \partial x$) is **mathematically ill-defined on discrete token IDs** (LLMs) and **crashes on FlashAttention SDPA** (`NotImplementedError`), while materializing full logit tangents ($\mathbb{R}^{B \times V \times k}$) overflows HBM (>500 MB per step at $V=128\text{k}$).
3. **Engineers have no visual `git diff` for model geometry:** There is no zero-install interactive observatory where practitioners can inspect layer-by-layer CKA-vs-MSA divergence or drag-and-drop their own checkpoint diff reports in the browser without uploading proprietary weights.

---

## 3. Solution Approach

`ManifoldDiff` translates **Metric Similarity Analysis (MSA)** from `arXiv:2603.28764` into an **end-to-end production ML systems suite** built around four engineering pillars:

1. **Mathematically Rigorous Dual-Engine Core (`src/manifolddiff/`):**
   - **Engine A (Exact Continuous Riemannian Pullback):** Computes local pullback metrics $G_\varphi(p) = J_\varphi(p)^\top J_\varphi(p)$ via exact JVP or Hutchinson projections for continuous-input architectures (Vision ViT/ConvNeXt, Diffusion latents, RNN vs. S4D/Linear SSM).
   - **Engine B (Statistical Manifold & Embedding-Tangent Mode for LLMs/LoRAs/INT4):** Computes exact **Fisher-Rao statistical manifold pullbacks** over next-token probability simplexes paired with a **3-tier differentiation dispatcher** (Exact Dual-JVP with `SDPBackend.MATH` → Layer-Local VJP → Adaptive Central Finite-Difference for FlashAttention-2 / INT4 / NF4 / AWQ / GPTQ) and a **Vocabulary-Chunked Fused `@triton.jit` Online Softmax + Fisher-Rao Covariance Kernel** (<10 MB peak VRAM).
   - **Exact SPD Metric Suite (`float64`):** Separates bounded **Spectral-Ratio Pseudodistance** $d_{\text{SR}} = 1 - \sqrt{\lambda_{\min}/\lambda_{\max}} \in [0, 1]$, **MSA Similarity** ($1 - d_{\text{SR}}$, directly comparable to CKA/RSA), and unbounded **Hilbert Projective Distance** $d_{\text{H}} = \ln(\lambda_{\max}/\lambda_{\min})$, alongside Linear/RBF CKA, RSA, AIRM, Log-Euclidean, and Bures-Wasserstein baselines.
2. **Production CLI, Python SDK & Reproducible Artifact Contract (`Schema v1.0`):**
   - One-command checkpoint diffing (`manifolddiff diff model_a model_b`), safe-by-default weight loading (`safetensors` + `weights_only=True` + `trust_remote_code=False`), deterministic seeds, SHA-256 manifests, and dual Parquet + JSON + static HTML export.
3. **Zero-Server-Cost, Spike-Proof "Model Geometry Atlas" Web App (`ui/`):**
   - **Two-Tier Progressive Loading:** Tier 0 (`<500 ms` initial render) loads pre-baked `summary.json` + Float32 `mesh.bin` to render the interactive Three.js 3D curvature manifold & CKA-vs-MSA divergence charts with **zero WASM download**. Tier 1 lazy-loads single-threaded **DuckDB-WASM (`eh`/`mvp`)** for interactive SQL eigen-spectrum slicing and a killer **"Drop-Your-Own `.parquet`/`.json` Report"** local browser inspector (100% client-side, zero uploads, $0 server cost).
   - Deployed on **Cloudflare Workers Static Assets** (unlimited bandwidth/requests, 0 dynamic Worker invocations on read path), guaranteeing zero crashes under 50k–200k+ launch-day spikes.
4. **Preemption-Resilient Single-Shot E2E Flagship Study (`scripts/e2e/`):**
   - Generates 5 high-signal flagship studies (Paper Reproduction, Vision ViT vs. ConvNeXt, LLM LoRA Rank Sweep `r=4/16/64`, BF16 vs. NF4/INT4 Quantization Warp, Base vs. Instruct Post-Training Shift) in ≤ 3–4 hrs on a single E2E Spot A100 (~₹240–₹330 incl. 18% GST) protected by a **2-layer termination kill-switch** (`boto3` R2/HF upload → E2E REST API `terminate_node` → `poweroff`).

---

## 4. Complete Project Scope

### 4.1 In Scope (`v0.1.0`)
| Domain | Deliverables Included in `v0.1.0` |
| :--- | :--- |
| **Core Math & Engines** | Engine A (Continuous Pullback JVP + Hutchinson), Engine B (Fisher-Rao Statistical Pullback + Embedding-Tangent), 3-Tier AD Dispatcher, `ReferencePyTorchBackend` (CPU/MPS/CUDA), Vocabulary-Chunked Fused `@triton.jit` Fisher-Rao Kernel (CUDA), `float64` SPD Solver with scale-preserving Tikhonov damping, CKA/RSA/AIRM/Log-Euclidean/Bures-Wasserstein baselines |
| **CLI & Python SDK** | `manifolddiff diff`, `inspect`, `atlas build`, `export`, `verify-env`; typed public Python API (`diff_models`, `compute_msa`, `export_report`); Parquet Schema v1.0 + JSON + self-contained HTML report; `safetensors` / `weights_only=True` secure defaults |
| **Flagship Atlas Datasets** | 5 reproducible studies executed on local M5 + single E2E Spot A100 batch: (1) Rich-vs-Lazy & RNN-vs-S4D paper reproduction, (2) Vision ViT vs. ConvNeXt (DINOv3 if authed / DINOv2 ungated fallback), (3) Qwen2.5-3B LoRA rank sweep (`r=4,16,64`), (4) BF16 vs. NF4/INT4 quantization warp, (5) Base vs. Instruct alignment shift |
| **Web Application ("Model Geometry Atlas")** | Vite + React + TS + Tailwind + Three.js 3D Curvature & Eigen-Spectrum Observatory, Two-Tier Progressive Loader, Lazy DuckDB-WASM SQL Explorer, 100% Client-Side Drop-Your-Own `.parquet`/`.json` Report Viewer, 2D SVG/Canvas WebGL2 fallback, Cloudflare Workers Static Assets deployment + `_headers` |
| **Optional Edge API** | Strictly opt-in community manifest submission Worker (Hono + Zod + Upstash 1-cmd fixed-window rate limit + D1) with clean `HTTP 429` degraded-mode banner that never touches the read path |
| **Engineering & Security** | Strict `ruff` + `pyright` + `pytest` + `tsc`, Semgrep + `ast-grep` + supply-chain lockfile audit, GitHub Actions CI + PyPI OIDC Trusted Publishing + GHCR Docker + Wrangler deploy, Apache-2.0, `SECURITY.md`, `CONTRIBUTING.md`, `CITATION.cff` |
| **Marketing & Portfolio** | Launch-ready README + Mermaid architecture + 30s demo video, X thread, LinkedIn deep dive, `Show HN` + Reddit posts, Hugging Face dataset card, respectful outreach to `arXiv:2603.28764` authors, portfolio case-study page |

### 4.2 Explicitly Out of Scope / Non-Goals (`v0.1.0`)
- **No live server-side GPU inference** hosted for arbitrary user model uploads (cost & DoS hazard; users run the local/Colab CLI and drop `.parquet`/`.json` into the browser Atlas).
- **No multi-node distributed tensor-parallelism** (`FSDP`/`Megatron`) in `v0.1.0` — target single-GPU (≤80 GB VRAM) and Apple Silicon MPS/CPU workflows (`v0.2.0` roadmap).
- **No custom `nvcc` C++/CUDA compilation for `mamba-ssm`** — use pure-PyTorch S4D/LRU state-space models for continuous RNN-vs-SSM reproduction to avoid Spot wheel-build failures.
- **No user accounts, OAuth login, or PII database** — zero authentication surface, zero GDPR/PII compliance burden.
- **No training-loop regularizer (`MSA-Loss`)** in `v0.1.0` — `v0.1.0` is strictly diagnostic/diffing (`v0.2.0` candidate).

---

## 5. Approval & Next-Step Gate

> [!IMPORTANT]
> **Ready for Phase 0 Execution once you approve this planning pack.**  
> To unblock Phase 0 cleanly, please reply confirming:
> 1. **Approval** of the 7-document `ManifoldDiff` planning suite (or any tweaks you want first).
> 2. **1-line description of `DASV`** and public URL of `loraspec` (for portfolio cross-linking in the BRD & README).
> 3. **Approximate E2E Networks INR credit balance** & whether Spot A100/H100 + API termination are enabled.
> 4. **Hosting & DINOv3 preferences:** `manifolddiff.workers.dev` vs. custom domain (e.g., `manifolddiff.dev`), and whether you will accept Meta's gated DINOv3 license on HF (or use 100% ungated DINOv2 + ConvNeXt).
