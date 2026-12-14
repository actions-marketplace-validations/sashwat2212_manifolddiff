# Functional Requirements (FRD) & Non-Functional Requirements (NFRs) — `ManifoldDiff`

> **Document ID:** `MDIFF-FRD-002` | **Version:** `1.0` | **Status:** Draft for Approval  
> **Parent Index:** [00_master_charter_and_scope.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/00_master_charter_and_scope.md)

---

## Part A — Functional Requirements (`FR-001` to `FR-038`)

### 1. Engine A — Continuous Riemannian Pullback (`manifolddiff.engines.continuous`)
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-001** | **Exact Continuous Pullback Metric:** Compute local pullback metric tensor $G_\varphi(p) = J_\varphi(p)^\top J_\varphi(p) \in \mathbb{R}^{k \times k}$ over a continuous tangent subspace $V_p \in \mathbb{R}^{d_{\text{in}} \times k}$ at sampled input/latent points $p \in \mathcal{M}$. | Exact analytical match (`atol=1e-6`) on linear, quadratic, and orthogonal-isometry synthetic maps ($d_{\text{SR}} = 0$ under exact isometry and positive scalar rescaling $c \cdot \varphi$). |
| **FR-002** | **Orthogonal Tangent Basis Construction:** Construct orthonormal local tangent bases $V_p$ via (a) random Gaussian QR orthonormalization, (b) local data-manifold PCA/k-NN tangent estimation, or (c) user-supplied basis vectors. | Verified $V_p^\top V_p = I_k$ (`atol=1e-6`); deterministic under fixed `seed`. |
| **FR-003** | **Hutchinson / Random-Projection Scaling:** Support configurable tangent probe count `k` (default `32`, configurable `4..128`) and multi-probe batching so high-dimensional vision inputs (e.g., `224x224x3` ViT/ConvNeXt) fit within ≤16 GB RAM/VRAM. | Runs `dinov2-base` vs. `convnext-base-224` on Apple M5 16 GB (MPS/CPU) and A100 without OOM. |
| **FR-004** | **Layer-Hook Extraction:** Register forward hooks on user-selected or auto-discovered transformer/conv/SSM blocks without mutating model weights or leaving dangling hooks on exception. | Context-manager cleanup verified; `len(module._forward_hooks) == 0` after normal exit or raised error. |
| **FR-005** | **Continuous Dynamics Support (RNN vs. S4D/SSM):** Extract pullback metrics over continuous sequence inputs $x(t) \in \mathbb{R}^{T \times d}$ to reproduce `arXiv:2603.28764`'s RNN-vs-SSM separation using pure-PyTorch GRU and S4D/LRU models. | Reproduces statistically significant separation between RNN and Linear SSM pullback geometry while CKA remains high. |

### 2. Engine B — Statistical Manifold & Embedding-Tangent Mode (`manifolddiff.engines.statistical`)
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-006** | **Fisher-Rao Statistical Pullback (LLMs):** Compute exact Fisher-Rao pullback metric over output next-token probability distributions $p(w \mid x) = \text{softmax}(z)$: $G_{\text{FR}}(x) = \sum_{w=1}^{V} p_w (\Delta z_w - \mu)(\Delta z_w - \mu)^\top$ where $\mu = \sum_w p_w \Delta z_w$. | Matches explicit analytical dense Jacobian Fisher information matrix on toy vocab ($V=512, k=16$) within `atol=1e-5` (FP32) / `1e-4` (BF16 inputs, FP32 accum). |
| **FR-007** | **3-Tier Differentiation Dispatcher:** Automatically select the safest accurate tangent backend per model/layer: (1) `ExactDualJVPBackend` (`forward_ad.dual_level()` + `sdpa_kernel(SDPBackend.MATH)` for `seq_len <= 512`), (2) `LocalVJPBackend` (when output dim `< k`), (3) `CentralFDBackend` ($\frac{\varphi(x+hv)-\varphi(x-hv)}{2h}$ with RMS-scaled $h = 10^{-3} \cdot \text{rms}(x)$) for FlashAttention-2, INT4/NF4 (`bitsandbytes`), AWQ, GPTQ, or non-differentiable custom CUDA ops. | Auto-dispatcher never crashes with `NotImplementedError` on SDPA FlashAttention or `bitsandbytes` NF4; logs chosen backend in provenance header. |
| **FR-008** | **Central-FD Step-Size Convergence Audit:** When `CentralFDBackend` runs, optionally validate $h$ vs. $h/2$ on a calibration subset and emit a `fd_rel_error` warning if relative drift exceeds `5%`. | Unit test verifies warning fires on artificially stiff/noisy non-smooth activation and passes cleanly on smooth GeLU/SiLU. |
| **FR-009** | **Vocabulary-Chunked Fused Triton Kernel (CUDA):** Implement `@triton.jit` kernel tiling vocabulary into `BLOCK_V` chunks (never materializing $\Delta Z \in \mathbb{R}^{B \times V \times k}$ in HBM) to fuse matmul-tile → online log-sum-exp softmax → weighted mean $\mu$ → FP32 $k \times k$ Fisher-Rao outer-product accumulation. | Peak extra HBM `<15 MB` at $V=128{,}000, k=64$; numerical parity vs. `ReferencePyTorchBackend` within `atol=1e-4, rtol=1e-4`; ≥2.5× speedup vs. PyTorch eager on A100. |
| **FR-010** | **Cross-Platform Reference PyTorch Backend:** Provide chunked pure-PyTorch `ReferencePyTorchBackend` running identically on CPU, Apple MPS, and CUDA when Triton is unavailable or `--backend torch` is forced. | 100% test pass on macOS Apple M5 MPS/CPU and Linux CPU CI without CUDA/Triton installed. |
| **FR-011** | **PEFT / LoRA & Quantized Adapter Loading:** Support diffing `(base_model, base_model + LoRA_adapter)` without duplicating base weights in memory where feasible, and diffing `(BF16, NF4/INT4)` checkpoints cleanly. | Verified end-to-end on `Qwen2.5-3B` LoRA rank sweep (`r=4, 16, 64`) and BF16 vs. NF4. |

### 3. SPD Geometry Solver & Representation Baselines (`manifolddiff.metrics`)
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-012** | **Spectral-Ratio Pseudodistance ($d_{\text{SR}}$) & MSA:** Compute $d_{\text{SR}}(A, B) = 1 - \sqrt{\lambda_{\min}(A, B) / \lambda_{\max}(A, B)} \in [0, 1]$ from generalized eigenvalues of $A v = \lambda B v$, and integrate across calibration samples for global `msa_distance` and `msa_similarity = 1 - msa_distance`. | Satisfies symmetry $d_{\text{SR}}(A,B)=d_{\text{SR}}(B,A)$, identity $d_{\text{SR}}(A,A)=0$, conformal invariance $d_{\text{SR}}(cA, B)=d_{\text{SR}}(A,B)$ for $c>0$, and strict range $[0, 1]$. |
| **FR-013** | **Hilbert Projective Metric ($d_{\text{H}}$) & Local Curvature Telemetry:** Emit `hilbert_distance` $=\ln(\lambda_{\max}/\lambda_{\min})$, condition number $\kappa(G)$, log-volume $\log\det(G)$, effective rank (participation ratio), and top-$m$ generalized eigenvalues per layer/sample. | Verified mathematically against `scipy.linalg.eigh(A, B)` in `float64`. |
| **FR-014** | **Scale-Preserving Tikhonov Damping & Cholesky/Eigh Fallback:** Regularize near-singular $G$ in `float64` via $G_\varepsilon = G + \varepsilon \frac{\text{tr}(G)}{k} I_k$ (default $\varepsilon = 10^{-5}$); attempt Cholesky whitening first and fall back gracefully to symmetric `eigh` floor clamping if non-PD. | Zero `LinAlgError` or `NaN`/`Inf` outputs on rank-deficient synthetic matrices (rank $1$ in $k=32$). |
| **FR-015** | **Baseline Representation Similarity Metrics:** Compute **Linear CKA**, **RBF CKA**, **RSA (Spearman/Pearson)**, **AIRM** (Affine-Invariant Riemannian Metric), **Log-Euclidean**, and **Bures-Wasserstein** distances on the exact same calibration batch. | Produces the headline **CKA-vs-MSA Divergence Gap** (`cka_linear - msa_similarity`) per layer with verified ground-truth unit tests. |
| **FR-016** | **Bootstrap Confidence Intervals:** Compute deterministic bootstrap 95% confidence intervals (`msa_ci_low`, `msa_ci_high`) across calibration samples per layer. | Reproducible under fixed seed; CI shrinks monotonically with sample count $N$. |

### 4. CLI, Python SDK & Artifact Export (`manifolddiff.cli`, `manifolddiff.io`)
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-017** | **`manifolddiff diff` Command:** Run full geometric diff between two local paths or HF repo IDs (`--engine auto|continuous|statistical`, `--layers`, `--probes k`, `--samples n`, `--seed`, `--damping`, `--baselines all|cka|none`, `--out`). | Exits `0` on success, non-zero with structured error codes on invalid config; writes validated Parquet + JSON summary + optional HTML. |
| **FR-018** | **`manifolddiff inspect` Command:** Print a concise terminal Rich table comparing layerwise `msa_similarity`, `msa_distance`, `cka_linear`, `divergence_gap`, `hilbert_distance`, and top distorted layers from any saved `.parquet` / `.json` report. | Renders cleanly in 80-col terminals and supports `--json` for CI scripting. |
| **FR-019** | **`manifolddiff atlas build` Command:** Compile one or more diff reports into a static-web-ready Atlas bundle (`manifest.json`, Tier-0 `summary.json`, Float32 `mesh.bin`, uncompressed `layers.parquet` / `samples.parquet`, SHA-256 checksums). | Enforces every output file `<25 MiB` (Cloudflare Workers Static Assets cap) and fails build loudly if exceeded. |
| **FR-020** | **`manifolddiff verify-env` Command:** Inspect Python, PyTorch, CUDA/MPS, Triton, `bitsandbytes`, and SDPA capabilities and report which engines/backends are active. | Works on CPU-only, MPS, and CUDA hosts in `<2 s`. |
| **FR-021** | **CI Regression Exit Gate (`--fail-on-msa-distance`):** Allow CI pipelines to fail with exit code `2` if any monitored layer exceeds a user-defined `msa_distance` or `divergence_gap` threshold. | Enables `manifolddiff` as a real PR/release gate for quantized/LoRA checkpoints. |
| **FR-022** | **Strict Safe Loading by Default (`sharp-edges`):** Default to `safetensors` (`use_safetensors=True`), `torch.load(..., weights_only=True)`, and `trust_remote_code=False`. Require explicit `--allow-unsafe-pickle` or `--trust-remote-code` flags (emitting prominent warnings) to override. | Automated security test confirms pickle `.bin`/`.pt` and `trust_remote_code` are blocked by default. |
| **FR-023** | **Self-Contained Static HTML Export (`--format html`):** Export a single zero-dependency HTML summary report for sharing internally in Slack/PRs without hosting anything. | Opens cleanly via `file://` with zero external CDN requests required. |
| **FR-024** | **Artifact Provenance Schema v1.0:** Embed immutable metadata in every Parquet/JSON artifact: `schema_version`, `manifolddiff_version`, `git_sha`, `pytorch_version`, `triton_version`, `device`, `dtype`, `seed`, `engine`, `ad_backend`, `damping_eps`, `probe_count`, `sample_count`, `model_a_id/revision/sha256`, `model_b_id/revision/sha256`, `created_at_utc`. | Validated by Pydantic v2 strict schema on both write and read. |

### 5. Interactive 3D "Model Geometry Atlas" Web App (`ui/`)
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-025** | **Study Selector & Flagship Showcase:** Allow visitors to switch effortlessly across all 5 precomputed NeurIPS 2026 flagship studies with concise paper/methodology context cards. | Zero-latency switching from cached static JSON/binary assets. |
| **FR-026** | **Two-Tier Progressive Loader:** Render full 3D manifold + layerwise CKA-vs-MSA divergence charts immediately from Tier-0 `summary.json` (`<150 KB`) + `mesh.bin` without downloading DuckDB-WASM. | Verified in Chrome DevTools Network tab: `0` `.wasm` requests on initial page load. |
| **FR-027** | **Interactive Three.js 3D Geometry Manifold Viewer:** Render interactive 3D representation of layer-depth × local curvature/anisotropy × MSA distortion with orbit/zoom, layer scrubber, hover tooltips, and CKA-vs-MSA toggle mode. | Smooth interaction; supports resetting camera and sharing deep-link URL state (e.g., `/atlas/qwen3b-nf4?layer=18`). |
| **FR-028** | **CKA-vs-MSA Divergence Dashboard:** Display synchronized 2D charts comparing Layerwise `cka_linear` vs. `msa_similarity`, `hilbert_distance`, generalized eigenvalue spectrum ($\lambda_1 \dots \lambda_k$), and bootstrap 95% CIs. | Clicking any layer on the 2D chart highlights and focuses the corresponding slice in the 3D manifold and vice versa. |
| **FR-029** | **Lazy DuckDB-WASM SQL & Eigen-Spectrum Explorer:** On clicking "Deep Slice / SQL Explorer", lazily initialize single-threaded DuckDB-WASM (`eh`/`mvp`) with explicit `memory_limit`, query static `.parquet` shards via HTTP Range requests, and provide pre-built + custom read-only SQL queries. | Works without COOP/COEP headers; executes filtered queries across sample-level rows cleanly on desktop and mobile. |
| **FR-030** | **100% Client-Side "Drop-Your-Own-Report" Inspector:** Provide a drag-and-drop / file-picker zone where users load their own local `manifolddiff` `.parquet` or `.json` report directly into browser memory (validated against Schema v1.0) and explore it in the exact same 3D Atlas UI with zero network upload. | Verified with Chrome DevTools Offline Mode enabled: local `.parquet`/`.json` loads and renders 100% offline. |
| **FR-031** | **WebGL2 Graceful Fallback:** Automatically detect missing/disabled WebGL2 context and render an interactive 2D SVG/Canvas Layerwise Divergence Heatmap + Eigenvalue Spectrum view with a clean informational banner. | Verified in headless browser with `--disable-webgl`. |
| **FR-032** | **Deep-Linkable Permalinks & Embeddable Share Cards:** Sync selected study, layer, and metric mode to URL query params + provide "Copy Permalink" and "Download PNG/SVG Chart" actions for social/paper sharing. | Refreshing any deep link `/atlas/<study>?layer=12&metric=msa` loads cleanly via Cloudflare SPA fallback (`not_found_handling`). |
| **FR-033** | **Optional Community Submission Endpoint (`edge/`):** Strictly opt-in "Submit Benchmark Manifest" drawer calling Cloudflare Worker API (`POST /api/v1/submissions`, Zod-validated metadata-only JSON pointing to a public HF/GitHub report URL, rate-limited by Upstash 1-cmd fixed window, stored in D1). | If Worker returns `HTTP 429` or is disabled, UI shows a non-blocking degraded notice while 100% of Atlas features continue unaffected. |

### 6. E2E Batch Orchestration & Reproducibility (`scripts/e2e/`)
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-034** | **1% Local Dry-Run Mode (`--dry-run`):** Execute the exact E2E batch script on tiny synthetic/1-sample inputs locally on Apple M5 before spinning up any paid GPU. | Verifies end-to-end pipeline, Parquet schema, and R2/HF dry upload before spending ₹1. |
| **FR-035** | **Per-Study Checkpoint & Resume:** Persist each completed study immediately via pure-Python `boto3` (R2 S3 API) and `huggingface_hub` so Spot preemption never loses completed work. | Simulated `SIGTERM` mid-study cleanly resumes at the next uncompleted study on restart. |
| **FR-036** | **2-Layer E2E Termination Kill-Switch:** On script exit (`EXIT`, `ERR`, `SIGTERM`), flush logs/artifacts → call E2E REST API `terminate_node` with exponential backoff → fall back to `sudo poweroff`. | Verified against mock E2E HTTP server in unit tests; zero dependency on missing `e2ectl`/`rclone` binaries. |
| **FR-037** | **Deterministic Manifest Checksums:** Generate `SHA256SUMS.txt` and `manifest.json` linking every published Parquet/mesh/JSON file to its exact git commit and model revision. | `sha256sum -c SHA256SUMS.txt` passes cleanly in CI. |
| **FR-038** | **Paper Ground-Truth Reproduction Suite:** Include a standalone `scripts/reproduce_paper.py` script verifying `arXiv:2603.28764` core invariance properties (conformal scaling, orthogonal rotation, rich vs. lazy regime, RNN vs. S4D separation). | Runs on CPU/MPS in `<5 min` and outputs Markdown table embedded in `README.md`. |

---

## Part B — Non-Functional Requirements (`NFR-001` to `NFR-024`)

### 1. Numerical Correctness & Scientific Rigor
- **NFR-001 (Precision):** All SPD eigenvalue decompositions, Cholesky whitenings, and metric reductions MUST execute in `torch.float64` (never `float16`/`bfloat16`).
- **NFR-002 (Kernel Parity):** Triton CUDA Fisher-Rao kernel MUST match `ReferencePyTorchBackend` within `atol=1e-4, rtol=1e-4` across vocab sizes `1k..128k`, probe counts `4..64`, and non-power-of-two batch/vocab shapes (masked boundary tiles).
- **NFR-003 (Determinism):** Repeated runs with identical `--seed`, hardware, and model revision MUST produce identical `msa_distance` within `1e-6`.
- **NFR-004 (Mathematical Invariants):** Property-based tests (`hypothesis` or parameterized sweeps) MUST verify symmetry, identity, non-negativity, conformal invariance ($d_{\text{SR}}(cA, B) = d_{\text{SR}}(A, B)$), and $[0, 1]$ boundedness across 100+ random SPD/near-singular matrices.

### 2. Performance, Scalability & Viral Resilience
- **NFR-005 (Viral Spike Survivability):** Live Web URL MUST handle **200+ concurrent RPS / 200,000+ daily visitors** with `0` HTTP `429`/`5xx` errors and `$0` overage charges (verified via `hey -n 10000 -c 200` on staging).
- **NFR-006 (Zero Worker Calls on Read Path):** Initial page load, study switching, 3D exploration, DuckDB-WASM querying, and Drop-Your-Own-Report MUST trigger **0 Cloudflare Worker invocations** and **0 Upstash Redis commands**.
- **NFR-007 (Frontend Web Vitals):** Tier-0 initial render LCP `< 1.5 s` (desktop broadband), `< 2.5 s` (fast 4G); initial JS + Tier-0 payload `< 450 KB` gzipped; Three.js steady interaction `≥ 55 fps` on modern laptops and `≥ 30 fps` on mid-range mobile.
- **NFR-008 (Mobile Memory Safety):** DuckDB-WASM MUST use single-threaded `eh`/`mvp` bundles (no COOP/COEP requirement) with `SET memory_limit = '256MB'` on mobile (`512MB` desktop) to prevent iOS Safari tab OOM kills.
- **NFR-009 (GPU Memory Budget):** Triton chunked Fisher-Rao kernel MUST consume `< 15 MB` auxiliary HBM at $V = 128{,}000, k = 64$, achieving `≥ 2.5×` wall-clock speedup over PyTorch eager on A100.
- **NFR-010 (Asset File Cap Compliance):** Every static asset in `ui/dist/` MUST stay strictly `≤ 20 MiB` (5 MiB safety margin below Cloudflare Workers Static Assets' 25 MiB hard cap) and total files `< 2,000` (vs. 20k limit).

### 3. Security, Privacy & Threat Model
- **NFR-011 (Deserialization Safety — CWE-502):** Default weight loading MUST reject arbitrary pickle execution (`weights_only=True`, `use_safetensors=True`, `trust_remote_code=False`).
- **NFR-012 (Client-Side Privacy Guarantee):** Drop-Your-Own-Report MUST process user files 100% in browser RAM/WASM; zero bytes of user reports may ever leave the browser (`connect-src` CSP verified).
- **NFR-013 (XSS & SQL Injection Hardening):** Strict Content-Security-Policy (`_headers`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, React strict escaping (no `dangerouslySetInnerHTML` on untrusted metadata), and read-only DuckDB-WASM sandbox (local in-memory DB only; optional Worker API uses parameterized D1 prepared statements + Zod strict schemas).
- **NFR-014 (Supply-Chain Security):** GitHub Actions workflows MUST pin third-party actions to full 40-char commit SHAs; PyPI releases MUST use **OIDC Trusted Publishing** (zero long-lived API tokens); `uv.lock` and `package-lock.json` MUST pass `supply-chain-risk-auditor` and `semgrep` with 0 critical/high true positives.
- **NFR-015 (Zero Secret Leakage):** `.env*`, E2E API keys, R2 keys, and `HF_TOKEN` MUST be gitignored, blocked by `token-guard`, and never baked into `ui/dist/` or Parquet provenance headers.

### 4. Engineering Quality, Maintainability & Portability
- **NFR-016 (Strict Typing & Linting):** Python codebase MUST pass `.venv/bin/ruff check .`, `.venv/bin/ruff format --check .`, and `.venv/bin/pyright` (`typeCheckingMode = "strict"`) with **0 errors**. TypeScript UI/Edge MUST pass `tsc --noEmit` (`strict: true`) and ESLint with **0 errors**.
- **NFR-017 (Test Coverage):** Core Python modules (`engines/`, `metrics/`, `io/`) MUST achieve `≥ 85%` line coverage in `pytest`; UI core state/parsers MUST have Vitest unit tests plus `agent-browser` E2E verification.
- **NFR-018 (Python & OS Compatibility):** Pin local dev to Python `3.12` (`.python-version`, already installed via `uv`); support `requires-python = ">=3.11,<3.14"` across Linux (x86_64 CUDA & CPU) and macOS (Apple Silicon MPS & CPU).
- **NFR-019 (Optional Extras Hygiene):** Base `pip install manifolddiff` installs minimal lean deps (`torch`, `numpy`, `scipy`, `pyarrow`, `pydantic`, `typer`, `rich`); heavy extras live in optional groups (`manifolddiff[hf]`, `manifolddiff[triton]`, `manifolddiff[quant]`, `manifolddiff[dev]`).

### 5. Accessibility, Observability & Open-Source Governance
- **NFR-020 (Accessibility — WCAG 2.1 AA):** Full keyboard navigation for study/layer controls, colorblind-safe palettes (Viridis/Cividis/Okabe-Ito — never red/green-only encoding), `≥ 4.5:1` text contrast, ARIA labels on interactive controls, and `prefers-reduced-motion` support disabling auto-rotating 3D camera.
- **NFR-021 (Observability):** CLI emits structured JSON logs when `--log-format json` is set; Web UI uses cookie-less, zero-PII Cloudflare Web Analytics (no tracking banners needed).
- **NFR-022 (License & OSS Community Files):** Repository MUST include `LICENSE` (**Apache-2.0** — enterprise-friendly with explicit patent grant), `README.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff` (citing both `ManifoldDiff` and `arXiv:2603.28764`), and GitHub Issue/PR templates.
- **NFR-023 (Reproducible Container):** Provide multi-stage `Dockerfile` (CPU & CUDA variants) published to GHCR with non-root user and pinned base digest.
- **NFR-024 (Explicit Disambiguation):** Every public package surface (PyPI metadata, GitHub description, README header, Web `<title>` & OpenGraph tags) MUST clearly state *"Python / PyTorch / Triton neural checkpoint geometry diffing"* to prevent confusion with `JuliaManifolds/ManifoldDiff.jl`.
