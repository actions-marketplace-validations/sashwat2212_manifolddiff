# System Architecture & Solution Design — `ManifoldDiff`

> **Document ID:** `MDIFF-ARCH-003` | **Version:** `1.0` | **Status:** Draft for Approval  
> **Parent Index:** [00_master_charter_and_scope.md](00_master_charter_and_scope.md)

---

## 1. High-Level System Architecture (C4 Container View)

`ManifoldDiff` is architected around a strict separation between **(1) Offline/Local Heavy Compute** (Python/PyTorch/Triton CLI & one-time E2E Spot batch), **(2) Immutable Static Distribution** ($0/mo Cloudflare Workers Static Assets + optional R2 CDN cache), and **(3) 100% Client-Side Interactive Analytics** (Three.js + lazy single-threaded DuckDB-WASM).

```mermaid
flowchart TB
    subgraph LocalOrE2E["1. Compute Plane — Local M5 / User GPU / One-Time E2E Spot A100"]
        CLI["manifolddiff CLI & Python SDK<br/>(Typer + Pydantic v2 + Safe Loader)"]
        EngA["Engine A: Continuous Pullback<br/>(Exact JVP + Hutchinson QR)"]
        EngB["Engine B: Statistical / Embedding Mode<br/>(3-Tier AD Dispatcher + Chunked Triton Fisher-Rao)"]
        SPD["SPD Geometry & Baselines (float64)<br/>d_SR · MSA · Hilbert · CKA · RSA · AIRM · Bures-W"]
        Builder["Atlas Static Bundle Builder<br/>summary.json · mesh.bin · layers.parquet · SHA256SUMS"]
    end

    subgraph EdgeRead["2. Unlimited $0 Read Plane (0 Workers · 0 Redis · $0 Egress)"]
        CFStatic["Cloudflare Workers Static Assets<br/>Unlimited Reqs & Bandwidth · SPA Fallback · _headers"]
        R2["Cloudflare R2 + HF Datasets<br/>Preemption Checkpoints & Optional >25 MiB Overflow"]
    end

    subgraph Browser["3. Client Plane — Visitor Browser (Desktop & Mobile)"]
        Tier0["Tier 0 Instant Loader (<500ms)<br/>summary.json + mesh.bin → Three.js 3D Atlas & Charts"]
        Tier1["Tier 1 Lazy Analytics<br/>DuckDB-WASM (eh/mvp, capped RAM) + HTTP Range Parquet"]
        DropZone["Drop-Your-Own-Report Inspector<br/>100% Local RAM / Offline — Zero Upload"]
        Fallback2D["WebGL2-Unavailable Fallback<br/>2D SVG/Canvas Heatmap & Spectrum"]
    end

    subgraph OptionalWrite["4. Opt-In Write Plane (Graceful Degrade on HTTP 429)"]
        Worker["CF Worker API (Hono + Zod)<br/>POST /api/v1/submissions"]
        Upstash["Upstash Redis Free (1-cmd INCR)"]
        D1["Cloudflare D1 SQLite"]
    end

    CLI --> EngA
    CLI --> EngB
    EngA --> SPD
    EngB --> SPD
    SPD --> Builder
    Builder -->|Wrangler Deploy via GH Actions| CFStatic
    Builder -->|boto3 S3 API + HF Hub| R2
    CFStatic -->|Immutable Cached Read| Tier0
    CFStatic -->|Uncompressed Parquet Range Read| Tier1
    R2 -.->|Optional Overflow / Archive| Tier1
    Tier0 -.->|No WebGL2| Fallback2D
    DropZone --> Tier1
    Tier0 -.->|Opt-In Submit Only| Worker
    Worker --> Upstash
    Worker --> D1
```

---

## 2. Mathematical Specification (`arXiv:2603.28764`)

> **Phase 0 Mandatory Verification Check:** Before writing unit test oracles in Phase 1, fetch `https://arxiv.org/html/2603.28764` via `context-mode` to confirm every constant and diffusion/score-manifold equation verbatim.

### 2.1 Engine A — Continuous Riemannian Pullback Metric
Given a smooth representation map $\varphi : \mathcal{M} \to \mathbb{R}^{d_{\text{out}}}$ evaluated at point $p \in \mathcal{M}$ and an orthonormal local tangent basis $V_p \in \mathbb{R}^{d_{\text{in}} \times k}$ ($V_p^\top V_p = I_k$), the projected Jacobian is:
$$J_{\varphi, V}(p) = \left[ \mathrm{JVP}(\varphi, p, v_1), \dots, \mathrm{JVP}(\varphi, p, v_k) \right] \in \mathbb{R}^{d_{\text{out}} \times k}$$
The local Riemannian pullback metric tensor is the symmetric positive semi-definite (SPSD) $k \times k$ Gram matrix:
$$G_\varphi(p) = J_{\varphi, V}(p)^\top J_{\varphi, V}(p) \in \mathbb{S}_+^k$$

### 2.2 Engine B — Statistical Manifold (Fisher-Rao) Pullback for LLMs & LoRAs
Because token IDs are discrete, naive $\partial h / \partial x_{\text{token}}$ is mathematically ill-defined. For autoregressive language models, Engine B evaluates representations over the continuous embedding / residual-stream tangent space $V_p \in \mathbb{R}^{d_{\text{model}} \times k}$ and pulls back the **Fisher-Rao metric** from the next-token categorical probability simplex $\Delta^{V-1}$:

Let $z = W_{\text{lm}} h \in \mathbb{R}^V$ be output logits, $p = \text{softmax}(z)$, and $\Delta Z = W_{\text{lm}} \Delta H \in \mathbb{R}^{V \times k}$ be the $k$ logit tangent vectors induced by hidden-state tangents $\Delta H \in \mathbb{R}^{d_{\text{model}} \times k}$. Since $\frac{\partial \log p_w}{\partial \theta} = \Delta z_w - \mu$ where $\mu = \sum_{w=1}^{V} p_w \Delta z_w \in \mathbb{R}^k$, the exact Fisher-Rao pullback metric is the probability-weighted logit-tangent covariance:
$$G_{\text{FR}}(h) = \sum_{w=1}^{V} p_w (\Delta z_w - \mu)(\Delta z_w - \mu)^\top = \left(\sum_{w=1}^{V} p_w \Delta z_w \Delta z_w^\top\right) - \mu \mu^\top \in \mathbb{S}_+^k$$

### 2.3 Scale-Preserving Tikhonov Regularization & Generalized Eigenproblem (`float64`)
Real neural layers are frequently rank-deficient on a finite probe subspace. To guarantee strict positive definiteness without distorting global scale:
$$G_\varepsilon = G + \varepsilon \cdot \frac{\text{tr}(G)}{k} I_k, \qquad \varepsilon = 10^{-5} \text{ (default, configurable)}$$
*(If $\text{tr}(G) < 10^{-15}$, emit `degenerate_layer=True` flag instead of dividing by zero.)*

Given regularized pair $(A, B) = (G_{\varphi_1, \varepsilon}(p), G_{\varphi_2, \varepsilon}(p))$ in `float64`:
1. Attempt Cholesky factorization $B = L L^\top$, solve symmetric eigenproblem $L^{-1} A L^{-\top} u = \lambda u$ via `torch.linalg.eigvalsh`.
2. If Cholesky fails (ill-conditioned input), fall back to symmetric eigendecomposition $B = Q \Lambda_B Q^\top$, clamp $\tilde{\Lambda}_B = \max(\Lambda_B, 10^{-12} \lambda_{\max}(B))$, form $B^{-1/2} = Q \tilde{\Lambda}_B^{-1/2} Q^\top$, and compute eigenvalues of $B^{-1/2} A B^{-1/2}$.

### 2.4 Metric Definitions & Explicit Polarity Contract
From the generalized eigenvalues $0 < \lambda_{\min} = \lambda_1 \le \dots \le \lambda_k = \lambda_{\max}$:

| Metric Name (Schema Column) | Mathematical Definition | Range | Polarity | Invariance |
| :--- | :--- | :---: | :---: | :--- |
| **`msa_distance`** ($d_{\text{SR}}$) | $1 - \sqrt{\lambda_{\min} / \lambda_{\max}}$ | $[0, 1]$ | **Lower = more similar** (`0` identical) | Scale & local conformal invariant, symmetric |
| **`msa_similarity`** | $1 - d_{\text{SR}} = \sqrt{\lambda_{\min} / \lambda_{\max}}$ | $[0, 1]$ | **Higher = more similar** (`1` identical) | Direct comparison axis vs. CKA / RSA |
| **`hilbert_distance`** ($d_{\text{H}}$) | $\ln(\lambda_{\max} / \lambda_{\min})$ | $[0, \infty)$ | Lower = more similar | Unbounded projective metric |
| **`cka_linear` / `cka_rbf`** | $\text{HSIC}(K, L) / \sqrt{\text{HSIC}(K, K)\text{HSIC}(L, L)}$ | $[0, 1]$ | Higher = more similar | Extrinsic orthogonal + isotropic scaling |
| **`divergence_gap`** | $\text{cka\_linear} - \text{msa\_similarity}$ | $[-1, 1]$ | **Positive = CKA blind spot** | Headline diagnostic signal |
| **`airm_distance`** | $\sqrt{\sum_i (\ln \lambda_i)^2}$ | $[0, \infty)$ | Lower = more similar | Affine-invariant Riemannian baseline |
| **`log_euclidean_distance`** | $\|\log(A) - \log(B)\|_F$ | $[0, \infty)$ | Lower = more similar | Log-Euclidean SPD baseline |
| **`bures_wasserstein_distance`** | $\sqrt{\text{tr}(A) + \text{tr}(B) - 2\text{tr}((A^{1/2} B A^{1/2})^{1/2})}$ | $[0, \infty)$ | Lower = more similar | Optimal-transport SPD baseline |

Global Metric Similarity Analysis integrates over calibration samples $p_1, \dots, p_N$:
$$\text{MSA}(M_1, M_2) = \frac{1}{N} \sum_{i=1}^{N} d_{\text{SR}}\!\left(G_{\varphi_1}(p_i), G_{\varphi_2}(p_i)\right)$$

---

## 3. Low-Level Compute Design: 3-Tier AD Dispatcher & Chunked Triton Kernel

### 3.1 3-Tier Differentiation Dispatcher (`manifolddiff.engines.dispatcher`)
Addresses verified PyTorch/HF failure modes (`torch.func.jvp` crashes on FlashAttention/MemEfficient SDPA; `vmap` breaks on dynamic HF control flow; INT4/NF4 lacks forward AD).

```mermaid
flowchart LR
    Input["Model Layer + Tangent Probes V (d x k)"] --> Q1{"Quantized (NF4/INT4/AWQ)<br/>or Custom Non-AD Op?"}
    Q1 -->|Yes| T3["Tier 3: CentralFDBackend<br/>(f(x+hv) - f(x-hv)) / 2h<br/>RMS-scaled h + h vs h/2 Audit"]
    Q1 -->|No| Q2{"seq_len <= 512 AND<br/>d_out >= k?"}
    Q2 -->|Yes| T1["Tier 1: ExactDualJVPBackend<br/>sdpa_kernel(SDPBackend.MATH)<br/>+ forward_ad.dual_level()"]
    Q2 -->|No| Q3{"d_out < k?"}
    Q3 -->|Yes| T2["Tier 2: LocalVJPBackend<br/>Reverse-Mode VJP (FlashAttn Safe)"]
    Q3 -->|No| T3
```

### 3.2 Vocabulary-Chunked Fused `@triton.jit` Fisher-Rao Kernel
**Problem Solved:** For $V = 128{,}000, k = 64, B = 16$, materializing $\Delta Z = W_{\text{lm}} \Delta H \in \mathbb{R}^{B \times V \times k}$ in FP32 consumes **524 MB HBM per step** and becomes memory-bandwidth bound.

**Algorithm (2-Pass Tiled Vocabulary Streaming — `<15 MB` Peak Auxiliary HBM):**
- Inputs: Hidden state $h \in \mathbb{R}^{B \times d}$, hidden tangents $\Delta H \in \mathbb{R}^{B \times d \times k}$, unembedding matrix $W_{\text{lm}} \in \mathbb{R}^{V \times d}$.
- Partition vocabulary $V$ into tiles of size `BLOCK_V = 4096` (masked safely at $V \bmod \text{BLOCK\_V} \neq 0$).
- **Pass 1 (Tile Matmul + Online Log-Sum-Exp + Accumulators):**
  - Per tile $V_b$: compute local logits $z_b = h W_{\text{lm}}[V_b]^\top \in \mathbb{R}^{B \times \text{BLOCK\_V}}$ and local logit tangents $\Delta Z_b = \Delta H W_{\text{lm}}[V_b]^\top \in \mathbb{R}^{B \times \text{BLOCK\_V} \times k}$ using fast Tensor Core GEMM (or fused Triton matmul).
  - Fused `@triton.jit` online reduction maintains in FP32 registers/SRAM:
    - Running max $m$, running partition sum $\ell = \sum e^{z - m}$,
    - Running unnormalized weighted mean $\tilde{\mu} = \sum e^{z - m} \Delta z \in \mathbb{R}^{B \times k}$,
    - Running unnormalized second moment $\tilde{S} = \sum e^{z - m} \Delta z \Delta z^\top \in \mathbb{R}^{B \times k \times k}$,
    - Rescaling prior accumulators cleanly by $\alpha = \exp(m_{\text{old}} - m_{\text{new}})$ on every tile update (`tl.exp` in FP32).
- **Final Epilogue (FP32 → FP64):**
  - $\mu = \tilde{\mu} / \ell$, $G_{\text{FR}} = (\tilde{S} / \ell) - \mu \mu^\top$, symmetrize $\frac{1}{2}(G_{\text{FR}} + G_{\text{FR}}^\top)$, cast to `float64`.
- **Cross-Platform Parity:** `ReferencePyTorchBackend` executes the exact same tiled chunk loop in pure PyTorch on CPU/MPS/CUDA; unit tests assert `torch.allclose(triton_out, ref_out, atol=1e-4, rtol=1e-4)`.

---

## 4. Data Contracts: Artifact Schema v1.0 & CLI / SDK Interface

### 4.1 Directory Layout of an Exported Atlas Study Bundle (`ui/public/data/<study_id>/`)
```text
<study_id>/
├── summary.json          # Tier-0 instant load (<150 KB): provenance + layer aggregates + top-k highlights
├── mesh.bin              # Tier-0 Float32 packed binary buffers for Three.js 3D curvature surface (<500 KB)
├── layers.parquet        # Uncompressed Parquet (<5 MB): per-layer metrics, CIs, eigen-spectra, baselines
├── samples.parquet       # Uncompressed Parquet (<15 MB): per-sample x per-layer rows for DuckDB-WASM SQL
└── SHA256SUMS.txt        # Cryptographic integrity manifest
```
> **Parquet Compression Rule:** Write web-served `.parquet` files with `compression="NONE"` (or `SNAPPY`) so DuckDB-WASM HTTP Range requests never stall on single-threaded JS/WASM Zstd decompression, while keeping every file strictly `≤ 20 MiB`.

### 4.2 `layers.parquet` Schema (`schema_version = "1.0.0"`)
| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `study_id` | `string` | Unique study slug (e.g., `qwen25-3b-bf16-vs-nf4`) |
| `layer_idx` | `int32` | Monotonic layer index (`0..L-1`) |
| `layer_name` | `string` | Module path (e.g., `model.layers.18`) |
| `msa_distance` | `float64` | Mean $d_{\text{SR}} \in [0, 1]$ across calibration samples |
| `msa_similarity` | `float64` | $1 - \text{msa\_distance} \in [0, 1]$ |
| `msa_ci_low` / `msa_ci_high` | `float64` | 95% bootstrap confidence interval bounds |
| `hilbert_distance` | `float64` | Mean $\ln(\lambda_{\max}/\lambda_{\min})$ |
| `cka_linear` / `cka_rbf` | `float64` | Extrinsic CKA baselines |
| `rsa_spearman` | `float64` | Extrinsic RSA baseline |
| `divergence_gap` | `float64` | `cka_linear - msa_similarity` |
| `airm_distance` / `log_euclid_distance` / `bures_w_distance` | `float64` | SPD geometry baselines |
| `cond_a` / `cond_b` | `float64` | Mean condition number $\kappa(G_A), \kappa(G_B)$ |
| `logdet_a` / `logdet_b` | `float64` | Mean log-volume $\log\det(G_A), \log\det(G_B)$ |
| `eff_rank_a` / `eff_rank_b` | `float64` | Participation ratio effective dimensionality |
| `top_gen_eigvals` | `list<float64>` | Top-16 generalized eigenvalues $\lambda_i(A, B)$ |
| `ad_backend` | `string` | `exact_dual_jvp` / `local_vjp` / `central_fd` |
| `degenerate_flag` | `bool` | `True` if $\text{tr}(G) < 10^{-15}$ on any sample |

### 4.3 CLI & Public Python SDK Contracts
```bash
# 1. Diff two checkpoints (safe defaults: safetensors + weights_only=True + trust_remote_code=False)
manifolddiff diff Qwen/Qwen2.5-3B Qwen/Qwen2.5-3B-Instruct \
  --engine statistical --probes 32 --samples 64 --seed 42 \
  --damping 1e-5 --baselines all --out ./reports/qwen-instruct/

# 2. Diff Base vs LoRA adapter (direct loraspec companion workflow)
manifolddiff diff Qwen/Qwen2.5-3B ./adapters/qwen3b-lora-r16 \
  --lora-b --engine statistical --fail-on-msa-distance 0.45

# 3. Inspect saved report in terminal or CI JSON
manifolddiff inspect ./reports/qwen-instruct/layers.parquet --top 5

# 4. Compile static-web Atlas bundle (enforces <20 MiB per file + SHA256SUMS)
manifolddiff atlas build ./reports/* --out ./ui/public/data/

# 5. Verify local environment (PyTorch, CUDA/MPS, Triton, SDPA)
manifolddiff verify-env
```

```python
from manifolddiff import DiffConfig, diff_models

report = diff_models(
    model_a="Qwen/Qwen2.5-3B",
    model_b="Qwen/Qwen2.5-3B-Instruct",
    config=DiffConfig(engine="statistical", probes=32, samples=64, seed=42),
)
print(report.summary_table())
report.export("./reports/qwen-instruct", formats=("parquet", "json", "html"))
```

---

## 5. Frontend UI/UX Architecture ("The Model Geometry Atlas")

### 5.1 Screen Architecture & User Flow
1. **Hero Strip (Zero-Scroll Value Proof):** Title + `ManifoldDiff (Python/PyTorch/Triton)` subtitle + one-line NeurIPS 2026 Best Paper context + 5 clickable Study Pills (`Paper Repro`, `Vision ViT vs ConvNeXt`, `LoRA Rank Sweep`, `BF16 vs NF4 Quant`, `Base vs Instruct`) + **"Drop Your Own `.parquet`/`.json`"** CTA button.
2. **Primary Split Canvas (Tier-0 Instant `<500 ms`):**
   - **Left (60%): Interactive 3D Geometry Manifold (Three.js / R3F):** Displays layer depth ($X$), tangent eigen-direction ($Y$), and local curvature distortion / $d_{\text{SR}}$ elevation ($Z$) colored with colorblind-safe Viridis/Cividis palette. Toggle smoothly between **"What CKA Sees (Flat/Green)"** and **"What MSA Sees (Intrinsic Geometry Warp)"** — creating an unforgettable 5-second visual hook for LinkedIn/X demo videos!
   - **Right (40%): Synchronized Layerwise Telemetry:** Dual-axis CKA-vs-MSA chart with 95% CI ribbon, Divergence Gap bar highlights, Generalized Eigenvalue Spectrum ($\lambda_1 \dots \lambda_k$), and Provenance Badge (exact seed, AD backend, damping $\varepsilon$, commit SHA).
3. **Expandable Deep-Dive Drawer (Tier-1 Lazy DuckDB-WASM):**
   - Only loads DuckDB-WASM (`eh` single-threaded bundle, `SET memory_limit = '256MB'` mobile / `'512MB'` desktop) when clicked OR when user drops a local `.parquet` file.
   - Ships 4 one-click preset SQL queries ("Top-5 CKA Blind-Spot Layers", "Compare Effective Rank Collapse", "Filter High Condition-Number Samples", "Export Filtered CSV") + custom read-only SQL editor.
4. **WebGL2 Graceful Fallback:** Automatically swaps the Three.js canvas for a crisp interactive 2D SVG/Canvas Layer × Eigen-Mode Divergence Heatmap on devices without WebGL2.

### 5.2 Cloudflare Workers Static Assets Deployment Config
**`ui/wrangler.jsonc`:**
```jsonc
{
  "name": "manifolddiff-atlas",
  "compatibility_date": "2026-12-01",
  "assets": {
    "directory": "./dist",
    "not_found_handling": "single-page-application"
  }
}
```
**`ui/public/_headers`:**
```text
/*
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: strict-origin-when-cross-origin
  Content-Security-Policy: default-src 'self'; script-src 'self' blob: 'wasm-unsafe-eval' https://cdn.jsdelivr.net https://static.cloudflareinsights.com; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self' https://*.r2.dev https://cdn.jsdelivr.net https://extensions.duckdb.org https://cloudflareinsights.com; worker-src 'self' blob:;

/data/*.parquet
  Content-Type: application/vnd.apache.parquet
  Cache-Control: public, max-age=31536000, immutable

/data/*/*.parquet
  Content-Type: application/vnd.apache.parquet
  Cache-Control: public, max-age=31536000, immutable

/data/*/*.bin
  Content-Type: application/octet-stream
  Cache-Control: public, max-age=31536000, immutable

/assets/*
  Cache-Control: public, max-age=31536000, immutable
```

---

## 6. E2E Networks Preemption-Resilient GPU Pipeline & 2-Layer Kill-Switch

### 6.1 Flagship Study Matrix (≤ 3–4 hrs on 1× E2E Spot A100-80G ≈ ₹240–₹330 incl. 18% GST)
| Study ID | Models Compared | Engine & AD Backend | Key Story / Discovery |
| :--- | :--- | :--- | :--- |
| **`paper-repro-rnn-ssm`** | Continuous GRU vs. Pure-PyTorch S4D/LRU + Rich vs. Lazy MLP | Engine A (Exact JVP) | Quantitatively validates `arXiv:2603.28764` on M5 & A100 |
| **`vision-vit-vs-convnext`** | `dinov3-vitb16` *(if authed)* or `dinov2-base` vs. `convnext-base-224` | Engine A (Exact JVP + Hutchinson) | Reveals convolutional vs. attention inductive geometry |
| **`qwen3b-lora-rank-sweep`** | `Qwen2.5-3B` Base vs. LoRA ranks `r=4, 16, 64` | Engine B (Dual-JVP + Triton Fisher-Rao) | Direct `loraspec` tie-in: how LoRA rank reshapes manifold curvature |
| **`qwen3b-bf16-vs-nf4`** | `Qwen2.5-3B` BF16 vs. NF4/INT4 (`bitsandbytes`) | Engine B (Central-FD + Triton Fisher-Rao) | Headline viral hook: CKA stays >0.96 while MSA exposes mid-layer collapse |
| **`qwen3b-base-vs-instruct`** | `Qwen2.5-3B` Base vs. `Qwen2.5-3B-Instruct` | Engine B (Dual-JVP + Triton Fisher-Rao) | Maps exactly which layers post-training alignment rewrites |

### 6.2 2-Layer Cost-Protection Kill-Switch (`scripts/e2e/run_atlas_batch.py`)
1. **Zero OS-Binary Dependencies:** Uses pure-Python `boto3` (Cloudflare R2 S3 API) and `huggingface_hub` — never relies on missing `rclone` or `e2ectl`.
2. **Per-Study Atomic Checkpoint:** Immediately after each study finishes, uploads `<study_id>/` + `SHA256SUMS.txt` to R2/HF and writes a completion marker so Spot preemption resumes cleanly on the next study.
3. **Guaranteed Teardown (`try / finally` + `signal.SIGTERM` handler):**
   - Layer 1: Invokes **E2E Networks REST API `terminate_node`** (3 exponential retries) — stopping both compute AND attached node billing.
   - Layer 2: Falls back to `sudo poweroff` if API unreachable, and emits a webhook/ntfy/log alert reminding the operator to run the **2-minute MyAccount Console Zero-Resource Audit** (verify `0` active nodes, `0` orphaned block volumes, `0` reserved IPs).

---

## 7. Security & Supply-Chain Architecture

| Layer | Threat | Control Implemented |
| :--- | :--- | :--- |
| **Model Loading** | Pickle RCE (CWE-502) / malicious HF code | `use_safetensors=True`, `weights_only=True`, `trust_remote_code=False` by default; explicit opt-in flags + red console warning |
| **Browser Drop-Zone** | Malicious `.parquet`/`.json` XSS or memory DoS | Pydantic/Zod strict schema validation, 50 MB client file-size cap, DuckDB-WASM `memory_limit`, strict CSP, zero `dangerouslySetInnerHTML` |
| **Optional Edge API** | Spam / DoS / SQLi on D1 | Zod URL allowlist (only `github.com` / `huggingface.co` HTTPS manifests), Upstash 1-cmd fixed-window IP limit, parameterized D1 queries, read-path isolation |
| **CI/CD & Packaging** | Compromised GH Action or leaked PyPI token | Full 40-char SHA-pinned Actions, PyPI **OIDC Trusted Publishing**, `semgrep` + `supply-chain-risk-auditor` in CI |
