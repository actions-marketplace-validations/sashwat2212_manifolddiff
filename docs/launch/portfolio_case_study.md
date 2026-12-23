# Portfolio Case Study — ManifoldDiff

**Role:** Creator & Principal Systems Engineer  
**Stack:** Python 3.11–3.13, PyTorch, Triton (`@triton.jit`), NumPy/SciPy, PyArrow/Parquet, React 19, TypeScript, Three.js, DuckDB-WASM, Cloudflare Workers Static Assets, GitHub Actions (OIDC)  
**Links:** [Live 3D Atlas](https://manifolddiff-atlas.sashwat2212.workers.dev) · [GitHub](https://github.com/sashwat2212/manifolddiff) · [PyPI (`manifolddiff`)](https://pypi.org/project/manifolddiff/)  
**Related Systems Portfolio:** [`loraspec`](https://pypi.org/project/loraspec/) · [`dasv`](https://pypi.org/project/dasv/) · [`manifolddiff`](https://pypi.org/project/manifolddiff/)

---

## 1. Problem Statement
When ML teams fine-tune LLMs with LoRA, apply 4-bit NF4 quantization, or run post-training alignment, standard representation checks like **Linear CKA** and **RSA** routinely report `>0.95` similarity even when the model's local sensitivity geometry has collapsed. The NeurIPS 2026 Best Paper (*Metric Similarity Analysis*, `arXiv:2603.28764`) solved this mathematically via Riemannian and Fisher-Rao pullback metrics, but left a systems gap: real LLMs have `128k` vocabularies, FlashAttention / NF4 kernels that break naive forward-mode autodiff, and ill-conditioned pullback matrices that fail in `float32`.

## 2. Architecture & Engineering Decisions
- **Dual Riemannian & Fisher-Rao Pullback Engines:**
  - *Engine A (Continuous Pullback):* Exact JVP pullback metrics $G_\varphi(p) = J_\varphi(p)^\top J_\varphi(p)$ for vision (`DINOv2` vs. `ConvNeXt`) and dynamical systems (`RNN` vs. `SSM`).
  - *Engine B (Statistical Manifold Fisher-Rao):* 3-tier AD dispatcher (`exact_dual_jvp` -> `local_vjp` -> `central_fd`) that handles FlashAttention, PEFT LoRA wrappers, and 4-bit NF4 `bitsandbytes` modules cleanly.
- **Fused Vocabulary-Chunked `@triton.jit` Kernel:**
  - Computes Fisher-Rao pullbacks over `chunk_size=4096` vocabulary tiles with IEEE fp32 accumulation, avoiding `(B, V, k)` dense allocation.
  - Verified on NVIDIA L4 (`torch 2.11.0+cu128`, `triton 3.6.0`): **`31.2x` smaller auxiliary buffer** (`62.50 -> 2.00 MiB` at `V = 128k`), **`2.25x–2.38x` faster** than Chan FP64 chunked PyTorch (`7.245 ms` at `V = 32k`, `26.559 ms` at `V = 128k`), and **`PASS`** parity (`atol=1e-4, rtol=1e-4`).
- **Strict `float64` SPD Solver:** Tikhonov damping + Cholesky with `eigh` fallback producing bounded $d_{\mathrm{SR}} \in [0, 1]$, MSA Similarity, Hilbert projective, AIRM, Log-Euclidean, Bures-Wasserstein, CKA, RSA, and bootstrap CIs.
- **Zero-Server-Cost 3D Observatory (`$0/mo`):**
  - Precomputed SHA-256 verified Atlas bundles (`summary.json`, `mesh.bin`, `layers.parquet`, `samples.parquet`) served from Cloudflare Workers Static Assets with strict CSP and immutable Parquet caching.
  - Lazy single-threaded DuckDB-WASM (`0` bytes WASM on initial render) + 100% offline Drop-Your-Own `.parquet`/`.json` local inspector.
  - Live load test (`hey -n 1000 -c 50`): **`586.6 req/s`**, **`1000/1000` HTTP 200**, **`148.2 ms` p95**.

## 3. Empirical Results (NVIDIA L4)
| Study | Mean CKA | Max $d_{\mathrm{SR}}$ | Max Blind-Spot Gap |
|---|---:|---:|---:|
| `Qwen/Qwen2.5-3B` BF16 vs. 4-bit NF4 | 0.8671 | **0.9676** | **+0.8390** |
| `Qwen/Qwen2.5-3B` Base vs. Instruct | 0.8647 | **0.8750** | **+0.7897** |
| `Qwen/Qwen2.5-3B` Base vs. LoRA `r=16` | 0.6739 | **0.9121** | **+0.6891** |
| `DINOv2-base` vs. `ConvNeXt-base` | 0.8674 | **0.7645** | **+0.6176** |

## 4. Production Hardening & Quality Proof
- **Test & Type Gates:** `158` Python tests (`148` core + `10` E2E), `17` UI tests, `12` Edge tests; `0` `ruff` / `pyright` / `ty` / `tsc` errors.
- **Security & Supply Chain:** `0` findings on `ast-grep` (8 rules), `0` true positives across Semgrep `run-all` (`9/9` rulesets including `trailofbits/semgrep-rules`), `5` sharp-edge TPs remediated with 24 regression tests, `0` known CVEs across 43 direct + 337 transitive dependencies.
- **Release Engineering:** SHA-pinned GitHub Actions (`0` `actionlint` / `zizmor` findings), PyPI OIDC Trusted Publishing, and non-root multi-stage container (`uid=10001`).
