# Changelog

All notable changes to `ManifoldDiff` will be documented in this file following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-23

### Added
- **Re-Validated NVIDIA L4 Flagship Atlas & Triton CUDA Benchmarks (`ui/public/data/`, `docs/benchmarks/`):** Regenerated all 6 SHA-256 verified studies (`31/31 OK`) on NVIDIA L4 (`torch 2.11.0+cu128`, `triton 3.6.0`) using the audited `float32`-compute NF4 engine, Chan `float64` centered Fisher-Rao covariance, and full 4D spatial tangent basis (`qwen3b-bf16-vs-nf4`: layer 0 aligned `CKA=0.9987 / MSA=0.8719`, deep layer 30 blind-spot gap `+0.8390` with `CKA=0.9230` vs. `MSA=0.0840`; Triton CUDA `2.38x` faster at `V=32k` and `2.25x` faster at `V=128k` vs. Chan FP64 chunked reference).
- **Null-Control Suite & Daily Cloud Verification (`scripts/null_control.py`, `.github/workflows/daily-repro.yml`):** Added reproducible Fisher-Rao self-vs-self null-control & monotonic perturbation dose-response benchmarks plus automated daily `arXiv:2603.28764` verification.

### Fixed
- **Mixed-Dtype HF Checkpoint Alignment (`hf_adapter.py`, `scripts/e2e/run_atlas_batch.py`):** Aligned `_HFContinuousWrapper._run_underlying` input dtype/device to each wrapped model's floating parameters and ran NF4 compute in `float32` (`bnb_4bit_compute_dtype=torch.float32`) for accurate `CentralFDBackend` tangents.
- **CLI & Colab Demo Defaults (`cli.py`, `api.py`, `notebooks/quickstart_colab.ipynb`):** Default `--probes` to study-safe values (`6` for `rich-vs-lazy`, `4` for `rnn-vs-ssm`, `8` for checkpoints) instead of crashing with `probes=8 > d_in`, and fixed `write_report_parquet` import/calls in `quickstart_colab.ipynb`.
- **CLI Spec Parity (`cli.py`, `io/parquet_io.py`):** Added `--baselines all|cka|none` to `manifolddiff diff` (`FR-017`) and strict JSON report support (`summary.json` with unknown-key rejection and exported JSON) in `manifolddiff inspect` and `export` (`FR-018`).
- **Continuous 4D Tangent Basis & `pca` (`engines/continuous.py`, `engines/dispatcher.py`):** Flattened spatial/channel dimensions (`C*H*W`) for 4D image inputs and multi-dimensional `pca` datasets, with matching `LocalVJPBackend` support.
- **FD `bfloat16` Stability & AD Provenance (`engines/dispatcher.py`, `api.py`, `hf_adapter.py`):** Evaluated `CentralFDBackend` perturbations in `float32` (with ULP-safe step fallback for both native `bfloat16` weights and modules that silently downcast `float32` inputs to `bfloat16`/`float16`), forwarded `seq_len`, `audit_fd`, `force_ad`, `lm_head_bias`, and `use_safetensors` (PEFT), preserved `local_vjp` in `overall_ad`, resolved `base_model.model.` PEFT layer names, and surfaced FD convergence warnings via `logging.getLogger("manifolddiff")`.
- **Fisher-Rao & SPD Stability (`kernels/fisher_rao_triton.py`, `metrics/spd.py`):** Replaced one-pass covariance in `fisher_rao_reference` with Chan's centered `float64` covariance accumulation (eliminating negative-eigenvalue cancellation on peaked logits), and propagated `degenerate_flag=True` whenever `_safe_spd_eigh` or `_eigh_fallback_generalized_eigvals` floor-clamps eigenvalues.
- **Marketplace Action & E2E Upload (`action.yml`, `.github/workflows/action-test.yml`, `scripts/e2e/`):** Added `manifolddiff[quant]` extra for `quantize-b: nf4`, local checkout support via `ACTION_PATH`, atomic `--html` + stale-artifact cleanup and `DIFF_RC in {0, 2}` guard, and `path_in_repo` + `.completed.json` exclusion in `upload_dir_to_hf`.
- **Web Atlas UI & Edge Worker (`ui/`, `edge/`):** Externalized `ui/index.html` inline scripts (`theme-init.js`, `cf-analytics.js`) for strict CSP compliance, synced `SubmitManifestModal` state and `405`/HTML static-deployment handling, eliminated duplicate/racy fetches in `App.tsx`, handled `/atlas/<study>/` trailing slashes, reset file inputs in `DropReportZone`, added `pointercancel`/`forceContextLoss` and aligned 2D/3D intensity scaling, wrapped `workerUrl` cleanup in `try/finally` with offline messaging, hardened `assertReadOnlySql` against comment-split external-IO bypasses and missing DuckDB introspection functions while allowing leading SQL comments and string-literal semicolons, and added fail-closed Upstash/D1 error handling and 1-char `study_id` parity in `edge/src/index.ts`.

## [0.1.2] - 2026-12-17

### Added
- **GitHub Marketplace Action (`action.yml`):** Reusable `ManifoldDiff Geometry Gate` composite Action for gating LoRA/quantization PRs on `--fail-on-msa-distance` with Markdown `$GITHUB_STEP_SUMMARY` and optional PR comments.
- **Hugging Face Space & Dataset Publisher (`scripts/publish_hf.py`):** Stages and publishes the static 3D Atlas and 6 SHA-256 verified NVIDIA L4 Parquet studies.
- **Launch Assets (`docs/launch/`):** Technical deep-dive article, Product Hunt launch kit, and HF Papers / Awesome-List submission templates.

### Fixed
- **Linux x86_64 CI:** Adjusted Spearman orthogonal-rotation tolerance in `tests/test_baselines.py` for 1-ULP BLAS rank-tie stability.

## [0.1.1] - 2026-12-17

### Fixed
- **Live 3D Atlas DuckDB-WASM SQL Explorer:** Updated `ui/public/_headers` CSP (`blob:` and `https://cdn.jsdelivr.net` in `script-src`; `https://extensions.duckdb.org` in `connect-src`) and switched Atlas Parquet mounting in `duckdbClient.ts` to direct `fetch` + `dropFile` + `registerFileBuffer`, eliminating browser worker/extension hangs (`5 rows` in `~50 ms`).
- **README Quickstart:** Corrected CLI demo command (`manifolddiff diff --demo-study rich-vs-lazy`) and Python SDK symbol (`diff_modules(..., layer_names=...)`).

### Added
- **Repository & Documentation Polish:** `1280×640` OpenGraph / Twitter social preview card (`og-card.png`), live 3D Atlas hero screenshot and shields.io badges in `README.md`, one-click Google Colab notebook (`notebooks/quickstart_colab.ipynb`), MkDocs Material GitHub Pages site (`mkdocs.yml`, `.github/workflows/docs.yml`), GitHub Issue/PR templates, and grouped Dependabot configuration.

## [0.1.0] - 2026-12-16

### Added
- **Core Math & SPD Geometry (`src/manifolddiff/metrics/`):** Strict `float64` SPD generalized eigen-solver with Tikhonov damping and Cholesky/`eigh` fallback; Spectral-Ratio Pseudodistance $d_{\mathrm{SR}} \in [0, 1]$, MSA Similarity ($1 - d_{\mathrm{SR}}$), Hilbert projective distance, AIRM, Log-Euclidean, Bures-Wasserstein, Linear/RBF CKA, RSA, and bootstrap confidence intervals (`arXiv:2603.28764`).
- **Dual Riemannian & Fisher-Rao Engines (`src/manifolddiff/engines/`, `kernels/`):**
  - Engine A (Continuous Pullback) for vision, diffusion, and dynamical systems.
  - Engine B (Statistical Manifold Fisher-Rao) with a 3-tier AD dispatcher (`exact_dual_jvp` -> `local_vjp` -> `central_fd`) supporting FlashAttention, PEFT LoRA adapters, and 4-bit NF4 quantized LLMs.
  - Vocabulary-chunked fused `@triton.jit` Fisher-Rao kernel (`1.20x–1.40x` faster than chunked PyTorch on NVIDIA L4; `31.2x` lower auxiliary buffer at $V = 128\text{k}$).
- **Safe-by-Default I/O, CLI & SDK (`src/manifolddiff/io/`, `api.py`, `cli.py`, `hf_adapter.py`, `logging.py`):**
  - `SafeLoadPolicy` enforcing `safetensors`, `weights_only=True`, symlink-escape checks, and `trust_remote_code=False`.
  - Schema-validated (`v1.0`) Parquet + JSON + self-contained HTML + binary `mesh.bin` Atlas bundle builders.
  - Structured JSON logging (`--log-format json`) with secret redaction.
- **Live NVIDIA L4 Flagship Atlas (`ui/public/data/`):** Six SHA-256 verified studies (`Qwen/Qwen2.5-3B` BF16 vs. NF4, Base vs. Instruct, PEFT LoRA `r=16`, `DINOv2` vs. `ConvNeXt`, and NeurIPS paper reproductions) plus live L4 Triton benchmarks (`docs/benchmarks/triton_l4_32k.md`, `triton_l4_128k.md`).
- **Enterprise 3D Model Geometry Atlas (`ui/`) & Opt-In Edge Worker (`edge/`):**
  - Semantic token design system (Graphite Dark + Editorial Light), 3D Three.js manifold comparator with 2D SVG WebGL2 fallback, lazy single-threaded DuckDB-WASM SQL inspector, and 100% offline Drop-Your-Own `.parquet`/`.json` report inspection.
  - Deployed to `$0/mo` Cloudflare Workers Static Assets at `https://manifolddiff-atlas.sashwat2212.workers.dev`.
- **Security, CI/CD & Supply-Chain Hardening:**
  - `ast-grep` (8 custom rules, `0` findings), Semgrep `run-all` (`9/9` rulesets, `0` true positives), `supply-chain-risk-auditor` (`0` advisories across 43 direct + 337 transitive packages), 24 security regression tests.
  - SHA-pinned GitHub Actions (`ci.yml`, `release.yml` with PyPI OIDC + GHCR, `deploy.yml`), Dependabot, and non-root multi-stage `Dockerfile` (`uid=10001`).
