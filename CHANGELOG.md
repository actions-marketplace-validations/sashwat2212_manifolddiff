# Changelog

All notable changes to `ManifoldDiff` will be documented in this file following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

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
  - Engine B (Statistical Manifold Fisher-Rao) with a 3-tier AD dispatcher (`exact_dual_jvp` -> `functorch_jvp` -> `central_fd`) supporting FlashAttention, PEFT LoRA adapters, and 4-bit NF4 quantized LLMs.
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
