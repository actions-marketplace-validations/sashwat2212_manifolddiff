# Implementation Plan, Work Plan, Timelines & Closure Criteria — `ManifoldDiff`

> **Document ID:** `MDIFF-PLAN-004` | **Version:** `1.0` | **Status:** Draft for Approval  
> **Parent Index:** [00_master_charter_and_scope.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/00_master_charter_and_scope.md)  
> **Target Sprint Window:** **14 Calendar Days (Dec 15 – Dec 28, 2026)** → `v0.1.0` Public Launch

---

## 1. Master 14-Day Timeline & Phase Overview

```mermaid
flowchart LR
    P0["Phase 0 (Day 0)<br/>Dec 15<br/>Repo Init · Spec Lock<br/>arXiv PDF Audit"] --> P1["Phase 1 (Days 1–4)<br/>Dec 16–19<br/>Engines A & B · Triton<br/>SPD Solver · CLI"]
    P1 --> P2["Phase 2 (Days 5–6)<br/>Dec 20–21<br/>1% Dry-Run · E2E Spot<br/>5 Flagship Studies"]
    P2 --> P3["Phase 3 (Days 7–10)<br/>Dec 22–25<br/>3D Atlas UI · DuckDB-WASM<br/>Drop-Your-Own · Edge"]
    P3 --> P4["Phase 4 (Days 11–12)<br/>Dec 26–27<br/>Security · Load Test<br/>Multi-Model Review"]
    P4 --> P5["Phase 5 (Days 13–14)<br/>Dec 28–29<br/>PyPI/GHCR/CF Release<br/>GTM Launch & Closure"]
```

---

## 2. Detailed Work Breakdown Structure (WBS) & Phase Schedule

### Phase 0 — Governance, Paper Equation Lock & Repo Bootstrap (Day 0 — Dec 15, ~3 hrs)
| Task ID | Work Package | Concrete Actions & Deliverables | Verification Gate |
| :--- | :--- | :--- | :--- |
| **W0.1** | **Paper Constant Verification** | Fetch `https://arxiv.org/html/2603.28764` via `context-mode`; verify every constant in $d_{\text{SR}}$, MSA integral, diffusion score-manifold, and rich-vs-lazy experiments; record in `docs/math_verification.md`. | Exact LaTeX equations locked & cited by theorem/definition number. |
| **W0.2** | **Planning Doc Audit** | While `compound-engineering` is still ON, run **`ce-doc-review`** on `docs/00..06`, incorporate any high-signal fixes, then run **`agy plugin disable compound-engineering`** before coding. | Zero unresolved spec contradictions; `compound-engineering` disabled. |
| **W0.3** | **Repo Initialization** | `mkdir -p ~/projects/manifolddiff && cd ~/projects/manifolddiff && git init -b main`; `gh repo create manifolddiff --public --source=. --description "Python/PyTorch/Triton intrinsic geometry git diff for neural checkpoints, LoRAs & quantized models (NeurIPS 2026 MSA)"`; copy planning docs into `docs/`. | Public repo live on GitHub with `main` branch protection rules configured. |
| **W0.4** | **Cockpit & Tooling Onboarding** | Run **`repo-onboard`** (`<2 KB` `AGENTS.md`, glob `.agents/rules/`, `.worktreeinclude`, `bd init --non-interactive --skip-agents --init-if-missing --stealth`), **`modern-python`** (`uv python pin 3.12`, `pyproject.toml`, strict `ruff`/`pyright`/`pytest`), `specify init .`, and seed Beads epics/tasks (`bd create`). Add `LICENSE` (Apache-2.0), `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`. | `uv run pytest`, `uv run ruff check .`, `uv run pyright`, and `bd list` all green; `agy-coding-kit` hooks verified. |
| **W0.5** | **Pre-Flight Tool & Auth Check** | Verify `uv tool install semgrep` and `brew install hey`; check `HF_TOKEN` (accept Meta DINOv3 license if desired, else lock ungated DINOv2 fallback); confirm E2E API key & Cloudflare Wrangler auth in local `.env` (gitignored). | `manifolddiff` Phase 0 Handoff signed off. |

---

### Phase 1 — Core Algorithmic Engines, Triton Kernel & CLI (Days 1–4 — Dec 16–19)
*Branch:* `wt switch -c feat-core-engine` (`cmux` Workspace 1)
| Day | Task ID | Work Package | Deliverables |
| :--- | :--- | :--- | :--- |
| **Day 1** | **W1.1** | **SPD Solver & Baselines (`metrics/`)** | `float64` Tikhonov damping ($G_\varepsilon$), Cholesky + `eigh` fallback, $d_{\text{SR}}$, `msa_similarity`, `hilbert_distance`, AIRM, Log-Euclidean, Bures-Wasserstein, Linear/RBF CKA, RSA, deterministic bootstrap CIs. Strict TDD (`superpowers:test-driven-development`). |
| **Day 2** | **W1.2** | **Engine A — Continuous Pullback (`engines/continuous.py`)** | Orthonormal tangent basis (QR + local PCA/k-NN), exact JVP + Hutchinson multi-probe batching, safe context-manager layer hooks, pure-PyTorch GRU vs. S4D/LRU paper reproduction script (`scripts/reproduce_paper.py`). |
| **Day 3** | **W1.3** | **Engine B — 3-Tier AD Dispatcher & Reference Fisher-Rao (`engines/statistical.py`)** | `ExactDualJVPBackend` (`SDPBackend.MATH` + `forward_ad.dual_level()`), `LocalVJPBackend`, `CentralFDBackend` (RMS $h$ + $h \text{ vs. } h/2$ audit), `ReferencePyTorchBackend` chunked Fisher-Rao on CPU/MPS/CUDA, PEFT LoRA & NF4 loader. |
| **Day 3–4** | **W1.4** | **Vocabulary-Chunked Fused `@triton.jit` Kernel (`kernels/fisher_rao_triton.py`)** | Tiled `BLOCK_V` online log-sum-exp softmax + Fisher-Rao covariance kernel (FP32 accumulators, boundary masking, `<15 MB` HBM) + GPU parity test suite (`atol=1e-4, rtol=1e-4`) audited with **`gpu-ml-perf-audit`**. |
| **Day 4** | **W1.5** | **CLI, SDK, Schema v1.0 & Safe Loading (`cli.py`, `io/`)** | Typer CLI (`diff`, `inspect`, `atlas build`, `export`, `verify-env`), Pydantic v2 Schema v1.0, Parquet (`compression="NONE"`), JSON, self-contained HTML export, `safetensors`/`weights_only=True`/`trust_remote_code=False` audited via **`audit-context-building`** + **`sharp-edges`**. |

**Phase 1 Exit Gate:** **`python-strict-gate`** (`ruff`, strict `pyright`, `pytest` ≥85% coverage) green on macOS Apple M5 + Linux GitHub Actions CI; `scripts/reproduce_paper.py` quantitatively reproduces `arXiv:2603.28764` separation locally.

---

### Phase 2 — Offline E2E Networks GPU Batch & Triton Verification (Days 5–6 — Dec 20–21)
*Branch:* `wt switch -c feat-e2e-atlas-data`
| Day | Task ID | Work Package | Deliverables |
| :--- | :--- | :--- | :--- |
| **Day 5 AM** | **W2.1** | **1% Local Dry-Run & Kill-Switch Unit Tests** | Build `scripts/e2e/run_atlas_batch.py` (pure-Python `boto3` R2 + `huggingface_hub` + 2-layer E2E REST API `terminate_node` kill-switch). Run `--dry-run` end-to-end on Apple M5 + mock HTTP termination test. |
| **Day 5 PM** | **W2.2** | **Single-Shot E2E Spot A100 Batch (≤ 3–4 hrs, ≤ ₹330–₹500 incl. GST)** | Provision 1× E2E Spot A100-80G → (1) run CUDA Triton parity & throughput benchmark (vs. PyTorch eager, targeting ≥2.5× speedup; optional temporary **`ce-optimize`**), (2) execute all 5 Flagship Atlas Studies with per-study R2/HF checkpoint upload, (3) trigger 2-layer termination kill-switch. |
| **Day 6** | **W2.3** | **Zero-Resource Billing Audit & Atlas Bundle Compilation** | Verify **0 active nodes, 0 orphaned block volumes, 0 reserved IPs** in E2E MyAccount/TIR. Run `manifolddiff atlas build` to generate Tier-0 `summary.json`, Float32 `mesh.bin`, uncompressed `.parquet` shards (`≤ 20 MiB` each), and `SHA256SUMS.txt`. Publish dataset to Hugging Face Datasets. |

**Phase 2 Exit Gate:** All 5 flagship bundles pass `sha256sum -c`, every file `≤ 20 MiB`, Triton benchmark numbers recorded, E2E account confirmed at `₹0` ongoing burn.

---

### Phase 3 — Static-First 3D "Model Geometry Atlas" Web App & Optional Edge API (Days 7–10 — Dec 22–25)
*Parallel Execution via **`worktree-swarm`** across 2 `cmux` workspaces (capped at 2 active agents on M5 16 GB RAM):*
- Workspace A (`wt switch -c feat-web-ui`): `ui/`
- Workspace B (`wt switch -c feat-edge-api`): `edge/` + `.github/workflows/`

| Day | Task ID | Work Package | Deliverables |
| :--- | :--- | :--- | :--- |
| **Day 7** | **W3.1** | **UI Scaffold & Tier-0 Instant Loader** | Vite + React + TypeScript + Tailwind + Vitest; `ctx7 docs` for current R3F/Three.js & Cloudflare Workers Static Assets APIs; Tier-0 `summary.json` + `mesh.bin` loader (`0` WASM downloaded on load) + Study Switcher + URL state sync. |
| **Day 8** | **W3.2** | **Interactive 3D Curvature Manifold & CKA-vs-MSA Toggle** | Three.js / R3F 3D layer × eigen-mode × distortion surface with Viridis/Cividis palette, smooth "What CKA Sees" vs. "What MSA Sees" morph toggle, synchronized 2D CKA/MSA + CI ribbon + eigen-spectrum charts, WebGL2-unavailable 2D SVG/Canvas fallback. |
| **Day 9** | **W3.3** | **Tier-1 Lazy DuckDB-WASM + Drop-Your-Own-Report** | Lazy single-threaded DuckDB-WASM (`eh`/`mvp`, `memory_limit` mobile 256 MB / desktop 512 MB), 4 preset SQL queries + custom read-only SQL drawer, 100% client-side drag-and-drop `.parquet`/`.json` report inspector (verified offline). |
| **Day 10** | **W3.4** | **Optional Edge Submission Worker & Cloudflare Staging Deploy** | Opt-in `edge/` Hono + Zod + Upstash 1-cmd fixed-window + D1 Worker with graceful `HTTP 429` degraded banner; configure `ui/wrangler.jsonc` (`not_found_handling: "single-page-application"`) & `ui/public/_headers`; deploy staging URL & run **`ui-verify-agent-browser`** across desktop/mobile viewports. |

**Phase 3 Exit Gate:** Staging URL loads in `<1.5 s` LCP with `0` WASM on Tier-0, `0` Worker calls on read path, offline Drop-Your-Own-Report verified, WebGL fallback verified, `agent-browser` a11y/flow audit green.

---

### Phase 4 — Security Hardening, Viral Load Testing & Multi-Model Review (Days 11–12 — Dec 26–27)
| Day | Task ID | Work Package | Deliverables |
| :--- | :--- | :--- | :--- |
| **Day 11** | **W4.1** | **Full Security & Supply-Chain Gate** | Run **`security-diff-gate`** (`ast-grep` + `differential-review` + `sharp-edges`), **`semgrep`** → **`sarif-parsing`** → **`fp-check`** → **`variant-analysis`**, and **`supply-chain-risk-auditor`** on `uv.lock` & `package-lock.json`. Verify SHA-pinned GitHub Actions & PyPI OIDC config. |
| **Day 11** | **W4.2** | **Viral Load & Failure-Mode Testing** | Run `hey -n 10000 -c 200 <staging-url>` + `hey` on `.parquet` Range reads (`0` 429/5xx, `CF-Cache-Status: HIT`, `0` Worker calls); simulate `HTTP 429` on opt-in write endpoint verifying clean UI fallback. |
| **Day 12** | **W4.3** | **Fan-Out & Cross-Model Audits + Polish** | Run **`flash-fanout-workflow`** across all Python/TS modules for edge cases & error handling; run **`free-second-opinion-review`** (public repo ONLY via OpenCode `oc`); temporarily enable `compound-engineering` → **`ce-simplify-code`** → **`ce-code-review`** → **`ce-compound`** → disable. Run **`quota-and-context-audit`**. |
| **Day 12** | **W4.4** | **Fresh Verification & Container Check** | Build multi-stage Docker image, test fresh-clone quickstart (`uv sync && manifolddiff verify-env && manifolddiff inspect ...`), run **`superpowers:verification-before-completion`** capturing fresh green logs for all tests/linters/builds. |

---

### Phase 5 — Open-Source Release, GTM Launch & Project Closure (Days 13–14 — Dec 28–29)
| Day | Task ID | Work Package | Deliverables |
| :--- | :--- | :--- | :--- |
| **Day 13** | **W5.1** | **`v0.1.0` Production Release** | Merge via `superpowers:finishing-a-development-branch`, tag `v0.1.0`, publish **PyPI** (OIDC), **GHCR Docker**, **Hugging Face Datasets**, and **Cloudflare Workers Static Assets** production URL; record 30-second high-FPS demo video of the CKA→MSA 3D toggle + Drop-Your-Own-Report. |
| **Day 13–14** | **W5.2** | **Marketing, Portfolio & Outreach (`gtm-kit`)** | Enable `gtm-on` (`gtm-kit`) + brief `ce-noslop`: finalize README, publish LinkedIn engineering deep dive, X 5-tweet thread, `Show HN`, `r/MachineLearning` & `r/LocalLLaMA`, send respectful note to N. Alex Cayco-Gajic & Arthur Pellegrino, publish portfolio case study. Run `gtm-off`. |
| **Day 14** | **W5.3** | **Formal Project Closure & Retro** | Run brief **`ce-retro`** capturing session learnings, verify 0 open P0/P1 Beads issues, archive `v0.1.0` walkthrough & closure report, log `v0.2.0` backlog items. |

---

## 3. Spec-Kit → Beads Epic & Task Graph Seed

Upon Phase 0 (`bd init --stealth`), seed the following dependency graph:
```text
E1 [Phase 0]: Repo Bootstrap, arXiv:2603.28764 Lock & CI Skeleton
 └──► E2 [Phase 1]: Core Math, Engines A/B, Triton Kernel & CLI
       ├──► E3 [Phase 2]: E2E Spot A100 Flagship Batch & Atlas Bundles
       │     └──► E4 [Phase 3]: 3D Model Geometry Atlas UI + Drop-Your-Own + Edge API
       │           └──► E5 [Phase 4]: Security, Viral Load Test & Multi-Model Audit
       │                 └──► E6 [Phase 5]: v0.1.0 Release, GTM Launch & Closure
       └──► (Parallel) E4-scaffold: UI Tier-0 skeleton using synthetic mock bundle
```

---

## 4. Definition of Ready (DoR), Definition of Done (DoD) & Go/No-Go Gate

### Definition of Ready (Every Beads Task)
- Linked to at least one `FR-xxx` / `NFR-xxx` ID.
- Acceptance criteria and verification command explicitly stated.
- No unresolved upstream blockers in `bd blocked`.

### Definition of Done (Every PR / Phase)
- `python-strict-gate` (`ruff`, strict `pyright`, `pytest`) and/or `tsc --noEmit && npm test && npm run build` pass with **0 errors**.
- Fresh verification output observed (`superpowers:verification-before-completion`).
- Diff reviewed (`lg` / `requesting-code-review`); `.ai/handoff.md` and `bd` status updated.

### Quantitative `v0.1.0` Go/No-Go Release Gate (ALL Must Be Green)
1. **Math Correctness:** `100%` pass on SPD invariance property tests + `arXiv:2603.28764` paper reproduction + Triton parity (`atol=1e-4, rtol=1e-4`).
2. **Quality & Types:** `0` `ruff` errors, `0` strict `pyright` errors, `0` `tsc` errors, `≥ 85%` core Python line coverage.
3. **Security:** `0` unresolved Critical/High true positives across `semgrep`, `security-diff-gate`, and `supply-chain-risk-auditor`; default safe loading (`weights_only=True`, `safetensors`) verified.
4. **Viral Load Resilience:** `hey -n 10000 -c 200` on production URL returns `0` non-200 responses, `0` dynamic Worker calls on read path, and `< 1.5 s` desktop LCP.
5. **Cost Integrity:** E2E Networks console verified at `0` running nodes, `0` orphaned volumes, total spend `≤ ₹500 INR`; Cloudflare on `$0/mo` Free tier.
6. **Fresh-User Reproducibility:** `pip install manifolddiff` (from TestPyPI/PyPI) + quickstart command succeeds in a clean virtual environment.

### Rollback Plan
- **Web App Regression:** Instant 1-command Cloudflare Workers rollback (`npx wrangler rollback`) to previous immutable deployment (<30 s).
- **PyPI Package Defect:** Yank broken version on PyPI (`0.1.0`) and ship hotfix `0.1.1` via OIDC tag push (never delete git tags).
- **Optional Worker Abuse:** Disable opt-in submission route via Cloudflare config flag without touching static Atlas serving.

---

## 5. Formal Project Closure Criteria (`v0.1.0`)

The `v0.1.0` project is formally **CLOSED** when all 6 items are checked off on **Dec 29, 2026**:
1. **Release Artifacts Live:** GitHub Release `v0.1.0`, PyPI `manifolddiff==0.1.0`, GHCR Docker image, Hugging Face flagship dataset, and live public Atlas URL all reachable and verified.
2. **Marketing & Portfolio Published:** LinkedIn deep dive, X thread, `Show HN`, Reddit posts, author outreach note, and portfolio case study live with 48-hour comment triage completed.
3. **Zero Ongoing Cost & Clean Cloud State:** Final screenshot/log confirming `$0` Cloudflare bill and `0` active E2E compute/storage/IP resources.
4. **Documentation Complete:** `README.md`, `CHANGELOG.md`, `walkthrough.md`, and `docs/00..06` synchronized with actual shipped code & benchmark numbers.
5. **Retrospective Logged:** `ce-retro` findings committed to repo rules/learnings; `compound-engineering` and `gtm-kit` left **disabled**.
6. **Clean `v0.2.0` Handoff Backlog:** Deferred enhancements (FSDP multi-GPU, `MSA-Loss` regularizer, diffusion score-manifold explorer, VS Code/W&B plugin) captured cleanly as `v0.2.0` GitHub Issues / Beads backlog.
