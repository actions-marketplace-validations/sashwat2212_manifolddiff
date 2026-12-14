# Operational Handoffs & Agentic Cockpit Playbook — `ManifoldDiff`

> **Document ID:** `MDIFF-HANDOFF-005` | **Version:** `1.0` | **Status:** Draft for Approval  
> **Parent Index:** [00_master_charter_and_scope.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/00_master_charter_and_scope.md)  
> **Cockpit Reference:** [complete-workflow-and-token-guide.md](file:///Users/sashwatsinha/projects/agentic-coding-cockpit/docs/complete-workflow-and-token-guide.md) & [terminal-mastery-guide.md](file:///Users/sashwatsinha/projects/agentic-coding-cockpit/docs/terminal-mastery-guide.md)

---

## 1. Cockpit Operating Principles (Apple M5, 16 GB RAM, $0 Overage)

1. **Never Stack Planners:** Use **only ONE** planning mechanism per turn (`/plan`, `superpowers:writing-plans`, or `ce-plan` — never two simultaneously).
2. **Turn-1 Context Hygiene:**
   - **Right after Phase 0 `ce-doc-review`:** Run `agy plugin disable compound-engineering` so 30+ `ce-*` skills stop consuming Turn-1 tokens during Days 1–10. Re-enable only in narrow windows (Phase 2 `ce-optimize`, Phase 4 `ce-simplify-code`/`ce-code-review`/`ce-compound`, Phase 5 `ce-noslop`/`ce-retro`).
   - Keep **`gtm-kit` OFF (`gtm-off`)** until Day 13 (`gtm-on` → draft all launch copy → `gtm-off`).
   - Keep active MCPs **`<= 2`** (`context-mode` ONLY during coding sprints; disable `wispr-flow` during deep coding weeks).
3. **16 GB RAM Concurrency Cap:** Never exceed **2–3 concurrent agents/worktrees** (`cmux` workspaces + `wt`). Use `agy-fast` (`--effort low`) for boilerplate, fixtures, and straightforward tests; reserve `agyt` (`effort=medium`) for core math, Triton, and architecture.
4. **Deterministic Session Checkpointing:** Whenever `ctx` reaches **65–75%**, before `/compact`, before closing a `cmux` workspace, or when handing off between `agyt` and OpenCode `oc`, ALWAYS run **`session-handoff`** to update `.ai/handoff.md` and `.beads/`.

---

## 2. Standard `.ai/handoff.md` Deterministic Contract Template

Every cross-session, cross-agent (`agyt` ↔ `oc`), or cross-phase handoff MUST overwrite `.ai/handoff.md` using this exact compact format (`< 60 lines`):

```markdown
# ManifoldDiff Session Handoff

- **Timestamp (UTC):** YYYY-MM-DDTHH:MM:SSZ
- **Phase / Branch / Worktree:** Phase X · `feat-<slug>` · `~/projects/manifolddiff-<wt>`
- **Active Beads IDs:** `bd-xxx` (in_progress), `bd-yyy` (done)
- **Last Verified Commit:** `<short-sha>` — `<commit message>`

## Completed Since Last Handoff
- [x] `<concrete artifact/file + line refs>`

## Verification Evidence (Fresh Run)
- `uv run ruff check .`: PASS | `uv run pyright`: PASS (0 errors)
- `uv run pytest -q`: `<N passed, M skipped>`
- UI / Load / Security (if applicable): `<exact command & result>`

## Decisions & Invariants Locked
- `<e.g., d_SR = 1 - sqrt(l_min / l_max); float64 SPD; compression=NONE on web parquet>`

## Exact Next Atomic Step (Start Here)
1. `<single unambiguous command or TDD test to write first>`
2. `<next step>`

## Open Risks / Blockers
- `<none | exact blocker + owner>`
```

---

## 3. Phase-to-Phase Handoff Matrix (Exit-to-Entry Contracts)

| Handoff | From → To | Required Artifacts & Proof | Receiving Phase Entry Check |
| :--- | :--- | :--- | :--- |
| **H0 → 1** | Phase 0 (Bootstrap) → Phase 1 (Core Engine) | `docs/math_verification.md` (locked `arXiv:2603.28764` equations), public GitHub repo initialized, `.python-version` (`3.12`), green empty CI, Beads epics seeded, `compound-engineering` disabled | `uv run pyright && uv run pytest && bd ready` all pass; `ce-*` not in Turn-1 context |
| **H1 → 2** | Phase 1 (Core Engine) → Phase 2 (E2E GPU Batch) | Engines A & B, 3-tier AD dispatcher, Triton Fisher-Rao kernel + CPU/MPS reference backend, CLI/SDK, Parquet Schema v1.0, paper reproduction green locally | `python-strict-gate` 100% green; `gpu-ml-perf-audit` signed off; `--dry-run` passes on M5 |
| **H2 → 3** | Phase 2 (E2E Batch) → Phase 3 (3D Atlas UI) | 5 flagship studies uploaded to R2/HF, `ui/public/data/` compiled (`summary.json`, `mesh.bin`, uncompressed `.parquet` ≤20 MiB), `SHA256SUMS.txt` verified, **E2E 0-resource billing screenshot/log** | `sha256sum -c SHA256SUMS.txt` passes; E2E console shows 0 active nodes/volumes/IPs |
| **H3 → 4** | Phase 3 (Web UI & Edge) → Phase 4 (Hardening) | Staging URL live on Cloudflare Workers Static Assets, Tier-0 `<1.5 s` LCP, `0` WASM on load, Drop-Your-Own-Report verified offline, WebGL2 fallback verified, `agent-browser` green | `npm run typecheck && npm run build && npm test` green; staging URL reachable |
| **H4 → 5** | Phase 4 (Hardening) → Phase 5 (Release & GTM) | `semgrep`, `security-diff-gate`, `supply-chain-risk-auditor` (`0` high/crit TPs), `hey` 10k-req spike test (`0` errors, `0` Worker read calls), `free-second-opinion-review` & `ce-code-review` resolved | All 6 Go/No-Go Release Gate checks green (`verification-before-completion`) |
| **H5 → Close** | Phase 5 (Launch) → Closure & `v0.2.0` Backlog | PyPI/GHCR/HF/CF prod URL live, 30s demo video + X/LinkedIn/HN/Reddit + author outreach + portfolio case study shipped, `ce-retro` logged, `gtm-off` & `ce` disabled | Closure checklist 6/6 checked; `$0` Cloudflare + `0` E2E resources confirmed |

---

## 4. `cmux` + `worktrunk` Workspace Topology (Apple M5 16 GB RAM)

```text
cmux Window: ManifoldDiff
├── Workspace 1: "core-py" (wt: feat-core-engine)
│   ├── Left Pane:  agyt (Core math, Triton, CLI — effort=medium)
│   └── Right Pane: lg (lazygit) + bottom split pytest/ruff runner
├── Workspace 2: "atlas-ui" (wt: feat-web-ui — Phase 3 parallel)
│   ├── Left Pane:  agyt / agy-fast (React/Three.js/DuckDB-WASM)
│   ├── Middle:     npm run dev (Vite :5173) + agent-browser verification
│   └── Right Pane: cmux embedded browser (Cmd+Shift+L)
└── Workspace 3: "ops-review" (main / oc second-opinion — Phase 4-5)
    ├── Left Pane:  oc (OpenCode $0 ZDR cross-model diff review)
    └── Right Pane: E2E SSH/tmux monitor (Phase 2 only) / hey load tester
```
*(Maximum 2 active agent panes simultaneously to preserve thermal/RAM headroom on 16 GB M5.)*

---

## 5. Complete Skills, Plugins & CLI Utilization Matrix

Every relevant skill and plugin in your cockpit is mapped to its exact phase and purpose — zero wasted tokens, zero conflicting overlap:

| Tool / Skill / Plugin | Category | Active Phase(s) | Exact Role in `ManifoldDiff` |
| :--- | :--- | :---: | :--- |
| **`repo-onboard`** | Custom Skill (1/10) | Phase 0 | Scaffold `<2 KB` `AGENTS.md`, glob `.agents/rules/`, `.worktreeinclude`, stealth Beads |
| **`modern-python`** | Trail of Bits (1/9) | Phase 0 | Configure `uv`, Python `3.12`, strict `ruff`, `pyright`, `pytest`, clean optional extras |
| **`ce-doc-review`** | Compound Eng (ON in P0) | Phase 0 | Adversarial multi-lens review of `docs/00..06` before disabling `compound-engineering` |
| **`superpowers:test-driven-development`** | Superpowers | Phase 1, 3 | Strict Red → Green → Refactor for SPD invariants, Engine A/B, Triton parity, UI parsers |
| **`python-strict-gate`** | Custom Skill (2/10) | Phase 1, 2, 4 | Enforce `.venv/bin/ruff` + strict `.venv/bin/pyright` + `pytest` via RTK on every PR |
| **`gpu-ml-perf-audit`** | Custom Skill (3/10) | Phase 1, 2 | Audit `@triton.jit` Fisher-Rao kernel, FP32/FP64 stability, strides, VRAM (`<15 MB`), sync stalls |
| **`audit-context-building`** | Trail of Bits (2/9) | Phase 1 | Map trust boundaries & invariants for checkpoint loaders, Parquet IO, and DuckDB-WASM |
| **`sharp-edges`** | Trail of Bits (3/9) | Phase 1, 4 | Audit CLI defaults (`weights_only=True`, `safetensors`, `trust_remote_code=False`, CSP) |
| **`superpowers:systematic-debugging`** | Superpowers | All | Root-cause-first debugging for any NaN/Inf, SDPA AD failure, or WebGL/WASM issue |
| **`caveman`** | Prose Compression | Phase 1, 3 | Ultra-terse replies during high-tempo coding loops (OFF for docs, README, and GTM copy) |
| **`session-handoff`** | Custom Skill (4/10) | All (65–75% ctx) | Write `.ai/handoff.md` & sync `.beads/` before `/compact` or `agyt`↔`oc` switches |
| **`context-mode` MCP** | Active MCP (1/2) | Phase 0, 2, 4 | Fetch `arxiv.org/html/2603.28764`, sandbox E2E GPU logs & load-test outputs off-context |
| **`ce-optimize`** | Compound Eng (temp) | Phase 2 | Measured throughput tuning of Triton `BLOCK_V` / warp tiles on E2E A100 |
| **`worktree-swarm` + `using-git-worktrees`** | Custom (5/10) + SP | Phase 3 | Parallel `feat-web-ui` + `feat-edge-api` worktrees in `cmux` (capped at 2 agents) |
| **`ctx7 docs`** | Terminal CLI | Phase 1, 3 | Up-to-date docs for PyTorch `sdpa_kernel`, DuckDB-WASM, R3F, Cloudflare Static Assets |
| **`ui-verify-agent-browser`** | Custom Skill (6/10) | Phase 3, 4 | Zero-Playwright-MCP accessibility-tree + `@e` ref verification of 3D Atlas & Drop-Zone |
| **`security-diff-gate` + `differential-review`** | Custom (7/10) + ToB (4/9) | Phase 4 | `ast-grep` + blast-radius git diff audit across loaders, Edge Worker, and browser drop-zone |
| **`semgrep` + `sarif-parsing` + `fp-check` + `variant-analysis`** | Trail of Bits (5–8/9) | Phase 4 | Full static security sweep → SARIF dedupe → true/false positive proof → sibling bug hunt |
| **`supply-chain-risk-auditor`** | Trail of Bits (9/9) | Phase 4 | Audit `uv.lock` and `ui/package-lock.json` advisories, publishers & install scripts |
| **`flash-fanout-workflow`** | Custom Skill (8/10) | Phase 4 | Parallel `flash` module sweep (error paths, docstrings, edge cases) → `pro` synthesis |
| **`free-second-opinion-review`** | Custom Skill (9/10) | Phase 4 | Public-repo cross-model audit via OpenCode `oc` ($0 ZDR models) + `repomix --compress` |
| **`ce-simplify-code` + `ce-code-review` + `ce-compound`** | Compound Eng (temp) | Phase 4 | Prune complexity, final pre-release review, capture durable lessons/tests |
| **`quota-and-context-audit`** | Custom Skill (10/10) | Phase 4 | Verify `<2 KB` `AGENTS.md`, `rtk gain` savings, `<=2` MCPs, `$0` overage guardrails |
| **`superpowers:verification-before-completion` & `finishing-a-development-branch`** | Superpowers | Phase 4, 5 | Fresh green command proof before tagging `v0.1.0` and cleanly landing branches |
| **`agy-coding-kit` Hooks** | Always-On Plugin | All | `token-guard`, `rtk-rewrite`, `quality-gate`, `stop-gate-and-notify` |
| **`gtm-kit` (`linkedin-research`, `linkedin-post`, `write-clearer`, `humanizer`) + `ce-noslop` + `ce-retro`** | Launch Plugins (P5 only) | Phase 5 | Crisp human-sounding launch posts, portfolio case study, and final project retro |
