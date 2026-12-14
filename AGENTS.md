# ManifoldDiff (`PUBLIC` Repository)

Python / PyTorch / Triton intrinsic geometry `git diff` for neural checkpoints, LoRA adapters & quantized models (NeurIPS 2026 Best Paper MSA, `arXiv:2603.28764`). Distinct from Julia's `ManifoldDiff.jl`.

## Layout
- `src/manifolddiff/` — Core Engines A & B, Triton Fisher-Rao kernel, `float64` SPD metrics, CLI/SDK, Parquet Schema v1.0
- `tests/` — TDD unit, mathematical invariance property tests & golden integration tests
- `scripts/e2e/` — Preemption-resilient E2E Spot GPU batch runner (2-layer API kill-switch)
- `ui/` — Vite + React + TS + Three.js + lazy DuckDB-WASM 3D Atlas (Cloudflare Workers Static Assets)
- `docs/` — BRD, FRD/NFR, Architecture, Math Verification, 14-Day Plan, Handoffs & GTM

## Canonical Commands
- Lint & format: `uv run ruff check . && uv run ruff format --check .`
- Typecheck: `uv run pyright && uv run ty check src/`
- Test: `uv run pytest -q`
- Build package: `uv build`
- UI checks: `npm --prefix ui run typecheck && npm --prefix ui run build`

## Hard Invariants
- Never read/commit lockfile noise, `.venv/`, `node_modules/`, `.env*`, or raw model weights.
- All SPD eigensolves & metric reductions MUST run in `torch.float64`; emit both `msa_distance` ($d_{\text{SR}} = 1 - \sqrt{\lambda_m/\lambda_1}$) and `msa_similarity` ($1 - d_{\text{SR}}$).
- Default checkpoint loading MUST enforce `use_safetensors=True`, `weights_only=True`, `trust_remote_code=False`.
- Web read path MUST make `0` Cloudflare Worker/Redis calls; every static asset `<= 20 MiB`.
- Apple M5 16 GB RAM: cap concurrent agents/worktrees to 2–3.

## Progressive Rules & Task Graph
- Scoped rules live in `.agents/rules/` (`python-strict.md`, `ui-atlas.md`, `triton-and-e2e.md`).
- Persistent task graph lives in `.beads/` (`bd ready`); session checkpoints in `.ai/handoff.md`.
