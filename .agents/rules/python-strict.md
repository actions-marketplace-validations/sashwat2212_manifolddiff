---
trigger: glob
globs: "**/*.py"
---
# Python Strict & Mathematical Invariants

- Manage dependencies exclusively via `uv add` / `uv sync`; run tools via `uv run` (never activate `.venv` manually).
- Keep `ruff check`, `ruff format --check`, strict `pyright`, and `ty check src/` at **0 errors** before claiming done.
- All SPD regularizations ($G_\varepsilon = G + \varepsilon \frac{\text{tr}(G)}{k} I_k$), Cholesky whitenings, `eigvalsh` solves, and metric reductions MUST use `torch.float64`.
- Always separate `msa_distance` ($1 - \sqrt{\lambda_m/\lambda_1} \in [0, 1]$, lower = similar) from `msa_similarity` ($1 - d_{\mathrm{SR}}$, higher = similar) and `hilbert_distance` ($\ln(\lambda_1/\lambda_m)$).
- Never use `torch.func.vmap` over full Hugging Face `transformers` modules or `torch.func.jvp` under FlashAttention SDPA — route through the 3-tier AD dispatcher (`ExactDualJVP` w/ `SDPBackend.MATH` → `LocalVJP` → `CentralFD`).
- Default weight loading MUST enforce `use_safetensors=True`, `weights_only=True`, `trust_remote_code=False`.
- Write web-served `.parquet` files with `compression="NONE"` and enforce `<= 20 MiB` per file.
