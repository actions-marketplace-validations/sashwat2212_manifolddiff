# Contributing to ManifoldDiff

We welcome contributions across core mathematical engines, Triton kernels, model adapters, benchmarks, and the 3D Web Atlas.

## Local Setup

```bash
uv sync --all-groups
uv run manifolddiff verify-env
```

## Quality Gates (Required Before Opening a PR)

```bash
make lint   # ruff format --check, ruff check, pyright (strict), ty check
make test   # pytest with coverage
```

## Engineering Standards

- Follow strict TDD for new metrics, engines, and parsers.
- All SPD eigenproblems and reductions MUST run in `torch.float64`.
- Never weaken safe-by-default checkpoint loading (`safetensors`, `weights_only=True`, `trust_remote_code=False`).
- Keep web-served static assets strictly `<= 20 MiB` per file and read-only on the public read path.
