## Summary
- What changed and why?

## Verification Checklist
- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass
- [ ] `uv run pyright --pythonpath .venv/bin/python` and `uv run ty check src tests scripts` pass
- [ ] `uv run pytest -q` passes (with new tests covering any behavior change or bug fix)
- [ ] If `ui/` or `edge/` changed: `npm run typecheck`, `npm test`, and `npm run build` pass
- [ ] `sg scan` passes with `0` findings
- [ ] No secrets, tokens, or proprietary weights committed
