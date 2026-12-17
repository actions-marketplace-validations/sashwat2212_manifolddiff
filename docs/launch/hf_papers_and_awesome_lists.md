# Hugging Face Papers (`arXiv:2603.28764`) & Awesome-List PR Templates

---

## 1. Hugging Face Papers (`https://huggingface.co/papers/2603.28764`)
1. Visit `https://huggingface.co/papers/2603.28764` (logged into Hugging Face).
2. Click **Add Community Implementation / GitHub Repository** (or post in the Paper Discussion):
   - **GitHub:** `https://github.com/sashwat2212/manifolddiff`
   - **Demo Space / Live Atlas:** `https://manifolddiff-atlas.sashwat2212.workers.dev` (or `https://huggingface.co/spaces/sashwat2212/manifolddiff-atlas`)
   - **Comment:**
     > Open-source Apache-2.0 Python / PyTorch / Triton implementation & interactive 3D Web Atlas for Metric Similarity Analysis (`d_SR`, continuous pullback, and statistical-manifold Fisher-Rao pullback): https://github.com/sashwat2212/manifolddiff (`pip install manifolddiff`). Includes reproductions of Rich-vs-Lazy and RNN-vs-SSM plus live NVIDIA L4 studies on `Qwen/Qwen2.5-3B` (BF16 vs. NF4, Base vs. Instruct, PEFT LoRA `r=16`) and `DINOv2` vs. `ConvNeXt`: https://manifolddiff-atlas.sashwat2212.workers.dev

---

## 2. Awesome-List PR Line Items (Copy-Paste)

### `awesome-mechanistic-interpretability` / `awesome-representation-similarity`
```markdown
- [ManifoldDiff](https://github.com/sashwat2212/manifolddiff) — Python / PyTorch / Triton intrinsic Riemannian & Fisher-Rao geometry `git diff` for neural checkpoints, LoRA adapters, and quantized LLMs implementing NeurIPS 2026 Best Paper Metric Similarity Analysis (`arXiv:2603.28764`), with a fused vocab-chunked Triton kernel and live 3D Web Atlas.
```

### `awesome-pytorch` / `awesome-llm`
```markdown
- [ManifoldDiff](https://github.com/sashwat2212/manifolddiff) — Intrinsic geometry checkpoint diffing (PyTorch + fused `@triton.jit` Fisher-Rao kernel + 3D DuckDB-WASM Web Atlas) for evaluating LoRA fine-tunes and 4-bit quantization drift (`pip install manifolddiff`).
```
