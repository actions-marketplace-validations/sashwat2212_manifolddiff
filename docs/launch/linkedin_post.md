# LinkedIn Launch Post — ManifoldDiff v0.2.0

**Target audience:** ML systems engineers, LLM post-training / quantization engineers, research engineers, hiring managers.  
**Attachments to include:** `atlas_dark.png` (live 3D Atlas screenshot of `Qwen/Qwen2.5-3B` BF16 vs. NF4) or a 20-second screen recording of switching layers in the 3D Atlas.

---

### Draft Copy (Ready to Paste)

When you quantize `Qwen2.5-3B` from BF16 to 4-bit NF4, early layer 0 stays aligned (`0.9987` CKA / `0.8719` MSA) — **but by `model.layers.30`, Linear CKA still says the two models are `0.9230` similar.**

**Fisher-Rao Metric Similarity Analysis (MSA) says intrinsic similarity collapsed to `0.0840`** ($d_{\mathrm{SR}} = 0.9160$, peaking at `0.9676` at layer 10 — a **`+0.8390` blind-spot gap**).

That gap is why I built and open-sourced **ManifoldDiff** — an intrinsic geometry `git diff` for neural checkpoints, LoRA adapters, and quantized models, implementing the NeurIPS 2026 Best Paper (*Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds*, Cayco-Gajic & Pellegrino, `arXiv:2603.28764`).

**What broke when moving MSA from a theory paper to real LLMs & vision backbones:**
1. **Autodiff fails on real checkpoints:** FlashAttention and 4-bit NF4 `bitsandbytes` weights do not support `torch.func.jvp` out of the box. ManifoldDiff ships a 3-tier AD dispatcher (`exact_dual_jvp` -> `local_vjp` -> `central_fd`) that degrades gracefully without silent NaNs.
2. **Naive Fisher-Rao pullbacks blow up VRAM at modern vocab sizes:** Materializing a dense `(B, V, k)` tangent tensor at `V = 128,000` allocates `62.50 MiB` of auxiliary HBM per step. I wrote a vocabulary-chunked fused `@triton.jit` kernel (`chunk_size = 4096`, IEEE fp32 accumulation) that cuts the auxiliary buffer **`31.2x`** (`62.50 MiB -> 2.00 MiB`) and runs **`2.25x–2.38x` faster** than Chan FP64 chunked PyTorch on an NVIDIA L4 (`26.56 ms` vs `59.69 ms` at `V = 128k`, `7.25 ms` vs `17.25 ms` at `V = 32k`), verified to `atol=1e-4, rtol=1e-4`.
3. **Interactive web demos usually die on Hacker News traffic or burn cloud bills:** The 3D **Model Geometry Atlas** is 100% static-first on Cloudflare Workers Static Assets (`$0/mo`, unlimited reads). Three.js renders binary `mesh.bin` manifolds on load (`0` bytes WASM upfront), lazy-loads single-threaded DuckDB-WASM only when you open the SQL inspector, and lets you drop your own local `.parquet`/`.json` diff reports in browser RAM with zero server uploads. Under a live 1,000-request concurrency benchmark (`c = 50`), it held `586.6 req/s` with `1000/1000` HTTP 200s and `148 ms` p95 latency.

**Six real NVIDIA L4 studies are live right now:**
- `Qwen/Qwen2.5-3B` BF16 vs. 4-bit NF4 (`Max d_SR = 0.9676`, `Max CKA Gap = +0.8390`)
- `Qwen/Qwen2.5-3B` Base vs. Instruct (`Max d_SR = 0.8750`, `Max CKA Gap = +0.7897`)
- `Qwen/Qwen2.5-3B` Base vs. PEFT LoRA `r=16` (`Max d_SR = 0.9121`, `Max CKA Gap = +0.6891`)
- `DINOv2-base` vs. `ConvNeXt-base` (`Max d_SR = 0.7645`, `Max CKA Gap = +0.6176`)
- Plus the NeurIPS paper's Rich-vs-Lazy MLP and Continuous RNN-vs-SSM reproductions.

Everything is Apache-2.0, strict-typed (`ruff`, `pyright`, `ty`), security-audited (`ast-grep`, Semgrep across 9 rulesets, 0 CVEs), and published via PyPI OIDC Trusted Publishing.

- **Live 3D Atlas:** https://manifolddiff-atlas.sashwat2212.workers.dev
- **GitHub:** https://github.com/sashwat2212/manifolddiff
- **Install:** `pip install manifolddiff`

If you evaluate LoRA fine-tunes, quantization regressions, or alignment drift, try diffing two checkpoints and drop the `.parquet` into the Atlas. Curious what blind spots you see on your own models.

#MLSystems #PyTorch #Triton #NeurIPS2026 #OpenSource #LLM #Quantization #LoRA
