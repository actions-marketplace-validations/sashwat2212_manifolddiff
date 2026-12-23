# Product Hunt Launch Kit — ManifoldDiff

- **Name:** `ManifoldDiff`
- **Tagline (58 chars, limit 60):** `Intrinsic geometry git diff for LLM checkpoints & LoRAs`
- **URL:** `https://manifolddiff-atlas.sashwat2212.workers.dev`
- **GitHub URL:** `https://github.com/sashwat2212/manifolddiff`
- **Pricing:** Free & Open Source (`Apache-2.0`)
- **Topics:** `Artificial Intelligence`, `Developer Tools`, `Open Source`, `Machine Learning`
- **Thumbnail / OG Image:** `docs/assets/og-card.png` (`1280×640`)

---

## Product Description (240 chars)
ManifoldDiff is an open-source Python / PyTorch / Triton toolkit and 3D Web Atlas implementing NeurIPS 2026 Best Paper Metric Similarity Analysis (MSA) to catch hidden geometry collapse in LoRA adapters, 4-bit quantized LLMs, and vision models.

---

## Maker's First Comment (Ready to Paste)
Hey Product Hunt! 👋

I built **ManifoldDiff** after reading the NeurIPS 2026 Best Paper on **Metric Similarity Analysis (MSA)** (`arXiv:2603.28764`, Cayco-Gajic & Pellegrino).

The paper proves something every ML engineer who has quantized a model or merged a LoRA has felt: standard metrics like **CKA** can say two checkpoints are **`0.9230` similar** while their intrinsic sensitivity geometry has actually collapsed (**Fisher-Rao MSA drops to `0.0840`** on `Qwen/Qwen2.5-3B` BF16 vs. 4-bit NF4 at `model.layers.30`, `+0.8390` blind-spot gap).

**What's inside ManifoldDiff (100% Apache-2.0):**
- **Python SDK & CLI (`pip install manifolddiff`):** Continuous Riemannian pullbacks + Fisher-Rao statistical pullbacks with a 3-tier AD dispatcher that handles FlashAttention, PEFT LoRAs, and 4-bit NF4 weights without crashing.
- **Fused `@triton.jit` Fisher-Rao Kernel:** Vocabulary-chunked CUDA kernel cutting auxiliary HBM **`31.2×`** at `V = 128k` (`62.50 -> 2.00 MiB`) and running `2.25×–2.38×` faster than Chan FP64 chunked PyTorch on NVIDIA L4.
- **Interactive 3D Model Geometry Atlas (`$0/mo` on Cloudflare Edge):** Explore 6 real NVIDIA L4 studies in 3D, run read-only DuckDB-WASM SQL queries right in the browser, or **drag-and-drop your own local `.parquet` report** 100% offline in browser RAM.
- **GitHub Action CI Gate:** Drop `uses: sashwat2212/manifolddiff@v0.2.0` into your repo to fail PRs when a quantization or LoRA run exceeds your `d_SR` threshold.

Would love your feedback on the 3D Atlas and which Hugging Face checkpoints you want diffed next!

---

## Gallery Slide Captions (4 Slides)
1. **`docs/assets/og-card.png`** — *"Linear CKA at layer 30 says 0.9230 similar; Fisher-Rao MSA exposes a +0.8390 geometry collapse on 4-bit Qwen2.5-3B."*
2. **`docs/assets/atlas-preview.png`** — *"Interactive 3D Model Geometry Atlas comparing 6 real NVIDIA L4 checkpoint studies with zero-WASM Tier-0 loading."*
3. **Screenshot of DuckDB-WASM SQL Explorer (`5 rows · 49.5 ms`)** — *"Lazy single-threaded DuckDB-WASM SQL explorer querying Parquet shards directly in browser RAM."*
4. **Screenshot of Triton L4 Benchmark Table** — *"Vocab-chunked fused Triton Fisher-Rao kernel: 31.2× smaller auxiliary HBM at V=128k, verified to 1e-4."*
