# Hacker News (Show HN) & Reddit Launch Copy

---

## 1. Hacker News (`Show HN`)

**Title:** `Show HN: ManifoldDiff – Intrinsic Riemannian geometry git diff for LLM checkpoints (PyTorch/Triton)`  
**URL:** `https://manifolddiff-atlas.sashwat2212.workers.dev`

**First Comment (Author Context):**
Hi HN — I built ManifoldDiff to turn Metric Similarity Analysis (MSA, the NeurIPS 2026 Best Paper by Cayco-Gajic & Pellegrino, `arXiv:2603.28764`) into a usable ML systems tool for comparing real checkpoints (LoRA adapters, 4-bit NF4 quantization, Base vs. Instruct, and vision backbones).

The core problem: standard representation metrics like CKA compare extrinsic Euclidean embeddings and routinely miss severe intrinsic geometry distortion. On a real NVIDIA L4 run comparing `Qwen/Qwen2.5-3B` (BF16) vs. 4-bit NF4 (`float32` compute), layer 0 stays aligned (`CKA 0.9987 / MSA 0.8719`), but by `model.layers.30` Linear CKA still reports `0.9230` while Fisher-Rao MSA Similarity collapses to `0.0840` (peaking at $d_{\mathrm{SR}} = 0.9676$ at layer 10, a `+0.8390` gap at layer 30).

A few engineering details that might be interesting to HN:
- **3-tier AD dispatcher (`exact_dual_jvp` -> `local_vjp` -> `central_fd`):** FlashAttention and `bitsandbytes` NF4 layers break forward-mode JVP; the dispatcher detects this and falls back cleanly while recording the exact AD tier in Parquet provenance.
- **Vocab-chunked fused `@triton.jit` Fisher-Rao kernel:** Avoids materializing `(B, V, k)` tangent tensors at `V = 128k` (`2.00 MiB` aux buffer vs. `62.50 MiB` naive dense, `31.2x` reduction; `26.56 ms` vs. `59.69 ms` Chan FP64 chunked PyTorch on NVIDIA L4 = `2.25x` speedup; `atol=1e-4, rtol=1e-4` parity).
- **Strict `float64` SPD solver:** Tikhonov damping + Cholesky/`eigh` fallback so generalized eigenvalues don't silently go negative on ill-conditioned layers.
- **`$0/mo` static-first 3D Atlas:** Served from Cloudflare Workers Static Assets with binary `mesh.bin` + Parquet bundles. DuckDB-WASM is lazy-loaded only when the user opens the SQL drawer (`0` bytes WASM on initial render), and the "Drop Your Own Report" tab inspects local `.parquet`/`.json` files purely in browser RAM.

GitHub (Apache-2.0): https://github.com/sashwat2212/manifolddiff  
PyPI: `pip install manifolddiff`

Happy to answer questions on the Fisher-Rao pullback math, Triton kernel, or static-first DuckDB-WASM setup.

---

## 2. Reddit `r/MachineLearning` (`[P]`)

**Title:** `[P] ManifoldDiff: PyTorch/Triton implementation & interactive 3D Atlas for NeurIPS 2026 Best Paper Metric Similarity Analysis (arXiv:2603.28764)`

**Body:**
I implemented **ManifoldDiff** (Apache-2.0), a Python / PyTorch / Triton toolkit and interactive 3D Web Atlas for **Metric Similarity Analysis (MSA)** (*Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds*, Cayco-Gajic & Pellegrino, NeurIPS 2026, `arXiv:2603.28764`).

- **Live 3D Atlas (6 NVIDIA L4 studies):** https://manifolddiff-atlas.sashwat2212.workers.dev
- **GitHub:** https://github.com/sashwat2212/manifolddiff
- **Install:** `pip install manifolddiff`

**Measured NVIDIA L4 Results (CKA vs. MSA Blind-Spot Gaps):**
- `Qwen/Qwen2.5-3B` BF16 vs. 4-bit NF4 (8L, Fisher-Rao, `fp32` compute): Mean CKA `0.8671`, Max $d_{\mathrm{SR}}$ `0.9676`, Max Gap `+0.8390` (`model.layers.30`: CKA `0.9230` vs. MSA Sim `0.0840`; `model.layers.0` stays aligned at `0.9987` / `0.8719`)
- `Qwen/Qwen2.5-3B` Base vs. Instruct (8L, Fisher-Rao): Mean CKA `0.8647`, Max $d_{\mathrm{SR}}$ `0.8750`, Max Gap `+0.7897`
- `Qwen/Qwen2.5-3B` vs. PEFT LoRA `r=16` (8L, Fisher-Rao): Mean CKA `0.6739`, Max $d_{\mathrm{SR}}$ `0.9121`, Max Gap `+0.6891`
- `DINOv2-base` vs. `ConvNeXt-base` (4L, Continuous Pullback): Mean CKA `0.8674`, Max $d_{\mathrm{SR}}$ `0.7645`, Max Gap `+0.6176`
- Paper reproductions: Rich vs. Lazy MLP (Sec. 4.1, Max $d_{\mathrm{SR}}$ `0.9814`) and Continuous RNN vs. Linear SSM (Sec. 4.2, Max $d_{\mathrm{SR}}$ `0.6532`)

**Systems Highlights:**
- Strict `float64` SPD generalized eigensolver ($d_{\mathrm{SR}}$, MSA Similarity, Hilbert projective, AIRM, Log-Euclidean, Bures-Wasserstein, Linear/RBF CKA, RSA, bootstrap CIs).
- Vocabulary-chunked fused `@triton.jit` Fisher-Rao kernel (`2.25x–2.38x` faster than Chan FP64 chunked PyTorch on NVIDIA L4; `31.2x` smaller aux buffer at `V=128k`).
- Safe-by-default checkpoint loader (`safetensors`, `weights_only=True`, `trust_remote_code=False`).

---

## 3. Reddit `r/LocalLLaMA`

**Title:** `I built an open-source Riemannian geometry "git diff" for LoRA adapters & 4-bit NF4 quants (with a live 3D Qwen2.5-3B Atlas)`

**Body:**
Ever wonder what 4-bit NF4 quantization or a `r=16` LoRA actually does to an LLM's internal geometry layer by layer?

I open-sourced **ManifoldDiff** (`pip install manifolddiff`, Apache-2.0) based on the NeurIPS 2026 Best Paper on Metric Similarity Analysis (`arXiv:2603.28764`). Instead of just checking cosine similarity or CKA (which often stay near `0.99` even when the local sensitivity geometry collapses), it computes Fisher-Rao pullback metrics across the next-token probability simplex.

On `Qwen/Qwen2.5-3B` (NVIDIA L4):
- **BF16 vs. 4-bit NF4:** Layer 0 stays aligned (`0.9987` CKA / `0.8719` MSA), but by `model.layers.30` CKA is still `0.9230` while Fisher-Rao MSA Similarity collapses to `0.0840` (`Max d_SR = 0.9676`, `+0.8390` gap).
- **Base vs. Instruct:** Max `d_SR = 0.8750` (CKA blind-spot gap `+0.7897`).
- **Base vs. LoRA `r=16`:** Max `d_SR = 0.9121` (CKA blind-spot gap `+0.6891`).

You can explore all 6 NVIDIA L4 studies in the browser (or drag-and-drop your own local `.parquet` diff reports with zero uploads):
- **Live 3D Atlas:** https://manifolddiff-atlas.sashwat2212.workers.dev
- **GitHub:** https://github.com/sashwat2212/manifolddiff
