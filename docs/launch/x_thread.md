# X (Twitter) Launch Thread — ManifoldDiff v0.2.0

**5-tweet technical thread** (each tweet <= 280 chars; attach `atlas_dark.png` to Tweet 1 and Triton benchmark table screenshot to Tweet 3).

---

### Tweet 1 (The Hook + Live URL)
Quantize Qwen2.5-3B from BF16 to 4-bit NF4 and by layer 30 Linear CKA still says the models are 0.9230 similar.

Fisher-Rao Metric Similarity Analysis (#NeurIPS2026 Best Paper, arXiv:2603.28764) says intrinsic similarity fell to 0.0840 (+0.8390 gap).

Meet ManifoldDiff:
https://manifolddiff-atlas.sashwat2212.workers.dev

### Tweet 2 (What It Is)
ManifoldDiff is an intrinsic geometry `git diff` for neural checkpoints, LoRA adapters, and quantized models (Python / PyTorch / Triton, Apache-2.0).

Two engines:
- Engine A: Continuous Riemannian pullbacks (ViT/ConvNeXt, RNN/SSM)
- Engine B: Fisher-Rao pullbacks on the token simplex (LLMs/LoRA/NF4)

### Tweet 3 (Systems Engineering: Triton + 3-Tier AD)
Real checkpoints break naive JVP (FlashAttention, 4-bit NF4) and blow up VRAM at V=128k.

ManifoldDiff ships a 3-tier AD dispatcher + a vocab-chunked fused @triton.jit kernel on NVIDIA L4:
- 31.2x lower aux buffer (62.50 -> 2.00 MiB at V=128k)
- 2.25x–2.38x faster than Chan FP64 chunked PyTorch
- Parity PASS (1e-4)

### Tweet 4 (Zero-Server-Cost 3D Atlas)
The 3D Model Geometry Atlas runs on $0/mo Cloudflare Workers Static Assets (586 req/s, 100% 200s under live load test):
- 6 real NVIDIA L4 studies (Qwen2.5-3B NF4/Instruct/LoRA, DINOv2 vs ConvNeXt, paper repros)
- Lazy DuckDB-WASM SQL inspector
- 100% offline Drop-Your-Own .parquet/.json

### Tweet 5 (Install + Credits)
Try it locally or inspect the live L4 studies:
- Live Atlas: https://manifolddiff-atlas.sashwat2212.workers.dev
- Code: https://github.com/sashwat2212/manifolddiff
- PyPI: `pip install manifolddiff`

Built on the foundational Metric Similarity Analysis paper by N. Alex Cayco-Gajic & Arthur Pellegrino (ENS–PSL, #NeurIPS2026).
