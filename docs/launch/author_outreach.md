# Author Outreach — ENS–PSL (N. Alex Cayco-Gajic & Arthur Pellegrino)

**Channel:** Email / X DM (concise, respectful, engineering-first — no hype).

---

**Subject:** Open-source PyTorch/Triton implementation & interactive 3D Atlas for Metric Similarity Analysis (arXiv:2603.28764)

Hi Alex and Arthur,

Congratulations on the NeurIPS 2026 Best Paper award for *Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds*.

I built an Apache-2.0 Python / PyTorch / Triton toolkit and interactive 3D Web Atlas called **ManifoldDiff** implementing Metric Similarity Analysis ($d_{\mathrm{SR}}$, continuous pullback metrics, and statistical-manifold Fisher-Rao pullbacks) for comparing real Hugging Face checkpoints, LoRA adapters, and 4-bit quantized LLMs:

- **Live 3D Model Geometry Atlas:** https://manifolddiff-atlas.sashwat2212.workers.dev
- **GitHub Repository:** https://github.com/sashwat2212/manifolddiff
- **PyPI:** `pip install manifolddiff`

It includes reproductions of the Rich-vs-Lazy and RNN-vs-SSM experiments alongside live NVIDIA L4 Fisher-Rao studies on `Qwen/Qwen2.5-3B` (BF16 vs. NF4, Base vs. Instruct, PEFT LoRA `r=16`) and `DINOv2` vs. `ConvNeXt`, plus a vocabulary-chunked fused Triton Fisher-Rao kernel (`chunk_size=4096`) and strict `float64` SPD eigensolver. Both the paper and `arXiv:2603.28764` are cited prominently in the README and `CITATION.cff`.

If you spot any mathematical conventions you'd like adjusted or have a benchmark pair you'd like added to the public Atlas, I'd be very happy to incorporate your feedback.

Best regards,  
Sashwat Sinha  
https://github.com/sashwat2212/manifolddiff
