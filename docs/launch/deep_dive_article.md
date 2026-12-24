# Why CKA Missed an 83.9% Geometry Collapse in 4-bit Qwen2.5-3B — and Writing a Fused Triton Fisher-Rao Kernel to Measure It

*Substack / Dev.to / Medium Technical Deep-Dive — ManifoldDiff (`arXiv:2603.28764`)*

---

## The CKA Mirage in Production Checkpoints

When ML teams quantize a 3B–70B model to 4-bit NF4, attach a LoRA adapter, or run SFT/DPO alignment, the standard sanity check is **Linear CKA** or cosine similarity on hidden states. If CKA stays above `0.95`, most pipelines assume the internal representation barely moved.

On an NVIDIA L4 comparing `Qwen/Qwen2.5-3B` (BF16) against its 4-bit NF4 quantized counterpart (`float32` compute), early layer `model.layers.0` remains well-aligned (`CKA = 0.9987`, `MSA = 0.8719`), but as quantization drift compounds through depth, by `model.layers.30`:
- **Linear CKA:** **`0.9230`** (looks closely aligned)
- **Fisher-Rao Metric Similarity Analysis (MSA):** **`0.0840`** ($d_{\mathrm{SR}} = 0.9160$, peaking at $d_{\mathrm{SR}} = 0.9676$ at layer 10 — a **`+0.8390` CKA blind-spot gap**)

Why? Because CKA compares **extrinsic Euclidean coordinates** of activations. As proven in the **NeurIPS 2026 Best Paper** (*Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds*, Cayco-Gajic & Pellegrino, `arXiv:2603.28764`), two networks can have almost identical activation clouds while having completely different **local sensitivity geometry**—stretching some tangent directions by orders of magnitude while collapsing others.

That discrepancy is why I built and open-sourced **[ManifoldDiff](https://github.com/sashwat2212/manifolddiff)** (`pip install manifolddiff`, Apache-2.0) and the live **[3D Model Geometry Atlas](https://manifolddiff-atlas.sashwat2212.workers.dev)**.

---

## Turning Theory into Systems: Three Things That Broke on Real LLMs

### 1. Forward-Mode Autodiff Breaks on FlashAttention and 4-bit NF4
Computing a pullback metric $G_\varphi(p) = J_\varphi(p)^\top J_\varphi(p)$ along $k$ orthonormal tangent probes requires Jacobian-vector products (JVPs). On a toy MLP, `torch.func.jvp` works out of the box. On real Hugging Face checkpoints:
- **FlashAttention SDPA kernels** do not implement forward-mode dual tensors.
- **`bitsandbytes` 4-bit NF4 quantized layers** fail forward-mode AD completely.
- **`PeftModel` wrappers** obscure `inputs_embeds` behind `*args, **kwargs`.

ManifoldDiff solves this with a **3-tier AD dispatcher** (`src/manifolddiff/engines/dispatcher.py`):
1. `exact_dual_jvp`: Uses `torch.autograd.forward_ad.dual_level()` inside `sdpa_kernel(SDPBackend.MATH)` for exact machine-precision JVPs (used on `Qwen2.5-3B` Base vs. Instruct, PEFT LoRA `r=16`, and `DINOv2` vs. `ConvNeXt`).
2. `local_vjp`: Falls back when output dimension $< k$.
3. `central_fd`: RMS-scaled central finite differences with optional $h$ vs. $h/2$ convergence auditing (used automatically on 4-bit NF4 `bitsandbytes` weights without silent NaNs).

Every run stamps the exact AD tier into Schema v1.0 Parquet provenance so results are always reproducible.

### 2. Naive Fisher-Rao Pullbacks Blow Up HBM at `V = 128,000`
For language models, the output lives on the next-token probability simplex $\Delta^{V-1}$, so the natural intrinsic geometry is the **Fisher-Rao metric**:
$$G_{\mathrm{FR}}(x) = \sum_{w=1}^{V} p_w (\Delta z_w - \mu)(\Delta z_w - \mu)^\top, \quad \mu = \sum_{w=1}^{V} p_w \Delta z_w$$

If you materialize the dense logit tangents $\Delta Z \in \mathbb{R}^{B \times V \times k}$ at modern vocab sizes (`V = 128,000`, `k = 64`), you allocate **`62.50 MiB`** of auxiliary HBM per step just for the tangent buffer.

I wrote a **vocabulary-chunked fused `@triton.jit` kernel** (`src/manifolddiff/kernels/_triton_kernel.py`, `chunk_size = 4096`, IEEE fp32 accumulation) that tiles the vocabulary projection, online softmax, weighted mean, and $k \times k$ outer-product accumulation without ever materializing $(B, V, k)$.

Measured on **NVIDIA L4** (`torch 2.11.0+cu128`, `triton 3.6.0`, `atol=1e-4, rtol=1e-4`):
- **`V = 32,768, k = 32`:** `7.245 ms` vs. `17.252 ms` Chan FP64 chunked PyTorch (**`2.38×` faster**), `8.0×` lower aux buffer (`2.00` vs. `16.00 MiB`), parity **PASS** (`6.658e-05`).
- **`V = 128,000, k = 64`:** `26.559 ms` vs. `59.685 ms` Chan FP64 chunked PyTorch (**`2.25×` faster**), **`31.2×` lower aux buffer** (`2.00` vs. `62.50 MiB`), parity **PASS** (`3.114e-04`).

### 3. Ill-Conditioned Pullbacks Fail in `float32`
Real transformer layers have low effective rank. Running generalized eigendecomposition $A v = \lambda B v$ in `float32` produces negative eigenvalues and `LinAlgError`. ManifoldDiff casts every pullback to **`torch.float64`**, applies scale-preserving Tikhonov damping $G_\varepsilon = G + \varepsilon \frac{\mathrm{tr}(G)}{k} I_k$, attempts Cholesky whitening first, and falls back to clamped symmetric `eigh`.

---

## Six Real NVIDIA L4 Studies (Live in Your Browser)

| Study | Checkpoints | Mean CKA | Max $d_{\mathrm{SR}}$ | Max Blind-Spot Gap |
|---|---|---:|---:|---:|
| `qwen3b-bf16-vs-nf4` | `Qwen/Qwen2.5-3B` BF16 vs. 4-bit NF4 (`fp32` compute) | 0.8671 | **0.9676** | **+0.8390** |
| `qwen3b-base-vs-instruct` | `Qwen/Qwen2.5-3B` vs. `Instruct` | 0.8647 | **0.8750** | **+0.7897** |
| `qwen3b-lora-rank-sweep` | `Qwen/Qwen2.5-3B` vs. PEFT LoRA `r=16` | 0.6739 | **0.9121** | **+0.6891** |
| `vision-vit-vs-convnext` | `facebook/dinov2-base` vs. `convnext-base-224` | 0.8674 | **0.7645** | **+0.6176** |

---

## Hosting an Interactive 3D + SQL Observatory for `$0/mo`

Most ML web demos spin up a Python backend that crashes the moment a post hits Hacker News. The **Model Geometry Atlas** flips the architecture:
- **Tier-0 Static Assets (`0` bytes WASM on load):** Precomputed `summary.json` + binary Float32 `mesh.bin` served from Cloudflare Workers Static Assets (`586.6 req/s`, `1000/1000` HTTP 200, `148 ms` p95 under live load testing).
- **Tier-1 Lazy DuckDB-WASM:** Only downloads DuckDB-WASM when you expand the SQL Explorer, mounting the static `.parquet` shards in browser RAM (`5 rows` in `49.5 ms`, zero COOP/COEP headers).
- **100% Offline Drop-Your-Own-Report:** Drag any local `layers.parquet` or `summary.json` into the browser—zero bytes ever leave your machine.

---

## Try It in 60 Seconds
- **Live 3D Atlas:** https://manifolddiff-atlas.sashwat2212.workers.dev
- **GitHub (Apache-2.0):** https://github.com/sashwat2212/manifolddiff
- **PyPI:** `pip install manifolddiff`
- **Google Colab:** [One-Click Quickstart Notebook](https://colab.research.google.com/github/sashwat2212/manifolddiff/blob/main/notebooks/quickstart_colab.ipynb)
- **GitHub Action:** Drop `uses: sashwat2212/manifolddiff@v0.2.0` into your CI to gate LoRA/quantization PRs on `--fail-on-msa-distance`.
