# Marketing, Distribution & Go-To-Market (GTM) Playbook — `ManifoldDiff`

> **Document ID:** `MDIFF-GTM-006` | **Version:** `1.0` | **Status:** Draft for Approval  
> **Parent Index:** [00_master_charter_and_scope.md](file:///Users/sashwatsinha/.gemini/antigravity-cli/brain/463b2821-8dc0-446a-bd1b-e494c4c5e4cc/00_master_charter_and_scope.md)  
> **Launch Window:** Pre-Launch Teasers **Dec 20–26** · Main Launch **Dec 28–29, 2026** (while NeurIPS 2026 Best Paper reading lists are still trending on X & LinkedIn)

---

## 1. Core Positioning & Messaging Architecture

- **One-Liner (GitHub / PyPI / Bio):**  
  *`ManifoldDiff` (Python / PyTorch / Triton) — Intrinsic geometry `git diff` for neural checkpoints, LoRAs & quantized models, implementing NeurIPS 2026 Best Paper Metric Similarity Analysis (`arXiv:2603.28764`).*
- **The Irresistible Hook ("The CKA Mirage"):**  
  *"Your NF4 quantized model has **0.97 CKA** and identical perplexity — so why did it silently break in production? Because CKA is blind to intrinsic manifold distortion. NeurIPS 2026's Best Paper proved why; we turned it into a PyTorch/Triton CLI and a live 3D Web Atlas running at `$0/mo`."*
- **Visual Hook (The 5-Second Scroll-Stopper):**  
  A crisp screen-recorded toggle in the live 3D Atlas switching the exact same `Qwen2.5-3B` BF16-vs-NF4 checkpoint pair from **"What CKA Sees"** (flat, deceptively calm green plane at `~0.97`) to **"What MSA Sees"** (dramatic mid-layer geometric distortion ridge exposed by Fisher-Rao pullback).
- **Mandatory Disambiguation:** Always include `(Python/PyTorch/Triton)` near the first mention so readers immediately distinguish it from Julia's `ManifoldDiff.jl`.

---

## 2. Hero Asset Checklist (Prepared Days 12–13 Before Pressing Publish)

1. **30-Second Silent-Friendly Demo Video (MP4/GIF, 60 fps, crisp captions):**
   - `0:00–0:05`: Terminal runs `manifolddiff diff Qwen2.5-3B Qwen2.5-3B-NF4 --engine statistical` (Triton kernel badge + layer table highlighting high CKA vs. high `msa_distance`).
   - `0:05–0:14`: Live Web URL opens in `<500 ms` → click toggle **"CKA View → MSA View"** → 3D curvature surface morphs dramatically.
   - `0:14–0:22`: Click Layer 18 → synchronized eigen-spectrum updates → switch to LoRA rank sweep (`r=4 → 16 → 64`).
   - `0:22–0:27`: Drag-and-drop a local `.parquet` report into the browser ("100% client-side DuckDB-WASM — your weights never leave your laptop").
   - `0:27–0:30`: Clean end card: `pip install manifolddiff` · Live Atlas URL · GitHub URL.
2. **4 High-Resolution Static Figures (1200×675 OpenGraph & LinkedIn Carousel):**
   - Fig 1: Side-by-side **CKA vs. MSA Divergence Plot** (BF16 vs. NF4 + LoRA `r=4/16/64`).
   - Fig 2: **Vocabulary-Chunked Triton Fisher-Rao Kernel** memory & speedup bar chart (`<15 MB` HBM vs. `524 MB` naive; `≥2.5×` speedup on A100).
   - Fig 3: **Zero-Server-Cost Crash-Proof Architecture Diagram** (Mermaid/Excalidraw clean PNG — massive LinkedIn & HN engineering bait).
   - Fig 4: **NeurIPS 2026 `arXiv:2603.28764` Reproduction Verification Table** (proving mathematical fidelity, not a toy wrapper).
3. **Production `README.md`:**
   - Badges (CI, PyPI, Apache-2.0, Live Atlas URL, arXiv:2603.28764), 30s GIF above the fold, 3-command quickstart, benchmark tables, Mermaid architecture, Citation BibTeX, and explicit disambiguation note.

---

## 3. Three-Phase GTM Execution Calendar

### Phase A — Build-in-Public Pre-Launch (Days 5–12: Dec 20–27)
*Goal: Warm up X & LinkedIn algorithms and earn early beta feedback without spoiling the full launch.*
- **Teaser #1 (Day 6 — Post-E2E Triton Benchmark):** Short X post + LinkedIn update sharing the pure engineering story: *"Tried running forward-mode JVP for the NeurIPS 2026 Best Paper (`arXiv:2603.28764`) on an LLM — FlashAttention threw `NotImplementedError` and naive logit tangents ate 524 MB HBM. Here's the vocabulary-chunked `@triton.jit` Fisher-Rao kernel that dropped it to <15 MB."* (Include kernel tiling diagram.)
- **Teaser #2 (Day 9 — 3D Atlas Sneak Peek):** 8-second clip of the CKA → MSA 3D surface toggle with *"Shipping open-source next week — zero servers, 100% Cloudflare Static Assets + DuckDB-WASM."*
- **Teaser #3 (Day 11 — Systems Engineering Angle):** Share the `hey` 10,000-request load test + static-first architecture lesson (*"Why putting free Cloudflare Workers/Redis on your viral demo's read path will crash your launch at 33k visitors — and how we engineered `$0/mo` survivability"*).

### Phase B — Launch Week Channel-by-Channel Playbook (Days 13–14: Dec 28–29)

> **Copy Production Workflow:** Enable `gtm-on` (`agy plugin enable gtm-kit`) + temporary `ce-noslop` → run **`linkedin-research`** (verify sharpest live `#NeurIPS2026` hooks) → draft with **`linkedin-post`** / **`aryan-linkedin-post`** → pass EVERY post and README section through **`write-clearer`**, **`humanizer`**, and **`ce-noslop`** so every sentence reads like a sharp staff engineer, with zero AI clichés → run **`gtm-off`** immediately after.

| Channel | Timing (IST / US ET) | Format & Hook | Specific Execution Tactics |
| :--- | :--- | :--- | :--- |
| **1. Respectful Paper Author Outreach** | Launch Day T-2 hrs | Short, humble DM/email to **N. Alex Cayco-Gajic** & **Arthur Pellegrino** (ENS–PSL) | Share the live Atlas URL + `arXiv:2603.28764` reproduction table + `CITATION.cff`; invite feedback/corrections on any equation or naming. *(Often earns an organic retweet/endorsement if respectful and mathematically faithful!)* |
| **2. X (Twitter) 5-Tweet Technical Thread** | **Dec 28, 7:30 PM IST** *(9:00 AM US ET)* | **T1:** 30s Demo Video + "The CKA Mirage" hook + Live URL.<br/>**T2:** Why discrete tokens break naive JVP → Fisher-Rao pullback + 3-tier AD dispatcher.<br/>**T3:** Chunked `@triton.jit` kernel (`524 MB → <15 MB` HBM, speedup chart).<br/>**T4:** Crash-proof `$0/mo` Static Assets + lazy DuckDB-WASM + offline Drop-Your-Own-Report.<br/>**T5:** `pip install manifolddiff`, GitHub repo, credit to ENS–PSL authors (`#NeurIPS2026`). | Put GitHub & Live URL cleanly in T1 & T5; reply to every technical question within 15 min for the first 3 hours. |
| **3. LinkedIn Engineering Deep Dive** | **Dec 28, 8:00 PM IST** *(9:30 AM US ET)* | Native 30s video (or 5-slide high-res PDF carousel) + structured senior engineering post covering: (1) NeurIPS 2026 Best Paper problem, (2) 3 engineering traps solved (FlashAttn JVP, 524 MB logit HBM, 100k Worker 429 crash), (3) benchmark findings on LoRA & NF4, (4) portfolio progression (`loraspec` → `ManifoldDiff`). | Put GitHub + Live Atlas URL in first comment (or clean link depending on `linkedin-research` guidance); zero hashtags spam (3 max: `#NeurIPS2026 #MLSystems #OpenSource`). |
| **4. Hacker News (`Show HN`)** | **Dec 29, 7:30 PM IST** *(9:00 AM US ET)* | Title: `Show HN: ManifoldDiff – Intrinsic geometry git diff for neural checkpoints (NeurIPS 2026 MSA)` | Link directly to the Live Atlas URL (or GitHub README with live link at top); immediately post a concise, zero-hype engineering comment detailing the math, Triton chunking, and static-first `$0` architecture + invite critique. |
| **5. Reddit (`r/MachineLearning` [P] & `r/LocalLLaMA`)** | **Dec 29, 8:30 PM IST** | **`r/MachineLearning` (`[P]`):** Lead with `arXiv:2603.28764` reproduction, $d_{\text{SR}}$ math, and Triton Fisher-Rao benchmarks.<br/>**`r/LocalLLaMA`:** Lead with **"What NF4 quantization & LoRA ranks actually do inside Qwen2.5-3B"** + live 3D Atlas + Drop-Your-Own-Report. | Tailor angle per subreddit; include exact reproduction commands and honest limitations (e.g., single-GPU scope in `v0.1.0`). |
| **6. Hugging Face & alphaXiv Ecosystem** | **Dec 28** | Publish Flagship Atlas dataset on **Hugging Face Datasets** (`manifolddiff-neurips2026-atlas`) with rich Dataset Card linking back to GitHub & Live URL; post concise implementation comment on **`arXiv:2603.28764`'s alphaXiv page**. | Captures high-intent researchers actively reading the Best Paper right now. |

### Phase C — Portfolio Case Study & 7-Day Post-Launch Triage (Dec 29 – Jan 5)
1. **Portfolio Case-Study Page (`docs/portfolio_case_study.md` → personal site):**
   - **Structure:** Executive Problem → Mathematical Insight (`arXiv:2603.28764`) → Key Engineering Trade-offs (3-tier AD, chunked Triton kernel, static-first `$0` architecture) → Verified Benchmarks & Load-Test Proof (`hey` 10k reqs, `0` errors) → Security & Supply-Chain Rigor → Live Demo Embed + GitHub + PyPI links.
   - Explicitly ties into your broader ML systems arc alongside **`loraspec`** and **`DASV`**.
2. **7-Day Maintainer Triage Discipline:**
   - Respond to every GitHub Issue / PR / HN / Reddit comment within 24 hours.
   - Label community feature requests cleanly (`good first issue`, `v0.2.0`) and ship a fast `v0.1.1` polish patch if real users report edge-case model architectures.
   - Publish a 1-week retrospective post ("What happened when 10k engineers hit our `$0/mo` NeurIPS 2026 Web Atlas — traffic graphs, bugs caught, and `v0.2.0` roadmap").

---

## 4. GTM KPIs & Tracking (Zero-PII)

| Metric | Tool | 7-Day Target | 30-Day Target |
| :--- | :--- | :---: | :---: |
| GitHub Stars / Forks | GitHub Traffic | 75+ / 10+ | 150–500+ / 25+ |
| PyPI Installs | `pypistats` | 200+ | 500–2,500+ |
| Live Atlas Unique Visitors | Cloudflare Web Analytics | 1,000+ | 2,000–15,000+ |
| X + LinkedIn Impressions | Native Analytics | 15,000+ | 25,000–150,000+ |
| Server Crashes / Overage Cost | Cloudflare + E2E Console | **0 crashes / $0** | **0 crashes / $0** |
