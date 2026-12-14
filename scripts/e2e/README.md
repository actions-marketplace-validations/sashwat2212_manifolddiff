# E2E Networks Spot GPU Operator Runbook (`scripts/e2e`)

Preemption-resilient batch runner, 2-layer billing kill-switch, and Triton Fisher-Rao benchmark
for computing the 6 flagship **ManifoldDiff** Atlas studies within a strict **≤ ₹500 INR**
(incl. 18% GST + egress) budget on a single E2E Networks Spot A100-80G node.

---

## 1. Mandatory 1% Local Dry-Run (Apple M5 / CPU)

Always verify the full pipeline, Schema v1.0 Parquet/JSON serialization, `SHA256SUMS.txt`
integrity, R2/HF dry-run sync, and kill-switch path locally **before** provisioning any paid GPU:

```bash
# End-to-end 6-study local dry-run (< 15s on Apple M5)
uv run python -m scripts.e2e.run_atlas_batch --dry-run --out /tmp/manifolddiff-dry-run

# Local Fisher-Rao benchmark & numerical parity check (atol=1e-4, rtol=1e-4)
uv run python -m scripts.e2e.benchmark_triton --dry-run
```

---

## 2. Provisioning an E2E Networks Spot A100-80G

1. Provision a **Spot A100-80G** node in E2E MyAccount (do **not** attach extra persistent block
   volumes or reserved floating IPs unless strictly required).
2. Install dependencies on the node via `uv`:
   ```bash
   uv sync --extra hf --extra quant --extra triton --extra e2e
   ```
3. Export required credentials (never commit secrets or echo them to logs):
   ```bash
   # Layer 1 E2E REST API Kill-Switch (required for live node termination)
   export E2E_API_KEY="..."
   export E2E_AUTH_TOKEN="..."
   export E2E_PROJECT_ID="..."
   export E2E_NODE_ID="..."

   # Pure-Python Cloudflare R2 artifact sync via boto3 (no rclone binary needed)
   export R2_ACCOUNT_ID="..."
   export R2_ACCESS_KEY_ID="..."
   export R2_SECRET_ACCESS_KEY="..."
   export R2_BUCKET="manifolddiff-atlas"

   # Optional Hugging Face Hub dataset upload & gated DINOv3 access
   # (if omitted, vision-vit-vs-convnext automatically uses ungated facebook/dinov2-base)
   export HF_TOKEN="..."
   ```

---

## 3. Running, Monitoring & Resuming After Preemption

Run the batch inside `tmux` or `screen` so SSH disconnects do not interrupt execution:

```bash
uv run python -m scripts.e2e.run_atlas_batch \
  --out ./e2e_artifacts \
  --r2-prefix manifolddiff-atlas/v1 \
  --hf-repo <your-user>/manifolddiff-atlas

# Optional: capture A100 Triton vs Chunked PyTorch vs Naive Dense benchmark
uv run python -m scripts.e2e.benchmark_triton \
  --vocab-size 128000 --hidden-dim 2048 --probes 32 --chunk-size 4096 \
  --json-out ./e2e_artifacts/triton_bench.json \
  --md-out ./e2e_artifacts/triton_bench.md
```

### Preemption & Teardown Guarantees
- **Per-Study Atomic Checkpoints:** Each completed study writes
  `<out>/reports/<study_id>/.completed.json` atomically and uploads immediately to R2/HF.
  Restarting the command against the same `--out` directory automatically skips completed studies.
- **`SIGTERM` + `try / finally` 2-Layer Kill-Switch:**
  1. **Layer 1 (Primary):** Calls `DELETE https://api.e2enetworks.com/myaccount/api/v1/nodes/{node_id}/`
     with Bearer auth and 3 exponential-backoff retries — terminating compute **and** node billing.
  2. **Layer 2 (Fallback):** If Layer 1 fails after all retries, runs `sudo -n poweroff` and logs an
     urgent audit reminder.

---

## 4. Mandatory 2-Minute MyAccount Zero-Resource Audit

> **Warning:** OS `poweroff` alone does **not** stop E2E Networks storage or IP billing.

Immediately after every Spot run completes (or preempts), open the E2E MyAccount Console and verify:

- [ ] **0 active nodes** (Spot & On-Demand Compute)
- [ ] **0 orphaned block volumes** / unattached storage disks
- [ ] **0 reserved IPs** / floating IPs retained on account
- [ ] **Total billing ≤ ₹500 INR** (including **18% GST + egress**)
