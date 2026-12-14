---
trigger: model_decision
description: Load when editing Triton CUDA kernels (src/manifolddiff/kernels/) or E2E Networks GPU batch orchestration scripts (scripts/e2e/).
---
# Triton Kernel & E2E Networks GPU Guardrails

## Triton Fisher-Rao Kernel
- NEVER materialize full logit tangents $\Delta Z \in \mathbb{R}^{B \times V \times k}$ in HBM.
- Stream vocabulary in `BLOCK_V` tiles with online log-sum-exp softmax and FP32 accumulators (cast final $k \times k$ covariance to `float64`); mask non-power-of-two boundary tiles cleanly.
- Maintain bit-accurate `ReferencePyTorchBackend` parity within `atol=1e-4, rtol=1e-4` across CPU/MPS/CUDA.

## E2E Networks Spot GPU Billing Safety
- Budget cap: `<= ₹500 INR` total (remember listed E2E rates exclude **18% GST + egress**).
- Always pass a 1% `--dry-run` locally on Apple M5 before provisioning any paid GPU.
- Upload every completed study immediately via pure-Python `boto3` (R2 S3 API) / `huggingface_hub` (never rely on OS `rclone`/`e2ectl`).
- OS `poweroff` does NOT stop E2E storage/IP billing: `try/finally` + `SIGTERM` handler MUST invoke E2E REST API `terminate_node` (3 retries) before `sudo poweroff`, followed by a manual zero-node/zero-volume/zero-IP MyAccount audit.
