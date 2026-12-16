### Fisher-Rao Pullback Benchmark

- **Device:** `cuda` | **Triton Active:** `True` | **Shape:** `B=2, V=128000, d=2048, k=64, chunk_size=4096`
- **Parity (`atol=1e-4, rtol=1e-4`):** `PASS` (triton vs ref max diff: `3.096e-04`, ref vs naive max diff: `2.843e-04`)
- **Theoretical Aux Buffer Savings:** `62.50 MiB` -> `2.00 MiB` (`31.2x` lower)

| Backend | Mean Latency (ms) | Measured Peak Mem (MiB) | Theoretical Aux `(B,V,k)` (MiB) |
| :--- | ---: | ---: | ---: |
| Triton CUDA Fused | 26.767 | 1013.27 | 2.00 |
| PyTorch Chunked Reference | 32.156 | 1017.40 | 2.00 |
| Naive Dense `(B, V, k)` | 30.190 | 1180.28 | 62.50 |
