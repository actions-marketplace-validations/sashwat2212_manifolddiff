### Fisher-Rao Pullback Benchmark

- **Device:** `cuda` | **Triton Active:** `True` | **Shape:** `B=4, V=32768, d=2048, k=32, chunk_size=4096`
- **Parity (`atol=1e-4, rtol=1e-4`):** `PASS` (triton vs ref max diff: `6.589e-05`, ref vs naive max diff: `5.323e-05`)
- **Theoretical Aux Buffer Savings:** `16.00 MiB` -> `2.00 MiB` (`8.0x` lower)

| Backend | Mean Latency (ms) | Measured Peak Mem (MiB) | Theoretical Aux `(B,V,k)` (MiB) |
| :--- | ---: | ---: | ---: |
| Triton CUDA Fused | 7.267 | 269.27 | 2.00 |
| PyTorch Chunked Reference | 10.138 | 273.38 | 2.00 |
| Naive Dense `(B, V, k)` | 9.985 | 330.25 | 16.00 |
