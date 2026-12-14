---
trigger: glob
globs: "ui/**/*.ts, ui/**/*.tsx"
---
# 3D Model Geometry Atlas UI Rules

- **Static-First Read Path:** Page load, study switching, 3D exploration, DuckDB-WASM slicing, and Drop-Your-Own-Report MUST trigger **0** Cloudflare Worker invocations and **0** Redis calls.
- **Two-Tier Loading:** Initial render MUST load only Tier-0 `summary.json` + Float32 `mesh.bin` with **0** `.wasm` downloads. Lazy-load DuckDB-WASM only on SQL Explorer open or local file drop.
- **DuckDB-WASM Safety:** Use single-threaded `eh` bundle (`mvp` fallback) — never require COOP/COEP headers — and run `SET memory_limit = '256MB'` on mobile (`512MB` desktop).
- **Offline Privacy:** Drop-Your-Own-Report MUST run 100% in browser RAM with zero network upload and strict schema validation (max 50 MB).
- **Accessibility & Fallback:** Use colorblind-safe palettes (Viridis/Cividis/Okabe-Ito), honor `prefers-reduced-motion`, and render the 2D SVG/Canvas fallback whenever WebGL2 is unavailable.
