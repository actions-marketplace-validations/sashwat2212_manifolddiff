# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Security Invariants Built Into ManifoldDiff

1. **Deserialization Safety (CWE-502):** All model loading defaults to `use_safetensors=True`, `torch.load(..., weights_only=True)`, and `trust_remote_code=False`. Unsafe pickle loading requires explicit CLI opt-in (`--allow-unsafe-pickle`) and emits prominent warnings.
2. **Client-Side Privacy:** The 3D Model Geometry Atlas Drop-Your-Own-Report feature executes 100% locally in browser RAM via DuckDB-WASM with zero network upload.
3. **Supply Chain:** GitHub Actions are pinned to 40-character commit SHAs and PyPI releases use OIDC Trusted Publishing.

## Reporting a Vulnerability

Please report suspected vulnerabilities privately via **GitHub Security Advisories** (`Security` tab → `Report a vulnerability`) rather than opening a public issue. We acknowledge reports within 48 hours and coordinate disclosure once a fix is verified.
