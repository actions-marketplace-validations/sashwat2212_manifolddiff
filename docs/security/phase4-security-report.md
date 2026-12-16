# Phase 4A Security Audit & Hardening Report

**Branch:** `feat-p4-security`  
**Audit date:** 2026-12-14  
**Scope:** Structural scan (`ast-grep`), sharp-edges audit across 5 security hotspots, regression test suite, and deterministic supply-chain risk audit across Python (`pyproject.toml` / `uv.lock`), Web UI (`ui/`), and Edge Worker (`edge/`).

---

## 1. Structural Scan (`ast-grep` / `sg scan`)

Configuration: [`sgconfig.yml`](../../sgconfig.yml) loading 8 structural rules from [`rules/`](../../rules/):

| Rule ID | Language | Target Sink / CWE | Findings |
|---|---|---|---|
| `python-no-shell-true` | Python | `shell=True` command injection (CWE-78) | 0 |
| `python-no-eval-exec` | Python | `eval()` / `exec()` code injection (CWE-95) | 0 |
| `python-no-pickle-load` | Python | `pickle.load()` / `pickle.loads()` unsafe deserialization (CWE-502) | 0 |
| `python-no-unsafe-yaml-load` | Python | `yaml.load()` without `SafeLoader` / `CSafeLoader` (CWE-502) | 0 |
| `ts-no-eval` | TypeScript | `eval()` code injection (CWE-95) | 0 |
| `tsx-no-dangerously-set-inner-html` | TSX | `dangerouslySetInnerHTML` XSS (CWE-79) | 0 |
| `ts-no-inner-html` | TypeScript | Non-empty `.innerHTML = ...` XSS (CWE-79) | 0 |
| `tsx-no-inner-html` | TSX | Non-empty `.innerHTML = ...` XSS (CWE-79) | 0 |

### Intentional Opt-In Note
- `ui/src/components/ManifoldCanvas3D.tsx` was subsequently updated in commit `39e01ed` to replace `container.innerHTML = '';` with `container.replaceChildren()`, eliminating the sole `.innerHTML` clear in the UI codebase.
- Verification: `sg scan` exits with code `0` and `0` errors across the entire repository.

---

## 2. Sharp-Edges Audit (5 Security Hotspots)

| # | Hotspot | Finding | Verdict | Remediation | Regression Tests |
|---|---|---|---|---|---|
| 1 | `src/manifolddiff/io/safe_loader.py` | Policy invariant `weights_only=False` without `allow_unsafe_pickle=True` only checked in `__post_init__`; symlinks escaping parent directory, symlinks spoofing `.safetensors` suffix onto `.pt` targets, and non-regular file paths (directories) were not rejected as `UnsafeCheckpointError`. | **TRUE POSITIVE** | Added defense-in-depth policy invariant check in `validate_checkpoint_path` and before `torch.load(..., weights_only=False)`; added `_validate_symlink_target` rejecting parent-directory escape and validating resolved target suffixes; rejected non-regular existing paths with `UnsafeCheckpointError`. | `tests/test_security_hardening.py` (4 tests) |
| 2 | `scripts/e2e/e2e_killswitch.py` | `_build_delete_url` accepted cleartext `http://` to remote hosts and URLs with embedded credentials; `E2EKillSwitchConfig.__repr__` exposed `api_key` and `auth_token`; exception messages from `urllib` were logged and returned unsanitized, risking `apikey=...` / `Bearer ...` leakage. | **TRUE POSITIVE** | Enforced `https://` for remote hosts (allowing `http://` exclusively for loopback `127.0.0.1` / `localhost` / `::1`) and rejected embedded URL credentials; set `field(repr=False)` on `api_key` and `auth_token`; added `_sanitize_secret_text` redacting `apikey=`, `Bearer`, and raw/URL-encoded secrets from all logs and `TerminationResult.message`. | `tests/test_security_hardening.py` (6 parametrized + redaction tests) |
| 3 | `scripts/e2e/run_atlas_batch.py` | `_default_hf_access_checker` interpolated unvalidated `repo_id` directly into `https://huggingface.co/api/models/{repo_id}`, permitting path traversal (`../../evil`), query/fragment injection, and CRLF injection while sending `Authorization: Bearer <hf_token>`. | **TRUE POSITIVE** | Added `_validate_hf_repo_id` with strict regex `^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$` and explicit `..` rejection; verified parsed URL pins `https` + `huggingface.co` before `urlopen`. Verified `hf_token` is never logged. | `tests/test_security_hardening.py` (10 parametrized tests) |
| 4 | `edge/src/index.ts` | `isAllowedPublicReportUrl` permitted non-standard ports (`https://github.com:8443/...`) and encoded/normalized `..` path traversal; `POST /api/v1/submissions` lacked a request body byte-size cap (memory DoS risk); rate-limiter IP extraction fell back to client-spoofable `X-Forwarded-For`. | **TRUE POSITIVE** | Rejected non-empty `parsed.port` and raw `..` / `%2e%2e` traversal in `isAllowedPublicReportUrl`; enforced `MAX_SUBMISSION_BODY_BYTES = 16 * 1024` (16 KiB) on both `Content-Length` and actual body byte length returning HTTP `413 payload_too_large`; removed `X-Forwarded-For` fallback in favor of authoritative `CF-Connecting-IP` (with `'127.0.0.1'` local dev default). | `edge/src/index.test.ts` (9 tests total; 4 new hardening tests) |
| 5 | `ui/src/lib/duckdbClient.ts` | `assertReadOnlySql` blocked DDL/write statements and statement stacking, but permitted remote URL table functions (`read_csv('https://...')`, `read_parquet('http://...')`, `read_json_auto(...)`), replacement scans (`FROM 'https://...'`), `glob(...)`, and `httpfs`, violating the local-RAM zero-network-upload privacy boundary. | **TRUE POSITIVE** | Added `HTTPFS` to `FORBIDDEN_SQL_RE` and added `FORBIDDEN_EXTERNAL_IO_RE` blocking external URI schemes (`http://`, `https://`, `s3://`, `gs://`, `hf://`, `ftp://`, `file://`), remote/file reader functions (`read_csv*`, `read_parquet`, `read_json*`, `read_ndjson*`, `read_text`, `read_blob`, `parquet_scan`, `glob`, etc.), and secret/env inspection functions (`duckdb_secrets`, `current_setting`, `getenv`). | `ui/src/lib/duckdbClient.test.ts` (3 test groups; 14+ attack vectors) |
| — | `ui/src/components/DropReportZone.tsx` | Audited local file drop handler: enforces 50 MiB size cap (`validateLocalFileSize`), strict Zod v1.0 schema validation (`validateSummaryJsonText`), local browser-RAM DuckDB-WASM parsing, and React text-node error rendering (no raw HTML injection). | **CLEAN (NO TP)** | No code changes required. | Covered by `ui/src/lib/schemaValidation.test.ts` |

---

## 3. Supply-Chain Risk Audit (Deterministic Collector Output)

Collected via `supply-chain-risk-auditor` (`collect.py` + `render.py`) with authenticated `gh` (`github.com` active session, 5,000 req/hr quota). Raw collector artifacts were written outside the repository (`/tmp/manifolddiff-sc-audit/`). All figures below are quoted verbatim from the rendered reports.

### 3.1 Python Package (`pyproject.toml`, `uv.lock`)
- **Scanned at:** `2026-12-14T16:59:43+00:00`
- **Direct dependencies:** `23` (PyPI `23`; `16` runtime production dependencies)
- **Summary (verbatim):**
  - **No known advisory affects any of the 23 direct dependencies**, checked at the versions this project resolves.
  - No known advisory affects any of the 86 registry-verified transitive packages at their locked versions.
  - 1 of 23 dependencies carry at least one finding, 1 of which reaches production (`torch 2.15.0`: OpenSSF Scorecard `Binary-Artifacts scores 9/10 (below 10)`).
  - Weakest coverage: **Install-time script execution**, established for 0 of 23.
- **Coverage Table (verbatim):**

| Criterion | Tier | Assessed | Flagged | Not assessable |
|---|---|---|---|---|
| Known advisories | A | 23/23 | 0 | 0 |
| Deprecated or yanked | A | 23/23 | 0 | 0 |
| Repository archived | A | 23/23 | 0 | 0 |
| Maintenance activity | A | 23/23 | 0 | 0 |
| Publisher concentration | B | 0/23 | 0 | 23 |
| Install-time script execution | B | 0/23 | 0 | 23 |
| Dangerous CI workflow | scorecard | 14/23 | 0 | 9 |
| CI token permissions | scorecard | 13/23 | 0 | 10 |
| Checked-in binaries | scorecard | 15/23 | 1 | 8 |
| Changes reviewed by a second person | scorecard | 15/23 | 0 | 8 |
| Publish provenance | info | 0/23 | 0 | 23 |
| Security policy published | info | 23/23 | 0 | 0 |
| Download volume | info | 0/23 | 0 | 23 |

- **Unassessable Boundaries:** Publisher concentration (`23/23` — PyPI publishes no upload ACL), Install-time script execution (`23/23` — depends on wheel vs. sdist), Publish provenance (`23/23` — PyPI attestations not read by collector), Download volume (`23/23` — PyPI counters disabled), OpenSSF Scorecard (`8` repositories have no Scorecard report; `scipy` returned `-1` for Dangerous-Workflow and Token-Permissions; `torch` returned `-1` for Token-Permissions).

### 3.2 Web UI (`ui/package.json`, `ui/package-lock.json`)
- **Scanned at:** `2026-12-14T17:01:04+00:00`
- **Direct dependencies:** `15` (npm `15`; `6` runtime production dependencies: `@duckdb/duckdb-wasm 1.32.0`, `lucide-react 0.475.0`, `react 19.3.1`, `react-dom 19.3.1`, `three 0.173.0`, `zod 4.6.7`)
- **Summary (verbatim):**
  - **No known advisory affects any of the 15 direct dependencies**, checked at the versions this project resolves.
  - No known advisory affects any of the 190 registry-verified transitive packages at their locked versions. 6 entries were unverifiable against a public registry and not checked (`@emnapi/core 1.11.3`, `@emnapi/runtime 1.11.3`, `@emnapi/wasi-threads 1.2.3`, `@napi-rs/wasm-runtime 1.2.2`, `@tybys/wasm-util 0.10.3`, `tslib 2.8.1` — each resolves from an undeclared source in `package-lock.json`, not the npm registry).
  - 5 of 15 dependencies carry at least one finding, 1 of which reaches production:
    - Build-time only (publisher concentration): `@types/react 19.3.3`, `@types/react-dom 19.3.0`, `@types/three 0.173.0` (`single human publisher (types) of 1 listed` — DefinitelyTyped bot account).
    - OpenSSF Scorecard (reaches production): `three 0.173.0` (`Binary-Artifacts scores 7/10 (below 10)`).
    - OpenSSF Scorecard (build-time only): `vite 6.4.6` (`Binary-Artifacts scores 1/10 (below 10)`).
  - Weakest coverage: **Publisher concentration**, established for 5 of 15.
- **Coverage Table (verbatim):**

| Criterion | Tier | Assessed | Flagged | Not assessable |
|---|---|---|---|---|
| Known advisories | A | 15/15 | 0 | 0 |
| Deprecated or yanked | A | 15/15 | 0 | 0 |
| Repository archived | A | 15/15 | 0 | 0 |
| Maintenance activity | A | 15/15 | 0 | 0 |
| Publisher concentration | B | 5/15 | 3 | 10 |
| Install-time script execution | B | 15/15 | 0 | 0 |
| Dangerous CI workflow | scorecard | 11/15 | 0 | 4 |
| CI token permissions | scorecard | 11/15 | 0 | 4 |
| Checked-in binaries | scorecard | 11/15 | 2 | 4 |
| Changes reviewed by a second person | scorecard | 11/15 | 0 | 4 |
| Publish provenance | info | 15/15 | 0 | 0 |
| Security policy published | info | 15/15 | 0 | 0 |
| Download volume | info | 15/15 | 0 | 0 |

- **Unassessable Boundaries:** Publisher concentration (`10/15` publish from CI with provenance); OpenSSF Scorecard (`4/15` — `@duckdb/duckdb-wasm`, `react`, `react-dom`, `vitest` have no Scorecard report); `6` transitive lockfile entries lack a registry `resolved` URL and were not checked for advisories.

### 3.3 Edge Worker (`edge/package.json`, `edge/package-lock.json`)
- **Scanned at:** `2026-12-14T17:02:26+00:00`
- **Direct dependencies:** `5` (npm `5`; `2` runtime production dependencies: `hono 4.13.27`, `zod 4.6.7`)
- **Summary (verbatim):**
  - **No known advisory affects any of the 5 direct dependencies**, checked at the versions this project resolves.
  - No known advisory affects any of the 61 registry-verified transitive packages at their locked versions.
  - 0 of 5 dependencies carry at least one finding, 0 of which reach production.
  - Weakest coverage: **Publisher concentration**, established for 1 of 5.
- **Coverage Table (verbatim):**

| Criterion | Tier | Assessed | Flagged | Not assessable |
|---|---|---|---|---|
| Known advisories | A | 5/5 | 0 | 0 |
| Deprecated or yanked | A | 5/5 | 0 | 0 |
| Repository archived | A | 5/5 | 0 | 0 |
| Maintenance activity | A | 5/5 | 0 | 0 |
| Publisher concentration | B | 1/5 | 0 | 4 |
| Install-time script execution | B | 5/5 | 0 | 0 |
| Dangerous CI workflow | scorecard | 2/5 | 0 | 3 |
| CI token permissions | scorecard | 2/5 | 0 | 3 |
| Checked-in binaries | scorecard | 2/5 | 0 | 3 |
| Changes reviewed by a second person | scorecard | 2/5 | 0 | 3 |
| Publish provenance | info | 5/5 | 0 | 0 |
| Security policy published | info | 5/5 | 0 | 0 |
| Download volume | info | 5/5 | 0 | 0 |

- **Unassessable Boundaries:** Publisher concentration (`4/5` publish from CI with provenance); OpenSSF Scorecard (`3/5` — `@cloudflare/workers-types`, `hono`, `vitest` have no Scorecard report).

### 3.4 Analyst Judgment & Actionable Recommendations (Separate from Collector Measurements)
- **Zero-advisory baseline:** All `43` direct dependencies and `337` registry-verified transitive packages across Python, UI, and Edge resolve with `0` known advisories at locked versions. No immediate version bump is required for CVE remediation.
- **Unverifiable UI transitive lockfile entries:** Regenerating `ui/package-lock.json` cleanly with `npm install --package-lock-only` in a future maintenance pass will populate explicit `resolved` registry URLs for the 6 optional `@emnapi/*` / `@napi-rs/wasm-runtime` / `@tybys/wasm-util` / `tslib` entries so future advisory sweeps cover 100% of transitive packages.
- **`npm ci --ignore-scripts` viability (empirically verified):**
  - `edge/`: `npm ci --ignore-scripts && npm run typecheck && npm test` succeeded (`9/9` tests passing). CI workflows for `edge/` can safely enforce `npm ci --ignore-scripts`.
  - `ui/`: `npm ci --ignore-scripts && npm run typecheck && npm test && npm run build` succeeded on macOS arm64 (`17/17` tests passing, Vite production bundle built in `1.10s`) because `@esbuild/darwin-arm64` ships a prebuilt optional native binary and `esbuild`'s `postinstall` script only runs as a fallback when optional platform binaries are omitted. On Linux CI runners with standard `optionalDependencies` enabled, `npm ci --ignore-scripts` also works; if a platform lacks a prebuilt `@esbuild/*` optional binary, `esbuild`'s postinstall fallback will be needed.

---

## 4. Semgrep Static Analysis Scan (`run-all`, Completed 2026-12-16)

Executed via `semgrep 1.189.0` (OSS engine, `--metrics=off`, `--mode run-all`, `4` parallel jobs) across all `9` approved rulesets and merged to SARIF via `merge_sarif.py`. Raw scan artifacts were written outside the repository (`/tmp/manifolddiff-semgrep-1/`) and cloned third-party rule repos were removed after merging.

### 4.1 Scan Coverage (`scans.json`)
- **Result:** `9/9` scans succeeded, `0` failed, `0` skipped, `0` partial, `0` `coveredNothing`, `0` `oversized`.

| Scope | Ruleset | Files Scanned | Raw Findings | Exit Code |
|---|---|---:|---:|---:|
| `all` | `p/secrets` | 152 | 0 | 0 |
| `all` | `p/security-audit` | 152 | 2 | 0 |
| `all` | `https://github.com/trailofbits/semgrep-rules` | 152 | 2 | 0 |
| `docker` | `p/dockerfile` | 1 | 0 | 0 |
| `python` | `p/bandit` | 29 | 6 | 0 |
| `python` | `p/python` | 29 | 0 | 0 |
| `typescript` | `p/react` | 29 | 0 | 0 |
| `typescript` | `p/typescript` | 29 | 0 | 0 |
| `yaml` | `p/github-actions` | 13 | 0 | 0 |

### 4.2 Merged SARIF Triage (`8` Deduplicated Findings — `0` True Positives)

| # | Rule ID | Location | Verdict | Evidence |
|---|---|---|---|---|
| 1 | `python.lang.security.audit.dynamic-urllib-use-detected` | `scripts/e2e/e2e_killswitch.py:191` | **FALSE POSITIVE** | URL is built exclusively by `_build_delete_url`, which enforces `https://` for all remote hosts (loopback-only `http://`), rejects `file://` and embedded credentials, and is covered by 6 regression tests in `tests/test_security_hardening.py`. |
| 2 | `gitlab.bandit.B310-1` | `scripts/e2e/e2e_killswitch.py:191` | **FALSE POSITIVE** | Duplicate of #1 on the same hardened `urlopen` call. |
| 3 | `python.lang.security.audit.dynamic-urllib-use-detected` | `scripts/e2e/run_atlas_batch.py:131` | **FALSE POSITIVE** | URL is pinned to `https://huggingface.co/api/models/{clean_repo_id}` after `_validate_hf_repo_id` regex validation and an explicit `parsed.scheme == "https" and parsed.netloc == "huggingface.co"` check (lines 115–120); covered by 10 regression tests in `tests/test_security_hardening.py`. |
| 4 | `gitlab.bandit.B310-1` | `scripts/e2e/run_atlas_batch.py:131` | **FALSE POSITIVE** | Duplicate of #3 on the same pinned `urlopen` call. |
| 5 | `trailofbits.python.pickles-in-pytorch` | `src/manifolddiff/io/safe_loader.py:166` | **FALSE POSITIVE** | Explicitly passes `weights_only=True` (safe default CWE-502 protection). |
| 6 | `trailofbits.python.pickles-in-pytorch` | `src/manifolddiff/io/safe_loader.py:174` | **FALSE POSITIVE** | Intentional opt-in escape hatch guarded by `SafeLoadPolicy.__post_init__`, defense-in-depth `allow_unsafe_pickle=True` gate (lines 168–173), and symlink/suffix validation; covered by 4 regression tests in `tests/test_security_hardening.py`. |
| 7 | `gitlab.bandit.B404` | `scripts/e2e/e2e_killswitch.py:9` | **FALSE POSITIVE** | Informational `import subprocess` notice; only invokes constant argv `["sudo", "-n", "poweroff"]` with `shell=False` and zero user input for Layer 2 kill-switch. |
| 8 | `gitlab.bandit.B404` | `src/manifolddiff/api.py:5` | **FALSE POSITIVE** | Informational `import subprocess` notice; only invokes constant argv `["git", "rev-parse", "--short", "HEAD"]` with `shell=False` and zero user input for provenance SHA capture. |

**Conclusion:** Phase 4 security hardening passes with `0` unresolved true positives across `ast-grep`, Semgrep (`9` rulesets), sharp-edges manual audit, and `supply-chain-risk-auditor`.
