# Operator Setup Guide — Cloudflare, PyPI Trusted Publisher (OIDC) & E2E Networks

> Keep all secrets strictly in your local gitignored `~/projects/manifolddiff/.env` or GitHub Actions Repository Secrets — **never commit them to git**.

---

## 1. Cloudflare Setup (Live $0 Public Atlas URL)

You have two options—**Option A** is fastest for your first deploy from your laptop; **Option B** also powers automated GitHub Actions deploys (`deploy.yml`).

### Option A — Interactive Local Deploy (30 seconds)
```bash
cd ~/projects/manifolddiff/ui
npx wrangler login
```
1. A browser tab opens at `dash.cloudflare.com`. Log in (or create a free account — **no credit card needed for Workers Static Assets Free**).
2. Click **Allow** to grant Wrangler OAuth access.
3. Verify login: `npx wrangler whoami`.
4. Deploy anytime with: `npm run build && npx wrangler deploy`.
   - Your free URL will be `https://manifolddiff-atlas.<your-subdomain>.workers.dev`.

### Option B — Scoped `CLOUDFLARE_API_TOKEN` (For GitHub Actions `deploy.yml` + Local `.env`)
1. Open **`https://dash.cloudflare.com/profile/api-tokens`** → click **Create Token** → **Create Custom Token** (bottom).
2. Name it: `manifolddiff-deploy`.
3. Add **Permissions** (all under **Account**):
   - `Workers Scripts` → **Edit**
   - `Workers R2 Storage` → **Edit** *(only if uploading E2E artifacts to R2)*
   - `D1` → **Edit** *(only if deploying optional `edge/` submission worker)*
   - `Account Settings` → **Read**
4. Under **Account Resources**: Include → select your specific account (least privilege).
5. Click **Continue to summary** → **Create Token** → **copy the token immediately** (shown once).
6. Grab your **Account ID** from the right sidebar of your Cloudflare dashboard overview (`dash.cloudflare.com`).
7. Add to **GitHub Actions Secrets** (`https://github.com/sashwat2212/manifolddiff/settings/secrets/actions` → **New repository secret**):
   - `CLOUDFLARE_API_TOKEN` = `<token>`
   - `CLOUDFLARE_ACCOUNT_ID` = `<account-id>`
8. *(Optional for local R2 uploads from E2E)*: In Cloudflare Dashboard → **R2 Object Storage** → **Manage R2 API Tokens** → **Create API Token** (`Object Read & Write`, scoped to bucket `manifolddiff-atlas`) → copy `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` into `~/projects/manifolddiff/.env`.

---

## 2. PyPI Trusted Publisher (OIDC — Zero Long-Lived API Tokens)

This lets GitHub Actions publish `manifolddiff` to PyPI automatically when you push a `v*` tag (e.g. `v0.1.2`)—with **no PyPI password or API token stored anywhere**.

### Step 1 — Create the `pypi` Environment in GitHub
1. Open **`https://github.com/sashwat2212/manifolddiff/settings/environments`**.
2. Click **New environment** → name it exactly **`pypi`** → **Configure environment**.
3. *(Recommended)* Under **Deployment branches and tags**, select **Selected branches and tags** → **Add deployment branch or tag rule** → choose **Tag** → pattern **`v*`** → **Add rule** → **Save protection rules**.

### Step 2 — Register Pending Trusted Publisher on PyPI
1. Log in to **`https://pypi.org/manage/account/publishing/`** (enable 2FA if not already enabled—PyPI requires 2FA).
2. Scroll to **"Add a new pending publisher"** (since `manifolddiff` is not yet published on PyPI).
3. Fill in these **exact** fields:
   - **PyPI Project Name:** `manifolddiff`
   - **Owner:** `sashwat2212`
   - **Repository name:** `manifolddiff`
   - **Workflow name:** `release.yml`
   - **Environment name:** `pypi`
4. Click **Add**. Done! Next time you push a `v*` tag (e.g. `v0.1.2`), GitHub Actions mints a short-lived OIDC token and publishes `manifolddiff` automatically.

### Step 3 — Make GHCR Container Public (After First Tag Push)
1. After `release.yml` pushes `ghcr.io/sashwat2212/manifolddiff:v0.1.2`, visit **`https://github.com/sashwat2212?tab=packages`**.
2. Click **`manifolddiff`** → **Package settings** → **Danger Zone** → **Change visibility** → **Public**.

---

## 3. E2E Networks Spot A100 Setup & Zero-Billing Safety Runbook

### Step 1 — Retrieve API Credentials (MyAccount)
1. Log in to **`https://myaccount.e2enetworks.com/`** and check your remaining INR credit balance (we budget **≤ ₹500 INR**, target ~₹240–₹330 for 3–4 hrs on Spot A100-80G incl. 18% GST).
2. Go to **API** (left sidebar → **API Tokens / Manage API**) → generate or copy:
   - **`E2E_API_KEY`**
   - **`E2E_AUTH_TOKEN`**
   - **`E2E_PROJECT_ID`** (visible in your active project header / URL)
3. Copy `.env.example` to `.env` locally (gitignored!):
   ```bash
   cp ~/projects/manifolddiff/.env.example ~/projects/manifolddiff/.env
   ```
   Fill in `E2E_API_KEY`, `E2E_AUTH_TOKEN`, `E2E_PROJECT_ID` (and optionally `HF_TOKEN` if you accepted Meta's DINOv3 license, otherwise `dinov2-base` runs ungated with zero token needed).

### Step 2 — Launch 1× Spot A100-80G & Run the One-Shot Batch
1. In E2E MyAccount → **Compute → GPU** → select **Spot A100-80G** (`~₹66/hr + 18% GST`), Ubuntu 22.04/24.04 PyTorch CUDA image, attach your SSH key, and launch.
2. Copy the new node's **`E2E_NODE_ID`** from the node details URL/table.
3. SSH into the node inside `tmux` (so SSH disconnects don't kill the run):
   ```bash
   git clone https://github.com/sashwat2212/manifolddiff.git && cd manifolddiff
   curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
   uv sync --extra hf --extra quant --extra triton --extra e2e
   export E2E_API_KEY=... E2E_AUTH_TOKEN=... E2E_PROJECT_ID=... E2E_NODE_ID=...
   # 1. Measure live CUDA Triton Fisher-Rao parity & speedup (NFR-002 & NFR-009)
   uv run python -m scripts.e2e.benchmark_triton --out ./e2e_artifacts/triton_a100_bench.json
   # 2. Run all flagship studies with per-study checkpointing + 2-layer auto-termination
   uv run python -m scripts.e2e.run_atlas_batch --out ./e2e_artifacts
   ```
4. When finished, `run_atlas_batch.py` uploads artifacts to R2/HF and automatically invokes the 2-layer **`terminate_node`** kill-switch.

### Step 3 — Mandatory 2-Minute Zero-Resource Billing Audit
Immediately after the batch finishes, check **`https://myaccount.e2enetworks.com/`** and confirm ALL FOUR are zero:
- [ ] **0** active/stopped GPU nodes
- [ ] **0** orphaned Block Storage volumes
- [ ] **0** reserved/unattached public IPs
- [ ] Billing ledger confirms total spend **≤ ₹500 INR**
