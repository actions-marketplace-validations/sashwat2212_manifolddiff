# Mathematical Verification Record — `arXiv:2603.28764`

> **Verified From:** Primary LaTeX-rendered HTML (`https://arxiv.org/html/2603.28764`), fetched Dec 14, 2026.  
> **Paper:** *Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds* (ENS–PSL — N. Alex Cayco-Gajic & Arthur Pellegrino; **NeurIPS 2026 Main Track Best Paper Award + Oral**).

---

## 1. Pullback Metric (Section 2)

For a neural network $\mathcal{M} \xrightarrow{\psi} \mathbb{R}^{n_{\mathrm{in}}} \xrightarrow{\varphi} \mathbb{R}^{n}$ with pushforward represented in local coordinates by the Jacobian $J(p)$ of $\varphi \circ \psi$ at $p \in \mathcal{M}$:

$$G(p) = J(p)^\top J(p) \in \mathbb{R}^{m \times m}, \qquad m = \dim(\mathcal{M})$$

When $(\varphi \circ \psi)(\mathcal{M})$ is an immersion, $G(p)$ is symmetric positive-definite (SPD).

## 2. Spectral-Ratio Distance (Definition 2.1 & Theorem 2.2)

For two SPD matrices $G, G' \in \mathbb{R}^{m \times m}$ and generalized eigenproblem $G \mathbf{v}_i = \lambda_i G' \mathbf{v}_i$ ordered $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_m > 0$:

$$d_{\mathrm{SR}}(G, G') = 1 - \sqrt{\frac{\lambda_m}{\lambda_1}} \in [0, 1]$$

- **Pseudodistance (Theorem 2.2):** Satisfies separation ($d_{\mathrm{SR}}(G, G) = 0$), symmetry ($d_{\mathrm{SR}}(G, G') = d_{\mathrm{SR}}(G', G)$), and triangle inequality.
- **Similarity:** $1 - d_{\mathrm{SR}}(G, G') = \sqrt{\lambda_m / \lambda_1} \in [0, 1]$.
- **Relationship to Hilbert Projective Metric:** $d_{\mathrm{H}}(G, G') = \ln(\lambda_1 / \lambda_m) \in [0, \infty)$, so $d_{\mathrm{SR}} = 1 - e^{-d_{\mathrm{H}}/2}$.
- **Invariances (Section 2 & Appendix A1):** Scale/conformal invariant ($d_{\mathrm{SR}}(c G, G') = d_{\mathrm{SR}}(G, G')$ for $c > 0$), state-space orthogonal rotation invariant (Proposition 2.5), and local coordinate chart invariant (Proposition 2.6).

## 3. Metric Similarity Analysis (Definition 2.3 & Algorithms 1–2)

$$d_{\mathrm{MSA}}(\varphi^1, \varphi^2) = \frac{1}{\mathrm{Vol}_g(\mathcal{M})} \int_{\mathcal{M}} d_{\mathrm{SR}}\!\left(G^{\varphi^1}(p), G^{\varphi^2}(p)\right) \mathrm{dvol}_g(p) \in [0, 1]$$

- **Numerical Cubature (Algorithm 1):** $\hat{d}_{\mathrm{MSA}} = \frac{\sum_{i=1}^N w_i d_{\mathrm{SR}}(G^1(p_i), G^2(p_i))}{\sum_{i=1}^N w_i}$.
- **Monte Carlo Sampling (Algorithm 2):** $\hat{d}_{\mathrm{MSA}} = \frac{1}{N} \sum_{i=1}^N d_{\mathrm{SR}}(G^1(p_i), G^2(p_i))$.
- **MSA Similarity:** $1 - d_{\mathrm{MSA}}(\varphi^1, \varphi^2) \in [0, 1]$.

## 4. Statistical Manifold Fisher-Rao Extension (Section 3.3)

For a statistical manifold $\mathcal{M}$ parametrising densities $p_{\boldsymbol{\pi}}(\mathbf{x})$, pulling back via $\log p_{(\cdot)}(\mathbf{x})$ and taking expectation yields the Fisher-Rao metric:

$$\mathcal{I}(\boldsymbol{\pi}) = \mathbb{E}_{\mathbf{x} \sim p_{\boldsymbol{\pi}}}\!\left[\nabla_{\boldsymbol{\pi}} \log p_{\boldsymbol{\pi}}(\mathbf{x}) \otimes \nabla_{\boldsymbol{\pi}} \log p_{\boldsymbol{\pi}}(\mathbf{x})\right] \in \mathbb{R}^{m \times m}$$

For categorical next-token logits $z(\boldsymbol{\pi}) \in \mathbb{R}^V$ with $p = \mathrm{softmax}(z)$ and projected logit tangents $\Delta Z \in \mathbb{R}^{V \times k}$, $\partial_j \log p_w = \Delta Z_{w,j} - \mu_j$ where $\mu = \sum_{w=1}^V p_w \Delta Z_w$, giving our exact Engine B formula:

$$G_{\mathrm{FR}}(\boldsymbol{\pi}) = \sum_{w=1}^V p_w (\Delta Z_w - \mu)(\Delta Z_w - \mu)^\top = \left(\sum_{w=1}^V p_w \Delta Z_w \Delta Z_w^\top\right) - \mu \mu^\top$$

## 5. Baseline Similarity Definitions (Appendix A2.2)

- **Linear CKA:** Double-centered Gram matrices $K_c = H X X^\top H$, $L_c = H Y Y^\top H$; $\mathrm{CKA}(X, Y) = \frac{\langle K_c, L_c \rangle_F}{\|K_c\|_F \|L_c\|_F}$.
- **Kernel CKA (RBF):** Same formula with $K_{ij} = \exp(-\|x_i - x_j\|_2^2 / (2\sigma^2))$.
- **RSA:** Pearson (and optional Spearman) correlation between flattened centered sample-by-sample covariance matrices $S_X = \frac{1}{n-1} X X^\top$, $S_Y = \frac{1}{n-1} Y Y^\top$.
- **Additional SPD Baselines (Table 1):** AIRM ($\sqrt{\sum_i (\ln \lambda_i)^2}$), Hilbert ($d_{\mathrm{H}} = \ln(\lambda_1 / \lambda_m)$), Log-Euclidean ($\|\log G - \log G'\|_F$), and Bures-Wasserstein.
