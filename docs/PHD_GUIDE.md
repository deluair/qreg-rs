# PhD Econometrics & Empirical Finance Guide to `qreg-rs`

This guide connects modern quantile econometrics theory—conditional quantile regression, process inference, cluster-robust wild gradient bootstrap, permutation tests, and counterfactual distribution decompositions—directly to the pure-Rust APIs of `qreg-core`, the `qreg` CLI, and the zero-dependency Stata, R, and Python wrappers. Every numerical example below matches the verified output of [`examples/phd_replication.rs`](../examples/phd_replication.rs) verbatim. For low-level interior-point linear algebra and IEEE-754 safeguards, see [`docs/MATH_SPEC.md`](MATH_SPEC.md).

---

## 1. Quick Start & Reproducible Replication

`qreg-rs` compiles offline with zero external crates (`[dependencies]` is empty in `crates/qreg-core/Cargo.toml`) and uses deterministic `Xoshiro256**` substreams (`qreg_core::Rng::split_stream`), so every Monte Carlo draw, bootstrap replication, and permutation test reproduces bit-for-bit across runs on the same architecture:

```bash
# Run the full 3-part Monte Carlo study + worked empirical Mincer replication + LaTeX tables
cargo run --release --example phd_replication

# Run all 4 local CI gates (zero .github/workflows, fmt, clippy -D warnings, release tests)
bash scripts/verify.sh
```

On an Apple M5 Max (`18` threads), `examples/phd_replication.rs` executes all five sections—including `300`-rep finite-sample and power simulations, `200 × 99` Hagemann wild cluster LP bootstraps, a `10,000`-row 19-quantile empirical study, and publication-ready `booktabs` LaTeX output—in **`2.72 s`** wall-clock.

---

## 2. Exact Equations & Asymptotic Theory

### 2.1 Koenker–Bassett (1978) Conditional Quantile Regression

Given $(y_i, x_i, \omega_i)$ with strictly positive weights $\omega_i > 0$ and $\tau \in (0, 1)$, the linear conditional quantile model assumes

$$Q_{Y \mid X}(\tau \mid x_i) = \inf\{q \in \mathbb{R} : F_{Y \mid X}(q \mid x_i) \ge \tau\} = x_i^T \beta(\tau).$$

The estimator minimizes the asymmetric piecewise-linear check loss:

$$\hat{\beta}(\tau) \in \arg\min_{\beta \in \mathbb{R}^p} \sum_{i=1}^n \omega_i \rho_\tau(y_i - x_i^T \beta), \qquad \rho_\tau(u) = u\big(\tau - \mathbf{1}\{u < 0\}\big).$$

Its subdifferential is $\partial\rho_\tau(u) = \{\tau\}$ for $u > 0$, $\{\tau - 1\}$ for $u < 0$, and $[\tau - 1, \tau]$ at $u = 0$. From the bounded-variable dual LP solved by `fit_frisch_newton`, `qreg-core` recovers the exact KKT optimal dual subgradient:

$$a_i(\tau) = d_i(\tau) - (1 - \tau) \in [\tau - 1, \tau] = \partial\rho_\tau(\hat{u}_i(\tau)), \qquad \hat{u}_i(\tau) = y_i - x_i^T \hat{\beta}(\tau).$$

Unlike the discontinuous residual score $\psi_\tau(\hat{u}_i) = \tau - \mathbf{1}\{\hat{u}_i < 0\}$, the dual subgradient satisfies exact sample orthogonality $\sum_{i=1}^n \omega_i a_i(\tau) x_i = 0$ even at the $p$ basic zero residuals, eliminating 1-ULP sign-flip noise in clustered covariance matrices and wild cluster bootstraps.

Local goodness of fit (Koenker & Machado 1999) is

$$R^1(\tau) = 1 - \frac{\hat{V}(\tau)}{\tilde{V}(\tau)} \in [0, 1],$$

where $\hat{V}(\tau)$ is the fitted check loss and $\tilde{V}(\tau) = \min_{\alpha \in \mathbb{R}} \sum_i \omega_i \rho_\tau(y_i - \alpha)$ is the intercept-only check loss evaluated at the weighted empirical $\tau$-quantile.

### 2.2 Bahadur Representation & Cross-Quantile Asymptotics

Under conditional density continuity $f_{Y\mid X}(x_i^T \beta(\tau) \mid x_i) > 0$ and standard regularity conditions (Koenker 2005, Theorem 4.1), the estimator admits the Bahadur representation:

$$\sqrt{n}\big(\hat{\beta}(\tau) - \beta(\tau)\big) = H_n(\tau)^{-1} \frac{1}{\sqrt{n}} \sum_{i=1}^n \psi_\tau\big(u_i(\tau)\big) x_i + o_p(1),$$

where $H_n(\tau) = n^{-1} \sum_{i=1}^n f_{Y\mid X}(x_i^T \beta(\tau) \mid x_i)\, x_i x_i^T$ is the conditional-density-weighted Hessian and $J_n = n^{-1} \sum_{i=1}^n x_i x_i^T$. For any pair $\tau_1, \tau_2 \in (0, 1)$, the asymptotic cross-quantile covariance is

$$\operatorname{Cov}\!\Big(\sqrt{n}\big(\hat{\beta}(\tau_1)-\beta(\tau_1)\big),\; \sqrt{n}\big(\hat{\beta}(\tau_2)-\beta(\tau_2)\big)\Big) = \big(\min(\tau_1, \tau_2) - \tau_1 \tau_2\big)\, H_n(\tau_1)^{-1} J_n H_n(\tau_2)^{-1}.$$

Under **i.i.d.** errors with constant density $f_\tau = f_u(F_u^{-1}(\tau))$, this simplifies to $\tau(1-\tau) f_\tau^{-2} J_n^{-1}$, estimated in `iid_covariance` via Siddiqui (1960) residual quantile spacing. Because `interquantile_difference` and `wald_slope_equality_test` evaluate the full cross-quantile covariance (including clustered cross-scores $\sum_{g=1}^G S_g(\tau_1) S_g(\tau_2)^T$), testing $H_0: \beta(\tau_2) = \beta(\tau_1)$ properly accounts for correlation between the two regressions estimated on the same sample.

### 2.3 Powell (1991) Kernel Sandwich & Parente–Santos Silva (2016) Clustering

To allow arbitrary conditional heteroskedasticity without assuming i.i.d. errors, `powell_covariance` estimates the bread matrix with a symmetric kernel $K(z)$ ($\int K(z)\,dz = 1$):

$$\hat{A}_n(\tau) = \frac{1}{c_n} \sum_{i=1}^n \omega_i K\!\left(\frac{\hat{u}_i(\tau)}{c_n}\right) x_i x_i^T.$$

Supported kernels (`KernelType`): `Gaussian` ($\phi(z)$, default), `Epanechnikov` ($\frac{3}{4}(1-z^2)\mathbf{1}\{|z|\le 1\}$), `Uniform` ($\frac{1}{2}\mathbf{1}\{|z|\le 1\}$), and `Triangular` ($(1-|z|)\mathbf{1}\{|z|\le 1\}$).

Bandwidth rules (`BandwidthRule`) multiply a robust residual scale $\hat{s} = \min(\hat{\sigma}_{\text{Welford}}, \text{IQR}/1.3489795)$ by the quantile-scale interval $\Phi^{-1}(\tau+h_n) - \Phi^{-1}(\tau-h_n)$ (for `HallSheather` $h_n = O(n^{-1/3})$ and `Bofinger` $h_n = O(n^{-1/5})$), or use `Silverman` ($\kappa_K \hat{s} n^{-1/5}$) or `Manual(c_n)`.

With exact cluster score vectors $S_g(\tau) = \sum_{i \in \mathcal{C}_g} \omega_i a_i(\tau) x_i$ over disjoint clusters $g = 1, \dots, G$:

$$\widehat{\operatorname{Var}}_{\text{HC}}(\hat{\beta}(\tau)) = \frac{n}{n - p}\,\tau(1-\tau)\,\hat{A}_n(\tau)^{-1}\!\left(\sum_{i=1}^n \omega_i^2 x_i x_i^T\right)\!\hat{A}_n(\tau)^{-1},$$

$$\widehat{\operatorname{Var}}_{\text{CL}}(\hat{\beta}(\tau)) = \frac{G}{G - 1}\frac{n - 1}{n - p}\,\hat{A}_n(\tau)^{-1}\!\left(\sum_{g=1}^G S_g(\tau) S_g(\tau)^T\right)\!\hat{A}_n(\tau)^{-1}.$$

When `small_sample_dof = true` (default), inference uses Student-$t$ critical values and $p$-values with `df = n - p` (HC/IID) or `df = G - 1` (clustered), matching Stata/R finite-sample conventions.

### 2.4 Bootstrap & Randomization Inference

All bootstrap methods run in parallel via `std::thread::scope` with deterministic substreams (`bootstrap_quantile` and `bootstrap_quantile_process`):

| Method (`BootstrapMethod`) | Resampling / Perturbation Equation | When to Use |
|---|---|---|
| `PairedXy` | Resample rows $(y_i, x_i)$ with replacement (multiplicity-compacted LP) | Independent heteroskedastic cross-sections; avoids kernel bandwidth selection |
| `PairedCluster` | Resample whole clusters $\mathcal{C}_g$ with replacement | Moderate-to-large $G$ ($\gtrsim 30$) with balanced clusters and non-sparse covariates |
| `WildFengHeHu` | $y_i^* = x_i^T \hat{\beta}(\tau) + w_i |\hat{u}_i(\tau)|$, $w_i = -2\tau$ w.p. $\tau$ else $2(1-\tau)$ | Independent heteroskedastic data where resampled $X$ could drop sparse dummies |
| `WildClusterHagemann { weights }` | Solve $\min_\beta \sum_i \omega_i \rho_\tau(y_i - x_i^T \beta) - \beta^T \gamma^{(b)}(\tau)$, $\gamma^{(b)}(\tau) = \kappa_{\text{dof}} \sum_{g=1}^G W_g^{(b)} S_g(\tau)$ | **Recommended default for clustered QR**; preserves within-cluster correlation and cross-quantile dependence without kernel density estimation |

Multiplier choices (`WildWeightType`): `Rademacher` ($\{-1, +1\}$), `Mammen` (matching moments $(0,1,1)$), and `StandardNormal` ($\mathcal{N}(0,1)$).

For process inference across $\tau \in \mathcal{T}$, `bootstrap_quantile_process` computes the studentized supremum statistic across all $(k, j)$ pairs:

$$T_{\sup}^{(b)} = \max_{k \in \{1,\dots,K\}} \frac{|\hat{\beta}_j^{(b)}(\tau_k) - \hat{\beta}_j(\tau_k)|}{\hat{\sigma}_j(\tau_k)},$$

and forms simultaneous $(1 - \alpha)$ uniform confidence bands $\hat{\beta}_j(\tau_k) \pm \hat{c}_{1-\alpha}\hat{\sigma}_j(\tau_k)$, where $\hat{c}_{1-\alpha}$ is the $(1-\alpha)$-quantile of $\{T_{\sup}^{(b)}\}_{b=1}^B$.

For exact finite-sample randomization inference on individual slopes, `permutation_test_quantile` implements Cade & Richards (1996) / Freedman–Lane residualized covariate permutation (globally or within clusters), yielding exact randomization $p$-values $(1 + \#\{|\hat{\beta}_j^*| \ge |\hat{\beta}_j|\}) / (B + 1)$.

### 2.5 CFM (2013) Counterfactual Distribution Decomposition

Following Chernozhukov, Fernández-Val & Melly (2013, *Econometrica*), let $F_{Y_j \mid X_j}(y \mid x)$ denote the conditional distribution of outcome $Y$ in group $j \in \{0, 1\}$, and $F_{X_k}(x)$ the covariate distribution in group $k \in \{0, 1\}$. The counterfactual distribution is

$$F_{Y\langle j \mid k \rangle}(y) = \int_{\mathcal{X}} F_{Y_j \mid X_j}(y \mid x)\, dF_{X_k}(x).$$

Integrating conditional quantile fits $\hat{\beta}_j(u_m)$ over a regression grid $\mathcal{U} = \{u_1, \dots, u_M\}$ with normalized quadrature weights $w_m$ (`Equal`, `Trapezoidal`, or `Trimmed { epsilon }`) produces the exact discrete CDF and left-continuous quantile inverse (sorted once in $O(n_k M \log(n_k M))$ time—zero $y$-grid discretization error):

$$\hat{F}_{Y\langle j \mid k \rangle}(y) = \sum_{i=1}^{n_k} \sum_{m=1}^M \bar{\omega}_{ki} w_m\,\mathbf{1}\{x_{ki}^T \hat{\beta}_j(u_m) \le y\}, \qquad \hat{Q}_{Y\langle j \mid k \rangle}(\tau) = \inf\{y : \hat{F}_{Y\langle j \mid k \rangle}(y) \ge \tau\}.$$

Under `DecompositionOrder::ReferenceGroup0`, the total modeled gap decomposes exactly into **structure** (coefficients/returns) and **composition** (covariates/characteristics):

$$\underbrace{\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)}_{\text{Total}} = \underbrace{\big[\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 1 \rangle}(\tau)\big]}_{\text{Structure (Unexplained)}} + \underbrace{\big[\hat{Q}_{Y\langle 0 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)\big]}_{\text{Composition (Explained)}}.$$

Under `ReferenceGroup1`, the intermediate distribution is $\hat{Q}_{Y\langle 1 \mid 0 \rangle}(\tau)$: $\text{Total} = [\hat{Q}_{Y\langle 1 \mid 0 \rangle} - \hat{Q}_{Y\langle 0 \mid 0 \rangle}] + [\hat{Q}_{Y\langle 1 \mid 1 \rangle} - \hat{Q}_{Y\langle 1 \mid 0 \rangle}]$. The **specification error** is $(\hat{Q}_{\text{emp},1}(\tau) - \hat{Q}_{\text{emp},0}(\tau)) - (\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau))$, measuring how well the linear conditional quantile model matches the raw marginal distributions.

Functional hypothesis tests across $\mathcal{T}_{\text{eval}}$ use studentized **Kolmogorov–Smirnov** (KS, supremum norm) and **Cramér–von Mises** (CvM, integrated squared norm) statistics for `zero_effect`, `constant_effect`, `dominance_nonneg`, and `dominance_nonpos`.

---

## 3. Identification Assumptions (Microeconometrics & Empirical Finance)

### 3.1 Descriptive Conditional Quantiles vs. Causal CQTE

Linear quantile regression always identifies the **best linear predictor under asymmetric check loss** (or the true conditional quantile $Q_{Y\mid X}(\tau\mid x)$ when the conditional quantile function is linear in $x$). Moving from a *descriptive* statement to a *causal* Conditional Quantile Treatment Effect ($\text{CQTE}(\tau \mid x) = Q_{Y(1)\mid X}(\tau\mid x) - Q_{Y(0)\mid X}(\tau\mid x)$) requires:

1. **Conditional ignorability (selection on observables):** $(Y(0), Y(1)) \perp D \mid X$. (Without random assignment or a valid IV/control function, `union` captures both union wage compression and unobserved worker selection.)
2. **Overlap / common support:** $0 < P(D = 1 \mid X = x) < 1$ on the support of $X$.
3. **Functional form:** $Q_{Y(d)\mid X}(\tau \mid x) = x^T \beta_d(\tau)$ (or correctly specified flexible basis terms).
4. **Distinguishing QTE from Quantile of Treatment Effects (QoTE):** Identifying $\text{CQTE}(\tau \mid x) = Q_{Y(1)\mid X}(\tau \mid x) - Q_{Y(0)\mid X}(\tau \mid x)$ does **not** require rank invariance. However, interpreting $\text{CQTE}(\tau \mid x)$ as the effect on a *specific* worker at rank $\tau$ (i.e., $Q_{Y(1) - Y(0) \mid X}(\tau \mid x)$) requires **rank invariance** or **rank similarity** (Chernozhukov & Hansen 2005, *Econometrica*).

### 3.2 Empirical Finance Applications: VaR, $\Delta\text{CoVaR}$, and Growth-at-Risk

Quantile regression is uniquely suited to tail-risk econometrics because conditional quantiles are **equivariant to strictly increasing transformations** $g(\cdot)$:

$$Q_{g(Y)\mid X}(\tau \mid x) = g\big(Q_{Y\mid X}(\tau \mid x)\big)$$

(unlike conditional expectations, where Jensen's inequality breaks $E[g(Y)\mid X] = g(E[Y\mid X])$). Three flagship applications map directly onto `qreg-rs`:

- **Value-at-Risk (VaR):** Estimating $Q_{r_{t+h}\mid \mathcal{F}_t}(\tau)$ at $\tau \in \{0.01, 0.05\}$ gives direct linear VaR forecasts without assuming Gaussian returns.
- **Systemic Risk ($\Delta\text{CoVaR}$, Adrian & Brunnermeier 2016, *AER*):** Regress system return $X_t^{\text{sys}}$ on institution $i$'s return $X_t^i$ and macro state variables $M_{t-1}$ at $\tau = 0.05$ (or $0.01$). The systemic risk contribution is $\Delta\text{CoVaR}_q^{i} = \hat{\beta}_i(\tau)\big(\text{VaR}_q^i - \text{VaR}_{0.50}^i\big)$, with standard errors via `bootstrap_quantile` or `powell_covariance` (clustering by date or sector).
- **Growth-at-Risk (GaR, Adrian, Boyarchenko & Giannone 2019, *AER*):** Fit `fit_quantile_process` across $\tau \in \{0.05, 0.25, 0.50, 0.75, 0.95\}$ of future GDP growth on financial conditions indices (NFCI), then verify tail asymmetry via `interquantile_difference` ($Q_{90} - Q_{10}$ or $Q_{50} - Q_{05}$). Remember: for time-series returns with serial correlation, use block bootstrap (`PairedCluster` with calendar blocks or `WildClusterHagemann`) rather than i.i.d. SEs.

### 3.3 Identification in CFM (2013) Counterfactual Decompositions

Interpreting the CFM structure effect as the causal effect of changing the wage-setting regime (rather than a pure accounting decomposition) requires:

1. **Common support:** $\operatorname{supp}(X_1) \subseteq \operatorname{supp}(X_0)$ for `ReferenceGroup0` (or $\operatorname{supp}(X_0) \subseteq \operatorname{supp}(X_1)$ for `ReferenceGroup1`).
2. **Conditional ignorability:** Unobserved determinants of $Y$ have the same conditional distribution across groups once conditioning on $X$, or equivalently, no unmeasured selection into group $1$.
3. **Invariance / no general equilibrium spillovers:** Changing the covariate distribution from $F_{X_0}$ to $F_{X_1}$ leaves the conditional distribution $F_{Y_0 \mid X_0}$ unchanged.
4. **Quadrature & grid adequacy:** The regression grid `reg_taus` must be dense enough to approximate $F_{Y_j \mid X_j}$ smoothly (19 points is fast for prototyping; use 49–99 points for final publication tables, and inspect `specification_error`).

---

## 4. Worked Monte Carlo & Empirical Replication Walkthrough

All numbers below come directly from running `cargo run --release --example phd_replication` (`2.72 s` total wall-clock on 18 cores, zero external crates).

### 4.1 Part 1 — Finite-Sample Bias, RMSE, Coverage & Size (Heteroskedastic $t_5$ DGP)

DGP: $Y_i = 1 + 1.5 X_{1i} + (0.50 + 0.40 X_{1i} + 0.25 D_i)\varepsilon_i$, where $X_{1i} \sim U(0, 2)$, $D_i \sim \text{Bern}(0.5)$, null covariate $Z_i \sim \mathcal{N}(0, 1)$, and unit-variance Student-$t_5$ error $\varepsilon_i = t_{5,i}\sqrt{3/5}$. Exact true parameters: $\beta_1(\tau) = 1.5 + 0.40 q_\tau$ and $\beta_3(\tau) = 0$.

| $N$ | $\tau$ | True $\beta_1(\tau)$ | Bias($\beta_1$) | RMSE($\beta_1$) | Cov 95% (IID) | Cov 95% (Powell HC) | Size 5% (IID) | Size 5% (Powell HC) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 0.10 | 1.0427 | +0.02073 | 0.19121 | 0.967 | 0.923 | 0.023 | 0.090 |
| 250 | 0.50 | 1.5000 | -0.00222 | 0.11309 | 0.947 | 0.993 | 0.050 | 0.007 |
| 250 | 0.90 | 1.9573 | +0.00991 | 0.19508 | 0.943 | 0.917 | 0.023 | 0.077 |
| 1000 | 0.10 | 1.0427 | -0.00201 | 0.08608 | 0.977 | 0.963 | 0.057 | 0.090 |
| 1000 | 0.50 | 1.5000 | +0.00549 | 0.05297 | 0.963 | 0.980 | 0.030 | 0.007 |
| 1000 | 0.90 | 1.9573 | -0.00141 | 0.09839 | 0.933 | 0.907 | 0.040 | 0.077 |
| 4000 | 0.10 | 1.0427 | -0.00189 | 0.04918 | 0.933 | 0.933 | 0.053 | 0.063 |
| 4000 | 0.50 | 1.5000 | -0.00249 | 0.02787 | 0.930 | 0.960 | 0.067 | 0.047 |
| 4000 | 0.90 | 1.9573 | -0.00047 | 0.05011 | 0.937 | 0.923 | 0.037 | 0.050 |

**Key econometric takeaways:**
1. **$\sqrt{n}$-consistency:** Bias is essentially zero throughout, and RMSE halves when $N$ quadruples (e.g., at $\tau = 0.50$, `0.11309` $\to$ `0.05297` $\to$ `0.02787`).
2. **Bandwidth curvature bias under heavy tails (`t_5`):** At $N = 250$ and $1{,}000$, the default Gaussian-kernel Hall–Sheather bandwidth oversmooths the sharp leptokurtic peak of $t_5$ at $\tau = 0.50$ (underestimating $f_\varepsilon(0)$ and yielding conservative size `0.007`, coverage `0.993`/`0.980`), while slightly over-rejecting in the heavy tails (`0.090`/`0.077`). By $N = 4{,}000$, all three quantiles converge tightly to nominal 5% size (`0.063`, `0.047`, `0.050`). In small, heavy-tailed samples ($N \le 1{,}000$), prefer **bootstrap** (`PairedXy` or `WildFengHeHu`) over kernel sandwich SEs.

### 4.2 Part 2 — Finite-Sample Power Curve ($H_0: \beta_D(\tau) = 0$)

DGP: $Y_i = 1 + 1.5 X_{1i} + \delta D_i + (0.50 + 0.40 X_{1i})\varepsilon_i$ (exact $\beta_D(\tau) = \delta$ across all $\tau$), Powell HC two-sided 5% test, $R = 300$:

| $N$ | $\delta$ | $\tau = 0.10$ | $\tau = 0.50$ | $\tau = 0.90$ |
| ---: | ---: | ---: | ---: | ---: |
| 250 | 0.00 | 0.093 | 0.010 | 0.097 |
| 250 | 0.05 | 0.077 | 0.007 | 0.103 |
| 250 | 0.10 | 0.123 | 0.043 | 0.133 |
| 250 | 0.15 | 0.177 | 0.097 | 0.237 |
| 250 | 0.25 | 0.260 | 0.257 | 0.363 |
| 1000 | 0.00 | 0.053 | 0.017 | 0.113 |
| 1000 | 0.05 | 0.147 | 0.097 | 0.133 |
| 1000 | 0.10 | 0.240 | 0.313 | 0.257 |
| 1000 | 0.15 | 0.490 | 0.647 | 0.433 |
| 1000 | 0.25 | 0.813 | 0.990 | 0.827 |

Because asymptotic variance scales with the sparsity squared $1/f_\varepsilon(q_\tau)^2$, the median ($\tau = 0.50$) reaches **`0.990` power** at $N = 1{,}000, \delta = 0.25$, compared to **`0.813`** ($\tau = 0.10$) and **`0.827`** ($\tau = 0.90$). Pre-registering tail-quantile policy evaluations therefore requires substantially larger sample sizes than mean or median regressions.

### 4.3 Part 3 — Clustered Policy Treatment ($G \in \{20, 50\}$, $n_g = 20$, $R = 200$, $B = 99$)

DGP: $Y_{ig} = 1 + X_{ig} + 0\cdot T_g + \eta_g + \varepsilon_{ig}$ with cluster-level policy $T_g = \mathbf{1}\{g \ge G/2\}$ and $\eta_g, \varepsilon_{ig} \sim \mathcal{N}(0, 0.5^2)$ (intraclass correlation $\rho = 0.50$):

| $G$ | $N$ | Cov (HC) | Size (HC) | SE (HC) | Cov (Pow CL) | Size (Pow CL) | SE (Pow CL) | Cov (Hagemann) | Size (Hagemann) | SE (Hagemann) | Skipped |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 400 | 0.615 | **0.385** | 0.1047 | 0.985 | 0.015 | 0.2831 | **0.965** | **0.035** | 0.2474 | 0 |
| 50 | 1000 | 0.505 | **0.495** | 0.0621 | 0.970 | 0.030 | 0.1688 | **0.965** | **0.035** | 0.1553 | 0 |

This is the quantile-regression analog of Bertrand, Duflo & Mullainathan (2004, *QJE*): ignoring within-cluster correlation inflates Type I error to **`38.5%`** ($G = 20$) and **`49.5%`** ($G = 50$) on a nominal 5% test—almost **10×** too many false discoveries! Both Parente–Santos Silva (2016) / Powell cluster-robust SEs and the Hagemann (2017) wild cluster gradient bootstrap restore valid size immediately (with `0` infeasible draws), and Hagemann delivers tighter, well-calibrated coverage (`0.965`, size `0.035`) at both $G = 20$ and $G = 50$.

### 4.4 Part 4 — Worked Mincer Policy Exercise ($N = 10{,}000$, $G = 50$, 19 Quantiles)

- **Solver convergence:** `max_duality_gap = 8.10e-11`, `max_primal_res = 1.66e-16`, `max_dual_res = 6.13e-14`, Portnoy–Koenker exact globbing succeeded on `18/19` quantiles.
- **Crossing diagnostics:** `0` crossings across all `10,000` observations (`max_inv = 0.000e0`); CFG (2010) monotone rearrangement confirms `0` pairs.
- **Simultaneous uniform critical value (Hagemann, $B = 200$, 5 quantiles):** `uniform_crit_95 = 3.2519` (noticeably wider than pointwise $t_{0.975,49} \approx 2.01$).
- **SE comparison at $\tau = 0.50$:**
  - `education` (`+0.095102`): IID `0.001100`, Powell HC `0.001222`, Powell CL `0.001170`, Paired Cluster `0.001063`, Hagemann `0.001185`.
  - `union` (`+0.138309`): IID `0.005798`, Powell HC `0.005874`, Powell CL `0.007485`, Paired Cluster `0.007737`, Hagemann `0.006987`.
  - `female` (`-0.164285`): IID `0.005465`, Powell HC `0.005831`, Powell CL `0.006071`, Paired Cluster `0.005668`, Hagemann `0.005795`.
- **Distributional heterogeneity (cluster-robust):**
  - `IQ(90-10) education`: **`+0.027218`** (SE `0.002306`, $t = +11.80$, $p = 6.21 \times 10^{-16}$) — schooling widens upper-tail inequality.
  - `IQ(90-10) union`: **`-0.137027`** (SE `0.014605`, $t = -9.38$, $p = 1.60 \times 10^{-12}$) — unionization compresses wage dispersion.
  - `IQ(90-10) female`: `+0.029317` (SE `0.012473`, $t = +2.35$, $p = 0.0228$).
  - Joint Wald slope equality (9 slopes, $\tau = 0.90$ vs. $0.10$): $\chi^2(9) = 217.7371$ ($p = 6.26 \times 10^{-42}$), $F(9, 49) = 24.1930$ ($p = 4.02 \times 10^{-15}$).
  - Custom linear Wald $H_0: \beta_{\text{union}}(0.50) + \beta_{\text{female}}(0.50) = 0$: contrast `-0.025976`, $\chi^2(1) = 7.7027$ ($p = 0.0055$), $F(1, 49) = 7.7027$ ($p = 0.0078$).
  - Residualized permutation ($\tau = 0.50$, $B = 200$): `education` ($z = +59.69$, $p = 0.0050$) and `union` ($z = +21.79$, $p = 0.0050$ — minimum achievable $p = 1/201$).
- **CFM (2013) Union ($n_1 = 3{,}595$) vs. Non-Union ($n_0 = 6{,}405$) Decomposition ($B = 100$ cluster draws, `max_id_err = 0.00e0`):**
  - `tau = 0.10`: Total **`+0.2476`** (`0.0146`) = Structure **`+0.1509`** (`0.0079`) + Composition **`+0.0967`** (`0.0101`), Spec. Error `+0.0103`.
  - `tau = 0.50`: Total **`+0.2171`** (`0.0115`) = Structure **`+0.1352`** (`0.0076`) + Composition **`+0.0818`** (`0.0072`), Spec. Error `+0.0126`.
  - `tau = 0.90`: Total **`+0.1835`** (`0.0117`) = Structure **`+0.1098`** (`0.0083`) + Composition **`+0.0737`** (`0.0084`), Spec. Error `-0.0149`.
  - Functional tests: both `total` (`KS = 2.8392`, `CvM = 3.7311`) and `structure` (`KS = 2.7716`, `CvM = 3.7975`) reject `constant_effect` ($0$ of $100$ bootstrap draws exceeded the observed statistic, $p < 0.01$), confirming statistically significant union wage compression across the entire distribution.

---

## 5. Common Pitfalls in Applied Quantile Econometrics & Finance

1. **Confusing Conditional Quantile Effects (CQR) with Unconditional Quantile Effects (UQR).** The Law of Iterated Expectations fails for quantiles: $E_X[Q_{Y\mid X}(\tau\mid X)] \neq Q_Y(\tau)$. A conditional coefficient $\beta_D(0.10)$ describes workers at the 10th percentile *conditional on $X$*, not the 10th percentile of the overall wage distribution. Use **`decompose_counterfactual`** (CFM 2013) to obtain marginal/unconditional distributional effects.
2. **Using IID SEs under heteroskedasticity or unclustered SEs under group-level treatment.** As Part 3 demonstrates, omitting cluster IDs produces `38.5%–49.5%` false rejections at nominal 5%. Always pass `cluster_ids` (or use `WildClusterHagemann`) whenever treatment, sampling, or unobserved shocks correlate within states, counties, schools, firms, or dates.
3. **Discontinuous residual scores at LP basic zeros.** Naive code computing `psi = tau - (u < 0)` flips sign by 1 ULP on the $p$ exact basic zeros (`u_i ≈ ±1e-16`), causing huge SE discrepancies across implementations (e.g., `0.2738` on `real_cdc_places_acs.csv` at $\tau = 0.95$; see [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md)). `qreg-core` automatically uses exact KKT dual subgradients $a_i(\tau) = d_i(\tau) - (1-\tau)$.
4. **Ignoring quantile crossing.** Linear quantile regressions estimated separately at each $\tau$ can cross in finite samples ($x_i^T \hat{\beta}(\tau_{k+1}) < x_i^T \hat{\beta}(\tau_k)$), producing non-monotone predicted CDFs. Always check `proc_fit.crossing_diagnostics`, and apply `rearrange_conditional_quantiles` (CFG 2010) before feeding conditional quantiles into VaR fan charts or structural models (`counterfactual_quantiles` applies exact monotone inversion automatically).
5. **Reading pointwise CIs as process-wide bands.** Testing whether a slope differs from zero across $K$ quantiles using pointwise 95% intervals suffers from severe multiple testing. Use `bootstrap_quantile_process` (`uniform_band`, e.g., `uniform_crit_95 = 3.2519` vs. `2.01`) and `wald_slope_equality_test` for joint claims.
6. **Forgetting to drop the binary group indicator in CFM (2013).** Within group $0$ (`D = 0`) and group $1$ (`D = 1`), the treatment/group column is constant and collinear with the intercept. Always drop that column from `x0` and `x1` before calling `decompose_counterfactual` (as shown in `split_cfm_dropping_col` in `examples/phd_replication.rs`).
7. **Extreme tail quantiles ($\tau < 0.02$ or $\tau > 0.98$) and small-$G$ dual infeasibility.** Effective tail information shrinks with $n \cdot \min(\tau, 1-\tau)$, inflating bandwidth bias and variance. In `WildClusterHagemann`, very small cluster counts $G$ can push $\gamma^{(b)}$ outside the dual polytope; inspect `failed_draws` and switch to `PairedCluster` or Rademacher/Mammen alternatives if non-trivial draws fail.
8. **Blindly trusting `statsmodels.QuantReg` or non-unique LP faces.** `statsmodels` 0.15.0 internally clamps `|resid| < 1e-6`, capping coefficient accuracy around `1e-5`. Separately, when sparse binary dummies create a flat LP optimal face (dual degeneracy), interior-point converges to the analytic center while simplex/HiGHS picks a vertex; check losses match to `< 1e-12`, but individual dummy coordinates can differ slightly.
9. **Assuming log-wage quantile effects equal percentage changes identically without noting transformation.** Because quantiles are equivariant, $\hat{Q}_{\log W\mid X}(\tau) = \log \hat{Q}_{W\mid X}(\tau)$ holds exactly—exponentiate `exp(Q_hat)` for level dollars (unlike OLS where `E[log W]` requires Duan's smearing factor).

---

## 6. Diagnostic Interpretation Reference

| Diagnostic Field / Struct | Healthy Range | Warning Sign | Remediation |
|---|---|---|---|
| `QregFit.duality_gap` | `< 1e-9` (default `tol = 1e-10`) | `> 1e-6` | Check collinearity/scaling; ensure `equilibrate_columns = true`; increase `max_iter` |
| `QregFit.primal_residual`, `dual_residual` | `< 1e-10` | `> 1e-6` | Rescale extreme covariates (e.g., `experience^2 / 100`) |
| `QregFit.used_preprocessing` | `true` for most $\tau$ when $n \ge 4{,}000$ | Always `false` | Automatic safe fallback to direct Frisch–Newton; accuracy unaffected |
| `QregFit.pseudo_r1` | `0.0 <= R^1 <= 1.0` | Negative or NaN | Missing intercept column or constant $y$ |
| `CrossingDiagnostics.n_obs_with_crossing` | `0` (or tiny %) | High % or large `max_inversion_magnitude` | Apply `rearrange_conditional_quantiles` (CFG 2010); inspect tail specification |
| `InferenceResult.bandwidth` | Positive, finite, small relative to residual SD | Very large over sharp peak or tiny in tail | Try `BandwidthRule::Bofinger`, `Silverman`, or switch to bootstrap (`WildFengHeHu` / `WildClusterHagemann`) |
| `ProcessInferenceResult.failed_draws` | `0` (or `< 1%` of `n_reps`) | `> 5%` of `n_reps` | Small $G$ dual infeasibility in Hagemann; increase $G$ or try `PairedCluster` / `WildWeightType::StandardNormal` |
| `UniformBand.critical_value` | Typically `2.3–3.5` (larger than $t_{0.975}$) | `< 1.96` or extreme spike | Inspect extreme tail quantiles and ensure `n_reps >= 200` |
| `CounterfactualResult` identity error | `< 1e-12` (`0.00e0` typical) | `> 1e-9` | Verify matching `reg_taus`, `eval_taus`, and `order` |
| `CounterfactualResult.specification_error` | Small relative to `total_effect` and oscillating around `0` | Large systematic bias across $\tau$ | Add interactions/polynomials to $X_0, X_1$ or refine `reg_taus` (e.g., 49–99 points) |
| `FunctionalTestResult` (`p = 0.00e0`) | Expected for strong effects at finite $B$ | Interpreting literal `p = 0` | Report as $p < 1/B$ (e.g., $p < 0.01$ for $B = 100$) or increase `bootstrap_reps` |

---

## 7. Migrating Existing Stata, R, and Python Replication Code to `qreg-rs`

### 7.1 Command & Concept Mapping

| Econometric Task | Stata | R | Python | `qreg-rs` (`qreg-core` / CLI / Wrappers) |
|---|---|---|---|---|
| Single quantile QR | `qreg y x1 x2, q(0.5)` | `quantreg::rq(y ~ x1 + x2, tau=0.5)` | `statsmodels.QuantReg(y, X).fit(q=0.5)` | `fit_quantile` / `qreg --tau 0.5` |
| Multi-quantile process | `sqreg y x1 x2, q(.1 .5 .9)` | `rq(y ~ x1 + x2, tau=c(.1,.5,.9))` | Loop over `taus` | `fit_quantile_process` / `qreg --taus 0.1,0.5,0.9` |
| Heteroskedastic SEs | `qreg y x1 x2, vce(robust)` | `summary(fit, se="ker")` | `fit.cov_params()` (default kernel) | `powell_covariance` (`cluster_ids: None`) |
| Cluster-robust SEs | `qreg2 y x1 x2, cluster(g)` | `summary(fit, se="ker")` + custom cluster | Custom sandwich (beware basic zeros!) | `powell_covariance` (`cluster_ids: Some(g)`) |
| Wild cluster bootstrap | Manual ado / `boottest` | `rq` + manual perturbed LP | Not built in | `bootstrap_quantile_process` (`WildClusterHagemann`) |
| Interquantile diff | `iqreg y x1 x2, q(.1 .9)` | `anova(fit1, fit2)` | Manual difference | `interquantile_difference` |
| Slope equality Wald | `test [q10=q90]: x1 x2` | `anova(fit10, fit90)` | Manual Wald | `wald_slope_equality_test` / `wald_test_linear` |
| CFM decomposition | `cdeco` / `rqdeco` | `Counterfactual::counterfactual` | Not built in | `decompose_counterfactual` / `qreg --group-col d` |

### 7.2 Stata Migration (`wrappers/stata/qreg.ado`)

**Before (classic Stata):**
```stata
qreg log_wage education experience union, quantile(0.5) vce(robust)
sqreg log_wage education experience union, quantiles(0.10 0.25 0.50 0.75 0.90) reps(200)
iqreg log_wage education experience union, quantiles(0.10 0.90) reps(200)
test [q10]education = [q90]education
```

**After (`qreg-rs` Stata wrapper — posts native `e(b)`, `e(V)`, `e(B)`, `e(cfm)`, `r(table)`):**
```stata
adopath ++ "/path/to/qreg-rs/wrappers/stata"

* Single quantile with Powell HC SEs + native post-estimation test
qreg log_wage education experience union, quantile(0.5)
test education = 0.10

* Full process + exact KKT cluster-robust Powell SEs + CFM (2013) decomposition
qreg log_wage education experience union, ///
    taus(0.10 0.25 0.50 0.75 0.90) vce(cluster cluster) group(union)
matrix list e(B)
matrix list e(SE)
matrix list e(cfm)
```

### 7.3 R Migration (`wrappers/r/qreg.R`)

**Before (`quantreg` + `Counterfactual`):**
```r
library(quantreg)
library(Counterfactual)

fit <- rq(log_wage ~ education + experience + union, tau = c(0.10, 0.25, 0.50, 0.75, 0.90), data = df)
summary(fit, se = "ker")
cf <- counterfactual(log_wage ~ education + experience, data = df, group = union,
                     method = "qr", quantiles = c(0.10, 0.25, 0.50, 0.75, 0.90), reps = 100)
```

**After (`qreg-rs` pure base-R wrapper — zero `jsonlite`/Fortran dependency):**
```r
source("wrappers/r/qreg.R")

fit <- qreg(
  log_wage ~ education + experience + union,
  data = df,
  tau = c(0.10, 0.25, 0.50, 0.75, 0.90),
  cluster = "cluster",
  group = "union",
  bootstrap_reps = 100L
)
summary(fit, tau = 0.50)
head(fit$tidy)
fit$counterfactual$table
vcov(fit)[["tau=0.5"]]
```

### 7.4 Python Migration (`wrappers/python/qreg_py.py`)

**Before (`statsmodels.QuantReg` — capped at `~1e-5` by internal `1e-6` IRLS clamp):**
```python
import statsmodels.api as sm

X_sm = sm.add_constant(X)
fits = {q: sm.QuantReg(y, X_sm).fit(q=q) for q in [0.10, 0.25, 0.50, 0.75, 0.90]}
```

**After (`qreg-rs` Python/NumPy wrapper — exact interior-point + CFM + zero Python copy via CSV):**
```python
import sys
sys.path.insert(0, "wrappers/python")
from qreg_py import qreg, qreg_from_csv

res = qreg(
    y, X,
    taus=[0.10, 0.25, 0.50, 0.75, 0.90],
    cluster=clusters,
    group=union,
    x_names=["education", "experience", "union"],
    bootstrap_reps=100,
)
print(res.summary(tau=0.50))
cf = res.counterfactual  # .total, .structure, .composition, .tests

# Or stream directly from disk without copying into Python memory
res_csv = qreg_from_csv(
    "benchmarks/data/scale.csv",
    y_col="log_wage", cluster_col="cluster", group_col="group",
)
```

### 7.5 Parity Notes When Replicating Legacy Scripts

- **Kernel & bandwidth defaults:** `qreg-rs` defaults to `Gaussian` kernel with `HallSheather` bandwidth (`alpha = 0.05`) and finite-sample DOF corrections (`n/(n-p)` HC, `(G/(G-1))*((n-1)/(n-p))` cluster) plus Student-$t$ critical values. R `quantreg::summary.rq(..., se="ker")` matches to `<= 1.8e-10` on Powell HC/cluster SEs (see `README.md` parity table).
- **Exact KKT cluster scores:** Stata `qreg` (simplex) and `statsmodels` IRLS do not expose dual LP multipliers, so manual cluster sandwiches in those tools evaluate discontinuous scores `tau - 1{u < 0}` and can diverge from exact LP dual subgradients. Both `qreg-rs` and SciPy HiGHS-IPM / R Frisch–Newton agree to `<= 9.75e-11`.
- **Direct CLI JSON export:** For reproducible pipelines or CI, invoke `./target/release/qreg estimate --input data.csv --y-col log_wage --cluster-col cluster --group-col union --vcov --output out.json`.

---

## 8. References

1. **Adrian, T., Boyarchenko, N., & Giannone, D. (2019).** Vulnerable Growth. *American Economic Review*, 109(4), 1263–1289.
2. **Adrian, T., & Brunnermeier, M. K. (2016).** CoVaR. *American Economic Review*, 106(7), 1705–1741.
3. **Bertrand, M., Duflo, E., & Mullainathan, S. (2004).** How Much Should We Trust Differences-in-Differences Estimates? *Quarterly Journal of Economics*, 119(1), 249–275.
4. **Cade, B. S., & Richards, J. D. (1996).** Permutation Tests for Least Absolute Deviation Regression. *Biometrics*, 52(3), 886–902.
5. **Chernozhukov, V., Fernández-Val, I., & Galichon, A. (2010).** Quantile and Probability Curves Without Crossing. *Econometrica*, 78(3), 1093–1125.
6. **Chernozhukov, V., Fernández-Val, I., & Melly, B. (2013).** Inference on Counterfactual Distributions. *Econometrica*, 81(6), 2205–2268.
7. **Chernozhukov, V., & Hansen, C. (2005).** An IV Model of Quantile Treatment Effects. *Econometrica*, 73(1), 245–261.
8. **Feng, X., He, X., & Hu, J. (2011).** Wild Bootstrap for Quantile Regression. *Biometrika*, 98(4), 995–999.
9. **Hagemann, A. (2017).** Cluster-Robust Bootstrap Inference in Quantile Regression Models. *Journal of the American Statistical Association*, 112(517), 446–456.
10. **Hall, P., & Sheather, S. J. (1988).** On the Distribution of a Studentized Quantile. *Journal of the Royal Statistical Society: Series B*, 50(3), 381–391.
11. **Koenker, R. (2005).** *Quantile Regression*. Cambridge University Press.
12. **Koenker, R., & Bassett, G., Jr. (1978).** Regression Quantiles. *Econometrica*, 46(1), 33–50.
13. **Koenker, R., & Machado, J. A. F. (1999).** Goodness of Fit and Related Inference Processes for Quantile Regression. *Journal of the American Statistical Association*, 94(448), 1296–1310.
14. **Parente, P. M. D. C., & Santos Silva, J. M. C. (2016).** Quantile Regression with Clustered Data. *Journal of Econometric Methods*, 5(1), 1–15.
15. **Portnoy, S., & Koenker, R. (1997).** The Gaussian Hare and the Laplacian Tortoise: Computability of Squared-Error versus Absolute-Error Estimators. *Statistical Science*, 12(4), 279–300.
16. **Powell, J. L. (1991).** Estimation of Monotonic Regression Models under Quantile Restrictions. In W. A. Barnett, J. Powell, & G. E. Tauchen (Eds.), *Nonparametric and Semiparametric Methods in Econometrics and Statistics* (pp. 357–384). Cambridge University Press.
17. **Siddiqui, M. M. (1960).** Distribution of Quantiles in Samples from a Bivariate Population. *Journal of Research of the National Bureau of Standards*, 64B(3), 145–150.
