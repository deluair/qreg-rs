# qreg-rs

**Quantile Regression, Quantile Process & Counterfactual Decomposition in Pure Base Rust**

`qreg-rs` implements the modern quantile econometrics stack—from linear programming primal-dual interior-point estimation to cluster-robust gradient bootstraps and counterfactual distribution decompositions—in a zero-dependency, safe Rust workspace (`qreg-core` and `qreg-cli`):

- **Koenker & Bassett (1978, *Econometrica*) Quantile Regression** via the **Portnoy & Koenker (1997, *Statistical Science*)** Frisch–Newton primal-dual interior-point algorithm with **Mehrotra (1992)** predictor-corrector, column RMS equilibration, and automatic exact globbing preprocessing ($n \ge 4{,}000$).
- **Full Quantile Process** over arbitrary strictly increasing grids $\mathcal{T} = \{\tau_1 < \dots < \tau_K\} \subset (0, 1)$ (canonical $K = 19$: $\{0.05, 0.10, \dots, 0.95\}$) with `std::thread::scope` multi-core parallelism, quantile-crossing diagnostics, **Chernozhukov, Fernández-Val & Galichon (2010, *Econometrica*)** monotone rearrangement, interquantile range inference, and joint Wald slope-equality tests.
- **Asymptotic & Bootstrap Inference**: **Powell (1991)** kernel sandwich covariance (heteroskedastic and **Parente & Santos Silva (2016)** cluster-robust using exact KKT dual subgradients), paired (XY) and paired cluster block bootstrap, **Feng, He & Hu (2011, *Biometrika*)** asymmetric wild bootstrap, and **Hagemann (2017, *JASA*)** wild cluster gradient bootstrap.
- **Counterfactual Distribution Decomposition** following **Chernozhukov, Fernández-Val & Melly (2013, *Econometrica*)**: exact discrete support inversion (zero $y$-grid approximation error), `Total = Structure + Composition` decomposition identity, simultaneous uniform confidence bands, and Kolmogorov–Smirnov / Cramér–von Mises functional hypothesis tests.

> **Real empirical data provenance.** `acs_pums_wages.csv` was not present in `$REAL_DATA_DIR` (`/Volumes/T7/rust-econ-fleet/real_data`, checked 2026-12-29). The matching public U.S. Census ACS dataset present (`cdc_places_acs_real.csv`, ACS 2017–2021 5-year tract-level social determinants of health via CDC PLACES) was sliced into `benchmarks/data/real_cdc_places_acs.csv` (`N = 2,149` complete tracts, `p = 10` incl. intercept, `G = 106` counties across 4 states, binary CFM group `high_minority`) for empirical validation, alongside CMS FY 2024 Skilled Nursing Facility payment data (`cms_hrrp_real.csv`, `N = 9,573`, `G = 51`) in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md). Deterministic CPS-style Mincer wage panels (`parity.csv`: `N = 2,000, p = 10, G = 50`; `scale.csv`: `N = 50,000, p = 10, G = 50, 19 quantiles`) are generated with fixed seed `42` by [`benchmarks/generate_data.py`](benchmarks/generate_data.py). See [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

---

## Why Pure Base Rust Matters for Empirical Research

Applied quantile econometrics workflows routinely pay both an algorithmic penalty and a runtime tax across existing ecosystems: Stata's `qreg` relies on simplex pivots that slow down sharply at $N = 50{,}000$ and omits dual multipliers needed for smooth cluster scores; R's `quantreg` and `Counterfactual` depend on compiled Fortran/C toolchains; and Python's `statsmodels.QuantReg` uses iteratively reweighted least squares (IRLS) that internally clamps `|resid| < 1e-6`, capping coefficient precision around `1e-5` and emitting non-convergence warnings.

`qreg-rs` resolves both bottlenecks with zero external crates:

1. **Zero external dependencies.** [`crates/qreg-core/Cargo.toml`](crates/qreg-core/Cargo.toml) has an empty `[dependencies]` table; [`crates/qreg-cli/Cargo.toml`](crates/qreg-cli/Cargo.toml) depends exclusively on `qreg-core`. There is no `clap`, `serde`, `rand`, `rayon`, BLAS, LAPACK, or OpenSSL—only Rust `std` (compiled and verified with `rustc 1.98.1` / `cargo 1.98.1`).
2. **Memory-safe, panic-free numerical library.** Both crates enforce `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used, clippy::expect_used)]`. Every matrix decomposition, interior-point solve, and I/O parser returns `Result<T, QregError>`.
3. **Bit-exact cross-host reproducibility.** Across all four measured Apple Silicon machines (`ms5`, `m5`, `mm4`, `m4`) in [`benchmarks/results.json`](benchmarks/results.json), `max_abs_diff` is **`0.0`** on quantile coefficients, check losses, Powell SEs, and counterfactual decomposition curves.
4. **Sub-50 ms scale execution.** On `scale.csv` (`N = 50,000, p = 10, G = 50`), a single release binary executes the full 19-quantile process (with Portnoy–Koenker exact globbing succeeding on `19/19` quantiles), Powell HC and cluster-robust SEs, IID SEs, interquantile 90–10 Wald test, and CFM (2013) decomposition in **`49.55 ms`** median compute (**`61.45 ms`** end-to-end including CSV parsing) on `ms5` (`Apple M5 Max`, 18 threads).

---

## Live Measured Benchmarks

Every timing, speedup, diagnostic, and estimate in Tables 1–4 below comes **exclusively** from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T17:58:01Z`).

**Timed workload (identical across all compared engines):** `19` quantiles ($\tau \in \{0.05, 0.10, \dots, 0.95\}$) + Powell (1991) HC & cluster-robust SEs + IID SEs + interquantile 90–10 & joint Wald slope-equality test + CFM (2013) point decomposition (`n_0 = 33,060`, `n_1 = 16,940` on `scale.csv`). Same-host speedups compare engines on identical hardware; cross-host ratios are separated explicitly for reference only.

### Table 1 — Scale Benchmark (`scale.csv`: `N = 50,000`, `p = 10`, `G = 50`, `19` quantiles)

| Host | Engine | Threads | Runs | Load (ms) | Median Compute (ms) | Median E2E (ms) | Breakdown: Proc / Inf / CFM (ms) | 1T Compute (ms) | Same-Host Speedup (Compute / E2E) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `ms5` (`Apple M5 Max`) | **Rust `qreg` (`rust_ms5`, preproc `19/19`)** | 18 | 3 | `11.90` | **`49.55`** | **`61.45`** | `22.96` / `5.73` / `28.38` | `347.07` (`7.00×`) | **`1.00×` / `1.00×`** |
| `ms5` (`Apple M5 Max`) | Python `statsmodels` 0.15.0 IRLS¹ | — | 3 | `6.75` | `11,036.46` | `11,043.21` | `6,133.85` / `150.58` / `4,752.02` | — | **`222.73×` / `179.70×`** (`31.80×` vs 1T) |
| `ms5` (`Apple M5 Max`) | Python SciPy 1.18.1 `highs-ipm` oracle | — | 1 | — | `17,119.36` | — | `9,606.76` (proc) + `7,512.60` (CFM) | — | **`345.49×`** (compute) |
| `m4` | **Rust `qreg` (`rust_m4`, preproc `19/19`)** | 10 | 3 | `11.58` | **`92.23`** | **`103.81`** | `36.20` / `8.50` / `47.55` | `402.37` (`4.36×`) | **`1.00×` / `1.00×`** |
| `m4` | Python `statsmodels` 0.15.0 IRLS¹ | — | 3 | `7.26` | `11,968.66` | `11,975.92` | `6,672.40` / `174.07` / `5,133.59` | — | **`129.77×` / `115.36×`** (`29.75×` vs 1T) |
| `m4` | Python SciPy 1.18.1 `highs-ipm` oracle | — | 1 | — | `18,842.32` | — | `10,518.94` (proc) + `8,323.38` (CFM) | — | **`204.30×`** (compute) |
| `m5` | **Rust `qreg` (`rust_m5`, preproc `19/19`)** | 10 | 3 | `22.04` | **`83.39`** | **`105.43`** | `32.03` / `7.71` / `43.38` | `392.95` (`4.71×`) | **`1.00×` / `1.00×`** |
| `m5` | R 4.6.2 FN-IP (`data.table::fread`)² | — | 3 | `5.00` | `6,232.00` | `6,237.00` | `3,068.00` / `150.00` / `3,014.00` | — | **`74.73×` / `59.16×`** (`15.86×` vs 1T) |
| `mm4` | **Rust `qreg` (`rust_mm4`, preproc `19/19`)** | 10 | 3 | `28.99` | **`107.64`** | **`136.62`** | `43.15` / `8.80` / `55.68` | `423.61` (`3.94×`) | **`1.00×` / `1.00×`** |
| `mm4` | StataNow 19.5 SE (`qreg`/`sqreg` + Mata)³ | — | 1 | `94.00` | `30,382.00` | `30,476.00` | `17,858.00` / `997.00` / `11,526.00` | — | **`282.27×` / `223.07×`** (`71.72×` vs 1T) |
| `b1` | Rust (`rust_b1`) | — | — | — | *skipped* | *skipped* | `null` in `results.json` (host unavailable) | — | — |

Notes from `benchmarks/results.json`:
- `rust_ms5` cold run: `11.90 ms` load, `53.95 ms` compute, `65.85 ms` end-to-end; warm compute runs: `[48.37, 49.55, 57.08] ms` (mean `51.67 ms`); max duality gap `7.92e-11`, max primal residual `1.77e-16`, max dual residual `8.48e-12`, crossing pairs `0`.
- Cross-host reference (different CPUs, **not** same-host comparisons): `r_m5` (`6,232.00 ms`) vs `rust_ms5` (`49.55 ms`) is `125.77×`; `stata_mm4` (`30,382.00 ms`) vs `rust_ms5` (`49.55 ms`) is `613.15×`.
- ¹ Python `3.12.14` (`ms5`, NumPy `2.6.0`, SciPy `1.18.1`, Pandas `3.1.2`, `statsmodels 0.15.0`, warm runs `[11038.45, 11030.88, 11036.46] ms`, peak RSS `320.28 MB` on `scale` / `322.95 MB` overall, `1` iteration warning). On `m4`: Python `3.12.13` (`[11963.29, 11968.66, 11980.06] ms`, peak RSS `275.06 MB` on `scale` / `277.59 MB` overall, `1` iteration warning).
- ² R `4.6.2 (2026-10-29)` on `aarch64-apple-darwin27.0.0`, packages `base, stats, utils, data.table`; warm runs `[6283.00, 6175.00, 6232.00] ms`.
- ³ StataNow `19.5 SE` on `mm4`, full uncapped `N = 50,000` rows, `p = 10`, 19 quantiles + CFM group fits; capped at 1 run to stay within 60s Stata timeout.

### Table 2 — Parity (`N = 2,000`) & Real Empirical (`N = 2,149`) Dataset Timings (`benchmarks/results.json`)

| Dataset | Rust (`rust_parity`, `ms5`, 18T) | Python `statsmodels` (`ms5`, 3-run median) | Python SciPy `highs-ipm` (`ms5`) | R 4.6.2 FN-IP (`m5`) | StataNow 19.5 SE (`mm4`, 1 run) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `parity.csv` (`N = 2,000, p = 10, G = 50`) | **`83.51 ms`**¹ (incl. 4×200 bootstraps) | `1,390.10 ms` compute / `1,392.19 ms` E2E (`+9,621.68 ms` for 2×200 boots) | `479.77 ms` (`264.38` proc + `215.39` CFM) | `324.00 ms` compute (`+12.00 ms` load) | `849.00 ms` compute / `1,040.00 ms` E2E (`+191.00 ms` load) |
| `real_cdc_places_acs.csv` (`N = 2,149, p = 10, G = 106`) | *not in `results.json`*² | `1,763.70 ms` compute / `1,764.85 ms` E2E (`ms5`) | `522.29 ms` (`ms5`) / `608.34 ms` (`m4`) | `235.00 ms` compute (`+5.00 ms` load) | `936.00 ms` compute / `972.00 ms` E2E (`+36.00 ms` load) |

- ¹ `rust_parity` (`83.51 ms`) executes the entire parity verification suite: 19 quantiles, Powell (Gaussian/Epanechnikov/Uniform, HC & cluster) & IID SEs, interquantile 90–10 & joint Wald test, CFG (2010) monotone rearrangement (`46` crossing pairs across `44` obs reduced to `0`), **and** `4 × 200` bootstrap replications at $\tau = 0.50$ (`paired_xy`, `wild_feng_he_hu`, `paired_cluster`, `wild_cluster_hagemann_rademacher`, `0` failed draws).
- ² `benchmarks/results.json` does not include a separate Rust timing field for `real_cdc_places_acs.csv`. Standalone Rust empirical timings and full tables for `real_cdc_places_acs.csv` (`3.58 ms` process + `1.35 ms` inference + `256.67 ms` CFM with `200` cluster bootstraps) and `cms_hrrp_real.csv` (`N = 9,573`, `10.27 ms` process) are recorded in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md) and [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json).

### Table 3 — Headline Estimates on `scale.csv` (`N = 50,000`, `p = 10`, `G = 50`, `rust_ms5` in `benchmarks/results.json`)

**Selected quantiles (Powell Cluster-Robust SEs in parentheses):**

| $\tau$ | `education` | `union` | `female` | Check Loss | Pseudo-$R^1(\tau)$ | IP Iters | Globbing Used |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0.10` | `0.083369` (`0.000773`) | `0.208481` (`0.005750`) | `-0.167303` (`0.003893`) | `2257.9812` | `0.425895` | 24 | yes |
| `0.25` | `0.089041` (`0.000676`) | `0.172608` (`0.003749`) | `-0.158839` (`0.002672`) | `3882.5902` | `0.448833` | 15 | yes |
| `0.50` | `0.095187` (`0.000636`) | `0.139462` (`0.003317`) | `-0.156760` (`0.002825`) | `4783.4488` | `0.455920` | 15 | yes |
| `0.75` | `0.101880` (`0.000679`) | `0.112027` (`0.003487`) | `-0.158793` (`0.002949`) | `3872.6266` | `0.447180` | 16 | yes |
| `0.90` | `0.108199` (`0.000789`) | `0.081423` (`0.004622`) | `-0.161063` (`0.003602`) | `2245.0094` | `0.425272` | 32 | yes |

- **Interquantile 90–10 slope differences (cluster-robust):**
  - `education`: `+0.024829` (SE `0.001070`, $t = +23.22$, $p = 4.297 \times 10^{-28}$) — upper-tail inequality widens with schooling.
  - `union`: `-0.127058` (SE `0.006433`, $t = -19.75$, $p = 5.575 \times 10^{-25}$) — unionization compresses conditional wage dispersion.
  - `female`: `+0.006239` (SE `0.004551`, $t = +1.37$, $p = 0.1767$).
- **Joint Wald slope-equality test ($\beta_{-0}(0.90) = \beta_{-0}(0.10)$, 9 slopes):** $\chi^2(9) = 1101.1635$ ($p = 2.602 \times 10^{-231}$), $F(9, 49) = 122.3515$ ($p = 1.935 \times 10^{-30}$).

**CFM (2013) union (`n_1 = 16,940`) vs. non-union (`n_0 = 33,060`) decomposition (`Total = Structure + Composition`, max identity error `0.0`):**

| $\tau$ | Total Effect | Structure (Unexplained) | Composition (Explained) | Spec. Error |
| ---: | ---: | ---: | ---: | ---: |
| `0.10` | `0.268366` | `0.167074` | `0.101292` | `+0.007689` |
| `0.25` | `0.245055` | `0.156550` | `0.088505` | `+0.005352` |
| `0.50` | `0.222950` | `0.144265` | `0.078685` | `+0.000806` |
| `0.75` | `0.201609` | `0.129643` | `0.071966` | `-0.006974` |
| `0.90` | `0.182475` | `0.115870` | `0.066604` | `-0.001936` |

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, linear-algebra fallbacks, and IEEE-754 safeguards are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md); worked Monte Carlo and PhD empirical workflows are in [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md).

### 1. Koenker–Bassett (1978) Quantile Regression

Given $(y_i, x_i, \omega_i)_{i=1}^n$ with strictly positive weights $\omega_i > 0$ and $\tau \in (0, 1)$, the linear conditional quantile model $Q_{Y \mid X}(\tau \mid x_i) = x_i^T \beta(\tau)$ solves (absorbing $\omega_i$ via positive homogeneity $\tilde{y}_i = \omega_i y_i, \tilde{x}_i = \omega_i x_i$):

$$\hat{\beta}(\tau) \in \arg\min_{\beta \in \mathbb{R}^p} \sum_{i=1}^n \omega_i \rho_\tau(y_i - x_i^T \beta), \qquad \rho_\tau(u) = u\big(\tau - \mathbf{1}\{u < 0\}\big).$$

Local goodness of fit (Koenker & Machado 1999) is $R^1(\tau) = 1 - \hat{V}(\tau) / \tilde{V}(\tau)$, where $\tilde{V}(\tau)$ is the intercept-only check loss evaluated at the weighted empirical $\tau$-quantile of $y$.

### 2. Frisch–Newton Interior-Point with Mehrotra Predictor-Corrector (Portnoy & Koenker 1997)

To unify standard quantile regression ($\gamma = 0$) and the Hagemann (2017) wild cluster gradient bootstrap ($\gamma \neq 0$), `qreg-core` solves the bounded-variable dual LP:

$$\min_{d, s \in \mathbb{R}^n} (-y)^T d \qquad \text{subject to} \quad X^T d = b,\;\; d + s = \mathbf{1}_n,\;\; d, s \ge 0, \qquad b = (1 - \tau) X^T \mathbf{1}_n - \gamma.$$

At each interior-point iteration, columns are equilibrated by RMS scale $C = \operatorname{diag}(c_j)$ and the solver constructs and factors the $p \times p$ normal equations $M = X^T Q X$ **once** via Cholesky (falling back automatically to modified Cholesky, pivoted $LDL^T$, or Householder QR on $Q^{1/2} X$ when ill-conditioned), where $q_i = (z_i / d_i + w_i / s_i)^{-1}$ is computed overflow-safely. Two triangular solves compute the Mehrotra (1992) affine predictor and second-order centering corrector steps with damping $\beta_{\text{damp}} = 0.99995$. Termination requires relative duality gap $(d^T z + s^T w) / (1 + |\text{Obj}_P| + |\text{Obj}_D|)$, primal residual, and dual residual all below `tol` (default `1e-10`).

For large samples ($n \ge 4{,}000$, $\gamma = 0$), **Portnoy & Koenker (1997, §4) exact globbing** estimates a pilot subsample of size $m \approx \lceil 0.8 (p n)^{2/3} \rceil$, collapses confidently signed observations into two pseudo-observations $(x_L, y_L)$ and $(x_H, y_H)$, solves the reduced LP, and verifies complementary slackness on **every** original row—guaranteeing the exact global optimum or falling back automatically to direct full-sample Frisch–Newton.

### 3. Full Quantile Process, Crossing & Interquantile Inference

Process estimation over $\mathcal{T} = \{\tau_1 < \dots < \tau_K\}$ runs independently per $\tau_k$ across worker threads via `std::thread::scope`. Crossing diagnostics detect pairs where $x_i^T \hat{\beta}(\tau_{k+1}) < x_i^T \hat{\beta}(\tau_k) - 10^{-12}$, and monotone rearrangement (Chernozhukov, Fernández-Val & Galichon 2010) sorts each row's fitted quantile curve in non-decreasing order. Interquantile differences $\hat{\delta}(\tau_2, \tau_1) = \hat{\beta}(\tau_2) - \hat{\beta}(\tau_1)$ and joint Wald slope-equality tests use the exact cross-quantile covariance $(\min(\tau_1, \tau_2) - \tau_1\tau_2) H_n(\tau_1)^{-1} J_n H_n(\tau_2)^{-1}$ (or clustered $\sum_g S_g(\tau_1) S_g(\tau_2)^T$).

### 4. Powell (1991) Kernel Sandwich & Bootstrap Inference

With kernel-smoothed Hessian ("bread") $\hat{A}_n(\tau) = c_n^{-1} \sum_{i=1}^n \omega_i K(\hat{u}_i(\tau)/c_n) x_i x_i^T$ (supporting **Gaussian**, **Epanechnikov**, **Uniform**, and **Triangular** kernels with **Hall–Sheather (1988)**, **Bofinger (1975)**, **Silverman**, or manual bandwidths):

$$\widehat{\operatorname{Var}}_{\text{Powell}}(\hat{\beta}(\tau)) = c_{\text{dof}}^{\text{hc}}\, \tau(1 - \tau)\, \hat{A}_n(\tau)^{-1} \left(\sum_{i=1}^n \omega_i^2 x_i x_i^T\right) \hat{A}_n(\tau)^{-1},$$

$$\widehat{\operatorname{Var}}_{\text{Powell-Cluster}}(\hat{\beta}(\tau)) = c_{\text{dof}}^{\text{cluster}}\, \hat{A}_n(\tau)^{-1} \left(\sum_{g=1}^G S_g(\tau) S_g(\tau)^T\right) \hat{A}_n(\tau)^{-1}, \qquad S_g(\tau) = \sum_{i \in \mathcal{C}_g} \omega_i a_i(\tau) x_i,$$

where $a_i(\tau) = d_i(\tau) - (1 - \tau) \in [\tau - 1, \tau] = \partial \rho_\tau(\hat{u}_i(\tau))$ is the exact KKT optimal dual subgradient (eliminating 1-ULP sign-flip discontinuities at basic zero residuals and ensuring $\sum_g S_g(\tau) = 0$). Finite-sample corrections apply $c_{\text{dof}}^{\text{hc}} = \frac{n}{n-p}$ and $c_{\text{dof}}^{\text{cluster}} = \frac{G}{G-1}\frac{n-1}{n-p}$ with Student-$t$ critical values when `small_sample_dof = true`.

Implemented bootstraps (`std::thread::scope`, deterministic per-draw `Xoshiro256**` RNG streams):
- **Paired (XY) & Paired Cluster Block Bootstrap** (multiplicity-weighted row aggregation reduces bootstrap LP size by $\approx 1 - e^{-1}$ while solving the exact weighted objective).
- **Wild Bootstrap (Feng, He & Hu 2011):** $w_i = -2\tau$ w.p. $\tau$ and $2(1-\tau)$ w.p. $1-\tau$, matching both score moments and one-sided conditional densities at $0$.
- **Wild Cluster Gradient Bootstrap (Hagemann 2017):** solves $\min_\beta \sum_i \omega_i \rho_\tau(y_i - x_i^T\beta) - \beta^T \gamma^{(b)}(\tau)$ with $\gamma^{(b)}(\tau) = \kappa_{\text{dof}} \sum_{g=1}^G W_g^{(b)} S_g(\tau)$ (`Rademacher`, `Mammen`, or `StandardNormal`), preserving within-cluster sign correlation and cross-quantile dependence without kernel density estimation.

### 5. Counterfactual Distribution Decomposition (Chernozhukov, Fernández-Val & Melly 2013)

Integrating conditional quantile fits over a regression grid $\mathcal{U} = \{u_1, \dots, u_M\}$ with normalized quadrature weights (`Equal`, `Trapezoidal`, or `Trimmed { epsilon }`) yields the discrete counterfactual CDF:

$$\hat{F}_{Y\langle j \mid k \rangle}(y) = \sum_{i=1}^{n_k} \sum_{m=1}^M \bar{\omega}_{ki} w_m \, \mathbf{1}\!\left\{ x_{ki}^T \hat{\beta}_j(u_m) \le y \right\}, \qquad \hat{Q}_{Y\langle j \mid k \rangle}(\tau) = \inf\{y : \hat{F}_{Y\langle j \mid k \rangle}(y) \ge \tau\}.$$

Sorting the $n_k M$ support points once in $O(n_k M \log(n_k M))$ time computes $\hat{Q}_{Y\langle j \mid k \rangle}(\tau)$ to IEEE-754 precision with automatic monotone rearrangement. Under `ReferenceGroup0` ordering:

$$\underbrace{\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)}_{\text{Total}} = \underbrace{\Big[\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 1 \rangle}(\tau)\Big]}_{\text{Structure (Unexplained)}} + \underbrace{\Big[\hat{Q}_{Y\langle 0 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)\Big]}_{\text{Composition (Explained)}}.$$

Bootstrap replications yield pointwise SEs (`se_sd` and CFM Algorithm 1 `se_iqr`), simultaneous $(1-\alpha)$ uniform confidence bands via the studentized supremum quantile $\hat{c}_{1-\alpha}$, and Kolmogorov–Smirnov / Cramér–von Mises tests for zero effect, constant effect, and first-order stochastic dominance.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

This compiles `target/release/qreg` (exact path depends on `$CARGO_TARGET_DIR` if set).

### CLI Subcommands

```bash
# Self-contained synthetic Mincer wage demonstration
./target/release/qreg demo

# Generate a deterministic CPS-style Mincer panel CSV (N=50,000, p=10, G=50)
./target/release/qreg dgp --n 50000 --clusters 50 --seed 42 --output benchmarks/data/scale.csv

# Estimate full 19-quantile process, Powell/IID SEs, IQ/Wald, and CFM (2013) decomposition
./target/release/qreg estimate \
  --input benchmarks/data/scale.csv \
  --y-col log_wage \
  --cluster-col cluster \
  --group-col group \
  --output out/estimate.json

# Single quantile with custom tolerance and bootstrap draws
./target/release/qreg estimate \
  --input benchmarks/data/parity.csv \
  --tau 0.50 --tol 1e-10 --bootstrap-reps 200 \
  --output out/median.json

# Parity verification suite (incl. crossing rearrangement & B=200 bootstraps at tau=0.50)
./target/release/qreg parity --input benchmarks/data/parity.csv --bootstrap-reps 200 --output out/parity.json

# Cold + warm timing benchmark (add --threads 1 --no-preprocess for iso-core direct baseline)
./target/release/qreg bench --input benchmarks/data/scale.csv --runs 3 --output out/bench.json
```

### Rust Library API Example

```rust
use qreg_core::{
    decompose_counterfactual, fit_quantile_process, generate_mincer_panel,
    interquantile_difference, powell_covariance, CounterfactualConfig, MincerDgpConfig,
    PowellConfig, ProcessConfig, QregResult,
};

fn main() -> QregResult<()> {
    // 1. Generate deterministic Mincer panel (N = 2,000, p = 10, G = 50 clusters)
    let ds = generate_mincer_panel(&MincerDgpConfig::parity_preset())?;

    // 2. Estimate full 19-quantile process in parallel via std::thread::scope
    let proc_cfg = ProcessConfig::default();
    let proc_fit = fit_quantile_process(&ds.y, &ds.x, ds.weights.as_deref(), &proc_cfg)?;

    // 3. Cluster-robust Powell (1991) kernel sandwich SEs at tau = 0.50 (index 9)
    let powell_cfg = PowellConfig {
        cluster_ids: ds.clusters.clone(),
        ..PowellConfig::default()
    };
    let median_inf = powell_covariance(&proc_fit.fits[9], &ds.x, ds.weights.as_deref(), &powell_cfg)?;
    println!("tau=0.50 education coef={:.6} (se={:.6})", median_inf.coefficients[1], median_inf.std_errors[1]);

    // 4. Interquantile 90-10 slope difference (tau = 0.10 at index 1, tau = 0.90 at index 17)
    let iq = interquantile_difference(
        &proc_fit.fits[1],
        &proc_fit.fits[17],
        &ds.x,
        ds.weights.as_deref(),
        &powell_cfg,
    )?;
    println!("90-10 union diff={:+.6} (t={:+.2})", iq.diff[5], iq.t_stats[5]);

    // 5. CFM (2013) counterfactual decomposition (point only; set bootstrap_reps > 0 for bands/tests)
    let cf_cfg = CounterfactualConfig {
        bootstrap_reps: 0,
        ..CounterfactualConfig::default()
    };
    let _ = (decompose_counterfactual, cf_cfg); // pass split (y0, x0) and (y1, x1) groups
    Ok(())
}
```

Run the self-contained PhD Monte Carlo & empirical replication example:

```bash
cargo run --release --example phd_replication
```

---

## Foreign Language Wrappers (Python, R & Stata)

Zero-extra-crate wrappers call the compiled `qreg` binary (`qreg-cli`, with `--vcov` for exact $p \times p$ covariance matrices) directly from Python, R, or Stata:

- **Python** — [`wrappers/python/qreg_py.py`](wrappers/python/qreg_py.py) (`numpy` + stdlib; accepts Pandas objects via duck typing; `python3 -m doctest -v wrappers/python/qreg_py.py` and `python3 wrappers/python/qreg_py.py`).
- **R** — [`wrappers/r/qreg.R`](wrappers/r/qreg.R) (`data.table::fwrite` with `utils::write.csv` fallback + built-in pure base-R RFC 8259 JSON parser; returns S3 `"qreg_rs"` with `coef()`, `vcov()`, `print()`, `summary()`).
- **Stata** — [`wrappers/stata/qreg.ado`](wrappers/stata/qreg.ado) (full-precision temp CSV + `shell` + pure built-in Mata JSON parser; posts `e(b)`, `e(V)`, `e(sample)`, `e(B)`, `e(SE)`, `e(cfm)` into `e()`/`r()` for native `test` and `lincom`).

---

## Numerical Parity & Verification

Parity targets: **`1e-6`** on quantile coefficients, **`1e-4`** on check-loss objective, **`1e-6`** on SEs, **`1e-5`** on CFM curves.

### Table 4 — Cross-Engine Parity Matrix (`max_abs_diff` from [`benchmarks/results.json`](benchmarks/results.json))

| Comparison | Dataset / Scope | Max Coef Diff | Max Check-Loss Diff | Max Powell HC SE Diff | Max Powell Cluster SE Diff | Max IID SE Diff |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rust_parity` vs Python `highs-ipm` (`ms5`) | `parity.csv` (`19q`) | **`2.02e-11`** | **`6.82e-13`** | **`6.14e-13`** | **`7.59e-13`** | **`2.69e-11`** |
| `rust_parity` vs R 4.6.2 FN-IP (`m5`) | `parity.csv` (`19q`) | **`6.67e-10`** | **`1.09e-10`** | **`6.39e-11`** | **`1.80e-10`** | `1.22e-02`¹ |
| `rust_parity` vs StataNow 19.5 SE (`mm4`) | `parity.csv` (`19q`) | **`2.02e-11`** | **`6.82e-13`** | **`6.15e-13`** | `7.14e-03`² | **`2.69e-11`** |
| `rust_parity` vs Python `statsmodels` IRLS (`ms5`) | `parity.csv` (`19q`) | `4.58e-06`³ | **`1.38e-06`** | **`4.00e-07`** | `4.88e-03`²,³ | `2.16e-02`³ |
| `rust_ms5` vs Python `highs-ipm` (`ms5`) | `scale.csv` (`5` key q) | **`6.09e-10`** | **`2.12e-10`** | **`1.81e-11`** | **`2.59e-10`** | — |
| `rust_ms5` vs R 4.6.2 FN-IP (`m5`) | `scale.csv` (`5` key q) | **`6.08e-10`** | **`1.94e-10`** | **`1.80e-11`** | **`2.59e-10`** | — |
| `rust_ms5` vs StataNow 19.5 SE (`mm4`) | `scale.csv` (`5` key q) | **`6.09e-10`** | **`2.12e-10`** | **`1.81e-11`** | `4.56e-05`² | — |
| `rust_ms5` vs Python `statsmodels` IRLS (`ms5`) | `scale.csv` (`5` key q) | `1.36e-05`³ | **`1.54e-06`** | **`3.07e-07`** | `4.90e-05`²,³ | — |
| **Cross-host Rust (`rust_ms5` vs `rust_m5`/`mm4`/`m4`)** | `scale.csv` (`5` key q + CFM) | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | — |

- ¹ **R IID SE note:** matches `rust_parity` to `<= 1.85e-11` on `17` of `19` quantiles; differs at $\tau = 0.05$ (`1.22e-02`) and $\tau = 0.80$ (`3.85e-04`) due to Siddiqui step-function order-statistic jump sensitivity.
- ² **Discontinuous residual score note:** Stata `qreg` (simplex) and `statsmodels` IRLS do not expose dual LP multipliers, so those baselines evaluate discontinuous $\psi_\tau(\hat{u}_i) = \tau - \mathbf{1}\{\hat{u}_i < 0\}$, which flips sign on 1-ULP basic zeros. `qreg-rs` and the exact LP oracles (Python HiGHS-IPM and R FN-IP) use exact KKT dual subgradients $a_i(\tau) = d_i(\tau) - (1 - \tau)$ and agree to **`<= 2.59e-10`** on `scale.csv` and **`<= 1.80e-10`** on `parity.csv`.
- ³ **`statsmodels` IRLS clamp:** `statsmodels` 0.15.0 clamps `|resid| < 1e-6` internally inside `QuantReg.fit()`, capping coefficient accuracy around `4.6e-6` (`parity.csv`) to `1.4e-5` (`scale.csv`).
- **CFM (2013) decomposition parity on `scale.csv` (`results.json`):** `Total = Structure + Composition` holds to `0.0`; max total-effect diff vs `rust_ms5` is **`8.18e-06`** (Python HiGHS-IPM), **`5.62e-06`** (R 4.6.2 FN-IP), and **`2.92e-05`** (StataNow 19.5 SE).
- **Additional 3-way checks in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json):** across all 19 quantiles on `real_cdc_places_acs.csv` (`N = 2,149`), `qreg` matches HiGHS-IPM and StataNow 19.5 SE to **`1.20e-10`** on coefficients, **`9.09e-12`** on check loss, **`9.79e-11`** on Powell cluster SEs (vs HiGHS-IPM), and **`8.45e-11`** on CFM total effect; on `scale.csv`, direct vs. Portnoy–Koenker preprocessed parity is **`6.08e-10`** on coefficients and **`2.12e-10`** on check loss; and $B = 200$ bootstrap Monte Carlo SEs at $\tau = 0.50$ (`parity.csv`) match Python within `17.4%` (`paired_xy`) and `10.7%` (`paired_cluster`).

### Running Local Verification

CI is 100% local (zero `.github/workflows/` files). Run all four verification gates and the automated parity comparator:

```bash
# Gates: (1) zero .github/workflows, (2) cargo fmt --check, (3) cargo clippy -D warnings, (4) cargo test --workspace --release
bash scripts/verify.sh

# Re-run full Python / Rust / Stata parity & iso-core timing comparison
python3 benchmarks/compare_parity.py
```

Audit findings (all 10 numerical and benchmark-fairness issues found and fixed) are documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. tiny samples:** Speedups are largest on full multi-quantile processes, large $N$, CFM decompositions, and multi-hundred-rep bootstraps (`74.73×`–`345.49×` same-host compute speedups on `scale.csv`; `83.51 ms` vs `1,390.10 + 9,621.68 ms` including 200-rep bootstraps on `parity.csv`). On a single tiny quantile fit ($N < 500$), process startup and CSV parsing dominate.
- **Single-core vs. multi-core scaling:** `fit_quantile_process` parallelizes across the $K$ quantiles, capping concurrency at $\min(K, C_{\text{cores}})$ (on `scale.csv`, `ms5` 18 threads achieve `7.00×` over 1 thread—`49.55 ms` vs `347.07 ms`—because tail quantiles take more IP iterations and bound the makespan). Bootstrap replications ($B \ge 200$) and CFM bootstraps scale more uniformly across all cores.
- **Exact preprocessing fallback:** Portnoy–Koenker globbing activates for $n \ge 4{,}000$ (achieving `19/19` hits on `scale.csv` and `cms_hrrp_real.csv`). If fix-up rounds exceed 8 or $|J_M| > 0.65n$, the solver falls back automatically to direct full-sample Frisch–Newton to preserve exact optimality.
- **Non-unique LP optimal faces (dual degeneracy):** With sparse binary indicators (e.g., `parity.csv` CFM group 0, `n_0 = 1,322`), interior-point converges to the analytic center of the optimal face while simplex/HiGHS picks a vertex. Check losses match to `3.55e-13` (`parity_summary.json`), while individual dummy coordinates can differ along the flat face (`9.46e-4`), shifting discrete CFM quantiles by `2.02e-4`.
- **Small-$G$ dual infeasibility in Hagemann (2017) bootstrap:** For very small cluster counts $G$, a perturbation $\gamma^{(b)}$ can exit the dual polytope $\{X^T d - (1-\tau)X^T\mathbf{1}_n : d \in [0, 1]^n\}$. `qreg-core` detects infeasibility cleanly via `QregError::InfeasibleProblem`, increments `failed_draws`, and excludes infeasible draws from covariance estimation.
- **Dense normal equations:** Factoring $M = X^T Q X \in \mathbb{R}^{p \times p}$ costs $O(np^2 + p^3)$ per IP iteration, which is optimal for microeconometrics ($N \le 10^6$, $p \le 200$) rather than ultra-high-dimensional sparse problems ($p \gg 500$).
- **Fleet coverage gap:** The Linux x86_64 host `b1` was unavailable during the `2026-12-29T17:58:01Z` measurement run (`engines.rust_b1: null` in `benchmarks/results.json`). All measured timings above are on Apple Silicon (`ms5`, `m5`, `m4`, `mm4`).

---

## Repository Layout

```text
qreg-rs/
├── Cargo.toml                       # Workspace manifest (opt-level=3, fat LTO, codegen-units=1)
├── crates/
│   ├── qreg-core/                   # Zero-dependency library crate ([dependencies] empty)
│   │   ├── Cargo.toml
│   │   ├── src/
│   │   │   ├── lib.rs               # #![forbid(unsafe_code)], #![deny(unwrap_used, expect_used)]
│   │   │   ├── solver.rs            # Frisch–Newton Mehrotra PC + Portnoy–Koenker exact globbing
│   │   │   ├── process.rs           # Parallel quantile process, crossing diagnostics, rearrangement, IQ
│   │   │   ├── inference.rs         # Powell HC/cluster sandwich, IID, paired/wild/Hagemann bootstrap, Wald
│   │   │   ├── counterfactual.rs    # CFM (2013) decomposition, exact inversion, uniform bands, KS/CMS
│   │   │   ├── linalg.rs            # Cholesky, LDL^T, LU, Householder QR, symmetric eigen, special funcs
│   │   │   ├── io.rs                # Zero-dep CSV/typed CSV parser, Dataset, RFC 8259 JSON emitter
│   │   │   ├── dgp.rs               # Deterministic CPS-style Mincer wage panel DGP
│   │   │   ├── rng.rs               # Deterministic Xoshiro256** PRNG streams
│   │   │   └── error.rs             # Structured QregError enum
│   │   └── tests/                   # Unit & integration tests
│   └── qreg-cli/                    # Zero-dep CLI depending solely on qreg-core
│       ├── Cargo.toml
│       └── src/main.rs              # Subcommands: estimate, parity, bench, demo, dgp
├── benchmarks/
│   ├── generate_data.py             # Builds parity.csv, scale.csv, real_cdc_places_acs.csv
│   ├── bench_python.py              # statsmodels IRLS + SciPy HiGHS-IPM exact oracle
│   ├── bench_r.R                    # R 4.6.2 Frisch–Newton Mehrotra IP + data.table
│   ├── bench_stata.do               # StataNow 19.5 SE qreg/sqreg + Mata Powell/CFM
│   ├── compare_parity.py            # Automated parity & iso-core speedup verifier
│   ├── results.json                 # Live cross-fleet benchmark & parity measurements
│   └── parity_summary.json          # Detailed 3-way parity & iso-core ablation summary
├── docs/
│   ├── MATH_SPEC.md                 # Complete mathematical & algorithmic specification
│   ├── PHD_GUIDE.md                 # PhD econometrics guide & Monte Carlo workflows
│   ├── EMPIRICAL_RESULTS.md         # Empirical public-data replications (ACS/CDC PLACES + CMS SNF)
│   ├── AUDIT_REPORT.md              # Stage 7 adversarial audit report (10 findings fixed)
│   └── DATA_PROVENANCE.md           # Real empirical dataset & synthetic DGP provenance
├── examples/
│   ├── phd_replication.rs           # Reproducible Monte Carlo, empirical study & LaTeX tables
│   └── real_data_analysis.py        # Public federal agency dataset pipeline (ACS + CMS)
├── wrappers/
│   ├── python/qreg_py.py            # Zero-extra-dep Python/NumPy wrapper + doctests & example
│   ├── r/qreg.R                     # R wrapper (data.table::fwrite + pure base-R JSON parser, S3 API)
│   └── stata/qreg.ado               # Stata .ado wrapper (temp CSV + shell + pure Mata JSON -> e()/r())
└── scripts/
    └── verify.sh                    # Local-only 4-gate CI verification script
```

---

## References

1. **Koenker, R., & Bassett, G., Jr. (1978).** Regression Quantiles. *Econometrica*, 46(1), 33–50. https://doi.org/10.2307/1913643
2. **Portnoy, S., & Koenker, R. (1997).** The Gaussian Hare and the Laplacian Tortoise: Computability of Squared-Error versus Absolute-Error Estimators. *Statistical Science*, 12(4), 279–300. https://doi.org/10.1214/ss/1030037960
3. **Powell, J. L. (1991).** Estimation of Monotonic Regression Models under Quantile Restrictions. In W. A. Barnett, J. Powell, & G. E. Tauchen (Eds.), *Nonparametric and Semiparametric Methods in Econometrics and Statistics* (pp. 357–384). Cambridge University Press.
4. **Chernozhukov, V., Fernández-Val, I., & Melly, B. (2013).** Inference on Counterfactual Distributions. *Econometrica*, 81(6), 2205–2268. https://doi.org/10.3982/ECTA10582
5. **Mehrotra, S. (1992).** On the Implementation of a Primal-Dual Interior Point Method. *SIAM Journal on Optimization*, 2(4), 575–601. https://doi.org/10.1137/0802028
6. **Hall, P., & Sheather, S. J. (1988).** On the Distribution of a Studentized Quantile. *Journal of the Royal Statistical Society: Series B (Methodological)*, 50(3), 381–391.
7. **Bofinger, E. (1975).** Estimation of a Density Function Using Order Statistics. *Australian Journal of Statistics*, 17(1), 1–7.
8. **Koenker, R., & Machado, J. A. F. (1999).** Goodness of Fit and Related Inference Processes for Quantile Regression. *Journal of the American Statistical Association*, 94(448), 1296–1310.
9. **Chernozhukov, V., Fernández-Val, I., & Galichon, A. (2010).** Quantile and Probability Curves Without Crossing. *Econometrica*, 78(3), 1093–1125.
10. **Feng, X., He, X., & Hu, J. (2011).** Wild Bootstrap for Quantile Regression. *Biometrika*, 98(4), 995–999.
11. **Parente, P. M. D. C., & Santos Silva, J. M. C. (2016).** Quantile Regression with Clustered Data. *Journal of Econometric Methods*, 5(1), 1–15.
12. **Hagemann, A. (2017).** Cluster-Robust Bootstrap Inference in Quantile Regression Models. *Journal of the American Statistical Association*, 112(517), 446–456.
13. **Melly, B. (2005).** Decomposition of Differences in Distribution Using Quantile Regression. *Labour Economics*, 12(4), 577–590.

## License

MIT — see [`LICENSE`](LICENSE).
