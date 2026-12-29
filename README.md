# qreg-rs

**Quantile Regression, Quantile Process & Counterfactual Decomposition in Pure Base Rust**

`qreg-rs` implements the full modern quantile econometrics stack in a single, zero-dependency, safe Rust workspace:

- **Koenker–Bassett (1978, *Econometrica*) Quantile Regression** via the **Portnoy–Koenker (1997, *Statistical Science*)** Frisch–Newton primal-dual interior-point solver with **Mehrotra (1992)** predictor-corrector, column RMS equilibration, and optional exact globbing preprocessing (`n >= 4,000`).
- **Full Quantile Process** across arbitrary strictly increasing grids $\tau \in \mathcal{T} \subset (0, 1)$ (canonical $K = 19$: $\{0.05, 0.10, \dots, 0.95\}$) with `std::thread::scope` multi-core execution, quantile-crossing diagnostics, **Chernozhukov, Fernández-Val & Galichon (2010, *Econometrica*)** monotone rearrangement, interquantile range inference, and joint Wald slope-equality tests.
- **Asymptotic & Bootstrap Inference**: **Powell (1991)** kernel sandwich covariance (heteroskedastic and **Parente & Santos Silva (2016)** cluster-robust using exact KKT dual subgradients), paired (XY) and paired cluster block bootstrap, **Feng, He & Hu (2011, *Biometrika*)** asymmetric wild bootstrap, and **Hagemann (2017, *JASA*)** wild cluster gradient bootstrap.
- **Counterfactual Distribution Decomposition** following **Chernozhukov, Fernández-Val & Melly (2013, *Econometrica*)**: exact discrete support inversion (zero $y$-grid approximation error), `Total = Structure + Composition` decomposition identity, simultaneous uniform confidence bands, and Kolmogorov–Smirnov / Cramér–von Mises functional hypothesis tests.

> **Data provenance note.** `acs_pums_wages.csv` was not present in `$REAL_DATA_DIR` on the build host (`/Volumes/T7/rust-econ-fleet/real_data`, checked 2026-12-29). The matching real empirical public ACS dataset present (`cdc_places_acs_real.csv`, U.S. Census Bureau ACS 2017–2021 5-year tract-level measures published via CDC PLACES) was sliced into `benchmarks/data/real_cdc_places_acs.csv` (`N = 2,149` complete tracts, `p = 10` incl. intercept, `G = 106` counties across 4 states, binary CFM group `high_minority`) for empirical validation and parity checks. Deterministic CPS-style Mincer wage panels (`parity.csv`: `N = 2,000, p = 10, G = 50`; `scale.csv`: `N = 50,000, p = 10, G = 50, 19 quantiles`) are generated with fixed seed `42` by [`benchmarks/generate_data.py`](benchmarks/generate_data.py). Full details are in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

---

## Why Pure Base Rust Matters for Empirical Research

Applied quantile regression workflows are routinely split across incompatible ecosystems: Stata's `qreg`/`sqreg` (simplex-based, slow at $N = 50{,}000$, does not expose dual multipliers for exact cluster scores), R's `quantreg` and `Counterfactual` (Fortran/C runtime dependencies), and Python's `statsmodels.QuantReg` (IRLS internally clamps `|resid| < 1e-6`, capping coefficient precision around `1e-5` and raising iteration warnings).

`qreg-rs` removes both the numerical compromises and the dependency surface:

1. **Zero external dependencies.** [`crates/qreg-core/Cargo.toml`](crates/qreg-core/Cargo.toml) has an empty `[dependencies]` section; [`crates/qreg-cli/Cargo.toml`](crates/qreg-cli/Cargo.toml) depends solely on `qreg-core`. There is no `clap`, `serde`, `rand`, `rayon`, BLAS, LAPACK, or OpenSSL. It compiles offline with a standard Rust toolchain (`rustc 1.98.1` / `cargo 1.98.1`).
2. **Memory-safe, panic-free library design.** Both crates enforce `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used, clippy::expect_used)]`. All fallible operations return `Result<T, QregError>`.
3. **Bit-exact cross-host reproducibility.** Across all four measured Apple Silicon machines (`ms5`, `m5`, `mm4`, `m4`) in `benchmarks/results.json`, `max_abs_diff` is **`0.0`** on coefficients, check losses, and counterfactual decomposition curves.
4. **Full end-to-end speed.** One release binary runs the complete 19-quantile process, Powell HC and cluster-robust SEs, IID SEs, interquantile 90–10 Wald test, and CFM (2013) decomposition on `N = 50,000, p = 10` in **`188.53 ms`** median compute (**`199.68 ms`** end-to-end including CSV load) on `ms5`.

---

## Live Measured Benchmarks

All figures in Tables 1 and 3 come directly from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T11:51:53Z`). Table 2 reports the iso-core (1-thread) and preprocessing ablation on `ms5` from [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), labeled explicitly.

**Workload (every timed engine runs the same tasks):** `19` quantiles ($\tau \in \{0.05, 0.10, \dots, 0.95\}$) + Powell (1991) HC & cluster-robust SEs + IID SEs + interquantile 90–10 & joint Wald test + CFM (2013) point decomposition (`n_0 = 33,060, n_1 = 16,940` on `scale.csv`). Same-host ratios compare engines on identical hardware; cross-host ratios are labeled explicitly for reference only.

### Table 1 — Scale Benchmark (`scale.csv`: `N = 50,000`, `p = 10`, `G = 50`, `19` quantiles)

| Host / Hardware | Engine | Threads | Runs | Load (ms) | Median Compute (ms) | Median E2E (ms) | Breakdown: Proc / Inf / CFM (ms) | Same-Host Speedup (Compute / E2E) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `ms5` (Apple M5 Max) | **Rust `qreg` (`rust_ms5`, preproc 14/19)** | 18 | 3 | `11.15` | **`188.53`** | **`199.68`** | `84.04` / `10.89` / `92.25` | **`1.00×` / `1.00×`** |
| `ms5` (Apple M5 Max) | Python `statsmodels` 0.15.0 IRLS¹ | — | 3 | `6.81` | `11,022.62` | `11,029.43` | `6,128.50` / `149.26` / `4,748.39` | **`58.47×` / `55.23×`** |
| `ms5` (Apple M5 Max) | Python SciPy 1.18.1 HiGHS-IPM oracle | — | 1 | — | `16,253.97` | — | exact dual LP oracle | **`86.21×`** (compute) |
| `m4` (Apple M4) | **Rust `qreg` (`rust_m4`, preproc 14/19)** | 10 | 3 | `11.85` | **`304.09`** | **`315.94`** | `140.33` / `18.02` / `146.16` | **`1.00×` / `1.00×`** |
| `m4` (Apple M4) | Python `statsmodels` 0.15.0 IRLS¹ | — | 3 | `7.24` | `11,983.48` | `11,990.72` | `8,241.68` / `276.82` / `7,260.85` | **`39.41×` / `37.95×`** |
| `m4` (Apple M4) | Python SciPy 1.18.1 HiGHS-IPM oracle | — | 1 | — | `19,403.55` | — | exact dual LP oracle | **`63.81×`** (compute) |
| `m5` (Apple M5) | **Rust `qreg` (`rust_m5`, preproc 14/19)** | 10 | 3 | `21.44` | **`277.46`** | **`298.91`** | `128.23` / `16.73` / `138.66` | **`1.00×` / `1.00×`** |
| `m5` (Apple M5) | R 4.6.2 Frisch–Newton IP (`data.table::fread`)² | — | 3 | `4.00` | `6,280.00` | `6,284.00` | `3,170.00` / `152.00` / `3,036.00` | **`22.63×` / `21.02×`** |
| `mm4` (Apple M4 Mini) | **Rust `qreg` (`rust_mm4`, preproc 14/19)** | 10 | 3 | `33.51` | **`339.09`** | **`372.61`** | `158.52` / `20.09` / `160.48` | **`1.00×` / `1.00×`** |
| `mm4` (Apple M4 Mini) | StataNow 19.5 SE (`qreg`/`sqreg` + Mata)³ | — | 1 | `94.00` | `30,537.00` | `30,631.00` | capped at 1 run (60s timeout) | **`90.06×` / `82.21×`** |
| `b1` (Linux x86_64) | Rust (`rust_b1`) | — | — | — | *skipped* | *skipped* | unavailable (`null` in `results.json`) | — |

Notes from `benchmarks/results.json`:
- `rust_ms5` cold run: `11.15 ms` load, `191.76 ms` compute, `202.92 ms` end-to-end; warm compute runs: `[188.53, 195.16, 187.18] ms`; max duality gap `7.06e-11`, max primal residual `1.53e-16`, max dual residual `2.34e-13`.
- Cross-host reference (different CPUs, **not** same-host comparisons): `r_m5` (`6,280.00 ms`) vs `rust_ms5` (`188.53 ms`) is `33.31×`; `stata_mm4` (`30,537.00 ms`) vs `rust_ms5` (`188.53 ms`) is `161.97×`.
- ¹ Python `3.12.14` (`ms5`, NumPy `2.6.0`, SciPy `1.18.1`, Pandas `3.1.2`, `statsmodels 0.15.0`, peak RSS `302.22 MB`, 1 iteration warning on `scale.csv`; warm runs `[11019.02, 11022.62, 11026.15] ms`). On `m4`: Python `3.12.13` (`[11983.48, 11972.12, 15779.35] ms`, peak RSS `282.69 MB`).
- ² R `4.6.2 (2026-10-29)` on `aarch64-apple-darwin27.0.0`, packages `base, stats, utils, data.table`; warm runs `[6280.00, 6212.00, 6358.00] ms`.
- ³ StataNow `19.5 SE` on `mm4`, full uncapped `N = 50,000` rows, `p = 10`, 19 quantiles + CFM group fits; capped at 1 run to stay within 60s timeout.

### Table 2 — Iso-Core Ablation (`scale.csv` on `ms5`) & Small/Real Dataset Timings

**Iso-core & preprocessing ablation on `scale.csv` (`ms5`, source: [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json)):**

| Configuration | Threads | Preprocessing | Median Compute (ms) | vs Python `statsmodels` (`11,022.62 ms`) | Incremental Gain |
| :--- | ---: | :--- | ---: | ---: | :--- |
| Rust direct (`--threads 1 --no-preprocess`) | 1 | off | `1,688.66` | **`6.53×`** | baseline (single-core direct) |
| Rust preprocessed (`--threads 1`) | 1 | on (14/19) | `1,058.27` | **`10.42×`** | **`1.60×`** from Portnoy–Koenker globbing |
| Rust multi-core (`--threads 18`) | 18 | on (14/19) | `189.55` | **`58.15×`** | **`5.58×`** from 18T over 19 quantiles |

**Small & real-data timings (`N = 2,000` `parity.csv` and `N = 2,149` `real_cdc_places_acs.csv`):**

| Dataset | Rust 18T (`parity_summary.json`) | Rust 1T (`parity_summary.json`) | Python `statsmodels` (`results.json`, `ms5`) | Python HiGHS-IPM (`results.json`, `ms5`) | R 4.6.2 FN-IP (`results.json`, `m5`) | StataNow 19.5 SE (`results.json`, `mm4`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `parity.csv` (`N = 2,000, G = 50`) | `6.61 ms` | `50.21 ms` | `1,378.18 ms` (208.50× vs 18T; 27.45× vs 1T) | `483.66 ms` | `359.00 ms` | `854.00 ms` (+ `212.00 ms` load) |
| `real_cdc_places_acs.csv` (`N = 2,149, G = 106`) | `6.95 ms` | `50.16 ms` | `1,757.38 ms` (252.96× vs 18T; 35.03× vs 1T) | `510.00 ms` | `233.00 ms` | `956.00 ms` (+ `13.00 ms` load) |

*(Note: `rust_parity` in `results.json` runs the full parity suite **including** 200-replication paired XY and paired cluster bootstraps at $\tau = 0.50$, finishing in **`119.33 ms`**; Python's 200-rep bootstrap alone took `9,595.40 ms` on `ms5`.)*

### Table 3 — Headline Estimates on `scale.csv` (`N = 50,000`, `p = 10`, `G = 50`, from `benchmarks/results.json`)

**Selected quantiles (Powell Cluster-Robust SEs in parentheses):**

| $\tau$ | `education` | `union` | `female` | Check Loss | Pseudo-$R^1(\tau)$ | IP Iters | Globbing Used |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0.10` | `0.083369` (`0.000773`) | `0.208481` (`0.005750`) | `-0.167303` (`0.003893`) | `2257.9812` | `0.425895` | 24 | yes |
| `0.25` | `0.089041` (`0.000676`) | `0.172608` (`0.003749`) | `-0.158839` (`0.002672`) | `3882.5902` | `0.448833` | 15 | yes |
| `0.50` | `0.095187` (`0.000636`) | `0.139462` (`0.003317`) | `-0.156760` (`0.002825`) | `4783.4488` | `0.455920` | 15 | yes |
| `0.75` | `0.101880` (`0.000679`) | `0.112027` (`0.003487`) | `-0.158793` (`0.002949`) | `3872.6266` | `0.447180` | 17 | no (fallback) |
| `0.90` | `0.108199` (`0.000789`) | `0.081423` (`0.004622`) | `-0.161063` (`0.003602`) | `2245.0094` | `0.425272` | 17 | yes |

- **Interquantile 90–10 slope differences (cluster-robust):**
  - `education`: `+0.024829` (SE `0.001070`, $t = +23.22$, $p = 4.297 \times 10^{-28}$) — upper-tail inequality widens with schooling.
  - `union`: `-0.127058` (SE `0.006433`, $t = -19.75$, $p = 5.575 \times 10^{-25}$) — unionization compresses wage dispersion.
  - `female`: `+0.006239` (SE `0.004551`, $t = +1.37$, $p = 0.1767$).
- **Joint Wald slope-equality test ($\beta(0.90) = \beta(0.10)$, 9 slopes):** $\chi^2(9) = 1101.1635$ ($p = 2.602 \times 10^{-231}$), $F(9, 49) = 122.3515$ ($p = 1.935 \times 10^{-30}$).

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

Complete derivations, linear-algebra fallbacks, and edge-case specifications are in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Koenker–Bassett (1978) Quantile Regression

Given $(y, X, \omega)$ with $\omega_i > 0$ and $\tau \in (0, 1)$, the estimator minimizes the asymmetric check-loss objective (absorbing $\omega_i$ via positive homogeneity $\tilde{y}_i = \omega_i y_i, \tilde{x}_i = \omega_i x_i$):

$$\hat{\beta}(\tau) \in \arg\min_{\beta \in \mathbb{R}^p} \sum_{i=1}^n \omega_i \rho_\tau(y_i - x_i^T \beta), \qquad \rho_\tau(u) = u\big(\tau - \mathbf{1}\{u < 0\}\big).$$

Local goodness of fit (Koenker & Machado 1999) is $R^1(\tau) = 1 - \hat{V}(\tau) / \tilde{V}(\tau)$, where $\tilde{V}(\tau)$ is the intercept-only check loss at the weighted empirical $\tau$-quantile.

### 2. Frisch–Newton Interior-Point with Mehrotra Predictor-Corrector (Portnoy & Koenker 1997)

To unify standard QR ($\gamma = 0$) and the Hagemann (2017) wild cluster gradient bootstrap ($\gamma \neq 0$), `qreg-core` solves the bounded-variable dual LP:

$$\min_{d, s \in \mathbb{R}^n} (-y)^T d \qquad \text{subject to} \quad X^T d = b,\;\; d + s = \mathbf{1}_n,\;\; d, s \ge 0, \qquad b = (1 - \tau) X^T \mathbf{1}_n - \gamma.$$

At each iteration, columns are equilibrated by RMS scale $C = \operatorname{diag}(c_j)$ and the solver factors $M = X^T Q X \in \mathbb{R}^{p \times p}$ **once** via Cholesky (with modified Cholesky / $LDL^T$ / Householder QR fallback when ill-conditioned), where $q_i = (z_i / d_i + w_i / s_i)^{-1}$ is computed overflow-safely. Two triangular solves yield the Mehrotra (1992) affine predictor and second-order centering corrector steps with damping $\beta_{\text{damp}} = 0.99995$. Convergence requires relative duality gap $(d^T z + s^T w)/(1 + |\text{Obj}_P| + |\text{Obj}_D|)$, primal residual, and dual residual all below `tol` (default `1e-10`).

For large samples ($n \ge 4{,}000$, $\gamma = 0$), **Portnoy–Koenker (1997, §4) exact globbing** solves a pilot subsample of size $m \approx \lceil 0.8 (p n)^{2/3} \rceil$, collapses confidently signed observations into two pseudo-observations $(x_L, y_L)$ and $(x_H, y_H)$, solves the reduced LP, and verifies complementary slackness on **every** original row — guaranteeing exact global optimality or falling back automatically to direct Frisch–Newton.

### 3. Full Quantile Process, Crossing & Interquantile Inference

Fitting over $\mathcal{T} = \{\tau_1 < \dots < \tau_K\}$ runs independently per $\tau_k$ via `std::thread::scope`. Crossing diagnostics count inversions where $x_i^T \hat{\beta}(\tau_{k+1}) < x_i^T \hat{\beta}(\tau_k) - 10^{-12}$, and monotone rearrangement (Chernozhukov, Fernández-Val & Galichon 2010) sorts each row's fitted quantile curve in non-decreasing order. Interquantile differences $\hat{\delta} = \hat{\beta}(\tau_2) - \hat{\beta}(\tau_1)$ and joint Wald slope-equality tests use the exact cross-quantile covariance $(\min(\tau_1, \tau_2) - \tau_1\tau_2) H_n(\tau_1)^{-1} J_n H_n(\tau_2)^{-1}$ (or clustered $\sum_g S_g(\tau_1) S_g(\tau_2)^T$).

### 4. Powell (1991) Kernel Sandwich & Bootstrap Inference

With bread matrix $\hat{A}_n(\tau) = c_n^{-1} \sum_{i=1}^n \omega_i K(\hat{u}_i(\tau)/c_n) x_i x_i^T$ (supporting **Gaussian**, **Epanechnikov**, **Uniform**, and **Triangular** kernels with **Hall–Sheather (1988)**, **Bofinger (1975)**, **Silverman**, or manual bandwidths):

$$\widehat{\operatorname{Var}}_{\text{Powell}}(\hat{\beta}(\tau)) = c_{\text{dof}}^{\text{hc}}\, \tau(1 - \tau)\, \hat{A}_n(\tau)^{-1} \left(\sum_{i=1}^n \omega_i^2 x_i x_i^T\right) \hat{A}_n(\tau)^{-1},$$

$$\widehat{\operatorname{Var}}_{\text{Powell-Cluster}}(\hat{\beta}(\tau)) = c_{\text{dof}}^{\text{cluster}}\, \hat{A}_n(\tau)^{-1} \left(\sum_{g=1}^G S_g(\tau) S_g(\tau)^T\right) \hat{A}_n(\tau)^{-1}, \qquad S_g(\tau) = \sum_{i \in \mathcal{C}_g} \omega_i a_i(\tau) x_i,$$

where $a_i(\tau) = d_i(\tau) - (1 - \tau) \in [\tau - 1, \tau] = \partial \rho_\tau(\hat{u}_i(\tau))$ is the exact KKT optimal dual subgradient (eliminating 1-ULP sign-flip discontinuities at basic zero residuals and guaranteeing $\sum_g S_g(\tau) = 0$). Finite-sample corrections apply $c_{\text{dof}}^{\text{hc}} = \frac{n}{n-p}$ and $c_{\text{dof}}^{\text{cluster}} = \frac{G}{G-1}\frac{n-1}{n-p}$ with Student-$t$ critical values when `small_sample_dof = true`.

Implemented bootstraps (`std::thread::scope`, deterministic per-draw RNG streams):
- **Paired (XY) & Paired Cluster Block Bootstrap** (multiplicity-weighted aggregation reduces LP size by $\approx 1 - e^{-1}$ while solving the exact objective).
- **Wild Bootstrap (Feng, He & Hu 2011):** $w_i = -2\tau$ w.p. $\tau$ and $2(1-\tau)$ w.p. $1-\tau$, matching both score and one-sided conditional densities at $0$.
- **Wild Cluster Gradient Bootstrap (Hagemann 2017):** solves $\min_\beta \sum_i \omega_i \rho_\tau(y_i - x_i^T\beta) - \beta^T \gamma^{(b)}(\tau)$ with $\gamma^{(b)}(\tau) = \kappa_{\text{dof}} \sum_{g=1}^G W_g^{(b)} S_g(\tau)$ (`Rademacher`, `Mammen`, or `StandardNormal`), preserving within-cluster sign correlation and cross-quantile dependence without kernel density estimation.

### 5. Counterfactual Distribution Decomposition (Chernozhukov, Fernández-Val & Melly 2013)

Integrating conditional quantile fits over a regression grid $\mathcal{U} = \{u_1, \dots, u_M\}$ with normalized quadrature weights (`Equal`, `Trapezoidal`, or `Trimmed { epsilon }`) gives the exact discrete counterfactual CDF:

$$\hat{F}_{Y\langle j \mid k \rangle}(y) = \sum_{i=1}^{n_k} \sum_{m=1}^M \bar{\omega}_{ki} w_m \, \mathbf{1}\!\left\{ x_{ki}^T \hat{\beta}_j(u_m) \le y \right\}, \qquad \hat{Q}_{Y\langle j \mid k \rangle}(\tau) = \inf\{y : \hat{F}_{Y\langle j \mid k \rangle}(y) \ge \tau\}.$$

Sorting the $n_k M$ support points once in $O(n_k M \log(n_k M))$ time computes $\hat{Q}_{Y\langle j \mid k \rangle}(\tau)$ to IEEE-754 precision with automatic monotone rearrangement. Under `ReferenceGroup0` ordering:

$$\underbrace{\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)}_{\text{Total}} = \underbrace{\Big[\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 1 \rangle}(\tau)\Big]}_{\text{Structure (Unexplained)}} + \underbrace{\Big[\hat{Q}_{Y\langle 0 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)\Big]}_{\text{Composition (Explained)}}.$$

Bootstrap draws produce pointwise SEs (`se_sd` and CFM Algorithm 1 `se_iqr`), simultaneous $(1-\alpha)$ uniform bands via the studentized supremum quantile $\hat{c}_{1-\alpha}$, and Kolmogorov–Smirnov / Cramér–von Mises tests for zero effect, constant effect, and first-order stochastic dominance.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

The compiled CLI binary is at `target/release/qreg`.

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

---

## Foreign Language Wrappers (Python, R & Stata)

Zero-extra-crate wrappers let empirical researchers call the compiled `qreg` binary (`qreg-cli`, with `--vcov` for exact $p \times p$ covariance matrices) directly from Python, R, or Stata. Every wrapper auto-discovers the binary via an explicit argument (`binary` / `bin()`), `QREG_BIN`, `<repo>/target/{release,debug}/qreg`, `$CARGO_TARGET_DIR/{release,debug}/qreg`, or `PATH`.

### Python — [`wrappers/python/qreg_py.py`](wrappers/python/qreg_py.py)

Requires only the Python standard library and `numpy` (Pandas `DataFrame`/`Series` are accepted automatically via duck typing).

```python
import sys
sys.path.insert(0, "wrappers/python")
from qreg_py import qreg, qreg_from_csv

# NumPy / Pandas interface -> QregResult with NumPy arrays (.coefficients, .std_errors, .vcov, .counterfactual)
res = qreg(
    log_wage, X,
    taus=[0.10, 0.25, 0.50, 0.75, 0.90],
    cluster=clusters,
    group=union,
    x_names=["education", "experience", "union"],
)
print(res.summary(tau=0.50))

# Or stream a CSV straight into Rust with zero Python copy
csv_res = qreg_from_csv("benchmarks/data/scale.csv", y_col="log_wage", cluster_col="cluster", group_col="group")
```

Run the built-in doctest and self-contained Mincer example:

```bash
python3 -m doctest -v wrappers/python/qreg_py.py
python3 wrappers/python/qreg_py.py
```

### R — [`wrappers/r/qreg.R`](wrappers/r/qreg.R)

Uses `data.table::fwrite` (falling back to base `utils::write.csv`) and a built-in pure base-R RFC 8259 JSON parser (no `jsonlite` dependency). Returns an S3 `"qreg_rs"` list with `$tidy` (`data.frame`), `$fit_stats`, `$counterfactual$table`, and standard `coef()`, `vcov()`, `print()`, and `summary()` methods.

```r
source("wrappers/r/qreg.R")

fit <- qreg(
  log_wage ~ education + experience + union,
  data = df,
  tau = c(0.10, 0.25, 0.50, 0.75, 0.90),
  cluster = "cluster",
  group = "union"
)
summary(fit, tau = 0.50)
head(fit$tidy)
vcov(fit)[["tau=0.5"]]
```

Run the self-contained example directly: `Rscript wrappers/r/qreg.R`.

### Stata — [`wrappers/stata/qreg.ado`](wrappers/stata/qreg.ado)

Marshals the active sample to a full-precision temporary CSV, calls `qreg` via `shell`, parses JSON in pure built-in Mata (zero Python/`jq`/SSC dependencies), and posts `e(b)`, full $p \times p$ `e(V)`, `e(sample)`, process matrices (`e(B)`, `e(SE)`, `e(taus)`), `e(cfm)`, and scalars into both `e()` and `r()` (preserving `r(table)` and working natively with `test`, `lincom`, and replay `qreg`).

```stata
adopath ++ "/path/to/qreg-rs/wrappers/stata"

* Single quantile with Powell HC SEs
qreg log_wage education experience union, quantile(0.5)
test education = 0.10

* Full quantile process + cluster-robust SEs + CFM (2013) decomposition
qreg log_wage education experience union, ///
    taus(0.10 0.25 0.50 0.75 0.90) vce(cluster cluster) group(union)
ereturn list
return list
matrix list e(B)
matrix list e(cfm)
```

---

## Numerical Parity & Verification

Parity targets: **`1e-6`** on quantile coefficients, **`1e-4`** on check-loss objective, **`1e-6`** on SEs, **`1e-5`** on CFM curves.

### Cross-Engine Parity Summary

| Dataset | Reference Engine | Max Coef Diff | Max Check-Loss Diff | Max Powell HC SE Diff | Max Powell Cluster SE Diff | Max IID SE Diff | Source |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `parity.csv` (`N = 2,000, 19q`) | Python SciPy HiGHS-IPM (`ms5`) | **`2.02e-11`** | **`7.11e-13`** | **`6.15e-13`** | **`7.58e-13`** | **`2.69e-11`** | `results.json` |
| `parity.csv` (`N = 2,000, 19q`) | R 4.6.2 FN-IP (`m5`) | **`6.67e-10`** | **`1.09e-10`** | **`6.39e-11`** | **`1.80e-10`** | `1.22e-02`¹ | `results.json` |
| `parity.csv` (`N = 2,000, 19q`) | StataNow 19.5 SE (`mm4`) | **`2.02e-11`** | **`7.11e-13`** | **`6.15e-13`** | `7.14e-03`² | **`2.69e-11`** | `results.json` |
| `parity.csv` (`N = 2,000, 19q`) | Python `statsmodels` 0.15.0 IRLS (`ms5`) | `4.58e-06`³ | **`1.38e-06`** | **`4.00e-07`** | `4.88e-03`²,³ | `2.16e-02`³ | `results.json` |
| `scale.csv` (`N = 50,000, 5 key q`) | Python SciPy HiGHS-IPM (`ms5`) | **`1.97e-08`** | **`4.23e-10`** | **`9.97e-11`** | **`2.90e-10`** | — | `results.json` |
| `scale.csv` (`N = 50,000, 5 key q`) | R 4.6.2 FN-IP (`m5`) | **`1.97e-08`** | **`4.58e-10`** | **`9.97e-11`** | **`2.93e-10`** | — | `results.json` |
| `scale.csv` (`N = 50,000, 5 key q`) | StataNow 19.5 SE (`mm4`) | **`1.97e-08`** | **`4.23e-10`** | **`9.97e-11`** | `4.56e-05`² | — | `results.json` |
| `scale.csv` (`N = 50,000, 19q`, direct) | Python HiGHS-IPM / StataNow 19.5 | **`1.04e-11`** | **`9.09e-13`** / **`2.27e-12`** | **`1.25e-13`** | **`1.04e-12`** (HiGHS) | **`2.90e-12`** | `parity_summary.json` |
| `real_cdc_places_acs.csv` (`N = 2,149, 19q`) | Python HiGHS-IPM / StataNow 19.5 | **`1.20e-10`** | **`8.19e-12`** | **`1.69e-11`** / **`1.22e-11`** | **`9.75e-11`** (HiGHS) | **`1.41e-11`** | `parity_summary.json` |
| **Cross-host Rust (`ms5` vs `m5`/`mm4`/`m4`)** | `rust_ms5` (`scale.csv`) | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | — | `results.json` |

- ¹ **R IID SE note:** matches to `<= 1.85e-11` on `17` of `19` quantiles; differs at $\tau = 0.05$ (`1.22e-2`) and $\tau = 0.80$ (`3.85e-4`) due to Siddiqui step-function order-statistic jump sensitivity.
- ² **Discontinuous residual score note:** Stata `qreg` (simplex) and `statsmodels` IRLS do not expose dual LP multipliers, so those baselines evaluate discontinuous $\psi_\tau(\hat{u}_i) = \tau - \mathbf{1}\{\hat{u}_i < 0\}$, which flips sign on 1-ULP basic zeros. Both `qreg-rs` and the exact LP oracles (Python HiGHS-IPM and R FN-IP) use exact KKT dual subgradients $a_i(\tau) = d_i(\tau) - (1 - \tau)$ and agree to **`<= 9.75e-11`** across all datasets.
- ³ **`statsmodels` IRLS clamp:** `statsmodels` 0.15.0 clamps `|resid| < 1e-6` internally inside `QuantReg.fit()`, capping coefficient precision around `4.6e-6` (`parity.csv`) to `3.7e-5` (`real_cdc_places_acs.csv`).
- **Direct vs. preprocessed parity (`scale.csv`, `parity_summary.json`):** max coefficient diff `2.60e-10`, max check-loss diff `6.64e-11`.
- **CFM (2013) decomposition parity:** `Total = Structure + Composition` holds with `identity_err = 0.0` on all datasets. On `scale.csv` (`results.json`), max total-effect diff is `8.18e-6` vs HiGHS-IPM, `5.62e-6` vs R 4.6.2, and `2.92e-5` vs StataNow 19.5 SE. On `real_cdc_places_acs.csv` (`parity_summary.json`), max total-effect diff vs HiGHS-IPM is `8.46e-11`.
- **Bootstrap Monte Carlo check (`parity.csv`, $B = 200$, $\tau = 0.50$, `parity_summary.json`):** `paired_xy` max rel diff `17.4%`, `paired_cluster` max rel diff `10.7%` (both well inside `35%` MC tolerance).

### Running Local Verification

CI is 100% local (zero `.github/workflows/` files). Run all four verification gates and the parity comparator:

```bash
# Gates: (1) zero .github/workflows, (2) cargo fmt --check, (3) cargo clippy -D warnings, (4) cargo test --workspace --release
bash scripts/verify.sh

# Re-run full Python / Rust / Stata parity & iso-core timing comparison
python3 benchmarks/compare_parity.py
```

Audit details (including all 10 numerical and benchmark-fairness defects found and fixed in Stage 7) are documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. tiny datasets:** Speedups are largest on full multi-quantile processes, large $N$, CFM decompositions, and multi-hundred-rep bootstraps (`58.47×`–`90.06×` on `scale.csv`, `208.50×`–`252.96×` on `N ≈ 2,000` processes, and `119.33 ms` vs `9,595.40 ms` including 200-rep bootstraps on `parity.csv`). On a single tiny quantile fit ($N < 500$), process startup and CSV parsing dominate.
- **Single-core vs. multi-core scaling:** `fit_quantile_process` parallelizes across the $K$ quantiles, so thread scaling caps at $\min(K, C_{\text{cores}})$ (on `scale.csv`, 18 threads over 19 quantiles delivers `5.58×` over 1 thread because tail quantiles take more IP iterations and 1 thread takes the 19th quantile). By contrast, bootstrap replications ($B \ge 200$) and CFM bootstrap replications saturate all cores cleanly.
- **Exact preprocessing fallback:** On `scale.csv`, Portnoy–Koenker globbing succeeds on `14/19` quantiles (`1.60×` single-core speedup) and automatically falls back to direct full-sample Frisch–Newton on the remaining `5` quantiles when fix-up rounds exceed limits or $|J_M| > 0.65n$, keeping exact global optimality.
- **Non-unique LP optimal faces (dual degeneracy):** When regressors contain sparse binary indicators (e.g., `parity.csv` CFM group 0, `n_0 = 1,322`), interior-point converges to the analytic center of the optimal face while simplex/HiGHS picks a vertex. Check losses agree to `3.48e-13`, while individual dummy coordinates can differ along the flat face (by up to `9.46e-4` on `parity.csv`, shifting discrete CFM quantiles by `2.02e-4`).
- **Small-$G$ dual infeasibility in Hagemann (2017) bootstrap:** For very small cluster counts $G$, a perturbation $\gamma^{(b)}$ can exit the dual polytope $\{X^T d - (1-\tau)X^T\mathbf{1}_n : d \in [0, 1]^n\}$. `qreg-core` detects this via `QregError::InfeasibleProblem`, increments `failed_draws`, and excludes infeasible draws from covariance estimation rather than returning corrupted numbers.
- **Dense normal equations:** Factoring $M = X^T Q X \in \mathbb{R}^{p \times p}$ costs $O(np^2 + p^3)$ per IP iteration. This is ideal for microeconometrics ($N \le 10^6$, $p \le 200$), not ultra-high-dimensional sparse problems ($p \gg 500$).
- **Fleet coverage gap:** The Linux x86_64 host `b1` was unavailable during the `2026-12-29T11:51:53Z` run (`engines.rust_b1: null` in `benchmarks/results.json`). All measured timings above are on Apple Silicon (`ms5`, `m5`, `m4`, `mm4`).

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
│   │   │   ├── rng.rs               # Deterministic PRNG streams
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
│   ├── AUDIT_REPORT.md              # Stage 7 adversarial audit report (10 findings fixed)
│   └── DATA_PROVENANCE.md           # Real empirical dataset & synthetic DGP provenance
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
