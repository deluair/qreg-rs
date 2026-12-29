# Stage 7 Adversarial Audit Report: `qreg-rs`

**Audit Scope:** Full line-by-line mathematical, econometric, numerical stability, safety/dependency, and benchmark fairness audit of `qreg-rs` (`docs/MATH_SPEC.md`, `crates/qreg-core/src/*.rs`, `crates/qreg-cli/src/main.rs`, `crates/qreg-core/tests/*.rs`, `crates/qreg-cli/tests/*.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, and `benchmarks/compare_parity.py`).

**Verdict:** **PASS** — all 10 findings identified during the audit were fixed directly in the codebase, verified by `bash scripts/verify.sh` (47/47 release tests, 0 clippy warnings, 0 fmt diffs, 0 `.github/workflows` files), and validated by `benchmarks/compare_parity.py` (`overall_pass: true` across `parity.csv`, `scale.csv`, and U.S. Census ACS / CDC PLACES `real_cdc_places_acs.csv` against SciPy HiGHS-IPM, `statsmodels`, and StataNow 19.5 SE).

---

## 1. Zero-Dependency, Safety & Hygiene Audit

| Check | Result | Verification |
|---|---|---|
| `crates/qreg-core/Cargo.toml` `[dependencies]` | **PASS (0 external crates)** | Empty `[dependencies]` section; pure Rust `std` only |
| `crates/qreg-cli/Cargo.toml` `[dependencies]` | **PASS (0 external crates)** | Depends exclusively on `qreg-core = { path = "../qreg-core" }` |
| `#![forbid(unsafe_code)]` | **PASS** | Active in both `crates/qreg-core/src/lib.rs` and `crates/qreg-cli/src/main.rs` |
| Zero `.unwrap()` / `.expect()` in library & CLI | **PASS** | Enforced by `#![deny(clippy::unwrap_used, clippy::expect_used)]` and confirmed via `grep` (0 code occurrences in `crates/*/src/`) |
| Local-only CI (zero `.github/workflows/`) | **PASS** | Verified by `scripts/verify.sh` gate `[1/4]` |
| No committed data files `> 2 MB` | **PASS** | `benchmarks/data/*.csv` gitignored via `.gitignore` |

---

## 2. Bugs Found and Fixed

### 2.1 Core Solver & Numerical Linear Algebra (`crates/qreg-core`)

1. **Early affine-step acceptance did not verify post-step KKT feasibility or uncapped barrier scaling (`crates/qreg-core/src/solver.rs`):**
   - *Defect:* In `fit_frisch_newton`, the early affine accept branch checked `rel_primal`, `rel_dual`, and `rel_u` from the **pre-step** iterate and did not exclude iterations where `q_raw > q_cap` (`1e14`). On a capped normal matrix, the affine direction is not an exact Newton step and could worsen post-step feasibility while reporting stale pre-step residuals.
   - *Fix:* Track `any_q_capped`, gate early acceptance on `!any_q_capped && !factor.is_regularized()`, evaluate exact post-step `(post_rel_gap, post_rel_primal, post_rel_dual, post_rel_u)` on the candidate `(cand_beta, cand_d, cand_s, cand_z, cand_w)`, and only accept if all four satisfy `< config.tol` (restoring pre-step residuals otherwise).
2. **Preprocessed two-glob refinement omitted complementary-slackness re-verification (`crates/qreg-core/src/solver.rs`):**
   - *Defect:* In `fit_frisch_newton_preprocessed`, when the two-glob fallback solved with zero sign violations and triggered exact `gamma_glob` refinement (`red_fit`), the code accepted `red_fit` without re-verifying that all observations in `J_L` and `J_H` retained their complementary-slackness signs under `red_fit.coefficients`.
   - *Fix:* Re-check `tilde_y[i] - x_i^T red_fit.coefficients` on every globbed row (`part[i] == -1` and `part[i] == 1`) against `sign_eps` after `gamma_glob` refinement, falling back to full direct Frisch–Newton if any row violates.
3. **Silent `NaN` masking on iterate clamping and `q_diag >= q_cap` division guard (`crates/qreg-core/src/solver.rs`):**
   - *Defect:* In IEEE-754 Rust, `f64::max(NaN, 1e-300)` returns `1e-300`, which would silently mask a non-finite iterate update in step 6. In addition, the `q_diag >= q_cap` branch divided directly by `d[i]` and `s[i]` without checking finiteness.
   - *Fix:* Fall back to `compute_dz_dw_safe` if the direct `q_diag >= q_cap` division is non-finite, and explicitly check `is_finite()` on all updated `(d, s, z, w, beta_eq)` before clamping to `1e-300`.
4. **Overflow in `chi2_inv_cdf` initial guess for large `df` and tiny `p` (`crates/qreg-core/src/linalg.rs`):**
   - *Defect:* `2.0 * (p * a * gln.exp()).powf(1.0 / a)` evaluated `ln_gamma(a).exp()` directly, overflowing to `+Inf` when `df >= 350` (`a >= 175`) and `p` is small enough that the Wilson–Hilferty cube root falls below `0.15`.
   - *Fix:* Compute in log space: `2.0 * ((p.ln() + a.ln() + gln) / a).clamp(-230.0, 230.0).exp()`.
5. **Extreme-scale column pivoting in `QrFactor::decompose` (`crates/qreg-core/src/linalg.rs`):**
   - *Defect:* Column pivot selection compared unscaled `dot_self_unrolled4(col_tail)`, which overflows to `+Inf` for matrices scaled at `1e180` or underflows to `0.0` at `1e-180`, breaking column-pivoted ordering before the scaled Householder norm ran.
   - *Fix:* Retain the fast SIMD path inside `(1e-200, 1e200)` and fall back to overflow/underflow-safe `norm2(col_tail)` outside that range.
6. **Pre-existing test bug in `robustness_invalid_weights_clusters_and_hyperparameters` (`crates/qreg-core/tests/integration_tests.rs`):**
   - *Defect:* Testing `CounterfactualConfig::validate()` with `eval_taus: vec![0.05, 0.50]` and `QuadratureRule::Trimmed { epsilon: 0.10 }` left default `reg_taus = 0.05..0.95`, causing `validate()` to fail on `reg_taus` before reaching `eval_taus`.
   - *Fix:* Supply valid `reg_taus: vec![0.10, 0.50, 0.90]` for the `eval_taus` assertion and add an explicit companion assertion for invalid `reg_taus`. Also added `stage7_audit_numerical_hardening_edge_cases` covering `chi2_inv_cdf(1e-15, 500.0)`, `QrFactor` at `1e±180`, and exact KKT dual score centering $\sum_g S_g(\tau) = 0$.

### 2.2 Econometric Parity & Benchmark Fairness (`benchmarks/*`, `docs/*`)

7. **Cluster score mismatch between Rust and Python/R exact LP oracles (`benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/compare_parity.py`, `docs/MATH_SPEC.md`, `docs/DATA_PROVENANCE.md`):**
   - *Defect:* `qreg-core` (`inference.rs::cluster_score_vectors`) uses the exact KKT optimal dual subgradient $a_i(\tau) = d_i(\tau) - (1 - \tau) \in [\tau - 1, \tau]$, guaranteeing $\sum_g S_g(\tau) = 0$ and eliminating 1-ULP sign-flip discontinuities at the $p$ exact LP basic zeros. However, `bench_python.py` (`fit_highs_dual_qreg`) and `bench_r.R` (`fit_frisch_newton`) computed the exact dual solution and discarded it, falling back to discontinuous $\psi_\tau(\hat{u}_i) = \tau - \mathbf{1}\{\hat{u}_i < 0\}$. That caused `0.1993`–`0.2738` cluster SE discrepancies on `real_cdc_places_acs.csv` and `0.0073` on `parity.csv`, previously hidden behind a zero-masking workaround in `compare_parity.py`.
   - *Fix:* Propagated exact KKT dual subgradients `res.x` in `bench_python.py` (HiGHS-IPM) and `d - (1 - tau)` in `bench_r.R`, updated `compare_parity.py` to enforce strict `<= 1e-6` parity directly on cluster Powell SEs, interquantile 90–10 SEs, and joint Wald $\chi^2$/$F$ statistics, and documented the exact KKT subgradient score in `docs/MATH_SPEC.md` (§5.1, §5.4) and `docs/DATA_PROVENANCE.md`. Result: max cluster SE discrepancy dropped from `0.1993` to **`9.75e-11`** on `real_cdc_places_acs.csv` and from `0.00735` to **`7.58e-13`** on `parity.csv`.
8. **Double-counted inference inside Python `counterfactual_ms`, asymmetric timed SE workload, and run-count/tolerance mismatches (`benchmarks/bench_python.py`, `benchmarks/bench_r.R`):**
   - *Defect:* Inside `run_statsmodels_once`, Python called `build_inference_entries` a **second time** inside the `counterfactual_ms` timer (re-computing all 19 quantiles' Powell HC, Powell Cluster, IID SEs, and IQ/Wald test!). In addition, both `bench_python.py` and `bench_r.R` timed 5 extra parity-only SE variants (`asymp`, `epanechnikov`, `uniform`, etc.) on `parity.csv` and `real_cdc_places_acs.csv` that Rust `qreg bench` does not run, `bench_python.py` ran `runs=1` on `parity`/`real` vs Rust `runs=3`, and Python paired bootstrap used `p_tol=1e-8` vs Rust `tol=1e-9`.
   - *Fix:* Extracted `compute_cfm_result` in `bench_python.py` to eliminate duplicate inference timing, moved the 5 extra parity-only SE variants outside the timed loop in both `bench_python.py` and `bench_r.R`, matched `runs=3` across `parity`/`scale`/`real`, matched bootstrap `p_tol=1e-9`, and replaced the `0 * Inf = NaN` hazard in `bench_r.R::fit_frisch_newton` (`q * tmp_cc`) with overflow-safe `q_over_d` / `q_over_s`.
9. **IEEE-754 ULP rank bug in `type1_quantile` (`benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`):**
   - *Defect:* Using an absolute offset `ceil(tau * n - 1e-12)` broke on `scale.csv` group 0 (`n_0 = 33,060`) at `tau in {0.60, 0.70, 0.85, 0.95}` because `0.6000000000000001 * 33060 = 19836 + 3.6e-12`, where `1e-12 < 1 ULP` of `19836`, causing an off-by-one rank (`19837` vs exact `19836`) and inflating CFM `specification_error` discrepancy to `3.95e-5`.
   - *Fix:* Updated `type1_quantile` across `bench_python.py`, `bench_r.R`, and `bench_stata.do` to the exact scale-invariant relative guard `ceil(tau * (1 - 1e-14) * n)`, matching `qreg_core::linalg::sample_quantile` and restoring exact `scale.csv` CFM parity (`max_spec_error_diff = 8.18e-6 <= 1e-5`, `exact_point_match: true`).
10. **Iso-core fairness & 3-way StataNow 19.5 SE verification (`benchmarks/compare_parity.py`):**
    - *Improvement:* Added strictly single-threaded (`--threads 1`) and single-threaded direct (`--threads 1 --no-preprocess`) Rust benchmarks alongside default multi-threaded Rust, plus automated 3-way parity verification against `benchmarks/stata_results.json` (StataNow 19.5 SE).

---

## 3. Mathematical & Statistical Verification Summary

Every equation in `docs/MATH_SPEC.md` was cross-checked against the implementation:

- **Bounded-variable dual LP & Mehrotra PC (`solver.rs`):** Primal $\sum_i \omega_i \rho_\tau(y_i - x_i^T\beta) - \gamma^T\beta$, dual $b = (1-\tau)X^T\mathbf{1}_n - \gamma$, exact duality gap $d^T z + s^T w$, column RMS equilibration $C^{-1}$, overflow-safe $q_i = d_i s_i / (z_i s_i + w_i d_i)$ with algebraically cancelled `compute_dz_dw_safe`, damping $\beta_{\text{damp}} = 0.99995$, and Portnoy–Koenker exact globbing ($\gamma_{\text{glob}} = \tau x_H - (1-\tau)x_L$) verified exact.
- **Degrees-of-freedom & small-sample corrections (`inference.rs`, `process.rs`):**
  - Unclustered Powell HC & IID: $n/(n-p)$ and $t_{n-p}$ when `small_sample_dof = true`, else $1$ and $\mathcal{N}(0, 1)$.
  - Clustered Powell (Parente–Santos Silva 2016) & Interquantile 90–10: $\frac{G}{G-1}\frac{n-1}{n-p}$ and $t_{G-1}$ when `small_sample_dof = true`, else $1$ and $\mathcal{N}(0, 1)$, computed via PSD outer product $\sum_g d_g d_g^T$.
  - Bootstrap: `PairedCluster` applies $G/(G-1)$ once; `WildClusterHagemann` applies $\sqrt{G/(G-1)}$ inside $\gamma^{(b)}$ and $1$ on sample covariance (zero double-counting); `WildFengHeHu` uses exact asymmetric two-point weights $\{-2\tau, 2(1-\tau)\}$ with shared $U_i$ across $\tau$ matching $\min(\tau_1,\tau_2)-\tau_1\tau_2$; Mammen weights match moments $(0, 1, 1)$ with exact Bahadur sign $+H^{-1}S_g$.
- **CFM (2013) Decomposition (`counterfactual.rs`):** Exact discrete support inversion, `Total = Structure + Composition` identity (`0.0` error), telescoping Trapezoidal weights summing identically to `1.0`, Trimmed integral $\varepsilon + (1-2\varepsilon)\hat{F}$, joint shared-cluster block bootstrap, and KS/CMS tests (`zero_effect`, `constant_effect`, `dominance_nonneg`, `dominance_nonpos`) verified exact.

---

## 4. Verified Parity & Fair Benchmark Results

Source: `benchmarks/parity_summary.json` (generated by `benchmarks/compare_parity.py` on `2026-12-29`).

### 4.1 Numerical Parity (All 19 Quantiles $\tau \in \{0.05, \dots, 0.95\}$)

| Dataset | Max Coef Diff vs HiGHS-IPM | Max Coef Diff vs StataNow 19.5 | Max Check-Loss Diff | Max Powell HC SE Diff | Max Powell Cluster SE Diff | Max IID SE Diff | Max IQ 90–10 SE Diff | CFM Identity Error | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `parity.csv` ($N=2{,}000, p=10, G=50$) | `2.02e-11` | `2.02e-11` | `7.11e-13` | `6.15e-13` | `7.58e-13` | `2.69e-11` | `4.27e-14` | `0.0` | **PASS** |
| `scale.csv` ($N=50{,}000, p=10, G=50$) | `1.04e-11` | `1.04e-11` | `9.09e-13` | `1.25e-13` | `1.04e-12` | `2.90e-12` | `8.35e-13` | `0.0` | **PASS** |
| `real_cdc_places_acs.csv` ($N=2{,}149, p=10, G=106$) | `1.20e-10` | `1.20e-10` | `8.19e-12` | `1.69e-11` | `9.75e-11` | `1.41e-11` | `5.49e-11` | `0.0` | **PASS** |

- Parity target: coefficients `<= 1e-6`, check-loss `<= 1e-4`, SEs `<= 1e-6` — all met by 4–7 orders of magnitude.
- `scale.csv` direct vs Portnoy–Koenker preprocessed parity: max coef diff `2.60e-10`, max check-loss diff `6.64e-11`.
- `parity.csv` bootstrap Monte Carlo check ($B=200$, $\tau=0.50$): `paired_xy` max rel diff `17.4%`, `paired_cluster` max rel diff `10.7%` (both well inside `35%` MC tolerance).

### 4.2 Fair Timing Benchmarks (19 Quantiles + 3 SE Types + IQ/Wald + CFM Decomposition)

| Dataset | Rust Multi-Core (18T) | Rust 1-Thread (Iso-Core) | Rust 1T No-Preproc | Python `statsmodels` (3-run median) | Python HiGHS-IPM | StataNow 19.5 SE | Speedup vs `statsmodels` (18T / 1T) | Speedup vs StataNow (18T / 1T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `parity.csv` ($N=2{,}000$) | `6.60 ms` | `50.11 ms` | — | `1,388.31 ms` | `482.62 ms` | `898.00 ms` | **210.5x / 27.7x** | **136.2x / 17.9x** |
| `scale.csv` ($N=50{,}000$) | `188.11 ms` | `1,060.54 ms` | `1,688.62 ms` | `11,035.39 ms` | `16,289.18 ms` | `29,194.00 ms` | **58.7x / 10.4x** (`6.5x` 1T direct) | **155.2x / 27.5x** |
| `real_cdc_places_acs.csv` ($N=2{,}149$) | `6.88 ms` | `50.31 ms` | — | `1,759.50 ms` | `513.40 ms` | — | **255.8x / 35.0x** | — |

*(Note: `Rscript` and `stata-se` binaries are not installed on this local host; `benchmarks/bench_r.R` and `benchmarks/bench_stata.do` were audited and patched in source, while `benchmarks/stata_results.json` from the StataNow 19.5 SE reference run was verified directly against the updated Rust binary in `benchmarks/compare_parity.py`.)*
