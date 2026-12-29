//! Chernozhukov, Fernández-Val & Melly (2013, *Econometrica*) counterfactual distribution
//! and quantile decomposition with exact counterfactual quantile inversion, simultaneous
//! uniform confidence bands, and Kolmogorov–Smirnov / Cramér–von Mises functional tests.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{QregError, QregResult};
use crate::inference::{compact_weighted_subset_into, index_clusters, IQR_TO_SD};
use crate::linalg::{
    dot_unrolled4, kahan_sum, normal_inv_cdf, sample_quantile, sample_quantiles_batch,
    sample_quantiles_batch_in_place, weighted_quantile, welford_mean_var, Matrix,
};
use crate::process::{
    canonical_tau_grid, fit_quantile_process, fit_two_quantile_processes_shared,
    resolve_thread_count, validate_tau_grid, ProcessConfig,
};
use crate::rng::Rng;
use crate::solver::SolverConfig;

/// Ordering of the counterfactual intermediate distribution in the Oaxaca–Blinder / CFM identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecompositionOrder {
    /// Uses `F_{Y<0|1>}` (group 0 conditional wage structure applied to group 1 covariates):
    /// `Total = [Q<1|1> - Q<0|1>] (Structure) + [Q<0|1> - Q<0|0>] (Composition)`.
    ReferenceGroup0,
    /// Uses `F_{Y<1|0>}` (group 1 conditional wage structure applied to group 0 covariates):
    /// `Total = [Q<1|0> - Q<0|0>] (Structure) + [Q<1|1> - Q<1|0>] (Composition)`.
    ReferenceGroup1,
}

/// Quadrature weighting scheme for integrating conditional quantile curves over `u in (0, 1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QuadratureRule {
    /// Equal weights `w_m = 1 / M` (Melly 2005 / R `Counterfactual` convention on `m/(M+1)`).
    Equal,
    /// Trapezoidal quadrature weights summing to `1` over arbitrary non-uniform grids.
    Trapezoidal,
    /// CFM (2013, §3.1) trimmed integral `eps + (1 - 2*eps) * sum_m w_m 1{x^T beta(u_m) <= y}`.
    Trimmed {
        /// Tail trimming parameter `epsilon in (0, 0.5)`.
        epsilon: f64,
    },
}

/// Configuration for Chernozhukov, Fernández-Val & Melly (2013) counterfactual decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct CounterfactualConfig {
    /// Target evaluation quantiles `T_eval` at which counterfactual effects are reported
    /// (default: `0.05, 0.10, ..., 0.95`).
    pub eval_taus: Vec<f64>,
    /// Quantile regression grid `U` integrated to estimate conditional CDFs `F_{Y_j | X_j}`
    /// (default: 19-point grid `0.05..0.95`; denser grids such as 99 points can be supplied).
    pub reg_taus: Vec<f64>,
    /// Reference ordering for the counterfactual distribution (default: [`DecompositionOrder::ReferenceGroup0`]).
    pub order: DecompositionOrder,
    /// Quadrature weighting rule for integrating over `reg_taus` (default: [`QuadratureRule::Equal`]).
    pub quadrature: QuadratureRule,
    /// Underlying Frisch–Newton interior-point solver configuration.
    pub solver: SolverConfig,
    /// Optional worker thread count for `std::thread::scope` (`None` uses available parallelism).
    pub n_threads: Option<usize>,
    /// Number of bootstrap replications `B` for pointwise SEs, uniform bands, and functional tests
    /// (`0` computes point decomposition only; default: `100`).
    pub bootstrap_reps: usize,
    /// Deterministic PRNG seed for bootstrap replications (default: `2026`).
    pub bootstrap_seed: u64,
    /// Nominal significance level `alpha` for confidence intervals and uniform bands (default: `0.05`).
    pub alpha: f64,
    /// Use CFM (2013) Algorithm 1 robust IQR bootstrap scale (`IQR* / 1.3489795`) for bands and
    /// studentized functional tests (default: `true`).
    pub use_iqr_scale: bool,
}

impl Default for CounterfactualConfig {
    fn default() -> Self {
        Self {
            eval_taus: canonical_tau_grid(),
            reg_taus: canonical_tau_grid(),
            order: DecompositionOrder::ReferenceGroup0,
            quadrature: QuadratureRule::Equal,
            solver: SolverConfig::default(),
            n_threads: None,
            bootstrap_reps: 100,
            bootstrap_seed: 2026,
            alpha: 0.05,
            use_iqr_scale: true,
        }
    }
}

impl CounterfactualConfig {
    /// Validates grids, quadrature rule, solver configuration, and inference parameters.
    pub fn validate(&self) -> QregResult<()> {
        validate_tau_grid(&self.eval_taus)?;
        validate_tau_grid(&self.reg_taus)?;
        self.solver.validate()?;
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(QregError::InvalidParameter {
                name: "alpha",
                reason: format!("alpha must be finite and in (0, 1), got {}", self.alpha),
            });
        }
        if self.bootstrap_reps == 1 {
            return Err(QregError::InvalidParameter {
                name: "bootstrap_reps",
                reason: "bootstrap_reps must be 0 (no bootstrap) or >= 2".to_string(),
            });
        }
        if let QuadratureRule::Trimmed { epsilon } = self.quadrature {
            if !epsilon.is_finite() || epsilon <= 0.0 || epsilon >= 0.5 {
                return Err(QregError::InvalidParameter {
                    name: "epsilon",
                    reason: format!("trimming epsilon must be in (0, 0.5), got {epsilon}"),
                });
            }
            for &tau in &self.reg_taus {
                if tau < epsilon - 1e-12 || tau > 1.0 - epsilon + 1e-12 {
                    return Err(QregError::InvalidParameter {
                        name: "reg_taus",
                        reason: format!(
                            "reg tau={tau} must lie within [epsilon, 1 - epsilon] = [{epsilon}, {}]",
                            1.0 - epsilon
                        ),
                    });
                }
            }
            for &tau in &self.eval_taus {
                if tau <= epsilon || tau >= 1.0 - epsilon {
                    return Err(QregError::InvalidParameter {
                        name: "eval_taus",
                        reason: format!(
                            "eval tau={tau} must lie strictly inside (epsilon, 1 - epsilon) = ({epsilon}, {})",
                            1.0 - epsilon
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Estimated marginal or counterfactual quantile curve evaluated at `taus`.
#[derive(Debug, Clone, PartialEq)]
pub struct DistributionEstimate {
    /// Evaluation quantiles `tau_1 < ... < tau_K`.
    pub taus: Vec<f64>,
    /// Modeled quantile values `Q_hat(tau_k)` obtained via exact counterfactual CDF inversion.
    pub quantiles: Vec<f64>,
    /// Raw empirical sample quantiles (populated for observed groups `0` and `1`).
    pub empirical_quantiles: Option<Vec<f64>>,
}

/// Estimated quantile decomposition effect curve with pointwise and simultaneous inference.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectSeries {
    /// Point estimates `Delta_hat(tau_k)` of length `K`.
    pub point: Vec<f64>,
    /// Bootstrap standard deviation `se_sd(tau_k)` (empty if `bootstrap_reps == 0`).
    pub se_sd: Vec<f64>,
    /// CFM (2013) Algorithm 1 robust bootstrap scale `IQR*(tau_k) / 1.3489795`.
    pub se_iqr: Vec<f64>,
    /// Pointwise `(1 - alpha)` lower confidence limits.
    pub pointwise_lower: Vec<f64>,
    /// Pointwise `(1 - alpha)` upper confidence limits.
    pub pointwise_upper: Vec<f64>,
    /// Simultaneous `(1 - alpha)` uniform lower confidence band over `T_eval`.
    pub uniform_lower: Vec<f64>,
    /// Simultaneous `(1 - alpha)` uniform upper confidence band over `T_eval`.
    pub uniform_upper: Vec<f64>,
    /// Simultaneous bootstrap supremum critical value `c_{1 - alpha}` (`0.0` if no bootstrap).
    pub uniform_crit: f64,
}

/// Functional hypothesis test result (Kolmogorov–Smirnov and Cramér–von Mises statistics).
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionalTestResult {
    /// Component tested (e.g., `"total"`, `"structure"`, `"composition"`).
    pub component: String,
    /// Null hypothesis label (e.g., `"zero_effect"`, `"constant_effect"`, `"dominance_nonneg"`).
    pub hypothesis: String,
    /// Kolmogorov–Smirnov supremum test statistic.
    pub ks_stat: f64,
    /// Bootstrap `p`-value for the KS statistic.
    pub ks_pvalue: f64,
    /// Cramér–von Mises integrated squared test statistic.
    pub cms_stat: f64,
    /// Bootstrap `p`-value for the CMS statistic.
    pub cms_pvalue: f64,
}

/// Complete output of a Chernozhukov, Fernández-Val & Melly (2013) counterfactual decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct CounterfactualResult {
    /// Evaluation quantiles `T_eval`.
    pub eval_taus: Vec<f64>,
    /// Conditional quantile regression grid `U`.
    pub reg_taus: Vec<f64>,
    /// Sample size of group `0`.
    pub n_group0: usize,
    /// Sample size of group `1`.
    pub n_group1: usize,
    /// Modeled observed distribution `F_{Y<0|0>}` of group `0`.
    pub dist_00: DistributionEstimate,
    /// Modeled observed distribution `F_{Y<1|1>}` of group `1`.
    pub dist_11: DistributionEstimate,
    /// Counterfactual distribution (`F_{Y<0|1>}` or `F_{Y<1|0>}` per `config.order`).
    pub dist_counterfactual: DistributionEstimate,
    /// Modeled total difference `Q<1|1>(tau) - Q<0|0>(tau)`.
    pub total_effect: EffectSeries,
    /// Wage-structure / coefficients (unexplained) component.
    pub structure_effect: EffectSeries,
    /// Characteristics / composition (explained) component.
    pub composition_effect: EffectSeries,
    /// Specification residual `(Q_emp_1 - Q_emp_0) - (Q<1|1> - Q<0|0>)`.
    pub specification_error: Vec<f64>,
    /// Functional Kolmogorov–Smirnov and Cramér–von Mises hypothesis test suite.
    pub tests: Vec<FunctionalTestResult>,
    /// Number of valid bootstrap replications completed.
    pub bootstrap_reps_completed: usize,
}

fn quadrature_weights(reg_taus: &[f64], rule: QuadratureRule) -> QregResult<(Vec<f64>, f64, f64)> {
    validate_tau_grid(reg_taus)?;
    let m = reg_taus.len();
    match rule {
        QuadratureRule::Equal => Ok((vec![1.0 / (m as f64); m], 0.0, 1.0)),
        QuadratureRule::Trapezoidal => {
            if m == 1 {
                return Ok((vec![1.0], 0.0, 1.0));
            }
            let mut w = Vec::with_capacity(m);
            w.push(0.5 * (reg_taus[0] + reg_taus[1]));
            for idx in 1..(m - 1) {
                w.push(0.5 * (reg_taus[idx + 1] - reg_taus[idx - 1]));
            }
            w.push(1.0 - 0.5 * (reg_taus[m - 2] + reg_taus[m - 1]));
            Ok((w, 0.0, 1.0))
        }
        QuadratureRule::Trimmed { epsilon } => {
            if !epsilon.is_finite() || epsilon <= 0.0 || epsilon >= 0.5 {
                return Err(QregError::InvalidParameter {
                    name: "epsilon",
                    reason: format!("trimming epsilon must be in (0, 0.5), got {epsilon}"),
                });
            }
            for &tau in reg_taus {
                if tau < epsilon - 1e-12 || tau > 1.0 - epsilon + 1e-12 {
                    return Err(QregError::InvalidParameter {
                        name: "reg_taus",
                        reason: format!(
                            "reg tau={tau} must lie within [epsilon, 1 - epsilon] = [{epsilon}, {}]",
                            1.0 - epsilon
                        ),
                    });
                }
            }
            Ok((vec![1.0 / (m as f64); m], epsilon, 1.0 - 2.0 * epsilon))
        }
    }
}

fn build_sorted_support_into(
    beta_j: &Matrix,
    x_k: &Matrix,
    weights_k: Option<&[f64]>,
    reg_taus: &[f64],
    quadrature: QuadratureRule,
    pairs: &mut Vec<(f64, f64)>,
) -> QregResult<(f64, f64)> {
    let m = reg_taus.len();
    let n_k = x_k.nrows();
    let p = x_k.ncols();
    if beta_j.nrows() != m {
        return Err(QregError::DimensionMismatch {
            context: "counterfactual (beta_j rows vs reg_taus)",
            expected: m,
            got: beta_j.nrows(),
        });
    }
    if beta_j.ncols() != p {
        return Err(QregError::DimensionMismatch {
            context: "counterfactual (beta_j cols vs x_k cols)",
            expected: p,
            got: beta_j.ncols(),
        });
    }
    if n_k == 0 || p == 0 {
        return Err(QregError::InsufficientObservations { n: n_k, p });
    }
    let (quad_w, offset, scale) = quadrature_weights(reg_taus, quadrature)?;

    let x_data = x_k.as_slice();
    let b_data = beta_j.as_slice();
    pairs.clear();
    let needed = n_k * m;
    if pairs.capacity() < needed {
        pairs.reserve(needed - pairs.capacity());
    }

    if let Some(w) = weights_k {
        if w.len() != n_k {
            return Err(QregError::DimensionMismatch {
                context: "counterfactual (weights_k vs x_k rows)",
                expected: n_k,
                got: w.len(),
            });
        }
        for (idx, &val) in w.iter().enumerate() {
            if !val.is_finite() || val <= 0.0 {
                return Err(QregError::InvalidWeight {
                    index: idx,
                    value: val,
                });
            }
        }
        let inv_total = 1.0 / kahan_sum(w);
        for (i, &w_raw) in w.iter().enumerate() {
            let x_row = &x_data[i * p..(i + 1) * p];
            let wi = w_raw * inv_total;
            for (r, &qw) in quad_w.iter().enumerate() {
                let b_row = &b_data[r * p..(r + 1) * p];
                pairs.push((dot_unrolled4(x_row, b_row), wi * qw));
            }
        }
    } else {
        let inv_nk = 1.0 / (n_k as f64);
        for i in 0..n_k {
            let x_row = &x_data[i * p..(i + 1) * p];
            for (r, &qw) in quad_w.iter().enumerate() {
                let b_row = &b_data[r * p..(r + 1) * p];
                pairs.push((dot_unrolled4(x_row, b_row), inv_nk * qw));
            }
        }
    }

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    Ok((offset, scale))
}

/// Evaluates the counterfactual CDF `F_hat_{Y<j|k>}(y)` at arbitrary outcome thresholds `y_grid`
/// given conditional QR coefficient matrix `beta_j` (`M x p`) and group `k` covariates `x_k`.
pub fn counterfactual_cdf(
    beta_j: &Matrix,
    x_k: &Matrix,
    weights_k: Option<&[f64]>,
    reg_taus: &[f64],
    quadrature: QuadratureRule,
    y_grid: &[f64],
) -> QregResult<Vec<f64>> {
    for (idx, &yv) in y_grid.iter().enumerate() {
        if !yv.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "counterfactual_cdf (y_grid)",
                index: idx,
            });
        }
    }
    let mut pairs = Vec::new();
    let (offset, scale) =
        build_sorted_support_into(beta_j, x_k, weights_k, reg_taus, quadrature, &mut pairs)?;

    // Build prefix sums of sorted weights with Kahan summation
    let mut prefix = Vec::with_capacity(pairs.len());
    let mut cum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &(_, w) in &pairs {
        let y = w - comp;
        let t = cum + y;
        comp = (t - cum) - y;
        cum = t;
        prefix.push(cum);
    }

    let mut out = Vec::with_capacity(y_grid.len());
    for &y in y_grid {
        let pos = pairs.partition_point(|&(val, _)| val <= y);
        let mass = if pos == 0 { 0.0 } else { prefix[pos - 1] };
        out.push((offset + scale * mass).clamp(0.0, 1.0));
    }
    Ok(out)
}

/// Fast cache-tiled 4x4 computation of all `n_k * m` predicted values `{x_{ki}^T beta_j(u_m)}`
/// into a flat `Vec<f64>` (used when observation weights and quadrature weights are uniform).
fn fill_predictions_flat_into(beta_j: &Matrix, x_k: &Matrix, vals: &mut Vec<f64>) {
    let m = beta_j.nrows();
    let n_k = x_k.nrows();
    let p = x_k.ncols();
    let needed = n_k * m;
    vals.clear();
    if vals.capacity() < needed {
        vals.reserve(needed - vals.capacity());
    }
    vals.resize(needed, 0.0);

    let x_data = x_k.as_slice();
    let b_data = beta_j.as_slice();
    let p4 = (p / 4) * 4;

    let mut i = 0_usize;
    while i + 4 <= n_k {
        let base = i * p;
        let x0 = &x_data[base..base + p];
        let x1 = &x_data[base + p..base + 2 * p];
        let x2 = &x_data[base + 2 * p..base + 3 * p];
        let x3 = &x_data[base + 3 * p..base + 4 * p];
        let out0 = i * m;
        let out1 = out0 + m;
        let out2 = out1 + m;
        let out3 = out2 + m;

        let mut r = 0_usize;
        while r < m {
            let br = &b_data[r * p..(r + 1) * p];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let mut j = 0_usize;
            while j < p4 {
                let (b0, b1, b2, b3) = (br[j], br[j + 1], br[j + 2], br[j + 3]);
                s0 += (x0[j] * b0 + x0[j + 1] * b1) + (x0[j + 2] * b2 + x0[j + 3] * b3);
                s1 += (x1[j] * b0 + x1[j + 1] * b1) + (x1[j + 2] * b2 + x1[j + 3] * b3);
                s2 += (x2[j] * b0 + x2[j + 1] * b1) + (x2[j + 2] * b2 + x2[j + 3] * b3);
                s3 += (x3[j] * b0 + x3[j + 1] * b1) + (x3[j + 2] * b2 + x3[j + 3] * b3);
                j += 4;
            }
            while j < p {
                let bj = br[j];
                s0 += x0[j] * bj;
                s1 += x1[j] * bj;
                s2 += x2[j] * bj;
                s3 += x3[j] * bj;
                j += 1;
            }
            vals[out0 + r] = s0;
            vals[out1 + r] = s1;
            vals[out2 + r] = s2;
            vals[out3 + r] = s3;
            r += 1;
        }
        i += 4;
    }
    while i < n_k {
        let x_row = &x_data[i * p..(i + 1) * p];
        let out_off = i * m;
        for r in 0..m {
            let b_row = &b_data[r * p..(r + 1) * p];
            vals[out_off + r] = dot_unrolled4(x_row, b_row);
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn counterfactual_quantiles_into(
    beta_j: &Matrix,
    x_k: &Matrix,
    weights_k: Option<&[f64]>,
    reg_taus: &[f64],
    eval_taus: &[f64],
    quadrature: QuadratureRule,
    pairs: &mut Vec<(f64, f64)>,
    vals: &mut Vec<f64>,
) -> QregResult<Vec<f64>> {
    // Exact unweighted uniform-weight fast path (Equal or Trimmed): halves memory traffic
    // from 16 bytes/entry to 8 bytes/entry and replaces full sort with cascading quickselect.
    let is_uniform_quad = matches!(
        quadrature,
        QuadratureRule::Equal | QuadratureRule::Trimmed { .. }
    );
    if weights_k.is_none() && is_uniform_quad {
        let m = reg_taus.len();
        let n_k = x_k.nrows();
        let p = x_k.ncols();
        if beta_j.nrows() != m {
            return Err(QregError::DimensionMismatch {
                context: "counterfactual (beta_j rows vs reg_taus)",
                expected: m,
                got: beta_j.nrows(),
            });
        }
        if beta_j.ncols() != p {
            return Err(QregError::DimensionMismatch {
                context: "counterfactual (beta_j cols vs x_k cols)",
                expected: p,
                got: beta_j.ncols(),
            });
        }
        if n_k == 0 || p == 0 {
            return Err(QregError::InsufficientObservations { n: n_k, p });
        }
        let (_, offset, scale) = quadrature_weights(reg_taus, quadrature)?;
        fill_predictions_flat_into(beta_j, x_k, vals);

        if matches!(quadrature, QuadratureRule::Equal) {
            return Ok(sample_quantiles_batch_in_place(vals, eval_taus));
        }
        // Trimmed uniform weights
        let total = vals.len();
        let mut mapped_taus = Vec::with_capacity(eval_taus.len());
        for &tau in eval_taus {
            mapped_taus.push(((tau - offset) / scale).clamp(1e-15, 1.0 - 1e-15));
        }
        let _ = total;
        return Ok(sample_quantiles_batch_in_place(vals, &mapped_taus));
    }

    let (offset, scale) =
        build_sorted_support_into(beta_j, x_k, weights_k, reg_taus, quadrature, pairs)?;

    let mut out = Vec::with_capacity(eval_taus.len());
    let mut cum = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut idx = 0_usize;
    let total_pairs = pairs.len();

    for &tau in eval_taus {
        let target = ((tau - offset) / scale) * (1.0 - 1e-14);
        while idx < total_pairs && cum < target {
            let w = pairs[idx].1;
            let y = w - comp;
            let t = cum + y;
            comp = (t - cum) - y;
            cum = t;
            idx += 1;
        }
        let chosen = if idx == 0 {
            pairs[0].0
        } else {
            pairs[idx - 1].0
        };
        out.push(chosen);
    }
    Ok(out)
}

/// Computes exact counterfactual quantiles `Q_hat_{Y<j|k>}(tau)` for all `tau in eval_taus`
/// by exact weighted inversion of the discrete distribution `{x_{ki}^T beta_j(u_m)}`.
pub fn counterfactual_quantiles(
    beta_j: &Matrix,
    x_k: &Matrix,
    weights_k: Option<&[f64]>,
    reg_taus: &[f64],
    eval_taus: &[f64],
    quadrature: QuadratureRule,
) -> QregResult<Vec<f64>> {
    validate_tau_grid(eval_taus)?;
    if let QuadratureRule::Trimmed { epsilon } = quadrature {
        for &tau in eval_taus {
            if tau <= epsilon || tau >= 1.0 - epsilon {
                return Err(QregError::InvalidParameter {
                    name: "eval_taus",
                    reason: format!(
                        "eval tau={tau} must lie strictly inside ({epsilon}, {})",
                        1.0 - epsilon
                    ),
                });
            }
        }
    }
    let mut pairs = Vec::new();
    let mut vals = Vec::new();
    counterfactual_quantiles_into(
        beta_j, x_k, weights_k, reg_taus, eval_taus, quadrature, &mut pairs, &mut vals,
    )
}

fn empirical_quantiles(
    y: &[f64],
    weights: Option<&[f64]>,
    eval_taus: &[f64],
) -> QregResult<Vec<f64>> {
    if weights.is_none() {
        return sample_quantiles_batch(y, eval_taus);
    }
    let w = weights.unwrap_or(&[]);
    let mut out = Vec::with_capacity(eval_taus.len());
    for &tau in eval_taus {
        out.push(weighted_quantile(y, w, tau)?);
    }
    Ok(out)
}

fn validate_group_inputs(
    context: &'static str,
    y: &[f64],
    x: &Matrix,
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
) -> QregResult<Option<(usize, Vec<Vec<usize>>)>> {
    let n = y.len();
    let p = x.ncols();
    if p == 0 || n <= p {
        return Err(QregError::InsufficientObservations { n, p });
    }
    if x.nrows() != n {
        return Err(QregError::DimensionMismatch {
            context,
            expected: n,
            got: x.nrows(),
        });
    }
    for (idx, &v) in y.iter().enumerate() {
        if !v.is_finite() {
            return Err(QregError::NonFiniteInput {
                context,
                index: idx,
            });
        }
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(QregError::DimensionMismatch {
                context,
                expected: n,
                got: w.len(),
            });
        }
        for (idx, &val) in w.iter().enumerate() {
            if !val.is_finite() || val <= 0.0 {
                return Err(QregError::InvalidWeight {
                    index: idx,
                    value: val,
                });
            }
        }
    }
    if let Some(cl) = clusters {
        if cl.len() != n {
            return Err(QregError::DimensionMismatch {
                context,
                expected: n,
                got: cl.len(),
            });
        }
        Ok(Some(index_clusters(cl)?))
    } else {
        Ok(None)
    }
}

struct SharedClusters {
    g_union: usize,
    members0: Vec<Vec<usize>>,
    members1: Vec<Vec<usize>>,
}

/// Detects whether group 0 and group 1 share overlapping cluster IDs (e.g. states in a
/// cross-section) and builds a unified cluster partition for joint block cluster bootstrap.
fn build_shared_clusters(
    clusters0: Option<&[usize]>,
    clusters1: Option<&[usize]>,
) -> Option<SharedClusters> {
    let (c0, c1) = (clusters0?, clusters1?);
    let mut id_to_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut members0: Vec<Vec<usize>> = Vec::new();
    let mut members1: Vec<Vec<usize>> = Vec::new();

    for (obs, &cid) in c0.iter().enumerate() {
        if let Some(&g) = id_to_idx.get(&cid) {
            members0[g].push(obs);
        } else {
            let g = members0.len();
            id_to_idx.insert(cid, g);
            members0.push(vec![obs]);
            members1.push(Vec::new());
        }
    }
    let mut overlap = false;
    for (obs, &cid) in c1.iter().enumerate() {
        if let Some(&g) = id_to_idx.get(&cid) {
            if !members0[g].is_empty() {
                overlap = true;
            }
            members1[g].push(obs);
        } else {
            let g = members0.len();
            id_to_idx.insert(cid, g);
            members0.push(Vec::new());
            members1.push(vec![obs]);
        }
    }
    let g_union = members0.len();
    if overlap && g_union >= 2 {
        Some(SharedClusters {
            g_union,
            members0,
            members1,
        })
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn resample_shared_clusters_into(
    rng: &mut Rng,
    y0: &[f64],
    x0: &Matrix,
    w0: Option<&[f64]>,
    y1: &[f64],
    x1: &Matrix,
    w1: Option<&[f64]>,
    shared: &SharedClusters,
    mult_buf: &mut [usize],
    obs_mult0: &mut [usize],
    obs_mult1: &mut [usize],
    y0s: &mut Vec<f64>,
    x0s: &mut Vec<f64>,
    w0s: &mut Vec<f64>,
    y1s: &mut Vec<f64>,
    x1s: &mut Vec<f64>,
    w1s: &mut Vec<f64>,
) -> Option<(usize, usize)> {
    let p = x0.ncols();
    rng.sample_multinomial_counts_into(shared.g_union, mult_buf)
        .ok()?;
    obs_mult0.fill(0);
    obs_mult1.fill(0);
    for (g_idx, &cnt) in mult_buf[..shared.g_union].iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        for &obs in &shared.members0[g_idx] {
            obs_mult0[obs] = cnt;
        }
        for &obs in &shared.members1[g_idx] {
            obs_mult1[obs] = cnt;
        }
    }
    let n0_sub = compact_weighted_subset_into(y0, x0, w0, obs_mult0, y0s, x0s, w0s);
    let n1_sub = compact_weighted_subset_into(y1, x1, w1, obs_mult1, y1s, x1s, w1s);
    if n0_sub <= p || n1_sub <= p {
        None
    } else {
        Some((n0_sub, n1_sub))
    }
}

#[allow(clippy::too_many_arguments)]
fn resample_group_into(
    rng: &mut Rng,
    y: &[f64],
    x: &Matrix,
    weights: Option<&[f64]>,
    cluster_info: Option<&(usize, Vec<Vec<usize>>)>,
    mult_buf: &mut [usize],
    obs_mult_buf: &mut [usize],
    y_sub: &mut Vec<f64>,
    x_sub: &mut Vec<f64>,
    w_sub: &mut Vec<f64>,
) -> Option<usize> {
    let p = x.ncols();
    let n_sub = match cluster_info {
        Some((g_count, members)) => {
            rng.sample_multinomial_counts_into(*g_count, mult_buf)
                .ok()?;
            obs_mult_buf.fill(0);
            for (g_idx, &cnt) in mult_buf[..*g_count].iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                for &obs in &members[g_idx] {
                    obs_mult_buf[obs] = cnt;
                }
            }
            compact_weighted_subset_into(y, x, weights, obs_mult_buf, y_sub, x_sub, w_sub)
        }
        None => {
            let n = y.len();
            rng.sample_multinomial_counts_into(n, mult_buf).ok()?;
            compact_weighted_subset_into(y, x, weights, &mult_buf[..n], y_sub, x_sub, w_sub)
        }
    };
    if n_sub <= p {
        None
    } else {
        Some(n_sub)
    }
}

fn decompose_effects(
    q00: &[f64],
    q11: &[f64],
    qcf: &[f64],
    order: DecompositionOrder,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let k = q00.len();
    let mut total = Vec::with_capacity(k);
    let mut structure = Vec::with_capacity(k);
    let mut composition = Vec::with_capacity(k);
    for i in 0..k {
        total.push(q11[i] - q00[i]);
        match order {
            DecompositionOrder::ReferenceGroup0 => {
                structure.push(q11[i] - qcf[i]);
                composition.push(qcf[i] - q00[i]);
            }
            DecompositionOrder::ReferenceGroup1 => {
                structure.push(qcf[i] - q00[i]);
                composition.push(q11[i] - qcf[i]);
            }
        }
    }
    (total, structure, composition)
}

fn build_point_only_effect(point: Vec<f64>) -> EffectSeries {
    EffectSeries {
        point,
        se_sd: Vec::new(),
        se_iqr: Vec::new(),
        pointwise_lower: Vec::new(),
        pointwise_upper: Vec::new(),
        uniform_lower: Vec::new(),
        uniform_upper: Vec::new(),
        uniform_crit: 0.0,
    }
}

fn build_bootstrap_effect_and_tests(
    component_name: &str,
    point: Vec<f64>,
    boot_draws_flat: &[f64],
    b_ok: usize,
    alpha: f64,
    use_iqr_scale: bool,
) -> QregResult<(EffectSeries, Vec<FunctionalTestResult>)> {
    let k_len = point.len();
    let z_crit = normal_inv_cdf(1.0 - 0.5 * alpha)?;

    let mut se_sd = Vec::with_capacity(k_len);
    let mut se_iqr = Vec::with_capacity(k_len);
    let mut sigma = Vec::with_capacity(k_len);
    let mut col = Vec::with_capacity(b_ok);

    for k in 0..k_len {
        col.clear();
        for b in 0..b_ok {
            col.push(boot_draws_flat[b * k_len + k]);
        }
        let (_, var) = welford_mean_var(&col)?;
        let sd = var.max(0.0).sqrt();
        let q75 = sample_quantile(&col, 0.75)?;
        let q25 = sample_quantile(&col, 0.25)?;
        let iqr_s = (q75 - q25) / IQR_TO_SD;
        se_sd.push(sd);
        se_iqr.push(iqr_s);
        let chosen = if use_iqr_scale && iqr_s > 0.0 {
            iqr_s
        } else {
            sd
        };
        sigma.push(chosen);
    }

    // Studentized supremum statistics for simultaneous uniform band & zero-effect test
    let mut t_zero_ks_boot = Vec::with_capacity(b_ok);
    let mut t_zero_cms_boot = Vec::with_capacity(b_ok);
    let mut t_const_ks_boot = Vec::with_capacity(b_ok);
    let mut t_const_cms_boot = Vec::with_capacity(b_ok);
    let mut t_dom_pos_ks_boot = Vec::with_capacity(b_ok);
    let mut t_dom_pos_cms_boot = Vec::with_capacity(b_ok);
    let mut t_dom_neg_ks_boot = Vec::with_capacity(b_ok);
    let mut t_dom_neg_cms_boot = Vec::with_capacity(b_ok);

    let mean_point = kahan_sum(&point) / (k_len as f64);
    let d_point: Vec<f64> = point.iter().map(|&v| v - mean_point).collect();

    for b in 0..b_ok {
        let draw = &boot_draws_flat[b * k_len..(b + 1) * k_len];
        let mean_draw = kahan_sum(draw) / (k_len as f64);
        let mut ks_zero = 0.0_f64;
        let mut cms_zero = 0.0_f64;
        let mut ks_const = 0.0_f64;
        let mut cms_const = 0.0_f64;
        let mut ks_pos = 0.0_f64;
        let mut cms_pos = 0.0_f64;
        let mut ks_neg = 0.0_f64;
        let mut cms_neg = 0.0_f64;

        for k in 0..k_len {
            let s = sigma[k].max(1e-15);
            let centered = draw[k] - point[k];
            let z = centered.abs() / s;
            if z > ks_zero {
                ks_zero = z;
            }
            cms_zero += z * z;

            let d_boot = draw[k] - mean_draw;
            let z_const = (d_boot - d_point[k]).abs() / s;
            if z_const > ks_const {
                ks_const = z_const;
            }
            cms_const += z_const * z_const;

            let z_pos = (-centered).max(0.0) / s;
            if z_pos > ks_pos {
                ks_pos = z_pos;
            }
            cms_pos += z_pos * z_pos;

            let z_neg = centered.max(0.0) / s;
            if z_neg > ks_neg {
                ks_neg = z_neg;
            }
            cms_neg += z_neg * z_neg;
        }
        let inv_k = 1.0 / (k_len as f64);
        t_zero_ks_boot.push(ks_zero);
        t_zero_cms_boot.push(cms_zero * inv_k);
        t_const_ks_boot.push(ks_const);
        t_const_cms_boot.push(cms_const * inv_k);
        t_dom_pos_ks_boot.push(ks_pos);
        t_dom_pos_cms_boot.push(cms_pos * inv_k);
        t_dom_neg_ks_boot.push(ks_neg);
        t_dom_neg_cms_boot.push(cms_neg * inv_k);
    }

    let uniform_crit = sample_quantile(&t_zero_ks_boot, 1.0 - alpha)?;

    let mut pointwise_lower = Vec::with_capacity(k_len);
    let mut pointwise_upper = Vec::with_capacity(k_len);
    let mut uniform_lower = Vec::with_capacity(k_len);
    let mut uniform_upper = Vec::with_capacity(k_len);
    for k in 0..k_len {
        let s = sigma[k];
        pointwise_lower.push(point[k] - z_crit * s);
        pointwise_upper.push(point[k] + z_crit * s);
        uniform_lower.push(point[k] - uniform_crit * s);
        uniform_upper.push(point[k] + uniform_crit * s);
    }

    // Observed test statistics
    let mut obs_ks_zero = 0.0_f64;
    let mut obs_cms_zero = 0.0_f64;
    let mut obs_ks_const = 0.0_f64;
    let mut obs_cms_const = 0.0_f64;
    let mut obs_ks_pos = 0.0_f64;
    let mut obs_cms_pos = 0.0_f64;
    let mut obs_ks_neg = 0.0_f64;
    let mut obs_cms_neg = 0.0_f64;

    for k in 0..k_len {
        let s = sigma[k].max(1e-15);
        let z0 = point[k].abs() / s;
        if z0 > obs_ks_zero {
            obs_ks_zero = z0;
        }
        obs_cms_zero += z0 * z0;

        let zc = d_point[k].abs() / s;
        if zc > obs_ks_const {
            obs_ks_const = zc;
        }
        obs_cms_const += zc * zc;

        let zp = (-point[k]).max(0.0) / s;
        if zp > obs_ks_pos {
            obs_ks_pos = zp;
        }
        obs_cms_pos += zp * zp;

        let zn = point[k].max(0.0) / s;
        if zn > obs_ks_neg {
            obs_ks_neg = zn;
        }
        obs_cms_neg += zn * zn;
    }
    let inv_k = 1.0 / (k_len as f64);
    obs_cms_zero *= inv_k;
    obs_cms_const *= inv_k;
    obs_cms_pos *= inv_k;
    obs_cms_neg *= inv_k;

    let pval = |boot: &[f64], obs: f64| -> f64 {
        let hits = boot.iter().filter(|&&v| v >= obs - 1e-15).count();
        (hits as f64) / (boot.len() as f64)
    };

    let tests = vec![
        FunctionalTestResult {
            component: component_name.to_string(),
            hypothesis: "zero_effect".to_string(),
            ks_stat: obs_ks_zero,
            ks_pvalue: pval(&t_zero_ks_boot, obs_ks_zero),
            cms_stat: obs_cms_zero,
            cms_pvalue: pval(&t_zero_cms_boot, obs_cms_zero),
        },
        FunctionalTestResult {
            component: component_name.to_string(),
            hypothesis: "constant_effect".to_string(),
            ks_stat: obs_ks_const,
            ks_pvalue: pval(&t_const_ks_boot, obs_ks_const),
            cms_stat: obs_cms_const,
            cms_pvalue: pval(&t_const_cms_boot, obs_cms_const),
        },
        FunctionalTestResult {
            component: component_name.to_string(),
            hypothesis: "dominance_nonneg".to_string(),
            ks_stat: obs_ks_pos,
            ks_pvalue: pval(&t_dom_pos_ks_boot, obs_ks_pos),
            cms_stat: obs_cms_pos,
            cms_pvalue: pval(&t_dom_pos_cms_boot, obs_cms_pos),
        },
        FunctionalTestResult {
            component: component_name.to_string(),
            hypothesis: "dominance_nonpos".to_string(),
            ks_stat: obs_ks_neg,
            ks_pvalue: pval(&t_dom_neg_ks_boot, obs_ks_neg),
            cms_stat: obs_cms_neg,
            cms_pvalue: pval(&t_dom_neg_cms_boot, obs_cms_neg),
        },
    ];

    let series = EffectSeries {
        point,
        se_sd,
        se_iqr,
        pointwise_lower,
        pointwise_upper,
        uniform_lower,
        uniform_upper,
        uniform_crit,
    };

    Ok((series, tests))
}

/// Runs the complete Chernozhukov, Fernández-Val & Melly (2013) counterfactual distribution
/// decomposition between group `0` (`(y0, x0)`) and group `1` (`(y1, x1)`), optionally with
/// observation weights, cluster IDs (for block-clustered bootstrap), uniform bands, and
/// KS / CMS functional tests.
#[allow(clippy::too_many_arguments)]
pub fn decompose_counterfactual(
    y0: &[f64],
    x0: &Matrix,
    w0: Option<&[f64]>,
    clusters0: Option<&[usize]>,
    y1: &[f64],
    x1: &Matrix,
    w1: Option<&[f64]>,
    clusters1: Option<&[usize]>,
    config: &CounterfactualConfig,
) -> QregResult<CounterfactualResult> {
    config.validate()?;
    let cl0 = validate_group_inputs("decompose_counterfactual (group 0)", y0, x0, w0, clusters0)?;
    let cl1 = validate_group_inputs("decompose_counterfactual (group 1)", y1, x1, w1, clusters1)?;
    if x0.ncols() != x1.ncols() {
        return Err(QregError::DimensionMismatch {
            context: "decompose_counterfactual (x0 cols vs x1 cols)",
            expected: x0.ncols(),
            got: x1.ncols(),
        });
    }

    let proc_cfg = ProcessConfig {
        taus: config.reg_taus.clone(),
        solver: config.solver.clone(),
        n_threads: config.n_threads,
        compute_crossing_diagnostics: false,
    };

    let (fit0, fit1) = fit_two_quantile_processes_shared(y0, x0, w0, y1, x1, w1, &proc_cfg)?;

    let n_threads_pt = resolve_thread_count(config.n_threads, 3);
    let (q00, q11, qcf) = if n_threads_pt >= 2 {
        std::thread::scope(|scope| {
            let h0 = scope.spawn(|| {
                counterfactual_quantiles(
                    &fit0.coefficients,
                    x0,
                    w0,
                    &config.reg_taus,
                    &config.eval_taus,
                    config.quadrature,
                )
            });
            let h1 = scope.spawn(|| {
                counterfactual_quantiles(
                    &fit1.coefficients,
                    x1,
                    w1,
                    &config.reg_taus,
                    &config.eval_taus,
                    config.quadrature,
                )
            });
            let qcf_res = match config.order {
                DecompositionOrder::ReferenceGroup0 => counterfactual_quantiles(
                    &fit0.coefficients,
                    x1,
                    w1,
                    &config.reg_taus,
                    &config.eval_taus,
                    config.quadrature,
                ),
                DecompositionOrder::ReferenceGroup1 => counterfactual_quantiles(
                    &fit1.coefficients,
                    x0,
                    w0,
                    &config.reg_taus,
                    &config.eval_taus,
                    config.quadrature,
                ),
            };
            let q00_res = h0.join().map_err(|_| QregError::InvalidParameter {
                name: "n_threads",
                reason: "counterfactual q00 worker panicked".to_string(),
            })?;
            let q11_res = h1.join().map_err(|_| QregError::InvalidParameter {
                name: "n_threads",
                reason: "counterfactual q11 worker panicked".to_string(),
            })?;
            Ok::<_, QregError>((q00_res?, q11_res?, qcf_res?))
        })?
    } else {
        let q00 = counterfactual_quantiles(
            &fit0.coefficients,
            x0,
            w0,
            &config.reg_taus,
            &config.eval_taus,
            config.quadrature,
        )?;
        let q11 = counterfactual_quantiles(
            &fit1.coefficients,
            x1,
            w1,
            &config.reg_taus,
            &config.eval_taus,
            config.quadrature,
        )?;
        let qcf = match config.order {
            DecompositionOrder::ReferenceGroup0 => counterfactual_quantiles(
                &fit0.coefficients,
                x1,
                w1,
                &config.reg_taus,
                &config.eval_taus,
                config.quadrature,
            )?,
            DecompositionOrder::ReferenceGroup1 => counterfactual_quantiles(
                &fit1.coefficients,
                x0,
                w0,
                &config.reg_taus,
                &config.eval_taus,
                config.quadrature,
            )?,
        };
        (q00, q11, qcf)
    };

    let emp0 = empirical_quantiles(y0, w0, &config.eval_taus)?;
    let emp1 = empirical_quantiles(y1, w1, &config.eval_taus)?;

    let (total_pt, struct_pt, comp_pt) = decompose_effects(&q00, &q11, &qcf, config.order);
    let mut spec_err = Vec::with_capacity(config.eval_taus.len());
    for k in 0..config.eval_taus.len() {
        spec_err.push((emp1[k] - emp0[k]) - total_pt[k]);
    }

    let dist_00 = DistributionEstimate {
        taus: config.eval_taus.clone(),
        quantiles: q00,
        empirical_quantiles: Some(emp0),
    };
    let dist_11 = DistributionEstimate {
        taus: config.eval_taus.clone(),
        quantiles: q11,
        empirical_quantiles: Some(emp1),
    };
    let dist_counterfactual = DistributionEstimate {
        taus: config.eval_taus.clone(),
        quantiles: qcf,
        empirical_quantiles: None,
    };

    if config.bootstrap_reps == 0 {
        return Ok(CounterfactualResult {
            eval_taus: config.eval_taus.clone(),
            reg_taus: config.reg_taus.clone(),
            n_group0: y0.len(),
            n_group1: y1.len(),
            dist_00,
            dist_11,
            dist_counterfactual,
            total_effect: build_point_only_effect(total_pt),
            structure_effect: build_point_only_effect(struct_pt),
            composition_effect: build_point_only_effect(comp_pt),
            specification_error: spec_err,
            tests: Vec::new(),
            bootstrap_reps_completed: 0,
        });
    }

    // Parallel lock-free bootstrap with per-worker buffer reuse
    let b_reps = config.bootstrap_reps;
    let master_rng = Rng::seed_from_u64(config.bootstrap_seed);
    let n_threads = resolve_thread_count(config.n_threads, b_reps);
    let inner_proc_cfg = ProcessConfig {
        taus: config.reg_taus.clone(),
        solver: config.solver.clone(),
        n_threads: Some(1),
        compute_crossing_diagnostics: false,
    };

    let shared_cl = build_shared_clusters(clusters0, clusters1);
    let n0 = y0.len();
    let n1 = y1.len();
    let p_cf = x0.ncols();
    let k_eval = config.eval_taus.len();
    let m_reg = config.reg_taus.len();
    let g0_len = shared_cl
        .as_ref()
        .map(|s| s.g_union)
        .unwrap_or_else(|| cl0.as_ref().map(|(g, _)| *g).unwrap_or(n0));
    let g1_len = cl1.as_ref().map(|(g, _)| *g).unwrap_or(n1);

    struct CfScratch {
        mult0: Vec<usize>,
        obs_mult0: Vec<usize>,
        y0s: Vec<f64>,
        x0s: Vec<f64>,
        w0s: Vec<f64>,
        mult1: Vec<usize>,
        obs_mult1: Vec<usize>,
        y1s: Vec<f64>,
        x1s: Vec<f64>,
        w1s: Vec<f64>,
        pairs: Vec<(f64, f64)>,
        vals: Vec<f64>,
    }

    impl CfScratch {
        #[allow(clippy::too_many_arguments)]
        fn new(
            n0: usize,
            g0_len: usize,
            has_cl0: bool,
            n1: usize,
            g1_len: usize,
            has_cl1: bool,
            p: usize,
            m_reg: usize,
        ) -> Self {
            Self {
                mult0: vec![0_usize; g0_len],
                obs_mult0: if has_cl0 {
                    vec![0_usize; n0]
                } else {
                    Vec::new()
                },
                y0s: Vec::with_capacity(n0),
                x0s: Vec::with_capacity(n0 * p),
                w0s: Vec::with_capacity(n0),
                mult1: vec![0_usize; g1_len],
                obs_mult1: if has_cl1 {
                    vec![0_usize; n1]
                } else {
                    Vec::new()
                },
                y1s: Vec::with_capacity(n1),
                x1s: Vec::with_capacity(n1 * p),
                w1s: Vec::with_capacity(n1),
                pairs: Vec::with_capacity(n0.max(n1) * m_reg),
                vals: Vec::new(),
            }
        }
    }

    let next_b = AtomicUsize::new(0);
    let mut slots: Vec<Option<Vec<f64>>> = vec![None; b_reps];

    let run_one = |b: usize, sc: &mut CfScratch| -> Option<Vec<f64>> {
        let mut rng = master_rng.split_stream(b as u64);
        let (n0_sub, n1_sub) = if let Some(ref shared) = shared_cl {
            resample_shared_clusters_into(
                &mut rng,
                y0,
                x0,
                w0,
                y1,
                x1,
                w1,
                shared,
                &mut sc.mult0,
                &mut sc.obs_mult0,
                &mut sc.obs_mult1,
                &mut sc.y0s,
                &mut sc.x0s,
                &mut sc.w0s,
                &mut sc.y1s,
                &mut sc.x1s,
                &mut sc.w1s,
            )?
        } else {
            let n0_s = resample_group_into(
                &mut rng,
                y0,
                x0,
                w0,
                cl0.as_ref(),
                &mut sc.mult0,
                &mut sc.obs_mult0,
                &mut sc.y0s,
                &mut sc.x0s,
                &mut sc.w0s,
            )?;
            let n1_s = resample_group_into(
                &mut rng,
                y1,
                x1,
                w1,
                cl1.as_ref(),
                &mut sc.mult1,
                &mut sc.obs_mult1,
                &mut sc.y1s,
                &mut sc.x1s,
                &mut sc.w1s,
            )?;
            (n0_s, n1_s)
        };

        let x0_mat = Matrix::new(n0_sub, p_cf, std::mem::take(&mut sc.x0s)).ok()?;
        let x1_mat_res = Matrix::new(n1_sub, p_cf, std::mem::take(&mut sc.x1s));
        let x1_mat = match x1_mat_res {
            Ok(m) => m,
            Err(_) => {
                sc.x0s = x0_mat.into_data();
                return None;
            }
        };

        let result = (|| {
            let f0 = fit_quantile_process(&sc.y0s, &x0_mat, Some(&sc.w0s), &inner_proc_cfg).ok()?;
            let f1 = fit_quantile_process(&sc.y1s, &x1_mat, Some(&sc.w1s), &inner_proc_cfg).ok()?;

            let b_q00 = counterfactual_quantiles_into(
                &f0.coefficients,
                &x0_mat,
                Some(&sc.w0s),
                &config.reg_taus,
                &config.eval_taus,
                config.quadrature,
                &mut sc.pairs,
                &mut sc.vals,
            )
            .ok()?;
            let b_q11 = counterfactual_quantiles_into(
                &f1.coefficients,
                &x1_mat,
                Some(&sc.w1s),
                &config.reg_taus,
                &config.eval_taus,
                config.quadrature,
                &mut sc.pairs,
                &mut sc.vals,
            )
            .ok()?;
            let b_qcf = match config.order {
                DecompositionOrder::ReferenceGroup0 => counterfactual_quantiles_into(
                    &f0.coefficients,
                    &x1_mat,
                    Some(&sc.w1s),
                    &config.reg_taus,
                    &config.eval_taus,
                    config.quadrature,
                    &mut sc.pairs,
                    &mut sc.vals,
                )
                .ok()?,
                DecompositionOrder::ReferenceGroup1 => counterfactual_quantiles_into(
                    &f1.coefficients,
                    &x0_mat,
                    Some(&sc.w0s),
                    &config.reg_taus,
                    &config.eval_taus,
                    config.quadrature,
                    &mut sc.pairs,
                    &mut sc.vals,
                )
                .ok()?,
            };
            let (t, s, c) = decompose_effects(&b_q00, &b_q11, &b_qcf, config.order);
            let mut packed = Vec::with_capacity(3 * k_eval);
            packed.extend_from_slice(&t);
            packed.extend_from_slice(&s);
            packed.extend_from_slice(&c);
            Some(packed)
        })();

        sc.x0s = x0_mat.into_data();
        sc.x1s = x1_mat.into_data();
        result
    };

    let has_cl0 = cl0.is_some();
    let has_cl1 = cl1.is_some();
    if n_threads == 1 {
        let mut sc = CfScratch::new(n0, g0_len, has_cl0, n1, g1_len, has_cl1, p_cf, m_reg);
        for (b, slot) in slots.iter_mut().enumerate() {
            *slot = run_one(b, &mut sc);
        }
    } else {
        let worker_outputs = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let next_ref = &next_b;
                handles.push(scope.spawn(move || {
                    let mut sc =
                        CfScratch::new(n0, g0_len, has_cl0, n1, g1_len, has_cl1, p_cf, m_reg);
                    let mut local = Vec::new();
                    loop {
                        let b = next_ref.fetch_add(1, Ordering::Relaxed);
                        if b >= b_reps {
                            break;
                        }
                        if let Some(packed) = run_one(b, &mut sc) {
                            local.push((b, packed));
                        }
                    }
                    local
                }));
            }
            let mut all = Vec::with_capacity(n_threads);
            for h in handles {
                if let Ok(local) = h.join() {
                    all.push(local);
                }
            }
            all
        });
        for local in worker_outputs {
            for (b, packed) in local {
                slots[b] = Some(packed);
            }
        }
    }

    let mut boot_total = Vec::with_capacity(b_reps * k_eval);
    let mut boot_struct = Vec::with_capacity(b_reps * k_eval);
    let mut boot_comp = Vec::with_capacity(b_reps * k_eval);
    let mut b_ok = 0_usize;
    for packed in slots.into_iter().flatten() {
        boot_total.extend_from_slice(&packed[..k_eval]);
        boot_struct.extend_from_slice(&packed[k_eval..2 * k_eval]);
        boot_comp.extend_from_slice(&packed[2 * k_eval..3 * k_eval]);
        b_ok += 1;
    }

    if b_ok < 2 {
        return Err(QregError::InfeasibleProblem {
            context: "decompose_counterfactual (fewer than 2 valid bootstrap draws)",
        });
    }

    let (total_effect, mut tests) = build_bootstrap_effect_and_tests(
        "total",
        total_pt,
        &boot_total,
        b_ok,
        config.alpha,
        config.use_iqr_scale,
    )?;
    let (structure_effect, struct_tests) = build_bootstrap_effect_and_tests(
        "structure",
        struct_pt,
        &boot_struct,
        b_ok,
        config.alpha,
        config.use_iqr_scale,
    )?;
    let (composition_effect, comp_tests) = build_bootstrap_effect_and_tests(
        "composition",
        comp_pt,
        &boot_comp,
        b_ok,
        config.alpha,
        config.use_iqr_scale,
    )?;
    tests.extend(struct_tests);
    tests.extend(comp_tests);

    Ok(CounterfactualResult {
        eval_taus: config.eval_taus.clone(),
        reg_taus: config.reg_taus.clone(),
        n_group0: y0.len(),
        n_group1: y1.len(),
        dist_00,
        dist_11,
        dist_counterfactual,
        total_effect,
        structure_effect,
        composition_effect,
        specification_error: spec_err,
        tests,
        bootstrap_reps_completed: b_ok,
    })
}
