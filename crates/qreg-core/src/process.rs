//! Full quantile process estimation across grids `tau in T subset (0, 1)`,
//! `std::thread::scope` multi-core execution, crossing diagnostics, monotone rearrangement,
//! and interquantile slope difference inference.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{QregError, QregResult};
use crate::inference::{
    cluster_score_vectors, index_clusters, powell_bread_inverse, two_sided_normal_pvalue,
    PowellConfig,
};
use crate::linalg::{student_t_two_sided_pvalue, xt_w_x, Matrix};
use crate::solver::{fit_quantile, QregFit, SolverConfig};

/// Returns the canonical 19-point quantile grid `{0.05, 0.10, ..., 0.95}`.
pub fn canonical_tau_grid() -> Vec<f64> {
    (1..=19).map(|k| (k as f64) * 0.05).collect()
}

/// Configuration for estimating a full quantile process across a grid `taus`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessConfig {
    /// Strictly increasing quantile grid `tau_1 < ... < tau_K` in `(0, 1)`.
    pub taus: Vec<f64>,
    /// Underlying Frisch–Newton interior-point solver configuration.
    pub solver: SolverConfig,
    /// Optional worker thread count for `std::thread::scope` (`None` uses available parallelism).
    pub n_threads: Option<usize>,
    /// Compute crossing diagnostics across fitted conditional quantile curves (default: `true`).
    pub compute_crossing_diagnostics: bool,
}

impl Default for ProcessConfig {
    fn default() -> Self {
        Self {
            taus: canonical_tau_grid(),
            solver: SolverConfig::default(),
            n_threads: None,
            compute_crossing_diagnostics: true,
        }
    }
}

impl ProcessConfig {
    /// Validates the quantile grid and underlying solver configuration.
    pub fn validate(&self) -> QregResult<()> {
        self.solver.validate()?;
        validate_tau_grid(&self.taus)
    }
}

/// Validates that `taus` is non-empty, finite, strictly increasing, and contained in `(0, 1)`.
pub fn validate_tau_grid(taus: &[f64]) -> QregResult<()> {
    if taus.is_empty() {
        return Err(QregError::InvalidQuantileGrid {
            reason: "quantile grid cannot be empty".to_string(),
        });
    }
    let mut prev = 0.0_f64;
    for (idx, &tau) in taus.iter().enumerate() {
        if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
            return Err(QregError::InvalidQuantile { tau });
        }
        if idx > 0 && tau <= prev {
            return Err(QregError::InvalidQuantileGrid {
                reason: format!(
                    "quantile grid must be strictly increasing: tau[{}]={prev} >= tau[{idx}]={tau}",
                    idx - 1
                ),
            });
        }
        prev = tau;
    }
    Ok(())
}

/// Diagnostics measuring quantile curve crossing across the estimated process.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossingDiagnostics {
    /// Number of observations `i` exhibiting at least one adjacent inversion `q_hat(tau_{k+1}) < q_hat(tau_k)`.
    pub n_obs_with_crossing: usize,
    /// Total count of adjacent inversions summed over all observations and quantile pairs.
    pub total_crossing_pairs: usize,
    /// Maximum inversion magnitude `max_{i, k} max(0, q_hat_i(tau_k) - q_hat_i(tau_{k+1}))`.
    pub max_inversion_magnitude: f64,
}

/// Result of estimating a quantile regression process across `K = taus.len()` quantiles.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantileProcessFit {
    /// Quantile grid `taus` of length `K`.
    pub taus: Vec<f64>,
    /// Individual quantile regression fits in grid order (length `K`).
    pub fits: Vec<QregFit>,
    /// Coefficient matrix `B_hat` (`K x p`) where row `k` holds `beta_hat(tau_k)`.
    pub coefficients: Matrix,
    /// Quantile crossing diagnostics over the sample design points.
    pub crossing_diagnostics: CrossingDiagnostics,
}

/// Simultaneous uniform confidence band across a quantile process `tau in T`.
#[derive(Debug, Clone, PartialEq)]
pub struct UniformBand {
    /// Nominal significance level `alpha` (confidence level `1 - alpha`).
    pub alpha: f64,
    /// Bootstrap supremum critical value `c_{1 - alpha}`.
    pub critical_value: f64,
    /// Lower simultaneous band (`K x p`).
    pub lower: Matrix,
    /// Upper simultaneous band (`K x p`).
    pub upper: Matrix,
    /// Pointwise scale estimates (`K x p`) used for studentization.
    pub pointwise_se: Matrix,
}

/// Inference result for an interquantile slope difference `beta(tau_high) - beta(tau_low)`.
#[derive(Debug, Clone, PartialEq)]
pub struct InterquantileResult {
    /// Lower quantile `tau_low`.
    pub tau_low: f64,
    /// Upper quantile `tau_high`.
    pub tau_high: f64,
    /// Estimated slope difference `delta_hat = beta_hat(tau_high) - beta_hat(tau_low)`.
    pub diff: Vec<f64>,
    /// Standard errors of `delta_hat` (length `p`).
    pub std_errors: Vec<f64>,
    /// Covariance matrix of `delta_hat` (`p x p`).
    pub cov_matrix: Matrix,
    /// Test statistics `delta_hat_j / se_j`.
    pub t_stats: Vec<f64>,
    /// Two-sided `p`-values.
    pub p_values: Vec<f64>,
}

pub(crate) fn resolve_thread_count(requested: Option<usize>, work_items: usize) -> usize {
    let base = requested.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    });
    base.max(1).min(work_items.max(1))
}

/// Estimates the full quantile regression process across `config.taus` in parallel using
/// `std::thread::scope`.
pub fn fit_quantile_process(
    y: &[f64],
    x: &Matrix,
    weights: Option<&[f64]>,
    config: &ProcessConfig,
) -> QregResult<QuantileProcessFit> {
    config.validate()?;
    let n = y.len();
    let p = x.ncols();
    let k_len = config.taus.len();
    if p == 0 || n <= p {
        return Err(QregError::InsufficientObservations { n, p });
    }
    if x.nrows() != n {
        return Err(QregError::DimensionMismatch {
            context: "fit_quantile_process (X rows vs y)",
            expected: n,
            got: x.nrows(),
        });
    }

    let n_threads = resolve_thread_count(config.n_threads, k_len);
    let results: Vec<QregResult<QregFit>> = if n_threads == 1 {
        config
            .taus
            .iter()
            .map(|&tau| fit_quantile(y, x, tau, weights, &config.solver))
            .collect()
    } else {
        let next_idx = AtomicUsize::new(0);
        let mut slots: Vec<Option<QregResult<QregFit>>> = (0..k_len).map(|_| None).collect();
        let taus = &config.taus;
        let solver_cfg = &config.solver;

        let worker_outputs = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let next_ref = &next_idx;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= k_len {
                            break;
                        }
                        local.push((idx, fit_quantile(y, x, taus[idx], weights, solver_cfg)));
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
            for (idx, res) in local {
                slots[idx] = Some(res);
            }
        }

        let mut extracted = Vec::with_capacity(k_len);
        for slot in slots {
            match slot {
                Some(r) => extracted.push(r),
                None => {
                    return Err(QregError::InvalidParameter {
                        name: "taus",
                        reason: "missing worker output slot in quantile process".to_string(),
                    })
                }
            }
        }
        extracted
    };

    let mut fits = Vec::with_capacity(k_len);
    let mut coef_data = Vec::with_capacity(k_len * p);
    for res in results {
        let fit = res?;
        coef_data.extend_from_slice(&fit.coefficients);
        fits.push(fit);
    }
    let coefficients = Matrix::new(k_len, p, coef_data)?;

    let crossing_diagnostics = if config.compute_crossing_diagnostics && k_len >= 2 {
        compute_crossing_diagnostics(&fits, n)
    } else {
        CrossingDiagnostics {
            n_obs_with_crossing: 0,
            total_crossing_pairs: 0,
            max_inversion_magnitude: 0.0,
        }
    };

    Ok(QuantileProcessFit {
        taus: config.taus.clone(),
        fits,
        coefficients,
        crossing_diagnostics,
    })
}

fn compute_crossing_diagnostics(fits: &[QregFit], n: usize) -> CrossingDiagnostics {
    let k_len = fits.len();
    let mut obs_crossed = vec![0_u8; n];
    let mut total_crossing_pairs = 0_usize;
    let mut max_inversion = 0.0_f64;

    for k in 0..(k_len - 1) {
        let lo = &fits[k].fitted_values;
        let hi = &fits[k + 1].fitted_values;
        for i in 0..n {
            let inv = lo[i] - hi[i];
            if inv > 1e-12 {
                obs_crossed[i] = 1;
                total_crossing_pairs += 1;
                if inv > max_inversion {
                    max_inversion = inv;
                }
            }
        }
    }

    let n_obs_with_crossing = obs_crossed.iter().map(|&c| c as usize).sum();
    CrossingDiagnostics {
        n_obs_with_crossing,
        total_crossing_pairs,
        max_inversion_magnitude: max_inversion,
    }
}

/// Performs Chernozhukov, Fernández-Val & Galichon (2010) monotone rearrangement by sorting
/// each row of the `n x K` fitted conditional quantile matrix in non-decreasing order.
pub fn rearrange_conditional_quantiles(fitted_grid: &Matrix) -> QregResult<Matrix> {
    let n = fitted_grid.nrows();
    let k = fitted_grid.ncols();
    if n == 0 || k == 0 {
        return Err(QregError::InsufficientObservations { n, p: k });
    }
    let mut data = fitted_grid.as_slice().to_vec();
    for i in 0..n {
        let row = &mut data[i * k..(i + 1) * k];
        row.sort_by(f64::total_cmp);
    }
    Matrix::new(n, k, data)
}

/// Computes interquantile slope difference `beta(tau_high) - beta(tau_low)` and its asymptotic
/// Powell (1991) sandwich (or cluster-robust Powell) covariance matrix.
pub fn interquantile_difference(
    fit_low: &QregFit,
    fit_high: &QregFit,
    x: &Matrix,
    weights: Option<&[f64]>,
    powell_config: &PowellConfig,
) -> QregResult<InterquantileResult> {
    powell_config.validate()?;
    if fit_low.tau >= fit_high.tau {
        return Err(QregError::InvalidQuantileGrid {
            reason: format!(
                "interquantile_difference requires tau_low < tau_high, got {} >= {}",
                fit_low.tau, fit_high.tau
            ),
        });
    }
    let n = x.nrows();
    let p = x.ncols();
    if fit_low.n_obs != n || fit_high.n_obs != n {
        return Err(QregError::DimensionMismatch {
            context: "interquantile_difference (n_obs vs X rows)",
            expected: n,
            got: if fit_low.n_obs != n {
                fit_low.n_obs
            } else {
                fit_high.n_obs
            },
        });
    }
    if fit_low.n_params != p || fit_high.n_params != p {
        return Err(QregError::DimensionMismatch {
            context: "interquantile_difference (n_params vs X cols)",
            expected: p,
            got: if fit_low.n_params != p {
                fit_low.n_params
            } else {
                fit_high.n_params
            },
        });
    }
    if n <= p {
        return Err(QregError::InsufficientObservations { n, p });
    }

    let (a1_inv, _) = powell_bread_inverse(fit_low, x, weights, powell_config)?;
    let (a2_inv, _) = powell_bread_inverse(fit_high, x, weights, powell_config)?;

    let (cov_matrix, dof) = if let Some(ref cl_ids) = powell_config.cluster_ids {
        if cl_ids.len() != n {
            return Err(QregError::DimensionMismatch {
                context: "interquantile_difference (cluster_ids)",
                expected: n,
                got: cl_ids.len(),
            });
        }
        let (g_count, members) = index_clusters(cl_ids)?;
        let s1 = cluster_score_vectors(fit_low, x, weights, &members)?;
        let s2 = cluster_score_vectors(fit_high, x, weights, &members)?;

        let c_dof = if powell_config.small_sample_dof {
            ((g_count as f64) / ((g_count - 1) as f64)) * (((n - 1) as f64) / ((n - p) as f64))
        } else {
            1.0
        };

        // Accumulate V_diff = c_dof * sum_g d_g d_g^T where d_g = A2^{-1} S_{g2} - A1^{-1} S_{g1}.
        // Computing outer products directly guarantees symmetry and positive semidefiniteness
        // without catastrophic cancellation from V2 + V1 - C12 - C12^T.
        let a1s = a1_inv.as_slice();
        let a2s = a2_inv.as_slice();
        let mut d_g = vec![0.0_f64; p];
        let mut cov_data = vec![0.0_f64; p * p];
        for g in 0..g_count {
            let sg1 = &s1[g * p..(g + 1) * p];
            let sg2 = &s2[g * p..(g + 1) * p];
            for i in 0..p {
                let mut acc = 0.0_f64;
                let row1 = &a1s[i * p..(i + 1) * p];
                let row2 = &a2s[i * p..(i + 1) * p];
                for k in 0..p {
                    acc += row2[k] * sg2[k] - row1[k] * sg1[k];
                }
                d_g[i] = acc;
            }
            for i in 0..p {
                let di = c_dof * d_g[i];
                for j in i..p {
                    cov_data[i * p + j] += di * d_g[j];
                }
            }
        }
        for i in 0..p {
            for j in (i + 1)..p {
                cov_data[j * p + i] = cov_data[i * p + j];
            }
        }
        let dof_opt = if powell_config.small_sample_dof {
            Some((g_count - 1) as f64)
        } else {
            None
        };
        (Matrix::new(p, p, cov_data)?, dof_opt)
    } else {
        let w_sq: Vec<f64> = match weights {
            Some(w) => w.iter().map(|&wi| wi * wi).collect(),
            None => vec![1.0_f64; n],
        };
        let j_mat = xt_w_x(x, &w_sq)?;
        let c_dof = if powell_config.small_sample_dof {
            (n as f64) / ((n - p) as f64)
        } else {
            1.0
        };
        let t1 = fit_low.tau;
        let t2 = fit_high.tau;
        let v1 = a1_inv.mat_mul(&j_mat)?.mat_mul(&a1_inv)?;
        let v2 = a2_inv.mat_mul(&j_mat)?.mat_mul(&a2_inv)?;
        let c12 = a1_inv.mat_mul(&j_mat)?.mat_mul(&a2_inv)?;

        let s11 = c_dof * t1 * (1.0 - t1);
        let s22 = c_dof * t2 * (1.0 - t2);
        let s12 = c_dof * (t1 - t1 * t2);

        let mut cov_data = vec![0.0_f64; p * p];
        let v1s = v1.as_slice();
        let v2s = v2.as_slice();
        let c12s = c12.as_slice();
        for i in 0..p {
            for j in 0..p {
                let val = s22 * v2s[i * p + j] + s11 * v1s[i * p + j]
                    - s12 * (c12s[i * p + j] + c12s[j * p + i]);
                cov_data[i * p + j] = val;
            }
        }
        let dof_opt = if powell_config.small_sample_dof {
            Some((n - p) as f64)
        } else {
            None
        };
        (symmetrize_matrix(p, cov_data)?, dof_opt)
    };

    let mut diff = Vec::with_capacity(p);
    let mut std_errors = Vec::with_capacity(p);
    let mut t_stats = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);

    for j in 0..p {
        let d = fit_high.coefficients[j] - fit_low.coefficients[j];
        let var = cov_matrix.get(j, j).unwrap_or(0.0).max(0.0);
        let se = var.sqrt();
        let t = if se > 0.0 { d / se } else { 0.0 };
        let pv = match dof {
            Some(df) => student_t_two_sided_pvalue(t, df)?,
            None => two_sided_normal_pvalue(t),
        };
        diff.push(d);
        std_errors.push(se);
        t_stats.push(t);
        p_values.push(pv);
    }

    Ok(InterquantileResult {
        tau_low: fit_low.tau,
        tau_high: fit_high.tau,
        diff,
        std_errors,
        cov_matrix,
        t_stats,
        p_values,
    })
}

fn symmetrize_matrix(p: usize, mut data: Vec<f64>) -> QregResult<Matrix> {
    for i in 0..p {
        for j in (i + 1)..p {
            let avg = 0.5 * (data[i * p + j] + data[j * p + i]);
            data[i * p + j] = avg;
            data[j * p + i] = avg;
        }
    }
    Matrix::new(p, p, data)
}
