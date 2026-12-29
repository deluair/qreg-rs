//! Asymptotic and bootstrap standard error / covariance estimators for quantile regression:
//!
//! - **Powell (1991)** kernel sandwich covariance (heteroskedastic and cluster-robust
//!   Parente–Santos Silva 2016 extension) with Hall–Sheather (1988), Bofinger (1975),
//!   Silverman, or manual bandwidth rules.
//! - **Paired (XY) bootstrap** and **paired cluster (block) bootstrap**.
//! - **Feng, He & Hu (2011)** asymmetric two-point wild bootstrap for independent data.
//! - **Hagemann (2017)** wild cluster gradient bootstrap for clustered quantile regression
//!   and simultaneous quantile process inference.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{QregError, QregResult};
use crate::linalg::{
    chi2_pvalue, dot_kahan, erfc, f_pvalue, kahan_sum, mat_vec, norm2, normal_inv_cdf, normal_pdf,
    sample_quantile, sample_quantile_pair_in_place, student_t_inv_cdf, student_t_two_sided_pvalue,
    weighted_quantile, welford_mean_var, xt_w_x, CholeskyFactor, CompactQr, LdltFactor, Matrix,
};
use crate::process::{
    interquantile_difference, resolve_thread_count, InterquantileResult, QuantileProcessFit,
    UniformBand,
};
use crate::rng::Rng;
use crate::solver::{fit_quantile, fit_quantile_perturbed, QregFit, SolverConfig};

/// Constant `2 * Phi^{-1}(0.75)` converting IQR to Gaussian-equivalent standard deviation.
pub(crate) const IQR_TO_SD: f64 = 1.348_979_500_392_163_4;

/// Kernel function `K(z)` used in Powell (1991) conditional density estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelType {
    /// Uniform (box) kernel `0.5 * 1{|z| <= 1}` (Powell 1991, Eq. 2.6).
    Uniform,
    /// Epanechnikov kernel `0.75 * (1 - z^2) * 1{|z| <= 1}`.
    Epanechnikov,
    /// Standard Gaussian kernel `phi(z) = exp(-z^2 / 2) / sqrt(2 pi)` (R `quantreg` `se="ker"`).
    Gaussian,
    /// Triangular (Bartlett) kernel `(1 - |z|) * 1{|z| <= 1}`.
    Triangular,
}

/// Bandwidth selection rule for the Powell (1991) kernel sandwich estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BandwidthRule {
    /// Hall & Sheather (1988) `O(n^{-1/3})` quantile-scale bandwidth mapped to residual scale.
    HallSheather,
    /// Bofinger (1975) `O(n^{-1/5})` density-optimal quantile-scale bandwidth mapped to residual scale.
    Bofinger,
    /// Silverman (1986) rule-of-thumb residual-scale bandwidth with kernel variance matching.
    Silverman,
    /// Explicit user-specified positive residual-scale bandwidth `c_n > 0`.
    Manual(f64),
}

/// Configuration for Powell (1991) heteroskedastic or cluster-robust kernel sandwich inference.
#[derive(Debug, Clone, PartialEq)]
pub struct PowellConfig {
    /// Smoothing kernel `K(z)` (default: [`KernelType::Gaussian`]).
    pub kernel: KernelType,
    /// Bandwidth selection rule (default: [`BandwidthRule::HallSheather`]).
    pub bandwidth_rule: BandwidthRule,
    /// Nominal significance level `alpha in (0, 1)` used for Hall–Sheather bandwidth and CIs
    /// (default: `0.05`).
    pub alpha: f64,
    /// Apply finite-sample degrees-of-freedom correction (`n/(n-p)` unclustered,
    /// `(G/(G-1)) * ((n-1)/(n-p))` clustered) and Student-`t` critical values (default: `true`).
    pub small_sample_dof: bool,
    /// Optional cluster IDs of length `n` to enable cluster-robust Powell sandwich variance.
    pub cluster_ids: Option<Vec<usize>>,
}

impl Default for PowellConfig {
    fn default() -> Self {
        Self {
            kernel: KernelType::Gaussian,
            bandwidth_rule: BandwidthRule::HallSheather,
            alpha: 0.05,
            small_sample_dof: true,
            cluster_ids: None,
        }
    }
}

impl PowellConfig {
    /// Validates Powell covariance configuration parameters.
    pub fn validate(&self) -> QregResult<()> {
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(QregError::InvalidParameter {
                name: "alpha",
                reason: format!("alpha must be finite and in (0, 1), got {}", self.alpha),
            });
        }
        if let BandwidthRule::Manual(bw) = self.bandwidth_rule {
            if !bw.is_finite() || bw <= 0.0 {
                return Err(QregError::InvalidParameter {
                    name: "bandwidth",
                    reason: format!("manual bandwidth must be finite and > 0, got {bw}"),
                });
            }
        }
        Ok(())
    }
}

/// Multiplier distribution for Hagemann (2017) wild cluster gradient bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WildWeightType {
    /// Symmetric Rademacher weights `{-1, +1}` with probability `0.5` each (default).
    Rademacher,
    /// Mammen (1993) asymmetric two-point weights matching moments `(0, 1, 1)`.
    Mammen,
    /// Standard normal `N(0, 1)` multipliers.
    StandardNormal,
}

/// Bootstrap resampling strategy for quantile regression inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootstrapMethod {
    /// Independent paired (XY) bootstrap resampling rows with replacement.
    PairedXy,
    /// Block cluster bootstrap resampling whole clusters with replacement.
    PairedCluster,
    /// Feng, He & Hu (2011) asymmetric two-point wild bootstrap for heteroskedastic i.i.d. data.
    WildFengHeHu,
    /// Hagemann (2017) wild cluster gradient bootstrap via linearly perturbed Frisch–Newton LP.
    WildClusterHagemann {
        /// Cluster multiplier distribution `W_g`.
        weights: WildWeightType,
    },
}

/// Configuration for bootstrap quantile and quantile-process inference.
#[derive(Debug, Clone, PartialEq)]
pub struct BootstrapConfig {
    /// Resampling method (default: [`BootstrapMethod::PairedXy`]).
    pub method: BootstrapMethod,
    /// Number of bootstrap replications `B` (default: `200`).
    pub n_reps: usize,
    /// Deterministic PRNG master seed (default: `42`).
    pub seed: u64,
    /// Optional worker thread count for `std::thread::scope` (`None` uses available parallelism).
    pub n_threads: Option<usize>,
    /// Apply small-sample cluster DOF correction (`G / (G - 1)`) and Student-`t` intervals
    /// (default: `true`).
    pub small_sample_dof: bool,
    /// Underlying Frisch–Newton solver configuration for each bootstrap draw.
    pub solver: SolverConfig,
    /// Nominal significance level `alpha` for confidence intervals and uniform bands (default: `0.05`).
    pub alpha: f64,
    /// Report robust IQR-based standard error `IQR* / 1.3489795` instead of sample SD for
    /// confidence intervals and studentized uniform bands (default: `false`).
    pub use_iqr_scale: bool,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            method: BootstrapMethod::PairedXy,
            n_reps: 200,
            seed: 42,
            n_threads: None,
            small_sample_dof: true,
            solver: SolverConfig::default(),
            alpha: 0.05,
            use_iqr_scale: false,
        }
    }
}

impl BootstrapConfig {
    /// Validates bootstrap configuration parameters.
    pub fn validate(&self) -> QregResult<()> {
        self.solver.validate()?;
        if self.n_reps < 2 {
            return Err(QregError::InvalidParameter {
                name: "n_reps",
                reason: format!("bootstrap requires n_reps >= 2, got {}", self.n_reps),
            });
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(QregError::InvalidParameter {
                name: "alpha",
                reason: format!("alpha must be finite and in (0, 1), got {}", self.alpha),
            });
        }
        Ok(())
    }
}

/// Pointwise inference table for a single quantile fit at `tau`.
#[derive(Debug, Clone, PartialEq)]
pub struct InferenceResult {
    /// Target quantile level `tau`.
    pub tau: f64,
    /// Point estimates `beta_hat(tau)` of length `p`.
    pub coefficients: Vec<f64>,
    /// Standard errors of length `p`.
    pub std_errors: Vec<f64>,
    /// Estimated covariance matrix (`p x p`).
    pub cov_matrix: Matrix,
    /// Test statistics `beta_hat_j / se_j` of length `p`.
    pub t_stats: Vec<f64>,
    /// Two-sided `p`-values of length `p`.
    pub p_values: Vec<f64>,
    /// Lower pointwise `(1 - alpha)` confidence bounds of length `p`.
    pub ci_lower: Vec<f64>,
    /// Upper pointwise `(1 - alpha)` confidence bounds of length `p`.
    pub ci_upper: Vec<f64>,
    /// Nominal significance level `alpha`.
    pub alpha: f64,
    /// Effective degrees of freedom (`None` for purely asymptotic normal inference).
    pub dof: Option<f64>,
    /// Residual-scale bandwidth `c_n` (present for Powell kernel sandwich).
    pub bandwidth: Option<f64>,
    /// Number of clusters `G` (present for clustered estimators).
    pub n_clusters: Option<usize>,
    /// Human-readable label of the inference method used.
    pub method_label: String,
}

/// Process-wide bootstrap inference including pointwise SEs and simultaneous uniform bands.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessInferenceResult {
    /// Quantile grid `taus` of length `K`.
    pub taus: Vec<f64>,
    /// Pointwise inference results for each `tau_k` (length `K`).
    pub pointwise: Vec<InferenceResult>,
    /// Simultaneous `(1 - alpha)` uniform confidence band across `tau in T`.
    pub uniform_band: Option<UniformBand>,
    /// Number of valid bootstrap replications aggregated.
    pub bootstrap_draws_used: usize,
    /// Number of failed or dual-infeasible bootstrap replications skipped.
    pub failed_draws: usize,
}

#[inline]
pub(crate) fn two_sided_normal_pvalue(z: f64) -> f64 {
    erfc(z.abs() * FRAC_1_SQRT_2)
}

#[inline]
fn eval_kernel(z: f64, kernel: KernelType) -> f64 {
    match kernel {
        KernelType::Uniform => {
            if z.abs() <= 1.0 {
                0.5
            } else {
                0.0
            }
        }
        KernelType::Epanechnikov => {
            let az = z.abs();
            if az <= 1.0 {
                0.75 * (1.0 - z * z)
            } else {
                0.0
            }
        }
        KernelType::Gaussian => normal_pdf(z),
        KernelType::Triangular => {
            let az = z.abs();
            if az <= 1.0 {
                1.0 - az
            } else {
                0.0
            }
        }
    }
}

/// Computes the residual-scale Powell (1991) kernel bandwidth `c_n` from residuals `u_hat`.
pub fn powell_bandwidth(
    residuals: &[f64],
    tau: f64,
    kernel: KernelType,
    rule: BandwidthRule,
    alpha: f64,
) -> QregResult<f64> {
    if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
        return Err(QregError::InvalidQuantile { tau });
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(QregError::InvalidParameter {
            name: "alpha",
            reason: format!("alpha must be finite and in (0, 1), got {alpha}"),
        });
    }
    if let BandwidthRule::Manual(bw) = rule {
        if !bw.is_finite() || bw <= 0.0 {
            return Err(QregError::InvalidParameter {
                name: "bandwidth",
                reason: format!("manual bandwidth must be finite and > 0, got {bw}"),
            });
        }
        return Ok(bw);
    }

    let n = residuals.len();
    if n < 2 {
        return Err(QregError::InsufficientObservations { n, p: 1 });
    }
    let (_, var) = welford_mean_var(residuals)?;
    let sd = var.max(0.0).sqrt();
    let mut r_buf = residuals.to_vec();
    let (q25, q75) = sample_quantile_pair_in_place(&mut r_buf, 0.25, 0.75)?;
    let iqr_sd = (q75 - q25) / IQR_TO_SD;
    let s_hat = if iqr_sd > 0.0 { sd.min(iqr_sd) } else { sd };

    if !s_hat.is_finite() || s_hat <= 0.0 {
        return Err(QregError::SingularMatrix {
            context: "powell_bandwidth (degenerate zero residual dispersion)",
        });
    }

    let nf = n as f64;
    let c_n = match rule {
        BandwidthRule::HallSheather => {
            let z_tau = normal_inv_cdf(tau)?;
            let phi_tau = normal_pdf(z_tau);
            let z_alpha = normal_inv_cdf(1.0 - 0.5 * alpha)?;
            let mut h = nf.powf(-1.0 / 3.0)
                * z_alpha.powf(2.0 / 3.0)
                * ((1.5 * phi_tau * phi_tau) / (2.0 * z_tau * z_tau + 1.0)).powf(1.0 / 3.0);
            let max_h = 0.99 * tau.min(1.0 - tau);
            while h >= max_h || tau - h <= 0.0 || tau + h >= 1.0 {
                h *= 0.5;
            }
            s_hat * (normal_inv_cdf(tau + h)? - normal_inv_cdf(tau - h)?)
        }
        BandwidthRule::Bofinger => {
            let z_tau = normal_inv_cdf(tau)?;
            let phi_tau = normal_pdf(z_tau);
            let denom = 2.0 * z_tau * z_tau + 1.0;
            let mut h = nf.powf(-0.2) * ((4.5 * phi_tau.powi(4)) / (denom * denom)).powf(0.2);
            let max_h = 0.99 * tau.min(1.0 - tau);
            while h >= max_h || tau - h <= 0.0 || tau + h >= 1.0 {
                h *= 0.5;
            }
            s_hat * (normal_inv_cdf(tau + h)? - normal_inv_cdf(tau - h)?)
        }
        BandwidthRule::Silverman => {
            let kappa = match kernel {
                KernelType::Gaussian => 1.06,
                KernelType::Uniform => 1.06 * 3.0_f64.sqrt(),
                KernelType::Epanechnikov => 1.06 * 5.0_f64.sqrt(),
                KernelType::Triangular => 1.06 * 6.0_f64.sqrt(),
            };
            kappa * s_hat * nf.powf(-0.2)
        }
        BandwidthRule::Manual(bw) => bw,
    };

    if !c_n.is_finite() || c_n <= 0.0 {
        return Err(QregError::SingularMatrix {
            context: "powell_bandwidth (non-positive bandwidth)",
        });
    }
    Ok(c_n)
}

/// Maps arbitrary cluster identifiers deterministically to `0..G` and returns `(G, members)`.
pub(crate) fn index_clusters(cluster_ids: &[usize]) -> QregResult<(usize, Vec<Vec<usize>>)> {
    let mut mapping: BTreeMap<usize, usize> = BTreeMap::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (obs_idx, &cid) in cluster_ids.iter().enumerate() {
        if let Some(&g_idx) = mapping.get(&cid) {
            members[g_idx].push(obs_idx);
        } else {
            let new_idx = members.len();
            mapping.insert(cid, new_idx);
            members.push(vec![obs_idx]);
        }
    }
    let g_count = members.len();
    if g_count < 2 {
        return Err(QregError::InsufficientClusters {
            clusters: g_count,
            min_required: 2,
        });
    }
    Ok((g_count, members))
}

/// Computes cluster score vectors flattened into a contiguous `G * p` row-major buffer,
/// where row `g` holds `S_g(tau) = sum_{i in C_g} w_i a_i(tau) x_i`.
///
/// Uses the exact KKT optimal dual subgradient `a_i(tau) = d_i(tau) - (1 - tau) in [tau - 1, tau]`
/// from `fit.dual_solution` when available (which equals `psi_tau(u_i) = tau - 1{u_i < 0}`
/// everywhere off the LP basis and satisfies `sum_g S_g(tau) = 0` identically, eliminating
/// 1-ULP sign-flip discontinuities at the `p` exact basic zero residuals).
pub(crate) fn cluster_score_vectors(
    fit: &QregFit,
    x: &Matrix,
    weights: Option<&[f64]>,
    members: &[Vec<usize>],
) -> QregResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let g_count = members.len();
    let x_data = x.as_slice();
    let mut scores = vec![0.0_f64; g_count * p];
    let mut comp = vec![0.0_f64; p];
    let tau = fit.tau;
    let one_minus_tau = 1.0 - tau;
    let tau_minus_one = tau - 1.0;

    let use_dual = fit.dual_solution.len() == n
        && fit
            .dual_solution
            .iter()
            .all(|&d| d.is_finite() && (-1e-6..=1.0 + 1e-6).contains(&d));

    for (g_idx, group_obs) in members.iter().enumerate() {
        let s_g = &mut scores[g_idx * p..(g_idx + 1) * p];
        comp.fill(0.0);
        for &i in group_obs {
            let wi = match weights {
                Some(w) => w[i],
                None => 1.0,
            };
            let psi = if use_dual {
                fit.dual_solution[i].clamp(0.0, 1.0) - one_minus_tau
            } else if fit.residuals[i] < 0.0 {
                tau_minus_one
            } else {
                tau
            };
            let factor = wi * psi;
            let row = &x_data[i * p..(i + 1) * p];
            for j in 0..p {
                let term = factor * row[j];
                let y = term - comp[j];
                let t = s_g[j] + y;
                comp[j] = (t - s_g[j]) - y;
                s_g[j] = t;
            }
        }
    }
    Ok(scores)
}

/// Validates that optional observation weights have length `n` and strictly positive finite values.
fn validate_weights(context: &'static str, weights: Option<&[f64]>, n: usize) -> QregResult<()> {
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
    Ok(())
}

/// Computes `A_n(tau)^{-1}` and bandwidth `c_n` for Powell (1991) sandwich inference.
pub(crate) fn powell_bread_inverse(
    fit: &QregFit,
    x: &Matrix,
    weights: Option<&[f64]>,
    config: &PowellConfig,
) -> QregResult<(Matrix, f64)> {
    let n = x.nrows();
    if fit.residuals.len() != n {
        return Err(QregError::DimensionMismatch {
            context: "powell_bread_inverse (residuals vs X rows)",
            expected: n,
            got: fit.residuals.len(),
        });
    }
    validate_weights("powell_bread_inverse (weights vs X rows)", weights, n)?;
    let c_n = powell_bandwidth(
        &fit.residuals,
        fit.tau,
        config.kernel,
        config.bandwidth_rule,
        config.alpha,
    )?;

    let inv_cn = 1.0 / c_n;
    let mut kw = Vec::with_capacity(n);
    for i in 0..n {
        let wi = match weights {
            Some(w) => w[i],
            None => 1.0,
        };
        let k_val = eval_kernel(fit.residuals[i] * inv_cn, config.kernel);
        kw.push(wi * k_val * inv_cn);
    }
    let a_n = xt_w_x(x, &kw)?;
    let a_inv = match CholeskyFactor::decompose(&a_n, false).and_then(|c| c.inverse()) {
        Ok(inv) => inv,
        Err(_) => LdltFactor::decompose(&a_n)
            .and_then(|l| l.inverse())
            .map_err(|_| QregError::SingularMatrix {
                context: "powell_covariance (singular Hessian bread A_n)",
            })?,
    };
    Ok((a_inv, c_n))
}

struct InferenceMeta {
    alpha: f64,
    dof: Option<f64>,
    bandwidth: Option<f64>,
    n_clusters: Option<usize>,
    method_label: String,
}

fn build_inference_result(
    tau: f64,
    coefficients: Vec<f64>,
    cov_matrix: Matrix,
    std_errors_override: Option<Vec<f64>>,
    meta: InferenceMeta,
) -> QregResult<InferenceResult> {
    let InferenceMeta {
        alpha,
        dof,
        bandwidth,
        n_clusters,
        method_label,
    } = meta;
    let p = coefficients.len();
    let crit = match dof {
        Some(df) => student_t_inv_cdf(1.0 - 0.5 * alpha, df)?,
        None => normal_inv_cdf(1.0 - 0.5 * alpha)?,
    };

    let mut std_errors = Vec::with_capacity(p);
    let mut t_stats = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut ci_lower = Vec::with_capacity(p);
    let mut ci_upper = Vec::with_capacity(p);

    for j in 0..p {
        let se = match std_errors_override {
            Some(ref ov) => ov[j].max(0.0),
            None => cov_matrix.get(j, j).unwrap_or(0.0).max(0.0).sqrt(),
        };
        let b = coefficients[j];
        let t = if se > 0.0 { b / se } else { 0.0 };
        let pv = match dof {
            Some(df) => student_t_two_sided_pvalue(t, df)?,
            None => two_sided_normal_pvalue(t),
        };
        std_errors.push(se);
        t_stats.push(t);
        p_values.push(pv);
        ci_lower.push(b - crit * se);
        ci_upper.push(b + crit * se);
    }

    Ok(InferenceResult {
        tau,
        coefficients,
        std_errors,
        cov_matrix,
        t_stats,
        p_values,
        ci_lower,
        ci_upper,
        alpha,
        dof,
        bandwidth,
        n_clusters,
        method_label,
    })
}

/// Reusable precomputed design-matrix Gram matrices and cluster index shared across
/// multiple quantile inference calls (Powell HC, Powell Cluster, IID, IQ, Wald) on the
/// same sample `(X, weights, cluster_ids)`.
#[derive(Debug, Clone)]
pub struct InferenceCache {
    n_obs: usize,
    n_params: usize,
    xtx_w2: Matrix,
    xtx_inv_iid: Matrix,
    cluster_info: Option<(usize, Vec<Vec<usize>>)>,
}

impl InferenceCache {
    /// Builds cached `X^T W^2 X`, the IID covariance base matrix, and optional cluster indexing
    /// once for repeated inference calls on `(x, weights, cluster_ids)`.
    pub fn new(
        x: &Matrix,
        weights: Option<&[f64]>,
        cluster_ids: Option<&[usize]>,
    ) -> QregResult<Self> {
        let n = x.nrows();
        let p = x.ncols();
        if p == 0 || n <= p {
            return Err(QregError::InsufficientObservations { n, p });
        }
        validate_weights("InferenceCache::new (weights vs X)", weights, n)?;
        let cluster_info = match cluster_ids {
            Some(cl) => {
                if cl.len() != n {
                    return Err(QregError::DimensionMismatch {
                        context: "InferenceCache::new (cluster_ids)",
                        expected: n,
                        got: cl.len(),
                    });
                }
                Some(index_clusters(cl)?)
            }
            None => None,
        };
        let (xtx_w2, xtx_inv_iid) = match weights {
            None => {
                let ones = vec![1.0_f64; n];
                let xtx = xt_w_x(x, &ones)?;
                let inv = match CholeskyFactor::decompose(&xtx, false).and_then(|c| c.inverse()) {
                    Ok(m) => m,
                    Err(_) => LdltFactor::decompose(&xtx)?.inverse()?,
                };
                (xtx, inv)
            }
            Some(w) => {
                let xtwx = xt_w_x(x, w)?;
                let xtwx_inv =
                    match CholeskyFactor::decompose(&xtwx, false).and_then(|c| c.inverse()) {
                        Ok(m) => m,
                        Err(_) => LdltFactor::decompose(&xtwx)?.inverse()?,
                    };
                let w_sq: Vec<f64> = w.iter().map(|&wi| wi * wi).collect();
                let meat = xt_w_x(x, &w_sq)?;
                let iid_base = xtwx_inv.mat_mul(&meat)?.mat_mul(&xtwx_inv)?;
                (meat, iid_base)
            }
        };
        Ok(Self {
            n_obs: n,
            n_params: p,
            xtx_w2,
            xtx_inv_iid,
            cluster_info,
        })
    }

    /// Computes Powell (1991) HC and optional cluster-robust inference simultaneously from a
    /// single shared bread inversion `A_n(tau)^{-1}` and cached `X^T W^2 X` / cluster index.
    pub fn powell_hc_and_cluster(
        &self,
        fit: &QregFit,
        x: &Matrix,
        weights: Option<&[f64]>,
        config: &PowellConfig,
    ) -> QregResult<(InferenceResult, Option<InferenceResult>)> {
        config.validate()?;
        let n = self.n_obs;
        let p = self.n_params;
        if x.nrows() != n || x.ncols() != p || fit.coefficients.len() != p {
            return Err(QregError::DimensionMismatch {
                context: "InferenceCache::powell_hc_and_cluster",
                expected: p,
                got: fit.coefficients.len(),
            });
        }
        let (a_inv, c_n) = powell_bread_inverse(fit, x, weights, config)?;

        let raw_hc = a_inv.mat_mul(&self.xtx_w2)?.mat_mul(&a_inv)?;
        let c_dof_hc = if config.small_sample_dof {
            (n as f64) / ((n - p) as f64)
        } else {
            1.0
        };
        let hc_cov = scale_symmetrize(&raw_hc, c_dof_hc * fit.tau * (1.0 - fit.tau))?;
        let hc_dof = config.small_sample_dof.then_some((n - p) as f64);
        let hc_res = build_inference_result(
            fit.tau,
            fit.coefficients.clone(),
            hc_cov,
            None,
            InferenceMeta {
                alpha: config.alpha,
                dof: hc_dof,
                bandwidth: Some(c_n),
                n_clusters: None,
                method_label: format!("Powell ({:?}, {:?})", config.kernel, config.bandwidth_rule),
            },
        )?;

        let cl_res = if let Some((g_count, ref members)) = self.cluster_info {
            let scores = cluster_score_vectors(fit, x, weights, members)?;
            let mut meat = vec![0.0_f64; p * p];
            for g_idx in 0..g_count {
                let s_g = &scores[g_idx * p..(g_idx + 1) * p];
                for i in 0..p {
                    let si = s_g[i];
                    for j in i..p {
                        meat[i * p + j] += si * s_g[j];
                    }
                }
            }
            for i in 0..p {
                for j in (i + 1)..p {
                    meat[j * p + i] = meat[i * p + j];
                }
            }
            let meat_mat = Matrix::from_raw_trusted(p, p, meat);
            let raw_cl = a_inv.mat_mul(&meat_mat)?.mat_mul(&a_inv)?;
            let c_dof_cl = if config.small_sample_dof {
                ((g_count as f64) / ((g_count - 1) as f64)) * (((n - 1) as f64) / ((n - p) as f64))
            } else {
                1.0
            };
            let cl_cov = scale_symmetrize(&raw_cl, c_dof_cl)?;
            let cl_dof = config.small_sample_dof.then_some((g_count - 1) as f64);
            Some(build_inference_result(
                fit.tau,
                fit.coefficients.clone(),
                cl_cov,
                None,
                InferenceMeta {
                    alpha: config.alpha,
                    dof: cl_dof,
                    bandwidth: Some(c_n),
                    n_clusters: Some(g_count),
                    method_label: format!(
                        "Powell-Cluster ({:?}, {:?})",
                        config.kernel, config.bandwidth_rule
                    ),
                },
            )?)
        } else {
            None
        };

        Ok((hc_res, cl_res))
    }

    /// Computes analytic IID sparsity inference reusing the cached `(X^T W X)^{-1} (X^T W^2 X) (X^T W X)^{-1}` matrix.
    pub fn iid_covariance_cached(
        &self,
        fit: &QregFit,
        x: &Matrix,
        weights: Option<&[f64]>,
        config: &IidConfig,
    ) -> QregResult<InferenceResult> {
        iid_covariance_core(fit, x, weights, config, Some(&self.xtx_inv_iid))
    }
}

/// Computes the Powell (1991) kernel sandwich covariance matrix and inference table
/// (heteroskedastic or cluster-robust if `config.cluster_ids` is `Some`).
pub fn powell_covariance(
    fit: &QregFit,
    x: &Matrix,
    weights: Option<&[f64]>,
    config: &PowellConfig,
) -> QregResult<InferenceResult> {
    config.validate()?;
    let n = x.nrows();
    let p = x.ncols();
    if n <= p {
        return Err(QregError::InsufficientObservations { n, p });
    }
    if fit.coefficients.len() != p {
        return Err(QregError::DimensionMismatch {
            context: "powell_covariance (coefficients vs X cols)",
            expected: p,
            got: fit.coefficients.len(),
        });
    }

    let (a_inv, c_n) = powell_bread_inverse(fit, x, weights, config)?;

    let (cov_matrix, dof, n_clusters, label) = if let Some(ref cl_ids) = config.cluster_ids {
        if cl_ids.len() != n {
            return Err(QregError::DimensionMismatch {
                context: "powell_covariance (cluster_ids)",
                expected: n,
                got: cl_ids.len(),
            });
        }
        let (g_count, members) = index_clusters(cl_ids)?;
        let scores = cluster_score_vectors(fit, x, weights, &members)?;
        let mut meat = vec![0.0_f64; p * p];
        for g_idx in 0..g_count {
            let s_g = &scores[g_idx * p..(g_idx + 1) * p];
            for i in 0..p {
                let si = s_g[i];
                for j in i..p {
                    meat[i * p + j] += si * s_g[j];
                }
            }
        }
        for i in 0..p {
            for j in (i + 1)..p {
                meat[j * p + i] = meat[i * p + j];
            }
        }
        let meat_mat = Matrix::new(p, p, meat)?;
        let raw = a_inv.mat_mul(&meat_mat)?.mat_mul(&a_inv)?;
        let c_dof = if config.small_sample_dof {
            ((g_count as f64) / ((g_count - 1) as f64)) * (((n - 1) as f64) / ((n - p) as f64))
        } else {
            1.0
        };
        let cov = scale_symmetrize(&raw, c_dof)?;
        let dof_opt = if config.small_sample_dof {
            Some((g_count - 1) as f64)
        } else {
            None
        };
        (
            cov,
            dof_opt,
            Some(g_count),
            format!(
                "Powell-Cluster ({:?}, {:?})",
                config.kernel, config.bandwidth_rule
            ),
        )
    } else {
        let w_sq: Vec<f64> = match weights {
            Some(w) => w.iter().map(|&wi| wi * wi).collect(),
            None => vec![1.0_f64; n],
        };
        let j_mat = xt_w_x(x, &w_sq)?;
        let raw = a_inv.mat_mul(&j_mat)?.mat_mul(&a_inv)?;
        let c_dof = if config.small_sample_dof {
            (n as f64) / ((n - p) as f64)
        } else {
            1.0
        };
        let scale = c_dof * fit.tau * (1.0 - fit.tau);
        let cov = scale_symmetrize(&raw, scale)?;
        let dof_opt = if config.small_sample_dof {
            Some((n - p) as f64)
        } else {
            None
        };
        (
            cov,
            dof_opt,
            None,
            format!("Powell ({:?}, {:?})", config.kernel, config.bandwidth_rule),
        )
    };

    build_inference_result(
        fit.tau,
        fit.coefficients.clone(),
        cov_matrix,
        None,
        InferenceMeta {
            alpha: config.alpha,
            dof,
            bandwidth: Some(c_n),
            n_clusters,
            method_label: label,
        },
    )
}

fn scale_symmetrize(m: &Matrix, factor: f64) -> QregResult<Matrix> {
    let p = m.nrows();
    let s = m.as_slice();
    let mut out = vec![0.0_f64; p * p];
    for i in 0..p {
        for j in i..p {
            let avg = 0.5 * factor * (s[i * p + j] + s[j * p + i]);
            out[i * p + j] = avg;
            out[j * p + i] = avg;
        }
    }
    Matrix::new(p, p, out)
}

fn draw_wild_weight(rng: &mut Rng, wt: WildWeightType) -> f64 {
    match wt {
        WildWeightType::Rademacher => rng.next_rademacher(),
        WildWeightType::Mammen => rng.next_mammen(),
        WildWeightType::StandardNormal => rng.next_standard_normal(),
    }
}

/// Populates caller-provided flat buffers `(y_sub, x_sub, w_sub)` with only active rows
/// (`mult > 0`), returning the active row count `n_sub` with zero extra allocations after warmup.
pub(crate) fn compact_weighted_subset_into(
    y: &[f64],
    x: &Matrix,
    weights: Option<&[f64]>,
    multiplicities: &[usize],
    y_sub: &mut Vec<f64>,
    x_sub: &mut Vec<f64>,
    w_sub: &mut Vec<f64>,
) -> usize {
    let p = x.ncols();
    let x_data = x.as_slice();
    y_sub.clear();
    x_sub.clear();
    w_sub.clear();
    if let Some(w) = weights {
        for (i, &mult) in multiplicities.iter().enumerate() {
            if mult == 0 {
                continue;
            }
            y_sub.push(y[i]);
            x_sub.extend_from_slice(&x_data[i * p..(i + 1) * p]);
            w_sub.push((mult as f64) * w[i]);
        }
    } else {
        for (i, &mult) in multiplicities.iter().enumerate() {
            if mult == 0 {
                continue;
            }
            y_sub.push(y[i]);
            x_sub.extend_from_slice(&x_data[i * p..(i + 1) * p]);
            w_sub.push(mult as f64);
        }
    }
    y_sub.len()
}

fn welford_covariance_matrix_flat(
    draws_flat: &[f64],
    b_ok: usize,
    p: usize,
    c_dof: f64,
) -> QregResult<Matrix> {
    if b_ok < 2 {
        return Err(QregError::InsufficientObservations { n: b_ok, p });
    }
    let mut mean = vec![0.0_f64; p];
    let mut m2 = vec![0.0_f64; p * p];
    let mut delta = vec![0.0_f64; p];
    let mut delta2 = vec![0.0_f64; p];

    for idx in 0..b_ok {
        let draw = &draws_flat[idx * p..(idx + 1) * p];
        let nf = (idx + 1) as f64;
        for j in 0..p {
            delta[j] = draw[j] - mean[j];
            mean[j] += delta[j] / nf;
            delta2[j] = draw[j] - mean[j];
        }
        for i in 0..p {
            let di = delta[i];
            for j in i..p {
                m2[i * p + j] += di * delta2[j];
            }
        }
    }

    let denom = (b_ok - 1) as f64;
    let scale = c_dof / denom;
    let mut cov = vec![0.0_f64; p * p];
    for i in 0..p {
        for j in i..p {
            let v = m2[i * p + j] * scale;
            cov[i * p + j] = v;
            cov[j * p + i] = v;
        }
    }
    Matrix::new(p, p, cov)
}

fn iqr_std_errors_flat(
    draws_flat: &[f64],
    b_ok: usize,
    p: usize,
    c_dof_sqrt: f64,
) -> QregResult<Vec<f64>> {
    let mut col = Vec::with_capacity(b_ok);
    let mut out = Vec::with_capacity(p);
    for j in 0..p {
        col.clear();
        for idx in 0..b_ok {
            col.push(draws_flat[idx * p + j]);
        }
        let q75 = sample_quantile(&col, 0.75)?;
        let q25 = sample_quantile(&col, 0.25)?;
        out.push(c_dof_sqrt * (q75 - q25) / IQR_TO_SD);
    }
    Ok(out)
}

fn validate_bootstrap_inputs(
    y: &[f64],
    x: &Matrix,
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &BootstrapConfig,
) -> QregResult<Option<(usize, Vec<Vec<usize>>)>> {
    config.validate()?;
    let n = y.len();
    let p = x.ncols();
    if p == 0 || n <= p {
        return Err(QregError::InsufficientObservations { n, p });
    }
    if x.nrows() != n {
        return Err(QregError::DimensionMismatch {
            context: "bootstrap (X rows vs y)",
            expected: n,
            got: x.nrows(),
        });
    }
    validate_weights("bootstrap (weights vs y)", weights, n)?;
    let needs_clusters = matches!(
        config.method,
        BootstrapMethod::PairedCluster | BootstrapMethod::WildClusterHagemann { .. }
    );
    if needs_clusters {
        let cl = clusters.ok_or(QregError::InvalidParameter {
            name: "clusters",
            reason: format!("bootstrap method {:?} requires cluster IDs", config.method),
        })?;
        if cl.len() != n {
            return Err(QregError::DimensionMismatch {
                context: "bootstrap (clusters vs y)",
                expected: n,
                got: cl.len(),
            });
        }
        Ok(Some(index_clusters(cl)?))
    } else {
        Ok(None)
    }
}

/// Computes single-quantile bootstrap covariance and standard errors in parallel via
/// `std::thread::scope`.
pub fn bootstrap_quantile(
    fit: &QregFit,
    y: &[f64],
    x: &Matrix,
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &BootstrapConfig,
) -> QregResult<InferenceResult> {
    let cluster_info = validate_bootstrap_inputs(y, x, weights, clusters, config)?;
    let n = y.len();
    let p = x.ncols();
    if fit.coefficients.len() != p || fit.residuals.len() != n {
        return Err(QregError::DimensionMismatch {
            context: "bootstrap_quantile (fit vs data)",
            expected: n,
            got: fit.residuals.len(),
        });
    }

    let cluster_scores =
        if let (BootstrapMethod::WildClusterHagemann { .. }, Some((_, ref members))) =
            (config.method, &cluster_info)
        {
            Some(cluster_score_vectors(fit, x, weights, members)?)
        } else {
            None
        };

    let b_reps = config.n_reps;
    let master_rng = Rng::seed_from_u64(config.seed);
    let n_threads = resolve_thread_count(config.n_threads, b_reps);
    let next_b = AtomicUsize::new(0);
    let failed_count = AtomicUsize::new(0);
    let mut slots: Vec<Option<Vec<f64>>> = vec![None; b_reps];

    // Precompute |u_hat| once for WildFengHeHu
    let abs_resid: Vec<f64> = if matches!(config.method, BootstrapMethod::WildFengHeHu) {
        fit.residuals.iter().map(|&r| r.abs()).collect()
    } else {
        Vec::new()
    };

    struct BootScratch {
        mult: Vec<usize>,
        obs_mult: Vec<usize>,
        y_sub: Vec<f64>,
        x_sub: Vec<f64>,
        w_sub: Vec<f64>,
        y_star: Vec<f64>,
        gamma: Vec<f64>,
    }

    impl BootScratch {
        fn new(n: usize, p: usize, method: BootstrapMethod, g_count: usize) -> Self {
            match method {
                BootstrapMethod::PairedXy => Self {
                    mult: vec![0_usize; n],
                    obs_mult: Vec::new(),
                    y_sub: Vec::with_capacity(n),
                    x_sub: Vec::with_capacity(n * p),
                    w_sub: Vec::with_capacity(n),
                    y_star: Vec::new(),
                    gamma: Vec::new(),
                },
                BootstrapMethod::PairedCluster => Self {
                    mult: vec![0_usize; g_count],
                    obs_mult: vec![0_usize; n],
                    y_sub: Vec::with_capacity(n),
                    x_sub: Vec::with_capacity(n * p),
                    w_sub: Vec::with_capacity(n),
                    y_star: Vec::new(),
                    gamma: Vec::new(),
                },
                BootstrapMethod::WildFengHeHu => Self {
                    mult: Vec::new(),
                    obs_mult: Vec::new(),
                    y_sub: Vec::new(),
                    x_sub: Vec::new(),
                    w_sub: Vec::new(),
                    y_star: Vec::with_capacity(n),
                    gamma: Vec::new(),
                },
                BootstrapMethod::WildClusterHagemann { .. } => Self {
                    mult: Vec::new(),
                    obs_mult: Vec::new(),
                    y_sub: Vec::new(),
                    x_sub: Vec::new(),
                    w_sub: Vec::new(),
                    y_star: Vec::new(),
                    gamma: vec![0.0_f64; p],
                },
            }
        }
    }

    let g_count_val = cluster_info.as_ref().map(|(g, _)| *g).unwrap_or(0);
    let run_one = |b: usize, sc: &mut BootScratch| -> Option<Vec<f64>> {
        let mut rng = master_rng.split_stream(b as u64);
        match config.method {
            BootstrapMethod::PairedXy => {
                rng.sample_multinomial_counts_into(n, &mut sc.mult).ok()?;
                let n_sub = compact_weighted_subset_into(
                    y,
                    x,
                    weights,
                    &sc.mult,
                    &mut sc.y_sub,
                    &mut sc.x_sub,
                    &mut sc.w_sub,
                );
                if n_sub <= p {
                    return None;
                }
                let x_buf = std::mem::take(&mut sc.x_sub);
                let xs = Matrix::new(n_sub, p, x_buf).ok()?;
                let res = fit_quantile(&sc.y_sub, &xs, fit.tau, Some(&sc.w_sub), &config.solver)
                    .map(|f| f.coefficients)
                    .ok();
                sc.x_sub = xs.into_data();
                res
            }
            BootstrapMethod::PairedCluster => {
                let (g_count, ref members) = *cluster_info.as_ref()?;
                rng.sample_multinomial_counts_into(g_count, &mut sc.mult)
                    .ok()?;
                sc.obs_mult.fill(0);
                for (g_idx, &cnt) in sc.mult.iter().enumerate() {
                    if cnt == 0 {
                        continue;
                    }
                    for &obs in &members[g_idx] {
                        sc.obs_mult[obs] = cnt;
                    }
                }
                let n_sub = compact_weighted_subset_into(
                    y,
                    x,
                    weights,
                    &sc.obs_mult,
                    &mut sc.y_sub,
                    &mut sc.x_sub,
                    &mut sc.w_sub,
                );
                if n_sub <= p {
                    return None;
                }
                let x_buf = std::mem::take(&mut sc.x_sub);
                let xs = Matrix::new(n_sub, p, x_buf).ok()?;
                let res = fit_quantile(&sc.y_sub, &xs, fit.tau, Some(&sc.w_sub), &config.solver)
                    .map(|f| f.coefficients)
                    .ok();
                sc.x_sub = xs.into_data();
                res
            }
            BootstrapMethod::WildFengHeHu => {
                sc.y_star.clear();
                for (&fv, &ar) in fit.fitted_values.iter().zip(abs_resid.iter()) {
                    let w_i = rng.next_feng_he_hu(fit.tau).ok()?;
                    sc.y_star.push(fv + w_i * ar);
                }
                fit_quantile(&sc.y_star, x, fit.tau, weights, &config.solver)
                    .map(|f| f.coefficients)
                    .ok()
            }
            BootstrapMethod::WildClusterHagemann { weights: wt } => {
                let (g_count, _) = *cluster_info.as_ref()?;
                let scores = cluster_scores.as_ref()?;
                let kappa = if config.small_sample_dof {
                    ((g_count as f64) / ((g_count - 1) as f64)).sqrt()
                } else {
                    1.0
                };
                sc.gamma.fill(0.0);
                for g_idx in 0..g_count {
                    let wg = kappa * draw_wild_weight(&mut rng, wt);
                    let s_g = &scores[g_idx * p..(g_idx + 1) * p];
                    for (dst, &sg_j) in sc.gamma.iter_mut().zip(s_g.iter()) {
                        *dst += wg * sg_j;
                    }
                }
                fit_quantile_perturbed(y, x, fit.tau, weights, &sc.gamma, &config.solver)
                    .map(|f| f.coefficients)
                    .ok()
            }
        }
    };

    if n_threads == 1 {
        let mut sc = BootScratch::new(n, p, config.method, g_count_val);
        for (b, slot) in slots.iter_mut().enumerate() {
            match run_one(b, &mut sc) {
                Some(coef) => *slot = Some(coef),
                None => {
                    failed_count.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    } else {
        let worker_outputs = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let next_ref = &next_b;
                let failed_ref = &failed_count;
                handles.push(scope.spawn(move || {
                    let mut sc = BootScratch::new(n, p, config.method, g_count_val);
                    let mut local = Vec::new();
                    loop {
                        let b = next_ref.fetch_add(1, Ordering::Relaxed);
                        if b >= b_reps {
                            break;
                        }
                        match run_one(b, &mut sc) {
                            Some(coef) => local.push((b, coef)),
                            None => {
                                failed_ref.fetch_add(1, Ordering::Relaxed);
                            }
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
            for (b, coef) in local {
                slots[b] = Some(coef);
            }
        }
    }

    let mut draws_flat = Vec::with_capacity(b_reps * p);
    let mut b_ok = 0_usize;
    for coef in slots.into_iter().flatten() {
        draws_flat.extend_from_slice(&coef);
        b_ok += 1;
    }

    if b_ok < 2 {
        return Err(QregError::InfeasibleProblem {
            context: "bootstrap_quantile (fewer than 2 valid bootstrap draws)",
        });
    }

    let n_clusters = cluster_info.as_ref().map(|(g, _)| *g);
    let c_dof_boot = match (config.method, config.small_sample_dof, n_clusters) {
        (BootstrapMethod::PairedCluster, true, Some(g)) => (g as f64) / ((g - 1) as f64),
        _ => 1.0,
    };

    let cov_matrix = welford_covariance_matrix_flat(&draws_flat, b_ok, p, c_dof_boot)?;
    let se_override = if config.use_iqr_scale {
        Some(iqr_std_errors_flat(
            &draws_flat,
            b_ok,
            p,
            c_dof_boot.sqrt(),
        )?)
    } else {
        None
    };

    let dof = if config.small_sample_dof {
        match n_clusters {
            Some(g) => Some((g - 1) as f64),
            None => Some((n - p) as f64),
        }
    } else {
        None
    };

    let label = format!("Bootstrap-{:?} (B={b_ok})", config.method);
    build_inference_result(
        fit.tau,
        fit.coefficients.clone(),
        cov_matrix,
        se_override,
        InferenceMeta {
            alpha: config.alpha,
            dof,
            bandwidth: None,
            n_clusters,
            method_label: label,
        },
    )
}

/// Computes full quantile-process bootstrap inference (pointwise SEs + simultaneous uniform
/// confidence bands) using shared resampling/cluster weights across all `tau in T`.
pub fn bootstrap_quantile_process(
    process_fit: &QuantileProcessFit,
    y: &[f64],
    x: &Matrix,
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &BootstrapConfig,
) -> QregResult<ProcessInferenceResult> {
    let cluster_info = validate_bootstrap_inputs(y, x, weights, clusters, config)?;
    let n = y.len();
    let p = x.ncols();
    let k_len = process_fit.taus.len();
    if k_len == 0 || process_fit.fits.len() != k_len {
        return Err(QregError::InvalidQuantileGrid {
            reason: "process_fit has empty or mismatched fits".to_string(),
        });
    }

    // Precompute flattened per-quantile cluster score vectors (K x G*p) for Hagemann bootstrap
    let all_cluster_scores: Option<Vec<Vec<f64>>> =
        if let (BootstrapMethod::WildClusterHagemann { .. }, Some((_, ref members))) =
            (config.method, &cluster_info)
        {
            let mut per_tau = Vec::with_capacity(k_len);
            for fit in &process_fit.fits {
                per_tau.push(cluster_score_vectors(fit, x, weights, members)?);
            }
            Some(per_tau)
        } else {
            None
        };

    // Precompute |u_hat| for WildFengHeHu once across quantiles
    let all_abs_resid: Vec<Vec<f64>> = if matches!(config.method, BootstrapMethod::WildFengHeHu) {
        process_fit
            .fits
            .iter()
            .map(|f| f.residuals.iter().map(|&r| r.abs()).collect())
            .collect()
    } else {
        Vec::new()
    };

    let b_reps = config.n_reps;
    let master_rng = Rng::seed_from_u64(config.seed);
    let n_threads = resolve_thread_count(config.n_threads, b_reps);
    let next_b = AtomicUsize::new(0);
    let failed_count = AtomicUsize::new(0);
    // Each valid replication stores a single flat K * p buffer
    let mut slots: Vec<Option<Vec<f64>>> = vec![None; b_reps];

    struct ProcBootScratch {
        mult: Vec<usize>,
        obs_mult: Vec<usize>,
        y_sub: Vec<f64>,
        x_sub: Vec<f64>,
        w_sub: Vec<f64>,
        u_shared: Vec<f64>,
        y_star: Vec<f64>,
        wg: Vec<f64>,
        gamma: Vec<f64>,
    }

    impl ProcBootScratch {
        fn new(n: usize, p: usize, method: BootstrapMethod, g_count: usize) -> Self {
            match method {
                BootstrapMethod::PairedXy => Self {
                    mult: vec![0_usize; n],
                    obs_mult: Vec::new(),
                    y_sub: Vec::with_capacity(n),
                    x_sub: Vec::with_capacity(n * p),
                    w_sub: Vec::with_capacity(n),
                    u_shared: Vec::new(),
                    y_star: Vec::new(),
                    wg: Vec::new(),
                    gamma: Vec::new(),
                },
                BootstrapMethod::PairedCluster => Self {
                    mult: vec![0_usize; g_count],
                    obs_mult: vec![0_usize; n],
                    y_sub: Vec::with_capacity(n),
                    x_sub: Vec::with_capacity(n * p),
                    w_sub: Vec::with_capacity(n),
                    u_shared: Vec::new(),
                    y_star: Vec::new(),
                    wg: Vec::new(),
                    gamma: Vec::new(),
                },
                BootstrapMethod::WildFengHeHu => Self {
                    mult: Vec::new(),
                    obs_mult: Vec::new(),
                    y_sub: Vec::new(),
                    x_sub: Vec::new(),
                    w_sub: Vec::new(),
                    u_shared: Vec::with_capacity(n),
                    y_star: Vec::with_capacity(n),
                    wg: Vec::new(),
                    gamma: Vec::new(),
                },
                BootstrapMethod::WildClusterHagemann { .. } => Self {
                    mult: Vec::new(),
                    obs_mult: Vec::new(),
                    y_sub: Vec::new(),
                    x_sub: Vec::new(),
                    w_sub: Vec::new(),
                    u_shared: Vec::new(),
                    y_star: Vec::new(),
                    wg: Vec::with_capacity(g_count),
                    gamma: vec![0.0_f64; p],
                },
            }
        }
    }

    let g_count_val = cluster_info.as_ref().map(|(g, _)| *g).unwrap_or(0);
    let run_one_process = |b: usize, sc: &mut ProcBootScratch| -> Option<Vec<f64>> {
        let mut rng = master_rng.split_stream(b as u64);
        let mut rep_flat = Vec::with_capacity(k_len * p);

        match config.method {
            BootstrapMethod::PairedXy => {
                rng.sample_multinomial_counts_into(n, &mut sc.mult).ok()?;
                let n_sub = compact_weighted_subset_into(
                    y,
                    x,
                    weights,
                    &sc.mult,
                    &mut sc.y_sub,
                    &mut sc.x_sub,
                    &mut sc.w_sub,
                );
                if n_sub <= p {
                    return None;
                }
                let x_buf = std::mem::take(&mut sc.x_sub);
                let xs = Matrix::new(n_sub, p, x_buf).ok()?;
                let mut ok = true;
                for &tau in &process_fit.taus {
                    match fit_quantile(&sc.y_sub, &xs, tau, Some(&sc.w_sub), &config.solver) {
                        Ok(f) => rep_flat.extend_from_slice(&f.coefficients),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                sc.x_sub = xs.into_data();
                if !ok {
                    return None;
                }
            }
            BootstrapMethod::PairedCluster => {
                let (g_count, ref members) = *cluster_info.as_ref()?;
                rng.sample_multinomial_counts_into(g_count, &mut sc.mult)
                    .ok()?;
                sc.obs_mult.fill(0);
                for (g_idx, &cnt) in sc.mult.iter().enumerate() {
                    if cnt == 0 {
                        continue;
                    }
                    for &obs in &members[g_idx] {
                        sc.obs_mult[obs] = cnt;
                    }
                }
                let n_sub = compact_weighted_subset_into(
                    y,
                    x,
                    weights,
                    &sc.obs_mult,
                    &mut sc.y_sub,
                    &mut sc.x_sub,
                    &mut sc.w_sub,
                );
                if n_sub <= p {
                    return None;
                }
                let x_buf = std::mem::take(&mut sc.x_sub);
                let xs = Matrix::new(n_sub, p, x_buf).ok()?;
                let mut ok = true;
                for &tau in &process_fit.taus {
                    match fit_quantile(&sc.y_sub, &xs, tau, Some(&sc.w_sub), &config.solver) {
                        Ok(f) => rep_flat.extend_from_slice(&f.coefficients),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                sc.x_sub = xs.into_data();
                if !ok {
                    return None;
                }
            }
            BootstrapMethod::WildFengHeHu => {
                sc.u_shared.clear();
                for _ in 0..n {
                    sc.u_shared.push(rng.next_f64());
                }
                for (k_idx, fit) in process_fit.fits.iter().enumerate() {
                    let tau = fit.tau;
                    let neg_w = -2.0 * tau;
                    let pos_w = 2.0 * (1.0 - tau);
                    let abs_r = &all_abs_resid[k_idx];
                    sc.y_star.clear();
                    for (i, &u_i) in sc.u_shared.iter().enumerate() {
                        let wi = if u_i < tau { neg_w } else { pos_w };
                        sc.y_star.push(fit.fitted_values[i] + wi * abs_r[i]);
                    }
                    let f = fit_quantile(&sc.y_star, x, tau, weights, &config.solver).ok()?;
                    rep_flat.extend_from_slice(&f.coefficients);
                }
            }
            BootstrapMethod::WildClusterHagemann { weights: wt } => {
                let (g_count, _) = *cluster_info.as_ref()?;
                let all_scores = all_cluster_scores.as_ref()?;
                let kappa = if config.small_sample_dof {
                    ((g_count as f64) / ((g_count - 1) as f64)).sqrt()
                } else {
                    1.0
                };
                // Shared cluster weights W_g across all tau in T (Hagemann 2017, Theorem 3.1)
                sc.wg.clear();
                for _ in 0..g_count {
                    sc.wg.push(kappa * draw_wild_weight(&mut rng, wt));
                }
                for (k_idx, fit) in process_fit.fits.iter().enumerate() {
                    let scores = &all_scores[k_idx];
                    sc.gamma.fill(0.0);
                    for (g_idx, &w) in sc.wg.iter().enumerate() {
                        let s_g = &scores[g_idx * p..(g_idx + 1) * p];
                        for (dst, &sg_j) in sc.gamma.iter_mut().zip(s_g.iter()) {
                            *dst += w * sg_j;
                        }
                    }
                    let f =
                        fit_quantile_perturbed(y, x, fit.tau, weights, &sc.gamma, &config.solver)
                            .ok()?;
                    rep_flat.extend_from_slice(&f.coefficients);
                }
            }
        }
        Some(rep_flat)
    };

    if n_threads == 1 {
        let mut sc = ProcBootScratch::new(n, p, config.method, g_count_val);
        for (b, slot) in slots.iter_mut().enumerate() {
            match run_one_process(b, &mut sc) {
                Some(rep) => *slot = Some(rep),
                None => {
                    failed_count.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    } else {
        let worker_outputs = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let next_ref = &next_b;
                let failed_ref = &failed_count;
                handles.push(scope.spawn(move || {
                    let mut sc = ProcBootScratch::new(n, p, config.method, g_count_val);
                    let mut local = Vec::new();
                    loop {
                        let b = next_ref.fetch_add(1, Ordering::Relaxed);
                        if b >= b_reps {
                            break;
                        }
                        match run_one_process(b, &mut sc) {
                            Some(rep) => local.push((b, rep)),
                            None => {
                                failed_ref.fetch_add(1, Ordering::Relaxed);
                            }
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
            for (b, rep) in local {
                slots[b] = Some(rep);
            }
        }
    }

    let valid_reps: Vec<Vec<f64>> = slots.into_iter().flatten().collect();
    let failed_draws = failed_count.load(Ordering::Relaxed);
    let b_ok = valid_reps.len();
    if b_ok < 2 {
        return Err(QregError::InfeasibleProblem {
            context: "bootstrap_quantile_process (fewer than 2 valid replications)",
        });
    }

    let n_clusters = cluster_info.as_ref().map(|(g, _)| *g);
    let c_dof_boot = match (config.method, config.small_sample_dof, n_clusters) {
        (BootstrapMethod::PairedCluster, true, Some(g)) => (g as f64) / ((g - 1) as f64),
        _ => 1.0,
    };
    let dof = if config.small_sample_dof {
        match n_clusters {
            Some(g) => Some((g - 1) as f64),
            None => Some((n - p) as f64),
        }
    } else {
        None
    };

    // Build pointwise InferenceResult per quantile using a single reusable flat buffer
    let mut pointwise = Vec::with_capacity(k_len);
    let mut se_data = Vec::with_capacity(k_len * p);
    let mut draws_k_flat = vec![0.0_f64; b_ok * p];
    for k in 0..k_len {
        let off = k * p;
        for (b_idx, rep) in valid_reps.iter().enumerate() {
            draws_k_flat[b_idx * p..(b_idx + 1) * p].copy_from_slice(&rep[off..off + p]);
        }
        let cov_k = welford_covariance_matrix_flat(&draws_k_flat, b_ok, p, c_dof_boot)?;
        let se_ov = if config.use_iqr_scale {
            Some(iqr_std_errors_flat(
                &draws_k_flat,
                b_ok,
                p,
                c_dof_boot.sqrt(),
            )?)
        } else {
            None
        };
        let label = format!("Process-Bootstrap-{:?} (B={b_ok})", config.method);
        let inf = build_inference_result(
            process_fit.taus[k],
            process_fit.fits[k].coefficients.clone(),
            cov_k,
            se_ov,
            InferenceMeta {
                alpha: config.alpha,
                dof,
                bandwidth: None,
                n_clusters,
                method_label: label,
            },
        )?;
        se_data.extend_from_slice(&inf.std_errors);
        pointwise.push(inf);
    }

    // Compute simultaneous (1 - alpha) uniform confidence band across (K x p).
    // Studentize by the unscaled bootstrap SE (se_data / sqrt(c_dof_boot)) so the pivotal
    // critical value does not cancel small_sample_dof scaling when multiplied back by se_data.
    let inv_c_dof_sqrt = 1.0 / c_dof_boot.sqrt();
    let mut t_stars = Vec::with_capacity(b_ok);
    for rep in &valid_reps {
        let mut sup = 0.0_f64;
        for k in 0..k_len {
            let b_hat = &process_fit.fits[k].coefficients;
            let b_star = &rep[k * p..(k + 1) * p];
            for j in 0..p {
                let scale = (se_data[k * p + j] * inv_c_dof_sqrt).max(1e-15);
                let z = (b_star[j] - b_hat[j]).abs() / scale;
                if z > sup {
                    sup = z;
                }
            }
        }
        t_stars.push(sup);
    }
    let crit = sample_quantile(&t_stars, 1.0 - config.alpha)?;

    let mut lower_data = Vec::with_capacity(k_len * p);
    let mut upper_data = Vec::with_capacity(k_len * p);
    for k in 0..k_len {
        let b_hat = &process_fit.fits[k].coefficients;
        for j in 0..p {
            let se = se_data[k * p + j];
            lower_data.push(b_hat[j] - crit * se);
            upper_data.push(b_hat[j] + crit * se);
        }
    }

    let uniform_band = Some(UniformBand {
        alpha: config.alpha,
        critical_value: crit,
        lower: Matrix::new(k_len, p, lower_data)?,
        upper: Matrix::new(k_len, p, upper_data)?,
        pointwise_se: Matrix::new(k_len, p, se_data)?,
    });

    Ok(ProcessInferenceResult {
        taus: process_fit.taus.clone(),
        pointwise,
        uniform_band,
        bootstrap_draws_used: b_ok,
        failed_draws,
    })
}

/// Configuration for Koenker & Bassett (1978) / Siddiqui (1960) analytic i.i.d. sparsity SEs.
#[derive(Debug, Clone, PartialEq)]
pub struct IidConfig {
    /// Quantile-scale sparsity bandwidth rule (default: [`BandwidthRule::HallSheather`]).
    pub bandwidth_rule: BandwidthRule,
    /// Nominal significance level `alpha in (0, 1)` (default: `0.05`).
    pub alpha: f64,
    /// Apply finite-sample `n / (n - p)` DOF scaling and Student-`t(n - p)` critical values (default: `true`).
    pub small_sample_dof: bool,
}

impl Default for IidConfig {
    fn default() -> Self {
        Self {
            bandwidth_rule: BandwidthRule::HallSheather,
            alpha: 0.05,
            small_sample_dof: true,
        }
    }
}

impl IidConfig {
    /// Validates analytic i.i.d. inference configuration parameters.
    pub fn validate(&self) -> QregResult<()> {
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(QregError::InvalidParameter {
                name: "alpha",
                reason: format!("alpha must be finite and in (0, 1), got {}", self.alpha),
            });
        }
        if let BandwidthRule::Manual(bw) = self.bandwidth_rule {
            if !bw.is_finite() || bw <= 0.0 {
                return Err(QregError::InvalidParameter {
                    name: "bandwidth",
                    reason: format!("manual bandwidth must be finite and > 0, got {bw}"),
                });
            }
        }
        Ok(())
    }
}

/// Computes the Koenker & Bassett (1978) / Siddiqui (1960) analytic i.i.d. covariance matrix
/// and inference table using empirical residual quantile sparsity estimation.
pub fn iid_covariance(
    fit: &QregFit,
    x: &Matrix,
    weights: Option<&[f64]>,
    config: &IidConfig,
) -> QregResult<InferenceResult> {
    iid_covariance_core(fit, x, weights, config, None)
}

fn iid_covariance_core(
    fit: &QregFit,
    x: &Matrix,
    weights: Option<&[f64]>,
    config: &IidConfig,
    cached_raw_cov: Option<&Matrix>,
) -> QregResult<InferenceResult> {
    config.validate()?;
    let n = x.nrows();
    let p = x.ncols();
    if p == 0 || n <= p {
        return Err(QregError::InsufficientObservations { n, p });
    }
    if fit.coefficients.len() != p || fit.residuals.len() != n {
        return Err(QregError::DimensionMismatch {
            context: "iid_covariance (fit vs X)",
            expected: n,
            got: fit.residuals.len(),
        });
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(QregError::DimensionMismatch {
                context: "iid_covariance (weights vs X)",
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

    let tau = fit.tau;
    let nf = n as f64;
    let (sparsity, bw_used) = match config.bandwidth_rule {
        BandwidthRule::HallSheather | BandwidthRule::Bofinger => {
            let z_tau = normal_inv_cdf(tau)?;
            let phi_tau = normal_pdf(z_tau);
            let mut h = if matches!(config.bandwidth_rule, BandwidthRule::HallSheather) {
                let z_alpha = normal_inv_cdf(1.0 - 0.5 * config.alpha)?;
                nf.powf(-1.0 / 3.0)
                    * z_alpha.powf(2.0 / 3.0)
                    * ((1.5 * phi_tau * phi_tau) / (2.0 * z_tau * z_tau + 1.0)).powf(1.0 / 3.0)
            } else {
                let denom = 2.0 * z_tau * z_tau + 1.0;
                nf.powf(-0.2) * ((4.5 * phi_tau.powi(4)) / (denom * denom)).powf(0.2)
            };
            let max_h = 0.99 * tau.min(1.0 - tau);
            while h >= max_h || tau - h <= 0.0 || tau + h >= 1.0 {
                h *= 0.5;
            }
            // Exclude exact zero interpolated residuals using a scale-equivariant threshold
            // when enough non-zero residuals remain (Koenker 2005 §3.4.1 / R quantreg se="iid")
            let res_rms = norm2(&fit.residuals) / nf.sqrt();
            let zero_tol = 1e-10 * res_rms;
            let mut nz_res = Vec::with_capacity(n);
            let mut nz_w = Vec::new();
            for (i, &ri) in fit.residuals.iter().enumerate() {
                if ri.abs() > zero_tol {
                    nz_res.push(ri);
                    if let Some(w) = weights {
                        nz_w.push(w[i]);
                    }
                }
            }
            let (q_lo, q_hi) = if nz_res.len() > p {
                if weights.is_some() {
                    (
                        weighted_quantile(&nz_res, &nz_w, tau - h)?,
                        weighted_quantile(&nz_res, &nz_w, tau + h)?,
                    )
                } else {
                    sample_quantile_pair_in_place(&mut nz_res, tau - h, tau + h)?
                }
            } else if let Some(w) = weights {
                (
                    weighted_quantile(&fit.residuals, w, tau - h)?,
                    weighted_quantile(&fit.residuals, w, tau + h)?,
                )
            } else {
                let mut r_buf = fit.residuals.clone();
                sample_quantile_pair_in_place(&mut r_buf, tau - h, tau + h)?
            };
            let s_hat = (q_hi - q_lo) / (2.0 * h);
            if !s_hat.is_finite() || s_hat <= 0.0 {
                return Err(QregError::SingularMatrix {
                    context: "iid_covariance (zero empirical residual sparsity)",
                });
            }
            (s_hat, h)
        }
        BandwidthRule::Silverman | BandwidthRule::Manual(_) => {
            let c_n = powell_bandwidth(
                &fit.residuals,
                tau,
                KernelType::Gaussian,
                config.bandwidth_rule,
                config.alpha,
            )?;
            let mut dens_num = 0.0_f64;
            let mut w_tot = 0.0_f64;
            for (i, &ri) in fit.residuals.iter().enumerate() {
                let wi = match weights {
                    Some(w) => w[i],
                    None => 1.0,
                };
                dens_num += wi * normal_pdf(ri / c_n);
                w_tot += wi;
            }
            let f0 = dens_num / (w_tot * c_n);
            if !f0.is_finite() || f0 <= 0.0 {
                return Err(QregError::SingularMatrix {
                    context: "iid_covariance (zero kernel residual density at 0)",
                });
            }
            (1.0 / f0, c_n)
        }
    };

    let c_dof = if config.small_sample_dof {
        (n as f64) / ((n - p) as f64)
    } else {
        1.0
    };
    let factor = c_dof * sparsity * sparsity * tau * (1.0 - tau);

    let cov_matrix = if let Some(raw_cov) = cached_raw_cov {
        scale_symmetrize(raw_cov, factor)?
    } else {
        let raw_cov = match weights {
            None => {
                let ones = vec![1.0_f64; n];
                let xtx = xt_w_x(x, &ones)?;
                match CholeskyFactor::decompose(&xtx, false).and_then(|c| c.inverse()) {
                    Ok(inv) => inv,
                    Err(_) => LdltFactor::decompose(&xtx)?.inverse()?,
                }
            }
            Some(w) => {
                // Scale-invariant weighted Bahadur matrix (X^T W X)^{-1} (X^T W^2 X) (X^T W X)^{-1}
                let xtwx = xt_w_x(x, w)?;
                let xtwx_inv =
                    match CholeskyFactor::decompose(&xtwx, false).and_then(|c| c.inverse()) {
                        Ok(inv) => inv,
                        Err(_) => LdltFactor::decompose(&xtwx)?.inverse()?,
                    };
                let w_sq: Vec<f64> = w.iter().map(|&wi| wi * wi).collect();
                let meat = xt_w_x(x, &w_sq)?;
                xtwx_inv.mat_mul(&meat)?.mat_mul(&xtwx_inv)?
            }
        };
        scale_symmetrize(&raw_cov, factor)?
    };
    let dof = if config.small_sample_dof {
        Some((n - p) as f64)
    } else {
        None
    };

    build_inference_result(
        tau,
        fit.coefficients.clone(),
        cov_matrix,
        None,
        InferenceMeta {
            alpha: config.alpha,
            dof,
            bandwidth: Some(bw_used),
            n_clusters: None,
            method_label: format!("Analytic-IID ({:?})", config.bandwidth_rule),
        },
    )
}

/// Output of a joint linear Wald hypothesis test `H_0: R beta = r`.
#[derive(Debug, Clone, PartialEq)]
pub struct WaldTestResult {
    /// Number of linear restrictions `q` (numerator degrees of freedom).
    pub num_restrictions: usize,
    /// Estimated linear contrast discrepancy `R beta_hat - r` of length `q`.
    pub contrast: Vec<f64>,
    /// Chi-squared Wald statistic `(R beta - r)^T (R Sigma R^T)^{-1} (R beta - r)`.
    pub chi2_stat: f64,
    /// Asymptotic chi-squared upper-tail `p`-value `P(Chi2_q >= W)`.
    pub chi2_pvalue: f64,
    /// Scaled `F` statistic `W / q`.
    pub f_stat: f64,
    /// Optional finite-sample denominator degrees of freedom `df2`.
    pub denom_dof: Option<f64>,
    /// Finite-sample `F(q, df2)` upper-tail `p`-value when `denom_dof` is provided.
    pub f_pvalue: Option<f64>,
}

/// Tests the joint linear hypothesis `H_0: R beta = r` given parameter vector `coefficients` (`p`),
/// covariance matrix `cov_matrix` (`p x p`), restriction matrix `r_matrix` (`q x p`), and `r_rhs` (`q`).
pub fn wald_test_linear(
    coefficients: &[f64],
    cov_matrix: &Matrix,
    r_matrix: &Matrix,
    r_rhs: &[f64],
    denom_dof: Option<f64>,
) -> QregResult<WaldTestResult> {
    let p = coefficients.len();
    let q = r_matrix.nrows();
    if p == 0 || q == 0 {
        return Err(QregError::InsufficientObservations { n: p, p: q.max(1) });
    }
    if cov_matrix.nrows() != p || cov_matrix.ncols() != p {
        return Err(QregError::DimensionMismatch {
            context: "wald_test_linear (cov_matrix vs coefficients)",
            expected: p,
            got: cov_matrix.ncols(),
        });
    }
    if r_matrix.ncols() != p {
        return Err(QregError::DimensionMismatch {
            context: "wald_test_linear (r_matrix cols vs coefficients)",
            expected: p,
            got: r_matrix.ncols(),
        });
    }
    if r_rhs.len() != q {
        return Err(QregError::DimensionMismatch {
            context: "wald_test_linear (r_rhs vs r_matrix rows)",
            expected: q,
            got: r_rhs.len(),
        });
    }
    for (idx, &v) in r_rhs.iter().enumerate() {
        if !v.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "wald_test_linear (r_rhs)",
                index: idx,
            });
        }
    }
    if let Some(df2) = denom_dof {
        if !df2.is_finite() || df2 <= 0.0 {
            return Err(QregError::InvalidParameter {
                name: "denom_dof",
                reason: format!("denom_dof must be finite and > 0, got {df2}"),
            });
        }
    }

    let r_beta = mat_vec(r_matrix, coefficients)?;
    let mut contrast = Vec::with_capacity(q);
    for i in 0..q {
        contrast.push(r_beta[i] - r_rhs[i]);
    }
    let rt = r_matrix.transpose()?;
    let v_r = r_matrix.mat_mul(cov_matrix)?.mat_mul(&rt)?;
    let v_inv_c = match CholeskyFactor::decompose(&v_r, false).and_then(|c| c.solve(&contrast)) {
        Ok(sol) => sol,
        Err(_) => LdltFactor::decompose(&v_r)?.solve(&contrast)?,
    };
    let chi2_stat = dot_kahan(&contrast, &v_inv_c)?.max(0.0);
    let qf = q as f64;
    let chi2_pv = chi2_pvalue(chi2_stat, qf)?;
    let f_stat = chi2_stat / qf;
    let f_pv = match denom_dof {
        Some(df2) => Some(f_pvalue(f_stat, qf, df2)?),
        None => None,
    };

    Ok(WaldTestResult {
        num_restrictions: q,
        contrast,
        chi2_stat,
        chi2_pvalue: chi2_pv,
        f_stat,
        denom_dof,
        f_pvalue: f_pv,
    })
}

/// Evaluates the joint Wald test of slope equality directly from a precomputed
/// [`InterquantileResult`], avoiding recomputing the sandwich covariance matrix.
pub fn wald_slope_equality_from_interquantile(
    iq: &InterquantileResult,
    n_obs: usize,
    n_clusters: Option<usize>,
    small_sample_dof: bool,
    exclude_intercept: bool,
) -> QregResult<WaldTestResult> {
    let p = iq.diff.len();
    if p == 0 || n_obs <= p {
        return Err(QregError::InsufficientObservations { n: n_obs, p });
    }
    let start_col = if exclude_intercept && p > 1 { 1 } else { 0 };
    let q = p - start_col;
    let mut r_data = vec![0.0_f64; q * p];
    for row in 0..q {
        r_data[row * p + (start_col + row)] = 1.0;
    }
    let r_mat = Matrix::new(q, p, r_data)?;
    let r_rhs = vec![0.0_f64; q];
    let denom_dof = if small_sample_dof {
        if let Some(g_count) = n_clusters {
            if g_count < 2 {
                return Err(QregError::InsufficientClusters {
                    clusters: g_count,
                    min_required: 2,
                });
            }
            Some((g_count - 1) as f64)
        } else {
            Some((n_obs - p) as f64)
        }
    } else {
        None
    };
    wald_test_linear(&iq.diff, &iq.cov_matrix, &r_mat, &r_rhs, denom_dof)
}

/// Koenker & Bassett (1982) joint Wald test of slope equality across two quantiles
/// `H_0: beta_S(tau_high) = beta_S(tau_low)` (excluding column 0 intercept when `exclude_intercept = true`).
pub fn wald_slope_equality_test(
    fit_low: &QregFit,
    fit_high: &QregFit,
    x: &Matrix,
    weights: Option<&[f64]>,
    powell_config: &PowellConfig,
    exclude_intercept: bool,
) -> QregResult<WaldTestResult> {
    let iq = interquantile_difference(fit_low, fit_high, x, weights, powell_config)?;
    let n_clusters = match powell_config.cluster_ids {
        Some(ref cl) => Some(index_clusters(cl)?.0),
        None => None,
    };
    wald_slope_equality_from_interquantile(
        &iq,
        x.nrows(),
        n_clusters,
        powell_config.small_sample_dof,
        exclude_intercept,
    )
}

/// Configuration for Cade & Richards (1996) / Freedman–Lane residualized covariate
/// permutation inference in quantile regression.
#[derive(Debug, Clone, PartialEq)]
pub struct PermutationConfig {
    /// Number of random permutations `B` per tested column (default: `200`).
    pub n_perms: usize,
    /// Deterministic PRNG master seed (default: `2026`).
    pub seed: u64,
    /// Optional worker thread count for `std::thread::scope` (`None` uses available parallelism).
    pub n_threads: Option<usize>,
    /// Columns to test (`None` defaults to all non-intercept columns `1..p`, or `[0]` if `p == 1`).
    pub tested_columns: Option<Vec<usize>>,
    /// Underlying Frisch–Newton solver configuration.
    pub solver: SolverConfig,
}

impl Default for PermutationConfig {
    fn default() -> Self {
        Self {
            n_perms: 200,
            seed: 2026,
            n_threads: None,
            tested_columns: None,
            solver: SolverConfig::default(),
        }
    }
}

impl PermutationConfig {
    /// Validates permutation test configuration parameters.
    pub fn validate(&self) -> QregResult<()> {
        self.solver.validate()?;
        if self.n_perms < 2 {
            return Err(QregError::InvalidParameter {
                name: "n_perms",
                reason: format!(
                    "permutation test requires n_perms >= 2, got {}",
                    self.n_perms
                ),
            });
        }
        Ok(())
    }
}

/// Result of a Cade & Richards (1996) / Freedman–Lane residualized covariate permutation test.
#[derive(Debug, Clone, PartialEq)]
pub struct PermutationResult {
    /// Target quantile level `tau`.
    pub tau: f64,
    /// Regressor column indices tested.
    pub tested_columns: Vec<usize>,
    /// Observed quantile regression slopes `beta_hat_j(tau)` for the tested columns.
    pub coefficients: Vec<f64>,
    /// Null-distribution permutation standard errors for the tested columns.
    pub perm_std_errors: Vec<f64>,
    /// Studentized permutation test statistics `beta_hat_j / perm_se_j`.
    pub z_stats: Vec<f64>,
    /// Exact finite-sample randomization two-sided `p`-values `(1 + #{|b*| >= |b|}) / (B + 1)`.
    pub p_values: Vec<f64>,
    /// Number of valid permutations completed per tested column.
    pub perms_completed: Vec<usize>,
}

/// Runs Cade & Richards (1996) / Freedman–Lane residualized covariate permutation inference
/// at quantile `fit.tau`, permuting orthogonalized regressor residuals globally (or within
/// clusters when `clusters` is `Some`) in parallel via `std::thread::scope`.
pub fn permutation_test_quantile(
    fit: &QregFit,
    y: &[f64],
    x: &Matrix,
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &PermutationConfig,
) -> QregResult<PermutationResult> {
    config.validate()?;
    let n = y.len();
    let p = x.ncols();
    if p == 0 || n <= p {
        return Err(QregError::InsufficientObservations { n, p });
    }
    if x.nrows() != n || fit.residuals.len() != n || fit.coefficients.len() != p {
        return Err(QregError::DimensionMismatch {
            context: "permutation_test_quantile (dimensions)",
            expected: n,
            got: x.nrows(),
        });
    }
    validate_weights("permutation_test_quantile (weights)", weights, n)?;
    let cluster_members = match clusters {
        Some(cl) => {
            if cl.len() != n {
                return Err(QregError::DimensionMismatch {
                    context: "permutation_test_quantile (clusters)",
                    expected: n,
                    got: cl.len(),
                });
            }
            Some(index_clusters(cl)?.1)
        }
        None => None,
    };

    let cols: Vec<usize> = match config.tested_columns {
        Some(ref c) => {
            if c.is_empty() {
                return Err(QregError::InvalidParameter {
                    name: "tested_columns",
                    reason: "tested_columns cannot be empty".to_string(),
                });
            }
            for &col in c {
                if col >= p {
                    return Err(QregError::DimensionMismatch {
                        context: "permutation_test_quantile (column out of bounds)",
                        expected: p,
                        got: col,
                    });
                }
            }
            c.clone()
        }
        None => {
            if p > 1 {
                (1..p).collect()
            } else {
                vec![0]
            }
        }
    };

    let b_perms = config.n_perms;
    let n_threads = resolve_thread_count(config.n_threads, b_perms);
    let x_data = x.as_slice();

    let mut out_coefs = Vec::with_capacity(cols.len());
    let mut out_ses = Vec::with_capacity(cols.len());
    let mut out_z = Vec::with_capacity(cols.len());
    let mut out_pvals = Vec::with_capacity(cols.len());
    let mut out_completed = Vec::with_capacity(cols.len());

    for &target_col in &cols {
        // Orthogonalize column `target_col` against remaining columns X_{-j} via QR least squares
        let col_vec = x.col_vec(target_col)?;
        let (x_proj, e_resid) = if p == 1 {
            let mean_x = kahan_sum(&col_vec) / (n as f64);
            (
                vec![mean_x; n],
                col_vec.iter().map(|&v| v - mean_x).collect::<Vec<f64>>(),
            )
        } else {
            let mut x_other = Vec::with_capacity(n * (p - 1));
            for i in 0..n {
                let row = &x_data[i * p..(i + 1) * p];
                for (j, &val) in row.iter().enumerate() {
                    if j != target_col {
                        x_other.push(val);
                    }
                }
            }
            let x_other_mat = Matrix::new(n, p - 1, x_other)?;
            let qr = CompactQr::decompose(&x_other_mat)?;
            let gamma = qr.solve_least_squares(&col_vec)?;
            let proj = mat_vec(&x_other_mat, &gamma)?;
            let mut resid = Vec::with_capacity(n);
            for i in 0..n {
                resid.push(col_vec[i] - proj[i]);
            }
            (proj, resid)
        };

        let master_rng = Rng::seed_from_u64(
            config.seed ^ ((target_col as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
        );
        let next_b = AtomicUsize::new(0);
        let mut slots: Vec<Option<f64>> = vec![None; b_perms];

        let run_perm = |b: usize,
                        perm_e: &mut [f64],
                        sub: &mut Vec<f64>,
                        x_perm_data: &mut Vec<f64>|
         -> Option<f64> {
            let mut rng = master_rng.split_stream(b as u64);
            if let Some(ref members) = cluster_members {
                perm_e.copy_from_slice(&e_resid);
                for grp in members {
                    let m = grp.len();
                    if m <= 1 {
                        continue;
                    }
                    sub.clear();
                    for &idx in grp {
                        sub.push(e_resid[idx]);
                    }
                    rng.shuffle(sub).ok()?;
                    for (&idx, &val) in grp.iter().zip(sub.iter()) {
                        perm_e[idx] = val;
                    }
                }
            } else {
                perm_e.copy_from_slice(&e_resid);
                rng.shuffle(perm_e).ok()?;
            }

            for i in 0..n {
                x_perm_data[i * p + target_col] = x_proj[i] + perm_e[i];
            }
            let buf = std::mem::take(x_perm_data);
            let x_perm = Matrix::new(n, p, buf).ok()?;
            let res = fit_quantile(y, &x_perm, fit.tau, weights, &config.solver)
                .map(|pfit| pfit.coefficients[target_col])
                .ok();
            *x_perm_data = x_perm.into_data();
            res
        };

        if n_threads == 1 {
            let mut perm_e = e_resid.clone();
            let mut sub = Vec::new();
            let mut x_perm_data = x_data.to_vec();
            for (b, slot) in slots.iter_mut().enumerate() {
                *slot = run_perm(b, &mut perm_e, &mut sub, &mut x_perm_data);
            }
        } else {
            let e_resid_ref = &e_resid;
            let worker_outputs = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_threads);
                for _ in 0..n_threads {
                    let next_ref = &next_b;
                    handles.push(scope.spawn(move || {
                        let mut perm_e = e_resid_ref.clone();
                        let mut sub = Vec::new();
                        let mut x_perm_data = x_data.to_vec();
                        let mut local = Vec::new();
                        loop {
                            let b = next_ref.fetch_add(1, Ordering::Relaxed);
                            if b >= b_perms {
                                break;
                            }
                            if let Some(val) = run_perm(b, &mut perm_e, &mut sub, &mut x_perm_data)
                            {
                                local.push((b, val));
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
                for (b, val) in local {
                    slots[b] = Some(val);
                }
            }
        }

        let draws: Vec<f64> = slots.into_iter().flatten().collect();
        if draws.len() < 2 {
            return Err(QregError::InfeasibleProblem {
                context: "permutation_test_quantile (fewer than 2 valid permutations)",
            });
        }

        let (_, var) = welford_mean_var(&draws)?;
        let se = var.max(0.0).sqrt();
        let obs = fit.coefficients[target_col];
        let z = if se > 0.0 { obs / se } else { 0.0 };
        let extreme = draws
            .iter()
            .filter(|&&b_val| b_val.abs() >= obs.abs() - 1e-15)
            .count();
        let pval = ((1 + extreme) as f64) / ((draws.len() + 1) as f64);

        out_coefs.push(obs);
        out_ses.push(se);
        out_z.push(z);
        out_pvals.push(pval);
        out_completed.push(draws.len());
    }

    Ok(PermutationResult {
        tau: fit.tau,
        tested_columns: cols,
        coefficients: out_coefs,
        perm_std_errors: out_ses,
        z_stats: out_z,
        p_values: out_pvals,
        perms_completed: out_completed,
    })
}
