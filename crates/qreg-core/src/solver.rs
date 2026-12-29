//! Koenker–Bassett (1978) quantile regression via the Portnoy–Koenker (1997)
//! Frisch–Newton primal-dual interior-point algorithm with Mehrotra predictor-corrector
//! and optional exact globbing preprocessing.

use std::borrow::Cow;

use crate::error::{QregError, QregResult};
use crate::linalg::{
    cholesky_decompose_in_place, cholesky_solve_raw, dot_kahan, dot_unrolled4, equilibrate_columns,
    equilibrate_columns_weighted, kahan_sum, mat_vec, mat_vec_into, norm2, sample_quantile,
    weighted_quantile, xt_col_sums, xt_w_x, xt_w_x_into, xt_y_into, CholeskyFactor, LdltFactor,
    Matrix, QrFactor, SymmetricEigen,
};
use crate::rng::Rng;

/// Configuration for the Frisch–Newton Mehrotra predictor-corrector interior-point solver.
#[derive(Debug, Clone, PartialEq)]
pub struct SolverConfig {
    /// Stopping tolerance for relative duality gap, primal residual, and dual residual.
    /// Defaults to `1e-10` (exceeding the `1e-6` coefficient parity target).
    pub tol: f64,
    /// Maximum number of interior-point iterations (default: `100`).
    pub max_iter: usize,
    /// Fraction-to-the-boundary damping factor `beta_damp in (0, 1)` (default: `0.99995`).
    pub damp_factor: f64,
    /// Enable Portnoy–Koenker (1997) exact globbing preprocessing when `n >= preprocessing_min_n`
    /// and the gradient perturbation is zero (default: `true`).
    pub use_preprocessing: bool,
    /// Minimum sample size `n` at which globbing preprocessing activates (default: `4_000`).
    pub preprocessing_min_n: usize,
    /// Deterministic PRNG seed for Portnoy–Koenker pilot subsampling (default: `20_260_101`).
    pub preprocessing_seed: u64,
    /// Equilibrate columns of `X` by RMS norm before solving and unscale coefficients after
    /// (default: `true`).
    pub equilibrate_columns: bool,
    /// Allow modified-Cholesky diagonal shift / pivoted LDLT fallback near the LP boundary
    /// (default: `true`).
    pub allow_regularized_fallback: bool,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            tol: 1e-10,
            max_iter: 100,
            damp_factor: 0.99995,
            use_preprocessing: true,
            preprocessing_min_n: 4_000,
            preprocessing_seed: 20_260_101,
            equilibrate_columns: true,
            allow_regularized_fallback: true,
        }
    }
}

impl SolverConfig {
    /// Validates all solver configuration hyperparameters.
    pub fn validate(&self) -> QregResult<()> {
        if !self.tol.is_finite() || self.tol <= 0.0 || self.tol >= 1.0 {
            return Err(QregError::InvalidParameter {
                name: "tol",
                reason: format!("tolerance must be finite and in (0, 1), got {}", self.tol),
            });
        }
        if self.max_iter == 0 {
            return Err(QregError::InvalidParameter {
                name: "max_iter",
                reason: "max_iter must be >= 1".to_string(),
            });
        }
        if !self.damp_factor.is_finite() || self.damp_factor <= 0.0 || self.damp_factor >= 1.0 {
            return Err(QregError::InvalidParameter {
                name: "damp_factor",
                reason: format!(
                    "damp_factor must be finite and in (0, 1), got {}",
                    self.damp_factor
                ),
            });
        }
        Ok(())
    }
}

/// Estimation result from a single quantile regression fit at quantile `tau`.
#[derive(Debug, Clone, PartialEq)]
pub struct QregFit {
    /// Target quantile level `tau in (0, 1)`.
    pub tau: f64,
    /// Estimated regression coefficients `beta_hat(tau)` of length `p`.
    pub coefficients: Vec<f64>,
    /// Unweighted residuals `u_hat_i = y_i - x_i^T beta_hat(tau)` of length `n`.
    pub residuals: Vec<f64>,
    /// Fitted conditional quantile values `y_hat_i = x_i^T beta_hat(tau)` of length `n`.
    pub fitted_values: Vec<f64>,
    /// Bounded dual LP solution `d_hat in [0, 1]^n` (equals `a_hat + (1 - tau)`).
    pub dual_solution: Vec<f64>,
    /// Minimized check-loss objective `V_hat(tau) = sum_i w_i rho_tau(u_hat_i)`.
    pub check_loss: f64,
    /// Restricted (intercept-only) check-loss objective `V_tilde(tau)`.
    pub null_check_loss: f64,
    /// Koenker–Machado (1999) local goodness-of-fit `R^1(tau) = 1 - V_hat / V_tilde`.
    pub pseudo_r1: f64,
    /// Number of Frisch–Newton interior-point iterations executed.
    pub iterations: usize,
    /// Final relative primal-dual optimality gap `(d^T z + s^T w) / (1 + |P| + |D|)`.
    pub duality_gap: f64,
    /// Final relative primal feasibility residual `||y - X beta - w + z||_2 / (1 + ||y||_2)`.
    pub primal_residual: f64,
    /// Final relative dual equality residual `||b - X^T d||_2 / (1 + ||b||_2)`.
    pub dual_residual: f64,
    /// Number of observations `n`.
    pub n_obs: usize,
    /// Number of regressors `p`.
    pub n_params: usize,
    /// Whether Portnoy–Koenker (1997) globbing preprocessing was used.
    pub used_preprocessing: bool,
    /// Number of globbing sign-verification fix-up rounds executed (`0` if direct solve).
    pub glob_fixup_rounds: usize,
}

/// Evaluates the Koenker–Bassett (1978) asymmetric check-loss function `rho_tau(u)`.
#[inline]
pub fn check_loss(u: f64, tau: f64) -> f64 {
    if u >= 0.0 {
        tau * u
    } else {
        (tau - 1.0) * u
    }
}

/// Computes the weighted (or unweighted) total check-loss objective `sum_i w_i rho_tau(y_i - x_i^T beta)`
/// using Kahan compensated summation.
pub fn check_loss_objective(
    y: &[f64],
    x: &Matrix,
    beta: &[f64],
    weights: Option<&[f64]>,
    tau: f64,
) -> QregResult<f64> {
    if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
        return Err(QregError::InvalidQuantile { tau });
    }
    let n = y.len();
    let p = x.ncols();
    if x.nrows() != n {
        return Err(QregError::DimensionMismatch {
            context: "check_loss_objective (X rows vs y)",
            expected: n,
            got: x.nrows(),
        });
    }
    if beta.len() != p {
        return Err(QregError::DimensionMismatch {
            context: "check_loss_objective (beta vs X cols)",
            expected: p,
            got: beta.len(),
        });
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(QregError::DimensionMismatch {
                context: "check_loss_objective (weights vs y)",
                expected: n,
                got: w.len(),
            });
        }
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let x_data = x.as_slice();
    if let Some(w) = weights {
        for (i, &wi) in w.iter().enumerate() {
            if !wi.is_finite() || wi <= 0.0 {
                return Err(QregError::InvalidWeight {
                    index: i,
                    value: wi,
                });
            }
            let row = &x_data[i * p..(i + 1) * p];
            let fit = dot_unrolled4(row, beta);
            let term = wi * check_loss(y[i] - fit, tau);
            let adj = term - comp;
            let t = sum + adj;
            comp = (t - sum) - adj;
            sum = t;
        }
    } else {
        for (i, &yi) in y.iter().enumerate() {
            let row = &x_data[i * p..(i + 1) * p];
            let fit = dot_unrolled4(row, beta);
            let term = check_loss(yi - fit, tau);
            let adj = term - comp;
            let t = sum + adj;
            comp = (t - sum) - adj;
            sum = t;
        }
    }
    Ok(sum)
}

/// Fits a single Koenker–Bassett (1978) quantile regression at quantile `tau`, automatically
/// selecting preprocessed or direct Frisch–Newton according to `config`.
pub fn fit_quantile(
    y: &[f64],
    x: &Matrix,
    tau: f64,
    weights: Option<&[f64]>,
    config: &SolverConfig,
) -> QregResult<QregFit> {
    if config.use_preprocessing
        && y.len() >= config.preprocessing_min_n
        && y.len() > 5 * x.ncols().max(1)
    {
        fit_frisch_newton_preprocessed(y, x, tau, weights, config)
    } else {
        fit_frisch_newton(y, x, tau, weights, None, config)
    }
}

/// Fits the linearly perturbed quantile regression LP
/// `min_beta sum_i w_i rho_tau(y_i - x_i^T beta) - gamma^T beta`,
/// used by the Hagemann (2017) wild cluster gradient bootstrap.
pub fn fit_quantile_perturbed(
    y: &[f64],
    x: &Matrix,
    tau: f64,
    weights: Option<&[f64]>,
    gamma: &[f64],
    config: &SolverConfig,
) -> QregResult<QregFit> {
    fit_frisch_newton(y, x, tau, weights, Some(gamma), config)
}

/// Preallocated flat workspace reused across every interior-point iteration to guarantee
/// zero heap allocations in the Cholesky fast path.
struct SolverWorkspace {
    r_b: Vec<f64>,
    r_u: Vec<f64>,
    r_c: Vec<f64>,
    q_diag: Vec<f64>,
    q_over_d: Vec<f64>,
    q_over_s: Vec<f64>,
    qv_buf: Vec<f64>,
    x_beta: Vec<f64>,
    x_db: Vec<f64>,
    dd_aff: Vec<f64>,
    ds_aff: Vec<f64>,
    dz_aff: Vec<f64>,
    dw_aff: Vec<f64>,
    r_dz_cc: Vec<f64>,
    r_sw_cc: Vec<f64>,
    dd: Vec<f64>,
    ds: Vec<f64>,
    dz: Vec<f64>,
    dw: Vec<f64>,
    xt_d: Vec<f64>,
    rhs_buf: Vec<f64>,
    y_tri_buf: Vec<f64>,
    d_beta_aff: Vec<f64>,
    d_beta: Vec<f64>,
    m_buf: Vec<f64>,
    l_buf: Vec<f64>,
    gram_blk: Vec<f64>,
    gram_sums: Vec<f64>,
    gram_comps: Vec<f64>,
    p_comps: Vec<f64>,
    p_blk: Vec<f64>,
    // Lazily populated only if ill-conditioned WeightedQr fallback triggers
    qr_rhs_buf: Vec<f64>,
    qr_z_buf: Vec<f64>,
    qr_beta_ls: Vec<f64>,
    qr_beta_rb: Vec<f64>,
    qr_b_perm: Vec<f64>,
    qr_y_buf: Vec<f64>,
    wx_buf: Vec<f64>,
}

impl SolverWorkspace {
    fn new(n: usize, p: usize) -> Self {
        let tri_len = p * (p + 1) / 2;
        Self {
            r_b: vec![0.0_f64; p],
            r_u: vec![0.0_f64; n],
            r_c: vec![0.0_f64; n],
            q_diag: vec![0.0_f64; n],
            q_over_d: vec![0.0_f64; n],
            q_over_s: vec![0.0_f64; n],
            qv_buf: vec![0.0_f64; n],
            x_beta: vec![0.0_f64; n],
            x_db: vec![0.0_f64; n],
            dd_aff: vec![0.0_f64; n],
            ds_aff: vec![0.0_f64; n],
            dz_aff: vec![0.0_f64; n],
            dw_aff: vec![0.0_f64; n],
            r_dz_cc: vec![0.0_f64; n],
            r_sw_cc: vec![0.0_f64; n],
            dd: vec![0.0_f64; n],
            ds: vec![0.0_f64; n],
            dz: vec![0.0_f64; n],
            dw: vec![0.0_f64; n],
            xt_d: vec![0.0_f64; p],
            rhs_buf: vec![0.0_f64; p],
            y_tri_buf: vec![0.0_f64; p],
            d_beta_aff: vec![0.0_f64; p],
            d_beta: vec![0.0_f64; p],
            m_buf: vec![0.0_f64; p * p],
            l_buf: vec![0.0_f64; p * p],
            gram_blk: vec![0.0_f64; p * p],
            gram_sums: vec![0.0_f64; tri_len],
            gram_comps: vec![0.0_f64; tri_len],
            p_comps: vec![0.0_f64; p],
            p_blk: vec![0.0_f64; p],
            qr_rhs_buf: Vec::new(),
            qr_z_buf: Vec::new(),
            qr_beta_ls: Vec::new(),
            qr_beta_rb: Vec::new(),
            qr_b_perm: Vec::new(),
            qr_y_buf: Vec::new(),
            wx_buf: Vec::new(),
        }
    }

    fn ensure_qr_scratch(&mut self, n: usize, p: usize) {
        if self.qr_rhs_buf.len() != n {
            self.qr_rhs_buf.resize(n, 0.0);
        }
        if self.qr_z_buf.len() != p {
            self.qr_z_buf.resize(p, 0.0);
            self.qr_beta_ls.resize(p, 0.0);
            self.qr_beta_rb.resize(p, 0.0);
            self.qr_b_perm.resize(p, 0.0);
            self.qr_y_buf.resize(p, 0.0);
        }
    }
}

enum NormalFactor {
    /// Cholesky factor stored directly in `ws.l_buf` (zero heap allocation); bool = regularized shift applied.
    CholeskyInPlace(bool),
    WeightedQr(QrFactor, Vec<f64>),
    Ldlt(LdltFactor),
}

impl NormalFactor {
    fn is_regularized(&self) -> bool {
        matches!(self, Self::CholeskyInPlace(true))
    }

    fn decompose(
        x_eq_data: &[f64],
        n: usize,
        p: usize,
        ws: &mut SolverWorkspace,
        allow_fallback: bool,
    ) -> QregResult<Self> {
        let mut chol_ok = false;
        if let Ok((_, min_d, max_d)) =
            cholesky_decompose_in_place(&ws.m_buf, p, false, &mut ws.l_buf)
        {
            if !allow_fallback || (max_d > 0.0 && min_d >= 1e-5 * max_d) {
                return Ok(Self::CholeskyInPlace(false));
            }
            chol_ok = true;
        }
        if !allow_fallback {
            return Err(QregError::SingularMatrix {
                context: "Frisch-Newton normal equations",
            });
        }
        // Try exact sqrt-conditioned Householder QR on column-equilibrated Q^{1/2} X_eq
        if let Ok((qr, col_scales)) =
            decompose_weighted_qr(x_eq_data, n, p, &ws.q_diag, &mut ws.wx_buf)
        {
            if qr.rank == p {
                ws.ensure_qr_scratch(n, p);
                return Ok(Self::WeightedQr(qr, col_scales));
            }
        }
        if chol_ok {
            return Ok(Self::CholeskyInPlace(false));
        }
        let m_mat = Matrix::new(p, p, ws.m_buf.clone())?;
        if let Ok(ldlt) = LdltFactor::decompose(&m_mat) {
            if ldlt.rank == p {
                return Ok(Self::Ldlt(ldlt));
            }
        }
        let (shift, _, _) = cholesky_decompose_in_place(&ws.m_buf, p, true, &mut ws.l_buf)?;
        Ok(Self::CholeskyInPlace(shift > 0.0))
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_kkt_into(
        &self,
        x_eq_data: &[f64],
        n: usize,
        p: usize,
        ws: &mut SolverWorkspace,
        out_is_aff: bool,
    ) -> QregResult<()> {
        match self {
            Self::WeightedQr(qr, scales) => {
                ws.ensure_qr_scratch(n, p);
                for i in 0..n {
                    let qi = ws.q_diag[i];
                    let val = if qi > 1e-300 {
                        ws.qv_buf[i] / qi.sqrt()
                    } else {
                        0.0
                    };
                    ws.qr_rhs_buf[i] = if val.is_finite() { val } else { 0.0 };
                }
                qr.solve_least_squares_into(
                    &mut ws.qr_rhs_buf,
                    &mut ws.qr_z_buf,
                    &mut ws.qr_beta_ls,
                )?;
                solve_weighted_qr_gram_into(
                    qr,
                    scales,
                    &ws.r_b,
                    &mut ws.qr_b_perm,
                    &mut ws.qr_y_buf,
                    &mut ws.qr_z_buf,
                    &mut ws.qr_beta_rb,
                )?;
                let dst = if out_is_aff {
                    &mut ws.d_beta_aff
                } else {
                    &mut ws.d_beta
                };
                for j in 0..p {
                    let val = ws.qr_beta_ls[j] / scales[j] - ws.qr_beta_rb[j];
                    if !val.is_finite() {
                        return Err(QregError::InfeasibleProblem {
                            context: "Frisch-Newton WeightedQr non-finite step",
                        });
                    }
                    dst[j] = val;
                }
                Ok(())
            }
            Self::CholeskyInPlace(_) => {
                xt_y_into(
                    x_eq_data,
                    n,
                    p,
                    &ws.qv_buf,
                    &mut ws.rhs_buf,
                    &mut ws.p_comps,
                    &mut ws.p_blk,
                );
                for j in 0..p {
                    ws.rhs_buf[j] -= ws.r_b[j];
                }
                let dst = if out_is_aff {
                    &mut ws.d_beta_aff
                } else {
                    &mut ws.d_beta
                };
                cholesky_solve_raw(&ws.l_buf, p, &ws.rhs_buf, &mut ws.y_tri_buf, dst)
            }
            Self::Ldlt(l) => {
                xt_y_into(
                    x_eq_data,
                    n,
                    p,
                    &ws.qv_buf,
                    &mut ws.rhs_buf,
                    &mut ws.p_comps,
                    &mut ws.p_blk,
                );
                for j in 0..p {
                    ws.rhs_buf[j] -= ws.r_b[j];
                }
                let sol = l.solve(&ws.rhs_buf)?;
                let dst = if out_is_aff {
                    &mut ws.d_beta_aff
                } else {
                    &mut ws.d_beta
                };
                dst.copy_from_slice(&sol);
                Ok(())
            }
        }
    }
}

fn decompose_weighted_qr(
    xs: &[f64],
    n: usize,
    p: usize,
    q_diag: &[f64],
    wx_buf: &mut Vec<f64>,
) -> QregResult<(QrFactor, Vec<f64>)> {
    if wx_buf.len() != n * p {
        wx_buf.resize(n * p, 0.0);
    }
    for i in 0..n {
        let sq = q_diag[i].max(0.0).sqrt();
        let src = &xs[i * p..(i + 1) * p];
        let dst = &mut wx_buf[i * p..(i + 1) * p];
        if sq == 0.0 {
            dst.fill(0.0);
        } else {
            for j in 0..p {
                dst[j] = sq * src[j];
            }
        }
    }
    let wx_mat = Matrix::new(n, p, std::mem::take(wx_buf))?;
    let eq_res = equilibrate_columns(&wx_mat);
    let qr_res = eq_res.and_then(|eq| {
        let scales = eq.scales;
        let qr = QrFactor::decompose(&eq.matrix)?;
        Ok((qr, scales))
    });
    *wx_buf = vec![0.0_f64; n * p];
    qr_res
}

fn solve_weighted_qr_gram_into(
    qr: &QrFactor,
    scales: &[f64],
    rhs: &[f64],
    b_perm: &mut [f64],
    y: &mut [f64],
    z: &mut [f64],
    out: &mut [f64],
) -> QregResult<()> {
    let p = qr.qr.ncols();
    if rhs.len() != p || scales.len() != p {
        return Err(QregError::DimensionMismatch {
            context: "solve_weighted_qr_gram",
            expected: p,
            got: rhs.len(),
        });
    }
    if qr.rank < p {
        return Err(QregError::RankDeficient {
            context: "solve_weighted_qr_gram",
            rank: qr.rank,
            cols: p,
        });
    }
    let r = qr.qr.as_slice();
    for (k, &col) in qr.col_perm.iter().enumerate() {
        b_perm[k] = rhs[col] / scales[col];
    }
    // Forward solve R^T y = b_perm
    for i in 0..p {
        let mut sum = b_perm[i];
        for k in 0..i {
            sum -= r[k * p + i] * y[k];
        }
        let diag = r[i * p + i];
        if diag == 0.0 || !diag.is_finite() {
            return Err(QregError::SingularMatrix {
                context: "solve_weighted_qr_gram (forward)",
            });
        }
        y[i] = sum / diag;
    }
    // Backward solve R z = y
    for i in (0..p).rev() {
        let mut sum = y[i];
        for k in (i + 1)..p {
            sum -= r[i * p + k] * z[k];
        }
        let diag = r[i * p + i];
        let zi = sum / diag;
        if !zi.is_finite() {
            return Err(QregError::SingularMatrix {
                context: "solve_weighted_qr_gram (backward)",
            });
        }
        z[i] = zi;
    }
    for (&col, &zk) in qr.col_perm.iter().zip(z.iter()) {
        out[col] = zk / scales[col];
    }
    Ok(())
}

fn validate_inputs(
    y: &[f64],
    x: &Matrix,
    tau: f64,
    weights: Option<&[f64]>,
    gamma: Option<&[f64]>,
    config: &SolverConfig,
) -> QregResult<()> {
    config.validate()?;
    if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
        return Err(QregError::InvalidQuantile { tau });
    }
    let n = y.len();
    let p = x.ncols();
    if p == 0 || n <= p {
        return Err(QregError::InsufficientObservations { n, p });
    }
    if x.nrows() != n {
        return Err(QregError::DimensionMismatch {
            context: "fit_frisch_newton (X rows vs y)",
            expected: n,
            got: x.nrows(),
        });
    }
    for (idx, &v) in y.iter().enumerate() {
        if !v.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "fit_frisch_newton (y)",
                index: idx,
            });
        }
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(QregError::DimensionMismatch {
                context: "fit_frisch_newton (weights vs y)",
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
    if let Some(g) = gamma {
        if g.len() != p {
            return Err(QregError::DimensionMismatch {
                context: "fit_frisch_newton (gamma vs X cols)",
                expected: p,
                got: g.len(),
            });
        }
        for (idx, &val) in g.iter().enumerate() {
            if !val.is_finite() {
                return Err(QregError::NonFiniteInput {
                    context: "fit_frisch_newton (gamma)",
                    index: idx,
                });
            }
        }
    }
    Ok(())
}

fn absorb_weights_cow<'a>(
    y: &'a [f64],
    x: &'a Matrix,
    weights: Option<&[f64]>,
) -> QregResult<(Cow<'a, [f64]>, Cow<'a, Matrix>)> {
    let n = y.len();
    let p = x.ncols();
    match weights {
        None => Ok((Cow::Borrowed(y), Cow::Borrowed(x))),
        Some(w) => {
            let mut wy = Vec::with_capacity(n);
            let mut wx = vec![0.0_f64; n * p];
            let x_data = x.as_slice();
            for i in 0..n {
                let wi = w[i];
                wy.push(wi * y[i]);
                let src = &x_data[i * p..(i + 1) * p];
                let dst = &mut wx[i * p..(i + 1) * p];
                for j in 0..p {
                    dst[j] = wi * src[j];
                }
            }
            Ok((Cow::Owned(wy), Cow::Owned(Matrix::new(n, p, wx)?)))
        }
    }
}

fn absorb_weights_y_cow<'a>(y: &'a [f64], weights: Option<&[f64]>) -> Cow<'a, [f64]> {
    match weights {
        None => Cow::Borrowed(y),
        Some(w) => {
            let mut wy = Vec::with_capacity(y.len());
            for (&yi, &wi) in y.iter().zip(w.iter()) {
                wy.push(wi * yi);
            }
            Cow::Owned(wy)
        }
    }
}

fn compute_null_check_loss(y: &[f64], weights: Option<&[f64]>, tau: f64) -> QregResult<f64> {
    let q0 = match weights {
        Some(w) => weighted_quantile(y, w, tau)?,
        None => sample_quantile(y, tau)?,
    };
    const BLOCK: usize = 1024;
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    if let Some(w) = weights {
        for (yb, wb) in y.chunks(BLOCK).zip(w.chunks(BLOCK)) {
            let (y_ch, y_rem) = yb.as_chunks::<4>();
            let (w_ch, w_rem) = wb.as_chunks::<4>();
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (yc, wc) in y_ch.iter().zip(w_ch.iter()) {
                s0 += wc[0] * check_loss(yc[0] - q0, tau);
                s1 += wc[1] * check_loss(yc[1] - q0, tau);
                s2 += wc[2] * check_loss(yc[2] - q0, tau);
                s3 += wc[3] * check_loss(yc[3] - q0, tau);
            }
            let mut bsum = (s0 + s1) + (s2 + s3);
            for (&yi, &wi) in y_rem.iter().zip(w_rem.iter()) {
                bsum += wi * check_loss(yi - q0, tau);
            }
            let adj = bsum - comp;
            let t = sum + adj;
            comp = (t - sum) - adj;
            sum = t;
        }
    } else {
        for yb in y.chunks(BLOCK) {
            let (y_ch, y_rem) = yb.as_chunks::<4>();
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for yc in y_ch {
                s0 += check_loss(yc[0] - q0, tau);
                s1 += check_loss(yc[1] - q0, tau);
                s2 += check_loss(yc[2] - q0, tau);
                s3 += check_loss(yc[3] - q0, tau);
            }
            let mut bsum = (s0 + s1) + (s2 + s3);
            for &yi in y_rem {
                bsum += check_loss(yi - q0, tau);
            }
            let adj = bsum - comp;
            let t = sum + adj;
            comp = (t - sum) - adj;
            sum = t;
        }
    }
    Ok(sum)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_dz_dw_safe(
    d: f64,
    s: f64,
    z: f64,
    w: f64,
    rdz: f64,
    rsw: f64,
    ru: f64,
    rc_xdb: f64,
) -> (f64, f64) {
    let p1 = z * s;
    let p2 = w * d;
    let denom = p1 + p2;
    if denom > 1e-250 && denom.is_finite() {
        let inv_den = 1.0 / denom;
        let common = w * rdz + z * (rsw - w * ru);
        let dz = (common - p1 * rc_xdb) * inv_den;
        let dw = (common + p2 * rc_xdb) * inv_den;
        if dz.is_finite() && dw.is_finite() {
            return (dz, dw);
        }
    }
    let sz = z.max(w);
    let sd = d.max(s);
    if sz <= 0.0 || sd <= 0.0 || !sz.is_finite() || !sd.is_finite() {
        return (0.0, 0.0);
    }
    let zn = z / sz;
    let wn = w / sz;
    let dn = d / sd;
    let sn = s / sd;
    let p1n = zn * sn;
    let p2n = wn * dn;
    let den_n = p1n + p2n;
    if den_n <= 0.0 || !den_n.is_finite() {
        return (0.0, 0.0);
    }
    let inv_den_n = 1.0 / den_n;
    let common_n = wn * (rdz / sd) + zn * ((rsw - w * ru) / sd);
    let dz = (common_n - p1n * rc_xdb) * inv_den_n;
    let dw = (common_n + p2n * rc_xdb) * inv_den_n;
    (
        if dz.is_finite() { dz } else { 0.0 },
        if dw.is_finite() { dw } else { 0.0 },
    )
}

#[inline]
fn max_step_length(a: &[f64], da: &[f64], b: &[f64], db: &[f64]) -> f64 {
    let mut step = 1.0_f64;
    for (&ai, &dai) in a.iter().zip(da.iter()) {
        if dai < 0.0 {
            let ratio = -ai / dai;
            if ratio < step {
                step = ratio;
            }
        }
    }
    for (&bi, &dbi) in b.iter().zip(db.iter()) {
        if dbi < 0.0 {
            let ratio = -bi / dbi;
            if ratio < step {
                step = ratio;
            }
        }
    }
    step.clamp(0.0, 1.0)
}

#[inline]
fn damped_step_length(a: &[f64], da: &[f64], b: &[f64], db: &[f64], damp: f64) -> f64 {
    let mut raw = f64::INFINITY;
    for (&ai, &dai) in a.iter().zip(da.iter()) {
        if dai < 0.0 {
            let ratio = -ai / dai;
            if ratio < raw {
                raw = ratio;
            }
        }
    }
    for (&bi, &dbi) in b.iter().zip(db.iter()) {
        if dbi < 0.0 {
            let ratio = -bi / dbi;
            if ratio < raw {
                raw = ratio;
            }
        }
    }
    if raw.is_infinite() {
        1.0
    } else {
        (damp * raw).clamp(0.0, 1.0)
    }
}

/// Direct Frisch–Newton primal-dual interior-point solver with Mehrotra predictor-corrector
/// (no preprocessing/globbing).
pub fn fit_frisch_newton(
    y: &[f64],
    x: &Matrix,
    tau: f64,
    weights: Option<&[f64]>,
    gamma: Option<&[f64]>,
    config: &SolverConfig,
) -> QregResult<QregFit> {
    validate_inputs(y, x, tau, weights, gamma, config)?;
    let n = y.len();
    let p = x.ncols();

    // Fuse weight absorption + column equilibration into a single pass (zero copy when unweighted)
    let tilde_y = absorb_weights_y_cow(y, weights);
    let (x_eq_owned, scales): (Cow<'_, Matrix>, Vec<f64>) = if config.equilibrate_columns {
        let eq = equilibrate_columns_weighted(x, weights)?;
        (Cow::Owned(eq.matrix), eq.scales)
    } else {
        let (_, tx) = absorb_weights_cow(y, x, weights)?;
        (tx, vec![1.0_f64; p])
    };
    let x_eq: &Matrix = x_eq_owned.as_ref();
    let x_eq_data = x_eq.as_slice();
    let ty = tilde_y.as_ref();

    let gamma_eq: Vec<f64> = match gamma {
        Some(g) => g
            .iter()
            .zip(scales.iter())
            .map(|(&gj, &cj)| gj / cj)
            .collect(),
        None => vec![0.0_f64; p],
    };

    // Dual equality right-hand side: b_eq = (1 - tau) * X_eq^T * 1 - gamma_eq
    let xt_ones = xt_col_sums(x_eq);
    let mut b_eq = vec![0.0_f64; p];
    for j in 0..p {
        b_eq[j] = (1.0 - tau) * xt_ones[j] - gamma_eq[j];
    }

    // Initialization via column-pivoted Householder QR OLS (checks full column rank)
    let qr = QrFactor::decompose(x_eq)?;
    let mut beta_eq = qr.solve_least_squares(ty)?;
    let mut ws = SolverWorkspace::new(n, p);
    mat_vec_into(x_eq_data, n, p, &beta_eq, &mut ws.x_beta);
    let mut r0_sq = 0.0_f64;
    for (&yi, &xb) in ty.iter().zip(ws.x_beta.iter()) {
        let ri = yi - xb;
        r0_sq += ri * ri;
    }
    let y_norm = norm2(ty);
    let y_floor = y_norm.clamp(1e-30, 1.0);
    let delta0 = (0.1 * (r0_sq / (n as f64)).sqrt()).max(1e-2 * y_floor);

    let mut d = vec![1.0 - tau; n];
    let mut s = vec![tau; n];
    let mut w = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    for (&yi, &xb) in ty.iter().zip(ws.x_beta.iter()) {
        let ri = yi - xb;
        w.push(ri.max(0.0) + delta0);
        z.push((-ri).max(0.0) + delta0);
    }

    let b_norm = norm2(&b_eq);
    let n_sqrt = (n as f64).sqrt();
    let two_n = 2.0 * (n as f64);

    let mut iterations = 0_usize;
    let mut final_rel_gap = f64::INFINITY;
    let mut final_rel_primal = f64::INFINITY;
    let mut final_rel_dual = f64::INFINITY;
    let mut converged = false;
    let mut stalled_infeasible = 0_usize;

    for iter in 1..=config.max_iter {
        iterations = iter;

        // 1. Evaluate KKT residuals and duality gap (zero heap allocations)
        xt_y_into(
            x_eq_data,
            n,
            p,
            &d,
            &mut ws.xt_d,
            &mut ws.p_comps,
            &mut ws.p_blk,
        );
        for ((rb, &bj), &xtd) in ws.r_b.iter_mut().zip(b_eq.iter()).zip(ws.xt_d.iter()) {
            *rb = bj - xtd;
        }
        mat_vec_into(x_eq_data, n, p, &beta_eq, &mut ws.x_beta);
        for i in 0..n {
            ws.r_u[i] = 1.0 - d[i] - s[i];
            ws.r_c[i] = ty[i] - ws.x_beta[i] - w[i] + z[i];
        }

        let gap = dot_kahan(&d, &z)? + dot_kahan(&s, &w)?;
        let mu = gap / two_n;

        let obj_p =
            tau * kahan_sum(&w) + (1.0 - tau) * kahan_sum(&z) - dot_kahan(&gamma_eq, &beta_eq)?;
        let one_minus_tau = 1.0 - tau;
        let mut obj_d = 0.0_f64;
        let mut obj_d_comp = 0.0_f64;
        for i in 0..n {
            let term = ty[i] * (d[i] - one_minus_tau);
            let adj = term - obj_d_comp;
            let t = obj_d + adj;
            obj_d_comp = (t - obj_d) - adj;
            obj_d = t;
        }

        if !gap.is_finite() || !obj_p.is_finite() || !obj_d.is_finite() {
            return Err(QregError::InfeasibleProblem {
                context: "fit_frisch_newton (non-finite objective or duality gap)",
            });
        }

        let rel_gap = gap.abs() / (y_floor + obj_p.abs() + obj_d.abs());
        let rel_primal = norm2(&ws.r_c) / (y_floor + y_norm);
        let rel_dual = norm2(&ws.r_b) / (1.0 + b_norm);
        let rel_u = norm2(&ws.r_u) / (1.0 + n_sqrt);

        final_rel_gap = rel_gap;
        final_rel_primal = rel_primal;
        final_rel_dual = rel_dual;

        if rel_gap < config.tol
            && rel_primal < config.tol
            && rel_dual < config.tol
            && rel_u < config.tol
        {
            converged = true;
            break;
        }

        // Infeasibility / unboundedness check (particularly for perturbed LPs)
        let beta_norm = norm2(&beta_eq);
        if !beta_norm.is_finite()
            || beta_norm > 1e11 * (1.0 + y_norm)
            || (gamma.is_some() && iter >= 15 && obj_p < -1e8 * (1.0 + y_norm) && rel_dual > 1e-4)
        {
            return Err(QregError::InfeasibleProblem {
                context: "fit_frisch_newton (primal unbounded / dual infeasible)",
            });
        }

        // 2. Build overflow/underflow-safe barrier scaling factors:
        //      q_i = d_i * s_i / (z_i * s_i + w_i * d_i),
        //      q_over_d_i = q_i / d_i = s_i / (z_i * s_i + w_i * d_i),
        //      q_over_s_i = q_i / s_i = d_i / (z_i * s_i + w_i * d_i),
        //    which analytically cancel division by tiny d_i or s_i near the LP boundary.
        //    When q_raw > q_cap, scale q_over_d and q_over_s by the same factor q_cap / q_raw
        //    so M = X^T Q X and rhs = X^T Q v - r_b remain algebraically consistent.
        let q_cap = 1e14_f64;
        let mut any_q_capped = false;
        for i in 0..n {
            let (di, si, zi, wi) = (d[i], s[i], z[i], w[i]);
            let p1 = zi * si;
            let p2 = wi * di;
            let denom = p1 + p2;
            let (qi, qd, qs) = if denom > 1e-250 && denom.is_finite() {
                let inv_den = 1.0 / denom;
                let q_raw = di * si * inv_den;
                if q_raw > q_cap {
                    any_q_capped = true;
                    let ratio = q_cap / q_raw;
                    (q_cap, si * inv_den * ratio, di * inv_den * ratio)
                } else {
                    (q_raw, si * inv_den, di * inv_den)
                }
            } else {
                // Rescale (z_i, w_i) and (d_i, s_i) independently to prevent underflow/overflow
                let sz = zi.max(wi);
                let sd = di.max(si);
                if sz <= 0.0 || sd <= 0.0 || !sz.is_finite() || !sd.is_finite() {
                    if sz.is_nan() || sd.is_nan() {
                        return Err(QregError::InfeasibleProblem {
                            context: "fit_frisch_newton (NaN barrier scaling)",
                        });
                    }
                    if sz <= 0.0 && di > 0.0 && si > 0.0 {
                        any_q_capped = true;
                        (q_cap, (q_cap / di).min(1e300), (q_cap / si).min(1e300))
                    } else {
                        (0.0, 0.0, 0.0)
                    }
                } else {
                    let zn = zi / sz;
                    let wn = wi / sz;
                    let dn = di / sd;
                    let sn = si / sd;
                    let dn_s = zn * sn + wn * dn;
                    if dn_s <= 0.0 || !dn_s.is_finite() {
                        (0.0, 0.0, 0.0)
                    } else {
                        let inv_dn = 1.0 / dn_s;
                        let q_raw = (dn * sn * inv_dn) * (sd / sz);
                        let qd_raw = (sn * inv_dn) / sz;
                        let qs_raw = (dn * inv_dn) / sz;
                        let (q_val, qd_val, qs_val) = if q_raw > q_cap {
                            any_q_capped = true;
                            let ratio = q_cap / q_raw;
                            (q_cap, qd_raw * ratio, qs_raw * ratio)
                        } else {
                            (q_raw, qd_raw, qs_raw)
                        };
                        (
                            if q_val.is_finite() { q_val } else { 0.0 },
                            if qd_val.is_finite() { qd_val } else { 0.0 },
                            if qs_val.is_finite() { qs_val } else { 0.0 },
                        )
                    }
                }
            };
            ws.q_diag[i] = qi;
            ws.q_over_d[i] = qd;
            ws.q_over_s[i] = qs;
        }
        xt_w_x_into(
            x_eq_data,
            n,
            p,
            &ws.q_diag,
            &mut ws.m_buf,
            &mut ws.gram_sums,
            &mut ws.gram_comps,
            &mut ws.gram_blk,
        );
        let factor =
            NormalFactor::decompose(x_eq_data, n, p, &mut ws, config.allow_regularized_fallback)?;

        // 3. Affine-scaling predictor step (zero allocation, cancellation-free dz/dw)
        //    r_dz_aff = -d*z, r_sw_aff = -s*w  =>  q_i * v_aff_i = q_i*(r_c - z + w) + q_over_s*w*r_u
        for i in 0..n {
            ws.qv_buf[i] =
                ws.q_diag[i] * (ws.r_c[i] - z[i] + w[i]) + ws.q_over_s[i] * (w[i] * ws.r_u[i]);
        }
        factor.solve_kkt_into(x_eq_data, n, p, &mut ws, true)?;
        mat_vec_into(x_eq_data, n, p, &ws.d_beta_aff, &mut ws.x_db);

        for i in 0..n {
            let rc_xdb = ws.r_c[i] - ws.x_db[i];
            let ddi = ws.qv_buf[i] - ws.q_diag[i] * ws.x_db[i];
            let dsi = ws.r_u[i] - ddi;
            let rdz_a = -d[i] * z[i];
            let rsw_a = -s[i] * w[i];
            let (dzi, dwi) = if ws.q_diag[i] >= q_cap {
                let dz_raw = (rdz_a - z[i] * ddi) / d[i];
                let dw_raw = (rsw_a - w[i] * dsi) / s[i];
                if dz_raw.is_finite() && dw_raw.is_finite() {
                    (dz_raw, dw_raw)
                } else {
                    compute_dz_dw_safe(d[i], s[i], z[i], w[i], rdz_a, rsw_a, ws.r_u[i], rc_xdb)
                }
            } else {
                compute_dz_dw_safe(d[i], s[i], z[i], w[i], rdz_a, rsw_a, ws.r_u[i], rc_xdb)
            };
            ws.dd_aff[i] = ddi;
            ws.ds_aff[i] = dsi;
            ws.dz_aff[i] = dzi;
            ws.dw_aff[i] = dwi;
        }

        let alpha_p_aff = max_step_length(&d, &ws.dd_aff, &s, &ws.ds_aff);
        let alpha_d_aff = max_step_length(&z, &ws.dz_aff, &w, &ws.dw_aff);

        // Affine complementarity measure mu_aff
        let mut gap_aff = 0.0_f64;
        let mut gap_aff_comp = 0.0_f64;
        for i in 0..n {
            let di = d[i] + alpha_p_aff * ws.dd_aff[i];
            let si = s[i] + alpha_p_aff * ws.ds_aff[i];
            let zi = z[i] + alpha_d_aff * ws.dz_aff[i];
            let wi = w[i] + alpha_d_aff * ws.dw_aff[i];
            let term = di * zi + si * wi;
            let adj = term - gap_aff_comp;
            let t = gap_aff + adj;
            gap_aff_comp = (t - gap_aff) - adj;
            gap_aff = t;
        }
        let mu_aff = (gap_aff / two_n).max(0.0);

        // Early accept only if pure affine full step used an exact unshifted, uncapped
        // factorization AND post-step KKT residuals satisfy config.tol directly.
        if !any_q_capped && !factor.is_regularized() && alpha_p_aff >= 1.0 && alpha_d_aff >= 1.0 {
            let est_rel_gap = gap_aff.abs() / (y_floor + obj_p.abs() + obj_d.abs());
            if est_rel_gap < config.tol
                && rel_primal < config.tol
                && rel_dual < config.tol
                && rel_u < config.tol
            {
                let mut cand_d = Vec::with_capacity(n);
                let mut cand_s = Vec::with_capacity(n);
                let mut cand_z = Vec::with_capacity(n);
                let mut cand_w = Vec::with_capacity(n);
                for i in 0..n {
                    cand_d.push((d[i] + ws.dd_aff[i]).max(0.0));
                    cand_s.push((s[i] + ws.ds_aff[i]).max(0.0));
                    cand_z.push((z[i] + ws.dz_aff[i]).max(0.0));
                    cand_w.push((w[i] + ws.dw_aff[i]).max(0.0));
                }
                let mut cand_beta = beta_eq.clone();
                for (bj, &db) in cand_beta.iter_mut().zip(ws.d_beta_aff.iter()) {
                    *bj += db;
                }
                xt_y_into(
                    x_eq_data,
                    n,
                    p,
                    &cand_d,
                    &mut ws.xt_d,
                    &mut ws.p_comps,
                    &mut ws.p_blk,
                );
                for ((rb, &bj), &xtd) in ws.r_b.iter_mut().zip(b_eq.iter()).zip(ws.xt_d.iter()) {
                    *rb = bj - xtd;
                }
                mat_vec_into(x_eq_data, n, p, &cand_beta, &mut ws.x_beta);
                for i in 0..n {
                    ws.r_u[i] = 1.0 - cand_d[i] - cand_s[i];
                    ws.r_c[i] = ty[i] - ws.x_beta[i] - cand_w[i] + cand_z[i];
                }
                let post_gap = dot_kahan(&cand_d, &cand_z)? + dot_kahan(&cand_s, &cand_w)?;
                let post_obj_p = tau * kahan_sum(&cand_w) + one_minus_tau * kahan_sum(&cand_z)
                    - dot_kahan(&gamma_eq, &cand_beta)?;
                let mut post_obj_d = 0.0_f64;
                let mut post_obj_d_comp = 0.0_f64;
                for i in 0..n {
                    let term = ty[i] * (cand_d[i] - one_minus_tau);
                    let adj = term - post_obj_d_comp;
                    let t = post_obj_d + adj;
                    post_obj_d_comp = (t - post_obj_d) - adj;
                    post_obj_d = t;
                }
                let post_rel_gap = post_gap.abs() / (y_floor + post_obj_p.abs() + post_obj_d.abs());
                let post_rel_primal = norm2(&ws.r_c) / (y_floor + y_norm);
                let post_rel_dual = norm2(&ws.r_b) / (1.0 + b_norm);
                let post_rel_u = norm2(&ws.r_u) / (1.0 + n_sqrt);
                if post_rel_gap < config.tol
                    && post_rel_primal < config.tol
                    && post_rel_dual < config.tol
                    && post_rel_u < config.tol
                {
                    d = cand_d;
                    beta_eq = cand_beta;
                    final_rel_gap = post_rel_gap;
                    final_rel_primal = post_rel_primal;
                    final_rel_dual = post_rel_dual;
                    converged = true;
                    break;
                }
                // Restore pre-step KKT residuals before continuing to Mehrotra corrector
                xt_y_into(
                    x_eq_data,
                    n,
                    p,
                    &d,
                    &mut ws.xt_d,
                    &mut ws.p_comps,
                    &mut ws.p_blk,
                );
                for ((rb, &bj), &xtd) in ws.r_b.iter_mut().zip(b_eq.iter()).zip(ws.xt_d.iter()) {
                    *rb = bj - xtd;
                }
                mat_vec_into(x_eq_data, n, p, &beta_eq, &mut ws.x_beta);
                for i in 0..n {
                    ws.r_u[i] = 1.0 - d[i] - s[i];
                    ws.r_c[i] = ty[i] - ws.x_beta[i] - w[i] + z[i];
                }
            }
        }

        let sigma = if mu > 0.0 {
            (mu_aff / mu).powi(3).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 4. Combined Mehrotra predictor-corrector step (reusing cached factorization of M)
        let target_mu = sigma * mu;
        for i in 0..n {
            let rdz = target_mu - d[i] * z[i] - ws.dd_aff[i] * ws.dz_aff[i];
            let rsw = target_mu - s[i] * w[i] - ws.ds_aff[i] * ws.dw_aff[i];
            ws.r_dz_cc[i] = rdz;
            ws.r_sw_cc[i] = rsw;
            ws.qv_buf[i] = ws.q_diag[i] * ws.r_c[i] + ws.q_over_d[i] * rdz
                - ws.q_over_s[i] * (rsw - w[i] * ws.r_u[i]);
        }
        factor.solve_kkt_into(x_eq_data, n, p, &mut ws, false)?;
        mat_vec_into(x_eq_data, n, p, &ws.d_beta, &mut ws.x_db);

        for i in 0..n {
            let rc_xdb = ws.r_c[i] - ws.x_db[i];
            let ddi = ws.qv_buf[i] - ws.q_diag[i] * ws.x_db[i];
            let dsi = ws.r_u[i] - ddi;
            let (dzi, dwi) = if ws.q_diag[i] >= q_cap {
                let dz_raw = (ws.r_dz_cc[i] - z[i] * ddi) / d[i];
                let dw_raw = (ws.r_sw_cc[i] - w[i] * dsi) / s[i];
                if dz_raw.is_finite() && dw_raw.is_finite() {
                    (dz_raw, dw_raw)
                } else {
                    compute_dz_dw_safe(
                        d[i],
                        s[i],
                        z[i],
                        w[i],
                        ws.r_dz_cc[i],
                        ws.r_sw_cc[i],
                        ws.r_u[i],
                        rc_xdb,
                    )
                }
            } else {
                compute_dz_dw_safe(
                    d[i],
                    s[i],
                    z[i],
                    w[i],
                    ws.r_dz_cc[i],
                    ws.r_sw_cc[i],
                    ws.r_u[i],
                    rc_xdb,
                )
            };
            ws.dd[i] = ddi;
            ws.ds[i] = dsi;
            ws.dz[i] = dzi;
            ws.dw[i] = dwi;
        }

        // 5. Damped fraction-to-the-boundary step lengths
        let alpha_p = damped_step_length(&d, &ws.dd, &s, &ws.ds, config.damp_factor);
        let alpha_d = damped_step_length(&z, &ws.dz, &w, &ws.dw, config.damp_factor);

        if gamma.is_some() && rel_dual > 1e-2 && alpha_p < 1e-7 && alpha_d < 1e-7 {
            stalled_infeasible += 1;
            if stalled_infeasible >= 10 {
                return Err(QregError::InfeasibleProblem {
                    context: "fit_frisch_newton (stalled with dual infeasibility)",
                });
            }
        } else {
            stalled_infeasible = 0;
        }

        // 6. Update iterates with strict positivity floor and explicit NaN/Inf guard
        for i in 0..n {
            let nd = d[i] + alpha_p * ws.dd[i];
            let ns = s[i] + alpha_p * ws.ds[i];
            let nz = z[i] + alpha_d * ws.dz[i];
            let nw = w[i] + alpha_d * ws.dw[i];
            if !nd.is_finite() || !ns.is_finite() || !nz.is_finite() || !nw.is_finite() {
                return Err(QregError::InfeasibleProblem {
                    context: "fit_frisch_newton (non-finite iterate update)",
                });
            }
            d[i] = nd.max(1e-300);
            s[i] = ns.max(1e-300);
            z[i] = nz.max(1e-300);
            w[i] = nw.max(1e-300);
        }
        for (bj, &db) in beta_eq.iter_mut().zip(ws.d_beta.iter()) {
            let nb = *bj + alpha_d * db;
            if !nb.is_finite() {
                return Err(QregError::InfeasibleProblem {
                    context: "fit_frisch_newton (non-finite beta update)",
                });
            }
            *bj = nb;
        }
    }

    if !converged {
        if gamma.is_some() && final_rel_dual > 1e-3 {
            return Err(QregError::InfeasibleProblem {
                context: "fit_frisch_newton (dual perturbation outside feasible polytope)",
            });
        }
        return Err(QregError::NonConvergence {
            tau,
            iterations,
            duality_gap: final_rel_gap,
        });
    }

    // Unscale coefficients back to original X coordinates
    let mut raw_coefficients = Vec::with_capacity(p);
    for j in 0..p {
        let bj = beta_eq[j] / scales[j];
        if !bj.is_finite() {
            return Err(QregError::InfeasibleProblem {
                context: "fit_frisch_newton (non-finite unscaled coefficient)",
            });
        }
        raw_coefficients.push(bj);
    }

    // For unperturbed problems with a non-unique flat optimal face (rank(X_B) < p),
    // center along ker(X_B) to the unique logarithmic-barrier analytic center so direct
    // and preprocessed solves agree identically on degenerate faces as well as unique vertices.
    let coefficients = if gamma.is_none() {
        polish_flat_face_analytic_center_eq(ty, x_eq, &scales, &d, tau, &raw_coefficients)
            .unwrap_or(raw_coefficients)
    } else {
        raw_coefficients
    };

    let fitted_values = mat_vec(x, &coefficients)?;
    let mut residuals = Vec::with_capacity(n);
    for i in 0..n {
        residuals.push(y[i] - fitted_values[i]);
    }
    let loss = check_loss_objective(y, x, &coefficients, weights, tau)?;
    let null_loss = compute_null_check_loss(y, weights, tau)?;
    let pseudo_r1 = if null_loss > 0.0 {
        1.0 - loss / null_loss
    } else {
        0.0
    };

    Ok(QregFit {
        tau,
        coefficients,
        residuals,
        fitted_values,
        dual_solution: d,
        check_loss: loss,
        null_check_loss: null_loss,
        pseudo_r1,
        iterations,
        duality_gap: final_rel_gap,
        primal_residual: final_rel_primal,
        dual_residual: final_rel_dual,
        n_obs: n,
        n_params: p,
        used_preprocessing: false,
        glob_fixup_rounds: 0,
    })
}

/// Portnoy–Koenker (1997) exact globbing-preprocessed Frisch–Newton solver with KKT sign
/// verification and fix-up loop.
pub fn fit_frisch_newton_preprocessed(
    y: &[f64],
    x: &Matrix,
    tau: f64,
    weights: Option<&[f64]>,
    config: &SolverConfig,
) -> QregResult<QregFit> {
    validate_inputs(y, x, tau, weights, None, config)?;
    let n = y.len();
    let p = x.ncols();

    if n < config.preprocessing_min_n || n <= 5 * p {
        return fit_frisch_newton(y, x, tau, weights, None, config);
    }

    let (tilde_y_cow, tilde_x_cow) = absorb_weights_cow(y, x, weights)?;
    let tilde_y = tilde_y_cow.as_ref();
    let tilde_x = tilde_x_cow.as_ref();

    // 1. Deterministic pilot subsample S_0 of size m = min(n/2, max(5p, ceil(0.8 * (pn)^(2/3))))
    let m_raw = (0.8 * ((p * n) as f64).powf(2.0 / 3.0)).ceil() as usize;
    let m = m_raw.max(5 * p).min(n / 2);
    let mut rng = Rng::seed_from_u64(config.preprocessing_seed ^ tau.to_bits());
    let pilot_idx = rng.sample_without_replacement(n, m)?;

    let mut y_pilot = Vec::with_capacity(m);
    for &idx in &pilot_idx {
        y_pilot.push(tilde_y[idx]);
    }
    let x_pilot = tilde_x.select_rows(&pilot_idx)?;

    let pilot_cfg = SolverConfig {
        tol: config.tol.max(1e-7),
        use_preprocessing: false,
        ..config.clone()
    };
    let pilot_fit = match fit_frisch_newton(&y_pilot, &x_pilot, tau, None, None, &pilot_cfg) {
        Ok(f) => f,
        Err(_) => return fit_frisch_newton(y, x, tau, weights, None, config),
    };

    // Pilot inverse Gram matrix G_0 = (X_{S_0}^T X_{S_0})^{-1}
    let pilot_ones = vec![1.0_f64; m];
    let gram_pilot = xt_w_x(&x_pilot, &pilot_ones)?;
    let g0_inv = match CholeskyFactor::decompose(&gram_pilot, true).and_then(|c| c.inverse()) {
        Ok(inv) => inv,
        Err(_) => return fit_frisch_newton(y, x, tau, weights, None, config),
    };

    // 2. Confidence band partition using leverage ell_i = sqrt(x_i^T G_0 x_i)
    //    Center the middle band around the tau-th quantile of signed standardized residuals
    //    (Portnoy & Koenker 1997, Section 4) so neither J_L nor J_H over-commits in tail quantiles.
    let pilot_pred = mat_vec(tilde_x, &pilot_fit.coefficients)?;
    let mut signed_scores = Vec::with_capacity(n);
    let g0_slice = g0_inv.as_slice();
    let tx_slice = tilde_x.as_slice();

    for i in 0..n {
        let row = &tx_slice[i * p..(i + 1) * p];
        let mut quad = 0.0_f64;
        for j in 0..p {
            let g0_row = &g0_slice[j * p..(j + 1) * p];
            let diag_term = g0_row[j] * row[j] * row[j];
            let off_sum = dot_unrolled4(&g0_row[j + 1..p], &row[j + 1..p]);
            quad += diag_term + 2.0 * row[j] * off_sum;
        }
        let ell = quad.max(1e-18).sqrt();
        let ri = tilde_y[i] - pilot_pred[i];
        signed_scores.push((ri / ell, i));
    }

    let target_m = ((3.0 * ((p * n) as f64).sqrt()).ceil() as usize)
        .max(5 * p)
        .min(n / 2);
    let half_m = (target_m / 2).max(1);
    let center = ((tau * (n as f64)).round() as usize).clamp(0, n.saturating_sub(1));
    let lo_rank = center.saturating_sub(half_m);
    let hi_rank = (center + half_m).min(n.saturating_sub(1));

    // O(n) dual-order-statistic partition instead of O(n log n) full sort
    signed_scores.select_nth_unstable_by(hi_rank, |a, b| a.0.total_cmp(&b.0));
    let hi_thresh = signed_scores[hi_rank].0;
    let lo_slice = &mut signed_scores[..=hi_rank];
    let lo_idx = lo_rank.min(lo_slice.len() - 1);
    lo_slice.select_nth_unstable_by(lo_idx, |a, b| a.0.total_cmp(&b.0));
    let lo_thresh = lo_slice[lo_idx].0;

    // State per observation: -1 = J_L, 0 = J_M, +1 = J_H
    let mut part = vec![0_i8; n];
    let mut x_l = vec![0.0_f64; p];
    let mut x_l_comp = vec![0.0_f64; p];
    let mut x_h = vec![0.0_f64; p];
    let mut x_h_comp = vec![0.0_f64; p];
    let mut n_mid = 0_usize;
    let mut n_l = 0_usize;
    let mut n_h = 0_usize;

    for &(score, orig_i) in &signed_scores {
        if score < lo_thresh && score < 0.0 {
            part[orig_i] = -1;
            n_l += 1;
            let row = &tx_slice[orig_i * p..(orig_i + 1) * p];
            for j in 0..p {
                let yv = row[j] - x_l_comp[j];
                let t = x_l[j] + yv;
                x_l_comp[j] = (t - x_l[j]) - yv;
                x_l[j] = t;
            }
        } else if score > hi_thresh && score > 0.0 {
            part[orig_i] = 1;
            n_h += 1;
            let row = &tx_slice[orig_i * p..(orig_i + 1) * p];
            for j in 0..p {
                let yv = row[j] - x_h_comp[j];
                let t = x_h[j] + yv;
                x_h_comp[j] = (t - x_h[j]) - yv;
                x_h[j] = t;
            }
        } else {
            part[orig_i] = 0;
            n_mid += 1;
        }
    }

    let reduced_cfg = SolverConfig {
        use_preprocessing: false,
        ..config.clone()
    };
    let max_mid = ((0.65 * (n as f64)) as usize).max(p + 1);
    let max_abs_y = tilde_y.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let pilot_beta_norm = norm2(&pilot_fit.coefficients);

    // Reusable buffers across globbing fix-up rounds
    let mut mid_indices = Vec::with_capacity(n_mid.min(max_mid));
    let mut y_mid = Vec::with_capacity(n_mid.min(max_mid));
    let mut x_mid_data = Vec::with_capacity(n_mid.min(max_mid) * p);
    let mut gamma_glob = vec![0.0_f64; p];
    let mut full_tilde_pred = pilot_pred;

    // 3. Exact globbing reduction with full-sample KKT sign verification and fix-up loop
    for round in 0..8_usize {
        if n_mid <= p || n_mid > max_mid {
            break;
        }
        mid_indices.clear();
        y_mid.clear();
        x_mid_data.clear();
        for (i, &st) in part.iter().enumerate() {
            if st == 0 {
                mid_indices.push(i);
                y_mid.push(tilde_y[i]);
                x_mid_data.extend_from_slice(&tx_slice[i * p..(i + 1) * p]);
            }
        }
        let x_mid = Matrix::new(n_mid, p, std::mem::take(&mut x_mid_data))?;

        for j in 0..p {
            gamma_glob[j] = tau * x_h[j] - (1.0 - tau) * x_l[j];
        }

        // Primary exact reduced solve via subgradient gamma_glob (zero Lambda scaling distortion);
        // if dual-infeasible on an under-buffered initial partition, solve the always-feasible
        // Portnoy-Koenker two-glob LP J_M U {(x_L, y_L), (x_H, y_H)} to identify misclassified rows.
        let mut two_glob_y_l: Option<f64> = None;
        let mut two_glob_y_h: Option<f64> = None;
        let (cand_fit, used_two_glob) =
            match fit_frisch_newton(&y_mid, &x_mid, tau, None, Some(&gamma_glob), &reduced_cfg) {
                Ok(f) => (f, false),
                Err(QregError::InfeasibleProblem { .. }) => {
                    let has_l = n_l > 0;
                    let has_h = n_h > 0;
                    let lambda = 100.0
                        * (1.0
                            + max_abs_y
                            + norm2(&x_l) * pilot_beta_norm
                            + norm2(&x_h) * pilot_beta_norm);
                    let mut y_glob = y_mid.clone();
                    let mut x_glob_data = x_mid.as_slice().to_vec();
                    let mut rows_glob = n_mid;
                    if has_l {
                        let pred_l = dot_kahan(&x_l, &pilot_fit.coefficients)?;
                        let yl = pred_l - lambda;
                        two_glob_y_l = Some(yl);
                        y_glob.push(yl);
                        x_glob_data.extend_from_slice(&x_l);
                        rows_glob += 1;
                    }
                    if has_h {
                        let pred_h = dot_kahan(&x_h, &pilot_fit.coefficients)?;
                        let yh = pred_h + lambda;
                        two_glob_y_h = Some(yh);
                        y_glob.push(yh);
                        x_glob_data.extend_from_slice(&x_h);
                        rows_glob += 1;
                    }
                    let x_glob = Matrix::new(rows_glob, p, x_glob_data)?;
                    let two_glob_cfg = SolverConfig {
                        tol: (config.tol * 1e-2).max(1e-13),
                        use_preprocessing: false,
                        ..config.clone()
                    };
                    match fit_frisch_newton(&y_glob, &x_glob, tau, None, None, &two_glob_cfg) {
                        Ok(f) => (f, true),
                        Err(_) => return fit_frisch_newton(y, x, tau, weights, None, config),
                    }
                }
                Err(_) => return fit_frisch_newton(y, x, tau, weights, None, config),
            };

        // Verify sign condition on EVERY globbed observation in J_L and J_H (scale-equivariant)
        let sign_eps = (1e-12 * max_abs_y).max(f64::MIN_POSITIVE);
        mat_vec_into(tx_slice, n, p, &cand_fit.coefficients, &mut full_tilde_pred);
        let mut violations = 0_usize;
        for i in 0..n {
            if part[i] == -1 {
                let ri = tilde_y[i] - full_tilde_pred[i];
                if ri >= -sign_eps {
                    part[i] = 0;
                    n_l -= 1;
                    n_mid += 1;
                    violations += 1;
                    let row = &tx_slice[i * p..(i + 1) * p];
                    for j in 0..p {
                        let yv = -row[j] - x_l_comp[j];
                        let t = x_l[j] + yv;
                        x_l_comp[j] = (t - x_l[j]) - yv;
                        x_l[j] = t;
                    }
                }
            } else if part[i] == 1 {
                let ri = tilde_y[i] - full_tilde_pred[i];
                if ri <= sign_eps {
                    part[i] = 0;
                    n_h -= 1;
                    n_mid += 1;
                    violations += 1;
                    let row = &tx_slice[i * p..(i + 1) * p];
                    for j in 0..p {
                        let yv = -row[j] - x_h_comp[j];
                        let t = x_h[j] + yv;
                        x_h_comp[j] = (t - x_h[j]) - yv;
                        x_h[j] = t;
                    }
                }
            }
        }

        // Also verify that both pseudo-glob observations retained their intended signs
        let mut globs_valid = true;
        if used_two_glob {
            if let Some(yl) = two_glob_y_l {
                if yl - dot_kahan(&x_l, &cand_fit.coefficients)? >= -sign_eps {
                    globs_valid = false;
                }
            }
            if let Some(yh) = two_glob_y_h {
                if yh - dot_kahan(&x_h, &cand_fit.coefficients)? <= sign_eps {
                    globs_valid = false;
                }
            }
        }

        if violations == 0 && globs_valid {
            // If two-glob solved with zero violations, require exact gamma_glob refinement so
            // full_dual has exact length n_mid and zero Lambda distortion, then re-verify
            // complementary-slackness signs on all globbed observations; otherwise fall back.
            let red_fit = if used_two_glob {
                let rf = match fit_frisch_newton(
                    &y_mid,
                    &x_mid,
                    tau,
                    None,
                    Some(&gamma_glob),
                    &reduced_cfg,
                ) {
                    Ok(f) => f,
                    Err(_) => break,
                };
                mat_vec_into(tx_slice, n, p, &rf.coefficients, &mut full_tilde_pred);
                let mut ref_violations = false;
                for i in 0..n {
                    let violated = (part[i] == -1
                        && (tilde_y[i] - full_tilde_pred[i]) >= -sign_eps)
                        || (part[i] == 1 && (tilde_y[i] - full_tilde_pred[i]) <= sign_eps);
                    if violated {
                        ref_violations = true;
                        break;
                    }
                }
                if ref_violations {
                    break;
                }
                rf
            } else {
                cand_fit
            };

            // Exact global KKT optimality verified across all n observations!
            let mut full_dual = vec![0.0_f64; n];
            for i in 0..n {
                if part[i] == 1 {
                    full_dual[i] = 1.0;
                }
            }
            for (&orig_idx, &d_val) in mid_indices.iter().zip(red_fit.dual_solution.iter()) {
                full_dual[orig_idx] = d_val;
            }

            // If the optimum lies on a flat optimal face (fewer than p linearly independent
            // strictly dual-interior observations), polish along ker(X_B) to the exact full-sample
            // logarithmic-barrier analytic center so preprocessed & direct agree to < 1e-9.
            let polished_coefs = polish_flat_face_analytic_center(
                tilde_y,
                tilde_x,
                &full_dual,
                tau,
                &red_fit.coefficients,
            )
            .unwrap_or_else(|_| red_fit.coefficients.clone());

            // Recompute exact full dual residual ||(1-tau) X^T 1 - X^T d|| / (1 + ||b||)
            let xt_1 = xt_col_sums(tilde_x);
            let mut xt_d = vec![0.0_f64; p];
            let mut p_comps = vec![0.0_f64; p];
            let mut p_blk = vec![0.0_f64; p];
            xt_y_into(
                tx_slice,
                n,
                p,
                &full_dual,
                &mut xt_d,
                &mut p_comps,
                &mut p_blk,
            );
            let mut b_full = vec![0.0_f64; p];
            let mut r_b_full = vec![0.0_f64; p];
            for j in 0..p {
                b_full[j] = (1.0 - tau) * xt_1[j];
                r_b_full[j] = b_full[j] - xt_d[j];
            }
            let full_dual_res = norm2(&r_b_full) / (1.0 + norm2(&b_full));
            if !full_dual_res.is_finite() || full_dual_res > config.tol * 100.0 {
                break;
            }

            let fitted_values = mat_vec(x, &polished_coefs)?;
            let mut residuals = Vec::with_capacity(n);
            for i in 0..n {
                residuals.push(y[i] - fitted_values[i]);
            }
            let loss = check_loss_objective(y, x, &polished_coefs, weights, tau)?;
            let null_loss = compute_null_check_loss(y, weights, tau)?;
            let pseudo_r1 = if null_loss > 0.0 {
                1.0 - loss / null_loss
            } else {
                0.0
            };

            return Ok(QregFit {
                tau,
                coefficients: polished_coefs,
                residuals,
                fitted_values,
                dual_solution: full_dual,
                check_loss: loss,
                null_check_loss: null_loss,
                pseudo_r1,
                iterations: red_fit.iterations,
                duality_gap: red_fit.duality_gap,
                primal_residual: red_fit.primal_residual,
                dual_residual: full_dual_res,
                n_obs: n,
                n_params: p,
                used_preprocessing: true,
                glob_fixup_rounds: round,
            });
        }
        // Return x_mid allocation to be reused on the next fix-up round
        x_mid_data = Vec::with_capacity(n_mid.min(max_mid) * p);
        let _ = x_mid;
    }

    // Fallback to exact direct Frisch–Newton if middle band grew too large or fix-up exceeded 8 rounds
    fit_frisch_newton(y, x, tau, weights, None, config)
}

/// When the quantile regression LP has a non-unique flat optimal face (`rank(X_B) < p`),
/// projects `beta_init` along `ker(X_B)` to the exact full-sample logarithmic-barrier
/// analytic center maximizing `sum_{i notin B} ln |tilde_y_i - tilde_x_i^T beta|`.
fn polish_flat_face_analytic_center(
    tilde_y: &[f64],
    tilde_x: &Matrix,
    full_dual: &[f64],
    tau: f64,
    beta_init: &[f64],
) -> QregResult<Vec<f64>> {
    let eq = equilibrate_columns(tilde_x)?;
    polish_flat_face_analytic_center_eq(tilde_y, &eq.matrix, &eq.scales, full_dual, tau, beta_init)
}

fn polish_flat_face_analytic_center_eq(
    tilde_y: &[f64],
    x_eq: &Matrix,
    scales: &[f64],
    full_dual: &[f64],
    tau: f64,
    beta_init: &[f64],
) -> QregResult<Vec<f64>> {
    let n = tilde_y.len();
    let p = x_eq.ncols();
    let mut beta_eq = Vec::with_capacity(p);
    for j in 0..p {
        beta_eq.push(beta_init[j] * scales[j]);
    }

    let pred = mat_vec(x_eq, &beta_eq)?;
    let y_scale = 1.0 + norm2(tilde_y) / (n as f64).sqrt().max(1.0);
    let active_tol = 1e-7 * y_scale;

    // Strict complementarity: an observation is invariant across the entire primal optimal face
    // iff its optimal dual multiplier lies strictly in (0, 1) and its primal residual is ~0.
    let mut active_mask = vec![0.0_f64; n];
    let mut is_active = vec![false; n];
    for i in 0..n {
        let ri = tilde_y[i] - pred[i];
        let di = full_dual[i];
        if ri.abs() <= active_tol && di > 1e-6 && di < 1.0 - 1e-6 {
            active_mask[i] = 1.0;
            is_active[i] = true;
        }
    }

    let g_b = xt_w_x(x_eq, &active_mask)?;
    let eig = SymmetricEigen::decompose(&g_b)?;
    let max_ev = eig.eigenvalues.first().copied().unwrap_or(0.0).max(0.0);
    let null_tol = 1e-10 * max_ev.max(1.0);

    // Collect orthonormal nullspace basis columns Z (p x k) in equilibrated coordinates
    let mut null_cols: Vec<Vec<f64>> = Vec::new();
    for (col_idx, &ev) in eig.eigenvalues.iter().enumerate() {
        if ev <= null_tol {
            null_cols.push(eig.eigenvectors.col_vec(col_idx)?);
        }
    }
    if null_cols.is_empty() {
        return Ok(beta_init.to_vec());
    }

    // Verify which nullspace directions are genuinely flat (zero check-loss directional derivative)
    let x_data = x_eq.as_slice();
    let mut flat_cols: Vec<Vec<f64>> = Vec::new();
    for v in null_cols {
        let mut grad = 0.0_f64;
        for i in 0..n {
            if is_active[i] {
                continue;
            }
            let ri = tilde_y[i] - pred[i];
            let row = &x_data[i * p..(i + 1) * p];
            let mut xv = 0.0_f64;
            for j in 0..p {
                xv += row[j] * v[j];
            }
            let psi = if ri < 0.0 { tau - 1.0 } else { tau };
            grad += psi * xv;
        }
        if grad.abs() <= 1e-5 * y_scale {
            flat_cols.push(v);
        }
    }
    let k = flat_cols.len();
    if k == 0 {
        return Ok(beta_init.to_vec());
    }

    // Precompute W = X_eq * Z (n x k) for O(n k^2) damped Newton barrier centering
    let mut w_mat = vec![0.0_f64; n * k];
    for i in 0..n {
        if is_active[i] {
            continue;
        }
        let row = &x_data[i * p..(i + 1) * p];
        for c in 0..k {
            w_mat[i * k + c] = dot_unrolled4(row, &flat_cols[c]);
        }
    }

    let base_loss = check_loss_objective(tilde_y, x_eq, &beta_eq, None, tau)?;
    let mut r_cur: Vec<f64> = (0..n).map(|i| tilde_y[i] - pred[i]).collect();
    let mut alpha = vec![0.0_f64; k];
    let mut rhs = vec![0.0_f64; k];
    let mut hess = vec![0.0_f64; k * k];
    let mut l_buf = vec![0.0_f64; k * k];
    let mut y_tri = vec![0.0_f64; k];
    let mut d_alpha = vec![0.0_f64; k];

    for _ in 0..25 {
        rhs.fill(0.0);
        hess.fill(0.0);
        for i in 0..n {
            if is_active[i] {
                continue;
            }
            let ri = r_cur[i];
            if ri.abs() <= 1e-16 {
                continue;
            }
            let inv_r = 1.0 / ri;
            let inv_r2 = inv_r * inv_r;
            let w_row = &w_mat[i * k..(i + 1) * k];
            for a in 0..k {
                rhs[a] -= w_row[a] * inv_r;
                for b in a..k {
                    hess[a * k + b] += w_row[a] * w_row[b] * inv_r2;
                }
            }
        }
        for a in 0..k {
            for b in (a + 1)..k {
                hess[b * k + a] = hess[a * k + b];
            }
        }
        if norm2(&rhs) <= 1e-13 {
            break;
        }
        if cholesky_decompose_in_place(&hess, k, true, &mut l_buf).is_err()
            || cholesky_solve_raw(&l_buf, k, &rhs, &mut y_tri, &mut d_alpha).is_err()
        {
            break;
        }
        if norm2(&d_alpha) <= 1e-14 {
            break;
        }

        // Fraction-to-the-boundary step length so no non-active residual changes sign
        let mut step = 1.0_f64;
        for i in 0..n {
            if is_active[i] {
                continue;
            }
            let w_row = &w_mat[i * k..(i + 1) * k];
            let dw = dot_unrolled4(w_row, &d_alpha);
            if r_cur[i].abs() <= 1e-16 {
                if dw.abs() > 1e-16 {
                    step = 0.0;
                    break;
                }
                continue;
            }
            let ratio = dw / r_cur[i];
            if ratio > 0.0 {
                let max_s = 0.99 / ratio;
                if max_s < step {
                    step = max_s;
                }
            }
        }
        for c in 0..k {
            alpha[c] += step * d_alpha[c];
        }
        for i in 0..n {
            if is_active[i] {
                continue;
            }
            let w_row = &w_mat[i * k..(i + 1) * k];
            r_cur[i] -= step * dot_unrolled4(w_row, &d_alpha);
        }
        if step == 1.0 && norm2(&d_alpha) <= 1e-13 {
            break;
        }
    }

    for c in 0..k {
        let ac = alpha[c];
        let v = &flat_cols[c];
        for j in 0..p {
            beta_eq[j] += ac * v[j];
        }
    }
    let mut beta_out = Vec::with_capacity(p);
    for j in 0..p {
        beta_out.push(beta_eq[j] / scales[j]);
    }

    let new_loss = check_loss_objective(tilde_y, x_eq, &beta_eq, None, tau)?;
    if new_loss <= base_loss + 1e-10 * (1.0 + base_loss.abs()) {
        Ok(beta_out)
    } else {
        Ok(beta_init.to_vec())
    }
}
