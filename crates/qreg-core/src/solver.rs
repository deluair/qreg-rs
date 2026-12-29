//! Koenker–Bassett (1978) quantile regression via the Portnoy–Koenker (1997)
//! Frisch–Newton primal-dual interior-point algorithm with Mehrotra predictor-corrector
//! and optional exact globbing preprocessing.

use std::borrow::Cow;
use std::sync::OnceLock;

use crate::error::{QregError, QregResult};
use crate::linalg::{
    cholesky_decompose_in_place, cholesky_solve_raw, dot_kahan, dot_unrolled4, equilibrate_columns,
    equilibrate_columns_weighted, mat_vec, mat_vec_into, norm2, sample_quantile, weighted_quantile,
    xt_col_sums, xt_col_sums_and_xt_y_into, xt_w_x_and_xt_qv_into, xt_w_x_sparse_rows,
    xt_y_and_mat_vec_into, xt_y_into, xt_y_qv_into, BarrierAux, CompactQr, LdltFactor, Matrix,
    SymmetricEigen,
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

/// Computes check-loss sum directly from precomputed residuals `u_i = y_i - x_i^T beta`
/// using 4x-unrolled block-Kahan summation.
pub(crate) fn check_loss_from_residuals(
    residuals: &[f64],
    weights: Option<&[f64]>,
    tau: f64,
) -> f64 {
    const BLOCK: usize = 1024;
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    if let Some(w) = weights {
        for (ub, wb) in residuals.chunks(BLOCK).zip(w.chunks(BLOCK)) {
            let (u_ch, u_rem) = ub.as_chunks::<4>();
            let (w_ch, w_rem) = wb.as_chunks::<4>();
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (uc, wc) in u_ch.iter().zip(w_ch.iter()) {
                s0 += wc[0] * check_loss(uc[0], tau);
                s1 += wc[1] * check_loss(uc[1], tau);
                s2 += wc[2] * check_loss(uc[2], tau);
                s3 += wc[3] * check_loss(uc[3], tau);
            }
            let mut bsum = (s0 + s1) + (s2 + s3);
            for (&ui, &wi) in u_rem.iter().zip(w_rem.iter()) {
                bsum += wi * check_loss(ui, tau);
            }
            let adj = bsum - comp;
            let t = sum + adj;
            comp = (t - sum) - adj;
            sum = t;
        }
    } else {
        for ub in residuals.chunks(BLOCK) {
            let (u_ch, u_rem) = ub.as_chunks::<4>();
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for uc in u_ch {
                s0 += check_loss(uc[0], tau);
                s1 += check_loss(uc[1], tau);
                s2 += check_loss(uc[2], tau);
                s3 += check_loss(uc[3], tau);
            }
            let mut bsum = (s0 + s1) + (s2 + s3);
            for &ui in u_rem {
                bsum += check_loss(ui, tau);
            }
            let adj = bsum - comp;
            let t = sum + adj;
            comp = (t - sum) - adj;
            sum = t;
        }
    }
    sum
}

/// Computes null check-loss given a precomputed sample quantile `q0`.
pub(crate) fn null_check_loss_from_q0(
    y: &[f64],
    weights: Option<&[f64]>,
    q0: f64,
    tau: f64,
) -> f64 {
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
    sum
}

/// Shared read-only design-matrix precomputation reused across all quantiles in a process.
pub(crate) struct PrecomputedDesign {
    pub(crate) x_eq: Matrix,
    pub(crate) scales: Vec<f64>,
    pub(crate) xt_ones_eq: Vec<f64>,
    pub(crate) xt_ones_raw: Vec<f64>,
    pub(crate) y_norm: f64,
    pub(crate) max_abs_y: f64,
    init_qr: OnceLock<Option<CompactQr>>,
}

impl PrecomputedDesign {
    pub(crate) fn new(
        y: &[f64],
        x: &Matrix,
        weights: Option<&[f64]>,
        equilibrate: bool,
    ) -> QregResult<Self> {
        let p = x.ncols();
        let (x_eq, scales) = if equilibrate {
            let eq = equilibrate_columns_weighted(x, weights)?;
            (eq.matrix, eq.scales)
        } else {
            let (_, tx) = absorb_weights_cow(y, x, weights)?;
            (tx.into_owned(), vec![1.0_f64; p])
        };
        let xt_ones_eq = xt_col_sums(&x_eq);
        let xt_ones_raw = if equilibrate {
            xt_ones_eq
                .iter()
                .zip(scales.iter())
                .map(|(&s, &c)| s * c)
                .collect()
        } else {
            xt_ones_eq.clone()
        };
        let ty = absorb_weights_y_cow(y, weights);
        let y_norm = norm2(ty.as_ref());
        let max_abs_y = ty.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        Ok(Self {
            x_eq,
            scales,
            xt_ones_eq,
            xt_ones_raw,
            y_norm,
            max_abs_y,
            init_qr: OnceLock::new(),
        })
    }

    pub(crate) fn get_qr(&self) -> QregResult<&CompactQr> {
        let opt = self
            .init_qr
            .get_or_init(|| CompactQr::decompose(&self.x_eq).ok());
        match opt {
            Some(qr) => Ok(qr),
            None => Err(QregError::InsufficientObservations {
                n: self.x_eq.nrows(),
                p: self.x_eq.ncols(),
            }),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct PrimalDual {
    d: f64,
    s: f64,
    z: f64,
    w: f64,
}

#[derive(Clone, Copy, Default)]
struct ResidPair {
    c: f64,
    u: f64,
}

/// Fused single-pass 4x-unrolled block-Kahan evaluation of `(gap, sum_w, sum_z, obj_d)`
/// over packed [`PrimalDual`] rows (1 prefetch stream instead of 4).
#[inline]
fn fused_gap_and_objectives(
    pd: &[PrimalDual],
    ty: &[f64],
    one_minus_tau: f64,
) -> (f64, f64, f64, f64) {
    const BLOCK: usize = 1024;
    let (mut g_sum, mut g_comp) = (0.0_f64, 0.0_f64);
    let (mut sw_sum, mut sw_comp) = (0.0_f64, 0.0_f64);
    let (mut sz_sum, mut sz_comp) = (0.0_f64, 0.0_f64);
    let (mut od_sum, mut od_comp) = (0.0_f64, 0.0_f64);

    for (pdb, tb) in pd.chunks(BLOCK).zip(ty.chunks(BLOCK)) {
        let (pdc, pdr) = pdb.as_chunks::<4>();
        let (tc, tr) = tb.as_chunks::<4>();
        let (mut g0, mut g1, mut g2, mut g3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut w0, mut w1, mut w2, mut w3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut z0, mut z1, mut z2, mut z3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut o0, mut o1, mut o2, mut o3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

        for (pv, tv) in pdc.iter().zip(tc) {
            g0 += pv[0].d * pv[0].z + pv[0].s * pv[0].w;
            g1 += pv[1].d * pv[1].z + pv[1].s * pv[1].w;
            g2 += pv[2].d * pv[2].z + pv[2].s * pv[2].w;
            g3 += pv[3].d * pv[3].z + pv[3].s * pv[3].w;
            w0 += pv[0].w;
            w1 += pv[1].w;
            w2 += pv[2].w;
            w3 += pv[3].w;
            z0 += pv[0].z;
            z1 += pv[1].z;
            z2 += pv[2].z;
            z3 += pv[3].z;
            o0 += tv[0] * (pv[0].d - one_minus_tau);
            o1 += tv[1] * (pv[1].d - one_minus_tau);
            o2 += tv[2] * (pv[2].d - one_minus_tau);
            o3 += tv[3] * (pv[3].d - one_minus_tau);
        }
        let mut bg = (g0 + g1) + (g2 + g3);
        let mut bw = (w0 + w1) + (w2 + w3);
        let mut bz = (z0 + z1) + (z2 + z3);
        let mut bo = (o0 + o1) + (o2 + o3);
        for (pv, tv) in pdr.iter().zip(tr) {
            bg += pv.d * pv.z + pv.s * pv.w;
            bw += pv.w;
            bz += pv.z;
            bo += tv * (pv.d - one_minus_tau);
        }

        let ga = bg - g_comp;
        let gt = g_sum + ga;
        g_comp = (gt - g_sum) - ga;
        g_sum = gt;

        let wa = bw - sw_comp;
        let wt = sw_sum + wa;
        sw_comp = (wt - sw_sum) - wa;
        sw_sum = wt;

        let za = bz - sz_comp;
        let zt = sz_sum + za;
        sz_comp = (zt - sz_sum) - za;
        sz_sum = zt;

        let oa = bo - od_comp;
        let ot = od_sum + oa;
        od_comp = (ot - od_sum) - oa;
        od_sum = ot;
    }

    (g_sum, sw_sum, sz_sum, od_sum)
}

#[inline]
fn resid_norms(res: &[ResidPair]) -> (f64, f64) {
    let (mut c0, mut c1, mut c2, mut c3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut u0, mut u1, mut u2, mut u3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (ch, rem) = res.as_chunks::<4>();
    for r in ch {
        c0 += r[0].c * r[0].c;
        c1 += r[1].c * r[1].c;
        c2 += r[2].c * r[2].c;
        c3 += r[3].c * r[3].c;
        u0 += r[0].u * r[0].u;
        u1 += r[1].u * r[1].u;
        u2 += r[2].u * r[2].u;
        u3 += r[3].u * r[3].u;
    }
    let mut cs = (c0 + c1) + (c2 + c3);
    let mut us = (u0 + u1) + (u2 + u3);
    for r in rem {
        cs += r.c * r.c;
        us += r.u * r.u;
    }
    if cs > 1e-200 && cs < 1e200 && us > 1e-200 && us < 1e200 {
        return (cs.sqrt(), us.sqrt());
    }
    let nc = {
        let mut tmp = Vec::with_capacity(res.len());
        tmp.extend(res.iter().map(|r| r.c));
        norm2(&tmp)
    };
    let nu = {
        let mut tmp = Vec::with_capacity(res.len());
        tmp.extend(res.iter().map(|r| r.u));
        norm2(&tmp)
    };
    (nc, nu)
}

/// Preallocated flat workspace reused across every interior-point iteration and across
/// sequential solves on the same worker thread to eliminate inner-loop heap allocations.
pub(crate) struct SolverWorkspace {
    r_b: Vec<f64>,
    res: Vec<ResidPair>,
    q_diag: Vec<f64>,
    b_aux: Vec<BarrierAux>,
    x_beta: Vec<f64>,
    x_db: Vec<f64>,
    aff: Vec<StepDelta>,
    cc_res: Vec<CcRes>,
    step: Vec<StepDelta>,
    pd: Vec<PrimalDual>,
    cand_pd: Vec<PrimalDual>,
    cand_beta: Vec<f64>,
    d_buf: Vec<f64>,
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
    qr_col_buf: Vec<f64>,
    capped_indices: Vec<usize>,
}

impl SolverWorkspace {
    pub(crate) fn new(n: usize, p: usize) -> Self {
        let tri_len = p * (p + 1) / 2;
        Self {
            r_b: vec![0.0_f64; p],
            res: vec![ResidPair::default(); n],
            q_diag: vec![0.0_f64; n],
            b_aux: vec![BarrierAux::default(); n],
            x_beta: vec![0.0_f64; n],
            x_db: vec![0.0_f64; n],
            aff: vec![StepDelta::default(); n],
            cc_res: vec![CcRes::default(); n],
            step: vec![StepDelta::default(); n],
            pd: vec![PrimalDual::default(); n],
            cand_pd: Vec::new(),
            cand_beta: Vec::new(),
            d_buf: vec![0.0_f64; n],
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
            qr_col_buf: Vec::new(),
            capped_indices: Vec::new(),
        }
    }

    fn ensure_size(&mut self, n: usize, p: usize) {
        let tri_len = p * (p + 1) / 2;
        if self.res.len() != n {
            self.res.resize(n, ResidPair::default());
            self.q_diag.resize(n, 0.0);
            self.b_aux.resize(n, BarrierAux::default());
            self.x_beta.resize(n, 0.0);
            self.x_db.resize(n, 0.0);
            self.aff.resize(n, StepDelta::default());
            self.cc_res.resize(n, CcRes::default());
            self.step.resize(n, StepDelta::default());
            self.pd.resize(n, PrimalDual::default());
            self.d_buf.resize(n, 0.0);
        }
        if self.r_b.len() != p {
            self.r_b.resize(p, 0.0);
            self.xt_d.resize(p, 0.0);
            self.rhs_buf.resize(p, 0.0);
            self.y_tri_buf.resize(p, 0.0);
            self.d_beta_aff.resize(p, 0.0);
            self.d_beta.resize(p, 0.0);
            self.m_buf.resize(p * p, 0.0);
            self.l_buf.resize(p * p, 0.0);
            self.gram_blk.resize(p * p, 0.0);
            self.gram_sums.resize(tri_len, 0.0);
            self.gram_comps.resize(tri_len, 0.0);
            self.p_comps.resize(p, 0.0);
            self.p_blk.resize(p, 0.0);
        }
    }

    fn ensure_cand_scratch(&mut self, n: usize, p: usize) {
        if self.cand_pd.len() != n {
            self.cand_pd.resize(n, PrimalDual::default());
        }
        if self.cand_beta.len() != p {
            self.cand_beta.resize(p, 0.0);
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
    WeightedQr(CompactQr, Vec<f64>),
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
        if let Ok((qr, col_scales)) = decompose_weighted_qr(
            x_eq_data,
            n,
            p,
            &ws.q_diag,
            &mut ws.wx_buf,
            &mut ws.qr_col_buf,
        ) {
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
        rhs_precomputed: bool,
    ) -> QregResult<()> {
        match self {
            Self::WeightedQr(qr, scales) => {
                ws.ensure_qr_scratch(n, p);
                for i in 0..n {
                    let qi = ws.q_diag[i];
                    let val = if qi > 1e-300 {
                        ws.b_aux[i].qv / qi.sqrt()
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
                qr.solve_weighted_gram_into(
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
                if !rhs_precomputed {
                    xt_y_qv_into(
                        x_eq_data,
                        n,
                        p,
                        &ws.b_aux,
                        &mut ws.rhs_buf,
                        &mut ws.p_comps,
                        &mut ws.p_blk,
                    );
                }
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
                if !rhs_precomputed {
                    xt_y_qv_into(
                        x_eq_data,
                        n,
                        p,
                        &ws.b_aux,
                        &mut ws.rhs_buf,
                        &mut ws.p_comps,
                        &mut ws.p_blk,
                    );
                }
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
    qr_col_buf: &mut Vec<f64>,
) -> QregResult<(CompactQr, Vec<f64>)> {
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
    *wx_buf = wx_mat.into_data();
    let eq = eq_res?;
    let scales = eq.scales;
    let qr = CompactQr::decompose_slice(eq.matrix.as_slice(), n, p, Some(qr_col_buf))?;
    Ok((qr, scales))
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
    Ok(null_check_loss_from_q0(y, weights, q0, tau))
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

#[derive(Clone, Copy, Default)]
struct StepDelta {
    dd: f64,
    ds: f64,
    dz: f64,
    dw: f64,
}

#[derive(Clone, Copy, Default)]
struct CcRes {
    rdz: f64,
    rsw: f64,
}

/// Branchless SIMD-friendly step-direction kernel using packed AoS buffers (5 prefetch streams
/// total, fitting cleanly inside 8-way L1D cache with zero conflict misses).
/// Returns `true` if every output value was finite; otherwise caller falls back to `compute_dz_dw_safe`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_step_directions_packed(
    pd: &[PrimalDual],
    res: &[ResidPair],
    x_db: &[f64],
    q_diag: &[f64],
    b_aux: &[BarrierAux],
    cc_opt: Option<&[CcRes]>,
    delta_out: &mut [StepDelta],
) -> bool {
    let mut bad = false;
    match cc_opt {
        None => {
            for (((((pv, rv), xdbi), qi), aux), out) in pd
                .iter()
                .zip(res)
                .zip(x_db)
                .zip(q_diag)
                .zip(b_aux)
                .zip(delta_out.iter_mut())
            {
                let rc_xdb = rv.c - xdbi;
                let ddi = aux.qv - qi * xdbi;
                let dsi = rv.u - ddi;
                let rdz_a = -pv.d * pv.z;
                let rsw_a = -pv.s * pv.w;
                let p1 = pv.z * pv.s;
                let p2 = pv.w * pv.d;
                let common = pv.w * rdz_a + pv.z * (rsw_a - pv.w * rv.u);
                let dzi = (common - p1 * rc_xdb) * aux.inv_den;
                let dwi = (common + p2 * rc_xdb) * aux.inv_den;
                *out = StepDelta {
                    dd: ddi,
                    ds: dsi,
                    dz: dzi,
                    dw: dwi,
                };
                bad |= !dzi.is_finite() | !dwi.is_finite();
            }
        }
        Some(cc) => {
            for ((((((pv, rv), xdbi), qi), aux), ccr), out) in pd
                .iter()
                .zip(res)
                .zip(x_db)
                .zip(q_diag)
                .zip(b_aux)
                .zip(cc)
                .zip(delta_out.iter_mut())
            {
                let rc_xdb = rv.c - xdbi;
                let ddi = aux.qv - qi * xdbi;
                let dsi = rv.u - ddi;
                let p1 = pv.z * pv.s;
                let p2 = pv.w * pv.d;
                let common = pv.w * ccr.rdz + pv.z * (ccr.rsw - pv.w * rv.u);
                let dzi = (common - p1 * rc_xdb) * aux.inv_den;
                let dwi = (common + p2 * rc_xdb) * aux.inv_den;
                *out = StepDelta {
                    dd: ddi,
                    ds: dsi,
                    dz: dzi,
                    dw: dwi,
                };
                bad |= !dzi.is_finite() | !dwi.is_finite();
            }
        }
    }
    !bad
}

#[inline]
fn max_step_lengths_packed(pd: &[PrimalDual], deltas: &[StepDelta]) -> (f64, f64) {
    let mut step_p = 1.0_f64;
    let mut step_d = 1.0_f64;
    for (pv, del) in pd.iter().zip(deltas) {
        if del.dd < 0.0 {
            let r = -pv.d / del.dd;
            if r < step_p {
                step_p = r;
            }
        }
        if del.ds < 0.0 {
            let r = -pv.s / del.ds;
            if r < step_p {
                step_p = r;
            }
        }
        if del.dz < 0.0 {
            let r = -pv.z / del.dz;
            if r < step_d {
                step_d = r;
            }
        }
        if del.dw < 0.0 {
            let r = -pv.w / del.dw;
            if r < step_d {
                step_d = r;
            }
        }
    }
    (step_p.clamp(0.0, 1.0), step_d.clamp(0.0, 1.0))
}

#[inline]
fn damped_step_lengths_packed(pd: &[PrimalDual], deltas: &[StepDelta], damp: f64) -> (f64, f64) {
    let mut raw_p = f64::INFINITY;
    let mut raw_d = f64::INFINITY;
    for (pv, del) in pd.iter().zip(deltas) {
        if del.dd < 0.0 {
            let r = -pv.d / del.dd;
            if r < raw_p {
                raw_p = r;
            }
        }
        if del.ds < 0.0 {
            let r = -pv.s / del.ds;
            if r < raw_p {
                raw_p = r;
            }
        }
        if del.dz < 0.0 {
            let r = -pv.z / del.dz;
            if r < raw_d {
                raw_d = r;
            }
        }
        if del.dw < 0.0 {
            let r = -pv.w / del.dw;
            if r < raw_d {
                raw_d = r;
            }
        }
    }
    let ap = if raw_p.is_infinite() {
        1.0
    } else {
        (damp * raw_p).clamp(0.0, 1.0)
    };
    let ad = if raw_d.is_infinite() {
        1.0
    } else {
        (damp * raw_d).clamp(0.0, 1.0)
    };
    (ap, ad)
}

/// Fits a quantile with optional precomputed shared design, null check loss, and reusable workspace.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_quantile_cached(
    y: &[f64],
    x: &Matrix,
    tau: f64,
    weights: Option<&[f64]>,
    config: &SolverConfig,
    design: Option<&PrecomputedDesign>,
    precomputed_null_loss: Option<f64>,
    ws: &mut SolverWorkspace,
) -> QregResult<QregFit> {
    if config.use_preprocessing
        && y.len() >= config.preprocessing_min_n
        && y.len() > 5 * x.ncols().max(1)
    {
        fit_frisch_newton_preprocessed_core(
            y,
            x,
            tau,
            weights,
            config,
            design,
            precomputed_null_loss,
            ws,
        )
    } else {
        fit_frisch_newton_core(
            y,
            x,
            tau,
            weights,
            None,
            config,
            design,
            true,
            precomputed_null_loss,
            Some(ws),
        )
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
    fit_frisch_newton_core(y, x, tau, weights, gamma, config, None, true, None, None)
}

#[allow(clippy::too_many_arguments)]
fn fit_frisch_newton_core(
    y: &[f64],
    x: &Matrix,
    tau: f64,
    weights: Option<&[f64]>,
    gamma: Option<&[f64]>,
    config: &SolverConfig,
    precomputed: Option<&PrecomputedDesign>,
    full_outputs: bool,
    precomputed_null_loss: Option<f64>,
    ws_ext: Option<&mut SolverWorkspace>,
) -> QregResult<QregFit> {
    if precomputed.is_none() {
        validate_inputs(y, x, tau, weights, gamma, config)?;
    }
    let n = y.len();
    let p = x.ncols();

    // Reuse shared PrecomputedDesign when available; otherwise fuse weight absorption + equilibration
    let tilde_y = absorb_weights_y_cow(y, weights);
    let local_eq: (Cow<'_, Matrix>, Vec<f64>, Vec<f64>);
    let (x_eq, scales_slice, xt_ones_slice, y_norm): (&Matrix, &[f64], &[f64], f64) =
        if let Some(pre) = precomputed {
            (&pre.x_eq, &pre.scales, &pre.xt_ones_eq, pre.y_norm)
        } else {
            let (x_eq_owned, scales): (Cow<'_, Matrix>, Vec<f64>) = if config.equilibrate_columns {
                let eq = equilibrate_columns_weighted(x, weights)?;
                (Cow::Owned(eq.matrix), eq.scales)
            } else {
                let (_, tx) = absorb_weights_cow(y, x, weights)?;
                (tx, vec![1.0_f64; p])
            };
            let xt_ones = xt_col_sums(x_eq_owned.as_ref());
            local_eq = (x_eq_owned, scales, xt_ones);
            (
                local_eq.0.as_ref(),
                &local_eq.1,
                &local_eq.2,
                norm2(tilde_y.as_ref()),
            )
        };
    let x_eq_data = x_eq.as_slice();
    let ty = tilde_y.as_ref();

    let gamma_eq: Vec<f64> = match gamma {
        Some(g) => g
            .iter()
            .zip(scales_slice.iter())
            .map(|(&gj, &cj)| gj / cj)
            .collect(),
        None => Vec::new(),
    };

    // Dual equality right-hand side: b_eq = (1 - tau) * X_eq^T * 1 - gamma_eq
    let one_minus_tau = 1.0 - tau;
    let mut b_eq = vec![0.0_f64; p];
    if gamma_eq.is_empty() {
        for j in 0..p {
            b_eq[j] = one_minus_tau * xt_ones_slice[j];
        }
    } else {
        for j in 0..p {
            b_eq[j] = one_minus_tau * xt_ones_slice[j] - gamma_eq[j];
        }
    }

    // Initialization via compact column-pivoted Householder QR OLS (checks full column rank)
    let mut owned_ws: SolverWorkspace;
    let ws: &mut SolverWorkspace = match ws_ext {
        Some(ext) => {
            ext.ensure_size(n, p);
            ext
        }
        None => {
            owned_ws = SolverWorkspace::new(n, p);
            &mut owned_ws
        }
    };
    let local_qr: CompactQr;
    let qr = if let Some(pre) = precomputed {
        pre.get_qr()?
    } else {
        local_qr = CompactQr::decompose_slice(x_eq_data, n, p, Some(&mut ws.qr_col_buf))?;
        &local_qr
    };
    let mut beta_eq = qr.solve_least_squares(ty)?;
    mat_vec_into(x_eq_data, n, p, &beta_eq, &mut ws.x_beta);
    let mut r0_sq = 0.0_f64;
    for (&yi, &xb) in ty.iter().zip(ws.x_beta.iter()) {
        let ri = yi - xb;
        r0_sq += ri * ri;
    }
    let y_floor = y_norm.clamp(1e-30, 1.0);
    let delta0 = (0.1 * (r0_sq / (n as f64)).sqrt()).max(1e-2 * y_floor);

    for (i, (&yi, &xb)) in ty.iter().zip(ws.x_beta.iter()).enumerate() {
        let ri = yi - xb;
        ws.pd[i] = PrimalDual {
            d: one_minus_tau,
            s: tau,
            w: ri.max(0.0) + delta0,
            z: (-ri).max(0.0) + delta0,
        };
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

        // 1. Evaluate KKT residuals in a single L1-blocked pass over X_eq + single packed pass over n
        for (dst, pv) in ws.d_buf.iter_mut().zip(&ws.pd) {
            *dst = pv.d;
        }
        xt_y_and_mat_vec_into(
            x_eq_data,
            n,
            p,
            &ws.d_buf,
            &beta_eq,
            &mut ws.xt_d,
            &mut ws.p_comps,
            &mut ws.p_blk,
            &mut ws.x_beta,
        );
        for ((rb, &bj), &xtd) in ws.r_b.iter_mut().zip(b_eq.iter()).zip(ws.xt_d.iter()) {
            *rb = bj - xtd;
        }
        for (((rv, pv), &tyi), &xbi) in ws.res.iter_mut().zip(&ws.pd).zip(ty).zip(&ws.x_beta) {
            *rv = ResidPair {
                u: 1.0 - pv.d - pv.s,
                c: tyi - xbi - pv.w + pv.z,
            };
        }

        let (gap, sum_w, sum_z, obj_d) = fused_gap_and_objectives(&ws.pd, ty, one_minus_tau);
        let mu = gap / two_n;
        let gamma_dot = if gamma_eq.is_empty() {
            0.0
        } else {
            dot_kahan(&gamma_eq, &beta_eq)?
        };
        let obj_p = tau * sum_w + one_minus_tau * sum_z - gamma_dot;

        if !gap.is_finite() || !obj_p.is_finite() || !obj_d.is_finite() {
            return Err(QregError::InfeasibleProblem {
                context: "fit_frisch_newton (non-finite objective or duality gap)",
            });
        }

        let rel_gap = gap.abs() / (y_floor + obj_p.abs() + obj_d.abs());
        let (norm_rc, norm_ru) = resid_norms(&ws.res);
        let rel_primal = norm_rc / (y_floor + y_norm);
        let rel_dual = norm2(&ws.r_b) / (1.0 + b_norm);
        let rel_u = norm_ru / (1.0 + n_sqrt);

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

        // 2. Build overflow/underflow-safe barrier scaling factors AND affine qv in one pass
        let q_cap = 1e14_f64;
        let mut any_q_capped = false;
        let mut all_safe_denom = true;
        ws.capped_indices.clear();
        for (i, ((pv, rv), (qd_out, aux_out))) in ws
            .pd
            .iter()
            .zip(&ws.res)
            .zip(ws.q_diag.iter_mut().zip(ws.b_aux.iter_mut()))
            .enumerate()
        {
            let (di, si, zi, wi) = (pv.d, pv.s, pv.z, pv.w);
            let p1 = zi * si;
            let p2 = wi * di;
            let denom = p1 + p2;
            let (qi, qd, qs, inv_den_cache) = if denom > 1e-250 && denom.is_finite() {
                let inv_den = 1.0 / denom;
                let q_raw = di * si * inv_den;
                if q_raw > q_cap {
                    any_q_capped = true;
                    ws.capped_indices.push(i);
                    let ratio = q_cap / q_raw;
                    (q_cap, si * inv_den * ratio, di * inv_den * ratio, inv_den)
                } else {
                    (q_raw, si * inv_den, di * inv_den, inv_den)
                }
            } else {
                all_safe_denom = false;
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
                        ws.capped_indices.push(i);
                        (q_cap, (q_cap / di).min(1e300), (q_cap / si).min(1e300), 0.0)
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    }
                } else {
                    let zn = zi / sz;
                    let wn = wi / sz;
                    let dn = di / sd;
                    let sn = si / sd;
                    let dn_s = zn * sn + wn * dn;
                    if dn_s <= 0.0 || !dn_s.is_finite() {
                        (0.0, 0.0, 0.0, 0.0)
                    } else {
                        let inv_dn = 1.0 / dn_s;
                        let q_raw = (dn * sn * inv_dn) * (sd / sz);
                        let qd_raw = (sn * inv_dn) / sz;
                        let qs_raw = (dn * inv_dn) / sz;
                        let (q_val, qd_val, qs_val) = if q_raw > q_cap {
                            any_q_capped = true;
                            ws.capped_indices.push(i);
                            let ratio = q_cap / q_raw;
                            (q_cap, qd_raw * ratio, qs_raw * ratio)
                        } else {
                            (q_raw, qd_raw, qs_raw)
                        };
                        (
                            if q_val.is_finite() { q_val } else { 0.0 },
                            if qd_val.is_finite() { qd_val } else { 0.0 },
                            if qs_val.is_finite() { qs_val } else { 0.0 },
                            0.0,
                        )
                    }
                }
            };
            *qd_out = qi;
            *aux_out = BarrierAux {
                qd,
                qs,
                inv_den: inv_den_cache,
                qv: qi * (rv.c - zi + wi) + qs * (wi * rv.u),
            };
        }

        // L1-blocked construction of M = X^T Q X and rhs_aff = X^T (Q v_aff)
        xt_w_x_and_xt_qv_into(
            x_eq_data,
            n,
            p,
            &ws.q_diag,
            &ws.b_aux,
            &mut ws.m_buf,
            &mut ws.gram_sums,
            &mut ws.gram_comps,
            &mut ws.gram_blk,
            &mut ws.rhs_buf,
            &mut ws.p_comps,
            &mut ws.p_blk,
        );
        let factor =
            NormalFactor::decompose(x_eq_data, n, p, ws, config.allow_regularized_fallback)?;

        // 3. Affine-scaling predictor step (reusing precomputed rhs_buf on Cholesky/LDLT)
        factor.solve_kkt_into(x_eq_data, n, p, ws, true, true)?;
        mat_vec_into(x_eq_data, n, p, &ws.d_beta_aff, &mut ws.x_db);

        let aff_fast_ok = all_safe_denom
            && compute_step_directions_packed(
                &ws.pd,
                &ws.res,
                &ws.x_db,
                &ws.q_diag,
                &ws.b_aux,
                None,
                &mut ws.aff,
            );
        if aff_fast_ok {
            for &i in &ws.capped_indices {
                let pv = ws.pd[i];
                let rv = ws.res[i];
                let rdz_a = -pv.d * pv.z;
                let rsw_a = -pv.s * pv.w;
                let del = ws.aff[i];
                let dz_raw = (rdz_a - pv.z * del.dd) / pv.d;
                let dw_raw = (rsw_a - pv.w * del.ds) / pv.s;
                let (dzi, dwi) = if dz_raw.is_finite() && dw_raw.is_finite() {
                    (dz_raw, dw_raw)
                } else {
                    compute_dz_dw_safe(
                        pv.d,
                        pv.s,
                        pv.z,
                        pv.w,
                        rdz_a,
                        rsw_a,
                        rv.u,
                        rv.c - ws.x_db[i],
                    )
                };
                ws.aff[i].dz = dzi;
                ws.aff[i].dw = dwi;
            }
        } else {
            for i in 0..n {
                let pv = ws.pd[i];
                let rv = ws.res[i];
                let aux = ws.b_aux[i];
                let rc_xdb = rv.c - ws.x_db[i];
                let ddi = aux.qv - ws.q_diag[i] * ws.x_db[i];
                let dsi = rv.u - ddi;
                let rdz_a = -pv.d * pv.z;
                let rsw_a = -pv.s * pv.w;
                let (dzi, dwi) = if ws.q_diag[i] >= q_cap {
                    let dz_raw = (rdz_a - pv.z * ddi) / pv.d;
                    let dw_raw = (rsw_a - pv.w * dsi) / pv.s;
                    if dz_raw.is_finite() && dw_raw.is_finite() {
                        (dz_raw, dw_raw)
                    } else {
                        compute_dz_dw_safe(pv.d, pv.s, pv.z, pv.w, rdz_a, rsw_a, rv.u, rc_xdb)
                    }
                } else if aux.inv_den > 0.0 {
                    let p1 = pv.z * pv.s;
                    let p2 = pv.w * pv.d;
                    let common = pv.w * rdz_a + pv.z * (rsw_a - pv.w * rv.u);
                    let dz = (common - p1 * rc_xdb) * aux.inv_den;
                    let dw = (common + p2 * rc_xdb) * aux.inv_den;
                    if dz.is_finite() && dw.is_finite() {
                        (dz, dw)
                    } else {
                        compute_dz_dw_safe(pv.d, pv.s, pv.z, pv.w, rdz_a, rsw_a, rv.u, rc_xdb)
                    }
                } else {
                    compute_dz_dw_safe(pv.d, pv.s, pv.z, pv.w, rdz_a, rsw_a, rv.u, rc_xdb)
                };
                ws.aff[i] = StepDelta {
                    dd: ddi,
                    ds: dsi,
                    dz: dzi,
                    dw: dwi,
                };
            }
        }

        let (alpha_p_aff, alpha_d_aff) = max_step_lengths_packed(&ws.pd, &ws.aff);

        let mut gap_aff = 0.0_f64;
        let mut gap_aff_comp = 0.0_f64;
        for (pv, del) in ws.pd.iter().zip(&ws.aff) {
            let d_a = pv.d + alpha_p_aff * del.dd;
            let s_a = pv.s + alpha_p_aff * del.ds;
            let z_a = pv.z + alpha_d_aff * del.dz;
            let w_a = pv.w + alpha_d_aff * del.dw;
            let term = d_a * z_a + s_a * w_a;
            let adj = term - gap_aff_comp;
            let t = gap_aff + adj;
            gap_aff_comp = (t - gap_aff) - adj;
            gap_aff = t;
        }
        let mu_aff = (gap_aff / two_n).max(0.0);

        // Early accept using zero-allocation reusable candidate buffers
        if !any_q_capped && !factor.is_regularized() && alpha_p_aff >= 1.0 && alpha_d_aff >= 1.0 {
            let est_rel_gap = gap_aff.abs() / (y_floor + obj_p.abs() + obj_d.abs());
            if est_rel_gap < config.tol
                && rel_primal < config.tol
                && rel_dual < config.tol
                && rel_u < config.tol
            {
                ws.ensure_cand_scratch(n, p);
                for ((cpv, pv), del) in ws.cand_pd.iter_mut().zip(&ws.pd).zip(&ws.aff) {
                    *cpv = PrimalDual {
                        d: (pv.d + del.dd).max(0.0),
                        s: (pv.s + del.ds).max(0.0),
                        z: (pv.z + del.dz).max(0.0),
                        w: (pv.w + del.dw).max(0.0),
                    };
                }
                for (j, &bj) in beta_eq.iter().enumerate().take(p) {
                    ws.cand_beta[j] = bj + ws.d_beta_aff[j];
                }
                for (dst, cpv) in ws.d_buf.iter_mut().zip(&ws.cand_pd) {
                    *dst = cpv.d;
                }
                xt_y_and_mat_vec_into(
                    x_eq_data,
                    n,
                    p,
                    &ws.d_buf,
                    &ws.cand_beta,
                    &mut ws.xt_d,
                    &mut ws.p_comps,
                    &mut ws.p_blk,
                    &mut ws.x_beta,
                );
                for ((rb, &bj), &xtd) in ws.r_b.iter_mut().zip(b_eq.iter()).zip(ws.xt_d.iter()) {
                    *rb = bj - xtd;
                }
                for (((rv, cpv), &tyi), &xbi) in
                    ws.res.iter_mut().zip(&ws.cand_pd).zip(ty).zip(&ws.x_beta)
                {
                    *rv = ResidPair {
                        u: 1.0 - cpv.d - cpv.s,
                        c: tyi - xbi - cpv.w + cpv.z,
                    };
                }
                let (post_gap, post_sw, post_sz, post_obj_d) =
                    fused_gap_and_objectives(&ws.cand_pd, ty, one_minus_tau);
                let post_gamma_dot = if gamma_eq.is_empty() {
                    0.0
                } else {
                    dot_kahan(&gamma_eq, &ws.cand_beta)?
                };
                let post_obj_p = tau * post_sw + one_minus_tau * post_sz - post_gamma_dot;
                let post_rel_gap = post_gap.abs() / (y_floor + post_obj_p.abs() + post_obj_d.abs());
                let (post_nc, post_nu) = resid_norms(&ws.res);
                let post_rel_primal = post_nc / (y_floor + y_norm);
                let post_rel_dual = norm2(&ws.r_b) / (1.0 + b_norm);
                let post_rel_u = post_nu / (1.0 + n_sqrt);
                if post_rel_gap < config.tol
                    && post_rel_primal < config.tol
                    && post_rel_dual < config.tol
                    && post_rel_u < config.tol
                {
                    ws.pd.copy_from_slice(&ws.cand_pd);
                    beta_eq.copy_from_slice(&ws.cand_beta);
                    final_rel_gap = post_rel_gap;
                    final_rel_primal = post_rel_primal;
                    final_rel_dual = post_rel_dual;
                    converged = true;
                    break;
                }
                for (dst, pv) in ws.d_buf.iter_mut().zip(&ws.pd) {
                    *dst = pv.d;
                }
                xt_y_and_mat_vec_into(
                    x_eq_data,
                    n,
                    p,
                    &ws.d_buf,
                    &beta_eq,
                    &mut ws.xt_d,
                    &mut ws.p_comps,
                    &mut ws.p_blk,
                    &mut ws.x_beta,
                );
                for ((rb, &bj), &xtd) in ws.r_b.iter_mut().zip(b_eq.iter()).zip(ws.xt_d.iter()) {
                    *rb = bj - xtd;
                }
                for (((rv, pv), &tyi), &xbi) in
                    ws.res.iter_mut().zip(&ws.pd).zip(ty).zip(&ws.x_beta)
                {
                    *rv = ResidPair {
                        u: 1.0 - pv.d - pv.s,
                        c: tyi - xbi - pv.w + pv.z,
                    };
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
        for ((((pv, rv), qi), del_aff), (aux, ccr)) in ws
            .pd
            .iter()
            .zip(&ws.res)
            .zip(&ws.q_diag)
            .zip(&ws.aff)
            .zip(ws.b_aux.iter_mut().zip(ws.cc_res.iter_mut()))
        {
            let rdz = target_mu - pv.d * pv.z - del_aff.dd * del_aff.dz;
            let rsw = target_mu - pv.s * pv.w - del_aff.ds * del_aff.dw;
            *ccr = CcRes { rdz, rsw };
            aux.qv = qi * rv.c + aux.qd * rdz - aux.qs * (rsw - pv.w * rv.u);
        }
        factor.solve_kkt_into(x_eq_data, n, p, ws, false, false)?;
        mat_vec_into(x_eq_data, n, p, &ws.d_beta, &mut ws.x_db);

        let cc_fast_ok = all_safe_denom
            && compute_step_directions_packed(
                &ws.pd,
                &ws.res,
                &ws.x_db,
                &ws.q_diag,
                &ws.b_aux,
                Some(&ws.cc_res),
                &mut ws.step,
            );
        if cc_fast_ok {
            for &i in &ws.capped_indices {
                let pv = ws.pd[i];
                let rv = ws.res[i];
                let ccr = ws.cc_res[i];
                let del = ws.step[i];
                let dz_raw = (ccr.rdz - pv.z * del.dd) / pv.d;
                let dw_raw = (ccr.rsw - pv.w * del.ds) / pv.s;
                let (dzi, dwi) = if dz_raw.is_finite() && dw_raw.is_finite() {
                    (dz_raw, dw_raw)
                } else {
                    compute_dz_dw_safe(
                        pv.d,
                        pv.s,
                        pv.z,
                        pv.w,
                        ccr.rdz,
                        ccr.rsw,
                        rv.u,
                        rv.c - ws.x_db[i],
                    )
                };
                ws.step[i].dz = dzi;
                ws.step[i].dw = dwi;
            }
        } else {
            for i in 0..n {
                let pv = ws.pd[i];
                let rv = ws.res[i];
                let aux = ws.b_aux[i];
                let ccr = ws.cc_res[i];
                let rc_xdb = rv.c - ws.x_db[i];
                let ddi = aux.qv - ws.q_diag[i] * ws.x_db[i];
                let dsi = rv.u - ddi;
                let (dzi, dwi) = if ws.q_diag[i] >= q_cap {
                    let dz_raw = (ccr.rdz - pv.z * ddi) / pv.d;
                    let dw_raw = (ccr.rsw - pv.w * dsi) / pv.s;
                    if dz_raw.is_finite() && dw_raw.is_finite() {
                        (dz_raw, dw_raw)
                    } else {
                        compute_dz_dw_safe(pv.d, pv.s, pv.z, pv.w, ccr.rdz, ccr.rsw, rv.u, rc_xdb)
                    }
                } else if aux.inv_den > 0.0 {
                    let p1 = pv.z * pv.s;
                    let p2 = pv.w * pv.d;
                    let common = pv.w * ccr.rdz + pv.z * (ccr.rsw - pv.w * rv.u);
                    let dz = (common - p1 * rc_xdb) * aux.inv_den;
                    let dw = (common + p2 * rc_xdb) * aux.inv_den;
                    if dz.is_finite() && dw.is_finite() {
                        (dz, dw)
                    } else {
                        compute_dz_dw_safe(pv.d, pv.s, pv.z, pv.w, ccr.rdz, ccr.rsw, rv.u, rc_xdb)
                    }
                } else {
                    compute_dz_dw_safe(pv.d, pv.s, pv.z, pv.w, ccr.rdz, ccr.rsw, rv.u, rc_xdb)
                };
                ws.step[i] = StepDelta {
                    dd: ddi,
                    ds: dsi,
                    dz: dzi,
                    dw: dwi,
                };
            }
        }

        // 5. Damped fraction-to-the-boundary step lengths
        let (alpha_p, alpha_d) = damped_step_lengths_packed(&ws.pd, &ws.step, config.damp_factor);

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
        let mut any_bad = false;
        for (pv, del) in ws.pd.iter_mut().zip(&ws.step) {
            let nd = pv.d + alpha_p * del.dd;
            let ns = pv.s + alpha_p * del.ds;
            let nz = pv.z + alpha_d * del.dz;
            let nw = pv.w + alpha_d * del.dw;
            any_bad |= !nd.is_finite() | !ns.is_finite() | !nz.is_finite() | !nw.is_finite();
            *pv = PrimalDual {
                d: nd.max(1e-300),
                s: ns.max(1e-300),
                z: nz.max(1e-300),
                w: nw.max(1e-300),
            };
        }
        if any_bad {
            return Err(QregError::InfeasibleProblem {
                context: "fit_frisch_newton (non-finite iterate update)",
            });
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

    let mut raw_coefficients = Vec::with_capacity(p);
    for j in 0..p {
        let bj = beta_eq[j] / scales_slice[j];
        if !bj.is_finite() {
            return Err(QregError::InfeasibleProblem {
                context: "fit_frisch_newton (non-finite unscaled coefficient)",
            });
        }
        raw_coefficients.push(bj);
    }

    let mut dual_out = Vec::with_capacity(n);
    dual_out.extend(ws.pd.iter().map(|pv| pv.d));

    if !full_outputs {
        return Ok(QregFit {
            tau,
            coefficients: raw_coefficients,
            residuals: Vec::new(),
            fitted_values: Vec::new(),
            dual_solution: dual_out,
            check_loss: 0.0,
            null_check_loss: 0.0,
            pseudo_r1: 0.0,
            iterations,
            duality_gap: final_rel_gap,
            primal_residual: final_rel_primal,
            dual_residual: final_rel_dual,
            n_obs: n,
            n_params: p,
            used_preprocessing: false,
            glob_fixup_rounds: 0,
        });
    }

    let coefficients = if gamma.is_none() {
        polish_flat_face_analytic_center_eq(
            ty,
            x_eq,
            scales_slice,
            &dual_out,
            tau,
            &raw_coefficients,
        )
        .unwrap_or(raw_coefficients)
    } else {
        raw_coefficients
    };

    let mut fitted_values = vec![0.0_f64; n];
    mat_vec_into(x.as_slice(), n, p, &coefficients, &mut fitted_values);
    let mut residuals = Vec::with_capacity(n);
    for i in 0..n {
        residuals.push(y[i] - fitted_values[i]);
    }
    let loss = check_loss_from_residuals(&residuals, weights, tau);
    let null_loss = match precomputed_null_loss {
        Some(nl) => nl,
        None => compute_null_check_loss(y, weights, tau)?,
    };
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
        dual_solution: dual_out,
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
    let mut ws = SolverWorkspace::new(x.ncols().max(1), x.ncols().max(1));
    fit_frisch_newton_preprocessed_core(y, x, tau, weights, config, None, None, &mut ws)
}

#[allow(clippy::too_many_arguments)]
fn fit_frisch_newton_preprocessed_core(
    y: &[f64],
    x: &Matrix,
    tau: f64,
    weights: Option<&[f64]>,
    config: &SolverConfig,
    precomputed: Option<&PrecomputedDesign>,
    precomputed_null_loss: Option<f64>,
    ws: &mut SolverWorkspace,
) -> QregResult<QregFit> {
    validate_inputs(y, x, tau, weights, None, config)?;
    let n = y.len();
    let p = x.ncols();

    if n < config.preprocessing_min_n || n <= 5 * p {
        return fit_frisch_newton_core(
            y,
            x,
            tau,
            weights,
            None,
            config,
            precomputed,
            true,
            precomputed_null_loss,
            Some(ws),
        );
    }

    let (tilde_y_cow, tilde_x_cow) = absorb_weights_cow(y, x, weights)?;
    let tilde_y = tilde_y_cow.as_ref();
    let tilde_x = tilde_x_cow.as_ref();
    let tx_slice = tilde_x.as_slice();

    // 1. Deterministic pilot subsample S_0 of size m = min(n/2, max(5p, ceil(0.8 * (pn)^(2/3))))
    let m_raw = (0.8 * ((p * n) as f64).powf(2.0 / 3.0)).ceil() as usize;
    let m = m_raw.max(5 * p).min(n / 2);
    let mut rng = Rng::seed_from_u64(config.preprocessing_seed ^ tau.to_bits());
    let pilot_idx = rng.sample_without_replacement(n, m)?;

    let mut y_pilot = Vec::with_capacity(m);
    let mut x_pilot_data = Vec::with_capacity(m * p);
    for &idx in &pilot_idx {
        y_pilot.push(tilde_y[idx]);
        x_pilot_data.extend_from_slice(&tx_slice[idx * p..(idx + 1) * p]);
    }
    let x_pilot = Matrix::from_raw_trusted(m, p, x_pilot_data);

    let pilot_cfg = SolverConfig {
        tol: config.tol.max(1e-7),
        use_preprocessing: false,
        ..config.clone()
    };
    let pilot_fit = match fit_frisch_newton_core(
        &y_pilot,
        &x_pilot,
        tau,
        None,
        None,
        &pilot_cfg,
        None,
        false,
        None,
        Some(ws),
    ) {
        Ok(f) => f,
        Err(_) => {
            return fit_frisch_newton_core(
                y,
                x,
                tau,
                weights,
                None,
                config,
                precomputed,
                true,
                precomputed_null_loss,
                Some(ws),
            )
        }
    };

    // Pilot inverse Gram matrix G_0 = (X_{S_0}^T X_{S_0})^{-1} directly from compact QR
    let g0_inv =
        match CompactQr::decompose_slice(x_pilot.as_slice(), m, p, Some(&mut ws.qr_col_buf))
            .and_then(|qr| qr.gram_inverse())
        {
            Ok(inv) => inv,
            Err(_) => {
                return fit_frisch_newton_core(
                    y,
                    x,
                    tau,
                    weights,
                    None,
                    config,
                    precomputed,
                    true,
                    precomputed_null_loss,
                    Some(ws),
                )
            }
        };

    // 2. Confidence band partition using leverage ell_i = sqrt(x_i^T G_0 x_i)
    let mut pilot_pred = vec![0.0_f64; n];
    mat_vec_into(tx_slice, n, p, &pilot_fit.coefficients, &mut pilot_pred);
    let mut signed_scores = Vec::with_capacity(n);
    let g0_slice = g0_inv.as_slice();

    for i in 0..n {
        let row = &tx_slice[i * p..(i + 1) * p];
        let mut quad = 0.0_f64;
        for j in 0..p {
            let rj = row[j];
            let g0_row = &g0_slice[j * p..(j + 1) * p];
            let mut off_sum = 0.0_f64;
            for k in (j + 1)..p {
                off_sum += g0_row[k] * row[k];
            }
            quad += rj * (g0_row[j] * rj + 2.0 * off_sum);
        }
        let ell = quad.max(1e-18).sqrt();
        let ri = tilde_y[i] - pilot_pred[i];
        signed_scores.push((ri / ell, i));
    }

    let max_mid = ((0.65 * (n as f64)) as usize).max(p + 1);
    let target_m = ((5.0 * ((p * n) as f64).sqrt()).ceil() as usize)
        .max(5 * p)
        .min(n / 2);
    let mut half_m = (target_m / 2).max(1);
    let center = ((tau * (n as f64)).round() as usize).clamp(0, n.saturating_sub(1));

    // Helper closure to build/rebuild (part, x_l, x_h, n_mid, n_l, n_h) for a given half_m
    // using O(n) dual-order-statistic partitioning on `signed_scores`.
    let partition_band = |scores: &mut [(f64, usize)],
                          half_w: usize,
                          part: &mut [i8],
                          x_l: &mut [f64],
                          x_l_comp: &mut [f64],
                          x_h: &mut [f64],
                          x_h_comp: &mut [f64]|
     -> usize {
        let lo_rank = center.saturating_sub(half_w);
        let hi_rank = (center + half_w).min(n.saturating_sub(1));
        scores.select_nth_unstable_by(hi_rank, |a, b| a.0.total_cmp(&b.0));
        let hi_thresh = scores[hi_rank].0;
        let lo_slice = &mut scores[..=hi_rank];
        let lo_idx = lo_rank.min(lo_slice.len() - 1);
        lo_slice.select_nth_unstable_by(lo_idx, |a, b| a.0.total_cmp(&b.0));
        let lo_thresh = lo_slice[lo_idx].0;

        part.fill(0);
        x_l.fill(0.0);
        x_l_comp.fill(0.0);
        x_h.fill(0.0);
        x_h_comp.fill(0.0);
        let mut n_mid_loc = 0_usize;
        for &(score, orig_i) in scores.iter() {
            if score < lo_thresh && score < 0.0 {
                part[orig_i] = -1;
                let row = &tx_slice[orig_i * p..(orig_i + 1) * p];
                for j in 0..p {
                    let yv = row[j] - x_l_comp[j];
                    let t = x_l[j] + yv;
                    x_l_comp[j] = (t - x_l[j]) - yv;
                    x_l[j] = t;
                }
            } else if score > hi_thresh && score > 0.0 {
                part[orig_i] = 1;
                let row = &tx_slice[orig_i * p..(orig_i + 1) * p];
                for j in 0..p {
                    let yv = row[j] - x_h_comp[j];
                    let t = x_h[j] + yv;
                    x_h_comp[j] = (t - x_h[j]) - yv;
                    x_h[j] = t;
                }
            } else {
                n_mid_loc += 1;
            }
        }
        n_mid_loc
    };

    let mut part = vec![0_i8; n];
    let mut x_l = vec![0.0_f64; p];
    let mut x_l_comp = vec![0.0_f64; p];
    let mut x_h = vec![0.0_f64; p];
    let mut x_h_comp = vec![0.0_f64; p];
    let mut n_mid = partition_band(
        &mut signed_scores,
        half_m,
        &mut part,
        &mut x_l,
        &mut x_l_comp,
        &mut x_h,
        &mut x_h_comp,
    );

    let reduced_cfg = SolverConfig {
        use_preprocessing: false,
        ..config.clone()
    };
    let max_abs_y = match precomputed {
        Some(pre) => pre.max_abs_y,
        None => tilde_y.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())),
    };

    // Reusable buffers across globbing fix-up rounds
    let mut mid_indices = Vec::with_capacity(n_mid.min(max_mid));
    let mut y_mid = Vec::with_capacity(n_mid.min(max_mid));
    let mut x_mid_data = Vec::with_capacity(n_mid.min(max_mid) * p);
    let mut gamma_glob = vec![0.0_f64; p];
    let mut full_tilde_pred = pilot_pred;
    let mut widenings = 0_usize;

    // 3. Exact globbing reduction with full-sample KKT sign verification, band widening on
    //    dual infeasibility (avoiding ill-conditioned Lambda pseudo-glob rows), and fix-up loop.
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
        let x_mid = Matrix::from_raw_trusted(n_mid, p, std::mem::take(&mut x_mid_data));

        for j in 0..p {
            gamma_glob[j] = tau * x_h[j] - (1.0 - tau) * x_l[j];
        }

        let cand_fit = match fit_frisch_newton_core(
            &y_mid,
            &x_mid,
            tau,
            None,
            Some(&gamma_glob),
            &reduced_cfg,
            None,
            false,
            None,
            Some(ws),
        ) {
            Ok(f) => f,
            Err(QregError::InfeasibleProblem { .. }) | Err(QregError::NonConvergence { .. }) => {
                x_mid_data = x_mid.into_data();
                if widenings >= 3 || half_m >= max_mid / 2 {
                    break;
                }
                widenings += 1;
                half_m = (half_m * 2).min(max_mid / 2);
                n_mid = partition_band(
                    &mut signed_scores,
                    half_m,
                    &mut part,
                    &mut x_l,
                    &mut x_l_comp,
                    &mut x_h,
                    &mut x_h_comp,
                );
                continue;
            }
            Err(_) => {
                return fit_frisch_newton_core(
                    y,
                    x,
                    tau,
                    weights,
                    None,
                    config,
                    precomputed,
                    true,
                    precomputed_null_loss,
                    Some(ws),
                )
            }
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

        if violations == 0 {
            let mut full_dual = vec![0.0_f64; n];
            for i in 0..n {
                if part[i] == 1 {
                    full_dual[i] = 1.0;
                }
            }
            for (&orig_idx, &d_val) in mid_indices.iter().zip(cand_fit.dual_solution.iter()) {
                full_dual[orig_idx] = d_val;
            }

            let y_norm = match precomputed {
                Some(pre) => pre.y_norm,
                None => norm2(tilde_y),
            };
            let (polished_coefs, was_polished) = polish_flat_face_analytic_center_fast(
                tilde_y,
                tilde_x,
                &full_tilde_pred,
                &full_dual,
                tau,
                &cand_fit.coefficients,
                y_norm,
                precomputed.map(|pre| pre.scales.as_slice()),
            )
            .unwrap_or_else(|_| (cand_fit.coefficients.clone(), false));

            // Recompute exact full dual residual ||(1-tau) X^T 1 - X^T d|| / (1 + ||b||)
            let mut xt_d = vec![0.0_f64; p];
            let mut p_comps = vec![0.0_f64; p];
            let mut p_blk = vec![0.0_f64; p];
            let xt_1: Cow<'_, [f64]> = if let Some(pre) = precomputed {
                xt_y_into(
                    tx_slice,
                    n,
                    p,
                    &full_dual,
                    &mut xt_d,
                    &mut p_comps,
                    &mut p_blk,
                );
                Cow::Borrowed(&pre.xt_ones_raw)
            } else {
                let mut c_sums = vec![0.0_f64; p];
                let mut c_comps = vec![0.0_f64; p];
                let mut c_blk = vec![0.0_f64; p];
                xt_col_sums_and_xt_y_into(
                    tx_slice,
                    n,
                    p,
                    &full_dual,
                    &mut c_sums,
                    &mut c_comps,
                    &mut c_blk,
                    &mut xt_d,
                    &mut p_comps,
                    &mut p_blk,
                );
                Cow::Owned(c_sums)
            };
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

            let fitted_values = if weights.is_none() && !was_polished {
                full_tilde_pred
            } else {
                let mut fv = vec![0.0_f64; n];
                mat_vec_into(x.as_slice(), n, p, &polished_coefs, &mut fv);
                fv
            };
            let mut residuals = Vec::with_capacity(n);
            for i in 0..n {
                residuals.push(y[i] - fitted_values[i]);
            }
            let loss = check_loss_from_residuals(&residuals, weights, tau);
            let null_loss = match precomputed_null_loss {
                Some(nl) => nl,
                None => compute_null_check_loss(y, weights, tau)?,
            };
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
                iterations: cand_fit.iterations,
                duality_gap: cand_fit.duality_gap,
                primal_residual: cand_fit.primal_residual,
                dual_residual: full_dual_res,
                n_obs: n,
                n_params: p,
                used_preprocessing: true,
                glob_fixup_rounds: round,
            });
        }
        // Reuse x_mid allocation on the next fix-up round
        x_mid_data = x_mid.into_data();
    }

    // Fallback to exact direct Frisch–Newton (reusing PrecomputedDesign if available)
    fit_frisch_newton_core(
        y,
        x,
        tau,
        weights,
        None,
        config,
        precomputed,
        true,
        precomputed_null_loss,
        Some(ws),
    )
}

/// Fast flat-face check operating solely over the sparse strict-complementarity active set
/// (~`p` rows instead of `n`), avoiding a full `n x p` equilibration copy whenever `rank(X_B) == p`.
#[allow(clippy::too_many_arguments)]
fn polish_flat_face_analytic_center_fast(
    tilde_y: &[f64],
    tilde_x: &Matrix,
    pred_init: &[f64],
    full_dual: &[f64],
    tau: f64,
    beta_init: &[f64],
    y_norm: f64,
    scales_hint: Option<&[f64]>,
) -> QregResult<(Vec<f64>, bool)> {
    let n = tilde_y.len();
    let p = tilde_x.ncols();
    let y_scale = 1.0 + y_norm / (n as f64).sqrt().max(1.0);
    let active_tol = 1e-7 * y_scale;

    let mut active_indices = Vec::with_capacity(p * 2);
    for i in 0..n {
        let di = full_dual[i];
        if di > 1e-6 && di < 1.0 - 1e-6 {
            let ri = tilde_y[i] - pred_init[i];
            if ri.abs() <= active_tol {
                active_indices.push(i);
            }
        }
    }

    if active_indices.len() >= p {
        let g_b_raw = xt_w_x_sparse_rows(tilde_x.as_slice(), p, &active_indices);
        let g_b_scaled = if let Some(sc) = scales_hint {
            let mut m = g_b_raw.into_data();
            for a in 0..p {
                for b in 0..p {
                    m[a * p + b] /= sc[a] * sc[b];
                }
            }
            Matrix::from_raw_trusted(p, p, m)
        } else {
            // Diagonal-equilibrate the tiny p x p active Gram matrix directly
            let mut m = g_b_raw.into_data();
            let mut inv_d = vec![1.0_f64; p];
            let mut full_diag = true;
            for j in 0..p {
                let d = m[j * p + j];
                if d > 1e-24 && d.is_finite() {
                    inv_d[j] = 1.0 / d.sqrt();
                } else {
                    full_diag = false;
                }
            }
            if full_diag {
                for a in 0..p {
                    for b in 0..p {
                        m[a * p + b] *= inv_d[a] * inv_d[b];
                    }
                }
            }
            Matrix::from_raw_trusted(p, p, m)
        };
        if let Ok(eig) = SymmetricEigen::decompose(&g_b_scaled) {
            let max_ev = eig.eigenvalues.first().copied().unwrap_or(0.0).max(0.0);
            let null_tol = 1e-10 * max_ev.max(1.0);
            if eig.eigenvalues.iter().all(|&ev| ev > null_tol) {
                return Ok((beta_init.to_vec(), false));
            }
        }
    }

    let eq = equilibrate_columns(tilde_x)?;
    let polished = polish_flat_face_analytic_center_eq(
        tilde_y, &eq.matrix, &eq.scales, full_dual, tau, beta_init,
    )?;
    let changed = polished
        .iter()
        .zip(beta_init.iter())
        .any(|(&a, &b)| (a - b).abs() > 0.0);
    Ok((polished, changed))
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

    let mut active_indices = Vec::with_capacity(p * 2);
    let mut is_active = vec![false; n];
    for i in 0..n {
        let di = full_dual[i];
        if di > 1e-6 && di < 1.0 - 1e-6 {
            let ri = tilde_y[i] - pred[i];
            if ri.abs() <= active_tol {
                active_indices.push(i);
                is_active[i] = true;
            }
        }
    }

    let g_b = xt_w_x_sparse_rows(x_eq.as_slice(), p, &active_indices);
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
