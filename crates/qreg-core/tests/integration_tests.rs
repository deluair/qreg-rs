use std::io::Cursor;
use std::path::Path;

use qreg_core::counterfactual::{
    counterfactual_cdf, counterfactual_quantiles, decompose_counterfactual, CounterfactualConfig,
    DecompositionOrder, QuadratureRule,
};
use qreg_core::dgp::{generate_mincer_panel, MincerDgpConfig};
use qreg_core::error::{QregError, QregResult};
use qreg_core::inference::{
    bootstrap_quantile, bootstrap_quantile_process, iid_covariance, permutation_test_quantile,
    powell_bandwidth, powell_covariance, wald_slope_equality_test, wald_test_linear, BandwidthRule,
    BootstrapConfig, BootstrapMethod, IidConfig, KernelType, PermutationConfig, PowellConfig,
    WildWeightType,
};
use qreg_core::io::{
    load_csv, load_csv_from_reader, load_csv_typed_from_reader, Dataset, JsonValue,
};
use qreg_core::linalg::{
    bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, f_cdf, f_inv_cdf, ln_beta, ln_gamma, log_sum_exp,
    mat_vec, normal_cdf, normal_inv_cdf, normal_pdf, regularized_incomplete_beta,
    regularized_incomplete_gamma_p, sample_quantile, student_t_cdf, student_t_inv_cdf,
    student_t_pdf, welford_mean_var, xt_w_x, CholeskyFactor, LdltFactor, Matrix, QrFactor,
};
use qreg_core::process::{
    canonical_tau_grid, fit_quantile_process, interquantile_difference,
    rearrange_conditional_quantiles, validate_tau_grid, ProcessConfig,
};
use qreg_core::rng::Rng;
use qreg_core::solver::{
    check_loss, check_loss_objective, fit_frisch_newton, fit_frisch_newton_preprocessed,
    fit_quantile, fit_quantile_perturbed, SolverConfig,
};

// ============================================================================
// Group A: Exact Closed-Form Analytical Solutions (checked to <= 1e-10)
// ============================================================================

#[test]
fn analytical_intercept_only_exact_sample_quantile() -> QregResult<()> {
    let n = 11_usize;
    let y: Vec<f64> = (1..=n).map(|k| k as f64).collect();
    let x = Matrix::new(n, 1, vec![1.0; n])?;
    let cfg = SolverConfig {
        tol: 1e-12,
        use_preprocessing: false,
        ..SolverConfig::default()
    };

    // Unique exact order-statistic quantiles when tau * n is non-integer:
    // tau = 0.25 -> 2.75 -> 3rd value = 3.0
    // tau = 0.50 -> 5.50 -> 6th value = 6.0
    // tau = 0.80 -> 8.80 -> 9th value = 9.0
    for &(tau, exact_q) in &[(0.25, 3.0), (0.50, 6.0), (0.80, 9.0)] {
        let fit = fit_frisch_newton(&y, &x, tau, None, None, &cfg)?;
        assert!(
            (fit.coefficients[0] - exact_q).abs() < 1e-10,
            "intercept quantile mismatch at tau={tau}: got={}, expected={exact_q}",
            fit.coefficients[0]
        );
        let exact_loss: f64 = y.iter().map(|&yi| check_loss(yi - exact_q, tau)).sum();
        assert!(
            (fit.check_loss - exact_loss).abs() < 1e-10,
            "check_loss mismatch at tau={tau}: got={}, expected={exact_loss}",
            fit.check_loss
        );
        assert!(fit.pseudo_r1.abs() < 1e-11);
    }
    Ok(())
}

#[test]
fn analytical_exact_noiseless_hyperplane() -> QregResult<()> {
    let n = 80;
    let p = 4;
    let beta_true = [2.5, -1.75, 0.625, 4.125];
    let mut rng = Rng::seed_from_u64(101);
    let mut x_data = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_f64() * 4.0 - 2.0;
        let x3 = if rng.next_f64() < 0.4 { 1.0 } else { 0.0 };
        x_data.extend_from_slice(&[1.0, x1, x2, x3]);
        y.push(beta_true[0] + beta_true[1] * x1 + beta_true[2] * x2 + beta_true[3] * x3);
    }
    let x = Matrix::new(n, p, x_data)?;
    let cfg = SolverConfig {
        tol: 1e-12,
        use_preprocessing: false,
        ..SolverConfig::default()
    };

    for &tau in &[0.05, 0.25, 0.50, 0.75, 0.95] {
        let fit = fit_frisch_newton(&y, &x, tau, None, None, &cfg)?;
        for (j, (&got, &expected)) in fit.coefficients.iter().zip(beta_true.iter()).enumerate() {
            assert!(
                (got - expected).abs() < 1e-10,
                "noiseless hyperplane error at tau={tau}, j={j}: got={got}, expected={expected}"
            );
        }
        assert!(fit.check_loss < 1e-10);
    }
    Ok(())
}

#[test]
fn analytical_two_group_cell_quantiles() -> QregResult<()> {
    // Disjoint cell design X = [1, g]: optimal beta_0 = Q_tau(Y | g=0),
    // beta_0 + beta_1 = Q_tau(Y | g=1). Using odd group sizes (15 and 17) ensures
    // strict uniqueness across tau in {0.10, 0.30, 0.50, 0.70, 0.90}.
    let y0: Vec<f64> = (1..=15).map(|k| (k as f64) * 1.25).collect();
    let y1: Vec<f64> = (1..=17).map(|k| 10.0 + (k as f64) * 0.75).collect();
    let mut y = Vec::with_capacity(y0.len() + y1.len());
    let mut x_data = Vec::with_capacity((y0.len() + y1.len()) * 2);
    for &v in &y0 {
        y.push(v);
        x_data.extend_from_slice(&[1.0, 0.0]);
    }
    for &v in &y1 {
        y.push(v);
        x_data.extend_from_slice(&[1.0, 1.0]);
    }
    let x = Matrix::new(y.len(), 2, x_data)?;
    let cfg = SolverConfig {
        tol: 1e-12,
        use_preprocessing: false,
        ..SolverConfig::default()
    };

    for &tau in &[0.10, 0.30, 0.50, 0.70, 0.90] {
        let fit = fit_frisch_newton(&y, &x, tau, None, None, &cfg)?;
        let q0_exact = sample_quantile(&y0, tau)?;
        let q1_exact = sample_quantile(&y1, tau)?;
        assert!(
            (fit.coefficients[0] - q0_exact).abs() < 1e-10,
            "cell0 mismatch at tau={tau}: got={}, exact={q0_exact}",
            fit.coefficients[0]
        );
        assert!(
            (fit.coefficients[1] - (q1_exact - q0_exact)).abs() < 1e-10,
            "cell1 diff mismatch at tau={tau}: got={}, exact={}",
            fit.coefficients[1],
            q1_exact - q0_exact
        );
    }
    Ok(())
}

#[test]
fn analytical_simple_linear_regression_exact_kkt_vertex() -> QregResult<()> {
    // Construct an exact unique LP vertex passing through (x=1, y=5) and (x=5, y=13),
    // i.e., true line y = 3.0 + 2.0 * x.
    // Place 4 points strictly above and 4 points strictly below symmetrically in x at
    // (0, +), (2, -), (4, +), (6, -) with equal total +/- counts around x=1 and x=5 so
    // sum_{u_i != 0} (tau - 1_{u_i < 0}) * [1, x_i] lies strictly inside the subdifferential
    // cone of the two active points (1, 5) and (5, 13) at tau = 0.5.
    let pts = [
        (0.0, 3.0 + 0.0 + 2.0),  // above (+2)
        (0.0, 3.0 + 0.0 - 2.0),  // below (-2)
        (1.0, 5.0),              // EXACT active point 1
        (2.0, 3.0 + 4.0 + 1.5),  // above
        (2.0, 3.0 + 4.0 - 1.5),  // below
        (4.0, 3.0 + 8.0 + 3.0),  // above
        (4.0, 3.0 + 8.0 - 3.0),  // below
        (5.0, 13.0),             // EXACT active point 2
        (6.0, 3.0 + 12.0 + 4.0), // above
        (6.0, 3.0 + 12.0 - 4.0), // below
    ];
    let n = pts.len();
    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 2);
    for &(xi, yi) in &pts {
        y.push(yi);
        x_data.extend_from_slice(&[1.0, xi]);
    }
    let x = Matrix::new(n, 2, x_data)?;
    let cfg = SolverConfig {
        tol: 1e-13,
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let fit = fit_frisch_newton(&y, &x, 0.50, None, None, &cfg)?;
    assert!((fit.coefficients[0] - 3.0).abs() < 1e-11);
    assert!((fit.coefficients[1] - 2.0).abs() < 1e-11);
    Ok(())
}

#[test]
fn analytical_location_scale_exact_discrete_symmetry() -> QregResult<()> {
    // At each covariate x_m in {0, 1, 2, 3, 4}, place 5 observations with exact scaled
    // residuals (1 + 0.5 * x_m) * {-2, -1, 0, 1, 2}.
    // At tau = 0.5, exact quantile is 1.5 + 2.0 * x;
    // at tau = 0.70 (rank 4 of 5 -> +1), exact quantile is (1.5 + 1.0) + (2.0 + 0.5) * x = 2.5 + 2.5 * x;
    // at tau = 0.30 (rank 2 of 5 -> -1), exact quantile is (1.5 - 1.0) + (2.0 - 0.5) * x = 0.5 + 1.5 * x.
    let res_levels = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let mut y = Vec::new();
    let mut x_data = Vec::new();
    for xm in 0..=4 {
        let xf = xm as f64;
        let loc = 1.5 + 2.0 * xf;
        let scale = 1.0 + 0.5 * xf;
        for &e in &res_levels {
            y.push(loc + scale * e);
            x_data.extend_from_slice(&[1.0, xf]);
        }
    }
    let x = Matrix::new(y.len(), 2, x_data)?;
    let cfg = SolverConfig {
        tol: 1e-13,
        use_preprocessing: false,
        ..SolverConfig::default()
    };

    for &(tau, b0_exact, b1_exact) in &[(0.30, 0.5, 1.5), (0.50, 1.5, 2.0), (0.70, 2.5, 2.5)] {
        let fit = fit_frisch_newton(&y, &x, tau, None, None, &cfg)?;
        assert!(
            (fit.coefficients[0] - b0_exact).abs() < 1e-10,
            "tau={tau} b0 got={}, exact={b0_exact}",
            fit.coefficients[0]
        );
        assert!(
            (fit.coefficients[1] - b1_exact).abs() < 1e-10,
            "tau={tau} b1 got={}, exact={b1_exact}",
            fit.coefficients[1]
        );
    }
    Ok(())
}

#[test]
fn analytical_powell_sandwich_and_wald_chi2_exact() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 120,
        n_clusters: 10,
        seed: 901,
        cluster_sd: 0.05,
        noise_sd: 0.25,
    })?;
    let x = Matrix::new(
        ds.n_obs(),
        3,
        (0..ds.n_obs())
            .flat_map(|i| {
                [
                    1.0,
                    ds.x.get(i, 1).unwrap_or(0.0),
                    ds.x.get(i, 2).unwrap_or(0.0),
                ]
            })
            .collect(),
    )?;
    let tau = 0.50;
    let fit = fit_frisch_newton(&ds.y, &x, tau, None, None, &SolverConfig::default())?;
    let c_manual = 0.4;
    let pcfg = PowellConfig {
        kernel: KernelType::Uniform,
        bandwidth_rule: BandwidthRule::Manual(c_manual),
        alpha: 0.05,
        small_sample_dof: true,
        cluster_ids: None,
    };
    let inf = powell_covariance(&fit, &x, None, &pcfg)?;

    // Hand-compute A_n = sum_i (0.5 / c * 1{|u_i| <= c}) x_i x_i^T and J_n = X^T X
    let n = x.nrows();
    let kw: Vec<f64> = fit
        .residuals
        .iter()
        .map(|&u| {
            if u.abs() <= c_manual {
                0.5 / c_manual
            } else {
                0.0
            }
        })
        .collect();
    let a_n = xt_w_x(&x, &kw)?;
    let a_inv = CholeskyFactor::decompose(&a_n, false)?.inverse()?;
    let j_n = xt_w_x(&x, &vec![1.0; n])?;
    let raw = a_inv.mat_mul(&j_n)?.mat_mul(&a_inv)?;
    let factor = ((n as f64) / ((n - 3) as f64)) * tau * (1.0 - tau);

    for i in 0..3 {
        for j in 0..3 {
            let expected = factor * raw.get(i, j).unwrap_or(0.0);
            let got = inf.cov_matrix.get(i, j).unwrap_or(0.0);
            assert!(
                (got - expected).abs() < 1e-12,
                "Powell analytical cov mismatch at ({i},{j}): got={got}, expected={expected}"
            );
        }
    }

    // Exact 1-df Wald identity: W = (b_j / se_j)^2
    let r = Matrix::new(1, 3, vec![0.0, 1.0, 0.0])?;
    let w = wald_test_linear(&inf.coefficients, &inf.cov_matrix, &r, &[0.0], inf.dof)?;
    let t_sq = inf.t_stats[1] * inf.t_stats[1];
    assert!((w.chi2_stat - t_sq).abs() < 1e-11);
    assert!((w.f_stat - t_sq).abs() < 1e-11);
    Ok(())
}

#[test]
fn analytical_interquantile_covariance_exact() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 100,
        n_clusters: 10,
        seed: 902,
        cluster_sd: 0.05,
        noise_sd: 0.30,
    })?;
    let x = Matrix::new(
        ds.n_obs(),
        2,
        (0..ds.n_obs())
            .flat_map(|i| [1.0, ds.x.get(i, 1).unwrap_or(0.0)])
            .collect(),
    )?;
    let cfg = SolverConfig {
        tol: 1e-12,
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let f1 = fit_frisch_newton(&ds.y, &x, 0.25, None, None, &cfg)?;
    let f2 = fit_frisch_newton(&ds.y, &x, 0.75, None, None, &cfg)?;
    let pcfg = PowellConfig {
        kernel: KernelType::Gaussian,
        bandwidth_rule: BandwidthRule::Manual(0.35),
        alpha: 0.05,
        small_sample_dof: false,
        cluster_ids: None,
    };
    let iq = interquantile_difference(&f1, &f2, &x, None, &pcfg)?;

    let a1_w: Vec<f64> = f1
        .residuals
        .iter()
        .map(|&u| normal_pdf(u / 0.35) / 0.35)
        .collect();
    let a2_w: Vec<f64> = f2
        .residuals
        .iter()
        .map(|&u| normal_pdf(u / 0.35) / 0.35)
        .collect();
    let a1_inv = CholeskyFactor::decompose(&xt_w_x(&x, &a1_w)?, false)?.inverse()?;
    let a2_inv = CholeskyFactor::decompose(&xt_w_x(&x, &a2_w)?, false)?.inverse()?;
    let j_mat = xt_w_x(&x, &vec![1.0; ds.n_obs()])?;
    let v1 = a1_inv.mat_mul(&j_mat)?.mat_mul(&a1_inv)?;
    let v2 = a2_inv.mat_mul(&j_mat)?.mat_mul(&a2_inv)?;
    let c12 = a1_inv.mat_mul(&j_mat)?.mat_mul(&a2_inv)?;

    let s11 = 0.25 * 0.75;
    let s22 = 0.75 * 0.25;
    let s12 = 0.25 - 0.25 * 0.75;
    for i in 0..2 {
        for j in 0..2 {
            let expected = s22 * v2.get(i, j).unwrap_or(0.0) + s11 * v1.get(i, j).unwrap_or(0.0)
                - s12 * (c12.get(i, j).unwrap_or(0.0) + c12.get(j, i).unwrap_or(0.0));
            let got = iq.cov_matrix.get(i, j).unwrap_or(0.0);
            assert!(
                (got - expected).abs() < 1e-12,
                "interquantile cov mismatch at ({i},{j}): got={got}, exact={expected}"
            );
        }
    }

    // Slope equality Wald stat for p=2 equals ((b_high[1] - b_low[1]) / se_diff[1])^2
    let weq = wald_slope_equality_test(&f1, &f2, &x, None, &pcfg, true)?;
    let expected_w = (iq.diff[1] / iq.std_errors[1]).powi(2);
    assert!((weq.chi2_stat - expected_w).abs() < 1e-11);
    Ok(())
}

#[test]
fn analytical_special_functions_and_stable_reductions() -> QregResult<()> {
    // Exponential(1/2) == Chi2(df=2): CDF(x) = 1 - exp(-x/2)
    for &x in &[0.2, 1.5, 4.0, 9.5] {
        let got = chi2_cdf(x, 2.0)?;
        let exact = 1.0 - (-0.5 * x).exp();
        assert!((got - exact).abs() < 1e-12);
    }
    // F(2, 2) CDF(x) = x / (1 + x)
    for &x in &[0.1, 1.0, 3.5, 12.0] {
        let got = f_cdf(x, 2.0, 2.0)?;
        let exact = x / (1.0 + x);
        assert!((got - exact).abs() < 1e-12);
    }
    // Student-t(df=1) is Cauchy: CDF(t) = 0.5 + atan(t)/pi
    for &t in &[-3.0, -1.0, 0.0, 1.0, 2.5] {
        let got = student_t_cdf(t, 1.0)?;
        let exact = 0.5 + t.atan() / std::f64::consts::PI;
        assert!((got - exact).abs() < 1e-12);
    }
    // Bivariate normal at origin: P(Z1 <= 0, Z2 <= 0; rho) = 1/4 + arcsin(rho)/(2*pi)
    for &rho in &[-0.95, -0.4, 0.0, 0.6, 0.95] {
        let got = bivariate_normal_cdf(0.0, 0.0, rho)?;
        let exact = 0.25 + rho.asin() / std::f64::consts::TAU;
        assert!((got - exact).abs() < 1e-12);
    }
    // log_sum_exp stability on extreme underflow/overflow arguments
    let extreme = [-1000.0, -1001.0, -999.5];
    let lse = log_sum_exp(&extreme)?;
    let expected_lse = -999.5 + ((-0.5_f64).exp() + (-1.5_f64).exp() + 1.0).ln();
    assert!((lse - expected_lse).abs() < 1e-13);

    // Welford variance catastrophic-cancellation check with huge mean 1e9
    let shifted = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0];
    let (m, v) = welford_mean_var(&shifted)?;
    assert!((m - (1e9 + 2.0)).abs() < 1e-6);
    assert!((v - 1.0).abs() < 1e-12);
    Ok(())
}

// ============================================================================
// Group B: Finite-Difference Verification of Every Analytical Gradient / Derivative
// ============================================================================

#[test]
fn finite_diff_check_loss_gradient_away_from_kinks() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 120,
        n_clusters: 6,
        seed: 301,
        cluster_sd: 0.05,
        noise_sd: 0.35,
    })?;
    let p = ds.n_params();
    let weights: Vec<f64> = (0..ds.n_obs())
        .map(|i| 0.5 + ((i % 5) as f64) * 0.25)
        .collect();

    // Evaluate at an off-optimum parameter vector guaranteed away from residual kinks
    let mut beta = vec![0.25; p];
    beta[0] = 1.113;
    beta[1] = 0.087;
    let min_abs_u = (0..ds.n_obs())
        .map(|i| {
            let fit_i: f64 = (0..p)
                .map(|j| ds.x.get(i, j).unwrap_or(0.0) * beta[j])
                .sum();
            (ds.y[i] - fit_i).abs()
        })
        .fold(f64::INFINITY, f64::min);
    assert!(min_abs_u > 1e-4, "test point landed too close to a kink");

    let h = 1e-6;
    for &(tau, use_w) in &[(0.15, false), (0.50, true), (0.85, true)] {
        let w_opt = if use_w {
            Some(weights.as_slice())
        } else {
            None
        };
        let pred = mat_vec(&ds.x, &beta)?;

        for j in 0..p {
            // Analytical gradient: d/d beta_j sum w_i rho_tau(y_i - x_i^T b)
            // = -sum_i w_i * (tau - 1{u_i < 0}) * x_{ij}
            let mut grad_ana = 0.0_f64;
            for i in 0..ds.n_obs() {
                let u_i = ds.y[i] - pred[i];
                let psi = if u_i >= 0.0 { tau } else { tau - 1.0 };
                let wi = w_opt.map_or(1.0, |w| w[i]);
                grad_ana -= wi * psi * ds.x.get(i, j).unwrap_or(0.0);
            }

            let mut bp = beta.clone();
            let mut bm = beta.clone();
            bp[j] += h;
            bm[j] -= h;
            let fp = check_loss_objective(&ds.y, &ds.x, &bp, w_opt, tau)?;
            let fm = check_loss_objective(&ds.y, &ds.x, &bm, w_opt, tau)?;
            let grad_fd = (fp - fm) / (2.0 * h);

            let scale = grad_ana.abs().max(1.0);
            assert!(
                (grad_ana - grad_fd).abs() <= 1e-8 * scale,
                "check_loss gradient mismatch at tau={tau}, j={j}: ana={grad_ana}, fd={grad_fd}"
            );
        }
    }
    Ok(())
}

#[test]
fn finite_diff_kkt_subgradient_and_directional_derivatives() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 150,
        n_clusters: 10,
        seed: 302,
        cluster_sd: 0.05,
        noise_sd: 0.25,
    })?;
    let p = ds.n_params();
    let cfg = SolverConfig {
        tol: 1e-12,
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let gamma: Vec<f64> = (0..p).map(|j| if j == 1 { 0.8 } else { -0.15 }).collect();

    for &(tau, gam) in &[(0.35, None), (0.65, Some(gamma.as_slice()))] {
        let fit = match gam {
            Some(g) => fit_quantile_perturbed(&ds.y, &ds.x, tau, None, g, &cfg)?,
            None => fit_frisch_newton(&ds.y, &ds.x, tau, None, None, &cfg)?,
        };

        // 1. Verify exact dual KKT equality: X^T (d_hat - (1 - tau) 1) == -gamma
        for j in 0..p {
            let mut lhs = 0.0_f64;
            for i in 0..ds.n_obs() {
                lhs += ds.x.get(i, j).unwrap_or(0.0) * (fit.dual_solution[i] - (1.0 - tau));
            }
            let rhs = gam.map_or(0.0, |g| -g[j]);
            assert!(
                (lhs - rhs).abs() < 1e-10,
                "KKT dual stationarity violation at tau={tau}, j={j}: lhs={lhs}, rhs={rhs}"
            );
        }

        // 2. Verify forward directional derivative >= 0 and matches exact analytical subdifferential
        //    Choose step h strictly smaller than any non-zero residual margin so we do not cross
        //    a non-active kink.
        let base_obj = fit.check_loss
            - gam.map_or(0.0, |g| {
                fit.coefficients
                    .iter()
                    .zip(g.iter())
                    .map(|(b, gi)| b * gi)
                    .sum::<f64>()
            });
        let min_nonbasic_u = fit
            .residuals
            .iter()
            .map(|&r| r.abs())
            .filter(|&a| a > 1e-8)
            .fold(f64::INFINITY, f64::min);
        let h = (0.05 * min_nonbasic_u / 25.0).clamp(1e-9, 1e-6);
        for j in 0..p {
            for &sign in &[-1.0_f64, 1.0_f64] {
                let mut b_step = fit.coefficients.clone();
                b_step[j] += sign * h;
                let step_obj = check_loss_objective(&ds.y, &ds.x, &b_step, None, tau)?
                    - gam.map_or(0.0, |g| {
                        b_step
                            .iter()
                            .zip(g.iter())
                            .map(|(b, gi)| b * gi)
                            .sum::<f64>()
                    });
                let dir_deriv_fd = (step_obj - base_obj) / h;
                assert!(
                    dir_deriv_fd >= -1e-6,
                    "negative directional derivative at KKT optimum: tau={tau}, j={j}, sign={sign}, dd={dir_deriv_fd}"
                );

                // Analytical one-sided directional derivative of rho_tau(u_i - h * s * x_{ij})
                let mut dir_deriv_ana = -gam.map_or(0.0, |g| sign * g[j]);
                for i in 0..ds.n_obs() {
                    let ui = fit.residuals[i];
                    let dv = -sign * ds.x.get(i, j).unwrap_or(0.0);
                    if ui > 1e-8 {
                        dir_deriv_ana += tau * dv;
                    } else if ui < -1e-8 {
                        dir_deriv_ana += (tau - 1.0) * dv;
                    } else {
                        dir_deriv_ana += check_loss(dv, tau);
                    }
                }
                assert!(
                    (dir_deriv_fd - dir_deriv_ana).abs() < 1e-3,
                    "directional derivative mismatch at tau={tau}, j={j}: fd={dir_deriv_fd}, ana={dir_deriv_ana}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn finite_diff_probability_cdfs_vs_analytical_pdfs() -> QregResult<()> {
    let h = 1e-6;

    // 1. Normal CDF derivative == normal_pdf
    for &z in &[-3.2, -1.5, 0.0, 0.8, 2.7] {
        let fd = (normal_cdf(z + h) - normal_cdf(z - h)) / (2.0 * h);
        let ana = normal_pdf(z);
        assert!(
            (fd - ana).abs() < 1e-10,
            "normal_cdf derivative mismatch at z={z}: fd={fd}, ana={ana}"
        );
    }

    // 2. Student-t CDF derivative == student_t_pdf
    for &df in &[1.0, 3.5, 10.0, 50.0] {
        for &t in &[-2.5, -0.4, 0.0, 1.3, 3.1] {
            let fd = (student_t_cdf(t + h, df)? - student_t_cdf(t - h, df)?) / (2.0 * h);
            let ana = student_t_pdf(t, df)?;
            assert!(
                (fd - ana).abs() < 1e-9,
                "student_t derivative mismatch at t={t}, df={df}: fd={fd}, ana={ana}"
            );
        }
    }

    // 3. Regularized incomplete beta derivative == beta PDF
    for &(a, b) in &[(0.8, 1.5), (2.5, 4.0), (5.0, 2.0)] {
        let log_norm = ln_beta(a, b)?;
        for &x in &[0.15, 0.5, 0.82] {
            let fd = (regularized_incomplete_beta(x + h, a, b)?
                - regularized_incomplete_beta(x - h, a, b)?)
                / (2.0 * h);
            let ana = ((a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() - log_norm).exp();
            assert!(
                (fd - ana).abs() < 1e-9,
                "incomplete beta derivative mismatch at x={x}, a={a}, b={b}: fd={fd}, ana={ana}"
            );
        }
    }

    // 4. Regularized incomplete gamma P derivative == gamma PDF & chi2 CDF derivative == chi2 PDF
    let h_g = 1e-5;
    for &(a, x) in &[(1.5, 0.8), (3.0, 2.5), (7.5, 9.0)] {
        let fd_g = (regularized_incomplete_gamma_p(a, x + h_g)?
            - regularized_incomplete_gamma_p(a, x - h_g)?)
            / (2.0 * h_g);
        let ana_g = ((a - 1.0) * x.ln() - x - ln_gamma(a)?).exp();
        assert!((fd_g - ana_g).abs() < 1e-9);
    }
    for &(df, x) in &[(1.0, 0.7), (4.0, 3.2), (12.0, 14.0)] {
        let a = 0.5 * df;
        let fd_c = (chi2_cdf(x + h_g, df)? - chi2_cdf(x - h_g, df)?) / (2.0 * h_g);
        let ana_c = ((a - 1.0) * (0.5 * x).ln() - 0.5 * x - ln_gamma(a)?).exp() * 0.5;
        assert!((fd_c - ana_c).abs() < 1e-9);
    }

    // 5. F(df1, df2) CDF derivative == F PDF
    for &(df1, df2, x) in &[(3.0, 12.0, 1.4), (8.0, 20.0, 2.1)] {
        let fd_f = (f_cdf(x + h, df1, df2)? - f_cdf(x - h, df1, df2)?) / (2.0 * h);
        let log_pdf = 0.5 * df1 * (df1 / df2).ln() + (0.5 * df1 - 1.0) * x.ln()
            - ln_beta(0.5 * df1, 0.5 * df2)?
            - 0.5 * (df1 + df2) * (1.0 + (df1 / df2) * x).ln();
        let ana_f = log_pdf.exp();
        assert!((fd_f - ana_f).abs() < 1e-9);
    }
    Ok(())
}

#[test]
fn finite_diff_inverse_cdfs_satisfy_inverse_function_theorem() -> QregResult<()> {
    let h = 1e-6;
    for &prob in &[0.10, 0.35, 0.50, 0.75, 0.92] {
        // Normal
        let z = normal_inv_cdf(prob)?;
        let dz_dp = (normal_inv_cdf(prob + h)? - normal_inv_cdf(prob - h)?) / (2.0 * h);
        assert!((dz_dp - 1.0 / normal_pdf(z)).abs() < 1e-7);

        // Student-t(df=7)
        let t = student_t_inv_cdf(prob, 7.0)?;
        let dt_dp =
            (student_t_inv_cdf(prob + h, 7.0)? - student_t_inv_cdf(prob - h, 7.0)?) / (2.0 * h);
        assert!((dt_dp - 1.0 / student_t_pdf(t, 7.0)?).abs() < 1e-6);

        // Chi2(df=5)
        let c = chi2_inv_cdf(prob, 5.0)?;
        let dc_dp = (chi2_inv_cdf(prob + h, 5.0)? - chi2_inv_cdf(prob - h, 5.0)?) / (2.0 * h);
        let chi2_pdf = (1.5 * (0.5 * c).ln() - 0.5 * c - ln_gamma(2.5)?).exp() * 0.5;
        assert!((dc_dp - 1.0 / chi2_pdf).abs() < 1e-5);

        // F(4, 15)
        let fv = f_inv_cdf(prob, 4.0, 15.0)?;
        let df_dp = (f_inv_cdf(prob + h, 4.0, 15.0)? - f_inv_cdf(prob - h, 4.0, 15.0)?) / (2.0 * h);
        let f_pdf = (2.0 * (4.0_f64 / 15.0).ln() + fv.ln()
            - ln_beta(2.0, 7.5)?
            - 9.5 * (1.0 + (4.0 / 15.0) * fv).ln())
        .exp();
        assert!((df_dp - 1.0 / f_pdf).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn finite_diff_bivariate_normal_mixed_partial_matches_density() -> QregResult<()> {
    let h = 1e-4;
    for &(x, y, rho) in &[
        (0.0, 0.0, 0.0),
        (0.5, -0.3, 0.65),
        (-1.1, -0.7, -0.55),
        (1.2, 0.9, 0.85),
        (1.2, 0.9, 0.95),
    ] {
        let f_pp = bivariate_normal_cdf(x + h, y + h, rho)?;
        let f_pm = bivariate_normal_cdf(x + h, y - h, rho)?;
        let f_mp = bivariate_normal_cdf(x - h, y + h, rho)?;
        let f_mm = bivariate_normal_cdf(x - h, y - h, rho)?;
        let mixed_fd = (f_pp - f_pm - f_mp + f_mm) / (4.0 * h * h);

        let omr2 = 1.0 - rho * rho;
        let q = (x * x - 2.0 * rho * x * y + y * y) / omr2;
        let density = (-0.5 * q).exp() / (std::f64::consts::TAU * omr2.sqrt());
        assert!(
            (mixed_fd - density).abs() < 1e-7,
            "bivariate normal mixed partial mismatch at ({x},{y},{rho}): fd={mixed_fd}, exact={density}"
        );
    }
    Ok(())
}

#[test]
fn finite_diff_iid_kernel_density_and_counterfactual_cdf_jumps() -> QregResult<()> {
    // Verify Silverman / Manual kernel density in iid_covariance matches finite difference
    // of the Gaussian-smoothed empirical residual CDF: F_c(r) = (1/N) sum_i Phi((r - u_i)/c)
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 120,
        n_clusters: 6,
        seed: 309,
        cluster_sd: 0.0,
        noise_sd: 0.30,
    })?;
    let x = Matrix::new(
        ds.n_obs(),
        2,
        (0..ds.n_obs())
            .flat_map(|i| [1.0, ds.x.get(i, 1).unwrap_or(0.0)])
            .collect(),
    )?;
    let tau = 0.50;
    let fit = fit_frisch_newton(&ds.y, &x, tau, None, None, &SolverConfig::default())?;
    let bw = 0.25;
    let iid = iid_covariance(
        &fit,
        &x,
        None,
        &IidConfig {
            bandwidth_rule: BandwidthRule::Manual(bw),
            alpha: 0.05,
            small_sample_dof: false,
        },
    )?;

    let smoothed_cdf = |r: f64| -> f64 {
        fit.residuals
            .iter()
            .map(|&ui| normal_cdf((r - ui) / bw))
            .sum::<f64>()
            / (ds.n_obs() as f64)
    };
    let h = 1e-6;
    let f0_fd = (smoothed_cdf(h) - smoothed_cdf(-h)) / (2.0 * h);
    let sparsity_fd = 1.0 / f0_fd;
    let xtx_inv =
        CholeskyFactor::decompose(&xt_w_x(&x, &vec![1.0; ds.n_obs()])?, false)?.inverse()?;
    let expected_se0 =
        (sparsity_fd * sparsity_fd * tau * (1.0 - tau) * xtx_inv.get(0, 0).unwrap_or(0.0)).sqrt();
    assert!((iid.std_errors[0] - expected_se0).abs() < 1e-9);

    // Counterfactual CDF monotonicity & inversion bracketing
    let pfit = fit_quantile_process(
        &ds.y,
        &x,
        None,
        &ProcessConfig {
            taus: canonical_tau_grid(),
            ..ProcessConfig::default()
        },
    )?;
    let eval = vec![0.10, 0.50, 0.90];
    let qs = counterfactual_quantiles(
        &pfit.coefficients,
        &x,
        None,
        &canonical_tau_grid(),
        &eval,
        QuadratureRule::Trapezoidal,
    )?;
    let cdfs_at_q = counterfactual_cdf(
        &pfit.coefficients,
        &x,
        None,
        &canonical_tau_grid(),
        QuadratureRule::Trapezoidal,
        &qs,
    )?;
    let qs_minus: Vec<f64> = qs.iter().map(|&q| q - 1e-9).collect();
    let cdfs_below_q = counterfactual_cdf(
        &pfit.coefficients,
        &x,
        None,
        &canonical_tau_grid(),
        QuadratureRule::Trapezoidal,
        &qs_minus,
    )?;
    for (k, &t) in eval.iter().enumerate() {
        assert!(cdfs_at_q[k] + 1e-12 >= t);
        assert!(cdfs_below_q[k] <= t + 1e-12);
    }
    Ok(())
}

// ============================================================================
// Group C: Monte Carlo Unbiasedness & Confidence Interval Coverage
// ============================================================================

#[test]
fn monte_carlo_unbiasedness_location_scale_dgp() -> QregResult<()> {
    // Location-scale DGP: y_i = 1.0 + 2.0 x1_i - 1.0 x2_i + (1.0 + 0.4 x1_i) * eps_i,
    // where x1_i ~ U(0, 2), x2_i ~ N(0, 1), eps_i ~ N(0, 1).
    // Exact conditional quantile slope:
    //   beta(tau) = [1.0 + Phi^{-1}(tau), 2.0 + 0.4 * Phi^{-1}(tau), -1.0].
    let r_reps = 120_usize;
    let n = 400_usize;
    let p = 3_usize;
    let taus = [0.25, 0.50, 0.75];
    let mut sum_coefs = vec![vec![0.0_f64; p]; taus.len()];
    let mut master = Rng::seed_from_u64(4242);
    let cfg = SolverConfig {
        tol: 1e-10,
        use_preprocessing: false,
        ..SolverConfig::default()
    };

    for _ in 0..r_reps {
        let mut x_data = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let x1 = 2.0 * master.next_f64();
            let x2 = master.next_standard_normal();
            let eps = master.next_standard_normal();
            x_data.extend_from_slice(&[1.0, x1, x2]);
            y.push(1.0 + 2.0 * x1 - 1.0 * x2 + (1.0 + 0.4 * x1) * eps);
        }
        let x = Matrix::new(n, p, x_data)?;
        for (k, &tau) in taus.iter().enumerate() {
            let fit = fit_frisch_newton(&y, &x, tau, None, None, &cfg)?;
            for (sum_j, &coef_j) in sum_coefs[k].iter_mut().zip(fit.coefficients.iter()) {
                *sum_j += coef_j;
            }
        }
    }

    for (k, &tau) in taus.iter().enumerate() {
        let z_tau = normal_inv_cdf(tau)?;
        let exact = [1.0 + z_tau, 2.0 + 0.4 * z_tau, -1.0];
        for j in 0..p {
            let mc_mean = sum_coefs[k][j] / (r_reps as f64);
            assert!(
                (mc_mean - exact[j]).abs() < 0.035,
                "Monte Carlo bias too large at tau={tau}, j={j}: mean={mc_mean:.4}, exact={:.4}",
                exact[j]
            );
        }
    }
    Ok(())
}

#[test]
fn monte_carlo_ci_coverage_powell_and_iid() -> QregResult<()> {
    let r_reps = 150_usize;
    let n = 800_usize;
    let p = 3_usize;
    let beta_true = [0.5, 1.5, -0.8];
    let tau = 0.50;
    let mut master = Rng::seed_from_u64(8888);
    let mut cov_powell = [0_usize; 3];
    let mut cov_iid = [0_usize; 3];
    let scfg = SolverConfig {
        tol: 1e-9,
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let pcfg = PowellConfig {
        kernel: KernelType::Epanechnikov,
        bandwidth_rule: BandwidthRule::HallSheather,
        ..PowellConfig::default()
    };
    let icfg = IidConfig::default();

    for _ in 0..r_reps {
        let mut x_data = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let x1 = master.next_standard_normal();
            let x2 = if master.next_f64() < 0.5 { 1.0 } else { 0.0 };
            let eps = 0.6 * master.next_standard_normal();
            x_data.extend_from_slice(&[1.0, x1, x2]);
            y.push(beta_true[0] + beta_true[1] * x1 + beta_true[2] * x2 + eps);
        }
        let x = Matrix::new(n, p, x_data)?;
        let fit = fit_frisch_newton(&y, &x, tau, None, None, &scfg)?;
        let inf_p = powell_covariance(&fit, &x, None, &pcfg)?;
        let inf_i = iid_covariance(&fit, &x, None, &icfg)?;
        for j in 0..p {
            if inf_p.ci_lower[j] <= beta_true[j] && beta_true[j] <= inf_p.ci_upper[j] {
                cov_powell[j] += 1;
            }
            if inf_i.ci_lower[j] <= beta_true[j] && beta_true[j] <= inf_i.ci_upper[j] {
                cov_iid[j] += 1;
            }
        }
    }

    for j in 0..p {
        let rate_p = (cov_powell[j] as f64) / (r_reps as f64);
        let rate_i = (cov_iid[j] as f64) / (r_reps as f64);
        assert!(
            (0.88..=0.99).contains(&rate_p),
            "Powell 95% CI coverage out of range for j={j}: {rate_p:.3}"
        );
        assert!(
            (0.88..=0.99).contains(&rate_i),
            "IID 95% CI coverage out of range for j={j}: {rate_i:.3}"
        );
    }
    Ok(())
}

#[test]
fn monte_carlo_ci_coverage_clustered_powell_vs_unclustered() -> QregResult<()> {
    // Cluster-randomized DGP: G = 40 clusters, m = 12 obs/cluster, cluster-level treatment x1_g
    // with strong intracluster shock eta_g ~ N(0, 0.45^2). Clustered Powell should cover ~95%,
    // while unclustered Powell should severely under-cover the cluster-level slope.
    let r_reps = 80_usize;
    let g_count = 40_usize;
    let m_per = 12_usize;
    let n = g_count * m_per;
    let beta_true = [1.0, 0.75];
    let mut master = Rng::seed_from_u64(5150);
    let mut cov_cl = 0_usize;
    let mut cov_hc = 0_usize;

    let clusters: Vec<usize> = (0..n).map(|i| i / m_per).collect();
    let scfg = SolverConfig {
        tol: 1e-9,
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let hc_cfg = PowellConfig::default();
    let cl_cfg = PowellConfig {
        cluster_ids: Some(clusters),
        ..PowellConfig::default()
    };

    for _ in 0..r_reps {
        let mut x_data = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n);
        for _ in 0..g_count {
            let x_g = master.next_standard_normal();
            let eta_g = 0.45 * master.next_standard_normal();
            for _ in 0..m_per {
                let eps = 0.25 * master.next_standard_normal();
                x_data.extend_from_slice(&[1.0, x_g]);
                y.push(beta_true[0] + beta_true[1] * x_g + eta_g + eps);
            }
        }
        let x = Matrix::new(n, 2, x_data)?;
        let fit = fit_frisch_newton(&y, &x, 0.50, None, None, &scfg)?;
        let inf_hc = powell_covariance(&fit, &x, None, &hc_cfg)?;
        let inf_cl = powell_covariance(&fit, &x, None, &cl_cfg)?;
        if inf_hc.ci_lower[1] <= beta_true[1] && beta_true[1] <= inf_hc.ci_upper[1] {
            cov_hc += 1;
        }
        if inf_cl.ci_lower[1] <= beta_true[1] && beta_true[1] <= inf_cl.ci_upper[1] {
            cov_cl += 1;
        }
    }

    let rate_cl = (cov_cl as f64) / (r_reps as f64);
    let rate_hc = (cov_hc as f64) / (r_reps as f64);
    assert!(
        (0.85..=0.99).contains(&rate_cl),
        "Clustered Powell 95% CI coverage out of range: {rate_cl:.3}"
    );
    assert!(
        rate_cl > rate_hc + 0.15,
        "Expected clustered coverage ({rate_cl:.3}) >> unclustered HC ({rate_hc:.3})"
    );
    Ok(())
}

#[test]
fn monte_carlo_wald_test_null_size_calibration() -> QregResult<()> {
    // Under H_0: beta_1 = 0, beta_2 = 0, rejection rate at alpha = 0.05 should sit near 0.05.
    let r_reps = 160_usize;
    let n = 300_usize;
    let p = 3_usize;
    let mut master = Rng::seed_from_u64(7070);
    let mut rejections = 0_usize;
    let scfg = SolverConfig {
        tol: 1e-9,
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let icfg = IidConfig::default();
    let r_mat = Matrix::new(2, 3, vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0])?;

    for _ in 0..r_reps {
        let mut x_data = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let x1 = master.next_standard_normal();
            let x2 = master.next_standard_normal();
            let eps = 0.5 * master.next_standard_normal();
            x_data.extend_from_slice(&[1.0, x1, x2]);
            y.push(2.0 + eps);
        }
        let x = Matrix::new(n, p, x_data)?;
        let fit = fit_frisch_newton(&y, &x, 0.50, None, None, &scfg)?;
        let inf = iid_covariance(&fit, &x, None, &icfg)?;
        let w = wald_test_linear(
            &inf.coefficients,
            &inf.cov_matrix,
            &r_mat,
            &[0.0, 0.0],
            inf.dof,
        )?;
        if w.chi2_pvalue < 0.05 {
            rejections += 1;
        }
    }

    let size = (rejections as f64) / (r_reps as f64);
    assert!(
        (0.01..=0.12).contains(&size),
        "Wald null rejection rate at alpha=0.05 calibrated poorly: {size:.3}"
    );
    Ok(())
}

// ============================================================================
// Group D: Numerical Invariance & Equivariance Tests
// ============================================================================

#[test]
fn invariance_response_scaling_and_affine_shift() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 200,
        n_clusters: 10,
        seed: 1201,
        cluster_sd: 0.05,
        noise_sd: 0.25,
    })?;
    let p = ds.n_params();
    let cfg = SolverConfig {
        tol: 1e-12,
        use_preprocessing: false,
        ..SolverConfig::default()
    };

    for &tau in &[0.15, 0.50, 0.85] {
        let base = fit_frisch_newton(&ds.y, &ds.x, tau, None, None, &cfg)?;

        // Positive scaling: y -> c * y => beta -> c * beta, check_loss -> c * check_loss
        let c = 7.5;
        let y_scaled: Vec<f64> = ds.y.iter().map(|&v| c * v).collect();
        let fit_scaled = fit_frisch_newton(&y_scaled, &ds.x, tau, None, None, &cfg)?;
        for j in 0..p {
            assert!((fit_scaled.coefficients[j] - c * base.coefficients[j]).abs() < 1e-9);
        }
        assert!((fit_scaled.check_loss - c * base.check_loss).abs() < 1e-9);

        // Regression shift equivariance: y -> y + X * delta => beta -> beta + delta
        let delta: Vec<f64> = (0..p).map(|j| 0.3 * ((j as f64) - 2.0)).collect();
        let x_delta = mat_vec(&ds.x, &delta)?;
        let y_shifted: Vec<f64> =
            ds.y.iter()
                .zip(x_delta.iter())
                .map(|(yi, di)| yi + di)
                .collect();
        let fit_shifted = fit_frisch_newton(&y_shifted, &ds.x, tau, None, None, &cfg)?;
        for (j, (&got, (&b, &d))) in fit_shifted
            .coefficients
            .iter()
            .zip(base.coefficients.iter().zip(delta.iter()))
            .enumerate()
        {
            assert!(
                (got - (b + d)).abs() < 1e-9,
                "shift equivariance error at tau={tau}, j={j}"
            );
        }
        assert!((fit_shifted.check_loss - base.check_loss).abs() < 1e-9);
    }
    Ok(())
}

#[test]
fn invariance_design_reparameterization_and_extreme_column_scales() -> QregResult<()> {
    let n = 150;
    let p = 3;
    let mut rng = Rng::seed_from_u64(1202);
    let mut x_data = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        x_data.extend_from_slice(&[1.0, x1, x2]);
        y.push(1.0 + 0.5 * x1 - 0.8 * x2 + 0.3 * rng.next_student_t(5.0)?);
    }
    let x = Matrix::new(n, p, x_data)?;
    let cfg = SolverConfig {
        tol: 1e-12,
        use_preprocessing: false,
        equilibrate_columns: true,
        ..SolverConfig::default()
    };
    let base = fit_frisch_newton(&y, &x, 0.35, None, None, &cfg)?;

    // Invertible non-diagonal reparameterization A with disparate column scales (1e-4 to 1e4)
    let a_mat = Matrix::new(
        p,
        p,
        vec![
            1e4, 2.0, -0.5, //
            0.0, 1e-4, 0.25, //
            0.0, 0.0, 50.0, //
        ],
    )?;
    let x_rep = x.mat_mul(&a_mat)?;
    let fit_rep = fit_frisch_newton(&y, &x_rep, 0.35, None, None, &cfg)?;
    let mapped_back = mat_vec(&a_mat, &fit_rep.coefficients)?;
    for (j, (&got, &expected)) in mapped_back.iter().zip(base.coefficients.iter()).enumerate() {
        assert!(
            (got - expected).abs() < 1e-8,
            "reparameterization invariance failed at j={j}: got={got}, expected={expected}"
        );
    }
    assert!((fit_rep.check_loss - base.check_loss).abs() < 1e-9);
    Ok(())
}

#[test]
fn invariance_row_permutation_and_weight_scaling() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 450,
        n_clusters: 25,
        seed: 1203,
        cluster_sd: 0.05,
        noise_sd: 0.25,
    })?;
    let n = ds.n_obs();
    let p = ds.n_params();
    let mut rng = Rng::seed_from_u64(999);
    let weights: Vec<f64> = (0..n).map(|i| 0.5 + ((i % 4) as f64) * 0.5).collect();
    let clusters = ds.clusters.clone().ok_or(QregError::InvalidParameter {
        name: "clusters",
        reason: "expected clusters".to_string(),
    })?;

    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm)?;

    let y_perm: Vec<f64> = perm.iter().map(|&i| ds.y[i]).collect();
    let x_perm = ds.x.select_rows(&perm)?;
    let w_perm: Vec<f64> = perm.iter().map(|&i| weights[i]).collect();
    let cl_perm: Vec<usize> = perm.iter().map(|&i| clusters[i]).collect();

    let cfg = SolverConfig {
        tol: 1e-12,
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let f_orig = fit_frisch_newton(&ds.y, &ds.x, 0.40, Some(&weights), None, &cfg)?;
    let f_perm = fit_frisch_newton(&y_perm, &x_perm, 0.40, Some(&w_perm), None, &cfg)?;
    let f_pre = fit_frisch_newton_preprocessed(&ds.y, &ds.x, 0.40, Some(&weights), &cfg)?;
    for j in 0..p {
        assert!((f_orig.coefficients[j] - f_perm.coefficients[j]).abs() < 1e-10);
        assert!((f_orig.coefficients[j] - f_pre.coefficients[j]).abs() < 1e-10);
    }
    assert!((f_orig.check_loss - f_perm.check_loss).abs() < 1e-10);

    // Unclustered Powell SE and IID SE are invariant to < 1e-10 under row permutation;
    // clustered Powell SE uses the indicator 1{u_i < 0} which can flip at the p basic zero
    // residuals (|u_i| ~ 1e-15), so check relative agreement alongside exact HC & IID checks.
    let p_hc_orig = powell_covariance(&f_orig, &ds.x, Some(&weights), &PowellConfig::default())?;
    let p_hc_perm = powell_covariance(&f_perm, &x_perm, Some(&w_perm), &PowellConfig::default())?;
    let i_orig_p = iid_covariance(&f_orig, &ds.x, Some(&weights), &IidConfig::default())?;
    let i_perm_p = iid_covariance(&f_perm, &x_perm, Some(&w_perm), &IidConfig::default())?;
    let p_cl_orig = powell_covariance(
        &f_orig,
        &ds.x,
        Some(&weights),
        &PowellConfig {
            cluster_ids: Some(clusters.clone()),
            ..PowellConfig::default()
        },
    )?;
    let p_cl_perm = powell_covariance(
        &f_perm,
        &x_perm,
        Some(&w_perm),
        &PowellConfig {
            cluster_ids: Some(cl_perm),
            ..PowellConfig::default()
        },
    )?;
    for j in 0..p {
        assert!((p_hc_orig.std_errors[j] - p_hc_perm.std_errors[j]).abs() < 1e-10);
        assert!((i_orig_p.std_errors[j] - i_perm_p.std_errors[j]).abs() < 1e-10);
        let rel = (p_cl_orig.std_errors[j] - p_cl_perm.std_errors[j]).abs()
            / p_cl_orig.std_errors[j].max(1e-12);
        assert!(
            rel < 0.08,
            "clustered SE perm drift too large at j={j}: {rel}"
        );
    }

    // Weight scaling w -> alpha * w leaves beta_hat, pseudo_r1, Powell SE, IID SE invariant
    let w_scaled: Vec<f64> = weights.iter().map(|&wi| 3.25 * wi).collect();
    let f_wscaled = fit_frisch_newton(&ds.y, &ds.x, 0.40, Some(&w_scaled), None, &cfg)?;
    let p_wscaled =
        powell_covariance(&f_wscaled, &ds.x, Some(&w_scaled), &PowellConfig::default())?;
    let p_orig = powell_covariance(&f_orig, &ds.x, Some(&weights), &PowellConfig::default())?;
    let i_wscaled = iid_covariance(&f_wscaled, &ds.x, Some(&w_scaled), &IidConfig::default())?;
    let i_orig = iid_covariance(&f_orig, &ds.x, Some(&weights), &IidConfig::default())?;
    for j in 0..p {
        assert!((f_orig.coefficients[j] - f_wscaled.coefficients[j]).abs() < 1e-10);
        assert!((p_orig.std_errors[j] - p_wscaled.std_errors[j]).abs() < 1e-10);
        assert!((i_orig.std_errors[j] - i_wscaled.std_errors[j]).abs() < 1e-10);
    }
    assert!((f_orig.pseudo_r1 - f_wscaled.pseudo_r1).abs() < 1e-11);
    Ok(())
}

#[test]
fn invariance_multithread_determinism_across_all_parallel_apis() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 240,
        n_clusters: 12,
        seed: 1204,
        cluster_sd: 0.08,
        noise_sd: 0.28,
    })?;
    let taus = vec![0.10, 0.25, 0.50, 0.75, 0.90];

    // 1. Quantile process
    let p1 = fit_quantile_process(
        &ds.y,
        &ds.x,
        None,
        &ProcessConfig {
            taus: taus.clone(),
            solver: SolverConfig::default(),
            n_threads: Some(1),
            compute_crossing_diagnostics: true,
        },
    )?;
    let p4 = fit_quantile_process(
        &ds.y,
        &ds.x,
        None,
        &ProcessConfig {
            taus: taus.clone(),
            solver: SolverConfig::default(),
            n_threads: Some(4),
            compute_crossing_diagnostics: true,
        },
    )?;
    assert_eq!(p1.coefficients, p4.coefficients);

    // 2. Process bootstrap (WildClusterHagemann)
    let bp1 = bootstrap_quantile_process(
        &p1,
        &ds.y,
        &ds.x,
        None,
        ds.clusters.as_deref(),
        &BootstrapConfig {
            method: BootstrapMethod::WildClusterHagemann {
                weights: WildWeightType::Mammen,
            },
            n_reps: 20,
            seed: 55,
            n_threads: Some(1),
            ..BootstrapConfig::default()
        },
    )?;
    let bp4 = bootstrap_quantile_process(
        &p1,
        &ds.y,
        &ds.x,
        None,
        ds.clusters.as_deref(),
        &BootstrapConfig {
            method: BootstrapMethod::WildClusterHagemann {
                weights: WildWeightType::Mammen,
            },
            n_reps: 20,
            seed: 55,
            n_threads: Some(4),
            ..BootstrapConfig::default()
        },
    )?;
    assert_eq!(bp1.uniform_band, bp4.uniform_band);

    // 3. Permutation test
    let perm1 = permutation_test_quantile(
        &p1.fits[2],
        &ds.y,
        &ds.x,
        None,
        ds.clusters.as_deref(),
        &PermutationConfig {
            n_perms: 15,
            seed: 77,
            n_threads: Some(1),
            tested_columns: Some(vec![1, 5]),
            solver: SolverConfig::default(),
        },
    )?;
    let perm4 = permutation_test_quantile(
        &p1.fits[2],
        &ds.y,
        &ds.x,
        None,
        ds.clusters.as_deref(),
        &PermutationConfig {
            n_perms: 15,
            seed: 77,
            n_threads: Some(4),
            tested_columns: Some(vec![1, 5]),
            solver: SolverConfig::default(),
        },
    )?;
    assert_eq!(perm1.perm_std_errors, perm4.perm_std_errors);
    assert_eq!(perm1.p_values, perm4.p_values);

    // 4. Counterfactual decomposition with bootstrap
    let x_sub = Matrix::new(
        120,
        2,
        (0..120)
            .flat_map(|i| [1.0, ds.x.get(i, 1).unwrap_or(0.0)])
            .collect(),
    )?;
    let x_sub2 = Matrix::new(
        120,
        2,
        (120..240)
            .flat_map(|i| [1.0, ds.x.get(i, 1).unwrap_or(0.0)])
            .collect(),
    )?;
    let cf1 = decompose_counterfactual(
        &ds.y[..120],
        &x_sub,
        None,
        None,
        &ds.y[120..240],
        &x_sub2,
        None,
        None,
        &CounterfactualConfig {
            eval_taus: vec![0.25, 0.50, 0.75],
            reg_taus: vec![0.25, 0.50, 0.75],
            bootstrap_reps: 16,
            n_threads: Some(1),
            ..CounterfactualConfig::default()
        },
    )?;
    let cf4 = decompose_counterfactual(
        &ds.y[..120],
        &x_sub,
        None,
        None,
        &ds.y[120..240],
        &x_sub2,
        None,
        None,
        &CounterfactualConfig {
            eval_taus: vec![0.25, 0.50, 0.75],
            reg_taus: vec![0.25, 0.50, 0.75],
            bootstrap_reps: 16,
            n_threads: Some(4),
            ..CounterfactualConfig::default()
        },
    )?;
    assert_eq!(cf1.total_effect, cf4.total_effect);
    assert_eq!(cf1.structure_effect, cf4.structure_effect);
    assert_eq!(cf1.composition_effect, cf4.composition_effect);
    Ok(())
}

#[test]
fn invariance_counterfactual_group_swap_symmetry() -> QregResult<()> {
    let mut rng = Rng::seed_from_u64(1205);
    let gen_group =
        |rng: &mut Rng, n: usize, shift_x: f64, slope: f64| -> QregResult<(Vec<f64>, Matrix)> {
            let mut x_data = Vec::with_capacity(n * 2);
            let mut y = Vec::with_capacity(n);
            for _ in 0..n {
                let x1 = shift_x + rng.next_standard_normal();
                x_data.extend_from_slice(&[1.0, x1]);
                y.push(1.0 + slope * x1 + 0.35 * rng.next_standard_normal());
            }
            Ok((y, Matrix::new(n, 2, x_data)?))
        };

    let (y0, x0) = gen_group(&mut rng, 150, 0.0, 0.5)?;
    let (y1, x1) = gen_group(&mut rng, 180, 0.6, 0.9)?;

    let cfg0 = CounterfactualConfig {
        eval_taus: vec![0.10, 0.50, 0.90],
        reg_taus: canonical_tau_grid(),
        order: DecompositionOrder::ReferenceGroup0,
        bootstrap_reps: 0,
        ..CounterfactualConfig::default()
    };
    let cfg1 = CounterfactualConfig {
        order: DecompositionOrder::ReferenceGroup1,
        ..cfg0.clone()
    };

    let r_01 = decompose_counterfactual(&y0, &x0, None, None, &y1, &x1, None, None, &cfg0)?;
    let r_10 = decompose_counterfactual(&y1, &x1, None, None, &y0, &x0, None, None, &cfg1)?;

    for k in 0..3 {
        assert!((r_01.total_effect.point[k] + r_10.total_effect.point[k]).abs() < 1e-12);
        assert!((r_01.structure_effect.point[k] + r_10.structure_effect.point[k]).abs() < 1e-12);
        assert!(
            (r_01.composition_effect.point[k] + r_10.composition_effect.point[k]).abs() < 1e-12
        );
    }
    Ok(())
}

// ============================================================================
// Group E: Edge Cases, Robustness & Clean Error Rejection (ZERO panics!)
// ============================================================================

#[test]
fn robustness_nan_and_inf_rejection() -> QregResult<()> {
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            Matrix::new(2, 2, vec![1.0, bad, 1.0, 2.0]),
            Err(QregError::NonFiniteInput { .. })
        ));
        let mut m = Matrix::identity(2)?;
        assert!(matches!(
            m.set(0, 1, bad),
            Err(QregError::NonFiniteInput { .. })
        ));
        let x = Matrix::new(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0])?;
        assert!(matches!(
            fit_frisch_newton(
                &[1.0, bad, 3.0, 4.0],
                &x,
                0.5,
                None,
                None,
                &SolverConfig::default()
            ),
            Err(QregError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            fit_frisch_newton(
                &[1.0, 2.0, 3.0, 4.0],
                &x,
                0.5,
                Some(&[1.0, bad, 1.0, 1.0]),
                None,
                &SolverConfig::default()
            ),
            Err(QregError::InvalidWeight { .. })
        ));
        assert!(matches!(
            fit_frisch_newton(
                &[1.0, 2.0, 3.0, 4.0],
                &x,
                0.5,
                None,
                Some(&[0.0, bad]),
                &SolverConfig::default()
            ),
            Err(QregError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            check_loss_objective(&[1.0, 2.0, 3.0, 4.0], &x, &[1.0, 1.0], None, bad),
            Err(QregError::InvalidQuantile { .. })
        ));
        assert!(matches!(
            wald_test_linear(&[0.0, 0.0], &m, &Matrix::identity(2)?, &[0.0, bad], None),
            Err(QregError::NonFiniteInput { .. })
        ));
    }
    Ok(())
}

#[test]
fn robustness_collinear_and_rank_deficient_inputs() -> QregResult<()> {
    // Collinear design: col 2 = 2 * col 0 - 3 * col 1
    let n = 25;
    let mut x_data = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = (i as f64) * 0.25;
        let x2 = 2.0 - 3.0 * x1;
        x_data.extend_from_slice(&[1.0, x1, x2]);
        y.push(1.0 + x1);
    }
    let x_col = Matrix::new(n, 3, x_data)?;

    assert!(matches!(
        fit_frisch_newton(&y, &x_col, 0.5, None, None, &SolverConfig::default()),
        Err(QregError::RankDeficient {
            rank: 2,
            cols: 3,
            ..
        })
    ));
    assert!(matches!(
        QrFactor::decompose(&x_col)?.solve_least_squares(&y),
        Err(QregError::RankDeficient {
            rank: 2,
            cols: 3,
            ..
        })
    ));

    // All-zero column
    let x_zero = Matrix::new(4, 2, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])?;
    assert!(matches!(
        fit_quantile(
            &[1.0, 2.0, 3.0, 4.0],
            &x_zero,
            0.5,
            None,
            &SolverConfig::default()
        ),
        Err(QregError::RankDeficient {
            rank: 1,
            cols: 2,
            ..
        })
    ));

    // Singular Cholesky & LDLT inverse
    let sing = Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 4.0])?;
    assert!(matches!(
        CholeskyFactor::decompose(&sing, false),
        Err(QregError::SingularMatrix { .. })
    ));
    assert!(matches!(
        LdltFactor::decompose(&sing)?.inverse(),
        Err(QregError::SingularMatrix { .. })
    ));
    Ok(())
}

#[test]
fn robustness_tiny_n_and_dimension_mismatches() -> QregResult<()> {
    // Tiny valid boundary: n = p + 1 = 3, p = 2
    let x_tiny = Matrix::new(3, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0])?;
    let fit_tiny = fit_frisch_newton(
        &[1.0, 2.0, 4.0],
        &x_tiny,
        0.5,
        None,
        None,
        &SolverConfig::default(),
    )?;
    assert_eq!(fit_tiny.coefficients.len(), 2);
    assert!(fit_tiny.duality_gap < 1e-10);

    // n == p, n < p, p == 0
    let x_eq = Matrix::new(2, 2, vec![1.0, 0.0, 1.0, 1.0])?;
    assert!(matches!(
        fit_quantile(&[1.0, 2.0], &x_eq, 0.5, None, &SolverConfig::default()),
        Err(QregError::InsufficientObservations { n: 2, p: 2 })
    ));
    let x_p0 = Matrix::zeros(3, 0)?;
    assert!(matches!(
        fit_quantile(&[1.0, 2.0, 3.0], &x_p0, 0.5, None, &SolverConfig::default()),
        Err(QregError::InsufficientObservations { n: 3, p: 0 })
    ));

    // Dimension mismatches across solver, process, inference, counterfactual
    let x4 = Matrix::new(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0])?;
    assert!(matches!(
        fit_quantile(&[1.0, 2.0, 3.0], &x4, 0.5, None, &SolverConfig::default()),
        Err(QregError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        fit_quantile(
            &[1.0, 2.0, 3.0, 4.0],
            &x4,
            0.5,
            Some(&[1.0, 1.0]),
            &SolverConfig::default()
        ),
        Err(QregError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        fit_quantile_process(&[1.0, 2.0, 3.0], &x4, None, &ProcessConfig::default()),
        Err(QregError::DimensionMismatch { .. })
    ));

    let x_other = Matrix::new(4, 3, vec![1.0; 12])?;
    assert!(matches!(
        decompose_counterfactual(
            &[1.0, 2.0, 3.0, 4.0],
            &x4,
            None,
            None,
            &[1.0, 2.0, 3.0, 4.0],
            &x_other,
            None,
            None,
            &CounterfactualConfig {
                bootstrap_reps: 0,
                ..CounterfactualConfig::default()
            }
        ),
        Err(QregError::DimensionMismatch { .. })
    ));
    Ok(())
}

#[test]
fn robustness_extreme_and_invalid_quantiles_and_grids() -> QregResult<()> {
    let x = Matrix::new(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0])?;
    let y = [1.0, 2.0, 3.0, 4.0];
    for &bad_tau in &[0.0, 1.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            fit_quantile(&y, &x, bad_tau, None, &SolverConfig::default()),
            Err(QregError::InvalidQuantile { .. })
        ));
    }

    assert!(matches!(
        validate_tau_grid(&[]),
        Err(QregError::InvalidQuantileGrid { .. })
    ));
    assert!(matches!(
        validate_tau_grid(&[0.5, 0.5]),
        Err(QregError::InvalidQuantileGrid { .. })
    ));
    assert!(matches!(
        validate_tau_grid(&[0.7, 0.3]),
        Err(QregError::InvalidQuantileGrid { .. })
    ));

    // Extreme valid tail quantiles on realistic N
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 1_000,
        n_clusters: 20,
        seed: 771,
        cluster_sd: 0.05,
        noise_sd: 0.25,
    })?;
    for &tau in &[0.002, 0.998] {
        let fit = fit_quantile(&ds.y, &ds.x, tau, None, &SolverConfig::default())?;
        assert!(fit.duality_gap < 1e-8);
        assert!(fit.coefficients.iter().all(|c| c.is_finite()));
    }
    Ok(())
}

#[test]
fn robustness_invalid_weights_clusters_and_hyperparameters() -> QregResult<()> {
    let x = Matrix::new(
        6,
        2,
        vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0, 1.0, 6.0],
    )?;
    let y = [1.0, 2.1, 2.9, 4.2, 4.8, 6.1];

    for &bad_w in &[0.0, -1.0, f64::NAN] {
        assert!(matches!(
            fit_quantile(
                &y,
                &x,
                0.5,
                Some(&[1.0, bad_w, 1.0, 1.0, 1.0, 1.0]),
                &SolverConfig::default()
            ),
            Err(QregError::InvalidWeight { .. })
        ));
    }

    let fit = fit_quantile(&y, &x, 0.5, None, &SolverConfig::default())?;
    let single_cl = vec![1_usize; 6];
    assert!(matches!(
        powell_covariance(
            &fit,
            &x,
            None,
            &PowellConfig {
                cluster_ids: Some(single_cl.clone()),
                ..PowellConfig::default()
            }
        ),
        Err(QregError::InsufficientClusters {
            clusters: 1,
            min_required: 2
        })
    ));
    assert!(matches!(
        bootstrap_quantile(
            &fit,
            &y,
            &x,
            None,
            Some(&single_cl),
            &BootstrapConfig {
                method: BootstrapMethod::PairedCluster,
                n_reps: 10,
                ..BootstrapConfig::default()
            }
        ),
        Err(QregError::InsufficientClusters { .. })
    ));
    assert!(matches!(
        bootstrap_quantile(
            &fit,
            &y,
            &x,
            None,
            None,
            &BootstrapConfig {
                method: BootstrapMethod::WildClusterHagemann {
                    weights: WildWeightType::Rademacher
                },
                n_reps: 10,
                ..BootstrapConfig::default()
            }
        ),
        Err(QregError::InvalidParameter {
            name: "clusters",
            ..
        })
    ));

    // Invalid configuration parameters
    assert!(matches!(
        SolverConfig {
            tol: 0.0,
            ..SolverConfig::default()
        }
        .validate(),
        Err(QregError::InvalidParameter { name: "tol", .. })
    ));
    assert!(matches!(
        SolverConfig {
            max_iter: 0,
            ..SolverConfig::default()
        }
        .validate(),
        Err(QregError::InvalidParameter {
            name: "max_iter",
            ..
        })
    ));
    assert!(matches!(
        SolverConfig {
            damp_factor: 1.0,
            ..SolverConfig::default()
        }
        .validate(),
        Err(QregError::InvalidParameter {
            name: "damp_factor",
            ..
        })
    ));
    assert!(matches!(
        PowellConfig {
            bandwidth_rule: BandwidthRule::Manual(-0.1),
            ..PowellConfig::default()
        }
        .validate(),
        Err(QregError::InvalidParameter {
            name: "bandwidth",
            ..
        })
    ));
    assert!(matches!(
        BootstrapConfig {
            n_reps: 1,
            ..BootstrapConfig::default()
        }
        .validate(),
        Err(QregError::InvalidParameter { name: "n_reps", .. })
    ));
    assert!(matches!(
        CounterfactualConfig {
            eval_taus: vec![0.05, 0.50],
            reg_taus: vec![0.10, 0.50, 0.90],
            quadrature: QuadratureRule::Trimmed { epsilon: 0.10 },
            ..CounterfactualConfig::default()
        }
        .validate(),
        Err(QregError::InvalidParameter {
            name: "eval_taus",
            ..
        })
    ));
    assert!(matches!(
        CounterfactualConfig {
            eval_taus: vec![0.25, 0.50],
            reg_taus: vec![0.05, 0.50, 0.95],
            quadrature: QuadratureRule::Trimmed { epsilon: 0.10 },
            ..CounterfactualConfig::default()
        }
        .validate(),
        Err(QregError::InvalidParameter {
            name: "reg_taus",
            ..
        })
    ));
    assert!(matches!(
        permutation_test_quantile(
            &fit,
            &y,
            &x,
            None,
            None,
            &PermutationConfig {
                n_perms: 10,
                tested_columns: Some(vec![99]),
                ..PermutationConfig::default()
            }
        ),
        Err(QregError::DimensionMismatch { .. })
    ));
    Ok(())
}

#[test]
fn robustness_degenerate_constant_response_and_rearrangement() -> QregResult<()> {
    let x = Matrix::new(
        6,
        2,
        vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0, 1.0, 6.0],
    )?;
    let y = vec![5.0; 6];
    let fit = fit_frisch_newton(&y, &x, 0.5, None, None, &SolverConfig::default())?;
    assert!((fit.coefficients[0] - 5.0).abs() < 1e-10);
    assert!(fit.coefficients[1].abs() < 1e-10);
    assert!(fit.check_loss < 1e-10);
    assert_eq!(fit.pseudo_r1, 0.0);

    // Zero residual dispersion must return clean error instead of dividing by zero
    assert!(matches!(
        powell_bandwidth(
            &fit.residuals,
            0.5,
            KernelType::Gaussian,
            BandwidthRule::HallSheather,
            0.05
        ),
        Err(QregError::SingularMatrix { .. })
    ));
    assert!(matches!(
        iid_covariance(&fit, &x, None, &IidConfig::default()),
        Err(QregError::SingularMatrix { .. })
    ));

    // Rearrangement on empty matrix must fail cleanly
    let empty = Matrix::zeros(0, 3)?;
    assert!(matches!(
        rearrange_conditional_quantiles(&empty),
        Err(QregError::InsufficientObservations { .. })
    ));
    Ok(())
}

#[test]
fn robustness_malformed_csv_and_json_inputs() -> QregResult<()> {
    // Empty CSV
    assert!(matches!(
        load_csv_from_reader(Cursor::new(b"")),
        Err(QregError::CsvParseError { .. })
    ));
    // Unterminated quote
    assert!(matches!(
        load_csv_from_reader(Cursor::new(b"a,b\n1,\"unclosed\n")),
        Err(QregError::CsvParseError { .. })
    ));
    // Width mismatch
    assert!(matches!(
        load_csv_from_reader(Cursor::new(b"a,b\n1.0\n")),
        Err(QregError::CsvParseError { .. })
    ));
    // Non-finite numeric cell
    assert!(matches!(
        load_csv_from_reader(Cursor::new(b"a,b\n1.0,NaN\n")),
        Err(QregError::CsvParseError { .. })
    ));
    // More than 2 group levels in typed CSV
    let bad_grp = "y,x,grp\n1.0,2.0,a\n2.0,3.0,b\n3.0,4.0,c\n";
    let typed = load_csv_typed_from_reader(Cursor::new(bad_grp.as_bytes()))?;
    assert!(matches!(
        Dataset::from_typed_csv_table(&typed, "y", &["x".to_string()], None, None, Some("grp")),
        Err(QregError::CsvParseError { .. })
    ));

    // Malformed JSON inputs
    for bad_json in [
        "",
        "{",
        "[1, 2",
        "{\"a\":}",
        "{\"a\":1} trailing",
        "\"unclosed",
    ] {
        assert!(JsonValue::parse(bad_json).is_err());
    }
    Ok(())
}

#[test]
fn empirical_real_cdc_places_acs_if_available() -> QregResult<()> {
    let real_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/data/real_cdc_places_acs.csv");
    if !real_path.exists() {
        return Ok(());
    }
    let table = load_csv(&real_path)?;
    let x_cols = vec![
        "intercept".to_string(),
        "nohsdp".to_string(),
        "unemp".to_string(),
        "hcost".to_string(),
        "crowd".to_string(),
        "sngpnt".to_string(),
        "age65".to_string(),
        "broad".to_string(),
        "log_pop".to_string(),
        "high_minority".to_string(),
    ];
    let ds = Dataset::from_csv_table(
        &table,
        "pov150",
        &x_cols,
        None,
        Some("cluster"),
        Some("group"),
    )?;
    let proc_fit = fit_quantile_process(
        &ds.y,
        &ds.x,
        None,
        &ProcessConfig {
            taus: vec![0.10, 0.50, 0.90],
            solver: SolverConfig::default(),
            n_threads: Some(2),
            compute_crossing_diagnostics: true,
        },
    )?;
    for fit in &proc_fit.fits {
        assert!(fit.duality_gap < 1e-9);
        assert!(fit.primal_residual < 1e-9);
        assert!(fit.dual_residual < 1e-9);
        let inf = powell_covariance(
            fit,
            &ds.x,
            None,
            &PowellConfig {
                cluster_ids: ds.clusters.clone(),
                ..PowellConfig::default()
            },
        )?;
        assert!(inf.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));
    }
    Ok(())
}

#[test]
fn stage7_audit_numerical_hardening_edge_cases() -> QregResult<()> {
    // 1. Large-df, extreme-lower-tail chi2_inv_cdf must not overflow ln_gamma(a).exp()
    let x_tail = chi2_inv_cdf(1e-15, 500.0)?;
    assert!(x_tail.is_finite() && x_tail > 0.0);
    let p_back = chi2_cdf(x_tail, 500.0)?;
    assert!(
        (p_back - 1e-15).abs() <= 1e-16,
        "chi2_inv_cdf(1e-15, 500) round-trip error: x={x_tail}, p={p_back:.3e}"
    );

    // 2. Column-pivoted QR on extreme-scale matrices (1e-180 and 1e+180) must pivot without
    //    overflow/underflow and recover full numerical rank
    for &scale in &[1e-180_f64, 1e180_f64] {
        let m = Matrix::new(
            4,
            2,
            vec![
                scale,
                10.0 * scale,
                2.0 * scale,
                -5.0 * scale,
                -scale,
                3.0 * scale,
                0.5 * scale,
                7.0 * scale,
            ],
        )?;
        let qr = QrFactor::decompose(&m)?;
        assert_eq!(qr.rank, 2, "QR lost rank at scale={scale:.1e}");
        // Column 1 has strictly larger norm than column 0, so pivoting must place col 1 first
        assert_eq!(
            qr.col_perm[0], 1,
            "QR failed to pivot larger-norm column first at scale={scale:.1e}"
        );
    }

    // 3. Exact KKT cluster score centering: sum_g S_g(tau) = 0 to machine precision
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 300,
        n_clusters: 15,
        seed: 707,
        cluster_sd: 0.10,
        noise_sd: 0.25,
    })?;
    let fit = fit_frisch_newton(&ds.y, &ds.x, 0.75, None, None, &SolverConfig::default())?;
    for j in 0..ds.n_params() {
        let mut score_sum = 0.0_f64;
        for i in 0..ds.n_obs() {
            let a_i = fit.dual_solution[i].clamp(0.0, 1.0) - (1.0 - fit.tau);
            score_sum += a_i * ds.x.get(i, j).unwrap_or(0.0);
        }
        assert!(
            score_sum.abs() < 1e-10,
            "dual cluster score sum non-zero at col {j}: {score_sum:.3e}"
        );
    }
    Ok(())
}
