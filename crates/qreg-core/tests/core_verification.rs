use std::io::Cursor;

use qreg_core::counterfactual::{
    counterfactual_cdf, counterfactual_quantiles, decompose_counterfactual, CounterfactualConfig,
    DecompositionOrder, QuadratureRule,
};
use qreg_core::dgp::{generate_mincer_panel, MincerDgpConfig};
use qreg_core::error::{QregError, QregResult};
use qreg_core::inference::{
    bootstrap_quantile, bootstrap_quantile_process, iid_covariance, permutation_test_quantile,
    powell_covariance, wald_slope_equality_test, wald_test_linear, BandwidthRule, BootstrapConfig,
    BootstrapMethod, IidConfig, KernelType, PermutationConfig, PowellConfig, WildWeightType,
};
use qreg_core::io::{load_csv, load_csv_typed_from_reader, write_csv, CsvCell, Dataset, JsonValue};
use qreg_core::linalg::{
    bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, erfc, f_cdf, f_inv_cdf, ln_gamma, mat_vec,
    normal_cdf, normal_inv_cdf, regularized_incomplete_beta, regularized_incomplete_beta_inv,
    sample_quantile, student_t_inv_cdf, student_t_two_sided_pvalue, weighted_quantile,
    CholeskyFactor, CsrMatrix, LdltFactor, LuFactor, Matrix, QrFactor, SymmetricEigen,
};
use qreg_core::process::{
    canonical_tau_grid, fit_quantile_process, interquantile_difference,
    rearrange_conditional_quantiles, ProcessConfig,
};
use qreg_core::rng::Rng;
use qreg_core::solver::{
    check_loss_objective, fit_frisch_newton, fit_frisch_newton_preprocessed, fit_quantile,
    fit_quantile_perturbed, SolverConfig,
};

#[test]
fn linalg_factorizations_and_special_functions_precision() -> QregResult<()> {
    // 1. Cholesky exact solve & inverse on SPD Hilbert-like shifted matrix
    let p = 5;
    let mut spd_data = vec![0.0_f64; p * p];
    for i in 0..p {
        for j in 0..p {
            spd_data[i * p + j] = 1.0 / ((i + j + 1) as f64) + if i == j { 1.0 } else { 0.0 };
        }
    }
    let spd = Matrix::new(p, p, spd_data)?;
    let chol = CholeskyFactor::decompose(&spd, false)?;
    assert_eq!(chol.diagonal_shift, 0.0);
    let inv = chol.inverse()?;
    let prod = spd.mat_mul(&inv)?;
    for i in 0..p {
        for j in 0..p {
            let expected = if i == j { 1.0 } else { 0.0 };
            let got = prod.get(i, j).unwrap_or(f64::NAN);
            assert!(
                (got - expected).abs() < 1e-13,
                "Cholesky inverse error at ({i},{j}): {got}"
            );
        }
    }

    // 2. Pivoted LDLT on symmetric indefinite matrix
    let indef = Matrix::new(3, 3, vec![0.0, 2.0, 1.0, 2.0, 3.0, -1.0, 1.0, -1.0, 4.0])?;
    let rhs = vec![5.0, -2.0, 7.0];
    let ldlt = LdltFactor::decompose(&indef)?;
    let x_ldlt = ldlt.solve(&rhs)?;
    let ax = mat_vec(&indef, &x_ldlt)?;
    for i in 0..3 {
        assert!((ax[i] - rhs[i]).abs() < 1e-12);
    }

    // 3. Partial-pivoting LU on non-symmetric matrix
    let asym = Matrix::new(3, 3, vec![2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0])?;
    let b_lu = vec![8.0, -11.0, -3.0];
    let lu = LuFactor::decompose(&asym)?;
    let x_lu = lu.solve(&b_lu)?;
    assert!((x_lu[0] - 2.0).abs() < 1e-13);
    assert!((x_lu[1] - 3.0).abs() < 1e-13);
    assert!((x_lu[2] - (-1.0)).abs() < 1e-13);
    assert!((lu.determinant() - (-1.0)).abs() < 1e-12);

    // 4. Column-pivoted QR rank detection
    let collinear = Matrix::new(
        5,
        3,
        vec![
            1.0, 1.0, 2.0, // col2 = 2 * col1
            1.0, 2.0, 4.0, 1.0, 3.0, 6.0, 1.0, 4.0, 8.0, 1.0, 5.0, 10.0,
        ],
    )?;
    let qr_col = QrFactor::decompose(&collinear)?;
    assert_eq!(qr_col.rank, 2);
    assert!(matches!(
        qr_col.solve_least_squares(&[1.0, 2.0, 3.0, 4.0, 5.0]),
        Err(QregError::RankDeficient {
            rank: 2,
            cols: 3,
            ..
        })
    ));

    // 5. Symmetric Jacobi eigensolver reconstruction
    let eig = SymmetricEigen::decompose(&spd)?;
    let v = &eig.eigenvectors;
    let vt = v.transpose()?;
    let ortho = vt.mat_mul(v)?;
    for i in 0..p {
        for j in 0..p {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((ortho.get(i, j).unwrap_or(f64::NAN) - expected).abs() < 1e-12);
        }
    }
    let mut diag_l = Matrix::zeros(p, p)?;
    for i in 0..p {
        diag_l.set(i, i, eig.eigenvalues[i])?;
    }
    let recon = v.mat_mul(&diag_l)?.mat_mul(&vt)?;
    for i in 0..p {
        for j in 0..p {
            let diff = (recon.get(i, j).unwrap_or(0.0) - spd.get(i, j).unwrap_or(0.0)).abs();
            assert!(diff < 1e-12, "Eigen reconstruction diff={diff}");
        }
    }

    // 6. Normal CDF / inverse CDF round-trip to 1e-14
    for &prob in &[
        1e-9,
        1e-5,
        0.01,
        0.05,
        0.25,
        0.5,
        0.75,
        0.95,
        0.99,
        1.0 - 1e-5,
        1.0 - 1e-9,
    ] {
        let z = normal_inv_cdf(prob)?;
        let back = normal_cdf(z);
        assert!(
            (back - prob).abs() < 1e-14,
            "normal round-trip failed at p={prob}: z={z}, back={back}"
        );
    }
    assert!((normal_inv_cdf(0.975)? - 1.959_963_984_540_054).abs() < 1e-13);
    assert!((erfc(0.0) - 1.0).abs() < 1e-15);

    // 7. Gamma, Beta, Student-t, Chi2, F precision
    assert!((ln_gamma(5.0)? - 24.0_f64.ln()).abs() < 1e-13);
    assert!((ln_gamma(0.5)? - std::f64::consts::PI.sqrt().ln()).abs() < 1e-13);
    assert!((regularized_incomplete_beta(0.5, 2.0, 2.0)? - 0.5).abs() < 1e-14);
    assert!((student_t_inv_cdf(0.75, 1.0)? - 1.0).abs() < 1e-13);
    let t10 = student_t_inv_cdf(0.975, 10.0)?;
    assert!(
        (t10 - 2.228_138_851_986_275_7).abs() < 1e-13,
        "student_t_inv_cdf(0.975, 10.0) = {t10:.16}"
    );
    let t49 = student_t_inv_cdf(0.975, 49.0)?;
    assert!((student_t_two_sided_pvalue(t49, 49.0)? - 0.05).abs() < 1e-14);
    let p_t = student_t_two_sided_pvalue(t10, 10.0)?;
    assert!((p_t - 0.05).abs() < 1e-14);
    assert!((chi2_cdf(3.841_458_820_694_124, 1.0)? - 0.95).abs() < 1e-12);
    assert!((chi2_inv_cdf(0.95, 1.0)? - 3.841_458_820_694_124).abs() < 1e-11);
    assert!((chi2_cdf(chi2_inv_cdf(0.99, 7.0)?, 7.0)? - 0.99).abs() < 1e-12);
    assert!((f_cdf(1.0, 10.0, 10.0)? - 0.5).abs() < 1e-12);
    let f95 = f_inv_cdf(0.95, 5.0, 20.0)?;
    assert!((f_cdf(f95, 5.0, 20.0)? - 0.95).abs() < 1e-12);
    let b_inv = regularized_incomplete_beta_inv(0.3, 2.5, 4.0)?;
    assert!((regularized_incomplete_beta(b_inv, 2.5, 4.0)? - 0.3).abs() < 1e-12);

    // Bivariate normal CDF exact identities: P(Z1<=0, Z2<=0; rho) = 1/4 + arcsin(rho)/(2 pi)
    for &rho in &[-0.9, -0.5, 0.0, 0.5, 0.9] {
        let got = bivariate_normal_cdf(0.0, 0.0, rho)?;
        let exact = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        assert!(
            (got - exact).abs() < 1e-13,
            "bivariate_normal_cdf(0, 0, {rho}) error: got={got}, exact={exact}"
        );
    }

    // Sparse CSR matrix-vector and transpose-matrix-vector parity with dense Matrix
    let csr = CsrMatrix::from_dense(&asym, 0.0)?;
    let y_csr = csr.mat_vec(&x_lu)?;
    for i in 0..3 {
        assert!((y_csr[i] - b_lu[i]).abs() < 1e-13);
    }
    let asym_t = asym.transpose()?;
    let at_b_dense = mat_vec(&asym_t, &b_lu)?;
    let at_b_csr = csr.transpose_mat_vec(&b_lu)?;
    for i in 0..3 {
        assert!((at_b_csr[i] - at_b_dense[i]).abs() < 1e-13);
    }

    // 8. Sample & weighted quantiles
    let vals = [10.0, 20.0, 30.0, 40.0];
    assert_eq!(sample_quantile(&vals, 0.25)?, 10.0);
    assert_eq!(sample_quantile(&vals, 0.50)?, 20.0);
    assert_eq!(sample_quantile(&vals, 0.75)?, 30.0);
    assert_eq!(weighted_quantile(&vals, &[1.0, 3.0, 1.0, 1.0], 0.5)?, 20.0);
    Ok(())
}

#[test]
fn rng_samplers_moments_and_determinism() -> QregResult<()> {
    let mut r1 = Rng::seed_from_u64(12345);
    let mut r2 = Rng::seed_from_u64(12345);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    // Verify Feng-He-Hu empirical negative probability == tau
    let n = 40_000;
    let tau = 0.25;
    let mut neg = 0_usize;
    let mut sum_gamma = 0.0;
    let mut sum_beta = 0.0;
    let mut sum_mammen = 0.0;
    let mut sum_mammen_sq = 0.0;
    let mut sum_mammen_cb = 0.0;

    for _ in 0..n {
        if r1.next_feng_he_hu(tau)? < 0.0 {
            neg += 1;
        }
        sum_gamma += r1.next_gamma(2.5, 2.0)?; // E = 5.0
        sum_beta += r1.next_beta(2.0, 5.0)?; // E = 2/7
        let m = r1.next_mammen();
        sum_mammen += m;
        sum_mammen_sq += m * m;
        sum_mammen_cb += m * m * m;
    }
    let nf = n as f64;
    assert!(((neg as f64) / nf - tau).abs() < 0.01);
    assert!((sum_gamma / nf - 5.0).abs() < 0.08);
    assert!((sum_beta / nf - 2.0 / 7.0).abs() < 0.01);
    assert!((sum_mammen / nf).abs() < 0.02);
    assert!((sum_mammen_sq / nf - 1.0).abs() < 0.03);
    assert!((sum_mammen_cb / nf - 1.0).abs() < 0.06);

    let dir = r1.next_dirichlet(&[1.0, 2.0, 3.0])?;
    assert!(((dir[0] + dir[1] + dir[2]) - 1.0).abs() < 1e-14);
    Ok(())
}

#[test]
fn frisch_newton_exact_kkt_and_weighted_equivalence() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig::parity_preset())?;
    let cfg = SolverConfig {
        use_preprocessing: false,
        ..SolverConfig::default()
    };

    // Check KKT optimality and local convexity at tau = 0.10, 0.50, 0.90
    for &tau in &[0.10, 0.50, 0.90] {
        let fit = fit_frisch_newton(&ds.y, &ds.x, tau, None, None, &cfg)?;
        assert!(
            fit.duality_gap < 1e-10,
            "gap={} at tau={tau}",
            fit.duality_gap
        );
        assert!(fit.primal_residual < 1e-10);
        assert!(fit.dual_residual < 1e-10);
        assert!(fit.pseudo_r1 > 0.0 && fit.pseudo_r1 < 1.0);
        for &di in &fit.dual_solution {
            assert!((-1e-12..=1.0 + 1e-12).contains(&di));
        }

        // Coordinate perturbation check: check_loss at beta_hat must be <= perturbed check_loss
        for j in 0..ds.n_params() {
            for &delta in &[-1e-4, 1e-4] {
                let mut b_pert = fit.coefficients.clone();
                b_pert[j] += delta;
                let loss_pert = check_loss_objective(&ds.y, &ds.x, &b_pert, None, tau)?;
                assert!(
                    loss_pert + 1e-9 >= fit.check_loss,
                    "beta_hat not optimal at tau={tau}, j={j}: {} < {}",
                    loss_pert,
                    fit.check_loss
                );
            }
        }
    }

    // Weighted equivalence: repeating rows vs integer observation weights
    let small_n = 120;
    let p = 3;
    let mut y_small = Vec::with_capacity(small_n);
    let mut x_small_data = Vec::with_capacity(small_n * p);
    let mut w_small = Vec::with_capacity(small_n);
    let mut y_rep = Vec::new();
    let mut x_rep_data = Vec::new();
    for i in 0..small_n {
        let mult = (i % 3) + 1;
        y_small.push(ds.y[i]);
        let row = [
            1.0,
            ds.x.get(i, 1).unwrap_or(0.0),
            ds.x.get(i, 2).unwrap_or(0.0),
        ];
        x_small_data.extend_from_slice(&row);
        w_small.push(mult as f64);
        for _ in 0..mult {
            y_rep.push(ds.y[i]);
            x_rep_data.extend_from_slice(&row);
        }
    }
    let x_small = Matrix::new(small_n, p, x_small_data)?;
    let x_rep = Matrix::new(y_rep.len(), p, x_rep_data)?;
    let fit_w = fit_frisch_newton(&y_small, &x_small, 0.35, Some(&w_small), None, &cfg)?;
    let fit_r = fit_frisch_newton(&y_rep, &x_rep, 0.35, None, None, &cfg)?;
    for j in 0..p {
        assert!(
            (fit_w.coefficients[j] - fit_r.coefficients[j]).abs() < 1e-8,
            "weighted vs replicated mismatch at j={j}"
        );
    }
    assert!((fit_w.check_loss - fit_r.check_loss).abs() < 1e-8);

    // Perturbed LP infeasibility detection for huge out-of-polytope perturbation
    let huge_gamma = vec![1e7; ds.n_params()];
    let res = fit_quantile_perturbed(&ds.y, &ds.x, 0.5, None, &huge_gamma, &cfg);
    assert!(matches!(res, Err(QregError::InfeasibleProblem { .. })));
    Ok(())
}

#[test]
fn portnoy_koenker_preprocessing_matches_direct_exact() -> QregResult<()> {
    // Use n = 6_001 so tau * n is non-integer for tau in {0.10, 0.50, 0.90}, ensuring
    // a strictly unique LP vertex where direct and preprocessed solutions agree to < 1e-8.
    let cfg_dgp = MincerDgpConfig {
        n_obs: 6_001,
        n_clusters: 50,
        seed: 20_260_501,
        cluster_sd: 0.08,
        noise_sd: 0.28,
    };
    let ds = generate_mincer_panel(&cfg_dgp)?;

    let direct_cfg = SolverConfig {
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let preproc_cfg = SolverConfig {
        use_preprocessing: true,
        preprocessing_min_n: 4_000,
        ..SolverConfig::default()
    };

    for &tau in &[0.10, 0.50, 0.90] {
        let fit_direct = fit_frisch_newton(&ds.y, &ds.x, tau, None, None, &direct_cfg)?;
        let fit_preproc = fit_frisch_newton_preprocessed(&ds.y, &ds.x, tau, None, &preproc_cfg)?;
        assert!(fit_preproc.used_preprocessing);
        let loss_diff = (fit_direct.check_loss - fit_preproc.check_loss).abs();
        for j in 0..ds.n_params() {
            let diff = (fit_direct.coefficients[j] - fit_preproc.coefficients[j]).abs();
            assert!(
                diff < 1e-7,
                "preprocessed vs direct coef mismatch at tau={tau}, j={j}: {diff:.3e}"
            );
        }
        assert!(
            loss_diff < 1e-8,
            "preprocessed vs direct check_loss mismatch at tau={tau}: {loss_diff:.3e}"
        );
    }

    // Tight tolerance convergence check (tol = 1e-13)
    let tight_cfg = SolverConfig {
        tol: 1e-13,
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let fit_tight = fit_frisch_newton(&ds.y, &ds.x, 0.50, None, None, &tight_cfg)?;
    assert!(fit_tight.duality_gap < 1e-13);
    assert!(fit_tight.primal_residual < 1e-13);
    assert!(fit_tight.dual_residual < 1e-13);

    // Even when tau * n is an exact integer (flat optimal face, n = 6_000, tau = 0.90),
    // both direct and preprocessed solvers achieve the identical exact global check-loss minimum.
    let ds_even = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 6_000,
        ..cfg_dgp
    })?;
    let fit_d_even = fit_frisch_newton(&ds_even.y, &ds_even.x, 0.90, None, None, &direct_cfg)?;
    let fit_p_even =
        fit_frisch_newton_preprocessed(&ds_even.y, &ds_even.x, 0.90, None, &preproc_cfg)?;
    assert!(fit_p_even.used_preprocessing);
    assert!((fit_d_even.check_loss - fit_p_even.check_loss).abs() < 1e-8);
    Ok(())
}

#[test]
fn quantile_process_parallel_rearrangement_and_interquantile() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig::parity_preset())?;
    let cfg_seq = ProcessConfig {
        taus: canonical_tau_grid(),
        solver: SolverConfig::default(),
        n_threads: Some(1),
        compute_crossing_diagnostics: true,
    };
    let cfg_par = ProcessConfig {
        n_threads: Some(4),
        ..cfg_seq.clone()
    };

    let proc_seq = fit_quantile_process(&ds.y, &ds.x, None, &cfg_seq)?;
    let proc_par = fit_quantile_process(&ds.y, &ds.x, None, &cfg_par)?;
    assert_eq!(proc_seq.fits.len(), 19);
    assert_eq!(proc_seq.coefficients, proc_par.coefficients);

    // Verify Mincer location-scale economic signs across quantiles:
    // col 1 = education (positive scale -> slope rises from tau=0.10 to tau=0.90)
    // col 5 = union (negative scale -> slope falls from tau=0.10 to tau=0.90)
    let fit_10 = &proc_par.fits[1]; // tau = 0.10
    let fit_90 = &proc_par.fits[17]; // tau = 0.90
    assert!(
        fit_90.coefficients[1] > fit_10.coefficients[1],
        "expected education slope to widen from 0.10 to 0.90"
    );
    assert!(
        fit_90.coefficients[5] < fit_10.coefficients[5],
        "expected union wage compression from 0.10 to 0.90"
    );

    // Interquantile difference (both unclustered and clustered)
    let iq_hc = interquantile_difference(fit_10, fit_90, &ds.x, None, &PowellConfig::default())?;
    assert!(iq_hc.diff[1] > 0.0 && iq_hc.std_errors[1] > 0.0);
    assert!(iq_hc.diff[5] < 0.0 && iq_hc.std_errors[5] > 0.0);

    let powell_cl = PowellConfig {
        cluster_ids: ds.clusters.clone(),
        ..PowellConfig::default()
    };
    let iq_cl = interquantile_difference(fit_10, fit_90, &ds.x, None, &powell_cl)?;
    assert!(iq_cl.std_errors[1] > 0.0);

    // Monotone rearrangement eliminates all crossings
    let grid = Matrix::new(2, 4, vec![1.0, 3.0, 2.0, 4.0, 5.0, 4.0, 6.0, 3.0])?;
    let rearr = rearrange_conditional_quantiles(&grid)?;
    assert_eq!(rearr.row(0), Some(&[1.0, 2.0, 3.0, 4.0][..]));
    assert_eq!(rearr.row(1), Some(&[3.0, 4.0, 5.0, 6.0][..]));
    Ok(())
}

#[test]
fn powell_and_bootstrap_inference_all_methods() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig::parity_preset())?;
    let fit = fit_quantile(&ds.y, &ds.x, 0.50, None, &SolverConfig::default())?;

    // All Powell kernels and bandwidth rules
    for &kernel in &[
        KernelType::Uniform,
        KernelType::Epanechnikov,
        KernelType::Gaussian,
        KernelType::Triangular,
    ] {
        for &rule in &[
            BandwidthRule::HallSheather,
            BandwidthRule::Bofinger,
            BandwidthRule::Silverman,
            BandwidthRule::Manual(0.15),
        ] {
            let pcfg = PowellConfig {
                kernel,
                bandwidth_rule: rule,
                alpha: 0.05,
                small_sample_dof: true,
                cluster_ids: None,
            };
            let inf = powell_covariance(&fit, &ds.x, None, &pcfg)?;
            assert!(inf.bandwidth.unwrap_or(0.0) > 0.0);
            for j in 0..ds.n_params() {
                assert!(inf.std_errors[j] > 0.0 && inf.std_errors[j].is_finite());
                assert!(inf.ci_lower[j] < inf.coefficients[j]);
                assert!(inf.ci_upper[j] > inf.coefficients[j]);
            }
        }
    }

    // Clustered Powell SE vs Unclustered Powell SE on strongly clustered data
    let strong_cl_ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 1_500,
        n_clusters: 50,
        seed: 777,
        cluster_sd: 0.25,
        noise_sd: 0.20,
    })?;
    let fit_cl = fit_quantile(
        &strong_cl_ds.y,
        &strong_cl_ds.x,
        0.50,
        None,
        &SolverConfig::default(),
    )?;
    let inf_hc = powell_covariance(&fit_cl, &strong_cl_ds.x, None, &PowellConfig::default())?;
    let inf_cl = powell_covariance(
        &fit_cl,
        &strong_cl_ds.x,
        None,
        &PowellConfig {
            cluster_ids: strong_cl_ds.clusters.clone(),
            ..PowellConfig::default()
        },
    )?;
    // Clustered Powell SE vs Unclustered Powell SE on strongly clustered data:
    // At the sample covariate mean x_bar, common cluster shocks eta_g inflate SE(x_bar^T beta)
    // dramatically under cluster-robust inference relative to unclustered HC inference.
    let p_cl = strong_cl_ds.n_params();
    let n_cl = strong_cl_ds.n_obs();
    let mut x_bar = vec![0.0_f64; p_cl];
    for i in 0..n_cl {
        for (j, slot) in x_bar.iter_mut().enumerate() {
            *slot += strong_cl_ds.x.get(i, j).unwrap_or(0.0) / (n_cl as f64);
        }
    }
    let se_at_mean = |cov: &Matrix| -> f64 {
        let mut s = 0.0_f64;
        for i in 0..p_cl {
            for j in 0..p_cl {
                s += x_bar[i] * cov.get(i, j).unwrap_or(0.0) * x_bar[j];
            }
        }
        s.max(0.0).sqrt()
    };
    let se_mean_hc = se_at_mean(&inf_hc.cov_matrix);
    let se_mean_cl = se_at_mean(&inf_cl.cov_matrix);
    assert!(
        se_mean_cl > 2.5 * se_mean_hc,
        "expected clustered SE(x_bar^T beta) ({se_mean_cl}) > 2.5 * HC SE ({se_mean_hc})"
    );

    // Analytic i.i.d. sparsity covariance & joint Wald hypothesis tests
    let inf_iid = iid_covariance(&fit, &ds.x, None, &IidConfig::default())?;
    for &se in &inf_iid.std_errors {
        assert!(se > 0.0 && se.is_finite());
    }
    let mut r_mat_data = vec![0.0_f64; 2 * ds.n_params()];
    r_mat_data[1] = 1.0; // education = 0
    r_mat_data[ds.n_params() + 5] = 1.0; // union = 0
    let r_mat = Matrix::new(2, ds.n_params(), r_mat_data)?;
    let wald = wald_test_linear(
        &inf_iid.coefficients,
        &inf_iid.cov_matrix,
        &r_mat,
        &[0.0, 0.0],
        inf_iid.dof,
    )?;
    assert!(wald.chi2_stat > 50.0 && wald.chi2_pvalue < 1e-10);
    assert!(wald.f_pvalue.unwrap_or(1.0) < 1e-10);

    // Koenker-Bassett (1982) joint Wald slope equality test across tau=0.10 and tau=0.90
    let fit_10 = fit_quantile(&ds.y, &ds.x, 0.10, None, &SolverConfig::default())?;
    let fit_90 = fit_quantile(&ds.y, &ds.x, 0.90, None, &SolverConfig::default())?;
    let wald_eq = wald_slope_equality_test(
        &fit_10,
        &fit_90,
        &ds.x,
        None,
        &PowellConfig::default(),
        true,
    )?;
    assert_eq!(wald_eq.num_restrictions, ds.n_params() - 1);
    assert!(wald_eq.chi2_pvalue < 0.01);

    // Residualized covariate permutation test on education (strongly non-zero)
    let perm = permutation_test_quantile(
        &fit_cl,
        &strong_cl_ds.y,
        &strong_cl_ds.x,
        None,
        strong_cl_ds.clusters.as_deref(),
        &PermutationConfig {
            n_perms: 29,
            seed: 123,
            n_threads: Some(4),
            tested_columns: Some(vec![1]),
            solver: SolverConfig::default(),
        },
    )?;
    assert_eq!(perm.tested_columns, vec![1]);
    assert!(perm.p_values[0] < 0.05);

    // Bootstrap methods + thread-count determinism
    let methods = [
        BootstrapMethod::PairedXy,
        BootstrapMethod::PairedCluster,
        BootstrapMethod::WildFengHeHu,
        BootstrapMethod::WildClusterHagemann {
            weights: WildWeightType::Rademacher,
        },
        BootstrapMethod::WildClusterHagemann {
            weights: WildWeightType::Mammen,
        },
        BootstrapMethod::WildClusterHagemann {
            weights: WildWeightType::StandardNormal,
        },
    ];

    for method in methods {
        let bcfg_1 = BootstrapConfig {
            method,
            n_reps: 24,
            seed: 99,
            n_threads: Some(1),
            small_sample_dof: true,
            solver: SolverConfig::default(),
            alpha: 0.05,
            use_iqr_scale: false,
        };
        let bcfg_4 = BootstrapConfig {
            n_threads: Some(4),
            ..bcfg_1.clone()
        };
        let r1 = bootstrap_quantile(
            &fit_cl,
            &strong_cl_ds.y,
            &strong_cl_ds.x,
            None,
            strong_cl_ds.clusters.as_deref(),
            &bcfg_1,
        )?;
        let r4 = bootstrap_quantile(
            &fit_cl,
            &strong_cl_ds.y,
            &strong_cl_ds.x,
            None,
            strong_cl_ds.clusters.as_deref(),
            &bcfg_4,
        )?;
        assert_eq!(
            r1.std_errors, r4.std_errors,
            "non-deterministic threads for {method:?}"
        );
        for &se in &r1.std_errors {
            assert!(se > 0.0 && se.is_finite());
        }
    }

    // Quantile process bootstrap + simultaneous uniform confidence band
    let p_cfg = ProcessConfig {
        taus: vec![0.25, 0.50, 0.75],
        solver: SolverConfig::default(),
        n_threads: Some(2),
        compute_crossing_diagnostics: true,
    };
    let pfit = fit_quantile_process(&strong_cl_ds.y, &strong_cl_ds.x, None, &p_cfg)?;
    let proc_boot = bootstrap_quantile_process(
        &pfit,
        &strong_cl_ds.y,
        &strong_cl_ds.x,
        None,
        strong_cl_ds.clusters.as_deref(),
        &BootstrapConfig {
            method: BootstrapMethod::WildClusterHagemann {
                weights: WildWeightType::Rademacher,
            },
            n_reps: 24,
            seed: 314,
            n_threads: Some(4),
            ..BootstrapConfig::default()
        },
    )?;
    assert!(proc_boot.bootstrap_draws_used >= 20);
    let band = proc_boot
        .uniform_band
        .as_ref()
        .ok_or(QregError::InvalidParameter {
            name: "uniform_band",
            reason: "expected uniform band".to_string(),
        })?;
    assert!(band.critical_value > 1.5);
    assert_eq!(band.lower.nrows(), 3);
    assert_eq!(band.lower.ncols(), strong_cl_ds.n_params());
    Ok(())
}

#[test]
fn counterfactual_cfm2013_identities_and_tests() -> QregResult<()> {
    // 1. Pure location-shift test: identical X, y1 = y0 + 0.5 => structure = 0.5, composition = 0.0
    let mut rng = Rng::seed_from_u64(2026);
    let n = 400;
    let p = 3;
    let mut x_data = Vec::with_capacity(n * p);
    let mut y0 = Vec::with_capacity(n);
    let mut y1 = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        x_data.extend_from_slice(&[1.0, x1, x2]);
        let eps = 0.3 * rng.next_standard_normal();
        let base = 1.0 + 0.4 * x1 - 0.2 * x2 + eps;
        y0.push(base);
        y1.push(base + 0.5);
    }
    let x = Matrix::new(n, p, x_data)?;

    let cfg = CounterfactualConfig {
        eval_taus: vec![0.10, 0.25, 0.50, 0.75, 0.90],
        reg_taus: canonical_tau_grid(),
        order: DecompositionOrder::ReferenceGroup0,
        quadrature: QuadratureRule::Equal,
        solver: SolverConfig::default(),
        n_threads: Some(4),
        bootstrap_reps: 80,
        bootstrap_seed: 2026,
        alpha: 0.05,
        use_iqr_scale: true,
    };
    let res = decompose_counterfactual(&y0, &x, None, None, &y1, &x, None, None, &cfg)?;
    assert_eq!(res.bootstrap_reps_completed, 80);
    assert_eq!(res.tests.len(), 12);

    for k in 0..cfg.eval_taus.len() {
        let tot = res.total_effect.point[k];
        let st = res.structure_effect.point[k];
        let comp = res.composition_effect.point[k];
        assert!((tot - (st + comp)).abs() < 1e-13);
        assert!(
            (st - 0.5).abs() < 0.02,
            "expected structure ~= 0.5, got {st}"
        );
        assert!(
            comp.abs() < 1e-12,
            "expected exact 0 composition on identical X, got {comp}"
        );
        assert!(
            res.structure_effect.uniform_lower[k]
                <= res.structure_effect.pointwise_lower[k] + 1e-12
        );
        assert!(
            res.structure_effect.uniform_upper[k]
                >= res.structure_effect.pointwise_upper[k] - 1e-12
        );
    }

    // Zero effect test on structure must strongly reject (p < 0.05)
    let struct_zero = res
        .tests
        .iter()
        .find(|t| t.component == "structure" && t.hypothesis == "zero_effect")
        .ok_or(QregError::InvalidParameter {
            name: "tests",
            reason: "missing structure zero_effect test".to_string(),
        })?;
    assert!(struct_zero.ks_pvalue < 0.05 && struct_zero.cms_pvalue < 0.05);

    // Verify ReferenceGroup1, Trapezoidal, and Trimmed quadrature rules + CDF monotonicity
    for &(order, quad) in &[
        (
            DecompositionOrder::ReferenceGroup1,
            QuadratureRule::Trapezoidal,
        ),
        (
            DecompositionOrder::ReferenceGroup0,
            QuadratureRule::Trimmed { epsilon: 0.05 },
        ),
    ] {
        let c2 = CounterfactualConfig {
            order,
            quadrature: quad,
            bootstrap_reps: 0,
            ..cfg.clone()
        };
        let r2 = decompose_counterfactual(&y0, &x, None, None, &y1, &x, None, None, &c2)?;
        for k in 0..c2.eval_taus.len() {
            let diff = (r2.total_effect.point[k]
                - (r2.structure_effect.point[k] + r2.composition_effect.point[k]))
                .abs();
            assert!(diff < 1e-13);
        }
    }

    // Check counterfactual_cdf monotonicity & inversion consistency
    let pfit = fit_quantile_process(
        &y0,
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
        QuadratureRule::Equal,
    )?;
    let cdfs = counterfactual_cdf(
        &pfit.coefficients,
        &x,
        None,
        &canonical_tau_grid(),
        QuadratureRule::Equal,
        &qs,
    )?;
    assert!(qs[0] <= qs[1] && qs[1] <= qs[2]);
    for i in 0..eval.len() {
        assert!(cdfs[i] + 1e-12 >= eval[i]);
    }
    Ok(())
}

#[test]
fn csv_and_json_roundtrip_io() -> QregResult<()> {
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs: 60,
        n_clusters: 6,
        seed: 11,
        cluster_sd: 0.05,
        noise_sd: 0.2,
    })?;
    let table = ds.to_csv_table()?;
    let tmp_path = std::env::temp_dir().join("qreg_rs_stage2_roundtrip.csv");
    write_csv(&tmp_path, &table)?;
    let loaded = load_csv(&tmp_path)?;
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(loaded.headers, table.headers);
    assert_eq!(loaded.rows.len(), 60);

    let ds2 = Dataset::from_csv_table(
        &loaded,
        "log_wage",
        &ds.x_names,
        None,
        Some("cluster"),
        Some("group"),
    )?;
    assert_eq!(ds2.n_obs(), ds.n_obs());
    assert_eq!(ds2.clusters, ds.clusters);
    assert_eq!(ds2.group, ds.group);
    for i in 0..ds.n_obs() {
        assert!((ds2.y[i] - ds.y[i]).abs() < 1e-14);
    }

    // Mixed typed CSV parsing (BOM, CRLF, quoted commas, ints, floats, strings)
    let raw_csv = "\u{FEFF}id,state,wage,note\r\n1,TN,24.5,\"East, TN\"\r\n2,CA,31.25,\"Bay \"\"Area\"\"\"\r\n";
    let typed = load_csv_typed_from_reader(Cursor::new(raw_csv.as_bytes()))?;
    assert_eq!(typed.headers, vec!["id", "state", "wage", "note"]);
    assert_eq!(typed.rows.len(), 2);
    assert_eq!(typed.rows[0][0], CsvCell::Int(1));
    assert_eq!(typed.rows[0][1], CsvCell::Text("TN".to_string()));
    assert_eq!(typed.rows[0][2], CsvCell::Float(24.5));
    assert_eq!(typed.rows[0][3], CsvCell::Text("East, TN".to_string()));
    assert_eq!(typed.rows[1][3], CsvCell::Text("Bay \"Area\"".to_string()));

    let json = JsonValue::Object(vec![
        ("tau".to_string(), JsonValue::Number(0.5)),
        ("ok".to_string(), JsonValue::Bool(true)),
        (
            "arr".to_string(),
            JsonValue::Array(vec![JsonValue::String("a\"b".to_string()), JsonValue::Null]),
        ),
    ]);
    let compact = json.to_json_compact();
    assert_eq!(
        compact,
        "{\"tau\":0.5,\"ok\":true,\"arr\":[\"a\\\"b\",null]}"
    );
    assert_eq!(JsonValue::parse(&compact)?, json);
    assert_eq!(JsonValue::parse(&json.to_json_pretty())?, json);
    Ok(())
}
