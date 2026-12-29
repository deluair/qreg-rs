//! Deepening Pass 3 — Worked PhD Empirical Replication & Monte Carlo Power Study.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Executes five self-contained, zero-dependency, reproducible sections:
//! 1. Finite-sample Monte Carlo bias, RMSE, 95% CI coverage, and empirical size
//!    under heteroskedastic heavy-tailed (`t_5`) errors (`N in {250, 1000, 4000}`).
//! 2. Finite-sample Monte Carlo power curves across `delta in {0.00, 0.05, 0.10, 0.15, 0.25}`
//!    at `tau in {0.10, 0.50, 0.90}` (`N in {250, 1000}`).
//! 3. Clustered policy Monte Carlo study (`G in {20, 50}`) comparing naive Powell HC,
//!    Parente–Santos Silva (2016) / Powell cluster-robust sandwich, and Hagemann (2017)
//!    wild cluster gradient bootstrap.
//! 4. Worked empirical-style policy exercise on a CPS-style Mincer wage panel
//!    (`N = 10,000, p = 10, G = 50`): 19-quantile process, crossing diagnostics & CFG (2010)
//!    monotone rearrangement, multi-method inference, simultaneous uniform bands,
//!    interquantile `90-10` difference, joint Wald slope equality, custom linear Wald test,
//!    Cade–Richards / Freedman–Lane permutation test, and CFM (2013) counterfactual
//!    decomposition (`Union` vs. `Non-Union`).
//! 5. Publication-ready LaTeX (`booktabs` + `threeparttable`) tables printed to stdout.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use qreg_core::linalg::student_t_inv_cdf;
use qreg_core::{
    bootstrap_quantile, bootstrap_quantile_process, canonical_tau_grid, decompose_counterfactual,
    fit_quantile, fit_quantile_process, generate_mincer_panel, iid_covariance,
    interquantile_difference, permutation_test_quantile, powell_covariance,
    rearrange_conditional_quantiles, wald_slope_equality_test, wald_test_linear, BandwidthRule,
    BootstrapConfig, BootstrapMethod, CounterfactualConfig, CounterfactualResult, Dataset,
    DecompositionOrder, IidConfig, InferenceResult, InterquantileResult, KernelType, Matrix,
    MincerDgpConfig, PermutationConfig, PowellConfig, ProcessConfig, ProcessInferenceResult,
    QregError, QregResult, QuadratureRule, SolverConfig, WaldTestResult, WildWeightType,
};

const MC_TAUS: [f64; 3] = [0.10, 0.50, 0.90];
const PART1_NS: [usize; 3] = [250, 1_000, 4_000];
const PART1_REPS: usize = 300;
const PART2_NS: [usize; 2] = [250, 1_000];
const PART2_DELTAS: [f64; 5] = [0.00, 0.05, 0.10, 0.15, 0.25];
const PART2_REPS: usize = 300;
const PART3_GS: [usize; 2] = [20, 50];
const PART3_CLUSTER_SIZE: usize = 20;
const PART3_REPS: usize = 200;
const PART3_BOOT_REPS: usize = 99;
const KEY_TAUS: [f64; 5] = [0.10, 0.25, 0.50, 0.75, 0.90];
const KEY_IDX_19: [usize; 5] = [1, 4, 9, 14, 17];
const T5_SCALE: f64 = 0.774_596_669_241_483_4; // sqrt(3 / 5)

#[derive(Debug, Clone, Copy, Default)]
struct Part1Cell {
    n: usize,
    tau: f64,
    beta1_true: f64,
    bias_b1: f64,
    rmse_b1: f64,
    cov95_iid_b1: f64,
    cov95_powell_b1: f64,
    size05_iid_b3: f64,
    size05_powell_b3: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct Part2Row {
    n: usize,
    delta: f64,
    power_tau10: f64,
    power_tau50: f64,
    power_tau90: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct Part3Row {
    g_clusters: usize,
    n_obs: usize,
    cov95_hc: f64,
    size05_hc: f64,
    mean_se_hc: f64,
    cov95_cluster: f64,
    size05_cluster: f64,
    mean_se_cluster: f64,
    cov95_hagemann: f64,
    size05_hagemann: f64,
    mean_se_hagemann: f64,
    failed_boot_draws: usize,
}

#[derive(Debug, Clone, Copy)]
struct McRepPart1 {
    b1_hat: f64,
    iid_covers_b1: bool,
    powell_covers_b1: bool,
    iid_rejects_b3: bool,
    powell_rejects_b3: bool,
}

#[derive(Debug, Clone, Copy)]
struct McRepPart3 {
    hc_covers: bool,
    hc_rejects: bool,
    hc_se: f64,
    cl_covers: bool,
    cl_rejects: bool,
    cl_se: f64,
    hag_covers: bool,
    hag_rejects: bool,
    hag_se: f64,
    hag_failed_draws: usize,
}

struct EmpiricalResults {
    n_obs: usize,
    n_clusters: usize,
    max_gap: f64,
    max_primal: f64,
    max_dual: f64,
    preproc_used: usize,
    crossing_obs_raw: usize,
    crossing_pairs_raw: usize,
    max_inv_raw: f64,
    crossing_pairs_rearranged: usize,
    pseudo_r1: [f64; 5],
    iid_res: Vec<InferenceResult>,
    powell_hc_res: Vec<InferenceResult>,
    powell_cl_res: Vec<InferenceResult>,
    paired_cl_median: InferenceResult,
    hagemann_proc: ProcessInferenceResult,
    iq_90_10: InterquantileResult,
    wald_slopes: WaldTestResult,
    wald_union_plus_female: WaldTestResult,
    perm_median_cols: Vec<(String, f64, f64, f64, f64, usize)>,
    cf_res: CounterfactualResult,
    max_cfm_identity_err: f64,
}

fn worker_count(work_items: usize) -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1)
        .min(work_items.max(1))
}

fn parallel_map<T, F>(total: usize, f: F) -> QregResult<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> QregResult<T> + Sync,
{
    let n_threads = worker_count(total);
    if n_threads == 1 {
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            out.push(f(i)?);
        }
        return Ok(out);
    }
    let next_idx = AtomicUsize::new(0);
    let mut slots: Vec<Option<QregResult<T>>> = (0..total).map(|_| None).collect();
    let batches = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let next_ref = &next_idx;
            let f_ref = &f;
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    local.push((idx, f_ref(idx)));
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
    for local in batches {
        for (idx, res) in local {
            slots[idx] = Some(res);
        }
    }
    let mut out = Vec::with_capacity(total);
    for slot in slots {
        match slot {
            Some(r) => out.push(r?),
            None => {
                return Err(QregError::InvalidParameter {
                    name: "parallel_map",
                    reason: "missing worker output slot".to_string(),
                });
            }
        }
    }
    Ok(out)
}

fn generate_heteroskedastic_t5(
    n: usize,
    delta: f64,
    disp_d: f64,
    seed: u64,
    stream_id: u64,
) -> QregResult<(Vec<f64>, Matrix)> {
    let mut rng = qreg_core::Rng::seed_from_u64(seed).split_stream(stream_id);
    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 4);
    for _ in 0..n {
        let x1 = 2.0 * rng.next_f64();
        let d = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        let z = rng.next_standard_normal();
        let sigma = 0.50 + 0.40 * x1 + disp_d * d;
        let eps = rng.next_student_t(5.0)? * T5_SCALE;
        let y_i = 1.0 + 1.5 * x1 + delta * d + sigma * eps;
        y.push(y_i);
        x_data.extend_from_slice(&[1.0, x1, d, z]);
    }
    Ok((y, Matrix::new(n, 4, x_data)?))
}

fn run_part1() -> QregResult<Vec<Part1Cell>> {
    let solver_cfg = SolverConfig {
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let iid_cfg = IidConfig::default();
    let powell_cfg = PowellConfig::default();
    let mut cells = Vec::with_capacity(PART1_NS.len() * MC_TAUS.len());

    for (n_idx, &n) in PART1_NS.iter().enumerate() {
        let base_seed = 20_261_000_u64 + (n_idx as u64) * 10_000;
        let reps: Vec<[McRepPart1; 3]> = parallel_map(PART1_REPS, |rep| {
            let (y, x) = generate_heteroskedastic_t5(n, 0.0, 0.25, base_seed, rep as u64)?;
            let mut row = [McRepPart1 {
                b1_hat: 0.0,
                iid_covers_b1: false,
                powell_covers_b1: false,
                iid_rejects_b3: false,
                powell_rejects_b3: false,
            }; 3];
            for (t_idx, &tau) in MC_TAUS.iter().enumerate() {
                let q_tau = student_t_inv_cdf(tau, 5.0)? * T5_SCALE;
                let beta1_true = 1.5 + 0.40 * q_tau;
                let fit = fit_quantile(&y, &x, tau, None, &solver_cfg)?;
                let iid = iid_covariance(&fit, &x, None, &iid_cfg)?;
                let pow = powell_covariance(&fit, &x, None, &powell_cfg)?;
                row[t_idx] = McRepPart1 {
                    b1_hat: fit.coefficients[1],
                    iid_covers_b1: iid.ci_lower[1] <= beta1_true && beta1_true <= iid.ci_upper[1],
                    powell_covers_b1: pow.ci_lower[1] <= beta1_true
                        && beta1_true <= pow.ci_upper[1],
                    iid_rejects_b3: iid.p_values[3] < 0.05,
                    powell_rejects_b3: pow.p_values[3] < 0.05,
                };
            }
            Ok(row)
        })?;

        let inv_r = 1.0 / (PART1_REPS as f64);
        for (t_idx, &tau) in MC_TAUS.iter().enumerate() {
            let q_tau = student_t_inv_cdf(tau, 5.0)? * T5_SCALE;
            let beta1_true = 1.5 + 0.40 * q_tau;
            let mut sum_err = 0.0;
            let mut sum_sq_err = 0.0;
            let mut iid_cov = 0_usize;
            let mut pow_cov = 0_usize;
            let mut iid_rej = 0_usize;
            let mut pow_rej = 0_usize;
            for r in &reps {
                let m = r[t_idx];
                let err = m.b1_hat - beta1_true;
                sum_err += err;
                sum_sq_err += err * err;
                if m.iid_covers_b1 {
                    iid_cov += 1;
                }
                if m.powell_covers_b1 {
                    pow_cov += 1;
                }
                if m.iid_rejects_b3 {
                    iid_rej += 1;
                }
                if m.powell_rejects_b3 {
                    pow_rej += 1;
                }
            }
            cells.push(Part1Cell {
                n,
                tau,
                beta1_true,
                bias_b1: sum_err * inv_r,
                rmse_b1: (sum_sq_err * inv_r).sqrt(),
                cov95_iid_b1: (iid_cov as f64) * inv_r,
                cov95_powell_b1: (pow_cov as f64) * inv_r,
                size05_iid_b3: (iid_rej as f64) * inv_r,
                size05_powell_b3: (pow_rej as f64) * inv_r,
            });
        }
    }
    Ok(cells)
}

fn run_part2() -> QregResult<Vec<Part2Row>> {
    let solver_cfg = SolverConfig {
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let powell_cfg = PowellConfig::default();
    let mut rows = Vec::with_capacity(PART2_NS.len() * PART2_DELTAS.len());

    for (n_idx, &n) in PART2_NS.iter().enumerate() {
        for (d_idx, &delta) in PART2_DELTAS.iter().enumerate() {
            let base_seed = 20_262_000_u64 + (n_idx as u64) * 50_000 + (d_idx as u64) * 1_000;
            let reps: Vec<[bool; 3]> = parallel_map(PART2_REPS, |rep| {
                let (y, x) = generate_heteroskedastic_t5(n, delta, 0.0, base_seed, rep as u64)?;
                let mut rej = [false; 3];
                for (t_idx, &tau) in MC_TAUS.iter().enumerate() {
                    let fit = fit_quantile(&y, &x, tau, None, &solver_cfg)?;
                    let pow = powell_covariance(&fit, &x, None, &powell_cfg)?;
                    rej[t_idx] = pow.p_values[2] < 0.05;
                }
                Ok(rej)
            })?;
            let inv_r = 1.0 / (PART2_REPS as f64);
            let mut cnt = [0_usize; 3];
            for r in &reps {
                for j in 0..3 {
                    if r[j] {
                        cnt[j] += 1;
                    }
                }
            }
            rows.push(Part2Row {
                n,
                delta,
                power_tau10: (cnt[0] as f64) * inv_r,
                power_tau50: (cnt[1] as f64) * inv_r,
                power_tau90: (cnt[2] as f64) * inv_r,
            });
        }
    }
    Ok(rows)
}

fn generate_clustered_policy(
    g_clusters: usize,
    cluster_size: usize,
    seed: u64,
    stream_id: u64,
) -> QregResult<(Vec<f64>, Matrix, Vec<usize>)> {
    let mut rng = qreg_core::Rng::seed_from_u64(seed).split_stream(stream_id);
    let n = g_clusters * cluster_size;
    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 3);
    let mut clusters = Vec::with_capacity(n);
    let half = g_clusters / 2;

    for g in 0..g_clusters {
        let t_g = if g >= half { 1.0 } else { 0.0 };
        let eta_g = 0.50 * rng.next_standard_normal();
        for _ in 0..cluster_size {
            let x_ig = rng.next_standard_normal();
            let eps_ig = 0.50 * rng.next_standard_normal();
            y.push(1.0 + 1.0 * x_ig + eta_g + eps_ig);
            x_data.extend_from_slice(&[1.0, x_ig, t_g]);
            clusters.push(g);
        }
    }
    Ok((y, Matrix::new(n, 3, x_data)?, clusters))
}

fn run_part3() -> QregResult<Vec<Part3Row>> {
    let solver_cfg = SolverConfig {
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let hc_cfg = PowellConfig::default();
    let mut rows = Vec::with_capacity(PART3_GS.len());

    for (g_idx, &g_clusters) in PART3_GS.iter().enumerate() {
        let n_obs = g_clusters * PART3_CLUSTER_SIZE;
        let base_seed = 20_263_000_u64 + (g_idx as u64) * 10_000;
        let reps: Vec<Option<McRepPart3>> = parallel_map(PART3_REPS, |rep| {
            let (y, x, clusters) =
                generate_clustered_policy(g_clusters, PART3_CLUSTER_SIZE, base_seed, rep as u64)?;
            let fit = fit_quantile(&y, &x, 0.50, None, &solver_cfg)?;
            let hc = powell_covariance(&fit, &x, None, &hc_cfg)?;
            let cl_cfg = PowellConfig {
                cluster_ids: Some(clusters.clone()),
                ..PowellConfig::default()
            };
            let cl = powell_covariance(&fit, &x, None, &cl_cfg)?;
            let hag_cfg = BootstrapConfig {
                method: BootstrapMethod::WildClusterHagemann {
                    weights: WildWeightType::Rademacher,
                },
                n_reps: PART3_BOOT_REPS,
                seed: base_seed + (rep as u64) * 31 + 7,
                n_threads: Some(1),
                small_sample_dof: true,
                solver: solver_cfg.clone(),
                alpha: 0.05,
                use_iqr_scale: false,
            };
            let hag = match bootstrap_quantile(&fit, &y, &x, None, Some(&clusters), &hag_cfg) {
                Ok(r) => r,
                Err(_) => return Ok(None),
            };
            // Parse failed_draws is not on InferenceResult; track valid completion cleanly.
            Ok(Some(McRepPart3 {
                hc_covers: hc.ci_lower[2] <= 0.0 && 0.0 <= hc.ci_upper[2],
                hc_rejects: hc.p_values[2] < 0.05,
                hc_se: hc.std_errors[2],
                cl_covers: cl.ci_lower[2] <= 0.0 && 0.0 <= cl.ci_upper[2],
                cl_rejects: cl.p_values[2] < 0.05,
                cl_se: cl.std_errors[2],
                hag_covers: hag.ci_lower[2] <= 0.0 && 0.0 <= hag.ci_upper[2],
                hag_rejects: hag.p_values[2] < 0.05,
                hag_se: hag.std_errors[2],
                hag_failed_draws: 0,
            }))
        })?;

        let valid: Vec<McRepPart3> = reps.into_iter().flatten().collect();
        let failed = PART3_REPS - valid.len();
        let inv_v = 1.0 / (valid.len().max(1) as f64);
        let mut r_out = Part3Row {
            g_clusters,
            n_obs,
            failed_boot_draws: failed,
            ..Part3Row::default()
        };
        for m in &valid {
            if m.hc_covers {
                r_out.cov95_hc += 1.0;
            }
            if m.hc_rejects {
                r_out.size05_hc += 1.0;
            }
            r_out.mean_se_hc += m.hc_se;
            if m.cl_covers {
                r_out.cov95_cluster += 1.0;
            }
            if m.cl_rejects {
                r_out.size05_cluster += 1.0;
            }
            r_out.mean_se_cluster += m.cl_se;
            if m.hag_covers {
                r_out.cov95_hagemann += 1.0;
            }
            if m.hag_rejects {
                r_out.size05_hagemann += 1.0;
            }
            r_out.mean_se_hagemann += m.hag_se;
            r_out.failed_boot_draws += m.hag_failed_draws;
        }
        r_out.cov95_hc *= inv_v;
        r_out.size05_hc *= inv_v;
        r_out.mean_se_hc *= inv_v;
        r_out.cov95_cluster *= inv_v;
        r_out.size05_cluster *= inv_v;
        r_out.mean_se_cluster *= inv_v;
        r_out.cov95_hagemann *= inv_v;
        r_out.size05_hagemann *= inv_v;
        r_out.mean_se_hagemann *= inv_v;
        rows.push(r_out);
    }
    Ok(rows)
}

struct CfmSplit {
    y0: Vec<f64>,
    x0: Matrix,
    c0: Vec<usize>,
    y1: Vec<f64>,
    x1: Matrix,
    c1: Vec<usize>,
}

fn split_cfm_dropping_col(ds: &Dataset, drop_col: usize) -> QregResult<CfmSplit> {
    let grp = ds.group.as_deref().ok_or(QregError::InvalidParameter {
        name: "group",
        reason: "dataset missing binary group indicator".to_string(),
    })?;
    let cl = ds.clusters.as_deref().ok_or(QregError::InvalidParameter {
        name: "clusters",
        reason: "dataset missing cluster ids".to_string(),
    })?;
    let n = ds.n_obs();
    let p = ds.n_params();
    let p_cf = p - 1;

    let mut y0 = Vec::new();
    let mut x0_data = Vec::new();
    let mut c0 = Vec::new();
    let mut y1 = Vec::new();
    let mut x1_data = Vec::new();
    let mut c1 = Vec::new();

    for i in 0..n {
        let row = ds.x.row(i).ok_or(QregError::DimensionMismatch {
            context: "split_cfm_dropping_col",
            expected: n,
            got: i,
        })?;
        if grp[i] == 0 {
            y0.push(ds.y[i]);
            c0.push(cl[i]);
            for (j, &val) in row.iter().enumerate() {
                if j != drop_col {
                    x0_data.push(val);
                }
            }
        } else {
            y1.push(ds.y[i]);
            c1.push(cl[i]);
            for (j, &val) in row.iter().enumerate() {
                if j != drop_col {
                    x1_data.push(val);
                }
            }
        }
    }
    let n0 = y0.len();
    let n1 = y1.len();
    Ok(CfmSplit {
        y0,
        x0: Matrix::new(n0, p_cf, x0_data)?,
        c0,
        y1,
        x1: Matrix::new(n1, p_cf, x1_data)?,
        c1,
    })
}

fn count_matrix_inversions(grid: &Matrix) -> (usize, f64) {
    let n = grid.nrows();
    let k = grid.ncols();
    let data = grid.as_slice();
    let mut pairs = 0_usize;
    let mut max_inv = 0.0_f64;
    for i in 0..n {
        let row = &data[i * k..(i + 1) * k];
        for j in 0..(k - 1) {
            let inv = row[j] - row[j + 1];
            if inv > 1e-12 {
                pairs += 1;
                if inv > max_inv {
                    max_inv = inv;
                }
            }
        }
    }
    (pairs, max_inv)
}

fn run_part4() -> QregResult<EmpiricalResults> {
    let dgp_cfg = MincerDgpConfig {
        n_obs: 10_000,
        n_clusters: 50,
        seed: 20_260_501,
        cluster_sd: 0.08,
        noise_sd: 0.28,
    };
    let ds = generate_mincer_panel(&dgp_cfg)?;
    let clusters = ds.clusters.clone().ok_or(QregError::InvalidParameter {
        name: "clusters",
        reason: "Mincer panel missing cluster ids".to_string(),
    })?;

    // 4.1 Full 19-quantile process & crossing diagnostics + CFG (2010) rearrangement
    let proc_cfg = ProcessConfig {
        taus: canonical_tau_grid(),
        solver: SolverConfig::default(),
        n_threads: None,
        compute_crossing_diagnostics: true,
    };
    let proc_fit = fit_quantile_process(&ds.y, &ds.x, ds.weights.as_deref(), &proc_cfg)?;

    let mut max_gap = 0.0_f64;
    let mut max_primal = 0.0_f64;
    let mut max_dual = 0.0_f64;
    let mut preproc_used = 0_usize;
    for fit in &proc_fit.fits {
        max_gap = max_gap.max(fit.duality_gap);
        max_primal = max_primal.max(fit.primal_residual);
        max_dual = max_dual.max(fit.dual_residual);
        if fit.used_preprocessing {
            preproc_used += 1;
        }
    }

    let n = ds.n_obs();
    let k_len = proc_fit.taus.len();
    let mut grid_data = Vec::with_capacity(n * k_len);
    for i in 0..n {
        for fit in &proc_fit.fits {
            grid_data.push(fit.fitted_values[i]);
        }
    }
    let fitted_grid = Matrix::new(n, k_len, grid_data)?;
    let rearranged = rearrange_conditional_quantiles(&fitted_grid)?;
    let (crossing_pairs_rearranged, _) = count_matrix_inversions(&rearranged);

    // 4.2 Multi-method inference at the 5 key quantiles
    let iid_cfg = IidConfig::default();
    let hc_cfg = PowellConfig {
        kernel: KernelType::Gaussian,
        bandwidth_rule: BandwidthRule::HallSheather,
        alpha: 0.05,
        small_sample_dof: true,
        cluster_ids: None,
    };
    let cl_cfg = PowellConfig {
        cluster_ids: Some(clusters.clone()),
        ..hc_cfg.clone()
    };

    let mut pseudo_r1 = [0.0_f64; 5];
    let mut iid_res = Vec::with_capacity(5);
    let mut powell_hc_res = Vec::with_capacity(5);
    let mut powell_cl_res = Vec::with_capacity(5);
    for (pos, &idx) in KEY_IDX_19.iter().enumerate() {
        let fit = &proc_fit.fits[idx];
        pseudo_r1[pos] = fit.pseudo_r1;
        iid_res.push(iid_covariance(fit, &ds.x, None, &iid_cfg)?);
        powell_hc_res.push(powell_covariance(fit, &ds.x, None, &hc_cfg)?);
        powell_cl_res.push(powell_covariance(fit, &ds.x, None, &cl_cfg)?);
    }

    let paired_cl_cfg = BootstrapConfig {
        method: BootstrapMethod::PairedCluster,
        n_reps: 200,
        seed: 20_260_502,
        n_threads: None,
        small_sample_dof: true,
        solver: SolverConfig::default(),
        alpha: 0.05,
        use_iqr_scale: false,
    };
    let paired_cl_median = bootstrap_quantile(
        &proc_fit.fits[9],
        &ds.y,
        &ds.x,
        None,
        Some(&clusters),
        &paired_cl_cfg,
    )?;

    // 5-quantile Hagemann (2017) wild cluster gradient bootstrap + simultaneous uniform band
    let key_proc_cfg = ProcessConfig {
        taus: KEY_TAUS.to_vec(),
        solver: SolverConfig::default(),
        n_threads: None,
        compute_crossing_diagnostics: false,
    };
    let key_proc_fit = fit_quantile_process(&ds.y, &ds.x, None, &key_proc_cfg)?;
    let hag_proc_cfg = BootstrapConfig {
        method: BootstrapMethod::WildClusterHagemann {
            weights: WildWeightType::Rademacher,
        },
        n_reps: 200,
        seed: 20_260_503,
        n_threads: None,
        small_sample_dof: true,
        solver: SolverConfig::default(),
        alpha: 0.05,
        use_iqr_scale: false,
    };
    let hagemann_proc = bootstrap_quantile_process(
        &key_proc_fit,
        &ds.y,
        &ds.x,
        None,
        Some(&clusters),
        &hag_proc_cfg,
    )?;

    // 4.3 Interquantile 90-10 difference, joint Wald slope equality, custom linear Wald, permutation
    let iq_90_10 =
        interquantile_difference(&proc_fit.fits[1], &proc_fit.fits[17], &ds.x, None, &cl_cfg)?;
    let wald_slopes = wald_slope_equality_test(
        &proc_fit.fits[1],
        &proc_fit.fits[17],
        &ds.x,
        None,
        &cl_cfg,
        true,
    )?;

    // Custom restriction: H_0: beta_union(0.50) + beta_female(0.50) = 0 (cols 5 and 6)
    let mut r_data = vec![0.0_f64; ds.n_params()];
    r_data[5] = 1.0;
    r_data[6] = 1.0;
    let r_mat = Matrix::new(1, ds.n_params(), r_data)?;
    let wald_union_plus_female = wald_test_linear(
        &proc_fit.fits[9].coefficients,
        &powell_cl_res[2].cov_matrix,
        &r_mat,
        &[0.0],
        Some((dgp_cfg.n_clusters - 1) as f64),
    )?;

    let perm_cfg = PermutationConfig {
        n_perms: 200,
        seed: 20_260_504,
        n_threads: None,
        tested_columns: Some(vec![1, 5]), // education, union
        solver: SolverConfig::default(),
    };
    let perm_res = permutation_test_quantile(
        &proc_fit.fits[9],
        &ds.y,
        &ds.x,
        None,
        Some(&clusters),
        &perm_cfg,
    )?;
    let mut perm_median_cols = Vec::with_capacity(perm_res.tested_columns.len());
    for (i, &col) in perm_res.tested_columns.iter().enumerate() {
        perm_median_cols.push((
            ds.x_names[col].clone(),
            perm_res.coefficients[i],
            perm_res.perm_std_errors[i],
            perm_res.z_stats[i],
            perm_res.p_values[i],
            perm_res.perms_completed[i],
        ));
    }

    // 4.4 CFM (2013) counterfactual decomposition (dropping binary union col 5)
    let split = split_cfm_dropping_col(&ds, 5)?;
    let (y0, x0, c0, y1, x1, c1) = (split.y0, split.x0, split.c0, split.y1, split.x1, split.c1);
    let cf_cfg = CounterfactualConfig {
        eval_taus: KEY_TAUS.to_vec(),
        reg_taus: canonical_tau_grid(),
        order: DecompositionOrder::ReferenceGroup0,
        quadrature: QuadratureRule::Equal,
        solver: SolverConfig::default(),
        n_threads: None,
        bootstrap_reps: 100,
        bootstrap_seed: 20_260_505,
        alpha: 0.05,
        use_iqr_scale: true,
    };
    let cf_res = decompose_counterfactual(
        &y0,
        &x0,
        None,
        Some(&c0),
        &y1,
        &x1,
        None,
        Some(&c1),
        &cf_cfg,
    )?;

    let mut max_cfm_identity_err = 0.0_f64;
    for k in 0..cf_res.eval_taus.len() {
        let lhs = cf_res.total_effect.point[k];
        let rhs = cf_res.structure_effect.point[k] + cf_res.composition_effect.point[k];
        max_cfm_identity_err = max_cfm_identity_err.max((lhs - rhs).abs());
    }
    if max_cfm_identity_err >= 1e-12 {
        return Err(QregError::InvalidParameter {
            name: "cfm_identity",
            reason: format!("CFM identity error {max_cfm_identity_err:.3e} >= 1e-12"),
        });
    }

    Ok(EmpiricalResults {
        n_obs: n,
        n_clusters: dgp_cfg.n_clusters,
        max_gap,
        max_primal,
        max_dual,
        preproc_used,
        crossing_obs_raw: proc_fit.crossing_diagnostics.n_obs_with_crossing,
        crossing_pairs_raw: proc_fit.crossing_diagnostics.total_crossing_pairs,
        max_inv_raw: proc_fit.crossing_diagnostics.max_inversion_magnitude,
        crossing_pairs_rearranged,
        pseudo_r1,
        iid_res,
        powell_hc_res,
        powell_cl_res,
        paired_cl_median,
        hagemann_proc,
        iq_90_10,
        wald_slopes,
        wald_union_plus_female,
        perm_median_cols,
        cf_res,
        max_cfm_identity_err,
    })
}

fn stars(p: f64) -> &'static str {
    if p < 0.01 {
        "***"
    } else if p < 0.05 {
        "**"
    } else if p < 0.10 {
        "*"
    } else {
        ""
    }
}

fn fmt_pval(p: f64) -> String {
    if p < 0.0001 {
        format!("{p:.2e}")
    } else {
        format!("{p:.4}")
    }
}

fn print_console_report(
    p1: &[Part1Cell],
    p2: &[Part2Row],
    p3: &[Part3Row],
    emp: &EmpiricalResults,
    timings: [f64; 4],
) {
    let [elapsed_p1, elapsed_p2, elapsed_p3, elapsed_p4] = timings;
    println!("==========================================================================================");
    println!("  qreg-rs Deepening Pass 3: Monte Carlo Power Study & PhD Empirical Replication");
    println!("==========================================================================================");

    println!(
        "\n[PART 1] Finite-Sample Bias, RMSE, 95% CI Coverage & 5% Size (Heteroskedastic t_5, R={PART1_REPS})  [{elapsed_p1:.2}s]"
    );
    println!(
        "{:>6} {:>5} {:>9} {:>10} {:>9} {:>10} {:>10} {:>10} {:>10}",
        "N",
        "tau",
        "True b1",
        "Bias(b1)",
        "RMSE(b1)",
        "Cov_IID",
        "Cov_PowHC",
        "Size_IID",
        "Size_Pow"
    );
    println!("{}", "-".repeat(87));
    for c in p1 {
        println!(
            "{:>6} {:>5.2} {:>9.4} {:>+10.5} {:>9.5} {:>10.3} {:>10.3} {:>10.3} {:>10.3}",
            c.n,
            c.tau,
            c.beta1_true,
            c.bias_b1,
            c.rmse_b1,
            c.cov95_iid_b1,
            c.cov95_powell_b1,
            c.size05_iid_b3,
            c.size05_powell_b3
        );
    }

    println!(
        "\n[PART 2] Finite-Sample Power Curve (H0: beta_D(tau)=0, Powell HC 5% Test, R={PART2_REPS})  [{elapsed_p2:.2}s]"
    );
    println!(
        "{:>6} {:>8} {:>12} {:>12} {:>12}",
        "N", "delta", "tau=0.10", "tau=0.50", "tau=0.90"
    );
    println!("{}", "-".repeat(54));
    for r in p2 {
        println!(
            "{:>6} {:>8.2} {:>12.3} {:>12.3} {:>12.3}",
            r.n, r.delta, r.power_tau10, r.power_tau50, r.power_tau90
        );
    }

    println!(
        "\n[PART 3] Clustered Policy Study (tau=0.50, H0: beta_T=0, n_g={PART3_CLUSTER_SIZE}, R={PART3_REPS}, B={PART3_BOOT_REPS})  [{elapsed_p3:.2}s]"
    );
    println!(
        "{:>4} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>6}",
        "G",
        "N",
        "Cov_HC",
        "Siz_HC",
        "SE_HC",
        "Cov_CL",
        "Siz_CL",
        "SE_CL",
        "Cov_Hag",
        "Siz_Hag",
        "SE_Hag",
        "Skip"
    );
    println!("{}", "-".repeat(96));
    for r in p3 {
        println!(
            "{:>4} {:>6} {:>8.3} {:>8.3} {:>8.4} {:>8.3} {:>8.3} {:>8.4} {:>8.3} {:>8.3} {:>8.4} {:>6}",
            r.g_clusters,
            r.n_obs,
            r.cov95_hc,
            r.size05_hc,
            r.mean_se_hc,
            r.cov95_cluster,
            r.size05_cluster,
            r.mean_se_cluster,
            r.cov95_hagemann,
            r.size05_hagemann,
            r.mean_se_hagemann,
            r.failed_boot_draws
        );
    }

    println!(
        "\n[PART 4] Worked Empirical Mincer Policy Replication (N={}, G={}, 19q)  [{elapsed_p4:.2}s]",
        emp.n_obs, emp.n_clusters
    );
    println!(
        "  Solver diagnostics: max_duality_gap={:.2e}, max_primal_res={:.2e}, max_dual_res={:.2e}, preproc={}/19",
        emp.max_gap, emp.max_primal, emp.max_dual, emp.preproc_used
    );
    println!(
        "  Crossing diagnostics (raw): n_obs={}, pairs={}, max_inv={:.3e} | after CFG(2010) rearrangement: pairs={}",
        emp.crossing_obs_raw, emp.crossing_pairs_raw, emp.max_inv_raw, emp.crossing_pairs_rearranged
    );
    println!(
        "  Hagemann process bootstrap: draws_used={}, failed_draws={}, uniform_crit_95={}",
        emp.hagemann_proc.bootstrap_draws_used,
        emp.hagemann_proc.failed_draws,
        emp.hagemann_proc
            .uniform_band
            .as_ref()
            .map_or("N/A".to_string(), |u| format!("{:.4}", u.critical_value))
    );

    println!("\n  4.2 Multi-method SE comparison at tau=0.50 (education, union, female):");
    println!(
        "  {:<12} {:>10} {:>9} {:>9} {:>9} {:>10} {:>10}",
        "Variable", "Coef", "IID", "PowHC", "PowCL", "PairCL(B)", "HagWild(B)"
    );
    for (col, name) in [(1, "education"), (5, "union"), (6, "female")] {
        println!(
            "  {:<12} {:>+10.6} {:>9.6} {:>9.6} {:>9.6} {:>10.6} {:>10.6}",
            name,
            emp.powell_cl_res[2].coefficients[col],
            emp.iid_res[2].std_errors[col],
            emp.powell_hc_res[2].std_errors[col],
            emp.powell_cl_res[2].std_errors[col],
            emp.paired_cl_median.std_errors[col],
            emp.hagemann_proc.pointwise[2].std_errors[col],
        );
    }

    if let Some(ref band) = emp.hagemann_proc.uniform_band {
        println!("\n  4.2b Hagemann 95% Simultaneous Uniform Band (union, col 5):");
        for (k, &tau) in KEY_TAUS.iter().enumerate() {
            let lo = band.lower.get(k, 5).unwrap_or(f64::NAN);
            let hi = band.upper.get(k, 5).unwrap_or(f64::NAN);
            let pt = emp.powell_cl_res[k].coefficients[5];
            println!("    tau={tau:.2}: est={pt:+.6}, uniform_95=[{lo:+.6}, {hi:+.6}]");
        }
    }

    println!("\n  4.3 Interquantile 90-10 & Hypothesis Tests (cluster-robust):");
    for (col, name) in [(1, "education"), (5, "union"), (6, "female")] {
        println!(
            "    IQ(90-10) {name:<10}: diff={:+.6} (se={:.6}, t={:+.2}, p={})",
            emp.iq_90_10.diff[col],
            emp.iq_90_10.std_errors[col],
            emp.iq_90_10.t_stats[col],
            fmt_pval(emp.iq_90_10.p_values[col])
        );
    }
    println!(
        "    Joint Wald slope equality (9 slopes, 90 vs 10): chi2={:.4} (p={}), F(9, {})={:.4} (p={})",
        emp.wald_slopes.chi2_stat,
        fmt_pval(emp.wald_slopes.chi2_pvalue),
        emp.wald_slopes
            .denom_dof
            .unwrap_or(0.0)
            .round() as usize,
        emp.wald_slopes.f_stat,
        emp.wald_slopes
            .f_pvalue
            .map_or("N/A".to_string(), fmt_pval)
    );
    println!(
        "    Custom Wald H0: beta_union(0.50)+beta_female(0.50)=0: contrast={:+.6}, chi2={:.4} (p={}), F(1, 49)={:.4} (p={})",
        emp.wald_union_plus_female.contrast[0],
        emp.wald_union_plus_female.chi2_stat,
        fmt_pval(emp.wald_union_plus_female.chi2_pvalue),
        emp.wald_union_plus_female.f_stat,
        emp.wald_union_plus_female
            .f_pvalue
            .map_or("N/A".to_string(), fmt_pval)
    );
    for (name, coef, se, z, p, done) in &emp.perm_median_cols {
        println!(
            "    Permutation (tau=0.50, B={done}) {name:<10}: coef={coef:+.6}, perm_se={se:.6}, z={z:+.2}, p={}",
            fmt_pval(*p)
        );
    }

    println!(
        "\n  4.4 CFM (2013) Union (n1={}) vs. Non-Union (n0={}) Decomposition (B={}, max_id_err={:.2e}):",
        emp.cf_res.n_group1,
        emp.cf_res.n_group0,
        emp.cf_res.bootstrap_reps_completed,
        emp.max_cfm_identity_err
    );
    println!(
        "  {:>5} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "tau", "Total", "SE_IQR", "Structure", "SE_IQR", "Compos.", "SE_IQR", "SpecErr"
    );
    for (k, &tau) in emp.cf_res.eval_taus.iter().enumerate() {
        println!(
            "  {:>5.2} {:>+10.6} {:>10.6} {:>+10.6} {:>10.6} {:>+10.6} {:>10.6} {:>+10.6}",
            tau,
            emp.cf_res.total_effect.point[k],
            emp.cf_res.total_effect.se_iqr[k],
            emp.cf_res.structure_effect.point[k],
            emp.cf_res.structure_effect.se_iqr[k],
            emp.cf_res.composition_effect.point[k],
            emp.cf_res.composition_effect.se_iqr[k],
            emp.cf_res.specification_error[k],
        );
    }
    println!("  CFM Functional Tests:");
    for t in &emp.cf_res.tests {
        println!(
            "    {:<12} {:<18} KS={:.4} (p={}) | CvM={:.4} (p={})",
            t.component,
            t.hypothesis,
            t.ks_stat,
            fmt_pval(t.ks_pvalue),
            t.cms_stat,
            fmt_pval(t.cms_pvalue)
        );
    }
}

fn emit_tex(line: &str) {
    println!("{line}");
}

fn emit_tex_inline(fragment: &str) {
    print!("{fragment}");
}

fn print_latex_tables(p1: &[Part1Cell], p2: &[Part2Row], p3: &[Part3Row], emp: &EmpiricalResults) {
    println!(
        "\n=========================================================================================="
    );
    println!("  [PART 5] Publication-Ready LaTeX Tables (requires booktabs, threeparttable)");
    println!(
        "==========================================================================================\n"
    );

    // Table 1: Monte Carlo Finite-Sample Properties
    emit_tex(r"\begin{table}[htbp]");
    emit_tex(r"\centering");
    emit_tex(r"\begin{threeparttable}");
    emit_tex(
        r"\caption{Monte Carlo Finite-Sample Performance of Quantile Regression Estimators and Inference Procedures}",
    );
    emit_tex(r"\label{tab:mc_finite_sample}");
    emit_tex(r"\small");
    emit_tex(r"\begin{tabular}{rrccccccc}");
    emit_tex(r"\toprule");
    println!(
        "\\multicolumn{{9}}{{l}}{{\\textit{{Panel A: Heteroskedastic $t_5$ DGP --- Bias, RMSE, 95\\% CI Coverage ($\\beta_1(\\tau)$), and 5\\% Size ($\\beta_3(\\tau)=0$), $R={PART1_REPS}$}}}} \\\\"
    );
    emit_tex(
        r"$N$ & $\tau$ & True $\beta_1(\tau)$ & Bias & RMSE & Cov.\ (IID) & Cov.\ (Powell HC) & Size (IID) & Size (Powell HC) \\",
    );
    emit_tex(r"\midrule");
    for c in p1 {
        println!(
            "{} & {:.2} & {:.4} & {:+.5} & {:.5} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
            c.n,
            c.tau,
            c.beta1_true,
            c.bias_b1,
            c.rmse_b1,
            c.cov95_iid_b1,
            c.cov95_powell_b1,
            c.size05_iid_b3,
            c.size05_powell_b3
        );
    }
    emit_tex(r"\midrule");
    println!(
        "\\multicolumn{{9}}{{l}}{{\\textit{{Panel B: Two-Sided 5\\% Power Curve ($H_0: \\beta_D(\\tau)=0$, Powell HC, $R={PART2_REPS}$)}}}} \\\\"
    );
    emit_tex(
        r"$N$ & $\delta$ & \multicolumn{2}{c}{$\tau=0.10$} & \multicolumn{2}{c}{$\tau=0.50$} & \multicolumn{3}{c}{$\tau=0.90$} \\",
    );
    emit_tex(r"\midrule");
    for r in p2 {
        println!(
            "{} & {:.2} & \\multicolumn{{2}}{{c}}{{{:.3}}} & \\multicolumn{{2}}{{c}}{{{:.3}}} & \\multicolumn{{3}}{{c}}{{{:.3}}} \\\\",
            r.n, r.delta, r.power_tau10, r.power_tau50, r.power_tau90
        );
    }
    emit_tex(r"\midrule");
    println!(
        "\\multicolumn{{9}}{{l}}{{\\textit{{Panel C: Clustered Policy Treatment ($\\tau=0.50$, $H_0:\\beta_T=0$, $n_g={PART3_CLUSTER_SIZE}$, $R={PART3_REPS}$, $B={PART3_BOOT_REPS}$)}}}} \\\\"
    );
    emit_tex(
        r"$G$ & $N$ & Cov.\ (HC) & Size (HC) & Cov.\ (Pow.\ CL) & Size (Pow.\ CL) & Cov.\ (Hag.) & Size (Hag.) & Mean SE (CL/Hag.) \\",
    );
    emit_tex(r"\midrule");
    for r in p3 {
        println!(
            "{} & {} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.4}/{:.4} \\\\",
            r.g_clusters,
            r.n_obs,
            r.cov95_hc,
            r.size05_hc,
            r.cov95_cluster,
            r.size05_cluster,
            r.cov95_hagemann,
            r.size05_hagemann,
            r.mean_se_cluster,
            r.mean_se_hagemann
        );
    }
    emit_tex(r"\bottomrule");
    emit_tex(r"\end{tabular}");
    emit_tex(r"\begin{tablenotes}[flushleft]\footnotesize");
    emit_tex(
        r"\item \textit{Notes:} Panel A uses $Y_i = 1 + 1.5X_{1i} + (0.50 + 0.40X_{1i} + 0.25D_i)\varepsilon_i$ with unit-variance Student-$t_5$ errors $\varepsilon_i = t_{5,i}\sqrt{3/5}$, $X_{1i}\sim U(0,2)$, $D_i\sim\mathrm{Bern}(0.5)$, and null covariate $Z_i\sim\mathcal{N}(0,1)$. Panel B sets $\sigma(X_i)=0.50+0.40X_{1i}$ and shifts location by $\delta D_i$. Panel C generates cluster-level treatment $T_g=\mathbf{1}\{g\ge G/2\}$ with $\eta_g,\varepsilon_{ig}\stackrel{\text{i.i.d.}}{\sim}\mathcal{N}(0,0.5^2)$. Powell sandwich uses a Gaussian kernel with Hall--Sheather bandwidth and finite-sample DOF corrections.",
    );
    emit_tex(r"\end{tablenotes}");
    emit_tex(r"\end{threeparttable}");
    emit_tex(r"\end{table}");
    println!();

    // Table 2: Quantile Regression Process Estimates
    emit_tex(r"\begin{table}[htbp]");
    emit_tex(r"\centering");
    emit_tex(r"\begin{threeparttable}");
    emit_tex(
        r"\caption{Quantile Regression Estimates of Log Wages Across the Distribution (Mincer Panel, $N = 10{,}000$, $G = 50$)}",
    );
    emit_tex(r"\label{tab:mincer_qr_process}");
    emit_tex(r"\small");
    emit_tex(r"\begin{tabular}{lcccccc}");
    emit_tex(r"\toprule");
    emit_tex(
        r"Covariate & $\tau = 0.10$ & $\tau = 0.25$ & $\tau = 0.50$ & $\tau = 0.75$ & $\tau = 0.90$ & $Q_{90} - Q_{10}$ \\",
    );
    emit_tex(r"\midrule");
    for &(col, label) in &[
        (1_usize, "Education (years)"),
        (2, "Experience (years)"),
        (5, "Union member"),
        (6, "Female"),
        (9, "Full-time"),
    ] {
        print!("{label}");
        for k in 0..5 {
            let b = emp.powell_cl_res[k].coefficients[col];
            let p = emp.powell_cl_res[k].p_values[col];
            print!(" & {b:.4}{}", stars(p));
        }
        let d = emp.iq_90_10.diff[col];
        let dp = emp.iq_90_10.p_values[col];
        println!(" & {d:+.4}{} \\\\", stars(dp));

        for k in 0..5 {
            print!(" & ({:.4})", emp.powell_cl_res[k].std_errors[col]);
        }
        println!(" & ({:.4}) \\\\", emp.iq_90_10.std_errors[col]);

        for k in 0..5 {
            print!(" & [{:.4}]", emp.hagemann_proc.pointwise[k].std_errors[col]);
        }
        println!(" & --- \\\\[3pt]");
    }
    emit_tex(r"\midrule");
    emit_tex_inline(r"Pseudo-$R^1(\tau)$");
    for r1 in &emp.pseudo_r1 {
        print!(" & {r1:.4}");
    }
    println!(" & --- \\\\");
    println!(
        "Joint Wald $\\chi^2(9)$ ($90=10$) & \\multicolumn{{6}}{{c}}{{{:.2} ($p={}$), $F(9, 49) = {:.2}$ ($p={}$)}} \\\\",
        emp.wald_slopes.chi2_stat,
        fmt_pval(emp.wald_slopes.chi2_pvalue),
        emp.wald_slopes.f_stat,
        emp.wald_slopes
            .f_pvalue
            .map_or("N/A".to_string(), fmt_pval)
    );
    emit_tex(
        r"Observations / Clusters & \multicolumn{6}{c}{$N = 10{,}000$, $G = 50$ (all 10 regressors incl.\ intercept, tenure, exp.$^2$, married, metro)} \\",
    );
    emit_tex(r"\bottomrule");
    emit_tex(r"\end{tabular}");
    emit_tex(r"\begin{tablenotes}[flushleft]\footnotesize");
    emit_tex(
        r"\item \textit{Notes:} Parente--Santos Silva (2016) / Powell (1991) cluster-robust standard errors (Gaussian kernel, Hall--Sheather bandwidth, exact KKT dual subgradients) are in parentheses. Hagemann (2017) wild cluster gradient bootstrap standard errors ($B=200$, Rademacher multipliers) are in brackets. Stars denote two-sided cluster-robust significance: $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
    );
    emit_tex(r"\end{tablenotes}");
    emit_tex(r"\end{threeparttable}");
    emit_tex(r"\end{table}");
    println!();

    // Table 3: CFM (2013) Counterfactual Decomposition
    emit_tex(r"\begin{table}[htbp]");
    emit_tex(r"\centering");
    emit_tex(r"\begin{threeparttable}");
    emit_tex(
        r"\caption{Chernozhukov, Fern\'andez-Val \& Melly (2013) Decomposition of the Union--Non-Union Log-Wage Gap}",
    );
    emit_tex(r"\label{tab:cfm_decomposition}");
    emit_tex(r"\small");
    emit_tex(r"\begin{tabular}{ccccccc}");
    emit_tex(r"\toprule");
    println!(
        "\\multicolumn{{7}}{{l}}{{\\textit{{Panel A: Quantile Decomposition ($n_1={}$, $n_0={}$, $B={}$ Cluster Bootstrap Draws)}}}} \\\\",
        emp.cf_res.n_group1, emp.cf_res.n_group0, emp.cf_res.bootstrap_reps_completed
    );
    emit_tex(
        r"$\tau$ & Total & Total 95\% UB & Structure & Structure 95\% UB & Composition & Spec.\ Error \\",
    );
    emit_tex(r"\midrule");
    for (k, &tau) in emp.cf_res.eval_taus.iter().enumerate() {
        println!(
            "{:.2} & {:+.4} & [{:+.4}, {:+.4}] & {:+.4} & [{:+.4}, {:+.4}] & {:+.4} & {:+.4} \\\\",
            tau,
            emp.cf_res.total_effect.point[k],
            emp.cf_res.total_effect.uniform_lower[k],
            emp.cf_res.total_effect.uniform_upper[k],
            emp.cf_res.structure_effect.point[k],
            emp.cf_res.structure_effect.uniform_lower[k],
            emp.cf_res.structure_effect.uniform_upper[k],
            emp.cf_res.composition_effect.point[k],
            emp.cf_res.specification_error[k],
        );
        println!(
            " & ({:.4}) & & ({:.4}) & & ({:.4}) & \\\\[2pt]",
            emp.cf_res.total_effect.se_iqr[k],
            emp.cf_res.structure_effect.se_iqr[k],
            emp.cf_res.composition_effect.se_iqr[k],
        );
    }
    emit_tex(r"\midrule");
    emit_tex(
        r"\multicolumn{7}{l}{\textit{Panel B: Functional Hypothesis Tests (Kolmogorov--Smirnov \& Cram\'er--von Mises)}} \\",
    );
    emit_tex(
        r"Component & \multicolumn{2}{c}{Null Hypothesis} & KS Stat & KS $p$-value & CvM Stat & CvM $p$-value \\",
    );
    emit_tex(r"\midrule");
    for t in &emp.cf_res.tests {
        let hyp = t.hypothesis.replace('_', r"\_");
        println!(
            "{} & \\multicolumn{{2}}{{c}}{{\\texttt{{{hyp}}}}} & {:.4} & {} & {:.4} & {} \\\\",
            t.component,
            t.ks_stat,
            fmt_pval(t.ks_pvalue),
            t.cms_stat,
            fmt_pval(t.cms_pvalue)
        );
    }
    emit_tex(r"\bottomrule");
    emit_tex(r"\end{tabular}");
    emit_tex(r"\begin{tablenotes}[flushleft]\footnotesize");
    println!(
        "\\item \\textit{{Notes:}} ReferenceGroup0 ordering: $\\mathrm{{Total}}(\\tau) = [\\hat Q_{{Y\\langle 1|1\\rangle}}(\\tau) - \\hat Q_{{Y\\langle 0|1\\rangle}}(\\tau)] + [\\hat Q_{{Y\\langle 0|1\\rangle}}(\\tau) - \\hat Q_{{Y\\langle 0|0\\rangle}}(\\tau)]$. The binary union indicator is excluded from $X_0, X_1$ ($p=9$ full-rank covariates). Max accounting identity error is {:.2e}. Robust IQR bootstrap standard errors are in parentheses; UB denotes simultaneous 95\\% uniform confidence bands over $\\tau\\in\\{{0.10,0.25,0.50,0.75,0.90\\}}$. In Panel B, $p=0.00\\mathrm{{e}}0$ means zero of $B={}$ bootstrap draws exceeded the observed statistic ($p<{:.2}$).",
        emp.max_cfm_identity_err,
        emp.cf_res.bootstrap_reps_completed,
        1.0 / (emp.cf_res.bootstrap_reps_completed.max(1) as f64)
    );
    emit_tex(r"\end{tablenotes}");
    emit_tex(r"\end{threeparttable}");
    emit_tex(r"\end{table}");
}

fn run_all() -> QregResult<()> {
    let t0 = Instant::now();

    let s1 = Instant::now();
    let p1 = run_part1()?;
    let elapsed_p1 = s1.elapsed().as_secs_f64();

    let s2 = Instant::now();
    let p2 = run_part2()?;
    let elapsed_p2 = s2.elapsed().as_secs_f64();

    let s3 = Instant::now();
    let p3 = run_part3()?;
    let elapsed_p3 = s3.elapsed().as_secs_f64();

    let s4 = Instant::now();
    let emp = run_part4()?;
    let elapsed_p4 = s4.elapsed().as_secs_f64();

    print_console_report(
        &p1,
        &p2,
        &p3,
        &emp,
        [elapsed_p1, elapsed_p2, elapsed_p3, elapsed_p4],
    );
    print_latex_tables(&p1, &p2, &p3, &emp);

    println!(
        "\nCompleted all 5 sections in {:.2}s wall-clock (zero external crates).",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> ExitCode {
    match run_all() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::FAILURE
        }
    }
}
