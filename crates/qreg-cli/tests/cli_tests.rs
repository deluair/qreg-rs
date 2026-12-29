use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use qreg_core::error::{QregError, QregResult};
use qreg_core::io::JsonValue;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn temp_file(name: &str, ext: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("qreg_cli_test_{pid}_{id}_{name}.{ext}"))
}

fn run_qreg(args: &[&str]) -> QregResult<Output> {
    let bin = env!("CARGO_BIN_EXE_qreg");
    Command::new(bin)
        .args(args)
        .output()
        .map_err(|e| QregError::IoError {
            message: format!("failed to execute qreg binary: {e}"),
        })
}

fn json_field<'a>(val: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    match val {
        JsonValue::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn json_number(val: &JsonValue, key: &str) -> Option<f64> {
    match json_field(val, key)? {
        JsonValue::Number(x) => Some(*x),
        _ => None,
    }
}

fn json_bool(val: &JsonValue, key: &str) -> Option<bool> {
    match json_field(val, key)? {
        JsonValue::Bool(b) => Some(*b),
        _ => None,
    }
}

fn json_str<'a>(val: &'a JsonValue, key: &str) -> Option<&'a str> {
    match json_field(val, key)? {
        JsonValue::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn json_array<'a>(val: &'a JsonValue, key: &str) -> Option<&'a [JsonValue]> {
    match json_field(val, key)? {
        JsonValue::Array(items) => Some(items.as_slice()),
        _ => None,
    }
}

#[test]
fn cli_help_and_version_exit_zero() -> QregResult<()> {
    for args in [&[][..], &["help"][..], &["--help"][..], &["-h"][..]] {
        let out = run_qreg(args)?;
        assert!(out.status.success(), "expected exit 0 for {args:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("USAGE:"));
        assert!(stdout.contains("estimate"));
        assert!(stdout.contains("parity"));
        assert!(stdout.contains("bench"));
        assert!(stdout.contains("demo"));
    }

    for args in [&["version"][..], &["--version"][..], &["-V"][..]] {
        let out = run_qreg(args)?;
        assert!(out.status.success(), "expected exit 0 for {args:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("qreg "));
        assert!(stdout.contains("19 quantiles"));
    }
    Ok(())
}

#[test]
fn cli_demo_runs_and_prints_summary() -> QregResult<()> {
    let out = run_qreg(&["demo", "--n", "300", "--threads=2"])?;
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("qreg-rs Demo:"));
    assert!(stdout.contains("N = 300, p = 10, G = 50 clusters, K = 19 quantiles"));
    assert!(stdout.contains("Median check loss ="));
    assert!(stdout.contains("CFM (2013) Union vs Non-Union Decomposition"));
    Ok(())
}

#[test]
fn cli_dgp_and_estimate_single_and_process() -> QregResult<()> {
    let csv_path = temp_file("dgp", "csv");
    let out_single = temp_file("est_single", "json");
    let out_proc = temp_file("est_proc", "json");

    let csv_str = csv_path.to_string_lossy().to_string();
    let single_str = out_single.to_string_lossy().to_string();
    let proc_str = out_proc.to_string_lossy().to_string();

    // 1. Generate synthetic panel CSV
    let dgp_out = run_qreg(&[
        "dgp",
        "--output",
        &csv_str,
        "--n",
        "240",
        "--clusters",
        "8",
        "--seed",
        "123",
    ])?;
    assert!(
        dgp_out.status.success(),
        "dgp failed: {}",
        String::from_utf8_lossy(&dgp_out.stderr)
    );
    let dgp_json = JsonValue::parse(String::from_utf8_lossy(&dgp_out.stdout).trim())?;
    assert_eq!(json_str(&dgp_json, "command"), Some("dgp"));
    assert_eq!(json_number(&dgp_json, "n_obs"), Some(240.0));
    assert_eq!(json_number(&dgp_json, "n_params"), Some(10.0));
    assert_eq!(json_number(&dgp_json, "n_clusters"), Some(8.0));

    // 2. Single-tau estimate
    let est1 = run_qreg(&[
        "estimate",
        "--input",
        &csv_str,
        "--output",
        &single_str,
        "--tau",
        "0.5",
        "--threads",
        "2",
    ])?;
    assert!(
        est1.status.success(),
        "estimate --tau 0.5 failed: {}",
        String::from_utf8_lossy(&est1.stderr)
    );
    let est1_json = JsonValue::parse(&fs::read_to_string(&out_single)?)?;
    assert_eq!(json_str(&est1_json, "command"), Some("estimate"));
    assert_eq!(json_number(&est1_json, "n_obs"), Some(240.0));
    assert_eq!(json_number(&est1_json, "n_clusters"), Some(8.0));
    assert_eq!(
        json_array(&est1_json, "estimates").map(<[JsonValue]>::len),
        Some(1)
    );
    assert!(json_number(&est1_json, "max_duality_gap").unwrap_or(1.0) < 1e-9);

    // 3. Multi-tau estimate with CFM bootstrap
    let est2 = run_qreg(&[
        "estimate",
        "--input",
        &csv_str,
        "--output",
        &proc_str,
        "--taus",
        "0.25,0.50,0.75",
        "--bootstrap-reps",
        "10",
        "--threads",
        "2",
        "--seed",
        "77",
    ])?;
    assert!(
        est2.status.success(),
        "estimate --taus failed: {}",
        String::from_utf8_lossy(&est2.stderr)
    );
    let est2_json = JsonValue::parse(&fs::read_to_string(&out_proc)?)?;
    assert_eq!(
        json_array(&est2_json, "estimates").map(<[JsonValue]>::len),
        Some(3)
    );
    let cf = json_field(&est2_json, "counterfactual").ok_or(QregError::InvalidParameter {
        name: "counterfactual",
        reason: "expected counterfactual field".to_string(),
    })?;
    let reps_done = json_number(cf, "bootstrap_reps_completed").unwrap_or(0.0);
    assert!(
        (2.0..=10.0).contains(&reps_done),
        "expected 2..=10 bootstrap reps completed, got {reps_done}"
    );

    let _ = fs::remove_file(&csv_path);
    let _ = fs::remove_file(&out_single);
    let _ = fs::remove_file(&out_proc);
    Ok(())
}

#[test]
fn cli_estimate_typed_csv_string_clusters_and_intercept() -> QregResult<()> {
    let csv_path = temp_file("typed", "csv");
    let mut rows = String::from("wage,edu,exp,state,grp\n");
    let states = ["TN", "CA", "NY", "TX"];
    for i in 0..80_usize {
        let edu = 10.0 + ((i % 7) as f64);
        let exp = 2.0 + ((i % 11) as f64);
        let st = states[i % states.len()];
        let grp = if i % 2 == 0 { "control" } else { "treated" };
        let g_num = if i % 2 == 0 { 0.0 } else { 0.25 };
        let wage = 1.5 + 0.08 * edu + 0.02 * exp + g_num + ((i % 5) as f64) * 0.03;
        rows.push_str(&format!("{wage:.5},{edu},{exp},{st},{grp}\n"));
    }
    fs::write(&csv_path, rows)?;

    let csv_str = csv_path.to_string_lossy().to_string();
    let out = run_qreg(&[
        "estimate",
        "--input",
        &csv_str,
        "--y-col",
        "wage",
        "--x-cols",
        "edu,exp",
        "--cluster-col",
        "state",
        "--group-col",
        "grp",
        "--add-intercept",
        "--taus",
        "0.25,0.50,0.75",
        "--threads",
        "1",
    ])?;
    let _ = fs::remove_file(&csv_path);

    assert!(
        out.status.success(),
        "typed estimate failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = JsonValue::parse(String::from_utf8_lossy(&out.stdout).trim())?;
    assert_eq!(json_number(&json, "n_obs"), Some(80.0));
    assert_eq!(json_number(&json, "n_params"), Some(3.0));
    assert_eq!(json_number(&json, "n_clusters"), Some(4.0));
    let x_names = json_array(&json, "x_names").ok_or(QregError::InvalidParameter {
        name: "x_names",
        reason: "expected x_names array".to_string(),
    })?;
    assert_eq!(x_names[0], JsonValue::String("intercept".to_string()));
    assert!(json_field(&json, "counterfactual").is_some());
    Ok(())
}

#[test]
fn cli_estimate_vcov_flag_emits_exact_covariance_matrices() -> QregResult<()> {
    let csv_path = temp_file("vcov_dgp", "csv");
    let csv_str = csv_path.to_string_lossy().to_string();

    let dgp_out = run_qreg(&[
        "dgp",
        "--output",
        &csv_str,
        "--n",
        "180",
        "--clusters",
        "10",
        "--seed",
        "321",
    ])?;
    assert!(dgp_out.status.success());

    // Without --vcov, covariance matrices are omitted
    let no_vcov = run_qreg(&[
        "estimate",
        "--input",
        &csv_str,
        "--tau",
        "0.5",
        "--threads",
        "1",
    ])?;
    assert!(no_vcov.status.success());
    let no_vcov_json = JsonValue::parse(String::from_utf8_lossy(&no_vcov.stdout).trim())?;
    let est_plain = &json_array(&no_vcov_json, "estimates").ok_or(QregError::InvalidParameter {
        name: "estimates",
        reason: "missing estimates".to_string(),
    })?[0];
    assert!(json_field(est_plain, "powell_hc_vcov").is_none());

    // With --vcov, full symmetric p x p covariance matrices are emitted with diag == se^2
    let with_vcov = run_qreg(&[
        "estimate",
        "--input",
        &csv_str,
        "--tau",
        "0.5",
        "--vcov",
        "--threads",
        "1",
    ])?;
    let _ = fs::remove_file(&csv_path);
    assert!(
        with_vcov.status.success(),
        "estimate --vcov failed: {}",
        String::from_utf8_lossy(&with_vcov.stderr)
    );
    let vcov_json = JsonValue::parse(String::from_utf8_lossy(&with_vcov.stdout).trim())?;
    let est = &json_array(&vcov_json, "estimates").ok_or(QregError::InvalidParameter {
        name: "estimates",
        reason: "missing estimates".to_string(),
    })?[0];

    for (se_key, vcov_key) in [
        ("powell_hc_se", "powell_hc_vcov"),
        ("powell_cluster_se", "powell_cluster_vcov"),
        ("iid_se", "iid_vcov"),
    ] {
        let ses = json_array(est, se_key).ok_or(QregError::InvalidParameter {
            name: "se",
            reason: format!("missing {se_key}"),
        })?;
        let rows = json_array(est, vcov_key).ok_or(QregError::InvalidParameter {
            name: "vcov",
            reason: format!("missing {vcov_key}"),
        })?;
        let p = ses.len();
        assert_eq!(rows.len(), p, "{vcov_key} row count mismatch");
        for i in 0..p {
            let JsonValue::Array(ref row_i) = rows[i] else {
                return Err(QregError::InvalidParameter {
                    name: "vcov",
                    reason: format!("{vcov_key} row {i} not an array"),
                });
            };
            assert_eq!(row_i.len(), p);
            let JsonValue::Number(se_i) = ses[i] else {
                return Err(QregError::InvalidParameter {
                    name: "se",
                    reason: "non-numeric SE".to_string(),
                });
            };
            let JsonValue::Number(var_ii) = row_i[i] else {
                return Err(QregError::InvalidParameter {
                    name: "vcov",
                    reason: "non-numeric variance".to_string(),
                });
            };
            assert!(
                (var_ii.sqrt() - se_i).abs() < 1e-12,
                "{vcov_key} diag[{i}] mismatch: sqrt({var_ii}) vs {se_i}"
            );
            for j in 0..p {
                let JsonValue::Array(ref row_j) = rows[j] else {
                    return Err(QregError::InvalidParameter {
                        name: "vcov",
                        reason: "row_j not array".to_string(),
                    });
                };
                if let (JsonValue::Number(vij), JsonValue::Number(vji)) = (&row_i[j], &row_j[i]) {
                    assert!(
                        (vij - vji).abs() < 1e-14,
                        "{vcov_key} not symmetric at ({i},{j})"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cli_parity_runs_and_writes_valid_report() -> QregResult<()> {
    let csv_path = temp_file("parity_in", "csv");
    let json_path = temp_file("parity_out", "json");
    let csv_str = csv_path.to_string_lossy().to_string();
    let json_str_path = json_path.to_string_lossy().to_string();

    let dgp_out = run_qreg(&[
        "dgp",
        "--output",
        &csv_str,
        "--n",
        "220",
        "--clusters",
        "10",
        "--seed",
        "456",
    ])?;
    assert!(dgp_out.status.success());

    let parity_out = run_qreg(&[
        "parity",
        "--input",
        &csv_str,
        "--output",
        &json_str_path,
        "--bootstrap-reps",
        "12",
        "--threads",
        "2",
    ])?;
    assert!(
        parity_out.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&parity_out.stderr)
    );

    let summary = JsonValue::parse(String::from_utf8_lossy(&parity_out.stdout).trim())?;
    assert_eq!(json_str(&summary, "command"), Some("parity"));
    assert_eq!(json_number(&summary, "n_quantiles"), Some(19.0));
    assert_eq!(json_bool(&summary, "all_kkt_converged"), Some(true));
    assert_eq!(
        json_number(&summary, "crossing_after_rearrangement"),
        Some(0.0)
    );

    let full = JsonValue::parse(&fs::read_to_string(&json_path)?)?;
    assert_eq!(
        json_array(&full, "quantiles").map(<[JsonValue]>::len),
        Some(19)
    );
    assert!(json_field(&full, "interquantile_90_10").is_some());
    assert!(json_field(&full, "wald_slope_equality_90_10").is_some());
    assert!(json_field(&full, "bootstrap_tau_050").is_some());
    assert!(json_field(&full, "counterfactual_cfm2013").is_some());

    let _ = fs::remove_file(&csv_path);
    let _ = fs::remove_file(&json_path);
    Ok(())
}

#[test]
fn cli_bench_runs_cold_and_warm_timings() -> QregResult<()> {
    let csv_path = temp_file("bench_in", "csv");
    let json_path = temp_file("bench_out", "json");
    let csv_str = csv_path.to_string_lossy().to_string();
    let json_str_path = json_path.to_string_lossy().to_string();

    let dgp_out = run_qreg(&[
        "dgp",
        "--output",
        &csv_str,
        "--n",
        "200",
        "--clusters",
        "8",
        "--seed",
        "789",
    ])?;
    assert!(dgp_out.status.success());

    let bench_out = run_qreg(&[
        "bench",
        "--input",
        &csv_str,
        "--output",
        &json_str_path,
        "--runs",
        "2",
        "--threads",
        "2",
        "--no-preprocess",
    ])?;
    assert!(
        bench_out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&bench_out.stderr)
    );

    let report = JsonValue::parse(&fs::read_to_string(&json_path)?)?;
    assert_eq!(json_str(&report, "command"), Some("bench"));
    assert_eq!(json_number(&report, "runs"), Some(2.0));
    assert_eq!(json_bool(&report, "preprocessing_enabled"), Some(false));
    assert_eq!(
        json_array(&report, "warm_runs_ms").map(<[JsonValue]>::len),
        Some(2)
    );
    assert!(json_number(&report, "median_ms").unwrap_or(0.0) > 0.0);
    assert_eq!(
        json_number(&report, "scale_ms_median"),
        json_number(&report, "median_ms")
    );
    let ts = json_field(&report, "threads_scaling").ok_or(QregError::InvalidParameter {
        name: "threads_scaling",
        reason: "missing threads_scaling object".to_string(),
    })?;
    assert!(json_number(ts, "threads_1_ms").unwrap_or(0.0) > 0.0);
    assert_eq!(json_number(ts, "threads_n"), Some(2.0));
    assert_eq!(
        json_number(ts, "threads_n_ms"),
        json_number(&report, "median_ms")
    );
    assert!(json_number(ts, "speedup_n_vs_1").unwrap_or(0.0) > 0.0);
    assert!(json_number(&report, "cold_end_to_end_ms").unwrap_or(0.0) > 0.0);
    assert!(json_number(&report, "max_duality_gap").unwrap_or(1.0) < 1e-9);

    let _ = fs::remove_file(&csv_path);
    let _ = fs::remove_file(&json_path);
    Ok(())
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() -> QregResult<()> {
    let csv_path = temp_file("invalid_in", "csv");
    fs::write(
        &csv_path,
        "y,x1,x2\n1.0,1.0,2.0\n2.0,2.0,3.0\n3.0,3.0,4.0\n4.0,4.0,5.0\n",
    )?;
    let csv_str = csv_path.to_string_lossy().to_string();

    let invalid_invocations: Vec<Vec<&str>> = vec![
        vec!["unknown_cmd"],
        vec!["estimate"],
        vec!["parity"],
        vec!["bench"],
        vec!["dgp"],
        vec!["estimate", "--input"],
        vec!["estimate", "--input", &csv_str, "--unknown-flag"],
        vec!["estimate", "--input", &csv_str, "--tau", "1.5"],
        vec!["estimate", "--input", &csv_str, "--tau", "0.0"],
        vec!["estimate", "--input", &csv_str, "--taus", "0.7,0.2"],
        vec!["estimate", "--input", &csv_str, "--tol", "-0.01"],
        vec![
            "estimate",
            "--input",
            "/nonexistent/path/does_not_exist.csv",
        ],
        vec!["parity", "--input", &csv_str, "--unknown-flag"],
        vec!["bench", "--input", &csv_str, "--runs", "0"],
        vec!["bench", "--input", &csv_str, "--unknown-flag"],
        vec!["demo", "--unknown-flag"],
        vec!["demo", "--n", "5"],
        vec![
            "dgp",
            "--output",
            "/tmp/unused_qreg_bad.csv",
            "--clusters",
            "1",
        ],
    ];

    for args in invalid_invocations {
        let out = run_qreg(&args)?;
        assert!(
            !out.status.success(),
            "expected non-zero exit code for invalid args {args:?}, got success"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected error message on stderr for {args:?}, got '{stderr}'"
        );
    }

    let _ = fs::remove_file(&csv_path);
    Ok(())
}
