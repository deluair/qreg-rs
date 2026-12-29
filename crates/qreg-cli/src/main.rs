//! Zero-dependency production CLI for `qreg-core`.
//!
//! Supports `estimate`, `parity`, `bench`, `demo`, and `dgp` subcommands using strictly
//! `std::env::args()` and `qreg_core::io::JsonValue` with zero external crates.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use qreg_core::counterfactual::{
    decompose_counterfactual, CounterfactualConfig, CounterfactualResult, DecompositionOrder,
    QuadratureRule,
};
use qreg_core::dgp::{generate_mincer_panel, MincerDgpConfig};
use qreg_core::error::{QregError, QregResult};
use qreg_core::inference::{
    bootstrap_quantile, iid_covariance, powell_covariance, wald_slope_equality_from_interquantile,
    wald_slope_equality_test, BandwidthRule, BootstrapConfig, BootstrapMethod, IidConfig,
    InferenceCache, InferenceResult, KernelType, PowellConfig, WaldTestResult, WildWeightType,
};
use qreg_core::io::{
    load_csv, load_csv_typed, write_csv, CsvCell, CsvTable, Dataset, JsonValue, TypedCsvTable,
};
use qreg_core::linalg::Matrix;
use qreg_core::process::{
    canonical_tau_grid, fit_quantile_process, interquantile_difference,
    rearrange_conditional_quantiles, validate_tau_grid, CrossingDiagnostics, InterquantileResult,
    ProcessConfig, QuantileProcessFit,
};
use qreg_core::solver::{fit_frisch_newton, fit_frisch_newton_preprocessed, SolverConfig};

const USAGE: &str = "\
qreg - Quantile Regression, Quantile Process & Counterfactual Decomposition (pure base Rust)

USAGE:
    qreg <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    estimate     Run quantile process, Powell/IID SEs, and optional CFM decomposition on CSV
    parity       Run exact parity verification suite on parity CSV and write JSON report
    bench        Run cold + warm end-to-end timing benchmark on CSV and write JSON report
    demo         Run self-contained synthetic Mincer wage example and print summary
    dgp          Generate deterministic CPS-style Mincer wage panel CSV
    help         Display this help message
    version      Display crate version

COMMON OPTIONS:
    --input <csv>            Input CSV path
    --output <json|csv>      Output file path (parent directories created if needed)
    --threads <N>            Worker thread count for std::thread::scope (default: auto)
    --y-col <name>           Response column name (auto-detected if omitted)
    --x-cols <c1,c2,...>     Comma-separated regressor columns (auto-detected if omitted)
    --weight-col <name>      Observation weight column name
    --cluster-col <name>     Cluster ID column name (integer or string)
    --group-col <name>       Binary group indicator column for CFM (2013) decomposition
    --add-intercept          Prepend constant 1.0 intercept if no constant column is present
    --no-preprocess          Disable Portnoy-Koenker (1997) globbing preprocessing
    --seed <u64>             Deterministic PRNG seed (default: 2026)

ESTIMATE OPTIONS:
    --tau <f64>              Estimate a single quantile tau in (0, 1)
    --taus <t1,t2,...>       Comma-separated quantile grid (default: 0.05..0.95)
    --tol <f64>              Interior-point tolerance (default: 1e-10)
    --bootstrap-reps <B>     Optional bootstrap draws (default: 0)
    --vcov                   Include full p x p covariance matrices in JSON output

PARITY OPTIONS:
    --bootstrap-reps <B>     Bootstrap replications at tau=0.50 (default: 200)

BENCH OPTIONS:
    --runs <R>               Number of warm timed runs after cold run (default: 3)

DGP OPTIONS:
    --n <N>                  Number of observations (default: 50000)
    --clusters <G>           Number of clusters (default: 50)
";

#[derive(Debug, Default)]
struct ColumnSpec {
    y_col: Option<String>,
    x_cols: Option<Vec<String>>,
    weight_col: Option<String>,
    cluster_col: Option<String>,
    group_col: Option<String>,
    add_intercept: bool,
}

#[derive(Debug)]
struct ArgParser {
    tokens: Vec<String>,
    idx: usize,
}

impl ArgParser {
    fn new(tokens: Vec<String>) -> Self {
        Self { tokens, idx: 0 }
    }

    fn next_flag(&mut self) -> Option<String> {
        let tok = self.tokens.get(self.idx)?.clone();
        self.idx += 1;
        Some(tok)
    }

    fn take_value(&mut self, flag: &str, inline: Option<&str>) -> QregResult<String> {
        if let Some(v) = inline {
            return Ok(v.to_string());
        }
        let val =
            self.tokens
                .get(self.idx)
                .cloned()
                .ok_or_else(|| QregError::InvalidParameter {
                    name: "cli",
                    reason: format!("missing value for option '{flag}'"),
                })?;
        self.idx += 1;
        Ok(val)
    }
}

fn split_flag(raw: &str) -> (&str, Option<&str>) {
    match raw.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (raw, None),
    }
}

fn parse_usize(flag: &str, s: &str) -> QregResult<usize> {
    s.parse::<usize>().map_err(|_| QregError::InvalidParameter {
        name: "cli",
        reason: format!("invalid integer for '{flag}': '{s}'"),
    })
}

fn parse_u64(flag: &str, s: &str) -> QregResult<u64> {
    s.parse::<u64>().map_err(|_| QregError::InvalidParameter {
        name: "cli",
        reason: format!("invalid unsigned integer for '{flag}': '{s}'"),
    })
}

fn parse_f64(flag: &str, s: &str) -> QregResult<f64> {
    let v = s.parse::<f64>().map_err(|_| QregError::InvalidParameter {
        name: "cli",
        reason: format!("invalid number for '{flag}': '{s}'"),
    })?;
    if !v.is_finite() {
        return Err(QregError::InvalidParameter {
            name: "cli",
            reason: format!("non-finite number for '{flag}': '{s}'"),
        });
    }
    Ok(v)
}

fn parse_csv_list(s: &str) -> QregResult<Vec<String>> {
    let items: Vec<String> = s
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(ToString::to_string)
        .collect();
    if items.is_empty() {
        return Err(QregError::InvalidParameter {
            name: "cli",
            reason: "comma-separated list cannot be empty".to_string(),
        });
    }
    Ok(items)
}

fn parse_tau_list(s: &str) -> QregResult<Vec<f64>> {
    let mut taus = Vec::new();
    for part in s.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        taus.push(parse_f64("--taus", trimmed)?);
    }
    validate_tau_grid(&taus)?;
    Ok(taus)
}

fn parse_common_flag(
    flag: &str,
    inline: Option<&str>,
    parser: &mut ArgParser,
    spec: &mut ColumnSpec,
) -> QregResult<bool> {
    match flag {
        "--y-col" => {
            spec.y_col = Some(parser.take_value(flag, inline)?);
            Ok(true)
        }
        "--x-cols" => {
            spec.x_cols = Some(parse_csv_list(&parser.take_value(flag, inline)?)?);
            Ok(true)
        }
        "--weight-col" => {
            spec.weight_col = Some(parser.take_value(flag, inline)?);
            Ok(true)
        }
        "--cluster-col" => {
            spec.cluster_col = Some(parser.take_value(flag, inline)?);
            Ok(true)
        }
        "--group-col" => {
            spec.group_col = Some(parser.take_value(flag, inline)?);
            Ok(true)
        }
        "--add-intercept" => {
            spec.add_intercept = true;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> QregResult<()> {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        print!("{USAGE}");
        return Ok(());
    };
    let rest: Vec<String> = args.collect();

    match cmd.as_str() {
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!(
                "qreg {} (grid={} quantiles, cpus={})",
                env!("CARGO_PKG_VERSION"),
                canonical_tau_grid().len(),
                default_threads()
            );
            Ok(())
        }
        "estimate" => cmd_estimate(rest),
        "parity" => cmd_parity(rest),
        "bench" => cmd_bench(rest),
        "demo" => cmd_demo(rest),
        "dgp" => cmd_dgp(rest),
        other => Err(QregError::InvalidParameter {
            name: "subcommand",
            reason: format!("unknown subcommand '{other}'; run 'qreg --help' for usage"),
        }),
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
}

fn require_input(path: Option<PathBuf>) -> QregResult<PathBuf> {
    path.ok_or_else(|| QregError::InvalidParameter {
        name: "input",
        reason: "missing required --input <csv> argument".to_string(),
    })
}

fn write_text_file(path: &Path, content: &str) -> QregResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, content)?;
    Ok(())
}

fn detect_special_col(headers: &[String], candidates: &[&str], excluded: &str) -> Option<String> {
    for h in headers {
        if h == excluded {
            continue;
        }
        let lower = h.to_ascii_lowercase();
        if candidates.contains(&lower.as_str()) {
            return Some(h.clone());
        }
    }
    None
}

fn detect_y_col(headers: &[String], skip: &[&str]) -> QregResult<String> {
    for preferred in &["log_wage", "y", "target", "outcome"] {
        if let Some(found) = headers
            .iter()
            .find(|h| h.eq_ignore_ascii_case(preferred) && !skip.contains(&h.as_str()))
        {
            return Ok(found.clone());
        }
    }
    let meta = [
        "id",
        "cluster",
        "cluster_id",
        "group",
        "group_id",
        "weight",
        "weights",
    ];
    for h in headers {
        let lower = h.to_ascii_lowercase();
        if !meta.contains(&lower.as_str()) && !skip.contains(&h.as_str()) {
            return Ok(h.clone());
        }
    }
    headers
        .first()
        .cloned()
        .ok_or_else(|| QregError::InvalidParameter {
            name: "csv",
            reason: "CSV file has no header columns".to_string(),
        })
}

fn is_numeric_column(table: &TypedCsvTable, col_idx: usize) -> bool {
    !table.rows.is_empty()
        && table
            .rows
            .iter()
            .all(|row| row.get(col_idx).and_then(CsvCell::as_f64).is_some())
}

fn is_valid_binary_group(table: &CsvTable, col_name: &str) -> bool {
    let Ok(vals) = table.column(col_name) else {
        return false;
    };
    let mut seen0 = false;
    let mut seen1 = false;
    for v in vals {
        if (v - 0.0).abs() <= 1e-9 {
            seen0 = true;
        } else if (v - 1.0).abs() <= 1e-9 {
            seen1 = true;
        } else {
            return false;
        }
    }
    seen0 && seen1
}

fn is_valid_binary_group_typed(table: &TypedCsvTable, col_name: &str) -> bool {
    let Some(idx) = table.column_index(col_name) else {
        return false;
    };
    let mut distinct: BTreeMap<String, usize> = BTreeMap::new();
    for row in &table.rows {
        let Some(cell) = row.get(idx) else {
            return false;
        };
        let key = match cell {
            CsvCell::Int(0) => "0".to_string(),
            CsvCell::Int(1) => "1".to_string(),
            CsvCell::Float(v) if (*v - 0.0).abs() <= 1e-9 => "0".to_string(),
            CsvCell::Float(v) if (*v - 1.0).abs() <= 1e-9 => "1".to_string(),
            CsvCell::Text(s) => s.clone(),
            _ => return false,
        };
        *distinct.entry(key).or_insert(0) += 1;
        if distinct.len() > 2 {
            return false;
        }
    }
    distinct.len() == 2
}

fn maybe_prepend_intercept(mut ds: Dataset, add_intercept: bool) -> QregResult<Dataset> {
    if !add_intercept {
        return Ok(ds);
    }
    let n = ds.n_obs();
    let p = ds.n_params();
    let data = ds.x.as_slice();
    let has_constant = (0..p).any(|j| {
        let first = data[j];
        first.abs() > 1e-12 && (1..n).all(|i| (data[i * p + j] - first).abs() <= 1e-12)
    });
    if has_constant {
        return Ok(ds);
    }
    let mut new_data = Vec::with_capacity(n * (p + 1));
    for i in 0..n {
        new_data.push(1.0);
        new_data.extend_from_slice(&data[i * p..(i + 1) * p]);
    }
    let mut new_names = Vec::with_capacity(p + 1);
    new_names.push("intercept".to_string());
    new_names.extend(ds.x_names);
    ds.x = Matrix::new(n, p + 1, new_data)?;
    ds.x_names = new_names;
    ds.validate()?;
    Ok(ds)
}

fn load_dataset(path: &Path, spec: &ColumnSpec) -> QregResult<Dataset> {
    let ds =
        match load_csv(path) {
            Ok(table) => {
                let y_col = match &spec.y_col {
                    Some(c) => c.clone(),
                    None => detect_y_col(&table.headers, &[])?,
                };
                let weight_col = spec
                    .weight_col
                    .clone()
                    .or_else(|| detect_special_col(&table.headers, &["weight", "weights"], &y_col));
                let cluster_col = spec.cluster_col.clone().or_else(|| {
                    detect_special_col(&table.headers, &["cluster", "cluster_id"], &y_col)
                });
                let group_col = spec.group_col.clone().or_else(|| {
                    let found = detect_special_col(&table.headers, &["group", "group_id"], &y_col)?;
                    if is_valid_binary_group(&table, &found) {
                        Some(found)
                    } else {
                        None
                    }
                });
                let x_cols = match &spec.x_cols {
                    Some(cols) => cols.clone(),
                    None => {
                        let mut cols = Vec::new();
                        for h in &table.headers {
                            if h == &y_col
                                || weight_col.as_deref() == Some(h.as_str())
                                || cluster_col.as_deref() == Some(h.as_str())
                                || group_col.as_deref() == Some(h.as_str())
                            {
                                continue;
                            }
                            cols.push(h.clone());
                        }
                        cols
                    }
                };
                Dataset::from_csv_table(
                    &table,
                    &y_col,
                    &x_cols,
                    weight_col.as_deref(),
                    cluster_col.as_deref(),
                    group_col.as_deref(),
                )?
            }
            Err(QregError::CsvParseError { .. }) => {
                let typed = load_csv_typed(path)?;
                let y_col = match &spec.y_col {
                    Some(c) => c.clone(),
                    None => {
                        let non_num: Vec<&str> = typed
                            .headers
                            .iter()
                            .enumerate()
                            .filter(|(idx, _)| !is_numeric_column(&typed, *idx))
                            .map(|(_, h)| h.as_str())
                            .collect();
                        detect_y_col(&typed.headers, &non_num)?
                    }
                };
                let weight_col = spec.weight_col.clone().or_else(|| {
                    let c = detect_special_col(&typed.headers, &["weight", "weights"], &y_col)?;
                    let idx = typed.column_index(&c)?;
                    if is_numeric_column(&typed, idx) {
                        Some(c)
                    } else {
                        None
                    }
                });
                let cluster_col = spec.cluster_col.clone().or_else(|| {
                    detect_special_col(&typed.headers, &["cluster", "cluster_id"], &y_col)
                });
                let group_col = spec.group_col.clone().or_else(|| {
                    let c = detect_special_col(&typed.headers, &["group", "group_id"], &y_col)?;
                    if is_valid_binary_group_typed(&typed, &c) {
                        Some(c)
                    } else {
                        None
                    }
                });
                let x_cols = match &spec.x_cols {
                    Some(cols) => cols.clone(),
                    None => {
                        let mut cols = Vec::new();
                        for (idx, h) in typed.headers.iter().enumerate() {
                            if h == &y_col
                                || weight_col.as_deref() == Some(h.as_str())
                                || cluster_col.as_deref() == Some(h.as_str())
                                || group_col.as_deref() == Some(h.as_str())
                            {
                                continue;
                            }
                            if is_numeric_column(&typed, idx) {
                                cols.push(h.clone());
                            }
                        }
                        cols
                    }
                };
                Dataset::from_typed_csv_table(
                    &typed,
                    &y_col,
                    &x_cols,
                    weight_col.as_deref(),
                    cluster_col.as_deref(),
                    group_col.as_deref(),
                )?
            }
            Err(other) => return Err(other),
        };
    maybe_prepend_intercept(ds, spec.add_intercept)
}

struct SplitGroups {
    y0: Vec<f64>,
    x0: Matrix,
    w0: Option<Vec<f64>>,
    cl0: Option<Vec<usize>>,
    y1: Vec<f64>,
    x1: Matrix,
    w1: Option<Vec<f64>>,
    cl1: Option<Vec<usize>>,
    x_names_kept: Vec<String>,
}

fn count_distinct(ids: &[usize]) -> usize {
    let mut map: BTreeMap<usize, ()> = BTreeMap::new();
    for &id in ids {
        map.insert(id, ());
    }
    map.len()
}

fn split_dataset_for_cfm(ds: &Dataset) -> QregResult<Option<SplitGroups>> {
    let Some(ref grp) = ds.group else {
        return Ok(None);
    };
    let n = ds.n_obs();
    let p = ds.n_params();
    let x_data = ds.x.as_slice();

    let mut idx0 = Vec::new();
    let mut idx1 = Vec::new();
    for (i, &g) in grp.iter().enumerate() {
        if g == 0 {
            idx0.push(i);
        } else {
            idx1.push(i);
        }
    }
    if idx0.len() <= 2 || idx1.len() <= 2 {
        return Ok(None);
    }

    // Keep columns with non-zero within-group variance in BOTH groups, plus at most one
    // constant intercept column so within-group design matrices remain full column rank.
    let mut kept_cols = Vec::new();
    let mut kept_intercept = false;
    for j in 0..p {
        let f0 = x_data[idx0[0] * p + j];
        let f1 = x_data[idx1[0] * p + j];
        let const0 = idx0
            .iter()
            .all(|&i| (x_data[i * p + j] - f0).abs() <= 1e-12);
        let const1 = idx1
            .iter()
            .all(|&i| (x_data[i * p + j] - f1).abs() <= 1e-12);
        if const0 && const1 {
            if !kept_intercept && f0.abs() > 1e-12 && (f0 - f1).abs() <= 1e-12 {
                kept_cols.push(j);
                kept_intercept = true;
            }
        } else if !const0 && !const1 {
            kept_cols.push(j);
        }
    }
    let p_cf = kept_cols.len();
    if p_cf == 0 || idx0.len() <= p_cf || idx1.len() <= p_cf {
        return Ok(None);
    }

    let mut y0 = Vec::with_capacity(idx0.len());
    let mut x0_data = Vec::with_capacity(idx0.len() * p_cf);
    let mut w0 = ds.weights.as_ref().map(|_| Vec::with_capacity(idx0.len()));
    let mut cl0 = ds.clusters.as_ref().map(|_| Vec::with_capacity(idx0.len()));
    for &i in &idx0 {
        y0.push(ds.y[i]);
        let row = &x_data[i * p..(i + 1) * p];
        for &j in &kept_cols {
            x0_data.push(row[j]);
        }
        if let (Some(src), Some(dst)) = (&ds.weights, &mut w0) {
            dst.push(src[i]);
        }
        if let (Some(src), Some(dst)) = (&ds.clusters, &mut cl0) {
            dst.push(src[i]);
        }
    }

    let mut y1 = Vec::with_capacity(idx1.len());
    let mut x1_data = Vec::with_capacity(idx1.len() * p_cf);
    let mut w1 = ds.weights.as_ref().map(|_| Vec::with_capacity(idx1.len()));
    let mut cl1 = ds.clusters.as_ref().map(|_| Vec::with_capacity(idx1.len()));
    for &i in &idx1 {
        y1.push(ds.y[i]);
        let row = &x_data[i * p..(i + 1) * p];
        for &j in &kept_cols {
            x1_data.push(row[j]);
        }
        if let (Some(src), Some(dst)) = (&ds.weights, &mut w1) {
            dst.push(src[i]);
        }
        if let (Some(src), Some(dst)) = (&ds.clusters, &mut cl1) {
            dst.push(src[i]);
        }
    }

    // Only keep clusters for CFM bootstrap if both groups have >= 2 distinct clusters
    if let (Some(ref c0), Some(ref c1)) = (&cl0, &cl1) {
        if count_distinct(c0) < 2 || count_distinct(c1) < 2 {
            cl0 = None;
            cl1 = None;
        }
    }

    let x_names_kept = kept_cols.iter().map(|&j| ds.x_names[j].clone()).collect();
    let _ = n;
    Ok(Some(SplitGroups {
        y0,
        x0: Matrix::new(idx0.len(), p_cf, x0_data)?,
        w0,
        cl0,
        y1,
        x1: Matrix::new(idx1.len(), p_cf, x1_data)?,
        w1,
        cl1,
        x_names_kept,
    }))
}

fn find_tau_index(taus: &[f64], target: f64) -> Option<usize> {
    taus.iter().position(|&t| (t - target).abs() <= 1e-9)
}

fn closest_tau_index(taus: &[f64], target: f64) -> usize {
    let mut best_idx = 0_usize;
    let mut best_diff = f64::INFINITY;
    for (i, &t) in taus.iter().enumerate() {
        let d = (t - target).abs();
        if d < best_diff {
            best_diff = d;
            best_idx = i;
        }
    }
    best_idx
}

fn num_array(vals: &[f64]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Number(v)).collect())
}

fn num_matrix(mat: &Matrix) -> JsonValue {
    let p = mat.ncols();
    let data = mat.as_slice();
    let mut rows = Vec::with_capacity(mat.nrows());
    for i in 0..mat.nrows() {
        rows.push(num_array(&data[i * p..(i + 1) * p]));
    }
    JsonValue::Array(rows)
}

fn str_array(vals: &[String]) -> JsonValue {
    JsonValue::Array(vals.iter().cloned().map(JsonValue::String).collect())
}

fn json_crossing(cd: &CrossingDiagnostics) -> JsonValue {
    JsonValue::Object(vec![
        (
            "n_obs_with_crossing".to_string(),
            JsonValue::Number(cd.n_obs_with_crossing as f64),
        ),
        (
            "total_crossing_pairs".to_string(),
            JsonValue::Number(cd.total_crossing_pairs as f64),
        ),
        (
            "max_inversion_magnitude".to_string(),
            JsonValue::Number(cd.max_inversion_magnitude),
        ),
    ])
}

fn json_interquantile(iq: &InterquantileResult) -> JsonValue {
    JsonValue::Object(vec![
        ("tau_low".to_string(), JsonValue::Number(iq.tau_low)),
        ("tau_high".to_string(), JsonValue::Number(iq.tau_high)),
        ("diff".to_string(), num_array(&iq.diff)),
        ("std_errors".to_string(), num_array(&iq.std_errors)),
        ("t_stats".to_string(), num_array(&iq.t_stats)),
        ("p_values".to_string(), num_array(&iq.p_values)),
    ])
}

fn json_wald(w: &WaldTestResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            "num_restrictions".to_string(),
            JsonValue::Number(w.num_restrictions as f64),
        ),
        ("chi2_stat".to_string(), JsonValue::Number(w.chi2_stat)),
        ("chi2_pvalue".to_string(), JsonValue::Number(w.chi2_pvalue)),
        ("f_stat".to_string(), JsonValue::Number(w.f_stat)),
        (
            "denom_dof".to_string(),
            w.denom_dof.map_or(JsonValue::Null, JsonValue::Number),
        ),
        (
            "f_pvalue".to_string(),
            w.f_pvalue.map_or(JsonValue::Null, JsonValue::Number),
        ),
    ])
}

fn json_inference_brief(inf: &InferenceResult) -> JsonValue {
    let mut fields = vec![
        (
            "method".to_string(),
            JsonValue::String(inf.method_label.clone()),
        ),
        ("tau".to_string(), JsonValue::Number(inf.tau)),
        ("std_errors".to_string(), num_array(&inf.std_errors)),
        ("t_stats".to_string(), num_array(&inf.t_stats)),
        ("p_values".to_string(), num_array(&inf.p_values)),
        ("ci_lower".to_string(), num_array(&inf.ci_lower)),
        ("ci_upper".to_string(), num_array(&inf.ci_upper)),
        (
            "dof".to_string(),
            inf.dof.map_or(JsonValue::Null, JsonValue::Number),
        ),
    ];
    if let Some(bw) = inf.bandwidth {
        fields.push(("bandwidth".to_string(), JsonValue::Number(bw)));
    }
    if let Some(g) = inf.n_clusters {
        fields.push(("n_clusters".to_string(), JsonValue::Number(g as f64)));
    }
    JsonValue::Object(fields)
}

fn json_counterfactual(cf: &CounterfactualResult, x_names: &[String]) -> JsonValue {
    let mut tests_json = Vec::with_capacity(cf.tests.len());
    for t in &cf.tests {
        tests_json.push(JsonValue::Object(vec![
            (
                "component".to_string(),
                JsonValue::String(t.component.clone()),
            ),
            (
                "hypothesis".to_string(),
                JsonValue::String(t.hypothesis.clone()),
            ),
            ("ks_stat".to_string(), JsonValue::Number(t.ks_stat)),
            ("ks_pvalue".to_string(), JsonValue::Number(t.ks_pvalue)),
            ("cms_stat".to_string(), JsonValue::Number(t.cms_stat)),
            ("cms_pvalue".to_string(), JsonValue::Number(t.cms_pvalue)),
        ]));
    }
    let effect_json = |e: &qreg_core::EffectSeries| {
        let mut obj = vec![("point".to_string(), num_array(&e.point))];
        if !e.se_sd.is_empty() {
            obj.push(("se_sd".to_string(), num_array(&e.se_sd)));
            obj.push(("se_iqr".to_string(), num_array(&e.se_iqr)));
            obj.push(("pointwise_lower".to_string(), num_array(&e.pointwise_lower)));
            obj.push(("pointwise_upper".to_string(), num_array(&e.pointwise_upper)));
            obj.push(("uniform_lower".to_string(), num_array(&e.uniform_lower)));
            obj.push(("uniform_upper".to_string(), num_array(&e.uniform_upper)));
            obj.push((
                "uniform_crit".to_string(),
                JsonValue::Number(e.uniform_crit),
            ));
        }
        JsonValue::Object(obj)
    };
    JsonValue::Object(vec![
        (
            "n_group0".to_string(),
            JsonValue::Number(cf.n_group0 as f64),
        ),
        (
            "n_group1".to_string(),
            JsonValue::Number(cf.n_group1 as f64),
        ),
        ("covariates".to_string(), str_array(x_names)),
        ("eval_taus".to_string(), num_array(&cf.eval_taus)),
        ("total_effect".to_string(), effect_json(&cf.total_effect)),
        (
            "structure_effect".to_string(),
            effect_json(&cf.structure_effect),
        ),
        (
            "composition_effect".to_string(),
            effect_json(&cf.composition_effect),
        ),
        (
            "specification_error".to_string(),
            num_array(&cf.specification_error),
        ),
        (
            "bootstrap_reps_completed".to_string(),
            JsonValue::Number(cf.bootstrap_reps_completed as f64),
        ),
        ("tests".to_string(), JsonValue::Array(tests_json)),
    ])
}

fn summarize_residuals(pfit: &QuantileProcessFit) -> (f64, f64, f64, usize) {
    let mut max_gap = 0.0_f64;
    let mut max_primal = 0.0_f64;
    let mut max_dual = 0.0_f64;
    let mut preproc_count = 0_usize;
    for f in &pfit.fits {
        if f.duality_gap > max_gap {
            max_gap = f.duality_gap;
        }
        if f.primal_residual > max_primal {
            max_primal = f.primal_residual;
        }
        if f.dual_residual > max_dual {
            max_dual = f.dual_residual;
        }
        if f.used_preprocessing {
            preproc_count += 1;
        }
    }
    (max_gap, max_primal, max_dual, preproc_count)
}

struct QuantileSeSummary {
    hc_se: Vec<f64>,
    hc_cov: Option<Matrix>,
    cl_se: Option<Vec<f64>>,
    cl_cov: Option<Matrix>,
    bandwidth: f64,
    iid_se: Vec<f64>,
    iid_cov: Option<Matrix>,
}

struct PipelineOutput {
    pfit: QuantileProcessFit,
    ses: Vec<QuantileSeSummary>,
    iq_90_10: Option<InterquantileResult>,
    wald_90_10: Option<WaldTestResult>,
    cf_res: Option<(CounterfactualResult, Vec<String>)>,
    process_ms: f64,
    inference_ms: f64,
    counterfactual_ms: f64,
}

fn run_estimation_pipeline(
    ds: &Dataset,
    taus: &[f64],
    solver: SolverConfig,
    threads: usize,
    cf_bootstrap_reps: usize,
    seed: u64,
    include_vcov: bool,
) -> QregResult<PipelineOutput> {
    let t_proc = Instant::now();
    let proc_cfg = ProcessConfig {
        taus: taus.to_vec(),
        solver: solver.clone(),
        n_threads: Some(threads),
        compute_crossing_diagnostics: taus.len() >= 2,
    };
    let pfit = fit_quantile_process(&ds.y, &ds.x, ds.weights.as_deref(), &proc_cfg)?;
    let process_ms = t_proc.elapsed().as_secs_f64() * 1e3;

    let t_inf = Instant::now();
    let powell_cfg = PowellConfig {
        cluster_ids: ds.clusters.clone(),
        ..PowellConfig::default()
    };
    let iid_cfg = IidConfig::default();
    let inf_cache = InferenceCache::new(&ds.x, ds.weights.as_deref(), ds.clusters.as_deref())?;
    let k_len = pfit.fits.len();
    let se_threads = threads.max(1).min(k_len.max(1));

    let compute_one_se = |fit: &qreg_core::QregFit| -> QregResult<QuantileSeSummary> {
        let (hc, cl_opt) =
            inf_cache.powell_hc_and_cluster(fit, &ds.x, ds.weights.as_deref(), &powell_cfg)?;
        let (cl_se, cl_cov) = match cl_opt {
            Some(cl) => {
                let cov = include_vcov.then_some(cl.cov_matrix);
                (Some(cl.std_errors), cov)
            }
            None => (None, None),
        };
        let iid = inf_cache.iid_covariance_cached(fit, &ds.x, ds.weights.as_deref(), &iid_cfg)?;
        Ok(QuantileSeSummary {
            hc_se: hc.std_errors,
            hc_cov: include_vcov.then_some(hc.cov_matrix),
            cl_se,
            cl_cov,
            bandwidth: hc.bandwidth.unwrap_or(0.0),
            iid_se: iid.std_errors,
            iid_cov: include_vcov.then_some(iid.cov_matrix),
        })
    };

    let ses = if se_threads <= 1 {
        let mut out = Vec::with_capacity(k_len);
        for fit in &pfit.fits {
            out.push(compute_one_se(fit)?);
        }
        out
    } else {
        let next_idx = AtomicUsize::new(0);
        let mut slots: Vec<Option<QregResult<QuantileSeSummary>>> =
            (0..k_len).map(|_| None).collect();
        let fits_ref = &pfit.fits;
        let worker_outputs = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(se_threads);
            for _ in 0..se_threads {
                let next_ref = &next_idx;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= k_len {
                            break;
                        }
                        local.push((idx, compute_one_se(&fits_ref[idx])));
                    }
                    local
                }));
            }
            let mut all = Vec::with_capacity(se_threads);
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
        let mut out = Vec::with_capacity(k_len);
        for slot in slots {
            let res = slot.ok_or_else(|| QregError::InvalidParameter {
                name: "inference",
                reason: "missing worker SE slot".to_string(),
            })?;
            out.push(res?);
        }
        out
    };

    let n_clusters_opt = ds.clusters.as_ref().map(|c| count_distinct(c));
    let (iq_90_10, wald_90_10) = match (find_tau_index(taus, 0.10), find_tau_index(taus, 0.90)) {
        (Some(i10), Some(i90)) => {
            let iq = interquantile_difference(
                &pfit.fits[i10],
                &pfit.fits[i90],
                &ds.x,
                ds.weights.as_deref(),
                &powell_cfg,
            )?;
            let wald = match wald_slope_equality_from_interquantile(
                &iq,
                ds.n_obs(),
                n_clusters_opt,
                powell_cfg.small_sample_dof,
                true,
            ) {
                Ok(w) => Some(w),
                // Joint cluster Wald test of q = p - 1 restrictions is mathematically rank-deficient
                // whenever G - 1 < q; omit cleanly rather than aborting estimation/bench.
                Err(QregError::SingularMatrix { .. }) => None,
                Err(e) => return Err(e),
            };
            (Some(iq), wald)
        }
        _ => (None, None),
    };
    let inference_ms = t_inf.elapsed().as_secs_f64() * 1e3;

    let t_cf = Instant::now();
    let cf_res = if let Some(split) = split_dataset_for_cfm(ds)? {
        let cf_cfg = CounterfactualConfig {
            eval_taus: taus.to_vec(),
            reg_taus: taus.to_vec(),
            order: DecompositionOrder::ReferenceGroup0,
            quadrature: QuadratureRule::Equal,
            solver,
            n_threads: Some(threads),
            bootstrap_reps: cf_bootstrap_reps,
            bootstrap_seed: seed,
            alpha: 0.05,
            use_iqr_scale: true,
        };
        let cf = decompose_counterfactual(
            &split.y0,
            &split.x0,
            split.w0.as_deref(),
            split.cl0.as_deref(),
            &split.y1,
            &split.x1,
            split.w1.as_deref(),
            split.cl1.as_deref(),
            &cf_cfg,
        )?;
        Some((cf, split.x_names_kept))
    } else {
        None
    };
    let counterfactual_ms = t_cf.elapsed().as_secs_f64() * 1e3;

    Ok(PipelineOutput {
        pfit,
        ses,
        iq_90_10,
        wald_90_10,
        cf_res,
        process_ms,
        inference_ms,
        counterfactual_ms,
    })
}

fn cmd_estimate(args: Vec<String>) -> QregResult<()> {
    let mut parser = ArgParser::new(args);
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut threads: Option<usize> = None;
    let mut taus: Option<Vec<f64>> = None;
    let mut tol = 1e-10_f64;
    let mut use_preprocessing = true;
    let mut include_vcov = false;
    let mut bootstrap_reps = 0_usize;
    let mut seed = 2026_u64;
    let mut spec = ColumnSpec::default();

    while let Some(raw) = parser.next_flag() {
        let (flag, inline) = split_flag(&raw);
        if parse_common_flag(flag, inline, &mut parser, &mut spec)? {
            continue;
        }
        match flag {
            "--input" => input = Some(PathBuf::from(parser.take_value(flag, inline)?)),
            "--output" => output = Some(PathBuf::from(parser.take_value(flag, inline)?)),
            "--threads" => threads = Some(parse_usize(flag, &parser.take_value(flag, inline)?)?),
            "--tau" => {
                let t = parse_f64(flag, &parser.take_value(flag, inline)?)?;
                validate_tau_grid(&[t])?;
                taus = Some(vec![t]);
            }
            "--taus" => taus = Some(parse_tau_list(&parser.take_value(flag, inline)?)?),
            "--tol" => tol = parse_f64(flag, &parser.take_value(flag, inline)?)?,
            "--bootstrap-reps" => {
                bootstrap_reps = parse_usize(flag, &parser.take_value(flag, inline)?)?
            }
            "--seed" => seed = parse_u64(flag, &parser.take_value(flag, inline)?)?,
            "--no-preprocess" => use_preprocessing = false,
            "--vcov" => include_vcov = true,
            other => {
                return Err(QregError::InvalidParameter {
                    name: "cli",
                    reason: format!("unknown option '{other}' for 'estimate'"),
                })
            }
        }
    }

    let input_path = require_input(input)?;
    let n_threads = threads.unwrap_or_else(default_threads).max(1);
    let tau_grid = taus.unwrap_or_else(canonical_tau_grid);
    let solver = SolverConfig {
        tol,
        use_preprocessing,
        ..SolverConfig::default()
    };
    solver.validate()?;

    let t_total = Instant::now();
    let t_load = Instant::now();
    let ds = load_dataset(&input_path, &spec)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let t_est = Instant::now();
    let PipelineOutput {
        pfit,
        ses,
        iq_90_10: iq,
        wald_90_10: wald,
        cf_res: cf_opt,
        process_ms,
        inference_ms,
        counterfactual_ms,
    } = run_estimation_pipeline(
        &ds,
        &tau_grid,
        solver.clone(),
        n_threads,
        bootstrap_reps,
        seed,
        include_vcov,
    )?;
    let elapsed_ms = t_est.elapsed().as_secs_f64() * 1e3;
    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;

    let (max_gap, max_primal, max_dual, preproc_count) = summarize_residuals(&pfit);
    let n_clusters = ds.clusters.as_ref().map(|c| count_distinct(c));

    let mut est_json = Vec::with_capacity(pfit.fits.len());
    for (fit, se) in pfit.fits.iter().zip(ses.iter()) {
        let mut fields = vec![
            ("tau".to_string(), JsonValue::Number(fit.tau)),
            ("coefficients".to_string(), num_array(&fit.coefficients)),
            ("powell_hc_se".to_string(), num_array(&se.hc_se)),
            (
                "powell_cluster_se".to_string(),
                se.cl_se.as_ref().map_or(JsonValue::Null, |v| num_array(v)),
            ),
            (
                "powell_bandwidth".to_string(),
                JsonValue::Number(se.bandwidth),
            ),
            ("iid_se".to_string(), num_array(&se.iid_se)),
            ("check_loss".to_string(), JsonValue::Number(fit.check_loss)),
            (
                "null_check_loss".to_string(),
                JsonValue::Number(fit.null_check_loss),
            ),
            ("pseudo_r1".to_string(), JsonValue::Number(fit.pseudo_r1)),
            (
                "iterations".to_string(),
                JsonValue::Number(fit.iterations as f64),
            ),
            (
                "duality_gap".to_string(),
                JsonValue::Number(fit.duality_gap),
            ),
            (
                "primal_residual".to_string(),
                JsonValue::Number(fit.primal_residual),
            ),
            (
                "dual_residual".to_string(),
                JsonValue::Number(fit.dual_residual),
            ),
            (
                "used_preprocessing".to_string(),
                JsonValue::Bool(fit.used_preprocessing),
            ),
            (
                "glob_fixup_rounds".to_string(),
                JsonValue::Number(fit.glob_fixup_rounds as f64),
            ),
        ];
        if include_vcov {
            fields.push((
                "powell_hc_vcov".to_string(),
                se.hc_cov.as_ref().map_or(JsonValue::Null, num_matrix),
            ));
            fields.push((
                "powell_cluster_vcov".to_string(),
                se.cl_cov.as_ref().map_or(JsonValue::Null, num_matrix),
            ));
            fields.push((
                "iid_vcov".to_string(),
                se.iid_cov.as_ref().map_or(JsonValue::Null, num_matrix),
            ));
        }
        est_json.push(JsonValue::Object(fields));
    }

    let mut root = vec![
        (
            "command".to_string(),
            JsonValue::String("estimate".to_string()),
        ),
        (
            "method".to_string(),
            JsonValue::String("frisch_newton_mehrotra_qreg".to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        ("n_obs".to_string(), JsonValue::Number(ds.n_obs() as f64)),
        (
            "n_params".to_string(),
            JsonValue::Number(ds.n_params() as f64),
        ),
        (
            "n_clusters".to_string(),
            n_clusters.map_or(JsonValue::Null, |g| JsonValue::Number(g as f64)),
        ),
        ("threads".to_string(), JsonValue::Number(n_threads as f64)),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        ("process_ms".to_string(), JsonValue::Number(process_ms)),
        ("inference_ms".to_string(), JsonValue::Number(inference_ms)),
        (
            "counterfactual_ms".to_string(),
            JsonValue::Number(counterfactual_ms),
        ),
        ("load_ms".to_string(), JsonValue::Number(load_ms)),
        ("total_ms".to_string(), JsonValue::Number(total_ms)),
        (
            "preprocess_used_count".to_string(),
            JsonValue::Number(preproc_count as f64),
        ),
        ("max_duality_gap".to_string(), JsonValue::Number(max_gap)),
        (
            "max_primal_residual".to_string(),
            JsonValue::Number(max_primal),
        ),
        ("max_dual_residual".to_string(), JsonValue::Number(max_dual)),
        ("y_name".to_string(), JsonValue::String(ds.y_name.clone())),
        ("x_names".to_string(), str_array(&ds.x_names)),
        ("taus".to_string(), num_array(&tau_grid)),
        (
            "crossing_diagnostics".to_string(),
            json_crossing(&pfit.crossing_diagnostics),
        ),
        ("estimates".to_string(), JsonValue::Array(est_json)),
    ];
    if let Some(ref iq_val) = iq {
        root.push((
            "interquantile_90_10".to_string(),
            json_interquantile(iq_val),
        ));
    }
    if let Some(ref w_val) = wald {
        root.push(("wald_slope_equality_90_10".to_string(), json_wald(w_val)));
    }
    if let Some((ref cf, ref names)) = cf_opt {
        root.push(("counterfactual".to_string(), json_counterfactual(cf, names)));
    }

    let doc = JsonValue::Object(root);
    if let Some(ref out_path) = output {
        write_text_file(out_path, &doc.to_json_pretty())?;
    }
    println!("{}", doc.to_json_compact());
    Ok(())
}

fn compute_crossing_from_matrix(m: &Matrix) -> CrossingDiagnostics {
    let n = m.nrows();
    let k_len = m.ncols();
    let data = m.as_slice();
    let mut n_obs_with_crossing = 0_usize;
    let mut total_crossing_pairs = 0_usize;
    let mut max_inv = 0.0_f64;
    for i in 0..n {
        let row = &data[i * k_len..(i + 1) * k_len];
        let mut crossed = false;
        for k in 0..(k_len.saturating_sub(1)) {
            let inv = row[k] - row[k + 1];
            if inv > 1e-12 {
                crossed = true;
                total_crossing_pairs += 1;
                if inv > max_inv {
                    max_inv = inv;
                }
            }
        }
        if crossed {
            n_obs_with_crossing += 1;
        }
    }
    CrossingDiagnostics {
        n_obs_with_crossing,
        total_crossing_pairs,
        max_inversion_magnitude: max_inv,
    }
}

fn cmd_parity(args: Vec<String>) -> QregResult<()> {
    let mut parser = ArgParser::new(args);
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut threads: Option<usize> = None;
    let mut bootstrap_reps = 200_usize;
    let mut seed = 2026_u64;
    let mut spec = ColumnSpec::default();

    while let Some(raw) = parser.next_flag() {
        let (flag, inline) = split_flag(&raw);
        if parse_common_flag(flag, inline, &mut parser, &mut spec)? {
            continue;
        }
        match flag {
            "--input" => input = Some(PathBuf::from(parser.take_value(flag, inline)?)),
            "--output" => output = Some(PathBuf::from(parser.take_value(flag, inline)?)),
            "--threads" => threads = Some(parse_usize(flag, &parser.take_value(flag, inline)?)?),
            "--bootstrap-reps" => {
                bootstrap_reps = parse_usize(flag, &parser.take_value(flag, inline)?)?
            }
            "--seed" => seed = parse_u64(flag, &parser.take_value(flag, inline)?)?,
            other => {
                return Err(QregError::InvalidParameter {
                    name: "cli",
                    reason: format!("unknown option '{other}' for 'parity'"),
                })
            }
        }
    }

    let input_path = require_input(input)?;
    let n_threads = threads.unwrap_or_else(default_threads).max(1);
    let taus = canonical_tau_grid();

    let t_start = Instant::now();
    let ds = load_dataset(&input_path, &spec)?;
    let solver = SolverConfig {
        tol: 1e-12,
        use_preprocessing: false,
        ..SolverConfig::default()
    };
    let proc_cfg = ProcessConfig {
        taus: taus.clone(),
        solver: solver.clone(),
        n_threads: Some(n_threads),
        compute_crossing_diagnostics: true,
    };
    let pfit = fit_quantile_process(&ds.y, &ds.x, ds.weights.as_deref(), &proc_cfg)?;
    let (max_gap, max_primal, max_dual, _) = summarize_residuals(&pfit);
    let n_clusters = ds.clusters.as_ref().map(|c| count_distinct(c));

    // Per-quantile coefficients, check loss, IID SEs, and Powell SEs across kernels & DOF conventions
    let mut quantiles_json = Vec::with_capacity(pfit.fits.len());
    let iid_asymp_cfg = IidConfig {
        small_sample_dof: false,
        ..IidConfig::default()
    };
    let iid_dof_cfg = IidConfig::default();
    let powell_g_asymp = PowellConfig {
        kernel: KernelType::Gaussian,
        bandwidth_rule: BandwidthRule::HallSheather,
        small_sample_dof: false,
        ..PowellConfig::default()
    };
    let powell_g_dof = PowellConfig {
        kernel: KernelType::Gaussian,
        bandwidth_rule: BandwidthRule::HallSheather,
        small_sample_dof: true,
        ..PowellConfig::default()
    };
    let powell_e_dof = PowellConfig {
        kernel: KernelType::Epanechnikov,
        bandwidth_rule: BandwidthRule::HallSheather,
        small_sample_dof: true,
        ..PowellConfig::default()
    };
    let powell_u_dof = PowellConfig {
        kernel: KernelType::Uniform,
        bandwidth_rule: BandwidthRule::HallSheather,
        small_sample_dof: true,
        ..PowellConfig::default()
    };
    let powell_cl_asymp = ds.clusters.as_ref().map(|cl| PowellConfig {
        kernel: KernelType::Gaussian,
        bandwidth_rule: BandwidthRule::HallSheather,
        small_sample_dof: false,
        cluster_ids: Some(cl.clone()),
        ..PowellConfig::default()
    });
    let powell_cl_dof = ds.clusters.as_ref().map(|cl| PowellConfig {
        kernel: KernelType::Gaussian,
        bandwidth_rule: BandwidthRule::HallSheather,
        small_sample_dof: true,
        cluster_ids: Some(cl.clone()),
        ..PowellConfig::default()
    });

    for fit in &pfit.fits {
        let iid_a = iid_covariance(fit, &ds.x, ds.weights.as_deref(), &iid_asymp_cfg)?;
        let iid_d = iid_covariance(fit, &ds.x, ds.weights.as_deref(), &iid_dof_cfg)?;
        let pg_a = powell_covariance(fit, &ds.x, ds.weights.as_deref(), &powell_g_asymp)?;
        let pg_d = powell_covariance(fit, &ds.x, ds.weights.as_deref(), &powell_g_dof)?;
        let pe_d = powell_covariance(fit, &ds.x, ds.weights.as_deref(), &powell_e_dof)?;
        let pu_d = powell_covariance(fit, &ds.x, ds.weights.as_deref(), &powell_u_dof)?;
        let pcl_a = match &powell_cl_asymp {
            Some(c) => Some(powell_covariance(fit, &ds.x, ds.weights.as_deref(), c)?.std_errors),
            None => None,
        };
        let pcl_d = match &powell_cl_dof {
            Some(c) => Some(powell_covariance(fit, &ds.x, ds.weights.as_deref(), c)?.std_errors),
            None => None,
        };

        quantiles_json.push(JsonValue::Object(vec![
            ("tau".to_string(), JsonValue::Number(fit.tau)),
            ("coefficients".to_string(), num_array(&fit.coefficients)),
            ("check_loss".to_string(), JsonValue::Number(fit.check_loss)),
            (
                "null_check_loss".to_string(),
                JsonValue::Number(fit.null_check_loss),
            ),
            ("pseudo_r1".to_string(), JsonValue::Number(fit.pseudo_r1)),
            (
                "iterations".to_string(),
                JsonValue::Number(fit.iterations as f64),
            ),
            (
                "duality_gap".to_string(),
                JsonValue::Number(fit.duality_gap),
            ),
            (
                "primal_residual".to_string(),
                JsonValue::Number(fit.primal_residual),
            ),
            (
                "dual_residual".to_string(),
                JsonValue::Number(fit.dual_residual),
            ),
            ("iid_se_asymp".to_string(), num_array(&iid_a.std_errors)),
            ("iid_se_dof".to_string(), num_array(&iid_d.std_errors)),
            (
                "powell_gaussian_hs_bandwidth".to_string(),
                JsonValue::Number(pg_a.bandwidth.unwrap_or(0.0)),
            ),
            (
                "powell_gaussian_hs_se_asymp".to_string(),
                num_array(&pg_a.std_errors),
            ),
            (
                "powell_gaussian_hs_se_dof".to_string(),
                num_array(&pg_d.std_errors),
            ),
            (
                "powell_epan_hs_se_dof".to_string(),
                num_array(&pe_d.std_errors),
            ),
            (
                "powell_uniform_hs_se_dof".to_string(),
                num_array(&pu_d.std_errors),
            ),
            (
                "powell_cluster_gaussian_hs_se_asymp".to_string(),
                pcl_a.as_ref().map_or(JsonValue::Null, |v| num_array(v)),
            ),
            (
                "powell_cluster_gaussian_hs_se_dof".to_string(),
                pcl_d.as_ref().map_or(JsonValue::Null, |v| num_array(v)),
            ),
        ]));
    }

    // Optional direct-vs-preprocessed exact parity check when n >= 4000
    let preproc_check = if ds.n_obs() >= 4_000 {
        let p_cfg = SolverConfig {
            tol: 1e-10,
            use_preprocessing: true,
            preprocessing_min_n: 4_000,
            ..SolverConfig::default()
        };
        let mut max_coef_diff = 0.0_f64;
        let mut max_loss_diff = 0.0_f64;
        for &tau in &[0.10, 0.50, 0.90] {
            let direct = fit_frisch_newton(&ds.y, &ds.x, tau, ds.weights.as_deref(), None, &p_cfg)?;
            let pre =
                fit_frisch_newton_preprocessed(&ds.y, &ds.x, tau, ds.weights.as_deref(), &p_cfg)?;
            for j in 0..ds.n_params() {
                let d = (direct.coefficients[j] - pre.coefficients[j]).abs();
                if d > max_coef_diff {
                    max_coef_diff = d;
                }
            }
            let ld = (direct.check_loss - pre.check_loss).abs();
            if ld > max_loss_diff {
                max_loss_diff = ld;
            }
        }
        JsonValue::Object(vec![
            (
                "max_coef_diff".to_string(),
                JsonValue::Number(max_coef_diff),
            ),
            (
                "max_loss_diff".to_string(),
                JsonValue::Number(max_loss_diff),
            ),
        ])
    } else {
        JsonValue::Null
    };

    // Interquantile 0.90 - 0.10 and joint Wald slope equality test
    let i10 = closest_tau_index(&taus, 0.10);
    let i50 = closest_tau_index(&taus, 0.50);
    let i90 = closest_tau_index(&taus, 0.90);
    let iq_cfg = powell_cl_dof.as_ref().unwrap_or(&powell_g_dof);
    let iq_res = interquantile_difference(
        &pfit.fits[i10],
        &pfit.fits[i90],
        &ds.x,
        ds.weights.as_deref(),
        iq_cfg,
    )?;
    let wald_res = match wald_slope_equality_test(
        &pfit.fits[i10],
        &pfit.fits[i90],
        &ds.x,
        ds.weights.as_deref(),
        iq_cfg,
        true,
    ) {
        Ok(w) => Some(w),
        Err(QregError::SingularMatrix { .. }) => None,
        Err(e) => return Err(e),
    };

    // Monotone rearrangement verification across n x K conditional quantile grid
    let n = ds.n_obs();
    let k_len = pfit.fits.len();
    let mut grid_data = vec![0.0_f64; n * k_len];
    for k in 0..k_len {
        let fv = &pfit.fits[k].fitted_values;
        for i in 0..n {
            grid_data[i * k_len + k] = fv[i];
        }
    }
    let grid_mat = Matrix::new(n, k_len, grid_data)?;
    let rearranged = rearrange_conditional_quantiles(&grid_mat)?;
    let crossing_after = compute_crossing_from_matrix(&rearranged);

    // Bootstrap SE suite at tau = 0.50
    let mut boot_entries = Vec::new();
    if bootstrap_reps >= 2 {
        let b_solver = SolverConfig {
            tol: 1e-9,
            use_preprocessing: false,
            ..SolverConfig::default()
        };
        let fit50 = &pfit.fits[i50];
        let b_xy = bootstrap_quantile(
            fit50,
            &ds.y,
            &ds.x,
            ds.weights.as_deref(),
            None,
            &BootstrapConfig {
                method: BootstrapMethod::PairedXy,
                n_reps: bootstrap_reps,
                seed,
                n_threads: Some(n_threads),
                solver: b_solver.clone(),
                ..BootstrapConfig::default()
            },
        )?;
        boot_entries.push(("paired_xy".to_string(), json_inference_brief(&b_xy)));

        let b_fhh = bootstrap_quantile(
            fit50,
            &ds.y,
            &ds.x,
            ds.weights.as_deref(),
            None,
            &BootstrapConfig {
                method: BootstrapMethod::WildFengHeHu,
                n_reps: bootstrap_reps,
                seed: seed.wrapping_add(1),
                n_threads: Some(n_threads),
                solver: b_solver.clone(),
                ..BootstrapConfig::default()
            },
        )?;
        boot_entries.push(("wild_feng_he_hu".to_string(), json_inference_brief(&b_fhh)));

        if let Some(ref cl) = ds.clusters {
            let b_pcl = bootstrap_quantile(
                fit50,
                &ds.y,
                &ds.x,
                ds.weights.as_deref(),
                Some(cl),
                &BootstrapConfig {
                    method: BootstrapMethod::PairedCluster,
                    n_reps: bootstrap_reps,
                    seed: seed.wrapping_add(2),
                    n_threads: Some(n_threads),
                    solver: b_solver.clone(),
                    ..BootstrapConfig::default()
                },
            )?;
            boot_entries.push(("paired_cluster".to_string(), json_inference_brief(&b_pcl)));

            let b_hag = bootstrap_quantile(
                fit50,
                &ds.y,
                &ds.x,
                ds.weights.as_deref(),
                Some(cl),
                &BootstrapConfig {
                    method: BootstrapMethod::WildClusterHagemann {
                        weights: WildWeightType::Rademacher,
                    },
                    n_reps: bootstrap_reps,
                    seed: seed.wrapping_add(3),
                    n_threads: Some(n_threads),
                    solver: b_solver,
                    ..BootstrapConfig::default()
                },
            )?;
            boot_entries.push((
                "wild_cluster_hagemann_rademacher".to_string(),
                json_inference_brief(&b_hag),
            ));
        }
    }

    // Counterfactual decomposition (point estimates across canonical 19-quantile grid)
    let cf_json = if let Some(split) = split_dataset_for_cfm(&ds)? {
        let cf = decompose_counterfactual(
            &split.y0,
            &split.x0,
            split.w0.as_deref(),
            split.cl0.as_deref(),
            &split.y1,
            &split.x1,
            split.w1.as_deref(),
            split.cl1.as_deref(),
            &CounterfactualConfig {
                eval_taus: taus.clone(),
                reg_taus: taus.clone(),
                order: DecompositionOrder::ReferenceGroup0,
                quadrature: QuadratureRule::Equal,
                solver,
                n_threads: Some(n_threads),
                bootstrap_reps: 0,
                bootstrap_seed: seed,
                alpha: 0.05,
                use_iqr_scale: true,
            },
        )?;
        json_counterfactual(&cf, &split.x_names_kept)
    } else {
        JsonValue::Null
    };

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1e3;
    let all_kkt_ok = max_gap < 1e-10 && max_primal < 1e-10 && max_dual < 1e-10;

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("parity".to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        ("n_obs".to_string(), JsonValue::Number(ds.n_obs() as f64)),
        (
            "n_params".to_string(),
            JsonValue::Number(ds.n_params() as f64),
        ),
        (
            "n_clusters".to_string(),
            n_clusters.map_or(JsonValue::Null, |g| JsonValue::Number(g as f64)),
        ),
        ("threads".to_string(), JsonValue::Number(n_threads as f64)),
        ("y_name".to_string(), JsonValue::String(ds.y_name.clone())),
        ("x_names".to_string(), str_array(&ds.x_names)),
        ("taus".to_string(), num_array(&taus)),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        (
            "parity_tolerances".to_string(),
            JsonValue::Object(vec![
                ("coef_tol".to_string(), JsonValue::Number(1e-6)),
                ("check_loss_tol".to_string(), JsonValue::Number(1e-4)),
            ]),
        ),
        ("all_kkt_converged".to_string(), JsonValue::Bool(all_kkt_ok)),
        ("max_duality_gap".to_string(), JsonValue::Number(max_gap)),
        (
            "max_primal_residual".to_string(),
            JsonValue::Number(max_primal),
        ),
        ("max_dual_residual".to_string(), JsonValue::Number(max_dual)),
        ("direct_vs_preprocessed".to_string(), preproc_check),
        (
            "crossing_before".to_string(),
            json_crossing(&pfit.crossing_diagnostics),
        ),
        ("crossing_after".to_string(), json_crossing(&crossing_after)),
        ("quantiles".to_string(), JsonValue::Array(quantiles_json)),
        (
            "interquantile_90_10".to_string(),
            json_interquantile(&iq_res),
        ),
        (
            "wald_slope_equality_90_10".to_string(),
            wald_res.as_ref().map_or(JsonValue::Null, json_wald),
        ),
        (
            "bootstrap_tau_050".to_string(),
            JsonValue::Object(boot_entries),
        ),
        ("counterfactual_cfm2013".to_string(), cf_json),
    ]);

    if let Some(ref out_path) = output {
        write_text_file(out_path, &doc.to_json_pretty())?;
        let summary = JsonValue::Object(vec![
            (
                "command".to_string(),
                JsonValue::String("parity".to_string()),
            ),
            (
                "output".to_string(),
                JsonValue::String(out_path.display().to_string()),
            ),
            ("n_obs".to_string(), JsonValue::Number(ds.n_obs() as f64)),
            (
                "n_params".to_string(),
                JsonValue::Number(ds.n_params() as f64),
            ),
            (
                "n_quantiles".to_string(),
                JsonValue::Number(taus.len() as f64),
            ),
            ("all_kkt_converged".to_string(), JsonValue::Bool(all_kkt_ok)),
            ("max_duality_gap".to_string(), JsonValue::Number(max_gap)),
            (
                "crossing_after_rearrangement".to_string(),
                JsonValue::Number(crossing_after.total_crossing_pairs as f64),
            ),
            ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        ]);
        println!("{}", summary.to_json_compact());
    } else {
        println!("{}", doc.to_json_pretty());
    }
    Ok(())
}

fn median_f64(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn cmd_bench(args: Vec<String>) -> QregResult<()> {
    let mut parser = ArgParser::new(args);
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut runs = 3_usize;
    let mut threads: Option<usize> = None;
    let mut use_preprocessing = true;
    let mut seed = 2026_u64;
    let mut spec = ColumnSpec::default();

    while let Some(raw) = parser.next_flag() {
        let (flag, inline) = split_flag(&raw);
        if parse_common_flag(flag, inline, &mut parser, &mut spec)? {
            continue;
        }
        match flag {
            "--input" => input = Some(PathBuf::from(parser.take_value(flag, inline)?)),
            "--output" => output = Some(PathBuf::from(parser.take_value(flag, inline)?)),
            "--runs" => runs = parse_usize(flag, &parser.take_value(flag, inline)?)?,
            "--threads" => threads = Some(parse_usize(flag, &parser.take_value(flag, inline)?)?),
            "--seed" => seed = parse_u64(flag, &parser.take_value(flag, inline)?)?,
            "--no-preprocess" => use_preprocessing = false,
            other => {
                return Err(QregError::InvalidParameter {
                    name: "cli",
                    reason: format!("unknown option '{other}' for 'bench'"),
                })
            }
        }
    }

    if runs == 0 {
        return Err(QregError::InvalidParameter {
            name: "runs",
            reason: "--runs must be >= 1".to_string(),
        });
    }

    let input_path = require_input(input)?;
    let n_threads = threads.unwrap_or_else(default_threads).max(1);
    let taus = canonical_tau_grid();
    let solver = SolverConfig {
        tol: 1e-10,
        use_preprocessing,
        ..SolverConfig::default()
    };

    // 1. Cold end-to-end timing (CSV load + full 19-quantile pipeline)
    let t_cold_load = Instant::now();
    let ds = load_dataset(&input_path, &spec)?;
    let cold_load_ms = t_cold_load.elapsed().as_secs_f64() * 1e3;

    let t_cold_compute = Instant::now();
    let mut last_out =
        run_estimation_pipeline(&ds, &taus, solver.clone(), n_threads, 0, seed, false)?;
    let cold_compute_ms = t_cold_compute.elapsed().as_secs_f64() * 1e3;
    let cold_end_to_end_ms = cold_load_ms + cold_compute_ms;

    // 2. Warm compute runs (dataset resident in memory)
    let mut warm_runs_ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t_warm = Instant::now();
        let res = run_estimation_pipeline(&ds, &taus, solver.clone(), n_threads, 0, seed, false)?;
        warm_runs_ms.push(t_warm.elapsed().as_secs_f64() * 1e3);
        last_out = res;
    }

    let median_ms = median_f64(&warm_runs_ms);
    let min_ms = warm_runs_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_runs_ms
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_ms = warm_runs_ms.iter().sum::<f64>() / (runs as f64);
    let median_end_to_end_ms = median_ms + cold_load_ms;

    // 3. Thread-scaling comparison (1 thread vs N threads, dataset resident in memory)
    let threads_1_ms = if n_threads == 1 {
        median_ms
    } else {
        let mut t1_runs_ms = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t1 = Instant::now();
            let _ = run_estimation_pipeline(&ds, &taus, solver.clone(), 1, 0, seed, false)?;
            t1_runs_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        median_f64(&t1_runs_ms)
    };
    let speedup_n_vs_1 = if median_ms > 0.0 {
        threads_1_ms / median_ms
    } else {
        0.0
    };
    let threads_scaling = JsonValue::Object(vec![
        ("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)),
        ("threads_n".to_string(), JsonValue::Number(n_threads as f64)),
        ("threads_n_ms".to_string(), JsonValue::Number(median_ms)),
        (
            "speedup_n_vs_1".to_string(),
            JsonValue::Number(speedup_n_vs_1),
        ),
    ]);

    let (max_gap, max_primal, max_dual, preproc_count) = summarize_residuals(&last_out.pfit);
    let n_clusters = ds.clusters.as_ref().map(|c| count_distinct(c));

    let mut key_estimates = Vec::new();
    for &target_tau in &[0.10, 0.25, 0.50, 0.75, 0.90] {
        let idx = closest_tau_index(&taus, target_tau);
        let fit = &last_out.pfit.fits[idx];
        let se = &last_out.ses[idx];
        key_estimates.push(JsonValue::Object(vec![
            ("tau".to_string(), JsonValue::Number(fit.tau)),
            ("coefficients".to_string(), num_array(&fit.coefficients)),
            ("powell_hc_se".to_string(), num_array(&se.hc_se)),
            (
                "powell_cluster_se".to_string(),
                se.cl_se.as_ref().map_or(JsonValue::Null, |v| num_array(v)),
            ),
            (
                "powell_bandwidth".to_string(),
                JsonValue::Number(se.bandwidth),
            ),
            ("check_loss".to_string(), JsonValue::Number(fit.check_loss)),
            ("pseudo_r1".to_string(), JsonValue::Number(fit.pseudo_r1)),
            (
                "iterations".to_string(),
                JsonValue::Number(fit.iterations as f64),
            ),
            (
                "used_preprocessing".to_string(),
                JsonValue::Bool(fit.used_preprocessing),
            ),
        ]));
    }

    let mut root = vec![
        (
            "command".to_string(),
            JsonValue::String("bench".to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        ("n_obs".to_string(), JsonValue::Number(ds.n_obs() as f64)),
        (
            "n_params".to_string(),
            JsonValue::Number(ds.n_params() as f64),
        ),
        (
            "n_clusters".to_string(),
            n_clusters.map_or(JsonValue::Null, |g| JsonValue::Number(g as f64)),
        ),
        (
            "n_quantiles".to_string(),
            JsonValue::Number(taus.len() as f64),
        ),
        ("threads".to_string(), JsonValue::Number(n_threads as f64)),
        ("runs".to_string(), JsonValue::Number(runs as f64)),
        (
            "preprocessing_enabled".to_string(),
            JsonValue::Bool(use_preprocessing),
        ),
        (
            "preprocess_used_count".to_string(),
            JsonValue::Number(preproc_count as f64),
        ),
        ("cold_load_ms".to_string(), JsonValue::Number(cold_load_ms)),
        (
            "cold_compute_ms".to_string(),
            JsonValue::Number(cold_compute_ms),
        ),
        (
            "cold_end_to_end_ms".to_string(),
            JsonValue::Number(cold_end_to_end_ms),
        ),
        ("warm_runs_ms".to_string(), num_array(&warm_runs_ms)),
        ("median_ms".to_string(), JsonValue::Number(median_ms)),
        ("scale_ms_median".to_string(), JsonValue::Number(median_ms)),
        (
            "median_end_to_end_ms".to_string(),
            JsonValue::Number(median_end_to_end_ms),
        ),
        ("threads_scaling".to_string(), threads_scaling),
        ("min_ms".to_string(), JsonValue::Number(min_ms)),
        ("max_ms".to_string(), JsonValue::Number(max_ms)),
        ("mean_ms".to_string(), JsonValue::Number(mean_ms)),
        (
            "last_process_ms".to_string(),
            JsonValue::Number(last_out.process_ms),
        ),
        (
            "last_inference_ms".to_string(),
            JsonValue::Number(last_out.inference_ms),
        ),
        (
            "last_counterfactual_ms".to_string(),
            JsonValue::Number(last_out.counterfactual_ms),
        ),
        ("max_duality_gap".to_string(), JsonValue::Number(max_gap)),
        (
            "max_primal_residual".to_string(),
            JsonValue::Number(max_primal),
        ),
        ("max_dual_residual".to_string(), JsonValue::Number(max_dual)),
        (
            "crossing_diagnostics".to_string(),
            json_crossing(&last_out.pfit.crossing_diagnostics),
        ),
        ("x_names".to_string(), str_array(&ds.x_names)),
        ("key_estimates".to_string(), JsonValue::Array(key_estimates)),
    ];
    if let Some(ref iq) = last_out.iq_90_10 {
        root.push(("interquantile_90_10".to_string(), json_interquantile(iq)));
    }
    if let Some(ref w) = last_out.wald_90_10 {
        root.push(("wald_slope_equality_90_10".to_string(), json_wald(w)));
    }
    if let Some((ref cf, ref names)) = last_out.cf_res {
        root.push(("counterfactual".to_string(), json_counterfactual(cf, names)));
    }

    let doc = JsonValue::Object(root);
    if let Some(ref out_path) = output {
        write_text_file(out_path, &doc.to_json_pretty())?;
    }
    println!("{}", doc.to_json_compact());
    Ok(())
}

fn cmd_demo(args: Vec<String>) -> QregResult<()> {
    let mut parser = ArgParser::new(args);
    let mut threads: Option<usize> = None;
    let mut n_obs = 5_000_usize;

    while let Some(raw) = parser.next_flag() {
        let (flag, inline) = split_flag(&raw);
        match flag {
            "--threads" => threads = Some(parse_usize(flag, &parser.take_value(flag, inline)?)?),
            "--n" => n_obs = parse_usize(flag, &parser.take_value(flag, inline)?)?,
            other => {
                return Err(QregError::InvalidParameter {
                    name: "cli",
                    reason: format!("unknown option '{other}' for 'demo'"),
                })
            }
        }
    }

    let n_threads = threads.unwrap_or_else(default_threads).max(1);
    let dgp_cfg = MincerDgpConfig {
        n_obs,
        n_clusters: 50,
        seed: 20_260_501,
        cluster_sd: 0.08,
        noise_sd: 0.28,
    };

    let t0 = Instant::now();
    let ds = generate_mincer_panel(&dgp_cfg)?;
    let taus = canonical_tau_grid();
    let proc_fit = fit_quantile_process(
        &ds.y,
        &ds.x,
        None,
        &ProcessConfig {
            taus: taus.clone(),
            solver: SolverConfig::default(),
            n_threads: Some(n_threads),
            compute_crossing_diagnostics: true,
        },
    )?;
    let proc_ms = t0.elapsed().as_secs_f64() * 1e3;

    let i10 = closest_tau_index(&taus, 0.10);
    let i50 = closest_tau_index(&taus, 0.50);
    let i90 = closest_tau_index(&taus, 0.90);

    let p_hc = powell_covariance(&proc_fit.fits[i50], &ds.x, None, &PowellConfig::default())?;
    let p_cl = powell_covariance(
        &proc_fit.fits[i50],
        &ds.x,
        None,
        &PowellConfig {
            cluster_ids: ds.clusters.clone(),
            ..PowellConfig::default()
        },
    )?;

    let t_boot = Instant::now();
    let boot = bootstrap_quantile(
        &proc_fit.fits[i50],
        &ds.y,
        &ds.x,
        None,
        ds.clusters.as_deref(),
        &BootstrapConfig {
            method: BootstrapMethod::WildClusterHagemann {
                weights: WildWeightType::Rademacher,
            },
            n_reps: 100,
            seed: 2026,
            n_threads: Some(n_threads),
            solver: SolverConfig {
                tol: 1e-9,
                ..SolverConfig::default()
            },
            ..BootstrapConfig::default()
        },
    )?;
    let boot_ms = t_boot.elapsed().as_secs_f64() * 1e3;

    let iq = interquantile_difference(
        &proc_fit.fits[i10],
        &proc_fit.fits[i90],
        &ds.x,
        None,
        &PowellConfig {
            cluster_ids: ds.clusters.clone(),
            ..PowellConfig::default()
        },
    )?;
    let wald = wald_slope_equality_test(
        &proc_fit.fits[i10],
        &proc_fit.fits[i90],
        &ds.x,
        None,
        &PowellConfig {
            cluster_ids: ds.clusters.clone(),
            ..PowellConfig::default()
        },
        true,
    )?;

    let split = split_dataset_for_cfm(&ds)?.ok_or_else(|| QregError::InvalidParameter {
        name: "demo",
        reason: "failed to split synthetic Mincer dataset by union group".to_string(),
    })?;
    let t_cf = Instant::now();
    let cf = decompose_counterfactual(
        &split.y0,
        &split.x0,
        None,
        None,
        &split.y1,
        &split.x1,
        None,
        None,
        &CounterfactualConfig {
            eval_taus: vec![0.10, 0.25, 0.50, 0.75, 0.90],
            reg_taus: taus.clone(),
            order: DecompositionOrder::ReferenceGroup0,
            quadrature: QuadratureRule::Equal,
            solver: SolverConfig::default(),
            n_threads: Some(n_threads),
            bootstrap_reps: 0,
            bootstrap_seed: 2026,
            alpha: 0.05,
            use_iqr_scale: true,
        },
    )?;
    let cf_ms = t_cf.elapsed().as_secs_f64() * 1e3;

    let (max_gap, max_primal, max_dual, preproc_count) = summarize_residuals(&proc_fit);

    println!("qreg-rs Demo: Synthetic CPS-Style Mincer Wage Panel");
    println!(
        "  N = {}, p = {}, G = {} clusters, K = {} quantiles, threads = {}",
        ds.n_obs(),
        ds.n_params(),
        dgp_cfg.n_clusters,
        taus.len(),
        n_threads
    );
    println!(
        "  Process time: {proc_ms:.2} ms (preprocessed={preproc_count}/{}) | max gap={max_gap:.2e}, primal={max_primal:.2e}, dual={max_dual:.2e}",
        taus.len()
    );
    println!(
        "  Crossings: {} obs, {} adjacent pairs, max inversion = {:.4}",
        proc_fit.crossing_diagnostics.n_obs_with_crossing,
        proc_fit.crossing_diagnostics.total_crossing_pairs,
        proc_fit.crossing_diagnostics.max_inversion_magnitude
    );
    println!();
    println!(
        "{:<15} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "Variable", "b(0.10)", "b(0.50)", "b(0.90)", "PowellHC", "PowellCL", "WildCL(B=100)"
    );
    println!("{}", "-".repeat(81));
    for j in 0..ds.n_params() {
        println!(
            "{:<15} {:>10.5} {:>10.5} {:>10.5} {:>10.5} {:>10.5} {:>10.5}",
            ds.x_names[j],
            proc_fit.fits[i10].coefficients[j],
            proc_fit.fits[i50].coefficients[j],
            proc_fit.fits[i90].coefficients[j],
            p_hc.std_errors[j],
            p_cl.std_errors[j],
            boot.std_errors[j]
        );
    }
    println!();
    println!(
        "  Median check loss = {:.4} | Null loss = {:.4} | Pseudo-R1(0.50) = {:.4}",
        proc_fit.fits[i50].check_loss,
        proc_fit.fits[i50].null_check_loss,
        proc_fit.fits[i50].pseudo_r1
    );
    println!(
        "  Interquantile (0.90 - 0.10): education = {:+.5} (SE {:.5}), union = {:+.5} (SE {:.5})",
        iq.diff[1], iq.std_errors[1], iq.diff[5], iq.std_errors[5]
    );
    println!(
        "  Joint Wald slope equality (df1={}, df2={}): chi2 = {:.2} (p = {:.3e}) | Wild cluster boot time: {boot_ms:.2} ms",
        wald.num_restrictions,
        wald.denom_dof.unwrap_or(0.0),
        wald.chi2_stat,
        wald.chi2_pvalue
    );
    println!();
    println!(
        "CFM (2013) Union vs Non-Union Decomposition (n0={}, n1={}, {cf_ms:.2} ms):",
        cf.n_group0, cf.n_group1
    );
    println!(
        "  {:>6} {:>10} {:>10} {:>10} {:>10}",
        "tau", "Total", "Structure", "Composit.", "SpecErr"
    );
    for (k, &tau) in cf.eval_taus.iter().enumerate() {
        println!(
            "  {:>6.2} {:>+10.5} {:>+10.5} {:>+10.5} {:>+10.5}",
            tau,
            cf.total_effect.point[k],
            cf.structure_effect.point[k],
            cf.composition_effect.point[k],
            cf.specification_error[k]
        );
    }
    Ok(())
}

fn cmd_dgp(args: Vec<String>) -> QregResult<()> {
    let mut parser = ArgParser::new(args);
    let mut output: Option<PathBuf> = None;
    let mut n_obs = 50_000_usize;
    let mut n_clusters = 50_usize;
    let mut seed = 20_260_501_u64;

    while let Some(raw) = parser.next_flag() {
        let (flag, inline) = split_flag(&raw);
        match flag {
            "--output" => output = Some(PathBuf::from(parser.take_value(flag, inline)?)),
            "--n" => n_obs = parse_usize(flag, &parser.take_value(flag, inline)?)?,
            "--clusters" => n_clusters = parse_usize(flag, &parser.take_value(flag, inline)?)?,
            "--seed" => seed = parse_u64(flag, &parser.take_value(flag, inline)?)?,
            other => {
                return Err(QregError::InvalidParameter {
                    name: "cli",
                    reason: format!("unknown option '{other}' for 'dgp'"),
                })
            }
        }
    }

    let out_path = output.ok_or_else(|| QregError::InvalidParameter {
        name: "output",
        reason: "missing required --output <csv> argument for 'dgp'".to_string(),
    })?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let ds = generate_mincer_panel(&MincerDgpConfig {
        n_obs,
        n_clusters,
        seed,
        ..MincerDgpConfig::default()
    })?;
    let table = ds.to_csv_table()?;
    write_csv(&out_path, &table)?;
    println!(
        "{}",
        JsonValue::Object(vec![
            ("command".to_string(), JsonValue::String("dgp".to_string())),
            (
                "output".to_string(),
                JsonValue::String(out_path.display().to_string()),
            ),
            ("n_obs".to_string(), JsonValue::Number(ds.n_obs() as f64)),
            (
                "n_params".to_string(),
                JsonValue::Number(ds.n_params() as f64),
            ),
            (
                "n_clusters".to_string(),
                JsonValue::Number(n_clusters as f64)
            ),
            ("seed".to_string(), JsonValue::Number(seed as f64)),
        ])
        .to_json_compact()
    );
    Ok(())
}
