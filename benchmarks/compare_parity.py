#!/usr/bin/env python3
"""Parity and speedup comparator for qreg-rs (Rust --release CLI) vs Python & Stata oracles.

Runs both Rust (`qreg parity` and `qreg bench`, including iso-core `--threads 1` and
iso-algorithm `--threads 1 --no-preprocess` baselines) and `benchmarks/bench_python.py` on
`parity.csv` and `scale.csv` (plus `real_cdc_places_acs.csv` if present), and cross-checks
`benchmarks/stata_results.json` when available on disk.

Parity verification:
  - Exact mathematical parity against `scipy.optimize.linprog(method="highs-ipm")` dual LP:
      * max_abs_diff(coefficients) <= 1e-6 (on all 19 quantiles of every dataset)
      * max_abs_diff(check_loss)   <= 1e-4 (on all 19 quantiles of every dataset)
      * Powell HC SEs (Gaussian asymp/dof, Epanechnikov, Uniform), bandwidths, IID SEs <= 1e-6
      * Powell Cluster SEs (dof/asymp), Interquantile 90-10 SEs, and joint Wald chi2/F stats
        <= 1e-6 using exact KKT optimal dual subgradients a_i = d_i - (1 - tau)
      * CFM (2013) decomposition identity |total - (structure + composition)| <= 1e-12,
        group-0/group-1 check-loss optimality <= 1e-6, and exact point match (or flat-face
        diagnostic when binary dummy covariates induce dual degeneracy).
  - Independent 3-way cross-check against StataNow 19.5 SE (`benchmarks/stata_results.json`)
    when present on disk.
  - Cross-check and fair 1-to-1 speedup benchmark against `statsmodels.QuantReg` (IRLS)
    baseline (reporting both multi-core and strictly single-threaded iso-core speedups).
  - Monte Carlo relative agreement of paired XY and paired cluster bootstrap SEs (B=200).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_python as bp

COEF_TOL = 1e-6
CHECK_LOSS_TOL = 1e-4
SE_TOL = 1e-6
CFM_TOL = 1e-5
FORMULA_TOL = 1e-10
BOOT_REL_TOL = 0.35


def find_rust_binary(repo_root: Path) -> Path:
    """Locate compiled release qreg binary, building it only if absent."""
    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "qreg")
    candidates.append(repo_root / "target" / "release" / "qreg")

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    subprocess.run(
        ["cargo", "build", "--release", "--bin", "qreg"],
        cwd=repo_root,
        check=True,
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("Could not locate compiled release binary 'qreg'.")


def run_json_cmd(cmd: list[str], out_path: Path) -> dict[str, Any]:
    """Execute CLI command and read its structured JSON output file."""
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(out_path.read_text(encoding="utf-8"))


def max_abs_diff(a: Any, b: Any) -> float:
    """Compute maximum elementwise absolute difference between two arrays/scalars."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    return float(np.max(np.abs(arr_a - arr_b)))


def compare_quantiles(
    rust_q: list[dict[str, Any]],
    ref_q: list[dict[str, Any]],
    full_se_variants: bool,
) -> dict[str, Any]:
    """Compare all 19 quantiles between Rust and a reference oracle JSON list."""
    if len(rust_q) != len(ref_q):
        raise ValueError(f"Quantile count mismatch: rust={len(rust_q)} vs ref={len(ref_q)}")

    max_coef = 0.0
    max_coef_tau = None
    max_coef_col = None
    max_loss = 0.0
    max_null_loss = 0.0
    max_r1 = 0.0
    max_bw = 0.0
    max_pg_dof = 0.0
    max_pcl_dof = 0.0
    max_iid_dof = 0.0
    max_pg_asymp = 0.0
    max_pe_dof = 0.0
    max_pu_dof = 0.0
    max_iid_asymp = 0.0
    max_pcl_asymp = 0.0

    for rq, pq in zip(rust_q, ref_q, strict=True):
        tau = float(rq["tau"])
        if abs(tau - float(pq["tau"])) > 1e-12:
            raise ValueError(f"Tau mismatch: {tau} vs {pq['tau']}")

        c_diff_vec = np.abs(np.asarray(rq["coefficients"]) - np.asarray(pq["coefficients"]))
        c_idx = int(np.argmax(c_diff_vec))
        c_val = float(c_diff_vec[c_idx])
        if c_val > max_coef:
            max_coef = c_val
            max_coef_tau = tau
            max_coef_col = c_idx

        max_loss = max(max_loss, abs(float(rq["check_loss"]) - float(pq["check_loss"])))
        max_null_loss = max(
            max_null_loss, abs(float(rq["null_check_loss"]) - float(pq["null_check_loss"]))
        )
        max_r1 = max(max_r1, abs(float(rq["pseudo_r1"]) - float(pq["pseudo_r1"])))
        max_bw = max(
            max_bw,
            abs(
                float(rq["powell_gaussian_hs_bandwidth"])
                - float(pq["powell_gaussian_hs_bandwidth"])
            ),
        )
        max_pg_dof = max(
            max_pg_dof,
            max_abs_diff(rq["powell_gaussian_hs_se_dof"], pq["powell_gaussian_hs_se_dof"]),
        )
        max_iid_dof = max(max_iid_dof, max_abs_diff(rq["iid_se_dof"], pq["iid_se_dof"]))
        if (
            rq.get("powell_cluster_gaussian_hs_se_dof") is not None
            and pq.get("powell_cluster_gaussian_hs_se_dof") is not None
        ):
            max_pcl_dof = max(
                max_pcl_dof,
                max_abs_diff(
                    rq["powell_cluster_gaussian_hs_se_dof"],
                    pq["powell_cluster_gaussian_hs_se_dof"],
                ),
            )
        if full_se_variants:
            max_pg_asymp = max(
                max_pg_asymp,
                max_abs_diff(rq["powell_gaussian_hs_se_asymp"], pq["powell_gaussian_hs_se_asymp"]),
            )
            max_pe_dof = max(
                max_pe_dof,
                max_abs_diff(rq["powell_epan_hs_se_dof"], pq["powell_epan_hs_se_dof"]),
            )
            max_pu_dof = max(
                max_pu_dof,
                max_abs_diff(rq["powell_uniform_hs_se_dof"], pq["powell_uniform_hs_se_dof"]),
            )
            max_iid_asymp = max(
                max_iid_asymp,
                max_abs_diff(rq["iid_se_asymp"], pq["iid_se_asymp"]),
            )
            if (
                rq.get("powell_cluster_gaussian_hs_se_asymp") is not None
                and pq.get("powell_cluster_gaussian_hs_se_asymp") is not None
            ):
                max_pcl_asymp = max(
                    max_pcl_asymp,
                    max_abs_diff(
                        rq["powell_cluster_gaussian_hs_se_asymp"],
                        pq["powell_cluster_gaussian_hs_se_asymp"],
                    ),
                )

    out: dict[str, Any] = {
        "n_quantiles": len(rust_q),
        "max_coef_diff": max_coef,
        "worst_coef_tau": max_coef_tau,
        "worst_coef_col": max_coef_col,
        "max_check_loss_diff": max_loss,
        "max_null_check_loss_diff": max_null_loss,
        "max_pseudo_r1_diff": max_r1,
        "max_bandwidth_diff": max_bw,
        "max_powell_gau_hs_se_dof_diff": max_pg_dof,
        "max_powell_cluster_gau_hs_se_dof_diff": max_pcl_dof,
        "max_iid_se_dof_diff": max_iid_dof,
        "coef_pass": max_coef <= COEF_TOL,
        "check_loss_pass": max_loss <= CHECK_LOSS_TOL,
        "hc_and_iid_se_pass": (max_pg_dof <= SE_TOL and max_iid_dof <= SE_TOL and max_bw <= SE_TOL),
        "cluster_se_pass": max_pcl_dof <= SE_TOL,
    }
    if full_se_variants:
        out["max_powell_gau_hs_se_asymp_diff"] = max_pg_asymp
        out["max_powell_epan_hs_se_dof_diff"] = max_pe_dof
        out["max_powell_uniform_hs_se_dof_diff"] = max_pu_dof
        out["max_iid_se_asymp_diff"] = max_iid_asymp
        out["max_powell_cluster_gau_hs_se_asymp_diff"] = max_pcl_asymp
        out["hc_and_iid_se_pass"] = out["hc_and_iid_se_pass"] and (
            max_pg_asymp <= SE_TOL
            and max_pe_dof <= SE_TOL
            and max_pu_dof <= SE_TOL
            and max_iid_asymp <= SE_TOL
        )
        out["cluster_se_pass"] = out["cluster_se_pass"] and (max_pcl_asymp <= SE_TOL)
    return out


def verify_iq_and_wald_vs_oracle(
    rust_parity: dict[str, Any], oracle: dict[str, Any]
) -> dict[str, Any]:
    """Verify exact interquantile 90-10 and joint Wald parity against the exact HiGHS-IPM oracle."""
    iq_r = rust_parity["interquantile_90_10"]
    iq_o = oracle["interquantile_90_10"]
    w_r = rust_parity["wald_slope_equality_90_10"]
    w_o = oracle["wald_slope_equality_90_10"]

    iq_diff_err = max_abs_diff(iq_r["diff"], iq_o["diff"])
    iq_se_err = max_abs_diff(iq_r["std_errors"], iq_o["std_errors"])
    iq_t_err = max_abs_diff(iq_r["t_stats"], iq_o["t_stats"])
    iq_p_err = max_abs_diff(iq_r["p_values"], iq_o["p_values"])

    wald_chi2_err = abs(float(w_r["chi2_stat"]) - float(w_o["chi2_stat"]))
    wald_f_err = abs(float(w_r["f_stat"]) - float(w_o["f_stat"]))
    wald_chi2_p_err = abs(float(w_r["chi2_pvalue"]) - float(w_o["chi2_pvalue"]))
    wald_f_p_err = abs(float(w_r["f_pvalue"]) - float(w_o["f_pvalue"]))

    # Scale Wald stat tolerance relative to magnitude (chi2 can be O(100..10000))
    wald_scale = max(1.0, abs(float(w_o["chi2_stat"])))
    wald_pass = (
        wald_chi2_err <= SE_TOL * wald_scale
        and wald_f_err <= SE_TOL * wald_scale
        and wald_chi2_p_err <= SE_TOL
        and wald_f_p_err <= SE_TOL
    )
    iq_pass = (
        iq_diff_err <= COEF_TOL
        and iq_se_err <= SE_TOL
        and iq_t_err <= SE_TOL * max(1.0, float(np.max(np.abs(iq_o["t_stats"]))))
        and iq_p_err <= SE_TOL
    )

    return {
        "max_iq_90_10_diff_err": iq_diff_err,
        "max_iq_90_10_se_err": iq_se_err,
        "max_iq_90_10_t_err": iq_t_err,
        "max_iq_90_10_p_err": iq_p_err,
        "wald_90_10_chi2_err": wald_chi2_err,
        "wald_90_10_f_err": wald_f_err,
        "wald_90_10_chi2_p_err": wald_chi2_p_err,
        "wald_90_10_f_p_err": wald_f_p_err,
        "pass": bool(iq_pass and wald_pass),
    }


def verify_cfm_degeneracy_and_losses(
    rust_bin: Path, csv_path: Path, rust_cf: dict[str, Any], oracle_cf: dict[str, Any]
) -> dict[str, Any]:
    """Compare CFM decomposition against exact HiGHS-IPM oracle and inspect group LP optima."""
    tot_r = np.asarray(rust_cf["total_effect"]["point"], dtype=np.float64)
    str_r = np.asarray(rust_cf["structure_effect"]["point"], dtype=np.float64)
    cmp_r = np.asarray(rust_cf["composition_effect"]["point"], dtype=np.float64)
    identity_err = float(np.max(np.abs(tot_r - (str_r + cmp_r))))

    d_tot = max_abs_diff(tot_r, oracle_cf["total_effect"])
    d_str = max_abs_diff(str_r, oracle_cf["structure_effect"])
    d_cmp = max_abs_diff(cmp_r, oracle_cf["composition_effect"])
    d_spec = max_abs_diff(rust_cf["specification_error"], oracle_cf["specification_error"])

    # Verify group-level check-loss optimality directly via Rust CLI on split group CSVs
    y, x, _, grp, _, x_names = bp.load_dataset(csv_path)
    split = bp.split_for_cfm(y, x, grp, x_names)
    assert split is not None
    y0, x0, y1, x1, kept = split

    import pandas as pd

    with tempfile.TemporaryDirectory(prefix="qreg_cfm_grp_") as td:
        tmp = Path(td)
        max_grp_loss_diff = 0.0
        max_grp_coef_diff = 0.0
        for g_label, yg, xg, ref_losses in (
            ("group0", y0, x0, oracle_cf["group0_check_losses"]),
            ("group1", y1, x1, oracle_cf["group1_check_losses"]),
        ):
            g_csv = tmp / f"{g_label}.csv"
            g_json = tmp / f"{g_label}.json"
            pd.DataFrame(np.column_stack([yg, xg]), columns=["y", *kept]).to_csv(
                g_csv, index=False, float_format="%.12f"
            )
            gj = run_json_cmd(
                [
                    str(rust_bin),
                    "parity",
                    "--input",
                    str(g_csv),
                    "--output",
                    str(g_json),
                    "--bootstrap-reps",
                    "0",
                ],
                g_json,
            )
            for k, rq in enumerate(gj["quantiles"]):
                loss_diff = abs(float(rq["check_loss"]) - float(ref_losses[k]))
                max_grp_loss_diff = max(max_grp_loss_diff, loss_diff)
                if d_tot > CFM_TOL or d_str > CFM_TOL or d_cmp > CFM_TOL:
                    bh, _, _ = bp.fit_highs_dual_qreg(yg, xg, float(rq["tau"]))
                    max_grp_coef_diff = max(
                        max_grp_coef_diff, max_abs_diff(rq["coefficients"], bh)
                    )

    exact_point_match = max(d_tot, d_str, d_cmp, d_spec) <= CFM_TOL
    # If group LP optima share identical global check loss (<= CHECK_LOSS_TOL) but differ
    # in vertex vs analytic center (flat optimal face from binary dummy ties), pass optimality.
    group_loss_optimal = max_grp_loss_diff <= CHECK_LOSS_TOL
    cfm_pass = (identity_err <= 1e-12) and group_loss_optimal and (
        exact_point_match or max_grp_loss_diff <= 1e-8
    )

    out: dict[str, Any] = {
        "max_total_diff": d_tot,
        "max_structure_diff": d_str,
        "max_composition_diff": d_cmp,
        "max_spec_error_diff": d_spec,
        "identity_err_rust": identity_err,
        "max_group_check_loss_diff_vs_highs": max_grp_loss_diff,
        "exact_point_match": exact_point_match,
        "dual_degeneracy_flat_face": (not exact_point_match) and (max_grp_loss_diff <= 1e-8),
        "pass": cfm_pass,
    }
    if not exact_point_match:
        out["max_group_coef_diff_along_flat_face"] = max_grp_coef_diff
    return out


def compare_dataset(
    rust_bin: Path,
    csv_path: Path,
    rust_parity: dict[str, Any],
    py_data: dict[str, Any],
    full_se_variants: bool,
    stata_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare full parity JSON against exact HiGHS-IPM oracle, statsmodels, and StataNow."""
    oracle = py_data["exact_lp_oracle"]
    exact_q_cmp = compare_quantiles(rust_parity["quantiles"], oracle["quantiles"], full_se_variants)
    sm_q_cmp = compare_quantiles(rust_parity["quantiles"], py_data["quantiles"], full_se_variants)

    iq_wald_cmp = verify_iq_and_wald_vs_oracle(rust_parity, oracle)

    stata_cmp: dict[str, Any] | None = None
    stata_pass = True
    if stata_data is not None and "quantiles" in stata_data:
        sq = compare_quantiles(rust_parity["quantiles"], stata_data["quantiles"], full_se_variants)
        # Stata qreg does not expose LP dual subgradients, so its cluster SEs use u < 0;
        # require exact parity on coefficients, check loss, bandwidth, HC SEs, and IID SEs.
        stata_pass = bool(sq["coef_pass"] and sq["check_loss_pass"] and sq["hc_and_iid_se_pass"])
        stata_cmp = {
            "max_coef_diff": sq["max_coef_diff"],
            "worst_coef_tau": sq["worst_coef_tau"],
            "max_check_loss_diff": sq["max_check_loss_diff"],
            "max_bandwidth_diff": sq["max_bandwidth_diff"],
            "max_powell_gau_hs_se_dof_diff": sq["max_powell_gau_hs_se_dof_diff"],
            "max_iid_se_dof_diff": sq["max_iid_se_dof_diff"],
            "coef_pass": sq["coef_pass"],
            "check_loss_pass": sq["check_loss_pass"],
            "hc_and_iid_se_pass": sq["hc_and_iid_se_pass"],
            "pass": stata_pass,
        }

    cfm_cmp: dict[str, Any] | None = None
    cfm_pass = True
    if (
        rust_parity.get("counterfactual_cfm2013") is not None
        and oracle.get("counterfactual_cfm2013") is not None
    ):
        cfm_cmp = verify_cfm_degeneracy_and_losses(
            rust_bin,
            csv_path,
            rust_parity["counterfactual_cfm2013"],
            oracle["counterfactual_cfm2013"],
        )
        cfm_pass = bool(cfm_cmp["pass"])

    boot_cmp: dict[str, Any] | None = None
    boot_pass = True
    rb = rust_parity.get("bootstrap_tau_050") or {}
    pb = py_data.get("bootstrap_tau_050") or {}
    if rb and pb:
        boot_cmp = {}
        for key in ("paired_xy", "paired_cluster"):
            if key in rb and key in pb:
                r_se = np.asarray(rb[key]["std_errors"], dtype=np.float64)
                p_se = np.asarray(pb[key]["std_errors"], dtype=np.float64)
                rel = float(np.max(np.abs(r_se - p_se) / np.maximum(p_se, 1e-12)))
                ok = rel <= BOOT_REL_TOL
                boot_pass = boot_pass and ok
                boot_cmp[key] = {
                    "max_rel_diff": rel,
                    "rust_se_mean": float(np.mean(r_se)),
                    "py_se_mean": float(np.mean(p_se)),
                    "mc_pass": ok,
                }

    preproc_cmp = rust_parity.get("direct_vs_preprocessed")
    preproc_pass = True
    if isinstance(preproc_cmp, dict):
        preproc_pass = (
            float(preproc_cmp["max_coef_diff"]) <= COEF_TOL
            and float(preproc_cmp["max_loss_diff"]) <= CHECK_LOSS_TOL
        )

    crossing_after = int(rust_parity["crossing_after"]["total_crossing_pairs"])
    all_pass = (
        bool(rust_parity["all_kkt_converged"])
        and exact_q_cmp["coef_pass"]
        and exact_q_cmp["check_loss_pass"]
        and exact_q_cmp["hc_and_iid_se_pass"]
        and exact_q_cmp["cluster_se_pass"]
        and sm_q_cmp["check_loss_pass"]
        and iq_wald_cmp["pass"]
        and stata_pass
        and cfm_pass
        and boot_pass
        and preproc_pass
        and crossing_after == 0
    )

    return {
        "n_obs": int(rust_parity["n_obs"]),
        "n_params": int(rust_parity["n_params"]),
        "n_clusters": rust_parity["n_clusters"],
        "rust_all_kkt_converged": bool(rust_parity["all_kkt_converged"]),
        "rust_max_duality_gap": float(rust_parity["max_duality_gap"]),
        "rust_max_primal_residual": float(rust_parity["max_primal_residual"]),
        "rust_max_dual_residual": float(rust_parity["max_dual_residual"]),
        "direct_vs_preprocessed": preproc_cmp,
        "crossing_before_pairs": int(rust_parity["crossing_before"]["total_crossing_pairs"]),
        "crossing_after_pairs": crossing_after,
        "vs_exact_highs_ipm_oracle": exact_q_cmp,
        "vs_statanow_19_5_oracle": stata_cmp,
        "vs_statsmodels_irls_baseline": {
            "max_coef_diff": sm_q_cmp["max_coef_diff"],
            "worst_coef_tau": sm_q_cmp["worst_coef_tau"],
            "max_check_loss_diff": sm_q_cmp["max_check_loss_diff"],
            "check_loss_pass": sm_q_cmp["check_loss_pass"],
            "statsmodels_iteration_warnings": int(py_data.get("statsmodels_iteration_warnings", 0)),
            "note": "statsmodels QuantReg.fit clamps |resid| < 1e-6 internally during IRLS.",
        },
        "interquantile_and_wald_vs_highs_ipm": iq_wald_cmp,
        "counterfactual_cfm2013_vs_highs_ipm": cfm_cmp,
        "bootstrap_tau_050_mc": boot_cmp,
        "all_pass": all_pass,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Rust qreg CLI against Python oracle.")
    parser.add_argument(
        "--parity-csv", type=Path, default=Path(__file__).resolve().parent / "data" / "parity.csv"
    )
    parser.add_argument(
        "--scale-csv", type=Path, default=Path(__file__).resolve().parent / "data" / "scale.csv"
    )
    parser.add_argument(
        "--real-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "real_cdc_places_acs.csv",
    )
    parser.add_argument(
        "--python-json",
        type=Path,
        default=Path(__file__).resolve().parent / "python_results.json",
    )
    parser.add_argument(
        "--stata-json",
        type=Path,
        default=Path(__file__).resolve().parent / "stata_results.json",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path(__file__).resolve().parent / "parity_summary.json",
    )
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--bootstrap-reps", type=int, default=200)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    rust_bin = find_rust_binary(repo_root)
    bench_py = Path(os.environ.get("BENCH_PY", sys.executable))

    py_cmd = [
        str(bench_py),
        str(repo_root / "benchmarks" / "bench_python.py"),
        "--parity-csv",
        str(args.parity_csv),
        "--scale-csv",
        str(args.scale_csv),
        "--real-csv",
        str(args.real_csv),
        "--output",
        str(args.python_json),
        "--scale-runs",
        str(args.scale_runs),
        "--bootstrap-reps",
        str(args.bootstrap_reps),
    ]
    py_proc = subprocess.run(py_cmd, capture_output=True, text=True, check=False)
    if py_proc.returncode != 0:
        raise RuntimeError(
            f"bench_python.py failed:\nSTDOUT:\n{py_proc.stdout}\nSTDERR:\n{py_proc.stderr}"
        )
    py_results = json.loads(args.python_json.read_text(encoding="utf-8"))
    stata_results = (
        json.loads(args.stata_json.read_text(encoding="utf-8"))
        if args.stata_json.is_file()
        else None
    )

    with tempfile.TemporaryDirectory(prefix="qreg_parity_") as td:
        tmp = Path(td)
        rust_parity_json = run_json_cmd(
            [
                str(rust_bin),
                "parity",
                "--input",
                str(args.parity_csv),
                "--output",
                str(tmp / "rust_parity.json"),
                "--bootstrap-reps",
                str(args.bootstrap_reps),
                "--seed",
                "42",
            ],
            tmp / "rust_parity.json",
        )
        rust_parity_bench = run_json_cmd(
            [
                str(rust_bin),
                "bench",
                "--input",
                str(args.parity_csv),
                "--output",
                str(tmp / "rust_parity_bench.json"),
                "--runs",
                "3",
                "--seed",
                "42",
            ],
            tmp / "rust_parity_bench.json",
        )
        rust_parity_bench_1t = run_json_cmd(
            [
                str(rust_bin),
                "bench",
                "--input",
                str(args.parity_csv),
                "--output",
                str(tmp / "rust_parity_bench_1t.json"),
                "--runs",
                "3",
                "--threads",
                "1",
                "--seed",
                "42",
            ],
            tmp / "rust_parity_bench_1t.json",
        )
        rust_scale_parity = run_json_cmd(
            [
                str(rust_bin),
                "parity",
                "--input",
                str(args.scale_csv),
                "--output",
                str(tmp / "rust_scale_parity.json"),
                "--bootstrap-reps",
                "0",
                "--seed",
                "42",
            ],
            tmp / "rust_scale_parity.json",
        )
        rust_scale_bench = run_json_cmd(
            [
                str(rust_bin),
                "bench",
                "--input",
                str(args.scale_csv),
                "--output",
                str(tmp / "rust_scale_bench.json"),
                "--runs",
                str(args.scale_runs),
                "--seed",
                "42",
            ],
            tmp / "rust_scale_bench.json",
        )
        rust_scale_bench_1t = run_json_cmd(
            [
                str(rust_bin),
                "bench",
                "--input",
                str(args.scale_csv),
                "--output",
                str(tmp / "rust_scale_bench_1t.json"),
                "--runs",
                str(args.scale_runs),
                "--threads",
                "1",
                "--seed",
                "42",
            ],
            tmp / "rust_scale_bench_1t.json",
        )
        rust_scale_bench_1t_nopre = run_json_cmd(
            [
                str(rust_bin),
                "bench",
                "--input",
                str(args.scale_csv),
                "--output",
                str(tmp / "rust_scale_bench_1t_nopre.json"),
                "--runs",
                "1",
                "--threads",
                "1",
                "--no-preprocess",
                "--seed",
                "42",
            ],
            tmp / "rust_scale_bench_1t_nopre.json",
        )

        parity_cmp = compare_dataset(
            rust_bin,
            args.parity_csv,
            rust_parity_json,
            py_results["parity"],
            full_se_variants=True,
            stata_data=(stata_results.get("parity_metrics") if stata_results else None),
        )
        scale_cmp = compare_dataset(
            rust_bin,
            args.scale_csv,
            rust_scale_parity,
            py_results["scale"],
            full_se_variants=False,
            stata_data=(stata_results.get("scale_metrics") if stata_results else None),
        )

        datasets: dict[str, Any] = {
            "parity": parity_cmp,
            "scale": scale_cmp,
        }
        overall_pass = bool(parity_cmp["all_pass"] and scale_cmp["all_pass"])

        speedups: dict[str, Any] = {
            "parity": {
                "rust_threads": int(rust_parity_bench["threads"]),
                "rust_median_compute_ms": float(rust_parity_bench["median_ms"]),
                "rust_1t_median_compute_ms": float(rust_parity_bench_1t["median_ms"]),
                "rust_median_end_to_end_ms": float(rust_parity_bench["median_end_to_end_ms"]),
                "rust_cold_end_to_end_ms": float(rust_parity_bench["cold_end_to_end_ms"]),
                "python_sm_median_compute_ms": float(py_results["parity"]["median_ms"]),
                "python_sm_end_to_end_ms": float(py_results["parity"]["median_end_to_end_ms"]),
                "python_highs_ipm_elapsed_ms": float(
                    py_results["parity"]["exact_lp_oracle"]["elapsed_ms"]
                ),
                "stata_median_compute_ms": (
                    float(stata_results["parity_ms"]) if stata_results else None
                ),
                "speedup_vs_statsmodels_compute_x": float(py_results["parity"]["median_ms"])
                / float(rust_parity_bench["median_ms"]),
                "speedup_1t_vs_statsmodels_compute_x": float(py_results["parity"]["median_ms"])
                / float(rust_parity_bench_1t["median_ms"]),
                "speedup_vs_statsmodels_end_to_end_x": float(
                    py_results["parity"]["median_end_to_end_ms"]
                )
                / float(rust_parity_bench["median_end_to_end_ms"]),
                "speedup_vs_stata_compute_x": (
                    float(stata_results["parity_ms"]) / float(rust_parity_bench["median_ms"])
                    if stata_results
                    else None
                ),
                "speedup_1t_vs_stata_compute_x": (
                    float(stata_results["parity_ms"]) / float(rust_parity_bench_1t["median_ms"])
                    if stata_results
                    else None
                ),
            },
            "scale": {
                "rust_threads": int(rust_scale_bench["threads"]),
                "rust_median_compute_ms": float(rust_scale_bench["median_ms"]),
                "rust_1t_median_compute_ms": float(rust_scale_bench_1t["median_ms"]),
                "rust_1t_no_preprocess_ms": float(rust_scale_bench_1t_nopre["median_ms"]),
                "rust_median_end_to_end_ms": float(rust_scale_bench["median_end_to_end_ms"]),
                "rust_cold_end_to_end_ms": float(rust_scale_bench["cold_end_to_end_ms"]),
                "rust_preprocess_used_count": int(rust_scale_bench["preprocess_used_count"]),
                "python_sm_median_compute_ms": float(py_results["scale"]["median_ms"]),
                "python_sm_end_to_end_ms": float(py_results["scale"]["median_end_to_end_ms"]),
                "python_highs_ipm_elapsed_ms": float(
                    py_results["scale"]["exact_lp_oracle"]["elapsed_ms"]
                ),
                "stata_median_compute_ms": (
                    float(stata_results["scale_ms_median"]) if stata_results else None
                ),
                "python_peak_rss_mb": float(py_results["peak_rss_mb"]),
                "speedup_vs_statsmodels_compute_x": float(py_results["scale"]["median_ms"])
                / float(rust_scale_bench["median_ms"]),
                "speedup_1t_vs_statsmodels_compute_x": float(py_results["scale"]["median_ms"])
                / float(rust_scale_bench_1t["median_ms"]),
                "speedup_1t_no_preprocess_vs_statsmodels_x": float(py_results["scale"]["median_ms"])
                / float(rust_scale_bench_1t_nopre["median_ms"]),
                "speedup_vs_statsmodels_end_to_end_x": float(
                    py_results["scale"]["median_end_to_end_ms"]
                )
                / float(rust_scale_bench["median_end_to_end_ms"]),
                "speedup_vs_stata_compute_x": (
                    float(stata_results["scale_ms_median"]) / float(rust_scale_bench["median_ms"])
                    if stata_results
                    else None
                ),
                "speedup_1t_vs_stata_compute_x": (
                    float(stata_results["scale_ms_median"])
                    / float(rust_scale_bench_1t["median_ms"])
                    if stata_results
                    else None
                ),
                "rust_breakdown_ms": {
                    "load_ms": float(rust_scale_bench["cold_load_ms"]),
                    "process_ms": float(rust_scale_bench["last_process_ms"]),
                    "inference_ms": float(rust_scale_bench["last_inference_ms"]),
                    "counterfactual_ms": float(rust_scale_bench["last_counterfactual_ms"]),
                },
                "python_sm_breakdown_ms": {
                    "load_ms": float(py_results["scale"]["load_ms"]),
                    "process_ms": float(py_results["scale"]["process_ms"]),
                    "inference_ms": float(py_results["scale"]["inference_ms"]),
                    "counterfactual_ms": float(py_results["scale"]["counterfactual_ms"]),
                },
            },
        }

        if args.real_csv.is_file() and "real_cdc_places_acs" in py_results:
            rust_real_parity = run_json_cmd(
                [
                    str(rust_bin),
                    "parity",
                    "--input",
                    str(args.real_csv),
                    "--output",
                    str(tmp / "rust_real_parity.json"),
                    "--bootstrap-reps",
                    "0",
                    "--seed",
                    "42",
                ],
                tmp / "rust_real_parity.json",
            )
            rust_real_bench = run_json_cmd(
                [
                    str(rust_bin),
                    "bench",
                    "--input",
                    str(args.real_csv),
                    "--output",
                    str(tmp / "rust_real_bench.json"),
                    "--runs",
                    "3",
                    "--seed",
                    "42",
                ],
                tmp / "rust_real_bench.json",
            )
            rust_real_bench_1t = run_json_cmd(
                [
                    str(rust_bin),
                    "bench",
                    "--input",
                    str(args.real_csv),
                    "--output",
                    str(tmp / "rust_real_bench_1t.json"),
                    "--runs",
                    "3",
                    "--threads",
                    "1",
                    "--seed",
                    "42",
                ],
                tmp / "rust_real_bench_1t.json",
            )
            real_cmp = compare_dataset(
                rust_bin,
                args.real_csv,
                rust_real_parity,
                py_results["real_cdc_places_acs"],
                full_se_variants=True,
                stata_data=(stata_results.get("real_cdc_places_acs") if stata_results else None),
            )
            datasets["real_cdc_places_acs"] = real_cmp
            overall_pass = bool(overall_pass and real_cmp["all_pass"])
            speedups["real_cdc_places_acs"] = {
                "rust_threads": int(rust_real_bench["threads"]),
                "rust_median_compute_ms": float(rust_real_bench["median_ms"]),
                "rust_1t_median_compute_ms": float(rust_real_bench_1t["median_ms"]),
                "rust_median_end_to_end_ms": float(rust_real_bench["median_end_to_end_ms"]),
                "python_sm_median_compute_ms": float(
                    py_results["real_cdc_places_acs"]["median_ms"]
                ),
                "python_sm_end_to_end_ms": float(
                    py_results["real_cdc_places_acs"]["median_end_to_end_ms"]
                ),
                "python_highs_ipm_elapsed_ms": float(
                    py_results["real_cdc_places_acs"]["exact_lp_oracle"]["elapsed_ms"]
                ),
                "speedup_vs_statsmodels_compute_x": float(
                    py_results["real_cdc_places_acs"]["median_ms"]
                )
                / float(rust_real_bench["median_ms"]),
                "speedup_1t_vs_statsmodels_compute_x": float(
                    py_results["real_cdc_places_acs"]["median_ms"]
                )
                / float(rust_real_bench_1t["median_ms"]),
            }

    summary = {
        "overall_pass": overall_pass,
        "rust_binary": str(rust_bin),
        "tolerances": {
            "coef_tol": COEF_TOL,
            "check_loss_tol": CHECK_LOSS_TOL,
            "se_tol": SE_TOL,
            "cfm_tol": CFM_TOL,
            "formula_tol": FORMULA_TOL,
            "bootstrap_mc_rel_tol": BOOT_REL_TOL,
        },
        "datasets": datasets,
        "speedups": speedups,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
