#!/usr/bin/env python3
"""Independent Python benchmark and parity oracle for qreg-rs.

Runs two complementary independent Python solvers:
  1. Benchmark baseline: `statsmodels.regression.quantile_regression.QuantReg` (IRLS)
     across the canonical 19-quantile grid tau in {0.05, ..., 0.95}, paired with NumPy
     bootstrap (paired XY & paired cluster at tau = 0.50), vectorized Powell (1991) /
     Koenker-Bassett IID SEs, interquantile Wald test, and CFM (2013) decomposition.
     Measures wall-clock `ms` (median of 3 runs on `scale.csv`) and peak RSS `MB`.
  2. Exact LP parity oracle: `scipy.optimize.linprog(..., method="highs-ipm")` on the
     Portnoy-Koenker bounded-variable dual LP `min -y^T a s.t. X^T a = 0, a in [tau-1, tau]`.
     Because `statsmodels.QuantReg` clamps `|resid| < 1e-6` internally, HiGHS-IPM provides
     an exact 1e-10 reference for verifying Koenker-Bassett coefficients, check loss,
     Powell HC SEs, IID SEs, and CFM (2013) group optimality.

Writes results to benchmarks/python_results.json.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy import optimize, stats
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tools.sm_exceptions import IterationLimitWarning

TAUS = np.array([k * 0.05 for k in range(1, 20)], dtype=np.float64)
IQR_TO_SD = 2.0 * float(stats.norm.ppf(0.75))  # 1.3489795003921634
META_COLS = {"cluster", "cluster_id", "group", "group_id", "weight", "weights"}


def peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (platform-aware)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def type1_quantile(values: np.ndarray, tau: float) -> float:
    """Exact left-continuous Type-1 inverse empirical CDF quantile (relative IEEE-754 guard)."""
    n = values.size
    rank = int(np.ceil(float(tau) * (1.0 - 1e-14) * n))
    rank = max(1, min(n, rank))
    idx = rank - 1
    return float(np.partition(values, idx)[idx])


def check_loss_sum(residuals: np.ndarray, tau: float) -> float:
    """Compute sum_i rho_tau(u_i) cleanly in IEEE-754 f64."""
    return float(np.sum(np.where(residuals >= 0.0, tau * residuals, (tau - 1.0) * residuals)))


def hall_sheather_h(n: int, tau: float, alpha: float = 0.05) -> float:
    """Hall & Sheather (1988) quantile-scale bandwidth h_n with boundary halving."""
    z_tau = float(stats.norm.ppf(tau))
    phi_tau = float(stats.norm.pdf(z_tau))
    z_alpha = float(stats.norm.ppf(1.0 - 0.5 * alpha))
    h = (
        (n ** (-1.0 / 3.0))
        * (z_alpha ** (2.0 / 3.0))
        * (((1.5 * phi_tau * phi_tau) / (2.0 * z_tau * z_tau + 1.0)) ** (1.0 / 3.0))
    )
    max_h = 0.99 * min(tau, 1.0 - tau)
    while h >= max_h or tau - h <= 0.0 or tau + h >= 1.0:
        h *= 0.5
    return float(h)


def eval_kernel(z: np.ndarray, kernel: str) -> np.ndarray:
    """Evaluate symmetric smoothing kernel K(z)."""
    if kernel == "gaussian":
        return stats.norm.pdf(z)
    if kernel == "epanechnikov":
        return np.where(np.abs(z) <= 1.0, 0.75 * (1.0 - z * z), 0.0)
    if kernel == "uniform":
        return np.where(np.abs(z) <= 1.0, 0.5, 0.0)
    if kernel == "triangular":
        az = np.abs(z)
        return np.where(az <= 1.0, 1.0 - az, 0.0)
    raise ValueError(f"Unsupported kernel: {kernel}")


def powell_bandwidth_hs(residuals: np.ndarray, tau: float, alpha: float = 0.05) -> float:
    """Residual-scale Powell (1991) bandwidth using Hall-Sheather quantile rule."""
    n = residuals.size
    sd = float(np.std(residuals, ddof=1))
    iqr_sd = (type1_quantile(residuals, 0.75) - type1_quantile(residuals, 0.25)) / IQR_TO_SD
    s_hat = min(sd, iqr_sd) if iqr_sd > 0.0 else sd
    h = hall_sheather_h(n, tau, alpha)
    return float(s_hat * (stats.norm.ppf(tau + h) - stats.norm.ppf(tau - h)))


def powell_bread_inv(
    x: np.ndarray, residuals: np.ndarray, tau: float, kernel: str = "gaussian", alpha: float = 0.05
) -> tuple[np.ndarray, float]:
    """Compute A_n(tau)^{-1} = [(1/c_n) X^T diag(K(u/c_n)) X]^{-1} and bandwidth c_n."""
    c_n = powell_bandwidth_hs(residuals, tau, alpha)
    kw = eval_kernel(residuals / c_n, kernel) / c_n
    a_n = x.T @ (kw[:, None] * x)
    a_inv = np.linalg.inv(a_n)
    return a_inv, c_n


def cluster_scores(
    x: np.ndarray,
    residuals: np.ndarray,
    tau: float,
    clusters: np.ndarray,
    zero_tol: float = 0.0,
    dual_a: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Vectorized cluster score sums S_g(tau) = sum_{i in C_g} a_i(tau) x_i.

    When `dual_a` (the exact KKT optimal dual subgradient in [tau - 1, tau]) is supplied,
    uses it directly (matching Rust qreg-core and guaranteeing sum_g S_g = 0 without 1-ULP
    sign-flip discontinuities at the p exact LP basic zeros). Otherwise falls back to
    `psi_tau(u_i) = tau - 1{u_i < 0}`.
    """
    _, inv = np.unique(clusters, return_inverse=True)
    g_count = int(inv.max()) + 1
    if dual_a is not None:
        psi = np.clip(dual_a, tau - 1.0, tau)
    elif zero_tol > 0.0:
        psi = np.where(residuals < -zero_tol, tau - 1.0, np.where(residuals > zero_tol, tau, 0.0))
    else:
        psi = np.where(residuals < 0.0, tau - 1.0, tau)
    weighted_x = psi[:, None] * x
    scores = np.zeros((g_count, x.shape[1]), dtype=np.float64)
    np.add.at(scores, inv, weighted_x)
    return scores, g_count


def powell_se(
    x: np.ndarray,
    residuals: np.ndarray,
    tau: float,
    kernel: str = "gaussian",
    small_sample_dof: bool = True,
    clusters: np.ndarray | None = None,
    alpha: float = 0.05,
    zero_tol: float = 0.0,
    dual_a: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Powell (1991) HC or cluster-robust sandwich covariance, SEs, and bandwidth."""
    n, p = x.shape
    a_inv, c_n = powell_bread_inv(x, residuals, tau, kernel=kernel, alpha=alpha)
    if clusters is not None:
        scores, g_count = cluster_scores(
            x, residuals, tau, clusters, zero_tol=zero_tol, dual_a=dual_a
        )
        meat = scores.T @ scores
        c_dof = ((g_count / (g_count - 1.0)) * ((n - 1.0) / (n - p))) if small_sample_dof else 1.0
        cov = c_dof * (a_inv @ meat @ a_inv)
    else:
        j_mat = x.T @ x
        c_dof = (n / (n - p)) if small_sample_dof else 1.0
        cov = c_dof * tau * (1.0 - tau) * (a_inv @ j_mat @ a_inv)
    cov = 0.5 * (cov + cov.T)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return cov, se, c_n


def iid_se(
    x: np.ndarray,
    residuals: np.ndarray,
    tau: float,
    small_sample_dof: bool = True,
    alpha: float = 0.05,
) -> tuple[np.ndarray, float]:
    """Compute Koenker-Bassett / Siddiqui (1960) analytic i.i.d. sparsity SEs."""
    n, p = x.shape
    h = hall_sheather_h(n, tau, alpha)
    nz = residuals[np.abs(residuals) > 1e-10]
    src = nz if nz.size > p else residuals
    s_hat = (type1_quantile(src, tau + h) - type1_quantile(src, tau - h)) / (2.0 * h)
    c_dof = (n / (n - p)) if small_sample_dof else 1.0
    xtx_inv = np.linalg.inv(x.T @ x)
    cov = c_dof * (s_hat * s_hat) * tau * (1.0 - tau) * xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return se, h


def interquantile_and_wald(
    x: np.ndarray,
    b_low: np.ndarray,
    r_low: np.ndarray,
    t_low: float,
    b_high: np.ndarray,
    r_high: np.ndarray,
    t_high: float,
    clusters: np.ndarray | None,
    dual_low: np.ndarray | None = None,
    dual_high: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute interquantile difference (t_high - t_low) and joint Wald slope equality test."""
    n, p = x.shape
    a1_inv, _ = powell_bread_inv(x, r_low, t_low, kernel="gaussian")
    a2_inv, _ = powell_bread_inv(x, r_high, t_high, kernel="gaussian")

    if clusters is not None:
        s1, g_count = cluster_scores(x, r_low, t_low, clusters, dual_a=dual_low)
        s2, _ = cluster_scores(x, r_high, t_high, clusters, dual_a=dual_high)
        c_dof = (g_count / (g_count - 1.0)) * ((n - 1.0) / (n - p))
        d_g = s2 @ a2_inv.T - s1 @ a1_inv.T
        cov = c_dof * (d_g.T @ d_g)
        dof = float(g_count - 1)
    else:
        j_mat = x.T @ x
        c_dof = n / (n - p)
        v1 = a1_inv @ j_mat @ a1_inv
        v2 = a2_inv @ j_mat @ a2_inv
        c12 = a1_inv @ j_mat @ a2_inv
        s11 = c_dof * t_low * (1.0 - t_low)
        s22 = c_dof * t_high * (1.0 - t_high)
        s12 = c_dof * (t_low - t_low * t_high)
        cov = s22 * v2 + s11 * v1 - s12 * (c12 + c12.T)
        dof = float(n - p)

    cov = 0.5 * (cov + cov.T)
    diff = b_high - b_low
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_stats = np.where(se > 0.0, diff / se, 0.0)
    p_vals = 2.0 * stats.t.sf(np.abs(t_stats), df=dof)

    start = 1 if p > 1 else 0
    q_rest = p - start
    r_mat = np.zeros((q_rest, p), dtype=np.float64)
    for row in range(q_rest):
        r_mat[row, start + row] = 1.0
    contrast = r_mat @ diff
    v_r = r_mat @ cov @ r_mat.T
    chi2_stat = max(0.0, float(contrast @ np.linalg.solve(v_r, contrast)))
    chi2_pv = float(stats.chi2.sf(chi2_stat, df=q_rest))
    f_stat = chi2_stat / float(q_rest)
    f_pv = float(stats.f.sf(f_stat, dfn=q_rest, dfd=dof))

    iq_dict = {
        "tau_low": float(t_low),
        "tau_high": float(t_high),
        "diff": diff.tolist(),
        "std_errors": se.tolist(),
        "t_stats": t_stats.tolist(),
        "p_values": p_vals.tolist(),
    }
    wald_dict = {
        "num_restrictions": int(q_rest),
        "chi2_stat": chi2_stat,
        "chi2_pvalue": chi2_pv,
        "f_stat": f_stat,
        "denom_dof": dof,
        "f_pvalue": f_pv,
    }
    return iq_dict, wald_dict


def load_dataset(
    csv_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, str, list[str]]:
    """Load CSV matching qreg-cli auto-detection conventions."""
    df = pd.read_csv(csv_path)
    headers = list(df.columns)

    y_col = None
    for pref in ("log_wage", "y", "target", "outcome"):
        for h in headers:
            if h.lower() == pref:
                y_col = h
                break
        if y_col is not None:
            break
    if y_col is None:
        for h in headers:
            if h.lower() not in (META_COLS | {"id"}):
                y_col = h
                break
    if y_col is None:
        y_col = headers[0]

    cluster_col = next(
        (h for h in headers if h != y_col and h.lower() in ("cluster", "cluster_id")), None
    )
    group_col = next(
        (h for h in headers if h != y_col and h.lower() in ("group", "group_id")), None
    )
    weight_col = next(
        (h for h in headers if h != y_col and h.lower() in ("weight", "weights")), None
    )

    skip = {y_col}
    if cluster_col:
        skip.add(cluster_col)
    if group_col:
        skip.add(group_col)
    if weight_col:
        skip.add(weight_col)

    x_cols = [h for h in headers if h not in skip]
    y = df[y_col].to_numpy(dtype=np.float64)
    x = df[x_cols].to_numpy(dtype=np.float64)
    clusters = df[cluster_col].to_numpy(dtype=np.int64) if cluster_col else None
    group = df[group_col].to_numpy(dtype=np.int64) if group_col else None
    return y, x, clusters, group, y_col, x_cols


def split_for_cfm(
    y: np.ndarray, x: np.ndarray, group: np.ndarray, x_names: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]] | None:
    """Match qreg-cli split_dataset_for_cfm column filtering identically."""
    idx0 = np.flatnonzero(group == 0)
    idx1 = np.flatnonzero(group == 1)
    if idx0.size <= 2 or idx1.size <= 2:
        return None

    kept: list[int] = []
    kept_intercept = False
    for j in range(x.shape[1]):
        col0 = x[idx0, j]
        col1 = x[idx1, j]
        const0 = bool(np.all(np.abs(col0 - col0[0]) <= 1e-12))
        const1 = bool(np.all(np.abs(col1 - col1[0]) <= 1e-12))
        if const0 and const1:
            if not kept_intercept and abs(col0[0]) > 1e-12 and abs(col0[0] - col1[0]) <= 1e-12:
                kept.append(j)
                kept_intercept = True
        elif (not const0) and (not const1):
            kept.append(j)

    if not kept or idx0.size <= len(kept) or idx1.size <= len(kept):
        return None

    return (
        y[idx0],
        x[idx0][:, kept],
        y[idx1],
        x[idx1][:, kept],
        [x_names[j] for j in kept],
    )


def counterfactual_quantiles(
    beta_mat: np.ndarray, x_k: np.ndarray, eval_taus: np.ndarray
) -> np.ndarray:
    """Exact discrete counterfactual CDF inversion with equal quadrature weights."""
    vals = (x_k @ beta_mat.T).ravel()
    vals.sort()
    total = vals.size
    out = np.empty(eval_taus.size, dtype=np.float64)
    for k, tau in enumerate(eval_taus):
        idx = int(np.ceil(float(tau) * (1.0 - 1e-14) * total - 1e-12)) - 1
        idx = max(0, min(total - 1, idx))
        out[k] = vals[idx]
    return out


def fit_statsmodels_qreg(
    y: np.ndarray, x: np.ndarray, tau: float, p_tol: float, max_iter: int
) -> tuple[np.ndarray, int]:
    """Fit single quantile regression using statsmodels IRLS QuantReg."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IterationLimitWarning)
        res = QuantReg(y, x).fit(q=float(tau), p_tol=p_tol, max_iter=max_iter, vcov="iid")
    n_warn = sum(1 for w in caught if issubclass(w.category, IterationLimitWarning))
    return np.asarray(res.params, dtype=np.float64), n_warn


def fit_highs_dual_qreg(
    y: np.ndarray, x: np.ndarray, tau: float
) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve exact Koenker-Bassett LP via bounded-variable dual formulation and HiGHS-IPM.

    Returns `(beta, check_loss, dual_a)` where `dual_a = res.x in [tau - 1, tau]^n` is the
    exact KKT optimal dual subgradient satisfying `X^T dual_a = 0`.
    """
    n, p = x.shape
    res = optimize.linprog(
        c=-y,
        A_eq=x.T,
        b_eq=np.zeros(p, dtype=np.float64),
        bounds=[(tau - 1.0, tau)] * n,
        method="highs-ipm",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    if not res.success:
        raise RuntimeError(f"HiGHS-IPM failed at tau={tau}: {res.message}")
    beta = np.asarray(-res.eqlin.marginals, dtype=np.float64)
    dual_a = np.clip(np.asarray(res.x, dtype=np.float64), tau - 1.0, tau)
    obj = check_loss_sum(y - x @ beta, tau)
    return beta, obj, dual_a


def compute_cfm_result(
    y0: np.ndarray,
    x0: np.ndarray,
    y1: np.ndarray,
    x1: np.ndarray,
    kept_names: list[str],
    taus: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> dict[str, Any]:
    """Compute exact discrete CFM (2013) counterfactual decomposition from group QR fits."""
    q00 = counterfactual_quantiles(b0, x0, taus)
    q11 = counterfactual_quantiles(b1, x1, taus)
    q01 = counterfactual_quantiles(b0, x1, taus)
    emp0 = np.array([type1_quantile(y0, float(t)) for t in taus], dtype=np.float64)
    emp1 = np.array([type1_quantile(y1, float(t)) for t in taus], dtype=np.float64)
    total = q11 - q00
    structure = q11 - q01
    composition = q01 - q00
    spec_err = (emp1 - emp0) - total
    group0_losses = [check_loss_sum(y0 - x0 @ b0[k], float(taus[k])) for k in range(taus.size)]
    group1_losses = [check_loss_sum(y1 - x1 @ b1[k], float(taus[k])) for k in range(taus.size)]
    return {
        "n_group0": int(y0.size),
        "n_group1": int(y1.size),
        "covariates": kept_names,
        "eval_taus": taus.tolist(),
        "total_effect": total.tolist(),
        "structure_effect": structure.tolist(),
        "composition_effect": composition.tolist(),
        "specification_error": spec_err.tolist(),
        "group0_check_losses": group0_losses,
        "group1_check_losses": group1_losses,
    }


def attach_full_se_variants(
    x: np.ndarray,
    clusters: np.ndarray | None,
    taus: np.ndarray,
    fits: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    quantiles_out: list[dict[str, Any]],
) -> None:
    """Attach the 5 additional parity-only SE variants outside timed benchmark loops."""
    for entry, tau, (_, resid, dual_a) in zip(quantiles_out, taus, fits, strict=True):
        t_f = float(tau)
        _, pg_a, _ = powell_se(
            x, resid, t_f, kernel="gaussian", small_sample_dof=False, clusters=None
        )
        _, pe_d, _ = powell_se(
            x, resid, t_f, kernel="epanechnikov", small_sample_dof=True, clusters=None
        )
        _, pu_d, _ = powell_se(
            x, resid, t_f, kernel="uniform", small_sample_dof=True, clusters=None
        )
        iid_a, _ = iid_se(x, resid, t_f, small_sample_dof=False)
        pcl_a = (
            powell_se(
                x,
                resid,
                t_f,
                kernel="gaussian",
                small_sample_dof=False,
                clusters=clusters,
                dual_a=dual_a,
            )[1].tolist()
            if clusters is not None
            else None
        )
        entry["powell_gaussian_hs_se_asymp"] = pg_a.tolist()
        entry["powell_epan_hs_se_dof"] = pe_d.tolist()
        entry["powell_uniform_hs_se_dof"] = pu_d.tolist()
        entry["iid_se_asymp"] = iid_a.tolist()
        entry["powell_cluster_gaussian_hs_se_asymp"] = pcl_a


def build_inference_entries(
    y: np.ndarray,
    x: np.ndarray,
    clusters: np.ndarray | None,
    group: np.ndarray | None,
    x_names: list[str],
    taus: np.ndarray,
    fits: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    include_full_se_variants: bool,
    group_fits: tuple[np.ndarray, np.ndarray] | None,
) -> dict[str, Any]:
    """Compute check-loss, SEs, interquantile Wald test, and optional CFM decomposition."""
    quantiles_out: list[dict[str, Any]] = []
    for tau, (beta, resid, dual_a) in zip(taus, fits, strict=True):
        t_f = float(tau)
        cl_loss = check_loss_sum(resid, t_f)
        q0 = type1_quantile(y, t_f)
        null_loss = check_loss_sum(y - q0, t_f)
        pseudo_r1 = (1.0 - cl_loss / null_loss) if null_loss > 0.0 else 0.0

        _, pg_d, bw = powell_se(
            x, resid, t_f, kernel="gaussian", small_sample_dof=True, clusters=None
        )
        _, pcl_d, _ = (
            powell_se(
                x,
                resid,
                t_f,
                kernel="gaussian",
                small_sample_dof=True,
                clusters=clusters,
                dual_a=dual_a,
            )
            if clusters is not None
            else (None, None, bw)
        )
        iid_d, _ = iid_se(x, resid, t_f, small_sample_dof=True)

        entry: dict[str, Any] = {
            "tau": t_f,
            "coefficients": beta.tolist(),
            "check_loss": cl_loss,
            "null_check_loss": null_loss,
            "pseudo_r1": pseudo_r1,
            "powell_gaussian_hs_bandwidth": bw,
            "powell_gaussian_hs_se_dof": pg_d.tolist(),
            "powell_cluster_gaussian_hs_se_dof": pcl_d.tolist() if pcl_d is not None else None,
            "iid_se_dof": iid_d.tolist(),
        }
        quantiles_out.append(entry)

    if include_full_se_variants:
        attach_full_se_variants(x, clusters, taus, fits, quantiles_out)

    i10 = int(np.argmin(np.abs(taus - 0.10)))
    i90 = int(np.argmin(np.abs(taus - 0.90)))
    iq_90_10, wald_90_10 = interquantile_and_wald(
        x,
        fits[i10][0],
        fits[i10][1],
        float(taus[i10]),
        fits[i90][0],
        fits[i90][1],
        float(taus[i90]),
        clusters,
        dual_low=fits[i10][2],
        dual_high=fits[i90][2],
    )

    cfm_res = None
    if group is not None and group_fits is not None:
        split = split_for_cfm(y, x, group, x_names)
        if split is not None:
            y0, x0, y1, x1, kept_names = split
            b0, b1 = group_fits
            cfm_res = compute_cfm_result(y0, x0, y1, x1, kept_names, taus, b0, b1)

    return {
        "quantiles": quantiles_out,
        "interquantile_90_10": iq_90_10,
        "wald_slope_equality_90_10": wald_90_10,
        "counterfactual_cfm2013": cfm_res,
    }


def run_statsmodels_once(
    y: np.ndarray,
    x: np.ndarray,
    clusters: np.ndarray | None,
    group: np.ndarray | None,
    x_names: list[str],
    taus: np.ndarray,
    p_tol: float,
    max_iter: int,
    run_cfm: bool,
) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]]:
    """Execute full 19-quantile statsmodels IRLS benchmark pipeline (fair 1-to-1 with qreg bench)."""
    n_iter_warnings = 0
    t_proc0 = time.perf_counter()
    fits: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
    for tau in taus:
        beta, nw = fit_statsmodels_qreg(y, x, float(tau), p_tol=p_tol, max_iter=max_iter)
        n_iter_warnings += nw
        fits.append((beta, y - x @ beta, None))
    process_ms = (time.perf_counter() - t_proc0) * 1e3

    t_inf0 = time.perf_counter()
    base = build_inference_entries(
        y,
        x,
        clusters,
        group,
        x_names,
        taus,
        fits,
        include_full_se_variants=False,
        group_fits=None,
    )
    inference_ms = (time.perf_counter() - t_inf0) * 1e3

    t_cf0 = time.perf_counter()
    if run_cfm and group is not None:
        split = split_for_cfm(y, x, group, x_names)
        if split is not None:
            y0, x0, y1, x1, kept_names = split
            b0_list = []
            b1_list = []
            for tau in taus:
                b0_k, nw0 = fit_statsmodels_qreg(y0, x0, float(tau), p_tol=p_tol, max_iter=max_iter)
                b1_k, nw1 = fit_statsmodels_qreg(y1, x1, float(tau), p_tol=p_tol, max_iter=max_iter)
                n_iter_warnings += nw0 + nw1
                b0_list.append(b0_k)
                b1_list.append(b1_k)
            base["counterfactual_cfm2013"] = compute_cfm_result(
                y0, x0, y1, x1, kept_names, taus, np.vstack(b0_list), np.vstack(b1_list)
            )
    counterfactual_ms = (time.perf_counter() - t_cf0) * 1e3

    return (
        {
            "process_ms": process_ms,
            "inference_ms": inference_ms,
            "counterfactual_ms": counterfactual_ms,
            "elapsed_ms": process_ms + inference_ms + counterfactual_ms,
            "statsmodels_iteration_warnings": n_iter_warnings,
            **base,
        },
        fits,
    )


def run_highs_oracle(
    y: np.ndarray,
    x: np.ndarray,
    clusters: np.ndarray | None,
    group: np.ndarray | None,
    x_names: list[str],
    taus: np.ndarray,
    include_full_se_variants: bool,
    run_cfm: bool,
) -> dict[str, Any]:
    """Run exact HiGHS-IPM bounded-variable dual LP parity oracle with exact KKT dual scores."""
    t_proc0 = time.perf_counter()
    fits: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
    for tau in taus:
        beta, _, dual_a = fit_highs_dual_qreg(y, x, float(tau))
        fits.append((beta, y - x @ beta, dual_a))
    process_ms = (time.perf_counter() - t_proc0) * 1e3

    t_cf0 = time.perf_counter()
    group_fits = None
    if run_cfm and group is not None:
        split = split_for_cfm(y, x, group, x_names)
        if split is not None:
            y0, x0, y1, x1, _ = split
            b0 = np.vstack([fit_highs_dual_qreg(y0, x0, float(t))[0] for t in taus])
            b1 = np.vstack([fit_highs_dual_qreg(y1, x1, float(t))[0] for t in taus])
            group_fits = (b0, b1)
    counterfactual_ms = (time.perf_counter() - t_cf0) * 1e3

    out = build_inference_entries(
        y,
        x,
        clusters,
        group,
        x_names,
        taus,
        fits,
        include_full_se_variants=include_full_se_variants,
        group_fits=group_fits,
    )
    out["method"] = "scipy_highs_ipm_dual_lp"
    out["process_ms"] = process_ms
    out["counterfactual_ms"] = counterfactual_ms
    out["elapsed_ms"] = process_ms + counterfactual_ms
    return out


def run_paired_bootstrap(
    y: np.ndarray,
    x: np.ndarray,
    tau: float,
    clusters: np.ndarray | None,
    n_reps: int,
    seed: int,
    p_tol: float,
    max_iter: int,
) -> dict[str, Any]:
    """Run paired (XY) and optional paired-cluster bootstrap using NumPy + statsmodels QuantReg."""
    rng = np.random.default_rng(seed)
    n, p = x.shape

    xy_draws = np.empty((n_reps, p), dtype=np.float64)
    for b in range(n_reps):
        idx = rng.integers(0, n, size=n)
        xy_draws[b], _ = fit_statsmodels_qreg(y[idx], x[idx], tau, p_tol=p_tol, max_iter=max_iter)
    xy_se = np.std(xy_draws, axis=0, ddof=1)

    out: dict[str, Any] = {
        "paired_xy": {
            "tau": float(tau),
            "n_reps": int(n_reps),
            "std_errors": xy_se.tolist(),
        }
    }

    if clusters is not None:
        unique_cl, inv = np.unique(clusters, return_inverse=True)
        g_count = int(unique_cl.size)
        members = [np.flatnonzero(inv == g) for g in range(g_count)]
        cl_draws = np.empty((n_reps, p), dtype=np.float64)
        for b in range(n_reps):
            drawn_g = rng.integers(0, g_count, size=g_count)
            idx = np.concatenate([members[g] for g in drawn_g])
            cl_draws[b], _ = fit_statsmodels_qreg(
                y[idx], x[idx], tau, p_tol=p_tol, max_iter=max_iter
            )
        c_dof = np.sqrt(g_count / (g_count - 1.0))
        cl_se = c_dof * np.std(cl_draws, axis=0, ddof=1)
        out["paired_cluster"] = {
            "tau": float(tau),
            "n_reps": int(n_reps),
            "n_clusters": int(g_count),
            "std_errors": cl_se.tolist(),
        }

    return out


def benchmark_dataset(
    name: str,
    csv_path: Path,
    runs: int,
    p_tol: float,
    max_iter: int,
    bootstrap_reps: int,
    seed: int,
    include_full_se_variants: bool,
    run_cfm: bool,
) -> dict[str, Any]:
    """Load dataset, run statsmodels timed baseline, exact HiGHS-IPM oracle, and bootstrap."""
    t_load0 = time.perf_counter()
    y, x, clusters, group, y_name, x_names = load_dataset(csv_path)
    load_ms = (time.perf_counter() - t_load0) * 1e3

    # Native statsmodels SE snapshot at tau=0.50 (Gaussian kernel, Hall-Sheather bw)
    sm_res50 = QuantReg(y, x).fit(
        q=0.50, vcov="robust", kernel="gau", bandwidth="hsheather", p_tol=p_tol, max_iter=max_iter
    )

    run_times_ms: list[float] = []
    last_out: dict[str, Any] | None = None
    last_fits: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] | None = None
    for _ in range(runs):
        out, fits = run_statsmodels_once(
            y,
            x,
            clusters,
            group,
            x_names,
            TAUS,
            p_tol=p_tol,
            max_iter=max_iter,
            run_cfm=run_cfm,
        )
        run_times_ms.append(out["elapsed_ms"])
        last_out = out
        last_fits = fits

    assert last_out is not None and last_fits is not None
    if include_full_se_variants:
        attach_full_se_variants(x, clusters, TAUS, last_fits, last_out["quantiles"])
    median_ms = float(np.median(run_times_ms))

    # Independent exact LP oracle (HiGHS-IPM dual formulation) for 1e-10 numerical parity
    exact_oracle = run_highs_oracle(
        y,
        x,
        clusters,
        group,
        x_names,
        TAUS,
        include_full_se_variants=include_full_se_variants,
        run_cfm=run_cfm,
    )

    boot_res: dict[str, Any] = {}
    boot_ms = 0.0
    if bootstrap_reps >= 2:
        t_b0 = time.perf_counter()
        boot_res = run_paired_bootstrap(
            y, x, 0.50, clusters, n_reps=bootstrap_reps, seed=seed, p_tol=1e-9, max_iter=max_iter
        )
        boot_ms = (time.perf_counter() - t_b0) * 1e3

    n_clusters = int(np.unique(clusters).size) if clusters is not None else None
    return {
        "name": name,
        "input": str(csv_path),
        "method": "statsmodels_QuantReg_IRLS + numpy_bootstrap (+ scipy_highs_ipm_oracle)",
        "n_obs": int(y.size),
        "n_params": int(x.shape[1]),
        "n_clusters": n_clusters,
        "n_quantiles": int(TAUS.size),
        "y_name": y_name,
        "x_names": x_names,
        "taus": TAUS.tolist(),
        "p_tol": p_tol,
        "runs": int(runs),
        "load_ms": load_ms,
        "run_times_ms": run_times_ms,
        "median_ms": median_ms,
        "median_end_to_end_ms": median_ms + load_ms,
        "min_ms": float(np.min(run_times_ms)),
        "max_ms": float(np.max(run_times_ms)),
        "process_ms": last_out["process_ms"],
        "inference_ms": last_out["inference_ms"],
        "counterfactual_ms": last_out["counterfactual_ms"],
        "statsmodels_iteration_warnings": last_out["statsmodels_iteration_warnings"],
        "bootstrap_ms": boot_ms,
        "peak_rss_mb": peak_rss_mb(),
        "statsmodels_tau050_native_se_gau_hs": np.asarray(sm_res50.bse, dtype=np.float64).tolist(),
        "quantiles": last_out["quantiles"],
        "interquantile_90_10": last_out["interquantile_90_10"],
        "wald_slope_equality_90_10": last_out["wald_slope_equality_90_10"],
        "bootstrap_tau_050": boot_res,
        "counterfactual_cfm2013": last_out["counterfactual_cfm2013"],
        "exact_lp_oracle": exact_oracle,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run independent Python quantile regression benchmark and exact LP oracle."
    )
    parser.add_argument(
        "--parity-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "parity.csv",
    )
    parser.add_argument(
        "--scale-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "scale.csv",
    )
    parser.add_argument(
        "--real-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "real_cdc_places_acs.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "python_results.json",
    )
    parser.add_argument("--parity-runs", type=int, default=3)
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--bootstrap-reps", type=int, default=200)
    parser.add_argument("--p-tol", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    results: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "seed": args.seed,
        "p_tol": args.p_tol,
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "statsmodels": statsmodels.__version__,
        },
    }

    parity_res = benchmark_dataset(
        name="parity",
        csv_path=args.parity_csv,
        runs=args.parity_runs,
        p_tol=args.p_tol,
        max_iter=args.max_iter,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
        include_full_se_variants=True,
        run_cfm=True,
    )
    results["parity"] = parity_res

    scale_res = benchmark_dataset(
        name="scale",
        csv_path=args.scale_csv,
        runs=args.scale_runs,
        p_tol=args.p_tol,
        max_iter=args.max_iter,
        bootstrap_reps=0,
        seed=args.seed,
        include_full_se_variants=False,
        run_cfm=True,
    )
    results["scale"] = scale_res
    results["scale_ms_median"] = float(scale_res["median_ms"])

    if args.real_csv.is_file():
        real_res = benchmark_dataset(
            name="real_cdc_places_acs",
            csv_path=args.real_csv,
            runs=args.parity_runs,
            p_tol=args.p_tol,
            max_iter=args.max_iter,
            bootstrap_reps=0,
            seed=args.seed,
            include_full_se_variants=True,
            run_cfm=True,
        )
        results["real_cdc_places_acs"] = real_res

    results["total_wall_ms"] = (time.perf_counter() - t_all0) * 1e3
    results["peak_rss_mb"] = peak_rss_mb()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    compact: dict[str, Any] = {
        "output": str(args.output),
        "parity_sm_ms": round(parity_res["median_ms"], 2),
        "parity_highs_ipm_ms": round(parity_res["exact_lp_oracle"]["elapsed_ms"], 2),
        "parity_bootstrap_ms": round(parity_res["bootstrap_ms"], 2),
        "scale_sm_median_ms": round(scale_res["median_ms"], 2),
        "scale_sm_end_to_end_ms": round(scale_res["median_end_to_end_ms"], 2),
        "scale_sm_runs_ms": [round(v, 2) for v in scale_res["run_times_ms"]],
        "scale_highs_ipm_ms": round(scale_res["exact_lp_oracle"]["elapsed_ms"], 2),
        "peak_rss_mb": round(results["peak_rss_mb"], 2),
    }
    if "real_cdc_places_acs" in results:
        compact["real_sm_ms"] = round(results["real_cdc_places_acs"]["median_ms"], 2)
        compact["real_highs_ipm_ms"] = round(
            results["real_cdc_places_acs"]["exact_lp_oracle"]["elapsed_ms"], 2
        )
    print(json.dumps(compact))


if __name__ == "__main__":
    main()
