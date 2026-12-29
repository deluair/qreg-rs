"""Zero-dependency Python wrapper for the pure-Rust ``qreg-rs`` engine (``qreg-cli``).

Marshals NumPy arrays, Python sequences, Pandas DataFrames, or CSV files to the
compiled Rust ``qreg`` binary and returns structured NumPy-backed estimation
results (coefficients, Powell HC/cluster & IID standard errors, full covariance
matrices, exact Student-t inference, interquantile/Wald tests, and CFM 2013
counterfactual decompositions).

Only the Python standard library and ``numpy`` are required (``pandas`` inputs
are accepted automatically via duck typing when installed).

Quick doctest example
---------------------
>>> import numpy as np
>>> from qreg_py import qreg
>>> rng = np.random.default_rng(42)
>>> n = 300
>>> x1 = rng.normal(size=n)
>>> x2 = rng.uniform(0.0, 2.0, size=n)
>>> cluster = np.repeat(np.arange(15), n // 15)
>>> group = (x2 > 1.0).astype(int)
>>> y = 1.5 + 2.0 * x1 - 0.75 * x2 + 0.4 * group + rng.normal(0.0, 0.25, size=n)
>>> X = np.column_stack([x1, x2])
>>> res = qreg(y, X, taus=0.5, x_names=["x1", "x2"])
>>> res.coefficients.shape
(3,)
>>> bool(np.allclose(res.coefficients, [1.5, 2.0, -0.55], atol=0.25))
True
>>> bool(np.allclose(np.sqrt(np.diag(res.vcov)), res.std_errors, atol=1e-12))
True
>>> proc = qreg(y, X, taus=[0.1, 0.5, 0.9], cluster=cluster, group=group, x_names=["x1", "x2"])
>>> proc.coefficients.shape
(3, 3)
>>> proc.se_type
'powell_cluster'
>>> proc.counterfactual is not None
True
>>> cf = proc.counterfactual
>>> float(np.max(np.abs(cf.total - (cf.structure + cf.composition)))) < 1e-12
True
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

SeType = Literal["powell_hc", "powell_cluster", "iid"]

__all__ = [
    "CounterfactualResult",
    "QregError",
    "QregResult",
    "find_qreg_binary",
    "qreg",
    "qreg_from_csv",
]


class QregError(RuntimeError):
    """Raised when locating or invoking the compiled Rust ``qreg`` binary fails."""


@dataclass(frozen=True)
class CounterfactualResult:
    """Chernozhukov, Fernandez-Val & Melly (2013) counterfactual decomposition."""

    n_group0: int
    n_group1: int
    covariates: list[str]
    eval_taus: np.ndarray
    total: np.ndarray
    structure: np.ndarray
    composition: np.ndarray
    specification_error: np.ndarray
    bootstrap_reps_completed: int
    total_se_sd: np.ndarray | None = None
    total_se_iqr: np.ndarray | None = None
    total_uniform_lower: np.ndarray | None = None
    total_uniform_upper: np.ndarray | None = None
    structure_se_sd: np.ndarray | None = None
    structure_se_iqr: np.ndarray | None = None
    structure_uniform_lower: np.ndarray | None = None
    structure_uniform_upper: np.ndarray | None = None
    composition_se_sd: np.ndarray | None = None
    composition_se_iqr: np.ndarray | None = None
    composition_uniform_lower: np.ndarray | None = None
    composition_uniform_upper: np.ndarray | None = None
    tests: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class QregResult:
    """Quantile regression / quantile process estimation result from ``qreg-rs``.

    When ``qreg()`` is called with a scalar ``taus`` (e.g. ``taus=0.5``),
    ``is_process`` is ``False`` and parameter arrays have shape ``(p,)`` (and
    ``vcov`` has shape ``(p, p)``). When called with a sequence of quantiles or
    ``taus=None`` (canonical 19-quantile grid), ``is_process`` is ``True`` and
    parameter arrays have shape ``(K, p)`` (and ``vcov`` has shape ``(K, p, p)``).
    Use ``coef_matrix`` and ``se_matrix`` when a uniform 2D ``(K, p)`` view is
    desired regardless of ``K``.
    """

    taus: np.ndarray
    y_name: str
    x_names: list[str]
    n_obs: int
    n_params: int
    n_clusters: int | None
    dof: float
    se_type: SeType
    alpha: float
    is_process: bool
    coefficients: np.ndarray
    std_errors: np.ndarray
    powell_hc_se: np.ndarray
    powell_cluster_se: np.ndarray | None
    iid_se: np.ndarray
    vcov: np.ndarray | None
    powell_hc_vcov: np.ndarray | None
    powell_cluster_vcov: np.ndarray | None
    iid_vcov: np.ndarray | None
    t_stats: np.ndarray
    p_values: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    powell_bandwidth: np.ndarray
    check_loss: np.ndarray
    null_check_loss: np.ndarray
    pseudo_r1: np.ndarray
    iterations: np.ndarray
    duality_gap: np.ndarray
    used_preprocessing: np.ndarray
    crossing_diagnostics: dict[str, float]
    interquantile_90_10: dict[str, Any] | None
    wald_slope_equality_90_10: dict[str, Any] | None
    counterfactual: CounterfactualResult | None
    elapsed_ms: float
    total_ms: float
    max_duality_gap: float
    raw: dict[str, Any]

    @property
    def coef_matrix(self) -> np.ndarray:
        """Coefficients always shaped ``(K, p)``."""
        return np.atleast_2d(self.coefficients)

    @property
    def se_matrix(self) -> np.ndarray:
        """Selected standard errors always shaped ``(K, p)``."""
        return np.atleast_2d(self.std_errors)

    def summary(self, tau: float | None = None) -> str:
        """Format a clean publication-style regression summary table."""
        k_len = int(self.taus.shape[0])
        if tau is None:
            idx = int(np.argmin(np.abs(self.taus - 0.5))) if k_len > 1 else 0
        else:
            idx = int(np.argmin(np.abs(self.taus - float(tau))))

        tau_val = float(self.taus[idx])
        coefs = self.coef_matrix[idx]
        ses = self.se_matrix[idx]
        tvals = np.atleast_2d(self.t_stats)[idx]
        pvals = np.atleast_2d(self.p_values)[idx]
        lo = np.atleast_2d(self.ci_lower)[idx]
        hi = np.atleast_2d(self.ci_upper)[idx]
        ci_pct = round((1.0 - self.alpha) * 100.0)

        closs = float(np.atleast_1d(self.check_loss)[idx])
        pr1 = float(np.atleast_1d(self.pseudo_r1)[idx])
        bw = float(np.atleast_1d(self.powell_bandwidth)[idx])
        iters = int(np.atleast_1d(self.iterations)[idx])

        lines = [
            f"qreg-rs Quantile Regression (tau = {tau_val:.4g})",
            (
                f"  Dep. var: {self.y_name} | N = {self.n_obs:,} | p = {self.n_params}"
                + (f" | Clusters = {self.n_clusters}" if self.n_clusters is not None else "")
                + f" | SE: {self.se_type} (df = {self.dof:g})"
            ),
            (
                f"  Check loss = {closs:.6f} | Pseudo-R1 = {pr1:.6f} | "
                f"Powell bw = {bw:.6f} | IP iters = {iters} | "
                f"Elapsed = {self.elapsed_ms:.2f} ms"
            ),
            "-" * 78,
            (
                f"{'Variable':<18} {'Coef.':>10} {'Std. Err.':>10} {'t':>8} "
                f"{'P>|t|':>9} {f'[{ci_pct}% Conf.':>10} {'Interval]':>10}"
            ),
            "-" * 78,
        ]
        for j, name in enumerate(self.x_names):
            lbl = name if len(name) <= 18 else name[:15] + "..."
            lines.append(
                f"{lbl:<18} {coefs[j]:>10.5f} {ses[j]:>10.5f} {tvals[j]:>8.2f} "
                f"{pvals[j]:>9.4g} {lo[j]:>10.5f} {hi[j]:>10.5f}"
            )
        lines.append("-" * 78)
        if k_len > 1:
            lines.append(
                f"Quantile process fitted over K = {k_len} quantiles "
                f"[{self.taus[0]:.2f}, ..., {self.taus[-1]:.2f}]; "
                f"crossings = {int(self.crossing_diagnostics.get('total_crossing_pairs', 0))}."
            )
        if self.wald_slope_equality_90_10 is not None:
            w = self.wald_slope_equality_90_10
            lines.append(
                f"Wald slope equality (0.90 vs 0.10): "
                f"chi2({int(w['num_restrictions'])}) = {w['chi2_stat']:.2f} "
                f"(p = {w['chi2_pvalue']:.3e})"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------
# Exact Student-t CDF & inverse CDF in pure stdlib (zero SciPy dependency)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-300
    eps = 1e-14
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _log_gamma_ratio_half(a: float) -> float:
    """Cancellation-free ``lgamma(a + 0.5) - lgamma(a)`` for large ``a``."""
    if a < 100.0:
        return math.lgamma(a + 0.5) - math.lgamma(a)
    inv_a = 1.0 / a
    inv_a2 = inv_a * inv_a
    # Exact asymptotic series of ln(Gamma(a + 1/2) / Gamma(a))
    return (
        0.5 * math.log(a)
        - 0.125 * inv_a
        + (1.0 / 192.0) * inv_a * inv_a2
        - (1.0 / 3072.0) * inv_a * inv_a2 * inv_a2
    )


def _betainc(a: float, b: float, x: float, one_minus_x: float | None = None) -> float:
    """Regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    omx = (1.0 - x) if one_minus_x is None else one_minus_x
    if b == 0.5:
        log_beta_inv = _log_gamma_ratio_half(a) - 0.5 * math.log(math.pi)
    elif a == 0.5:
        log_beta_inv = _log_gamma_ratio_half(b) - 0.5 * math.log(math.pi)
    else:
        log_beta_inv = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    log_x = math.log1p(-omx) if omx < 0.5 else math.log(x)
    log_omx = math.log1p(-x) if x < 0.5 else math.log(omx)
    bt = math.exp(log_beta_inv + a * log_x + b * log_omx)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, omx) / b


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the standard normal quantile function."""
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _student_t_two_sided_pvalue(t_stat: float, df: float) -> float:
    """Exact two-sided Student-t p-value for statistic ``t_stat`` with ``df`` dof."""
    if not math.isfinite(t_stat):
        return 0.0 if math.isinf(t_stat) else math.nan
    if df <= 0.0 or not math.isfinite(df):
        return math.erfc(abs(t_stat) / math.sqrt(2.0))
    t2 = t_stat * t_stat
    denom = df + t2
    x = df / denom
    omx = t2 / denom
    return min(1.0, max(0.0, _betainc(0.5 * df, 0.5, x, one_minus_x=omx)))


def _student_t_critical(alpha: float, df: float) -> float:
    """Exact two-sided Student-t critical value ``t_{1 - alpha/2, df}``."""
    target_two_sided = alpha
    if df <= 0.0 or not math.isfinite(df):
        return _norm_ppf(1.0 - 0.5 * alpha)
    if abs(df - 1.0) < 1e-12:
        return math.tan(math.pi * (0.5 - 0.5 * alpha))
    if abs(df - 2.0) < 1e-12:
        p = 1.0 - 0.5 * alpha
        return (2.0 * p - 1.0) / math.sqrt(2.0 * p * (1.0 - p))

    z = _norm_ppf(1.0 - 0.5 * alpha)
    z2 = z * z
    # Cornish-Fisher expansion initial guess
    t = z * (
        1.0
        + (z2 + 1.0) / (4.0 * df)
        + (5.0 * z2 * z2 + 16.0 * z2 + 3.0) / (96.0 * df * df)
    )
    log_const = _log_gamma_ratio_half(0.5 * df) - 0.5 * math.log(df * math.pi)
    for _ in range(12):
        # Solve two_sided_p(t) - alpha = 0; derivative w.r.t. t > 0 is -2 * pdf(t)
        p_two = _student_t_two_sided_pvalue(t, df)
        err = p_two - target_two_sided
        if abs(err) < 1e-14:
            break
        pdf = math.exp(log_const - 0.5 * (df + 1.0) * math.log1p((t * t) / df))
        step = err / (2.0 * pdf)
        t_next = t + step
        t = t_next if t_next > 0.0 else 0.5 * t
    return t


# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------


def find_qreg_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled Rust ``qreg`` executable (from crate ``qreg-cli``).

    Search order:
      1. Explicit ``binary`` argument.
      2. ``QREG_BIN`` environment variable.
      3. ``<repo_root>/target/{release,debug}/{qreg,qreg-cli}``.
      4. ``$CARGO_TARGET_DIR/{release,debug}/{qreg,qreg-cli}``.
      5. ``qreg`` or ``qreg-cli`` on ``PATH``.
    """
    exe_names = ("qreg.exe", "qreg", "qreg-cli.exe", "qreg-cli") if os.name == "nt" else (
        "qreg",
        "qreg-cli",
    )

    if binary is not None:
        p = Path(binary).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
        raise QregError(f"Specified qreg binary is not executable: {p}")

    env_bin = os.environ.get("QREG_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
        raise QregError(f"QREG_BIN points to a non-executable path: {p}")

    repo_root = Path(__file__).resolve().parents[2]
    search_dirs: list[Path] = [
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
    ]
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        ct = Path(cargo_target).expanduser()
        search_dirs.extend([ct / "release", ct / "debug"])

    for directory in search_dirs:
        for name in exe_names:
            cand = directory / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand.resolve()

    for name in ("qreg", "qreg-cli"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise QregError(
        "Could not locate the compiled Rust 'qreg' binary. "
        "Build it with `cargo build --release` in the qreg-rs repository "
        "or set the QREG_BIN environment variable."
    )


# ---------------------------------------------------------------------------
# Marshaling helpers
# ---------------------------------------------------------------------------


def _extract_y(y: Any, y_name: str | None) -> tuple[np.ndarray, str]:
    inferred = y_name
    if inferred is None and hasattr(y, "name") and isinstance(y.name, str) and y.name:
        inferred = y.name
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError(f"y must be 1-dimensional, got shape {arr.shape}")
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("y must be non-empty and contain only finite numeric values")
    return arr, inferred or "y"


def _extract_x(X: Any, n_obs: int, x_names: Sequence[str] | None) -> tuple[np.ndarray, list[str]]:
    inferred_names: list[str] | None = None
    if x_names is not None:
        inferred_names = [str(c) for c in x_names]
    elif hasattr(X, "columns"):
        inferred_names = [str(c) for c in X.columns]

    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"X must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[0] != n_obs:
        raise ValueError(f"Row mismatch: y has {n_obs} observations, X has {arr.shape[0]}")
    if arr.shape[1] == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("X must have >= 1 column and contain only finite numeric values")

    p = arr.shape[1]
    if inferred_names is None:
        names = [f"x{j}" for j in range(p)]
    else:
        if len(inferred_names) != p:
            raise ValueError(
                f"Length of x_names ({len(inferred_names)}) does not match X columns ({p})"
            )
        names = inferred_names
    return arr, names


def _extract_1d_optional(
    values: Any, n_obs: int, label: str, *, numeric_only: bool
) -> tuple[np.ndarray | None, bool]:
    if values is None:
        return None, True
    arr = np.asarray(values)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1 or arr.shape[0] != n_obs:
        raise ValueError(f"{label} must be 1D of length {n_obs}, got shape {arr.shape}")
    if numeric_only:
        f_arr = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(f_arr)):
            raise ValueError(f"{label} contains non-finite values")
        return f_arr, True
    if np.issubdtype(arr.dtype, np.number):
        f_arr = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(f_arr)):
            raise ValueError(f"{label} contains non-finite values")
        return f_arr, True
    str_arr = np.asarray([str(v) for v in arr], dtype=object)
    return str_arr, False


def _normalize_taus(taus: float | Sequence[float] | None) -> tuple[list[float] | None, bool]:
    if taus is None:
        return None, True
    if isinstance(taus, (int, float, np.floating, np.integer)):
        t = float(taus)
        if not (0.0 < t < 1.0):
            raise ValueError(f"tau must lie strictly in (0, 1), got {t}")
        return [t], False
    t_list = [float(t) for t in taus]
    if not t_list:
        raise ValueError("taus sequence cannot be empty")
    for idx, t in enumerate(t_list):
        if not (0.0 < t < 1.0):
            raise ValueError(f"taus[{idx}] = {t} must lie strictly in (0, 1)")
        if idx > 0 and t <= t_list[idx - 1]:
            raise ValueError("taus must be strictly increasing")
    return t_list, True


def _write_temp_csv(
    csv_path: Path,
    y_arr: np.ndarray,
    x_arr: np.ndarray,
    weights_arr: np.ndarray | None,
    cluster_arr: np.ndarray | None,
    cluster_numeric: bool,
    group_arr: np.ndarray | None,
    group_numeric: bool,
) -> tuple[list[str], str, list[str], str | None, str | None, str | None]:
    y_col = "__qreg_y__"
    x_cols = [f"__qreg_x{j}__" for j in range(x_arr.shape[1])]
    w_col = "__qreg_w__" if weights_arr is not None else None
    cl_col = "__qreg_cl__" if cluster_arr is not None else None
    grp_col = "__qreg_grp__" if group_arr is not None else None

    headers = [y_col, *x_cols]
    if w_col is not None:
        headers.append(w_col)
    if cl_col is not None:
        headers.append(cl_col)
    if grp_col is not None:
        headers.append(grp_col)

    all_numeric = cluster_numeric and group_numeric
    if all_numeric:
        cols: list[np.ndarray] = [y_arr[:, None], x_arr]
        if weights_arr is not None:
            cols.append(weights_arr[:, None])
        if cluster_arr is not None:
            cols.append(cluster_arr[:, None])
        if group_arr is not None:
            cols.append(group_arr[:, None])
        mat = np.hstack(cols)
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            np.savetxt(
                fh,
                mat,
                delimiter=",",
                fmt="%.17g",
                header=",".join(headers),
                comments="",
            )
    else:
        n_obs = y_arr.shape[0]
        p = x_arr.shape[1]
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for i in range(n_obs):
                row: list[Any] = [repr(float(y_arr[i]))]
                row.extend(repr(float(x_arr[i, j])) for j in range(p))
                if weights_arr is not None:
                    row.append(repr(float(weights_arr[i])))
                if cluster_arr is not None:
                    row.append(
                        repr(float(cluster_arr[i])) if cluster_numeric else str(cluster_arr[i])
                    )
                if group_arr is not None:
                    row.append(
                        repr(float(group_arr[i])) if group_numeric else str(group_arr[i])
                    )
                writer.writerow(row)

    return headers, y_col, x_cols, w_col, cl_col, grp_col


def _parse_counterfactual(
    raw_cf: dict[str, Any] | None, name_map: dict[str, str]
) -> CounterfactualResult | None:
    if raw_cf is None:
        return None

    def _opt_arr(section: dict[str, Any], key: str) -> np.ndarray | None:
        val = section.get(key)
        return None if val is None else np.asarray(val, dtype=np.float64)

    tot = raw_cf["total_effect"]
    st = raw_cf["structure_effect"]
    comp = raw_cf["composition_effect"]
    covs = [name_map.get(c, c) for c in raw_cf.get("covariates", [])]
    return CounterfactualResult(
        n_group0=int(raw_cf["n_group0"]),
        n_group1=int(raw_cf["n_group1"]),
        covariates=covs,
        eval_taus=np.asarray(raw_cf["eval_taus"], dtype=np.float64),
        total=np.asarray(tot["point"], dtype=np.float64),
        structure=np.asarray(st["point"], dtype=np.float64),
        composition=np.asarray(comp["point"], dtype=np.float64),
        specification_error=np.asarray(raw_cf["specification_error"], dtype=np.float64),
        bootstrap_reps_completed=int(raw_cf.get("bootstrap_reps_completed", 0)),
        total_se_sd=_opt_arr(tot, "se_sd"),
        total_se_iqr=_opt_arr(tot, "se_iqr"),
        total_uniform_lower=_opt_arr(tot, "uniform_lower"),
        total_uniform_upper=_opt_arr(tot, "uniform_upper"),
        structure_se_sd=_opt_arr(st, "se_sd"),
        structure_se_iqr=_opt_arr(st, "se_iqr"),
        structure_uniform_lower=_opt_arr(st, "uniform_lower"),
        structure_uniform_upper=_opt_arr(st, "uniform_upper"),
        composition_se_sd=_opt_arr(comp, "se_sd"),
        composition_se_iqr=_opt_arr(comp, "se_iqr"),
        composition_uniform_lower=_opt_arr(comp, "uniform_lower"),
        composition_uniform_upper=_opt_arr(comp, "uniform_upper"),
        tests=raw_cf.get("tests") or None,
    )


def _parse_estimate_json(
    payload: dict[str, Any],
    *,
    is_process: bool,
    se: SeType | None,
    alpha: float,
    y_name_override: str | None = None,
    x_name_map: dict[str, str] | None = None,
) -> QregResult:
    name_map = x_name_map or {}
    y_name = y_name_override or str(payload["y_name"])
    x_names = [name_map.get(c, c) for c in payload["x_names"]]
    n_obs = int(payload["n_obs"])
    n_params = int(payload["n_params"])
    n_clusters_raw = payload.get("n_clusters")
    n_clusters = None if n_clusters_raw is None else int(n_clusters_raw)

    estimates: list[dict[str, Any]] = payload["estimates"]
    taus = np.asarray([e["tau"] for e in estimates], dtype=np.float64)
    coefs = np.asarray([e["coefficients"] for e in estimates], dtype=np.float64)
    hc_se = np.asarray([e["powell_hc_se"] for e in estimates], dtype=np.float64)
    iid_se = np.asarray([e["iid_se"] for e in estimates], dtype=np.float64)
    has_cluster = all(e.get("powell_cluster_se") is not None for e in estimates)
    cl_se = (
        np.asarray([e["powell_cluster_se"] for e in estimates], dtype=np.float64)
        if has_cluster
        else None
    )

    has_hc_vcov = all(e.get("powell_hc_vcov") is not None for e in estimates)
    hc_vcov = (
        np.asarray([e["powell_hc_vcov"] for e in estimates], dtype=np.float64)
        if has_hc_vcov
        else None
    )
    has_cl_vcov = all(e.get("powell_cluster_vcov") is not None for e in estimates)
    cl_vcov = (
        np.asarray([e["powell_cluster_vcov"] for e in estimates], dtype=np.float64)
        if has_cl_vcov
        else None
    )
    has_iid_vcov = all(e.get("iid_vcov") is not None for e in estimates)
    iid_vcov = (
        np.asarray([e["iid_vcov"] for e in estimates], dtype=np.float64)
        if has_iid_vcov
        else None
    )

    if se is None:
        chosen_se: SeType = "powell_cluster" if cl_se is not None else "powell_hc"
    else:
        chosen_se = se
    if chosen_se == "powell_cluster":
        if cl_se is None:
            raise ValueError("se='powell_cluster' requested, but no cluster column was supplied")
        selected_se = cl_se
        selected_vcov = cl_vcov
        dof = float(n_clusters - 1) if n_clusters is not None else float(n_obs - n_params)
    elif chosen_se == "powell_hc":
        selected_se = hc_se
        selected_vcov = hc_vcov
        dof = float(n_obs - n_params)
    elif chosen_se == "iid":
        selected_se = iid_se
        selected_vcov = iid_vcov
        dof = float(n_obs - n_params)
    else:
        raise ValueError(f"Unsupported se type: {chosen_se!r}")

    with np.errstate(divide="ignore", invalid="ignore"):
        t_stats = np.where(selected_se > 0.0, coefs / selected_se, np.nan)
    p_values = np.empty_like(t_stats)
    for k in range(t_stats.shape[0]):
        for j in range(t_stats.shape[1]):
            p_values[k, j] = _student_t_two_sided_pvalue(float(t_stats[k, j]), dof)
    t_crit = _student_t_critical(alpha, dof)
    ci_lower = coefs - t_crit * selected_se
    ci_upper = coefs + t_crit * selected_se

    bw = np.asarray([e["powell_bandwidth"] for e in estimates], dtype=np.float64)
    closs = np.asarray([e["check_loss"] for e in estimates], dtype=np.float64)
    nloss = np.asarray([e["null_check_loss"] for e in estimates], dtype=np.float64)
    pr1 = np.asarray([e["pseudo_r1"] for e in estimates], dtype=np.float64)
    iters = np.asarray([e["iterations"] for e in estimates], dtype=np.int64)
    dgap = np.asarray([e["duality_gap"] for e in estimates], dtype=np.float64)
    preproc = np.asarray([bool(e["used_preprocessing"]) for e in estimates], dtype=bool)

    def _maybe_squeeze(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None or is_process:
            return arr
        return arr[0]

    iq_raw = payload.get("interquantile_90_10")
    iq_parsed = (
        {
            "tau_low": float(iq_raw["tau_low"]),
            "tau_high": float(iq_raw["tau_high"]),
            "x_names": x_names,
            "diff": np.asarray(iq_raw["diff"], dtype=np.float64),
            "std_errors": np.asarray(iq_raw["std_errors"], dtype=np.float64),
            "t_stats": np.asarray(iq_raw["t_stats"], dtype=np.float64),
            "p_values": np.asarray(iq_raw["p_values"], dtype=np.float64),
        }
        if iq_raw is not None
        else None
    )

    return QregResult(
        taus=taus,
        y_name=y_name,
        x_names=x_names,
        n_obs=n_obs,
        n_params=n_params,
        n_clusters=n_clusters,
        dof=dof,
        se_type=chosen_se,
        alpha=alpha,
        is_process=is_process,
        coefficients=coefs if is_process else coefs[0],
        std_errors=selected_se if is_process else selected_se[0],
        powell_hc_se=hc_se if is_process else hc_se[0],
        powell_cluster_se=_maybe_squeeze(cl_se),
        iid_se=iid_se if is_process else iid_se[0],
        vcov=_maybe_squeeze(selected_vcov),
        powell_hc_vcov=_maybe_squeeze(hc_vcov),
        powell_cluster_vcov=_maybe_squeeze(cl_vcov),
        iid_vcov=_maybe_squeeze(iid_vcov),
        t_stats=t_stats if is_process else t_stats[0],
        p_values=p_values if is_process else p_values[0],
        ci_lower=ci_lower if is_process else ci_lower[0],
        ci_upper=ci_upper if is_process else ci_upper[0],
        powell_bandwidth=bw if is_process else bw[:1],
        check_loss=closs if is_process else closs[:1],
        null_check_loss=nloss if is_process else nloss[:1],
        pseudo_r1=pr1 if is_process else pr1[:1],
        iterations=iters if is_process else iters[:1],
        duality_gap=dgap if is_process else dgap[:1],
        used_preprocessing=preproc if is_process else preproc[:1],
        crossing_diagnostics=dict(payload.get("crossing_diagnostics", {})),
        interquantile_90_10=iq_parsed,
        wald_slope_equality_90_10=payload.get("wald_slope_equality_90_10"),
        counterfactual=_parse_counterfactual(payload.get("counterfactual"), name_map),
        elapsed_ms=float(payload["elapsed_ms"]),
        total_ms=float(payload["total_ms"]),
        max_duality_gap=float(payload["max_duality_gap"]),
        raw=payload,
    )


def _invoke_qreg_cli(
    bin_path: Path,
    csv_path: Path,
    json_path: Path,
    *,
    y_col: str | None = None,
    x_cols: Sequence[str] | None = None,
    weight_col: str | None = None,
    cluster_col: str | None = None,
    group_col: str | None = None,
    add_intercept: bool = False,
    tau_list: list[float] | None = None,
    tol: float = 1e-10,
    threads: int | None = None,
    preprocess: bool = True,
    bootstrap_reps: int = 0,
    seed: int = 2026,
    include_vcov: bool = True,
) -> dict[str, Any]:
    cmd: list[str] = [
        str(bin_path),
        "estimate",
        "--input",
        str(csv_path),
        "--output",
        str(json_path),
        "--tol",
        f"{tol:.17g}",
        "--seed",
        str(int(seed)),
    ]
    if y_col is not None:
        cmd.extend(["--y-col", y_col])
    if x_cols is not None:
        cmd.extend(["--x-cols", ",".join(x_cols)])
    if weight_col is not None:
        cmd.extend(["--weight-col", weight_col])
    if cluster_col is not None:
        cmd.extend(["--cluster-col", cluster_col])
    if group_col is not None:
        cmd.extend(["--group-col", group_col])
    if add_intercept:
        cmd.append("--add-intercept")
    if tau_list is not None:
        if len(tau_list) == 1:
            cmd.extend(["--tau", f"{tau_list[0]:.17g}"])
        else:
            cmd.extend(["--taus", ",".join(f"{t:.17g}" for t in tau_list)])
    if threads is not None:
        cmd.extend(["--threads", str(int(threads))])
    if not preprocess:
        cmd.append("--no-preprocess")
    if bootstrap_reps > 0:
        cmd.extend(["--bootstrap-reps", str(int(bootstrap_reps))])
    if include_vcov:
        cmd.append("--vcov")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise QregError(f"qreg-cli failed ({proc.returncode}): {err}")

    if json_path.is_file():
        return json.loads(json_path.read_text(encoding="utf-8"))
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def qreg(
    y: Any,
    X: Any,
    *,
    taus: float | Sequence[float] | None = 0.5,
    weights: Any = None,
    cluster: Any = None,
    group: Any = None,
    add_intercept: bool = True,
    x_names: Sequence[str] | None = None,
    y_name: str | None = None,
    se: SeType | None = None,
    alpha: float = 0.05,
    tol: float = 1e-10,
    threads: int | None = None,
    preprocess: bool = True,
    bootstrap_reps: int = 0,
    seed: int = 2026,
    include_vcov: bool = True,
    binary: str | os.PathLike[str] | None = None,
) -> QregResult:
    """Estimate quantile regression, quantile process, and CFM (2013) decomposition.

    Parameters
    ----------
    y : 1D array-like or pandas.Series
        Outcome vector of length ``n``.
    X : 2D (or 1D) array-like or pandas.DataFrame
        Design matrix of shape ``(n, p)``.
    taus : float, sequence of float, or None, default 0.5
        Single quantile level (e.g. ``0.5``), strictly increasing quantile grid
        (e.g. ``[0.1, 0.25, 0.5, 0.75, 0.9]``), or ``None`` for the canonical
        19-quantile grid ``0.05, 0.10, ..., 0.95``.
    weights : 1D array-like, optional
        Strictly positive observation weights.
    cluster : 1D array-like, optional
        Cluster identifiers (integer or string) for Parente-Santos Silva (2016)
        cluster-robust Powell kernel sandwich SEs.
    group : 1D array-like, optional
        Binary (0/1 or two-level categorical) group indicator to also compute
        Chernozhukov, Fernandez-Val & Melly (2013) counterfactual decomposition.
    add_intercept : bool, default True
        Prepend a constant ``1.0`` intercept column if no constant column exists
        in ``X``.
    x_names, y_name : sequence of str / str, optional
        Explicit variable labels (inferred automatically from Pandas objects).
    se : {'powell_hc', 'powell_cluster', 'iid'}, optional
        Primary SE/covariance matrix to populate ``std_errors``, ``vcov``,
        ``t_stats``, ``p_values``, and confidence intervals. Defaults to
        ``'powell_cluster'`` when ``cluster`` is provided, else ``'powell_hc'``.
    alpha : float, default 0.05
        Two-sided significance level for confidence intervals (``0.05`` -> 95%).
    tol : float, default 1e-10
        Frisch-Newton interior-point convergence tolerance.
    threads : int, optional
        Worker threads for Rust ``std::thread::scope`` (default: all CPUs).
    preprocess : bool, default True
        Enable Portnoy-Koenker (1997) exact globbing preprocessing for ``n >= 4000``.
    bootstrap_reps : int, default 0
        Bootstrap replications for CFM counterfactual uniform bands & KS/CMS tests.
    seed : int, default 2026
        Deterministic PRNG seed.
    include_vcov : bool, default True
        Pass ``--vcov`` to ``qreg-cli`` to return full ``p x p`` covariance matrices.
    binary : str or Path, optional
        Explicit path to the compiled ``qreg`` executable.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    y_arr, resolved_y_name = _extract_y(y, y_name)
    x_arr, resolved_x_names = _extract_x(X, y_arr.shape[0], x_names)
    w_arr, _ = _extract_1d_optional(weights, y_arr.shape[0], "weights", numeric_only=True)
    if w_arr is not None and np.any(w_arr <= 0.0):
        raise ValueError("weights must be strictly positive")
    cl_arr, cl_num = _extract_1d_optional(cluster, y_arr.shape[0], "cluster", numeric_only=False)
    grp_arr, grp_num = _extract_1d_optional(group, y_arr.shape[0], "group", numeric_only=False)
    tau_list, is_process = _normalize_taus(taus)

    bin_path = find_qreg_binary(binary)
    with tempfile.TemporaryDirectory(prefix="qreg_py_") as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "input.csv"
        json_path = tmp / "output.json"
        _, y_col, x_cols, w_col, cl_col, grp_col = _write_temp_csv(
            csv_path, y_arr, x_arr, w_arr, cl_arr, cl_num, grp_arr, grp_num
        )
        payload = _invoke_qreg_cli(
            bin_path,
            csv_path,
            json_path,
            y_col=y_col,
            x_cols=x_cols,
            weight_col=w_col,
            cluster_col=cl_col,
            group_col=grp_col,
            add_intercept=add_intercept,
            tau_list=tau_list,
            tol=tol,
            threads=threads,
            preprocess=preprocess,
            bootstrap_reps=bootstrap_reps,
            seed=seed,
            include_vcov=include_vcov,
        )

    name_map = dict(zip(x_cols, resolved_x_names))
    return _parse_estimate_json(
        payload,
        is_process=is_process,
        se=se,
        alpha=alpha,
        y_name_override=resolved_y_name,
        x_name_map=name_map,
    )


def qreg_from_csv(
    csv_path: str | os.PathLike[str],
    *,
    y_col: str | None = None,
    x_cols: Sequence[str] | None = None,
    weight_col: str | None = None,
    cluster_col: str | None = None,
    group_col: str | None = None,
    add_intercept: bool = False,
    taus: float | Sequence[float] | None = None,
    se: SeType | None = None,
    alpha: float = 0.05,
    tol: float = 1e-10,
    threads: int | None = None,
    preprocess: bool = True,
    bootstrap_reps: int = 0,
    seed: int = 2026,
    include_vcov: bool = True,
    binary: str | os.PathLike[str] | None = None,
) -> QregResult:
    """Stream an existing CSV file directly into Rust ``qreg`` with zero Python copy."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    src = Path(csv_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"CSV file not found: {src}")
    tau_list, is_process = _normalize_taus(taus)
    bin_path = find_qreg_binary(binary)
    with tempfile.TemporaryDirectory(prefix="qreg_py_csv_") as tmpdir:
        json_path = Path(tmpdir) / "output.json"
        payload = _invoke_qreg_cli(
            bin_path,
            src,
            json_path,
            y_col=y_col,
            x_cols=x_cols,
            weight_col=weight_col,
            cluster_col=cluster_col,
            group_col=group_col,
            add_intercept=add_intercept,
            tau_list=tau_list,
            tol=tol,
            threads=threads,
            preprocess=preprocess,
            bootstrap_reps=bootstrap_reps,
            seed=seed,
            include_vcov=include_vcov,
        )
    return _parse_estimate_json(payload, is_process=is_process, se=se, alpha=alpha)


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    n_obs = 2_000
    education = rng.normal(13.5, 2.5, size=n_obs)
    experience = rng.uniform(0.0, 35.0, size=n_obs)
    union = rng.binomial(1, 0.35, size=n_obs).astype(np.float64)
    clusters = rng.integers(0, 40, size=n_obs)
    # Heteroskedastic Mincer wage DGP: returns to schooling rise at upper quantiles,
    # union premium compresses wage dispersion.
    u = rng.normal(0.0, 1.0, size=n_obs)
    log_wage = (
        1.2
        + (0.08 + 0.01 * u) * education
        + 0.025 * experience
        + (0.18 - 0.06 * u) * union
        + 0.25 * u
    )
    X_mat = np.column_stack([education, experience, union])

    result = qreg(
        log_wage,
        X_mat,
        taus=[0.10, 0.25, 0.50, 0.75, 0.90],
        cluster=clusters,
        group=union.astype(int),
        x_names=["education", "experience", "union"],
        y_name="log_wage",
    )
    print(result.summary(tau=0.50))
    if result.counterfactual is not None:
        cf = result.counterfactual
        print("\nCFM (2013) Union vs Non-Union Counterfactual Decomposition:")
        print(f"  {'tau':>6} {'Total':>10} {'Structure':>10} {'Composit.':>10} {'SpecErr':>10}")
        for k, tau_v in enumerate(cf.eval_taus):
            print(
                f"  {tau_v:>6.2f} {cf.total[k]:>+10.5f} {cf.structure[k]:>+10.5f} "
                f"{cf.composition[k]:>+10.5f} {cf.specification_error[k]:>+10.5f}"
            )
