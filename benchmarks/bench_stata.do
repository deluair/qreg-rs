*! bench_stata.do — Independent StataNow 19.5 SE Reference Oracle & Benchmark for qreg-rs
*!
*! Cross-checks qreg-rs and benchmarks/bench_python.py against StataNow 19.5 SE using
*! ONLY standard built-in Stata commands (`qreg`, `sqreg`, `bootstrap`) and compiled Mata
*! (`mata set matastrict on`) — zero SSC or third-party Stata packages.
*!
*! Implements the exact mathematical specification in `docs/MATH_SPEC.md`:
*!   1. Koenker-Bassett (1978) quantile regression across tau in {0.05, ..., 0.95}
*!      via built-in Stata `qreg` (double-precision CSV ingest via `asdouble`),
*!      check-loss objective V(tau), null check loss, and Koenker-Machado pseudo-R^1.
*!   2. Powell (1991) kernel sandwich covariance (Gaussian, Epanechnikov, Uniform)
*!      with Hall-Sheather (1988) bandwidth and exact small-sample / asymptotic DOF,
*!      Parente-Santos Silva (2016) cluster-robust Powell sandwich SEs, and
*!      Koenker-Bassett / Siddiqui (1960) analytic i.i.d. sparsity SEs.
*!   3. Interquantile (0.90 - 0.10) difference inference and joint Wald slope equality test.
*!   4. Bootstrap SEs at tau = 0.50 via built-in Stata `sqreg` (paired XY, B=200) and
*!      `bootstrap ..., cluster(...) idcluster(...)` (paired cluster, B=200).
*!   5. Chernozhukov, Fernandez-Val & Melly (2013) counterfactual decomposition via
*!      built-in Stata `qreg` group fits and exact discrete quantile inversion.
*!
*! Run from repository root:
*!   stata-se -b do benchmarks/bench_stata.do

clear all
set more off
set linesize 255
set type double
set seed 42
timer clear

* Support running from either repo root or benchmarks/ subdirectory
capture confirm file "benchmarks/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        cd ..
    }
}

* ============================================================================
* 0. Variable Auto-Detection Program (matches qreg-cli & bench_python.py)
* ============================================================================

capture program drop qreg_detect_vars
program define qreg_detect_vars
    version 19.5
    syntax

    quietly ds
    local allvars "`r(varlist)'"

    local y_col ""
    foreach pref in log_wage y target outcome {
        if "`y_col'" == "" {
            foreach v of local allvars {
                if lower("`v'") == "`pref'" {
                    local y_col "`v'"
                    continue, break
                }
            }
        }
    }
    if "`y_col'" == "" {
        foreach v of local allvars {
            local vl = lower("`v'")
            if !inlist("`vl'", "id", "cluster", "cluster_id", "group", "group_id", "weight", "weights") {
                local y_col "`v'"
                continue, break
            }
        }
    }
    if "`y_col'" == "" {
        gettoken y_col : allvars
    }

    local cluster_col ""
    local group_col ""
    local weight_col ""
    foreach v of local allvars {
        if "`v'" == "`y_col'" continue
        local vl = lower("`v'")
        if "`cluster_col'" == "" & inlist("`vl'", "cluster", "cluster_id") {
            local cluster_col "`v'"
        }
        if "`group_col'" == "" & inlist("`vl'", "group", "group_id") {
            local group_col "`v'"
        }
        if "`weight_col'" == "" & inlist("`vl'", "weight", "weights") {
            local weight_col "`v'"
        }
    }

    local x_cols ""
    local qreg_xvars ""
    local intercept_idx = 0
    local x_pos = 0
    foreach v of local allvars {
        if "`v'" == "`y_col'" | "`v'" == "`cluster_col'" | "`v'" == "`group_col'" | "`v'" == "`weight_col'" {
            continue
        }
        local x_pos = `x_pos' + 1
        local x_cols "`x_cols' `v'"

        quietly summarize `v', meanonly
        if `intercept_idx' == 0 & abs(r(min) - 1) <= 1e-12 & abs(r(max) - 1) <= 1e-12 {
            local intercept_idx = `x_pos'
        }
        else {
            local qreg_xvars "`qreg_xvars' `v'"
        }
    }

    local x_cols = strtrim("`x_cols'")
    local qreg_xvars = strtrim("`qreg_xvars'")

    c_local QREG_YCOL "`y_col'"
    c_local QREG_XCOLS "`x_cols'"
    c_local QREG_XVARS "`qreg_xvars'"
    c_local QREG_INT_IDX "`intercept_idx'"
    c_local QREG_CLCOL "`cluster_col'"
    c_local QREG_GRPCOL "`group_col'"
    c_local QREG_WCOL "`weight_col'"
end

* ============================================================================
* 1. Mata Kernels: JSON Writer, Powell/IID Inference, Wald, and CFM (2013)
* ============================================================================

mata:
mata set matastrict on

struct JsonWriter {
    string scalar fh_name
    string scalar buf
    real scalar indent
}

void jw_init(struct JsonWriter scalar jw, string scalar fh_name)
{
    jw.fh_name = fh_name
    jw.buf = ""
    jw.indent = 0
}

void jw_flush(struct JsonWriter scalar jw)
{
    if (strlen(jw.buf) > 0) {
        st_strscalar("_jbuf", jw.buf)
        stata("file write " + jw.fh_name + " (_jbuf)")
        jw.buf = ""
    }
}

void jw_raw(struct JsonWriter scalar jw, string scalar s)
{
    jw.buf = jw.buf + s
    if (strlen(jw.buf) >= 16384) {
        jw_flush(jw)
    }
}

void jw_line(struct JsonWriter scalar jw, string scalar s)
{
    string scalar pad
    pad = ""
    if (jw.indent > 0) {
        pad = " " * (2 * jw.indent)
    }
    jw_raw(jw, pad + s + char(10))
}

string scalar j_escape(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    out = subinstr(out, char(9), "\t", .)
    return(`"""' + out + `"""')
}

string scalar j_num(real scalar x)
{
    string scalar s
    if (missing(x)) return("null")
    if (x == 0) return("0")
    s = strtrim(strofreal(x, "%24.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    s = subinstr(s, ".e", ".0e", .)
    s = subinstr(s, ".E", ".0E", .)
    if (substr(s, strlen(s), 1) == ".") {
        s = s + "0"
    }
    return(s)
}

string scalar j_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%21.0f")))
}

string scalar j_num_vec(real vector v)
{
    real scalar i, n
    string scalar s
    n = length(v)
    if (n == 0) return("[]")
    s = "[" + j_num(v[1])
    for (i = 2; i <= n; i++) {
        s = s + ", " + j_num(v[i])
    }
    return(s + "]")
}

string scalar j_str_vec(string vector v)
{
    real scalar i, n
    string scalar s
    n = length(v)
    if (n == 0) return("[]")
    s = "[" + j_escape(v[1])
    for (i = 2; i <= n; i++) {
        s = s + ", " + j_escape(v[i])
    }
    return(s + "]")
}

// Reorder Stata e(b) rowvector [slopes..., _cons] into X column order
real rowvector reorder_stata_b(real rowvector b_raw, real scalar int_idx)
{
    real scalar p
    real rowvector out
    p = cols(b_raw)
    if (int_idx <= 0 | int_idx >= p) {
        return(b_raw)
    }
    out = J(1, p, 0)
    if (int_idx == 1) {
        out[1] = b_raw[p]
        if (p > 1) {
            out[2..p] = b_raw[1..(p - 1)]
        }
    }
    else {
        out[1..(int_idx - 1)] = b_raw[1..(int_idx - 1)]
        out[int_idx] = b_raw[p]
        out[(int_idx + 1)..p] = b_raw[int_idx..(p - 1)]
    }
    return(out)
}

real scalar type1_quantile(real colvector values, real scalar tau)
{
    real scalar n, rk
    real colvector sv
    n = length(values)
    sv = sort(values, 1)
    rk = ceil(tau * (1 - 1e-14) * n)
    if (rk < 1) rk = 1
    if (rk > n) rk = n
    return(sv[rk])
}

real scalar check_loss_sum(real colvector residuals, real scalar tau)
{
    return(colsum(residuals :* (tau :- (residuals :< 0))))
}

real scalar hall_sheather_h(real scalar n, real scalar tau, real scalar alpha)
{
    real scalar z_tau, phi_tau, z_alpha, h, max_h
    z_tau = invnormal(tau)
    phi_tau = normalden(z_tau)
    z_alpha = invnormal(1 - 0.5 * alpha)
    h = (n^(-1 / 3)) * (z_alpha^(2 / 3)) * (((1.5 * phi_tau * phi_tau) / (2 * z_tau * z_tau + 1))^(1 / 3))
    max_h = 0.99 * min((tau, 1 - tau))
    while (h >= max_h | tau - h <= 0 | tau + h >= 1) {
        h = 0.5 * h
    }
    return(h)
}

real colvector eval_kernel(real colvector z, string scalar kname)
{
    real colvector az
    if (kname == "gaussian") {
        return(normalden(z))
    }
    if (kname == "epanechnikov") {
        return((abs(z) :<= 1) :* (0.75 :* (1 :- z :* z)))
    }
    if (kname == "uniform") {
        return((abs(z) :<= 1) :* 0.5)
    }
    if (kname == "triangular") {
        az = abs(z)
        return((az :<= 1) :* (1 :- az))
    }
    _error(3498, "Unsupported kernel: " + kname)
}

real scalar powell_bandwidth_hs(real colvector residuals, real scalar tau, real scalar alpha)
{
    real scalar n, sd, iqr_to_sd, iqr_sd, s_hat, h
    real colvector d
    n = length(residuals)
    d = residuals :- mean(residuals)
    sd = sqrt(cross(d, d) / (n - 1))
    iqr_to_sd = 2 * invnormal(0.75)
    iqr_sd = (type1_quantile(residuals, 0.75) - type1_quantile(residuals, 0.25)) / iqr_to_sd
    s_hat = (iqr_sd > 0 ? min((sd, iqr_sd)) : sd)
    h = hall_sheather_h(n, tau, alpha)
    return(s_hat * (invnormal(tau + h) - invnormal(tau - h)))
}

struct BreadResult {
    real matrix A_inv
    real scalar c_n
}

struct BreadResult scalar powell_bread_inv(
    real matrix X,
    real colvector residuals,
    real scalar tau,
    string scalar kname,
    real scalar alpha
)
{
    struct BreadResult scalar br
    real colvector kw
    real matrix A_n, A_inv
    br.c_n = powell_bandwidth_hs(residuals, tau, alpha)
    kw = eval_kernel(residuals / br.c_n, kname) / br.c_n
    A_n = cross(X, kw, X)
    A_inv = invsym(A_n)
    br.A_inv = 0.5 * (A_inv + A_inv')
    return(br)
}

struct ClusterMap {
    real scalar has_clusters
    real scalar G
    real colvector ord
    real matrix info
}

struct ClusterMap scalar build_cluster_map(real colvector clusters)
{
    struct ClusterMap scalar cm
    real colvector cl_s
    if (length(clusters) == 0) {
        cm.has_clusters = 0
        cm.G = 0
        cm.ord = J(0, 1, .)
        cm.info = J(0, 2, .)
        return(cm)
    }
    cm.has_clusters = 1
    cm.ord = order(clusters, 1)
    cl_s = clusters[cm.ord]
    cm.info = panelsetup(cl_s, 1)
    cm.G = rows(cm.info)
    return(cm)
}

real matrix cluster_scores(
    real matrix X_ord,
    real colvector residuals,
    real scalar tau,
    struct ClusterMap scalar cm
)
{
    real colvector psi_ord
    psi_ord = (tau :- (residuals :< 0))[cm.ord]
    return(panelsum(psi_ord :* X_ord, cm.info))
}

struct PowellOut {
    real matrix cov
    real rowvector se
    real scalar c_n
}

struct PowellOut scalar compute_powell_se(
    real matrix X,
    real matrix X_ord,
    real matrix J_mat,
    real colvector residuals,
    real scalar tau,
    string scalar kname,
    real scalar small_dof,
    struct ClusterMap scalar cm,
    real scalar alpha
)
{
    struct BreadResult scalar br
    struct PowellOut scalar out
    real scalar n, p, c_dof
    real matrix scores, meat, cov
    n = rows(X)
    p = cols(X)
    br = powell_bread_inv(X, residuals, tau, kname, alpha)
    if (cm.has_clusters) {
        scores = cluster_scores(X_ord, residuals, tau, cm)
        meat = cross(scores, scores)
        c_dof = (small_dof ? ((cm.G / (cm.G - 1)) * ((n - 1) / (n - p))) : 1)
        cov = c_dof * (br.A_inv * meat * br.A_inv)
    }
    else {
        c_dof = (small_dof ? (n / (n - p)) : 1)
        cov = c_dof * tau * (1 - tau) * (br.A_inv * J_mat * br.A_inv)
    }
    cov = 0.5 * (cov + cov')
    out.cov = cov
    out.se = sqrt(rowmax((diagonal(cov), J(p, 1, 0))))'
    out.c_n = br.c_n
    return(out)
}

real rowvector compute_iid_se(
    real matrix XtX_inv,
    real colvector residuals,
    real scalar n,
    real scalar p,
    real scalar tau,
    real scalar small_dof,
    real scalar alpha
)
{
    real scalar h, s_hat, c_dof
    real colvector nz, src
    real matrix cov
    h = hall_sheather_h(n, tau, alpha)
    nz = select(residuals, abs(residuals) :> 1e-10)
    src = (length(nz) > p ? nz : residuals)
    s_hat = (type1_quantile(src, tau + h) - type1_quantile(src, tau - h)) / (2 * h)
    c_dof = (small_dof ? (n / (n - p)) : 1)
    cov = c_dof * (s_hat * s_hat) * tau * (1 - tau) * XtX_inv
    return(sqrt(rowmax((diagonal(cov), J(p, 1, 0))))')
}

struct IqWaldOut {
    real scalar tau_low
    real scalar tau_high
    real rowvector diff
    real rowvector se
    real rowvector t_stats
    real rowvector p_values
    real scalar num_restrictions
    real scalar chi2_stat
    real scalar chi2_pvalue
    real scalar f_stat
    real scalar denom_dof
    real scalar f_pvalue
}

struct IqWaldOut scalar compute_interquantile_and_wald(
    real matrix X,
    real matrix X_ord,
    real matrix J_mat,
    real rowvector b_low,
    real colvector r_low,
    real scalar t_low,
    real rowvector b_high,
    real colvector r_high,
    real scalar t_high,
    struct ClusterMap scalar cm,
    real scalar alpha
)
{
    struct BreadResult scalar br1, br2
    struct IqWaldOut scalar res
    real scalar n, p, c_dof, dof, s11, s22, s12, start_col, q_rest, row_i
    real matrix s1, s2, v1, v2, c12, cov, R, V_r
    real colvector contrast
    real rowvector diff, se, t_stats, p_vals

    n = rows(X)
    p = cols(X)

    br1 = powell_bread_inv(X, r_low, t_low, "gaussian", alpha)
    br2 = powell_bread_inv(X, r_high, t_high, "gaussian", alpha)

    if (cm.has_clusters) {
        s1 = cluster_scores(X_ord, r_low, t_low, cm)
        s2 = cluster_scores(X_ord, r_high, t_high, cm)
        c_dof = (cm.G / (cm.G - 1)) * ((n - 1) / (n - p))
        v1 = br1.A_inv * cross(s1, s1) * br1.A_inv
        v2 = br2.A_inv * cross(s2, s2) * br2.A_inv
        c12 = br1.A_inv * cross(s1, s2) * br2.A_inv
        cov = c_dof * (v2 + v1 - c12 - c12')
        dof = cm.G - 1
    }
    else {
        c_dof = n / (n - p)
        v1 = br1.A_inv * J_mat * br1.A_inv
        v2 = br2.A_inv * J_mat * br2.A_inv
        c12 = br1.A_inv * J_mat * br2.A_inv
        s11 = c_dof * t_low * (1 - t_low)
        s22 = c_dof * t_high * (1 - t_high)
        s12 = c_dof * (t_low - t_low * t_high)
        cov = s22 * v2 + s11 * v1 - s12 * (c12 + c12')
        dof = n - p
    }
    cov = 0.5 * (cov + cov')
    diff = b_high - b_low
    se = sqrt(rowmax((diagonal(cov), J(p, 1, 0))))'
    t_stats = J(1, p, 0)
    p_vals = J(1, p, 1)
    for (row_i = 1; row_i <= p; row_i++) {
        if (se[row_i] > 0) {
            t_stats[row_i] = diff[row_i] / se[row_i]
        }
        p_vals[row_i] = 2 * ttail(dof, abs(t_stats[row_i]))
    }

    start_col = (p > 1 ? 2 : 1)
    q_rest = p - start_col + 1
    R = J(q_rest, p, 0)
    for (row_i = 1; row_i <= q_rest; row_i++) {
        R[row_i, start_col + row_i - 1] = 1
    }
    contrast = R * diff'
    V_r = R * cov * R'
    res.chi2_stat = max((0, contrast' * lusolve(V_r, contrast)))
    res.num_restrictions = q_rest
    res.chi2_pvalue = chi2tail(q_rest, res.chi2_stat)
    res.f_stat = res.chi2_stat / q_rest
    res.denom_dof = dof
    res.f_pvalue = Ftail(q_rest, dof, res.f_stat)

    res.tau_low = t_low
    res.tau_high = t_high
    res.diff = diff
    res.se = se
    res.t_stats = t_stats
    res.p_values = p_vals
    return(res)
}

struct CfmSplit {
    real scalar valid
    real scalar n0
    real scalar n1
    real colvector idx0
    real colvector idx1
    real colvector Y0
    real matrix X0
    real colvector Y1
    real matrix X1
    string rowvector kept_names
    string scalar qreg_xvars
    real scalar int_idx
}

struct CfmSplit scalar split_for_cfm(
    real colvector Y,
    real matrix X,
    real colvector group,
    string rowvector x_names
)
{
    struct CfmSplit scalar sp
    real scalar p, j, const0, const1, kept_int, idx_k
    real colvector c0, c1, kept_cols
    string scalar qvars

    sp.valid = 0
    if (length(group) == 0) return(sp)

    sp.idx0 = selectindex(group :== 0)
    sp.idx1 = selectindex(group :== 1)
    sp.n0 = length(sp.idx0)
    sp.n1 = length(sp.idx1)
    if (sp.n0 <= 2 | sp.n1 <= 2) return(sp)

    p = cols(X)
    kept_cols = J(1, 0, .)
    kept_int = 0
    for (j = 1; j <= p; j++) {
        c0 = X[sp.idx0, j]
        c1 = X[sp.idx1, j]
        const0 = (max(abs(c0 :- c0[1])) <= 1e-12)
        const1 = (max(abs(c1 :- c1[1])) <= 1e-12)
        if (const0 & const1) {
            if (!kept_int & abs(c0[1]) > 1e-12 & abs(c0[1] - c1[1]) <= 1e-12) {
                kept_cols = (kept_cols, j)
                kept_int = j
            }
        }
        else if ((!const0) & (!const1)) {
            kept_cols = (kept_cols, j)
        }
    }
    if (cols(kept_cols) == 0 | sp.n0 <= cols(kept_cols) | sp.n1 <= cols(kept_cols)) {
        return(sp)
    }

    sp.Y0 = Y[sp.idx0]
    sp.Y1 = Y[sp.idx1]
    sp.X0 = X[sp.idx0, kept_cols]
    sp.X1 = X[sp.idx1, kept_cols]
    sp.kept_names = x_names[kept_cols]
    sp.int_idx = 0
    qvars = ""
    for (idx_k = 1; idx_k <= cols(kept_cols); idx_k++) {
        if (kept_cols[idx_k] == kept_int) {
            sp.int_idx = idx_k
        }
        else {
            qvars = qvars + " " + sp.kept_names[idx_k]
        }
    }
    sp.qreg_xvars = strtrim(qvars)
    sp.valid = 1
    return(sp)
}

real rowvector counterfactual_quantiles(real matrix B_mat, real matrix X_k, real rowvector eval_taus)
{
    real colvector vals
    real rowvector out
    real scalar total, k, idx
    vals = vec(X_k * B_mat')
    vals = sort(vals, 1)
    total = length(vals)
    out = J(1, cols(eval_taus), 0)
    for (k = 1; k <= cols(eval_taus); k++) {
        idx = ceil(eval_taus[k] * (1 - 1e-14) * total - 1e-12)
        if (idx < 1) idx = 1
        if (idx > total) idx = total
        out[k] = vals[idx]
    }
    return(out)
}

struct QuantileEntry {
    real scalar tau
    real rowvector coefs
    real scalar check_loss
    real scalar null_check_loss
    real scalar pseudo_r1
    real scalar powell_bw
    real rowvector powell_gau_dof
    real rowvector powell_cl_gau_dof
    real rowvector iid_dof
    real rowvector powell_gau_asymp
    real rowvector powell_epan_dof
    real rowvector powell_unif_dof
    real rowvector iid_asymp
    real rowvector powell_cl_gau_asymp
}

struct CfmResult {
    real scalar valid
    real scalar n_group0
    real scalar n_group1
    string rowvector covariates
    real rowvector eval_taus
    real rowvector total_effect
    real rowvector structure_effect
    real rowvector composition_effect
    real rowvector specification_error
    real rowvector group0_check_losses
    real rowvector group1_check_losses
}

struct DatasetBundle {
    string scalar name
    string scalar input_path
    string scalar method
    real scalar n_obs
    real scalar n_params
    real scalar n_clusters
    real scalar n_quantiles
    string scalar y_name
    string rowvector x_names
    real rowvector taus
    real scalar p_tol
    real scalar runs
    real scalar load_ms
    real rowvector run_times_ms
    real scalar median_ms
    real scalar median_end_to_end_ms
    real scalar min_ms
    real scalar max_ms
    real scalar process_ms
    real scalar inference_ms
    real scalar counterfactual_ms
    real scalar bootstrap_ms
    real scalar full_se_variants
    real scalar has_clusters
    struct QuantileEntry rowvector quantiles
    struct IqWaldOut scalar iq_90_10
    struct IqWaldOut scalar wald_90_10
    real scalar has_boot_xy
    real rowvector boot_xy_se
    real scalar boot_xy_reps
    real scalar has_boot_cl
    real rowvector boot_cl_se_scaled
    real rowvector boot_cl_se_raw
    real scalar boot_cl_reps
    real scalar boot_cl_g
    struct CfmResult scalar cfm
    real scalar max_qreg_loss_diff_vs_mata
    real scalar native_kbwidth_50
    real rowvector native_gau_se_50
    real rowvector native_iid_se_50
}

struct DatasetBundle scalar infer_and_assemble_bundle(
    string scalar ds_name,
    string scalar input_path,
    string scalar y_name,
    string rowvector x_names,
    real colvector Y,
    real matrix X,
    real colvector clusters,
    real colvector group,
    real rowvector taus,
    real matrix B_hat,
    real rowvector stata_losses,
    real rowvector stata_null_losses,
    real rowvector stata_r2p,
    real scalar full_se_variants,
    real matrix B0_cf,
    real rowvector g0_losses,
    real matrix B1_cf,
    real rowvector g1_losses,
    struct CfmSplit scalar sp,
    real scalar process_ms,
    real scalar load_ms
)
{
    struct DatasetBundle scalar db
    struct ClusterMap scalar cm
    struct PowellOut scalar pg_d, pcl_d, pg_a, pe_d, pu_d, pcl_a
    real matrix X_ord, J_mat, XtX_inv
    real colvector resid, emp0, emp1
    real rowvector q00, q11, q01, iid_d, iid_a
    real scalar K, n, p, k, t_f, alpha, max_ld
    real scalar i10, i90

    alpha = 0.05
    n = rows(X)
    p = cols(X)
    K = cols(taus)

    struct ClusterMap scalar cm_empty
    cm_empty.has_clusters = 0
    cm_empty.G = 0
    cm_empty.ord = J(0, 1, .)
    cm_empty.info = J(0, 2, .)

    timer_clear(31)
    timer_on(31)

    cm = build_cluster_map(clusters)
    J_mat = cross(X, X)
    XtX_inv = invsym(J_mat)
    X_ord = (cm.has_clusters ? X[cm.ord, .] : J(0, 0, .))

    db.quantiles = QuantileEntry(K)
    max_ld = 0
    for (k = 1; k <= K; k++) {
        t_f = taus[k]
        resid = Y - X * B_hat[k, .]'
        max_ld = max((max_ld, abs(check_loss_sum(resid, t_f) - stata_losses[k])))

        pg_d = compute_powell_se(X, X_ord, J_mat, resid, t_f, "gaussian", 1, cm_empty, alpha)
        if (cm.has_clusters) {
            pcl_d = compute_powell_se(X, X_ord, J_mat, resid, t_f, "gaussian", 1, cm, alpha)
        }
        iid_d = compute_iid_se(XtX_inv, resid, n, p, t_f, 1, alpha)

        db.quantiles[k].tau = t_f
        db.quantiles[k].coefs = B_hat[k, .]
        db.quantiles[k].check_loss = stata_losses[k]
        db.quantiles[k].null_check_loss = stata_null_losses[k]
        db.quantiles[k].pseudo_r1 = stata_r2p[k]
        db.quantiles[k].powell_bw = pg_d.c_n
        db.quantiles[k].powell_gau_dof = pg_d.se
        db.quantiles[k].powell_cl_gau_dof = (cm.has_clusters ? pcl_d.se : J(1, 0, .))
        db.quantiles[k].iid_dof = iid_d

        if (full_se_variants) {
            pg_a = compute_powell_se(X, X_ord, J_mat, resid, t_f, "gaussian", 0, cm_empty, alpha)
            pe_d = compute_powell_se(X, X_ord, J_mat, resid, t_f, "epanechnikov", 1, cm_empty, alpha)
            pu_d = compute_powell_se(X, X_ord, J_mat, resid, t_f, "uniform", 1, cm_empty, alpha)
            iid_a = compute_iid_se(XtX_inv, resid, n, p, t_f, 0, alpha)
            db.quantiles[k].powell_gau_asymp = pg_a.se
            db.quantiles[k].powell_epan_dof = pe_d.se
            db.quantiles[k].powell_unif_dof = pu_d.se
            db.quantiles[k].iid_asymp = iid_a
            if (cm.has_clusters) {
                pcl_a = compute_powell_se(X, X_ord, J_mat, resid, t_f, "gaussian", 0, cm, alpha)
                db.quantiles[k].powell_cl_gau_asymp = pcl_a.se
            }
            else {
                db.quantiles[k].powell_cl_gau_asymp = J(1, 0, .)
            }
        }
    }

    i10 = 2
    i90 = 18
    db.iq_90_10 = compute_interquantile_and_wald(
        X, X_ord, J_mat,
        B_hat[i10, .], Y - X * B_hat[i10, .]', taus[i10],
        B_hat[i90, .], Y - X * B_hat[i90, .]', taus[i90],
        cm, alpha
    )
    db.wald_90_10 = db.iq_90_10

    timer_off(31)
    db.inference_ms = timer_value(31)[1] * 1000.0

    timer_clear(32)
    timer_on(32)
    db.cfm.valid = 0
    if (sp.valid & rows(B0_cf) == K & rows(B1_cf) == K) {
        q00 = counterfactual_quantiles(B0_cf, sp.X0, taus)
        q11 = counterfactual_quantiles(B1_cf, sp.X1, taus)
        q01 = counterfactual_quantiles(B0_cf, sp.X1, taus)
        emp0 = J(K, 1, 0)
        emp1 = J(K, 1, 0)
        for (k = 1; k <= K; k++) {
            emp0[k] = type1_quantile(sp.Y0, taus[k])
            emp1[k] = type1_quantile(sp.Y1, taus[k])
        }
        db.cfm.valid = 1
        db.cfm.n_group0 = sp.n0
        db.cfm.n_group1 = sp.n1
        db.cfm.covariates = sp.kept_names
        db.cfm.eval_taus = taus
        db.cfm.total_effect = q11 - q00
        db.cfm.structure_effect = q11 - q01
        db.cfm.composition_effect = q01 - q00
        db.cfm.specification_error = (emp1' - emp0') - db.cfm.total_effect
        db.cfm.group0_check_losses = g0_losses
        db.cfm.group1_check_losses = g1_losses
    }
    timer_off(32)

    db.name = ds_name
    db.input_path = input_path
    db.method = "StataNow_qreg_sqreg + mata_powell_cfm2013"
    db.n_obs = n
    db.n_params = p
    db.n_clusters = (cm.has_clusters ? cm.G : .)
    db.n_quantiles = K
    db.y_name = y_name
    db.x_names = x_names
    db.taus = taus
    db.p_tol = 1e-10
    db.runs = 1
    db.load_ms = load_ms
    db.process_ms = process_ms
    db.counterfactual_ms = timer_value(32)[1] * 1000.0
    db.bootstrap_ms = 0
    db.full_se_variants = full_se_variants
    db.has_clusters = cm.has_clusters
    db.has_boot_xy = 0
    db.has_boot_cl = 0
    db.max_qreg_loss_diff_vs_mata = max_ld
    return(db)
}

void jw_write_iq_wald(struct JsonWriter scalar jw, real scalar base_ind, struct IqWaldOut scalar iw, real scalar comma_after)
{
    jw.indent = base_ind
    jw_line(jw, `""interquantile_90_10": {"')
    jw.indent = base_ind + 1
    jw_line(jw, `""tau_low": "' + j_num(iw.tau_low) + ",")
    jw_line(jw, `""tau_high": "' + j_num(iw.tau_high) + ",")
    jw_line(jw, `""diff": "' + j_num_vec(iw.diff) + ",")
    jw_line(jw, `""std_errors": "' + j_num_vec(iw.se) + ",")
    jw_line(jw, `""t_stats": "' + j_num_vec(iw.t_stats) + ",")
    jw_line(jw, `""p_values": "' + j_num_vec(iw.p_values))
    jw.indent = base_ind
    jw_line(jw, "},")

    jw_line(jw, `""wald_slope_equality_90_10": {"')
    jw.indent = base_ind + 1
    jw_line(jw, `""num_restrictions": "' + j_int(iw.num_restrictions) + ",")
    jw_line(jw, `""chi2_stat": "' + j_num(iw.chi2_stat) + ",")
    jw_line(jw, `""chi2_pvalue": "' + j_num(iw.chi2_pvalue) + ",")
    jw_line(jw, `""f_stat": "' + j_num(iw.f_stat) + ",")
    jw_line(jw, `""denom_dof": "' + j_num(iw.denom_dof) + ",")
    jw_line(jw, `""f_pvalue": "' + j_num(iw.f_pvalue))
    jw.indent = base_ind
    jw_line(jw, "}" + (comma_after ? "," : ""))
}

void jw_write_dataset_block(
    struct JsonWriter scalar jw,
    real scalar base_ind,
    string scalar key_name,
    struct DatasetBundle scalar db,
    real scalar comma_after
)
{
    real scalar k, K

    jw.indent = base_ind
    jw_line(jw, j_escape(key_name) + ": {")
    jw.indent = base_ind + 1

    jw_line(jw, `""name": "' + j_escape(db.name) + ",")
    jw_line(jw, `""input": "' + j_escape(db.input_path) + ",")
    jw_line(jw, `""method": "' + j_escape(db.method) + ",")
    jw_line(jw, `""n_obs": "' + j_int(db.n_obs) + ",")
    jw_line(jw, `""n_params": "' + j_int(db.n_params) + ",")
    jw_line(jw, `""n_clusters": "' + j_int(db.n_clusters) + ",")
    jw_line(jw, `""n_quantiles": "' + j_int(db.n_quantiles) + ",")
    jw_line(jw, `""y_name": "' + j_escape(db.y_name) + ",")
    jw_line(jw, `""x_names": "' + j_str_vec(db.x_names) + ",")
    jw_line(jw, `""taus": "' + j_num_vec(db.taus) + ",")
    jw_line(jw, `""p_tol": "' + j_num(db.p_tol) + ",")
    jw_line(jw, `""runs": "' + j_int(db.runs) + ",")
    jw_line(jw, `""load_ms": "' + j_num(db.load_ms) + ",")
    jw_line(jw, `""run_times_ms": "' + j_num_vec(db.run_times_ms) + ",")
    jw_line(jw, `""median_ms": "' + j_num(db.median_ms) + ",")
    jw_line(jw, `""median_end_to_end_ms": "' + j_num(db.median_end_to_end_ms) + ",")
    jw_line(jw, `""min_ms": "' + j_num(db.min_ms) + ",")
    jw_line(jw, `""max_ms": "' + j_num(db.max_ms) + ",")
    jw_line(jw, `""process_ms": "' + j_num(db.process_ms) + ",")
    jw_line(jw, `""inference_ms": "' + j_num(db.inference_ms) + ",")
    jw_line(jw, `""counterfactual_ms": "' + j_num(db.counterfactual_ms) + ",")
    jw_line(jw, `""bootstrap_ms": "' + j_num(db.bootstrap_ms) + ",")
    jw_line(jw, `""stata_qreg_tau050_native_se_gau_hs": "' + j_num_vec(db.native_gau_se_50) + ",")

    // quantiles array
    K = db.n_quantiles
    jw_line(jw, `""quantiles": ["')
    for (k = 1; k <= K; k++) {
        jw.indent = base_ind + 2
        jw_line(jw, "{")
        jw.indent = base_ind + 3
        jw_line(jw, `""tau": "' + j_num(db.quantiles[k].tau) + ",")
        jw_line(jw, `""coefficients": "' + j_num_vec(db.quantiles[k].coefs) + ",")
        jw_line(jw, `""check_loss": "' + j_num(db.quantiles[k].check_loss) + ",")
        jw_line(jw, `""null_check_loss": "' + j_num(db.quantiles[k].null_check_loss) + ",")
        jw_line(jw, `""pseudo_r1": "' + j_num(db.quantiles[k].pseudo_r1) + ",")
        jw_line(jw, `""powell_gaussian_hs_bandwidth": "' + j_num(db.quantiles[k].powell_bw) + ",")
        jw_line(jw, `""powell_gaussian_hs_se_dof": "' + j_num_vec(db.quantiles[k].powell_gau_dof) + ",")
        if (db.has_clusters) {
            jw_line(jw, `""powell_cluster_gaussian_hs_se_dof": "' + j_num_vec(db.quantiles[k].powell_cl_gau_dof) + ",")
        }
        else {
            jw_line(jw, `""powell_cluster_gaussian_hs_se_dof": null,"')
        }
        if (db.full_se_variants) {
            jw_line(jw, `""iid_se_dof": "' + j_num_vec(db.quantiles[k].iid_dof) + ",")
            jw_line(jw, `""powell_gaussian_hs_se_asymp": "' + j_num_vec(db.quantiles[k].powell_gau_asymp) + ",")
            jw_line(jw, `""powell_epan_hs_se_dof": "' + j_num_vec(db.quantiles[k].powell_epan_dof) + ",")
            jw_line(jw, `""powell_uniform_hs_se_dof": "' + j_num_vec(db.quantiles[k].powell_unif_dof) + ",")
            jw_line(jw, `""iid_se_asymp": "' + j_num_vec(db.quantiles[k].iid_asymp) + ",")
            if (db.has_clusters) {
                jw_line(jw, `""powell_cluster_gaussian_hs_se_asymp": "' + j_num_vec(db.quantiles[k].powell_cl_gau_asymp))
            }
            else {
                jw_line(jw, `""powell_cluster_gaussian_hs_se_asymp": null"')
            }
        }
        else {
            jw_line(jw, `""iid_se_dof": "' + j_num_vec(db.quantiles[k].iid_dof))
        }
        jw.indent = base_ind + 2
        jw_line(jw, "}" + (k < K ? "," : ""))
    }
    jw.indent = base_ind + 1
    jw_line(jw, "],")

    jw_write_iq_wald(jw, base_ind + 1, db.iq_90_10, 1)

    // bootstrap_tau_050
    jw.indent = base_ind + 1
    if (!db.has_boot_xy & !db.has_boot_cl) {
        jw_line(jw, `""bootstrap_tau_050": {},"')
    }
    else {
        jw_line(jw, `""bootstrap_tau_050": {"')
        jw.indent = base_ind + 2
        if (db.has_boot_xy) {
            jw_line(jw, `""paired_xy": {"')
            jw.indent = base_ind + 3
            jw_line(jw, `""tau": 0.5,"')
            jw_line(jw, `""n_reps": "' + j_int(db.boot_xy_reps) + ",")
            jw_line(jw, `""std_errors": "' + j_num_vec(db.boot_xy_se))
            jw.indent = base_ind + 2
            jw_line(jw, "}" + (db.has_boot_cl ? "," : ""))
        }
        if (db.has_boot_cl) {
            jw_line(jw, `""paired_cluster": {"')
            jw.indent = base_ind + 3
            jw_line(jw, `""tau": 0.5,"')
            jw_line(jw, `""n_reps": "' + j_int(db.boot_cl_reps) + ",")
            jw_line(jw, `""n_clusters": "' + j_int(db.boot_cl_g) + ",")
            jw_line(jw, `""std_errors": "' + j_num_vec(db.boot_cl_se_scaled))
            jw.indent = base_ind + 2
            jw_line(jw, "}")
        }
        jw.indent = base_ind + 1
        jw_line(jw, "},")
    }

    // counterfactual_cfm2013
    jw.indent = base_ind + 1
    if (!db.cfm.valid) {
        jw_line(jw, `""counterfactual_cfm2013": null"')
    }
    else {
        jw_line(jw, `""counterfactual_cfm2013": {"')
        jw.indent = base_ind + 2
        jw_line(jw, `""n_group0": "' + j_int(db.cfm.n_group0) + ",")
        jw_line(jw, `""n_group1": "' + j_int(db.cfm.n_group1) + ",")
        jw_line(jw, `""covariates": "' + j_str_vec(db.cfm.covariates) + ",")
        jw_line(jw, `""eval_taus": "' + j_num_vec(db.cfm.eval_taus) + ",")
        jw_line(jw, `""total_effect": "' + j_num_vec(db.cfm.total_effect) + ",")
        jw_line(jw, `""structure_effect": "' + j_num_vec(db.cfm.structure_effect) + ",")
        jw_line(jw, `""composition_effect": "' + j_num_vec(db.cfm.composition_effect) + ",")
        jw_line(jw, `""specification_error": "' + j_num_vec(db.cfm.specification_error) + ",")
        jw_line(jw, `""group0_check_losses": "' + j_num_vec(db.cfm.group0_check_losses) + ",")
        jw_line(jw, `""group1_check_losses": "' + j_num_vec(db.cfm.group1_check_losses))
        jw.indent = base_ind + 1
        jw_line(jw, "}")
    }

    jw.indent = base_ind
    jw_line(jw, "}" + (comma_after ? "," : ""))
}

struct RunState {
    real rowvector taus
    real colvector Y
    real matrix X
    string rowvector xnames
    real colvector cl
    real colvector grp
    real scalar int_idx
    struct CfmSplit scalar sp
    real rowvector runs_ms
    real scalar cum_ms
    real scalar p
    real matrix B
    real rowvector loss
    real rowvector nloss
    real rowvector r2p
    real scalar native_kb50
    real rowvector native_gse50
    real matrix B0
    real rowvector g0_loss
    real matrix B1
    real rowvector g1_loss
    struct DatasetBundle scalar db
}

void qr_init_state(
    struct RunState scalar st,
    string scalar ycol,
    string scalar xcols,
    string scalar clcol,
    string scalar grpcol,
    real scalar int_idx
)
{
    st.taus = (1..19) :* 0.05
    st.Y = st_data(., ycol)
    st.X = st_data(., tokens(xcols))
    st.xnames = tokens(xcols)
    st.cl = (clcol != "" ? st_data(., clcol) : J(0, 1, .))
    st.grp = (grpcol != "" ? st_data(., grpcol) : J(0, 1, .))
    st.int_idx = int_idx
    st.p = cols(st.X)
    st.sp = split_for_cfm(st.Y, st.X, st.grp, st.xnames)
    st.runs_ms = J(1, 0, .)
    st.cum_ms = 0
}

void qr_begin_run(struct RunState scalar st)
{
    st.B = J(19, st.p, .)
    st.loss = J(1, 19, .)
    st.nloss = J(1, 19, .)
    st.r2p = J(1, 19, .)
    st.native_kb50 = .
    st.native_gse50 = J(1, st.p, .)
}

void qr_store_qreg(struct RunState scalar st, real scalar k)
{
    real matrix v_raw
    st.B[k, .] = reorder_stata_b(st_matrix("e(b)"), st.int_idx)
    st.loss[k] = st_numscalar("e(sum_adev)")
    st.nloss[k] = st_numscalar("e(sum_rdev)")
    st.r2p[k] = st_numscalar("e(r2_p)")
    if (k == 10) {
        st.native_kb50 = st_numscalar("e(kbwidth)")
        v_raw = st_matrix("e(V)")
        st.native_gse50 = reorder_stata_b(sqrt(rowmax((diagonal(v_raw), J(st.p, 1, 0))))', st.int_idx)
    }
}

void qr_prep_cfm(struct RunState scalar st)
{
    real scalar p_cf
    st_local("_sp_valid", strofreal(st.sp.valid))
    st_local("_cf_xvars", st.sp.qreg_xvars)
    if (st.sp.valid) {
        p_cf = cols(st.sp.X0)
        st.B0 = J(19, p_cf, .)
        st.B1 = J(19, p_cf, .)
    }
    else {
        st.B0 = J(0, 0, .)
        st.B1 = J(0, 0, .)
    }
    st.g0_loss = J(1, 19, .)
    st.g1_loss = J(1, 19, .)
}

void qr_store_cf(struct RunState scalar st, real scalar grp_id, real scalar k)
{
    if (grp_id == 0) {
        st.B0[k, .] = reorder_stata_b(st_matrix("e(b)"), st.sp.int_idx)
        st.g0_loss[k] = st_numscalar("e(sum_adev)")
    }
    else {
        st.B1[k, .] = reorder_stata_b(st_matrix("e(b)"), st.sp.int_idx)
        st.g1_loss[k] = st_numscalar("e(sum_adev)")
    }
}

void qr_assemble_run(
    struct RunState scalar st,
    string scalar ds_name,
    string scalar csv_path,
    string scalar ycol,
    real scalar fullse,
    real scalar proc_ms,
    real scalar load_ms,
    real scalar cf_qreg_ms
)
{
    st.db = infer_and_assemble_bundle(
        ds_name, csv_path, ycol, st.xnames,
        st.Y, st.X, st.cl, st.grp, st.taus, st.B, st.loss, st.nloss, st.r2p,
        fullse, st.B0, st.g0_loss, st.B1, st.g1_loss, st.sp,
        proc_ms, load_ms
    )
    st.db.counterfactual_ms = st.db.counterfactual_ms + cf_qreg_ms
    st.db.native_kbwidth_50 = st.native_kb50
    st.db.native_gau_se_50 = st.native_gse50
}

void qr_record_run_time(struct RunState scalar st, real scalar rep_ms, real scalar capsec, real scalar r_idx, real scalar max_runs)
{
    st.runs_ms = (st.runs_ms, rep_ms)
    st.cum_ms = st.cum_ms + rep_ms
    st_local("_stop_loop", strofreal((st.cum_ms / 1000.0) > capsec & r_idx < max_runs))
}

void qr_store_native_iid50(struct RunState scalar st)
{
    real matrix v_iid50
    v_iid50 = st_matrix("e(V)")
    st.db.native_iid_se_50 = reorder_stata_b(sqrt(rowmax((diagonal(v_iid50), J(st.p, 1, 0))))', st.int_idx)
}

void qr_store_boot_xy(struct RunState scalar st, real scalar reps)
{
    real matrix v_bxy
    v_bxy = st_matrix("e(V)")
    st.db.has_boot_xy = 1
    st.db.boot_xy_reps = reps
    st.db.boot_xy_se = reorder_stata_b(sqrt(rowmax((diagonal(v_bxy), J(st.p, 1, 0))))', st.int_idx)
}

void qr_store_boot_cl(struct RunState scalar st)
{
    real matrix v_bcl
    real scalar g_cnt
    real rowvector raw_bcl
    v_bcl = st_matrix("e(V)")
    g_cnt = st_numscalar("e(N_clust)")
    raw_bcl = reorder_stata_b(sqrt(rowmax((diagonal(v_bcl), J(st.p, 1, 0))))', st.int_idx)
    st.db.has_boot_cl = 1
    st.db.boot_cl_reps = st_numscalar("e(N_reps)")
    st.db.boot_cl_g = g_cnt
    st.db.boot_cl_se_raw = raw_bcl
    st.db.boot_cl_se_scaled = sqrt(g_cnt / (g_cnt - 1)) * raw_bcl
}

struct DatasetBundle scalar qr_finalize_bundle(struct RunState scalar st)
{
    real colvector rs_sorted
    real scalar nr, med_ms
    rs_sorted = sort(st.runs_ms', 1)
    nr = length(rs_sorted)
    if (mod(nr, 2) == 1) {
        med_ms = rs_sorted[(nr + 1) / 2]
    }
    else {
        med_ms = 0.5 * (rs_sorted[nr / 2] + rs_sorted[nr / 2 + 1])
    }
    st.db.runs = nr
    st.db.run_times_ms = st.runs_ms
    st.db.median_ms = med_ms
    st.db.median_end_to_end_ms = med_ms + st.db.load_ms
    st.db.min_ms = min(st.runs_ms)
    st.db.max_ms = max(st.runs_ms)
    return(st.db)
}

void qr_write_results(
    struct DatasetBundle scalar db_parity,
    struct DatasetBundle scalar db_scale,
    struct DatasetBundle scalar db_real,
    real scalar has_real,
    string scalar st_ver,
    string scalar st_ed
)
{
    struct JsonWriter scalar jw
    string scalar scale_note

    if (db_scale.runs < 3) {
        scale_note = "Full uncapped N=" + strtrim(strofreal(db_scale.n_obs, "%9.0f")) + " rows (p=" + strtrim(strofreal(db_scale.n_params, "%4.0f")) + ", 19 quantiles + CFM group fits); capped at " + strtrim(strofreal(db_scale.runs, "%2.0f")) + " iteration(s) to stay within 60s Stata timeout"
    }
    else {
        scale_note = "Full uncapped N=" + strtrim(strofreal(db_scale.n_obs, "%9.0f")) + " rows (p=" + strtrim(strofreal(db_scale.n_params, "%4.0f")) + ", 19 quantiles + CFM group fits), 3 warm iterations"
    }

    jw = JsonWriter()
    jw_init(jw, "fh")
    jw_line(jw, "{")
    jw.indent = 1
    jw_line(jw, `""engine": "StataNow 19.5 SE","')
    jw_line(jw, `""stata_version": "' + j_escape(st_ver) + ",")
    jw_line(jw, `""stata_edition": "' + j_escape(st_ed) + ",")
    jw_line(jw, `""seed": 42,"')
    jw_line(jw, `""parity_ms": "' + j_num(db_parity.median_ms) + ",")
    jw_line(jw, `""parity_load_ms": "' + j_num(db_parity.load_ms) + ",")
    jw_line(jw, `""scale_ms_median": "' + j_num(db_scale.median_ms) + ",")
    jw_line(jw, `""scale_load_ms": "' + j_num(db_scale.load_ms) + ",")
    jw_line(jw, `""scale_runs_ms": "' + j_num_vec(db_scale.run_times_ms) + ",")
    jw_line(jw, `""scale_n": "' + j_int(db_scale.n_obs) + ",")
    jw_line(jw, `""scale_p": "' + j_int(db_scale.n_params) + ",")
    jw_line(jw, `""scale_note": "' + j_escape(scale_note) + ",")

    jw_write_dataset_block(jw, 1, "parity_metrics", db_parity, 1)
    if (has_real == 1) {
        jw_write_dataset_block(jw, 1, "scale_metrics", db_scale, 1)
        jw_write_dataset_block(jw, 1, "real_cdc_places_acs", db_real, 1)
    }
    else {
        jw_write_dataset_block(jw, 1, "scale_metrics", db_scale, 1)
    }

    jw.indent = 1
    jw_line(jw, `""stata_builtin_checks": {"')
    jw.indent = 2
    jw_line(jw, `""parity_max_qreg_loss_diff_vs_mata": "' + j_num(db_parity.max_qreg_loss_diff_vs_mata) + ",")
    jw_line(jw, `""scale_max_qreg_loss_diff_vs_mata": "' + j_num(db_scale.max_qreg_loss_diff_vs_mata) + ",")
    jw_line(jw, `""parity_tau050_qreg_native_kbwidth": "' + j_num(db_parity.native_kbwidth_50) + ",")
    jw_line(jw, `""parity_tau050_qreg_native_se_gau_hs": "' + j_num_vec(db_parity.native_gau_se_50) + ",")
    jw_line(jw, `""parity_tau050_qreg_native_se_iid_res": "' + j_num_vec(db_parity.native_iid_se_50) + ",")
    jw_line(jw, `""parity_tau050_sqreg_xy_se": "' + j_num_vec(db_parity.boot_xy_se) + ",")
    jw_line(jw, `""parity_tau050_boot_cluster_raw_se": "' + j_num_vec(db_parity.boot_cl_se_raw) + ",")
    jw_line(jw, `""parity_tau050_boot_cluster_scaled_se": "' + j_num_vec(db_parity.boot_cl_se_scaled))
    jw.indent = 1
    jw_line(jw, "}")

    jw.indent = 0
    jw_line(jw, "}")
    jw_flush(jw)

    printf(`"{"output":"benchmarks/stata_results.json","engine":"StataNow 19.5 SE","parity_ms":%s,"parity_boot_ms":%s,"scale_runs":%s,"scale_ms_median":%s,"scale_n":%s}\n"',
           j_num(db_parity.median_ms), j_num(db_parity.bootstrap_ms), j_int(db_scale.runs), j_num(db_scale.median_ms), j_int(db_scale.n_obs))
}

end

* ============================================================================
* 2. Stata Driver Program: Run Built-In qreg Process + CFM + Inference
* ============================================================================

capture program drop qreg_run_dataset
program define qreg_run_dataset
    version 19.5
    syntax , Name(string) Csv(string) Outmata(string) Loadtimer(integer) Proctimer(integer) ///
             Fullse(integer) Runs(integer) Bootreps(integer) [Capsec(real 20.0)]

    timer clear `loadtimer'
    timer on `loadtimer'
    import delimited using "`csv'", clear varnames(1) asdouble case(preserve)
    timer off `loadtimer'
    quietly timer list `loadtimer'
    local load_ms = r(t`loadtimer') * 1000.0

    qreg_detect_vars

    mata: _qr_st = RunState(); qr_init_state(_qr_st, st_local("QREG_YCOL"), st_local("QREG_XCOLS"), st_local("QREG_CLCOL"), st_local("QREG_GRPCOL"), strtoreal(st_local("QREG_INT_IDX")))

    forvalues r_idx = 1/`runs' {
        timer clear `proctimer'
        timer on `proctimer'

        * 2a. 19-quantile process via built-in Stata qreg
        timer clear 41
        timer on 41
        mata: qr_begin_run(_qr_st)
        forvalues k = 1/19 {
            local tau_s = string(`k' * 0.05, "%9.2f")
            quietly qreg `QREG_YCOL' `QREG_XVARS', quantile(`tau_s') vce(robust, kernel(gaussian) hsheather)
            if e(convcode) != 0 {
                display as error "Stata qreg failed to converge on `name' at tau=`tau_s' (convcode=" e(convcode) ")"
                exit 430
            }
            mata: qr_store_qreg(_qr_st, `k')
        }
        timer off 41
        quietly timer list 41
        local proc_ms = r(t41) * 1000.0

        * 2b. Counterfactual CFM (2013) group 0 & group 1 via built-in Stata qreg
        timer clear 42
        timer on 42
        mata: qr_prep_cfm(_qr_st)
        if `_sp_valid' == 1 {
            preserve
            quietly keep if `QREG_GRPCOL' == 0
            forvalues k = 1/19 {
                local tau_s = string(`k' * 0.05, "%9.2f")
                quietly qreg `QREG_YCOL' `_cf_xvars', quantile(`tau_s') vce(robust, kernel(gaussian) hsheather)
                if e(convcode) != 0 {
                    restore
                    display as error "Stata qreg CFM group 0 failed on `name' at tau=`tau_s'"
                    exit 430
                }
                mata: qr_store_cf(_qr_st, 0, `k')
            }
            restore

            preserve
            quietly keep if `QREG_GRPCOL' == 1
            forvalues k = 1/19 {
                local tau_s = string(`k' * 0.05, "%9.2f")
                quietly qreg `QREG_YCOL' `_cf_xvars', quantile(`tau_s') vce(robust, kernel(gaussian) hsheather)
                if e(convcode) != 0 {
                    restore
                    display as error "Stata qreg CFM group 1 failed on `name' at tau=`tau_s'"
                    exit 430
                }
                mata: qr_store_cf(_qr_st, 1, `k')
            }
            restore
        }
        timer off 42
        quietly timer list 42
        local cf_qreg_ms = r(t42) * 1000.0

        * 2c. Exact Powell/IID Inference, IQ/Wald, and CFM discrete CDF inversion in Mata
        mata: qr_assemble_run(_qr_st, st_local("name"), st_local("csv"), st_local("QREG_YCOL"), `fullse', strtoreal(st_local("proc_ms")), strtoreal(st_local("load_ms")), strtoreal(st_local("cf_qreg_ms")))

        timer off `proctimer'
        quietly timer list `proctimer'
        local rep_ms = r(t`proctimer') * 1000.0

        mata: qr_record_run_time(_qr_st, strtoreal(st_local("rep_ms")), `capsec', `r_idx', `runs')
        if `_stop_loop' == 1 {
            continue, break
        }
    }

    * Native Stata qreg residual-based i.i.d. SE snapshot at tau = 0.50 (untimed check)
    quietly qreg `QREG_YCOL' `QREG_XVARS', quantile(0.50) vce(iid, residual hsheather)
    mata: qr_store_native_iid50(_qr_st)

    * Optional bootstrap at tau = 0.50 via built-in Stata sqreg and cluster bootstrap
    if `bootreps' >= 2 {
        timer clear 43
        timer on 43

        set seed 42
        quietly sqreg `QREG_YCOL' `QREG_XVARS', quantiles(50) reps(`bootreps') nodots
        mata: qr_store_boot_xy(_qr_st, `bootreps')

        if "`QREG_CLCOL'" != "" {
            capture drop _qreg_cl_boot
            set seed 42
            quietly bootstrap _b, reps(`bootreps') cluster(`QREG_CLCOL') idcluster(_qreg_cl_boot) nodots: ///
                qreg `QREG_YCOL' `QREG_XVARS', quantile(0.50) vce(robust, kernel(gaussian) hsheather)
            mata: qr_store_boot_cl(_qr_st)
            capture drop _qreg_cl_boot
        }

        timer off 43
        quietly timer list 43
        local boot_ms = r(t43) * 1000.0
        mata: _qr_st.db.bootstrap_ms = strtoreal(st_local("boot_ms"))
    }

    mata: `outmata' = qr_finalize_bundle(_qr_st)
end

* ============================================================================
* 3. Run Benchmarks: parity.csv, scale.csv, and real_cdc_places_acs.csv
* ============================================================================

mata: _db_parity = DatasetBundle(); _db_scale = DatasetBundle(); _db_real = DatasetBundle()

* 3.1 Parity dataset (N=2,000, p=10, G=50, B=200 bootstrap)
qreg_run_dataset, name("parity") csv("benchmarks/data/parity.csv") ///
    outmata("_db_parity") loadtimer(10) proctimer(1) fullse(1) runs(1) bootreps(200)

* 3.2 Scale dataset (N=50,000, p=10, G=50; adaptive cap only if >60s total)
qreg_run_dataset, name("scale") csv("benchmarks/data/scale.csv") ///
    outmata("_db_scale") loadtimer(20) proctimer(2) fullse(0) runs(3) bootreps(0) capsec(20.0)

* 3.3 Optional Real Empirical Dataset (U.S. Census ACS / CDC PLACES, N=2,149)
scalar _has_real = 0
capture confirm file "benchmarks/data/real_cdc_places_acs.csv"
if _rc == 0 {
    scalar _has_real = 1
    qreg_run_dataset, name("real_cdc_places_acs") csv("benchmarks/data/real_cdc_places_acs.csv") ///
        outmata("_db_real") loadtimer(30) proctimer(3) fullse(1) runs(1) bootreps(0)
}

* ============================================================================
* 4. Write Clean Valid JSON to benchmarks/stata_results.json
* ============================================================================

local st_ver = strtrim(string(c(stata_version), "%9.1f"))
local st_ed "`c(edition_real)'"

capture file close fh
file open fh using "benchmarks/stata_results.json", write replace
mata: qr_write_results(_db_parity, _db_scale, _db_real, st_numscalar("_has_real"), st_local("st_ver"), st_local("st_ed"))
file close fh

exit, clear
