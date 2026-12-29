*! version 0.1.0  29dec2026  qreg-rs zero-dependency Stata wrapper (qreg-cli)
*!
*! Calls the compiled pure-Rust `qreg` binary (crate `qreg-cli`) via a temporary
*! full-precision CSV and `shell`, parses the returned JSON in pure built-in
*! Mata (zero Python/jq/SSC dependencies), and posts exact estimation results to
*! Stata `e()` (including `e(b)`, full `p x p` `e(V)`, `e(sample)`, scalars,
*! and process/CFM matrices) as well as `r()` scalars and `r(table)`.
*!
*! Installation / Usage:
*!   adopath ++ "/path/to/qreg-rs/wrappers/stata"
*!   qreg log_wage education experience union, quantile(0.5) cluster(cluster)
*!   qreg log_wage education experience union, taus(0.10 0.25 0.50 0.75 0.90) ///
*!        vce(cluster cluster) group(union)
*!   test education = experience
*!   ereturn list
*!   return list

program define qreg, eclass
    version 14.0

    if replay() {
        if "`e(cmd)'" != "qreg" | "`e(engine)'" != "qreg-rs" {
            display as error "last estimates not found from qreg-rs"
            exit 301
        }
        syntax [, Level(cilevel) NOHeader NOTable]
        _qreg_display, level(`level') `noheader' `notable'
        exit
    }

    syntax varlist(numeric min=1) [if] [in] [aw pw fw iw] [, ///
        Quantile(real 0.5) ///
        Taus(numlist >0 <1 ascending) ///
        VCE(string) ///
        CLuster(varname) ///
        Group(varname) ///
        NOConstant ///
        Tol(real 1e-10) ///
        Threads(integer 0) ///
        NOPReprocess ///
        Reps(integer 0) ///
        Seed(integer 2026) ///
        Bin(string) ///
        Level(cilevel) ///
        NOHeader ///
        NOTable ///
    ]

    * 1. Validate options
    if `quantile' <= 0 | `quantile' >= 1 {
        display as error "quantile() must lie strictly in (0, 1)"
        exit 198
    }
    if `tol' <= 0 {
        display as error "tol() must be strictly positive"
        exit 198
    }
    if `threads' < 0 {
        display as error "threads() must be >= 0"
        exit 198
    }
    if `reps' < 0 {
        display as error "reps() must be >= 0"
        exit 198
    }

    * Parse vce() and cluster()
    local se_mode "powell"
    local clust_var "`cluster'"
    if `"`vce'"' != "" {
        gettoken vce_type vce_rest : vce
        local vce_low = lower(strtrim("`vce_type'"))
        if inlist("`vce_low'", "powell", "hc", "robust", "r") {
            local se_mode "powell"
        }
        else if "`vce_low'" == "iid" {
            local se_mode "iid"
        }
        else if inlist("`vce_low'", "cl", "clu", "clus", "clust", "cluster") {
            local vce_cl = strtrim("`vce_rest'")
            if "`vce_cl'" == "" {
                display as error "vce(cluster clustvar) requires a cluster variable"
                exit 198
            }
            capture confirm variable `vce_cl'
            if _rc != 0 {
                display as error "cluster variable '`vce_cl'' not found"
                exit 111
            }
            if "`clust_var'" != "" & "`clust_var'" != "`vce_cl'" {
                display as error "cannot specify conflicting cluster() and vce(cluster ...) variables"
                exit 198
            }
            local clust_var "`vce_cl'"
            local se_mode "cluster"
        }
        else {
            display as error "invalid vce(`vce'); use powell, iid, or cluster clustvar"
            exit 198
        }
    }
    if "`clust_var'" != "" & "`vce'" == "" {
        local se_mode "cluster"
    }

    * Separate dependent variable and regressors
    gettoken yvar xvars : varlist
    local xvars = strtrim("`xvars'")
    local add_int = ("`noconstant'" == "")
    local intercept_only = 0
    if "`xvars'" == "" {
        if !`add_int' {
            display as error "noconstant requires at least one independent variable"
            exit 198
        }
        local intercept_only = 1
    }

    * 2. Mark estimation sample
    marksample touse
    if "`clust_var'" != "" {
        markout `touse' `clust_var', strok
    }
    if "`group'" != "" {
        markout `touse' `group', strok
    }

    local has_weight = ("`weight'" != "")
    tempvar wvar
    if `has_weight' {
        quietly generate double `wvar' `exp' if `touse'
        markout `touse' `wvar'
        quietly summarize `wvar' if `touse', meanonly
        if r(N) == 0 | r(min) <= 0 {
            display as error "weights must be strictly positive"
            exit 402
        }
    }

    quietly count if `touse'
    local N_obs = r(N)
    if `N_obs' < 3 {
        display as error "insufficient non-missing observations (`N_obs')"
        exit 2001
    }

    * 3. Locate compiled Rust `qreg` binary
    _qreg_find_binary, bin(`"`bin'"')
    local qreg_bin "`r(bin)'"

    * 4. Export full-precision temporary CSV using sanitized headers
    tempfile csv_in json_out log_out
    local x_csv_cols ""
    local x_num_vars ""
    local n_x : word count `xvars'

    preserve
    quietly keep if `touse'

    quietly generate double __qreg_y__ = `yvar'
    local export_vars "__qreg_y__"

    if `intercept_only' {
        quietly generate double __qreg_x0__ = 1.0
        local x_csv_cols "__qreg_x0__"
        local x_num_vars "__qreg_x0__"
        local export_vars "`export_vars' __qreg_x0__"
    }
    else {
        local j = 0
        foreach xv of local xvars {
            local cname "__qreg_x`j'__"
            quietly generate double `cname' = `xv'
            if "`x_csv_cols'" == "" {
                local x_csv_cols "`cname'"
            }
            else {
                local x_csv_cols "`x_csv_cols',`cname'"
            }
            local x_num_vars "`x_num_vars' `cname'"
            local export_vars "`export_vars' `cname'"
            local j = `j' + 1
        }
    }

    local w_flag ""
    if `has_weight' {
        quietly generate double __qreg_w__ = `wvar'
        local w_flag "--weight-col __qreg_w__"
        local x_num_vars "`x_num_vars' __qreg_w__"
        local export_vars "`export_vars' __qreg_w__"
    }

    local cl_flag ""
    if "`clust_var'" != "" {
        local cl_type : type `clust_var'
        if substr("`cl_type'", 1, 3) == "str" {
            quietly generate `cl_type' __qreg_cl__ = `clust_var'
        }
        else {
            quietly generate double __qreg_cl__ = `clust_var'
            local x_num_vars "`x_num_vars' __qreg_cl__"
        }
        local cl_flag "--cluster-col __qreg_cl__"
        local export_vars "`export_vars' __qreg_cl__"
    }

    local grp_flag ""
    if "`group'" != "" {
        local grp_type : type `group'
        if substr("`grp_type'", 1, 3) == "str" {
            quietly generate `grp_type' __qreg_grp__ = `group'
        }
        else {
            quietly generate double __qreg_grp__ = `group'
            local x_num_vars "`x_num_vars' __qreg_grp__"
        }
        local grp_flag "--group-col __qreg_grp__"
        local export_vars "`export_vars' __qreg_grp__"
    }

    quietly keep `export_vars'
    quietly order `export_vars'
    quietly format %21.15g __qreg_y__ `x_num_vars'
    quietly export delimited using `"`csv_in'"', replace
    restore

    * 5. Build CLI invocation and run via `shell`
    local tau_flag ""
    if "`taus'" != "" {
        local tau_csv ""
        foreach t of local taus {
            if "`tau_csv'" == "" {
                local tau_csv "`t'"
            }
            else {
                local tau_csv "`tau_csv',`t'"
            }
        }
        local tau_flag "--taus `tau_csv'"
    }
    else {
        local tau_flag "--tau `quantile'"
    }

    local int_flag ""
    if `add_int' & !`intercept_only' {
        local int_flag "--add-intercept"
    }
    local thr_flag ""
    if `threads' > 0 {
        local thr_flag "--threads `threads'"
    }
    local pre_flag ""
    if "`nopreprocess'" != "" {
        local pre_flag "--no-preprocess"
    }
    local rep_flag ""
    if `reps' > 0 {
        local rep_flag "--bootstrap-reps `reps'"
    }

    local cmd `""`qreg_bin'" estimate --input "`csv_in'" --output "`json_out'" --y-col __qreg_y__ --x-cols `x_csv_cols' `w_flag' `cl_flag' `grp_flag' `int_flag' `tau_flag' --tol `tol' `thr_flag' `pre_flag' `rep_flag' --seed `seed' --vcov"'

    if "`c(os)'" == "Windows" {
        quietly shell `cmd' > "`log_out'" 2>&1
    }
    else {
        quietly shell `cmd' > "`log_out'" 2>&1
    }

    capture confirm file `"`json_out'"'
    if _rc != 0 {
        display as error "qreg-cli failed to produce output JSON."
        capture confirm file `"`log_out'"'
        if _rc == 0 {
            type `"`log_out'"'
        }
        exit 198
    }

    * 6. Parse JSON output in pure built-in Mata & build Stata matrices/scalars
    tempname b V se_hc se_cl se_iid B_mat SE_mat taus_vec fit_mat iq_mat cfm_mat
    local has_cl = 0
    local has_iq = 0
    local has_wald = 0
    local has_cfm = 0
    local has_vcov = 0

    mata: _qreg_parse_and_load( ///
        st_local("json_out"), ///
        st_local("se_mode"), ///
        strtoreal(st_local("quantile")), ///
        st_local("xvars"), ///
        `intercept_only', ///
        "`b'", "`V'", "`se_hc'", "`se_cl'", "`se_iid'", ///
        "`B_mat'", "`SE_mat'", "`taus_vec'", "`fit_mat'", ///
        "`iq_mat'", "`cfm_mat'" ///
    )

    * 7. Post estimation results into e()
    local dof = `QREG_DOF'
    local k_params = `QREG_P'
    local df_m = `k_params' - `QREG_HAS_CONS'

    ereturn post `b' `V', obs(`QREG_N') dof(`dof') depname(`yvar') esample(`touse')

    ereturn scalar df_m = `df_m'
    ereturn scalar k = `k_params'
    ereturn scalar q = `QREG_TAU'
    ereturn scalar tau = `QREG_TAU'
    ereturn scalar sum_adev = `QREG_CHECK_LOSS'
    ereturn scalar sum_rdev = `QREG_NULL_LOSS'
    ereturn scalar check_loss = `QREG_CHECK_LOSS'
    ereturn scalar null_check_loss = `QREG_NULL_LOSS'
    ereturn scalar pseudo_r1 = `QREG_PSEUDO_R1'
    ereturn scalar r2_p = `QREG_PSEUDO_R1'
    ereturn scalar bw = `QREG_BW'
    ereturn scalar powell_bw = `QREG_BW'
    ereturn scalar iterations = `QREG_ITERS'
    ereturn scalar duality_gap = `QREG_DGAP'
    ereturn scalar primal_resid = `QREG_PRESID'
    ereturn scalar dual_resid = `QREG_DRESID'
    ereturn scalar elapsed_ms = `QREG_ELAPSED_MS'
    ereturn scalar total_ms = `QREG_TOTAL_MS'
    ereturn scalar n_quantiles = `QREG_K'
    ereturn scalar crossings = `QREG_CROSSINGS'

    if `QREG_HAS_CL' {
        ereturn scalar N_clust = `QREG_NCLUST'
        ereturn local clustvar "`clust_var'"
    }

    ereturn matrix se_powell_hc = `se_hc'
    ereturn matrix se_iid = `se_iid'
    if `QREG_HAS_CL' {
        ereturn matrix se_powell_cl = `se_cl'
    }
    if `QREG_K' > 1 {
        ereturn matrix taus = `taus_vec'
        ereturn matrix B = `B_mat'
        ereturn matrix SE = `SE_mat'
        ereturn matrix fit_stats = `fit_mat'
    }
    if `QREG_HAS_IQ' {
        ereturn matrix iq_90_10 = `iq_mat'
    }
    if `QREG_HAS_WALD' {
        ereturn scalar wald_df = `QREG_WALD_DF'
        ereturn scalar wald_chi2 = `QREG_WALD_CHI2'
        ereturn scalar wald_p = `QREG_WALD_P'
        ereturn scalar wald_F = `QREG_WALD_F'
        if "`QREG_WALD_FP'" != "." {
            ereturn scalar wald_F_p = `QREG_WALD_FP'
        }
    }
    if `QREG_HAS_CFM' {
        ereturn scalar cfm_n0 = `QREG_CFM_N0'
        ereturn scalar cfm_n1 = `QREG_CFM_N1'
        ereturn scalar cfm_total = `QREG_CFM_TOT'
        ereturn scalar cfm_structure = `QREG_CFM_STR'
        ereturn scalar cfm_composition = `QREG_CFM_CMP'
        ereturn scalar cfm_spec_err = `QREG_CFM_ERR'
        ereturn matrix cfm = `cfm_mat'
        ereturn local groupvar "`group'"
    }

    if "`se_mode'" == "cluster" {
        ereturn local vcetype "Powell Cluster"
        ereturn local vce "cluster"
    }
    else if "`se_mode'" == "iid" {
        ereturn local vcetype "IID"
        ereturn local vce "iid"
    }
    else {
        ereturn local vcetype "Powell HC"
        ereturn local vce "powell"
    }
    if `has_weight' {
        ereturn local wtype "`weight'"
        ereturn local wexp "`exp'"
    }
    ereturn local depvar "`yvar'"
    ereturn local title "Quantile regression (qreg-rs Frisch-Newton IP)"
    ereturn local engine "qreg-rs"
    ereturn local cmdline `"qreg `0'"'
    ereturn local cmd "qreg"

    * 8. Display table (also populates r(table)) and expose r() scalars
    _qreg_display, level(`level') `noheader' `notable'
    local has_rtab = 0
    tempname rtab
    capture confirm matrix r(table)
    if _rc == 0 {
        matrix `rtab' = r(table)
        local has_rtab = 1
    }
    _qreg_post_r, ///
        has_rtab(`has_rtab') rtab(`rtab') ///
        n(`QREG_N') tau(`QREG_TAU') closs(`QREG_CHECK_LOSS') nloss(`QREG_NULL_LOSS') ///
        pr1(`QREG_PSEUDO_R1') bw(`QREG_BW') dgap(`QREG_DGAP') elapsed(`QREG_ELAPSED_MS') ///
        has_cl(`QREG_HAS_CL') nclust(`QREG_NCLUST') ///
        has_wald(`QREG_HAS_WALD') wchi2(`QREG_WALD_CHI2') wp(`QREG_WALD_P') ///
        has_cfm(`QREG_HAS_CFM') cf_tot(`QREG_CFM_TOT') cf_str(`QREG_CFM_STR') cf_cmp(`QREG_CFM_CMP')
end

* ---------------------------------------------------------------------------
* Display helper
* ---------------------------------------------------------------------------

program define _qreg_display
    version 14.0
    syntax [, Level(cilevel) NOHeader NOTable]

    if "`noheader'" == "" {
        display as text ""
        display as text "Quantile regression (qreg-rs)" ///
            _col(49) as text "Number of obs" _col(67) "= " as result %10.0fc e(N)
        display as text "  Quantile (tau) = " as result %6.4g e(tau) ///
            _col(49) as text "Pseudo R1" _col(67) "= " as result %10.6f e(pseudo_r1)
        display as text "  Check loss     = " as result %10.4f e(check_loss) ///
            _col(49) as text "Powell bw" _col(67) "= " as result %10.6f e(bw)
        if "`e(clustvar)'" != "" {
            display as text "  SE             = " as result "`e(vcetype)' (`e(clustvar)')" ///
                _col(49) as text "Clusters" _col(67) "= " as result %10.0fc e(N_clust)
        }
        else {
            display as text "  SE             = " as result "`e(vcetype)'" ///
                _col(49) as text "Elapsed (ms)" _col(67) "= " as result %10.2f e(elapsed_ms)
        }
    }

    if "`notable'" == "" {
        ereturn display, level(`level')
    }

    if e(n_quantiles) > 1 & "`noheader'" == "" {
        display as text "Quantile process estimated over " as result e(n_quantiles) ///
            as text " quantiles (crossings = " as result e(crossings) ///
            as text "); full matrices in e(B), e(SE), e(taus)."
    }
    if !missing(e(wald_chi2)) & "`noheader'" == "" {
        display as text "Wald slope equality (0.90 vs 0.10): chi2(" ///
            as result e(wald_df) as text ") = " as result %8.2f e(wald_chi2) ///
            as text " (p = " as result %9.3e e(wald_p) as text ")"
    }
    if !missing(e(cfm_total)) & "`noheader'" == "" {
        display as text "CFM (2013) decomposition (tau = " as result %5.3g e(tau) ///
            as text ", n0 = " as result e(cfm_n0) as text ", n1 = " as result e(cfm_n1) ///
            as text "): Total = " as result %8.5f e(cfm_total) ///
            as text " | Struct = " as result %8.5f e(cfm_structure) ///
            as text " | Comp = " as result %8.5f e(cfm_composition)
    }
end

* ---------------------------------------------------------------------------
* r() scalar poster (preserves r(table) from ereturn display)
* ---------------------------------------------------------------------------

program define _qreg_post_r, rclass
    version 14.0
    syntax , has_rtab(integer) rtab(name) ///
        n(real) tau(real) closs(real) nloss(real) pr1(real) bw(real) dgap(real) elapsed(real) ///
        has_cl(integer) nclust(real) ///
        has_wald(integer) wchi2(real) wp(real) ///
        has_cfm(integer) cf_tot(real) cf_str(real) cf_cmp(real)

    return scalar N = `n'
    return scalar tau = `tau'
    return scalar q = `tau'
    return scalar check_loss = `closs'
    return scalar null_check_loss = `nloss'
    return scalar pseudo_r1 = `pr1'
    return scalar bw = `bw'
    return scalar duality_gap = `dgap'
    return scalar elapsed_ms = `elapsed'
    if `has_cl' {
        return scalar N_clust = `nclust'
    }
    if `has_wald' {
        return scalar wald_chi2 = `wchi2'
        return scalar wald_p = `wp'
    }
    if `has_cfm' {
        return scalar cfm_total = `cf_tot'
        return scalar cfm_structure = `cf_str'
        return scalar cfm_composition = `cf_cmp'
    }
    if `has_rtab' {
        return matrix table = `rtab'
    }
end

* ---------------------------------------------------------------------------
* Compiled binary locator
* ---------------------------------------------------------------------------

program define _qreg_find_binary, rclass
    version 14.0
    syntax [, Bin(string)]

    local exe ""
    if "`c(os)'" == "Windows" {
        local exe ".exe"
    }

    * 1. Explicit bin() option
    if `"`bin'"' != "" {
        capture confirm file `"`bin'"'
        if _rc == 0 {
            return local bin `"`bin'"'
            exit
        }
        display as error `"Specified qreg binary not found: `bin'"'
        exit 601
    }

    * 2. QREG_BIN environment variable
    local env_bin : environment QREG_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local bin `"`env_bin'"'
            exit
        }
        display as error `"QREG_BIN points to a missing file: `env_bin'"'
        exit 601
    }

    * 3. Repo-relative paths (via findfile qreg.ado and cwd) + CARGO_TARGET_DIR
    capture quietly findfile qreg.ado
    if _rc == 0 {
        local adopath_file `"`r(fn)'"'
        local adodir = substr(`"`adopath_file'"', 1, strlen(`"`adopath_file'"') - 8)
        foreach rel in ../../target/release/qreg ../../target/debug/qreg ../../target/release/qreg-cli {
            local cand `"`adodir'`rel'`exe'"'
            capture confirm file `"`cand'"'
            if _rc == 0 {
                return local bin `"`cand'"'
                exit
            }
        }
    }

    foreach rel in target/release/qreg target/debug/qreg ../../target/release/qreg ../../target/debug/qreg {
        local cand `"`rel'`exe'"'
        capture confirm file `"`cand'"'
        if _rc == 0 {
            return local bin `"`cand'"'
            exit
        }
    }

    local cargo_dir : environment CARGO_TARGET_DIR
    if `"`cargo_dir'"' != "" {
        foreach rel in release/qreg debug/qreg release/qreg-cli {
            local cand `"`cargo_dir'/`rel'`exe'"'
            capture confirm file `"`cand'"'
            if _rc == 0 {
                return local bin `"`cand'"'
                exit
            }
        }
    }

    * 4. PATH lookup
    tempfile which_out
    if "`c(os)'" == "Windows" {
        quietly shell where qreg > "`which_out'" 2>NUL
    }
    else {
        quietly shell command -v qreg > "`which_out'" 2>/dev/null || command -v qreg-cli > "`which_out'" 2>/dev/null
    }
    capture confirm file `"`which_out'"'
    if _rc == 0 {
        tempname fh
        file open `fh' using `"`which_out'"', read text
        file read `fh' found_path
        file close `fh'
        local found_path = strtrim(`"`found_path'"')
        if `"`found_path'"' != "" {
            capture confirm file `"`found_path'"'
            if _rc == 0 {
                return local bin `"`found_path'"'
                exit
            }
        }
    }

    display as error "Could not locate compiled Rust 'qreg' binary."
    display as error "Build it with `cargo build --release`, set QREG_BIN, or pass bin(/path/to/qreg)."
    exit 601
end

* ---------------------------------------------------------------------------
* Pure built-in Mata RFC 8259 JSON parser & Stata result loader
* ---------------------------------------------------------------------------

version 14.0
mata:
mata set matastrict on

struct _qreg_cursor {
    string scalar s
    real scalar pos
    real scalar len
}

void _qreg_ws(struct _qreg_cursor scalar c)
{
    string scalar ch
    while (c.pos <= c.len) {
        ch = substr(c.s, c.pos, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            c.pos = c.pos + 1
        }
        else {
            break
        }
    }
}

string scalar _qreg_parse_str(struct _qreg_cursor scalar c)
{
    string scalar out, ch, esc
    _qreg_ws(c)
    if (substr(c.s, c.pos, 1) != char(34)) _error(3498, "qreg JSON: expected string")
    c.pos = c.pos + 1
    out = ""
    while (c.pos <= c.len) {
        ch = substr(c.s, c.pos, 1)
        if (ch == char(34)) {
            c.pos = c.pos + 1
            return(out)
        }
        if (ch == char(92)) {
            c.pos = c.pos + 1
            esc = substr(c.s, c.pos, 1)
            if (esc == "n") out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else out = out + esc
            c.pos = c.pos + 1
        }
        else {
            out = out + ch
            c.pos = c.pos + 1
        }
    }
    _error(3498, "qreg JSON: unterminated string")
    return("")
}

real scalar _qreg_parse_num(struct _qreg_cursor scalar c)
{
    real scalar start
    string scalar ch, tok
    _qreg_ws(c)
    if (substr(c.s, c.pos, 4) == "null") {
        c.pos = c.pos + 4
        return(.)
    }
    start = c.pos
    while (c.pos <= c.len) {
        ch = substr(c.s, c.pos, 1)
        if ((ch >= "0" & ch <= "9") | ch == "-" | ch == "+" | ch == "." | ch == "e" | ch == "E") {
            c.pos = c.pos + 1
        }
        else {
            break
        }
    }
    tok = substr(c.s, start, c.pos - start)
    return(strtoreal(tok))
}

real rowvector _qreg_parse_num_vec(struct _qreg_cursor scalar c)
{
    real rowvector v
    real scalar val
    string scalar ch
    _qreg_ws(c)
    if (substr(c.s, c.pos, 4) == "null") {
        c.pos = c.pos + 4
        return(J(1, 0, .))
    }
    if (substr(c.s, c.pos, 1) != "[") _error(3498, "qreg JSON: expected '['")
    c.pos = c.pos + 1
    _qreg_ws(c)
    v = J(1, 0, .)
    if (substr(c.s, c.pos, 1) == "]") {
        c.pos = c.pos + 1
        return(v)
    }
    while (c.pos <= c.len) {
        val = _qreg_parse_num(c)
        v = (v, val)
        _qreg_ws(c)
        ch = substr(c.s, c.pos, 1)
        if (ch == ",") {
            c.pos = c.pos + 1
        }
        else if (ch == "]") {
            c.pos = c.pos + 1
            return(v)
        }
        else {
            _error(3498, "qreg JSON: malformed numeric array")
        }
    }
    return(v)
}

real matrix _qreg_parse_num_mat(struct _qreg_cursor scalar c)
{
    real matrix M
    real rowvector r
    string scalar ch
    _qreg_ws(c)
    if (substr(c.s, c.pos, 4) == "null") {
        c.pos = c.pos + 4
        return(J(0, 0, .))
    }
    if (substr(c.s, c.pos, 1) != "[") _error(3498, "qreg JSON: expected '[' for matrix")
    c.pos = c.pos + 1
    _qreg_ws(c)
    M = J(0, 0, .)
    if (substr(c.s, c.pos, 1) == "]") {
        c.pos = c.pos + 1
        return(M)
    }
    while (c.pos <= c.len) {
        r = _qreg_parse_num_vec(c)
        if (rows(M) == 0) M = r
        else M = M \ r
        _qreg_ws(c)
        ch = substr(c.s, c.pos, 1)
        if (ch == ",") {
            c.pos = c.pos + 1
        }
        else if (ch == "]") {
            c.pos = c.pos + 1
            return(M)
        }
        else {
            _error(3498, "qreg JSON: malformed matrix")
        }
    }
    return(M)
}

string rowvector _qreg_parse_str_vec(struct _qreg_cursor scalar c)
{
    string rowvector v
    string scalar val, ch
    _qreg_ws(c)
    if (substr(c.s, c.pos, 1) != "[") _error(3498, "qreg JSON: expected '[' for string array")
    c.pos = c.pos + 1
    _qreg_ws(c)
    v = J(1, 0, "")
    if (substr(c.s, c.pos, 1) == "]") {
        c.pos = c.pos + 1
        return(v)
    }
    while (c.pos <= c.len) {
        val = _qreg_parse_str(c)
        v = (v, val)
        _qreg_ws(c)
        ch = substr(c.s, c.pos, 1)
        if (ch == ",") {
            c.pos = c.pos + 1
        }
        else if (ch == "]") {
            c.pos = c.pos + 1
            return(v)
        }
        else {
            _error(3498, "qreg JSON: malformed string array")
        }
    }
    return(v)
}

void _qreg_skip_val(struct _qreg_cursor scalar c)
{
    string scalar ch, key
    _qreg_ws(c)
    ch = substr(c.s, c.pos, 1)
    if (ch == char(34)) {
        (void) _qreg_parse_str(c)
        return
    }
    if (ch == "{") {
        c.pos = c.pos + 1
        _qreg_ws(c)
        if (substr(c.s, c.pos, 1) == "}") {
            c.pos = c.pos + 1
            return
        }
        while (c.pos <= c.len) {
            key = _qreg_parse_str(c)
            _qreg_ws(c)
            c.pos = c.pos + 1
            _qreg_skip_val(c)
            _qreg_ws(c)
            ch = substr(c.s, c.pos, 1)
            if (ch == ",") c.pos = c.pos + 1
            else if (ch == "}") {
                c.pos = c.pos + 1
                return
            }
            else _error(3498, "qreg JSON: malformed object in skip")
        }
        return
    }
    if (ch == "[") {
        c.pos = c.pos + 1
        _qreg_ws(c)
        if (substr(c.s, c.pos, 1) == "]") {
            c.pos = c.pos + 1
            return
        }
        while (c.pos <= c.len) {
            _qreg_skip_val(c)
            _qreg_ws(c)
            ch = substr(c.s, c.pos, 1)
            if (ch == ",") c.pos = c.pos + 1
            else if (ch == "]") {
                c.pos = c.pos + 1
                return
            }
            else _error(3498, "qreg JSON: malformed array in skip")
        }
        return
    }
    if (substr(c.s, c.pos, 4) == "true" | substr(c.s, c.pos, 4) == "null") {
        c.pos = c.pos + 4
        return
    }
    if (substr(c.s, c.pos, 5) == "false") {
        c.pos = c.pos + 5
        return
    }
    (void) _qreg_parse_num(c)
}

real rowvector _qreg_parse_effect_point(struct _qreg_cursor scalar c)
{
    real rowvector pt
    string scalar key, ch
    pt = J(1, 0, .)
    _qreg_ws(c)
    if (substr(c.s, c.pos, 1) != "{") {
        _qreg_skip_val(c)
        return(pt)
    }
    c.pos = c.pos + 1
    _qreg_ws(c)
    if (substr(c.s, c.pos, 1) == "}") {
        c.pos = c.pos + 1
        return(pt)
    }
    while (c.pos <= c.len) {
        key = _qreg_parse_str(c)
        _qreg_ws(c)
        c.pos = c.pos + 1
        if (key == "point") pt = _qreg_parse_num_vec(c)
        else _qreg_skip_val(c)
        _qreg_ws(c)
        ch = substr(c.s, c.pos, 1)
        if (ch == ",") c.pos = c.pos + 1
        else if (ch == "}") {
            c.pos = c.pos + 1
            return(pt)
        }
        else _error(3498, "qreg JSON: malformed effect object")
    }
    return(pt)
}

void _qreg_parse_and_load(
    string scalar json_path,
    string scalar se_mode,
    real scalar target_tau,
    string scalar xvars_str,
    real scalar intercept_only,
    string scalar b_name,
    string scalar V_name,
    string scalar se_hc_name,
    string scalar se_cl_name,
    string scalar se_iid_name,
    string scalar B_mat_name,
    string scalar SE_mat_name,
    string scalar taus_vec_name,
    string scalar fit_mat_name,
    string scalar iq_mat_name,
    string scalar cfm_mat_name
)
{
    struct _qreg_cursor scalar c
    string colvector lines
    string scalar key, subkey, ch
    real scalar n_obs, n_params, n_clust, elapsed_ms, total_ms, crossings
    real scalar has_cl, has_iq, has_wald, has_cfm, has_cons
    real scalar wald_df, wald_chi2, wald_p, wald_f, wald_fp
    real scalar cfm_n0, cfm_n1
    string rowvector raw_xnames, stata_names, user_x
    real rowvector taus, perm, b_sel, se_sel
    real matrix B_all, SE_hc_all, SE_cl_all, SE_iid_all, SE_active_all, fit_all
    real matrix iq_mat, cfm_mat, V_sel, V_tmp
    pointer(real matrix) colvector V_hc_list, V_cl_list, V_iid_list
    pointer(real matrix) scalar p_vhc, p_vcl, p_viid
    real rowvector c_vec, hc_vec, cl_vec, iid_vec, cf_taus, cf_tot, cf_str, cf_cmp, cf_err
    real scalar k_idx, best_k, best_diff, j, p_len, k_len, dof_val
    real scalar t_val, closs_v, nloss_v, pr1_v, bw_v, it_v, dg_v, pr_v, dr_v
    real scalar cf_best_k, cf_tot_v, cf_str_v, cf_cmp_v, cf_err_v
    real colvector iters_all, dgap_all, presid_all, dresid_all
    real rowvector iq_diff, iq_se, iq_t, iq_p
    string matrix colstripe, rowstripe

    lines = cat(json_path)
    c.s = invtokens(lines', char(10))
    c.pos = 1
    c.len = strlen(c.s)

    n_obs = 0; n_params = 0; n_clust = .; elapsed_ms = 0; total_ms = 0; crossings = 0
    has_cl = 0; has_iq = 0; has_wald = 0; has_cfm = 0
    wald_df = .; wald_chi2 = .; wald_p = .; wald_f = .; wald_fp = .
    cfm_n0 = .; cfm_n1 = .
    raw_xnames = J(1, 0, "")
    taus = J(1, 0, .)
    B_all = J(0, 0, .); SE_hc_all = J(0, 0, .); SE_cl_all = J(0, 0, .); SE_iid_all = J(0, 0, .)
    fit_all = J(0, 5, .)
    iters_all = J(0, 1, .); dgap_all = J(0, 1, .); presid_all = J(0, 1, .); dresid_all = J(0, 1, .)
    V_hc_list = J(0, 1, NULL); V_cl_list = J(0, 1, NULL); V_iid_list = J(0, 1, NULL)
    iq_diff = J(1, 0, .); iq_se = J(1, 0, .); iq_t = J(1, 0, .); iq_p = J(1, 0, .)
    cf_taus = J(1, 0, .); cf_tot = J(1, 0, .); cf_str = J(1, 0, .); cf_cmp = J(1, 0, .); cf_err = J(1, 0, .)

    _qreg_ws(c)
    if (substr(c.s, c.pos, 1) != "{") _error(3498, "qreg JSON: expected root object")
    c.pos = c.pos + 1
    _qreg_ws(c)

    while (c.pos <= c.len & substr(c.s, c.pos, 1) != "}") {
        key = _qreg_parse_str(c)
        _qreg_ws(c)
        c.pos = c.pos + 1

        if (key == "n_obs") n_obs = _qreg_parse_num(c)
        else if (key == "n_params") n_params = _qreg_parse_num(c)
        else if (key == "n_clusters") {
            n_clust = _qreg_parse_num(c)
            if (n_clust < .) has_cl = 1
        }
        else if (key == "elapsed_ms") elapsed_ms = _qreg_parse_num(c)
        else if (key == "total_ms") total_ms = _qreg_parse_num(c)
        else if (key == "x_names") raw_xnames = _qreg_parse_str_vec(c)
        else if (key == "taus") taus = _qreg_parse_num_vec(c)
        else if (key == "crossing_diagnostics") {
            _qreg_ws(c)
            c.pos = c.pos + 1
            _qreg_ws(c)
            while (c.pos <= c.len & substr(c.s, c.pos, 1) != "}") {
                subkey = _qreg_parse_str(c)
                _qreg_ws(c)
                c.pos = c.pos + 1
                if (subkey == "total_crossing_pairs") crossings = _qreg_parse_num(c)
                else _qreg_skip_val(c)
                _qreg_ws(c)
                if (substr(c.s, c.pos, 1) == ",") c.pos = c.pos + 1
            }
            c.pos = c.pos + 1
        }
        else if (key == "estimates") {
            _qreg_ws(c)
            if (substr(c.s, c.pos, 1) != "[") _error(3498, "qreg JSON: expected '[' for estimates")
            c.pos = c.pos + 1
            _qreg_ws(c)
            while (c.pos <= c.len & substr(c.s, c.pos, 1) != "]") {
                if (substr(c.s, c.pos, 1) != "{") _error(3498, "qreg JSON: expected '{' for estimate")
                c.pos = c.pos + 1
                _qreg_ws(c)
                t_val = .; closs_v = .; nloss_v = .; pr1_v = .; bw_v = .; it_v = .
                dg_v = .; pr_v = .; dr_v = .
                c_vec = J(1, 0, .); hc_vec = J(1, 0, .); cl_vec = J(1, 0, .); iid_vec = J(1, 0, .)
                V_tmp = J(0, 0, .)
                p_vhc = NULL; p_vcl = NULL; p_viid = NULL
                while (c.pos <= c.len & substr(c.s, c.pos, 1) != "}") {
                    subkey = _qreg_parse_str(c)
                    _qreg_ws(c)
                    c.pos = c.pos + 1
                    if (subkey == "tau") t_val = _qreg_parse_num(c)
                    else if (subkey == "coefficients") c_vec = _qreg_parse_num_vec(c)
                    else if (subkey == "powell_hc_se") hc_vec = _qreg_parse_num_vec(c)
                    else if (subkey == "powell_cluster_se") cl_vec = _qreg_parse_num_vec(c)
                    else if (subkey == "iid_se") iid_vec = _qreg_parse_num_vec(c)
                    else if (subkey == "powell_bandwidth") bw_v = _qreg_parse_num(c)
                    else if (subkey == "check_loss") closs_v = _qreg_parse_num(c)
                    else if (subkey == "null_check_loss") nloss_v = _qreg_parse_num(c)
                    else if (subkey == "pseudo_r1") pr1_v = _qreg_parse_num(c)
                    else if (subkey == "iterations") it_v = _qreg_parse_num(c)
                    else if (subkey == "duality_gap") dg_v = _qreg_parse_num(c)
                    else if (subkey == "primal_residual") pr_v = _qreg_parse_num(c)
                    else if (subkey == "dual_residual") dr_v = _qreg_parse_num(c)
                    else if (subkey == "powell_hc_vcov") {
                        V_tmp = _qreg_parse_num_mat(c)
                        if (rows(V_tmp) > 0) p_vhc = &(V_tmp :+ 0)
                    }
                    else if (subkey == "powell_cluster_vcov") {
                        V_tmp = _qreg_parse_num_mat(c)
                        if (rows(V_tmp) > 0) p_vcl = &(V_tmp :+ 0)
                    }
                    else if (subkey == "iid_vcov") {
                        V_tmp = _qreg_parse_num_mat(c)
                        if (rows(V_tmp) > 0) p_viid = &(V_tmp :+ 0)
                    }
                    else _qreg_skip_val(c)
                    _qreg_ws(c)
                    if (substr(c.s, c.pos, 1) == ",") c.pos = c.pos + 1
                }
                c.pos = c.pos + 1
                if (rows(B_all) == 0) {
                    B_all = c_vec
                    SE_hc_all = hc_vec
                    SE_iid_all = iid_vec
                    if (cols(cl_vec) > 0) SE_cl_all = cl_vec
                }
                else {
                    B_all = B_all \ c_vec
                    SE_hc_all = SE_hc_all \ hc_vec
                    SE_iid_all = SE_iid_all \ iid_vec
                    if (cols(cl_vec) > 0) SE_cl_all = SE_cl_all \ cl_vec
                }
                fit_all = fit_all \ (t_val, closs_v, nloss_v, pr1_v, bw_v)
                iters_all = iters_all \ it_v
                dgap_all = dgap_all \ dg_v
                presid_all = presid_all \ pr_v
                dresid_all = dresid_all \ dr_v
                V_hc_list = V_hc_list \ p_vhc
                V_cl_list = V_cl_list \ p_vcl
                V_iid_list = V_iid_list \ p_viid

                _qreg_ws(c)
                if (substr(c.s, c.pos, 1) == ",") {
                    c.pos = c.pos + 1
                    _qreg_ws(c)
                }
            }
            c.pos = c.pos + 1
        }
        else if (key == "interquantile_90_10") {
            _qreg_ws(c)
            if (substr(c.s, c.pos, 1) != "{") {
                _qreg_skip_val(c)
            }
            else {
                has_iq = 1
                c.pos = c.pos + 1
                _qreg_ws(c)
                while (c.pos <= c.len & substr(c.s, c.pos, 1) != "}") {
                    subkey = _qreg_parse_str(c)
                    _qreg_ws(c)
                    c.pos = c.pos + 1
                    if (subkey == "diff") iq_diff = _qreg_parse_num_vec(c)
                    else if (subkey == "std_errors") iq_se = _qreg_parse_num_vec(c)
                    else if (subkey == "t_stats") iq_t = _qreg_parse_num_vec(c)
                    else if (subkey == "p_values") iq_p = _qreg_parse_num_vec(c)
                    else _qreg_skip_val(c)
                    _qreg_ws(c)
                    if (substr(c.s, c.pos, 1) == ",") c.pos = c.pos + 1
                }
                c.pos = c.pos + 1
            }
        }
        else if (key == "wald_slope_equality_90_10") {
            _qreg_ws(c)
            if (substr(c.s, c.pos, 1) != "{") {
                _qreg_skip_val(c)
            }
            else {
                has_wald = 1
                c.pos = c.pos + 1
                _qreg_ws(c)
                while (c.pos <= c.len & substr(c.s, c.pos, 1) != "}") {
                    subkey = _qreg_parse_str(c)
                    _qreg_ws(c)
                    c.pos = c.pos + 1
                    if (subkey == "num_restrictions") wald_df = _qreg_parse_num(c)
                    else if (subkey == "chi2_stat") wald_chi2 = _qreg_parse_num(c)
                    else if (subkey == "chi2_pvalue") wald_p = _qreg_parse_num(c)
                    else if (subkey == "f_stat") wald_f = _qreg_parse_num(c)
                    else if (subkey == "f_pvalue") wald_fp = _qreg_parse_num(c)
                    else _qreg_skip_val(c)
                    _qreg_ws(c)
                    if (substr(c.s, c.pos, 1) == ",") c.pos = c.pos + 1
                }
                c.pos = c.pos + 1
            }
        }
        else if (key == "counterfactual") {
            _qreg_ws(c)
            if (substr(c.s, c.pos, 1) != "{") {
                _qreg_skip_val(c)
            }
            else {
                has_cfm = 1
                c.pos = c.pos + 1
                _qreg_ws(c)
                while (c.pos <= c.len & substr(c.s, c.pos, 1) != "}") {
                    subkey = _qreg_parse_str(c)
                    _qreg_ws(c)
                    c.pos = c.pos + 1
                    if (subkey == "n_group0") cfm_n0 = _qreg_parse_num(c)
                    else if (subkey == "n_group1") cfm_n1 = _qreg_parse_num(c)
                    else if (subkey == "eval_taus") cf_taus = _qreg_parse_num_vec(c)
                    else if (subkey == "total_effect") cf_tot = _qreg_parse_effect_point(c)
                    else if (subkey == "structure_effect") cf_str = _qreg_parse_effect_point(c)
                    else if (subkey == "composition_effect") cf_cmp = _qreg_parse_effect_point(c)
                    else if (subkey == "specification_error") cf_err = _qreg_parse_num_vec(c)
                    else _qreg_skip_val(c)
                    _qreg_ws(c)
                    if (substr(c.s, c.pos, 1) == ",") c.pos = c.pos + 1
                }
                c.pos = c.pos + 1
            }
        }
        else {
            _qreg_skip_val(c)
        }

        _qreg_ws(c)
        ch = substr(c.s, c.pos, 1)
        if (ch == ",") {
            c.pos = c.pos + 1
            _qreg_ws(c)
        }
    }

    p_len = cols(B_all)
    k_len = rows(B_all)

    // Map internal __qreg_xJ__ names back to Stata variable names, moving intercept to _cons last
    user_x = tokens(xvars_str)
    has_cons = 0
    if (intercept_only) {
        stata_names = ("_cons")
        perm = (1)
        has_cons = 1
    }
    else if (cols(raw_xnames) == p_len & raw_xnames[1] == "intercept") {
        has_cons = 1
        stata_names = J(1, p_len, "")
        perm = J(1, p_len, 1)
        for (j = 2; j <= p_len; j++) {
            stata_names[j - 1] = user_x[j - 1]
            perm[j - 1] = j
        }
        stata_names[p_len] = "_cons"
        perm[p_len] = 1
    }
    else {
        stata_names = user_x
        perm = 1..p_len
    }

    B_all = B_all[, perm]
    SE_hc_all = SE_hc_all[, perm]
    SE_iid_all = SE_iid_all[, perm]
    if (rows(SE_cl_all) == k_len) SE_cl_all = SE_cl_all[, perm]

    // Select primary quantile index (closest to target_tau)
    best_k = 1
    best_diff = abs(fit_all[1, 1] - target_tau)
    for (k_idx = 2; k_idx <= k_len; k_idx++) {
        if (abs(fit_all[k_idx, 1] - target_tau) < best_diff) {
            best_diff = abs(fit_all[k_idx, 1] - target_tau)
            best_k = k_idx
        }
    }

    b_sel = B_all[best_k, ]
    if (se_mode == "cluster" & rows(SE_cl_all) == k_len) {
        se_sel = SE_cl_all[best_k, ]
        SE_active_all = SE_cl_all
        dof_val = n_clust - 1
        if (V_cl_list[best_k] != NULL) V_sel = (*(V_cl_list[best_k]))[perm, perm]
        else V_sel = diag(se_sel :^ 2)
    }
    else if (se_mode == "iid") {
        se_sel = SE_iid_all[best_k, ]
        SE_active_all = SE_iid_all
        dof_val = n_obs - p_len
        if (V_iid_list[best_k] != NULL) V_sel = (*(V_iid_list[best_k]))[perm, perm]
        else V_sel = diag(se_sel :^ 2)
    }
    else {
        se_sel = SE_hc_all[best_k, ]
        SE_active_all = SE_hc_all
        dof_val = n_obs - p_len
        if (V_hc_list[best_k] != NULL) V_sel = (*(V_hc_list[best_k]))[perm, perm]
        else V_sel = diag(se_sel :^ 2)
    }
    V_sel = 0.5 * (V_sel + V_sel')

    colstripe = (J(p_len, 1, ""), stata_names')
    st_matrix(b_name, b_sel)
    st_matrixcolstripe(b_name, colstripe)

    st_matrix(V_name, V_sel)
    st_matrixrowstripe(V_name, colstripe)
    st_matrixcolstripe(V_name, colstripe)

    st_matrix(se_hc_name, SE_hc_all[best_k, ])
    st_matrixcolstripe(se_hc_name, colstripe)

    st_matrix(se_iid_name, SE_iid_all[best_k, ])
    st_matrixcolstripe(se_iid_name, colstripe)

    if (has_cl & rows(SE_cl_all) == k_len) {
        st_matrix(se_cl_name, SE_cl_all[best_k, ])
        st_matrixcolstripe(se_cl_name, colstripe)
    }

    if (k_len > 1) {
        rowstripe = J(k_len, 2, "")
        for (k_idx = 1; k_idx <= k_len; k_idx++) {
            rowstripe[k_idx, 2] = "q" + subinstr(strofreal(100 * fit_all[k_idx, 1], "%12.0g"), ".", "_", .)
        }
        st_matrix(taus_vec_name, fit_all[, 1]')
        st_matrixcolstripe(taus_vec_name, rowstripe)

        st_matrix(B_mat_name, B_all)
        st_matrixrowstripe(B_mat_name, rowstripe)
        st_matrixcolstripe(B_mat_name, colstripe)

        st_matrix(SE_mat_name, SE_active_all)
        st_matrixrowstripe(SE_mat_name, rowstripe)
        st_matrixcolstripe(SE_mat_name, colstripe)

        st_matrix(fit_mat_name, fit_all)
        st_matrixrowstripe(fit_mat_name, rowstripe)
        st_matrixcolstripe(fit_mat_name, (J(5, 1, ""), ("tau" \ "check_loss" \ "null_loss" \ "pseudo_r1" \ "powell_bw")))
    }

    if (has_iq & cols(iq_diff) == p_len) {
        iq_mat = (iq_diff[, perm] \ iq_se[, perm] \ iq_t[, perm] \ iq_p[, perm])
        st_matrix(iq_mat_name, iq_mat)
        st_matrixrowstripe(iq_mat_name, (J(4, 1, ""), ("diff" \ "se" \ "t" \ "p")))
        st_matrixcolstripe(iq_mat_name, colstripe)
    }
    else {
        has_iq = 0
    }

    cf_tot_v = .; cf_str_v = .; cf_cmp_v = .; cf_err_v = .
    if (has_cfm & cols(cf_taus) > 0) {
        cfm_mat = (cf_taus', cf_tot', cf_str', cf_cmp', cf_err')
        st_matrix(cfm_mat_name, cfm_mat)
        st_matrixcolstripe(cfm_mat_name, (J(5, 1, ""), ("tau" \ "total" \ "structure" \ "composition" \ "spec_err")))
        cf_best_k = 1
        best_diff = abs(cf_taus[1] - fit_all[best_k, 1])
        for (k_idx = 2; k_idx <= cols(cf_taus); k_idx++) {
            if (abs(cf_taus[k_idx] - fit_all[best_k, 1]) < best_diff) {
                best_diff = abs(cf_taus[k_idx] - fit_all[best_k, 1])
                cf_best_k = k_idx
            }
        }
        cf_tot_v = cf_tot[cf_best_k]
        cf_str_v = cf_str[cf_best_k]
        cf_cmp_v = cf_cmp[cf_best_k]
        cf_err_v = cf_err[cf_best_k]
    }
    else {
        has_cfm = 0
    }

    // Return scalar locals to calling Stata program (Stata %fmt via strofreal)
    st_local("QREG_N", strofreal(n_obs, "%20.0f"))
    st_local("QREG_P", strofreal(p_len, "%20.0f"))
    st_local("QREG_K", strofreal(k_len, "%20.0f"))
    st_local("QREG_DOF", strofreal(dof_val, "%20.0f"))
    st_local("QREG_HAS_CONS", strofreal(has_cons, "%20.0f"))
    st_local("QREG_TAU", strofreal(fit_all[best_k, 1], "%24.16e"))
    st_local("QREG_CHECK_LOSS", strofreal(fit_all[best_k, 2], "%24.16e"))
    st_local("QREG_NULL_LOSS", strofreal(fit_all[best_k, 3], "%24.16e"))
    st_local("QREG_PSEUDO_R1", strofreal(fit_all[best_k, 4], "%24.16e"))
    st_local("QREG_BW", strofreal(fit_all[best_k, 5], "%24.16e"))
    st_local("QREG_ITERS", strofreal(iters_all[best_k], "%20.0f"))
    st_local("QREG_DGAP", strofreal(dgap_all[best_k], "%24.16e"))
    st_local("QREG_PRESID", strofreal(presid_all[best_k], "%24.16e"))
    st_local("QREG_DRESID", strofreal(dresid_all[best_k], "%24.16e"))
    st_local("QREG_ELAPSED_MS", strofreal(elapsed_ms, "%24.16e"))
    st_local("QREG_TOTAL_MS", strofreal(total_ms, "%24.16e"))
    st_local("QREG_CROSSINGS", strofreal(crossings, "%20.0f"))
    st_local("QREG_HAS_CL", strofreal(has_cl, "%20.0f"))
    st_local("QREG_NCLUST", has_cl ? strofreal(n_clust, "%20.0f") : "0")
    st_local("QREG_HAS_IQ", strofreal(has_iq, "%20.0f"))
    st_local("QREG_HAS_WALD", strofreal(has_wald, "%20.0f"))
    st_local("QREG_WALD_DF", has_wald ? strofreal(wald_df, "%20.0f") : "0")
    st_local("QREG_WALD_CHI2", has_wald ? strofreal(wald_chi2, "%24.16e") : "0")
    st_local("QREG_WALD_P", has_wald ? strofreal(wald_p, "%24.16e") : "0")
    st_local("QREG_WALD_F", has_wald ? strofreal(wald_f, "%24.16e") : "0")
    st_local("QREG_WALD_FP", (has_wald & wald_fp < .) ? strofreal(wald_fp, "%24.16e") : ".")
    st_local("QREG_HAS_CFM", strofreal(has_cfm, "%20.0f"))
    st_local("QREG_CFM_N0", has_cfm ? strofreal(cfm_n0, "%20.0f") : "0")
    st_local("QREG_CFM_N1", has_cfm ? strofreal(cfm_n1, "%20.0f") : "0")
    st_local("QREG_CFM_TOT", has_cfm ? strofreal(cf_tot_v, "%24.16e") : "0")
    st_local("QREG_CFM_STR", has_cfm ? strofreal(cf_str_v, "%24.16e") : "0")
    st_local("QREG_CFM_CMP", has_cfm ? strofreal(cf_cmp_v, "%24.16e") : "0")
    st_local("QREG_CFM_ERR", has_cfm ? strofreal(cf_err_v, "%24.16e") : "0")
}
end
