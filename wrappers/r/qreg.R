#!/usr/bin/env Rscript
# Zero-dependency R wrapper for the pure-Rust qreg-rs engine (qreg-cli).
#
# Marshals R formulas, data.frames, or matrices to the compiled Rust `qreg`
# binary using `data.table::fwrite` (with base `utils::write.csv` fallback) and
# parses the returned JSON with a built-in pure base-R RFC 8259 parser (zero
# jsonlite or external CRAN dependencies required).
#
# Usage:
#   source("wrappers/r/qreg.R")
#   fit <- qreg(log_wage ~ education + experience + union, data = df,
#               tau = c(0.10, 0.50, 0.90), cluster = "cluster", group = "union")
#   print(fit)
#   head(fit$tidy)
#   vcov(fit)

# ---------------------------------------------------------------------------
# Pure base-R RFC 8259 JSON parser (zero external package dependencies)
# ---------------------------------------------------------------------------

.qreg_unescape_json_string <- function(raw_tok) {
  inner <- substr(raw_tok, 2L, nchar(raw_tok) - 1L)
  if (!grepl("\\", inner, fixed = TRUE)) {
    return(inner)
  }
  # Decode \uXXXX unicode escapes if present
  if (grepl("\\\\u[0-9a-fA-F]{4}", inner, perl = TRUE)) {
    m <- gregexpr("\\\\u([0-9a-fA-F]{4})", inner, perl = TRUE)
    hits <- regmatches(inner, m)[[1L]]
    if (length(hits) > 0L) {
      repl <- vapply(
        hits,
        function(h) intToUtf8(strtoi(substr(h, 3L, 6L), base = 16L)),
        character(1L),
        USE.NAMES = FALSE
      )
      regmatches(inner, m) <- list(repl)
    }
  }
  # Decode standard RFC 8259 single-character escapes in a single pass
  m2 <- gregexpr('\\\\["\\\\/bfnrt]', inner, perl = TRUE)
  hits2 <- regmatches(inner, m2)[[1L]]
  if (length(hits2) > 0L) {
    esc_map <- c(
      '\\"' = '"',
      '\\\\' = '\\',
      '\\/' = '/',
      '\\b' = '\b',
      '\\f' = '\f',
      '\\n' = '\n',
      '\\r' = '\r',
      '\\t' = '\t'
    )
    regmatches(inner, m2) <- list(unname(esc_map[hits2]))
  }
  inner
}

.qreg_parse_json <- function(text) {
  if (length(text) > 1L) {
    text <- paste(text, collapse = "\n")
  }
  pattern <- paste0(
    '"(?:\\\\.|[^"\\\\])*"',
    '|true|false|null',
    '|-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?',
    '|[\\[\\]\\{\\}:,]'
  )
  m <- gregexpr(pattern, text, perl = TRUE)
  tokens <- regmatches(text, m)[[1L]]
  n_tok <- length(tokens)
  if (n_tok == 0L) {
    stop("qreg: empty JSON payload returned by qreg-cli", call. = FALSE)
  }

  state <- new.env(parent = emptyenv())
  state$tokens <- tokens
  state$pos <- 1L
  state$n <- n_tok

  parse_value <- function() {
    if (state$pos > state$n) {
      stop("qreg: unexpected end of JSON payload", call. = FALSE)
    }
    tok <- state$tokens[[state$pos]]
    state$pos <- state$pos + 1L

    if (tok == "{") {
      out <- list()
      if (state$pos <= state$n && state$tokens[[state$pos]] == "}") {
        state$pos <- state$pos + 1L
        return(out)
      }
      keys <- character(0L)
      vals <- list()
      idx <- 0L
      repeat {
        if (state$pos > state$n) stop("qreg: unterminated JSON object", call. = FALSE)
        k_tok <- state$tokens[[state$pos]]
        state$pos <- state$pos + 1L
        if (substr(k_tok, 1L, 1L) != '"') {
          stop(sprintf("qreg: expected JSON key string, got '%s'", k_tok), call. = FALSE)
        }
        key <- .qreg_unescape_json_string(k_tok)
        if (state$pos > state$n || state$tokens[[state$pos]] != ":") {
          stop("qreg: expected ':' after JSON object key", call. = FALSE)
        }
        state$pos <- state$pos + 1L
        idx <- idx + 1L
        keys[[idx]] <- key
        vals[[idx]] <- parse_value()

        if (state$pos > state$n) stop("qreg: unterminated JSON object", call. = FALSE)
        sep <- state$tokens[[state$pos]]
        state$pos <- state$pos + 1L
        if (sep == "}") break
        if (sep != ",") {
          stop(sprintf("qreg: expected ',' or '}' in JSON object, got '%s'", sep), call. = FALSE)
        }
      }
      names(vals) <- keys
      return(vals)
    }

    if (tok == "[") {
      if (state$pos <= state$n && state$tokens[[state$pos]] == "]") {
        state$pos <- state$pos + 1L
        return(list())
      }
      items <- list()
      idx <- 0L
      repeat {
        idx <- idx + 1L
        items[[idx]] <- parse_value()
        if (state$pos > state$n) stop("qreg: unterminated JSON array", call. = FALSE)
        sep <- state$tokens[[state$pos]]
        state$pos <- state$pos + 1L
        if (sep == "]") break
        if (sep != ",") {
          stop(sprintf("qreg: expected ',' or ']' in JSON array, got '%s'", sep), call. = FALSE)
        }
      }
      # Simplify homogeneous atomic arrays (matching jsonlite::fromJSON)
      is_scalar_num <- vapply(items, function(z) is.numeric(z) && length(z) == 1L, logical(1L))
      if (all(is_scalar_num)) return(as.numeric(unlist(items, use.names = FALSE)))
      is_scalar_chr <- vapply(items, function(z) is.character(z) && length(z) == 1L, logical(1L))
      if (all(is_scalar_chr)) return(as.character(unlist(items, use.names = FALSE)))
      is_scalar_lgl <- vapply(items, function(z) is.logical(z) && length(z) == 1L, logical(1L))
      if (all(is_scalar_lgl)) return(as.logical(unlist(items, use.names = FALSE)))
      return(items)
    }

    if (substr(tok, 1L, 1L) == '"') return(.qreg_unescape_json_string(tok))
    if (tok == "true") return(TRUE)
    if (tok == "false") return(FALSE)
    if (tok == "null") return(NULL)
    as.numeric(tok)
  }

  parse_value()
}

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

.qreg_script_dir <- function() {
  # 1. source(".../wrappers/r/qreg.R") frame file path
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
    if (is.character(ofile) && length(ofile) == 1L && nzchar(ofile)) {
      return(dirname(normalizePath(ofile, mustWork = FALSE)))
    }
  }
  # 2. Rscript --file=...
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) >= 1L) {
    path <- sub("^--file=", "", file_arg[[1L]])
    return(dirname(normalizePath(path, mustWork = FALSE)))
  }
  getwd()
}

.qreg_is_executable <- function(path) {
  if (!is.character(path) || length(path) != 1L || !nzchar(path)) return(FALSE)
  if (!file.exists(path) || dir.exists(path)) return(FALSE)
  if (.Platform$OS.type == "windows") return(TRUE)
  unname(file.access(path, mode = 1L)) == 0L
}

#' Locate the compiled Rust `qreg` executable (from crate `qreg-cli`).
#'
#' Search order:
#'   1. Explicit `binary` argument
#'   2. `QREG_BIN` environment variable
#'   3. `<repo_root>/target/{release,debug}/{qreg,qreg-cli}`
#'   4. `$CARGO_TARGET_DIR/{release,debug}/{qreg,qreg-cli}`
#'   5. `qreg` or `qreg-cli` on `PATH`
qreg_find_binary <- function(binary = NULL) {
  exe_names <- if (.Platform$OS.type == "windows") {
    c("qreg.exe", "qreg", "qreg-cli.exe", "qreg-cli")
  } else {
    c("qreg", "qreg-cli")
  }

  if (!is.null(binary)) {
    p <- path.expand(as.character(binary)[[1L]])
    if (.qreg_is_executable(p)) return(normalizePath(p, mustWork = TRUE))
    stop(sprintf("Specified qreg binary is not executable: %s", p), call. = FALSE)
  }

  env_bin <- Sys.getenv("QREG_BIN", unset = "")
  if (nzchar(env_bin)) {
    p <- path.expand(env_bin)
    if (.qreg_is_executable(p)) return(normalizePath(p, mustWork = TRUE))
    stop(sprintf("QREG_BIN points to a non-executable path: %s", p), call. = FALSE)
  }

  script_dir <- .qreg_script_dir()
  candidate_roots <- unique(c(
    normalizePath(file.path(script_dir, "..", ".."), mustWork = FALSE),
    normalizePath(getwd(), mustWork = FALSE)
  ))
  search_dirs <- character(0L)
  for (root in candidate_roots) {
    search_dirs <- c(
      search_dirs,
      file.path(root, "target", "release"),
      file.path(root, "target", "debug")
    )
  }
  cargo_dir <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_dir)) {
    ct <- path.expand(cargo_dir)
    search_dirs <- c(search_dirs, file.path(ct, "release"), file.path(ct, "debug"))
  }

  for (d in unique(search_dirs)) {
    for (nm in exe_names) {
      cand <- file.path(d, nm)
      if (.qreg_is_executable(cand)) return(normalizePath(cand, mustWork = TRUE))
    }
  }

  for (nm in c("qreg", "qreg-cli")) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && .qreg_is_executable(found)) {
      return(normalizePath(found, mustWork = TRUE))
    }
  }

  stop(
    paste0(
      "Could not locate the compiled Rust 'qreg' binary. ",
      "Build it with `cargo build --release` in the qreg-rs repository ",
      "or set Sys.setenv(QREG_BIN = '/path/to/qreg')."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

.qreg_resolve_aux_vector <- function(arg, data, n_full, label) {
  if (is.null(arg)) return(NULL)
  if (inherits(arg, "formula")) {
    vars <- all.vars(arg)
    if (length(vars) != 1L) {
      stop(sprintf("%s formula must reference exactly one column", label), call. = FALSE)
    }
    if (is.null(data) || !(vars[[1L]] %in% names(data))) {
      stop(sprintf("%s column '%s' not found in data", label, vars[[1L]]), call. = FALSE)
    }
    return(data[[vars[[1L]]]])
  }
  if (is.character(arg) && length(arg) == 1L && !is.null(data) && (arg %in% names(data))) {
    return(data[[arg]])
  }
  if (length(arg) != n_full) {
    stop(
      sprintf("%s length (%d) does not match number of rows (%d)", label, length(arg), n_full),
      call. = FALSE
    )
  }
  arg
}

.qreg_to_vcov_matrix <- function(rows_list, x_names) {
  if (is.null(rows_list)) return(NULL)
  p <- length(x_names)
  mat <- do.call(rbind, lapply(rows_list, as.numeric))
  if (!is.matrix(mat) || nrow(mat) != p || ncol(mat) != p) {
    return(NULL)
  }
  rownames(mat) <- x_names
  colnames(mat) <- x_names
  mat
}

.qreg_parse_estimate_result <- function(
  payload,
  is_process,
  se,
  alpha,
  y_name_override = NULL,
  x_name_map = NULL,
  call_expr = NULL
) {
  y_name <- if (!is.null(y_name_override)) y_name_override else as.character(payload[["y_name"]])
  raw_x_names <- as.character(payload[["x_names"]])
  x_names <- if (!is.null(x_name_map)) {
    vapply(
      raw_x_names,
      function(nm) {
        if (nm %in% names(x_name_map)) {
          x_name_map[[nm]]
        } else if (nm == "intercept") {
          "(Intercept)"
        } else {
          nm
        }
      },
      character(1L),
      USE.NAMES = FALSE
    )
  } else {
    raw_x_names
  }

  n_obs <- as.integer(payload[["n_obs"]])
  n_params <- as.integer(payload[["n_params"]])
  n_clusters <- if (is.null(payload[["n_clusters"]])) NULL else as.integer(payload[["n_clusters"]])
  ests <- payload[["estimates"]]
  k_len <- length(ests)
  taus <- vapply(ests, function(e) as.numeric(e[["tau"]]), numeric(1L))
  tau_labels <- sprintf("tau=%g", taus)

  coef_mat <- matrix(0.0, nrow = n_params, ncol = k_len, dimnames = list(x_names, tau_labels))
  hc_se_mat <- matrix(0.0, nrow = n_params, ncol = k_len, dimnames = list(x_names, tau_labels))
  iid_se_mat <- matrix(0.0, nrow = n_params, ncol = k_len, dimnames = list(x_names, tau_labels))
  has_cluster <- all(vapply(ests, function(e) !is.null(e[["powell_cluster_se"]]), logical(1L)))
  cl_se_mat <- if (has_cluster) {
    matrix(0.0, nrow = n_params, ncol = k_len, dimnames = list(x_names, tau_labels))
  } else {
    NULL
  }

  hc_vcov_list <- vector("list", k_len)
  cl_vcov_list <- if (has_cluster) vector("list", k_len) else NULL
  iid_vcov_list <- vector("list", k_len)
  names(hc_vcov_list) <- tau_labels
  names(iid_vcov_list) <- tau_labels
  if (has_cluster) names(cl_vcov_list) <- tau_labels

  check_loss <- numeric(k_len)
  null_check_loss <- numeric(k_len)
  pseudo_r1 <- numeric(k_len)
  powell_bw <- numeric(k_len)
  iterations <- integer(k_len)
  duality_gap <- numeric(k_len)
  used_preproc <- logical(k_len)

  for (k in seq_len(k_len)) {
    e <- ests[[k]]
    coef_mat[, k] <- as.numeric(e[["coefficients"]])
    hc_se_mat[, k] <- as.numeric(e[["powell_hc_se"]])
    iid_se_mat[, k] <- as.numeric(e[["iid_se"]])
    if (has_cluster) cl_se_mat[, k] <- as.numeric(e[["powell_cluster_se"]])

    hc_vcov_list[[k]] <- .qreg_to_vcov_matrix(e[["powell_hc_vcov"]], x_names)
    iid_vcov_list[[k]] <- .qreg_to_vcov_matrix(e[["iid_vcov"]], x_names)
    if (has_cluster) cl_vcov_list[[k]] <- .qreg_to_vcov_matrix(e[["powell_cluster_vcov"]], x_names)

    check_loss[[k]] <- as.numeric(e[["check_loss"]])
    null_check_loss[[k]] <- as.numeric(e[["null_check_loss"]])
    pseudo_r1[[k]] <- as.numeric(e[["pseudo_r1"]])
    powell_bw[[k]] <- as.numeric(e[["powell_bandwidth"]])
    iterations[[k]] <- as.integer(e[["iterations"]])
    duality_gap[[k]] <- as.numeric(e[["duality_gap"]])
    used_preproc[[k]] <- isTRUE(e[["used_preprocessing"]])
  }

  chosen_se <- if (is.null(se)) {
    if (has_cluster) "powell_cluster" else "powell_hc"
  } else {
    match.arg(se, c("powell_hc", "powell_cluster", "iid"))
  }

  if (chosen_se == "powell_cluster") {
    if (!has_cluster) {
      stop("se = 'powell_cluster' requested, but no cluster variable was supplied", call. = FALSE)
    }
    se_mat <- cl_se_mat
    vcov_list <- cl_vcov_list
    dof <- if (!is.null(n_clusters)) as.numeric(n_clusters - 1L) else as.numeric(n_obs - n_params)
  } else if (chosen_se == "powell_hc") {
    se_mat <- hc_se_mat
    vcov_list <- hc_vcov_list
    dof <- as.numeric(n_obs - n_params)
  } else {
    se_mat <- iid_se_mat
    vcov_list <- iid_vcov_list
    dof <- as.numeric(n_obs - n_params)
  }

  t_crit <- stats::qt(1.0 - alpha / 2.0, df = dof)
  tidy_rows <- vector("list", k_len)
  for (k in seq_len(k_len)) {
    est_k <- coef_mat[, k]
    se_k <- se_mat[, k]
    t_k <- ifelse(se_k > 0.0, est_k / se_k, NA_real_)
    p_k <- 2.0 * stats::pt(abs(t_k), df = dof, lower.tail = FALSE)
    tidy_rows[[k]] <- data.frame(
      tau = rep(taus[[k]], n_params),
      term = x_names,
      estimate = unname(est_k),
      std.error = unname(se_k),
      powell_hc_se = unname(hc_se_mat[, k]),
      powell_cluster_se = if (has_cluster) unname(cl_se_mat[, k]) else rep(NA_real_, n_params),
      iid_se = unname(iid_se_mat[, k]),
      statistic = unname(t_k),
      p.value = unname(p_k),
      conf.low = unname(est_k - t_crit * se_k),
      conf.high = unname(est_k + t_crit * se_k),
      stringsAsFactors = FALSE
    )
  }
  tidy_df <- do.call(rbind, tidy_rows)
  rownames(tidy_df) <- NULL

  fit_stats <- data.frame(
    tau = taus,
    check_loss = check_loss,
    null_check_loss = null_check_loss,
    pseudo_r1 = pseudo_r1,
    powell_bandwidth = powell_bw,
    iterations = iterations,
    duality_gap = duality_gap,
    used_preprocessing = used_preproc,
    stringsAsFactors = FALSE
  )

  iq_df <- NULL
  iq <- payload[["interquantile_90_10"]]
  if (!is.null(iq)) {
    iq_df <- data.frame(
      term = x_names,
      diff = as.numeric(iq[["diff"]]),
      std.error = as.numeric(iq[["std_errors"]]),
      statistic = as.numeric(iq[["t_stats"]]),
      p.value = as.numeric(iq[["p_values"]]),
      stringsAsFactors = FALSE
    )
  }

  cf_out <- NULL
  cf <- payload[["counterfactual"]]
  if (!is.null(cf) && is.list(cf)) {
    cf_covs <- as.character(cf[["covariates"]])
    if (!is.null(x_name_map)) {
      cf_covs <- vapply(
        cf_covs,
        function(nm) {
          if (nm %in% names(x_name_map)) {
            x_name_map[[nm]]
          } else if (nm == "intercept") {
            "(Intercept)"
          } else {
            nm
          }
        },
        character(1L),
        USE.NAMES = FALSE
      )
    }
    tot_eff <- cf[["total_effect"]]
    str_eff <- cf[["structure_effect"]]
    cmp_eff <- cf[["composition_effect"]]
    cf_tbl <- data.frame(
      tau = as.numeric(cf[["eval_taus"]]),
      total = as.numeric(tot_eff[["point"]]),
      structure = as.numeric(str_eff[["point"]]),
      composition = as.numeric(cmp_eff[["point"]]),
      specification_error = as.numeric(cf[["specification_error"]]),
      stringsAsFactors = FALSE
    )
    if (!is.null(tot_eff[["se_sd"]])) {
      cf_tbl$total_se_sd <- as.numeric(tot_eff[["se_sd"]])
      cf_tbl$total_se_iqr <- as.numeric(tot_eff[["se_iqr"]])
      cf_tbl$total_uniform_lower <- as.numeric(tot_eff[["uniform_lower"]])
      cf_tbl$total_uniform_upper <- as.numeric(tot_eff[["uniform_upper"]])
      cf_tbl$structure_se_sd <- as.numeric(str_eff[["se_sd"]])
      cf_tbl$structure_se_iqr <- as.numeric(str_eff[["se_iqr"]])
      cf_tbl$composition_se_sd <- as.numeric(cmp_eff[["se_sd"]])
      cf_tbl$composition_se_iqr <- as.numeric(cmp_eff[["se_iqr"]])
    }
    cf_tests <- NULL
    raw_tests <- cf[["tests"]]
    if (length(raw_tests) > 0L) {
      cf_tests <- do.call(
        rbind,
        lapply(raw_tests, function(t) {
          data.frame(
            component = as.character(t[["component"]]),
            hypothesis = as.character(t[["hypothesis"]]),
            ks_stat = as.numeric(t[["ks_stat"]]),
            ks_pvalue = as.numeric(t[["ks_pvalue"]]),
            cms_stat = as.numeric(t[["cms_stat"]]),
            cms_pvalue = as.numeric(t[["cms_pvalue"]]),
            stringsAsFactors = FALSE
          )
        })
      )
      rownames(cf_tests) <- NULL
    }
    cf_out <- list(
      n_group0 = as.integer(cf[["n_group0"]]),
      n_group1 = as.integer(cf[["n_group1"]]),
      covariates = cf_covs,
      bootstrap_reps_completed = as.integer(cf[["bootstrap_reps_completed"]]),
      table = cf_tbl,
      tests = cf_tests
    )
  }

  has_vcov <- !is.null(vcov_list[[1L]])
  structure(
    list(
      tidy = tidy_df,
      fit_stats = fit_stats,
      coefficients = if (is_process) coef_mat else coef_mat[, 1L],
      std_errors = if (is_process) se_mat else se_mat[, 1L],
      powell_hc_se = if (is_process) hc_se_mat else hc_se_mat[, 1L],
      powell_cluster_se = if (!has_cluster) NULL else if (is_process) cl_se_mat else cl_se_mat[, 1L],
      iid_se = if (is_process) iid_se_mat else iid_se_mat[, 1L],
      vcov = if (!has_vcov) NULL else if (is_process) vcov_list else vcov_list[[1L]],
      powell_hc_vcov = if (!has_vcov) NULL else if (is_process) hc_vcov_list else hc_vcov_list[[1L]],
      powell_cluster_vcov = if (!has_cluster || !has_vcov) NULL else if (is_process) cl_vcov_list else cl_vcov_list[[1L]],
      iid_vcov = if (!has_vcov) NULL else if (is_process) iid_vcov_list else iid_vcov_list[[1L]],
      taus = taus,
      y_name = y_name,
      x_names = x_names,
      n_obs = n_obs,
      n_params = n_params,
      n_clusters = n_clusters,
      dof = dof,
      se_type = chosen_se,
      alpha = alpha,
      is_process = is_process,
      crossing_diagnostics = payload[["crossing_diagnostics"]],
      interquantile_90_10 = iq_df,
      wald_slope_equality_90_10 = payload[["wald_slope_equality_90_10"]],
      counterfactual = cf_out,
      elapsed_ms = as.numeric(payload[["elapsed_ms"]]),
      total_ms = as.numeric(payload[["total_ms"]]),
      max_duality_gap = as.numeric(payload[["max_duality_gap"]]),
      call = call_expr
    ),
    class = "qreg_rs"
  )
}

.qreg_run_cli <- function(
  bin_path,
  csv_path,
  json_path,
  y_col = NULL,
  x_cols = NULL,
  weight_col = NULL,
  cluster_col = NULL,
  group_col = NULL,
  add_intercept = FALSE,
  tau_vec = NULL,
  tol = 1e-10,
  threads = NULL,
  preprocess = TRUE,
  bootstrap_reps = 0L,
  seed = 2026L,
  include_vcov = TRUE
) {
  args <- c(
    "estimate",
    "--input", csv_path,
    "--output", json_path,
    "--tol", sprintf("%.17g", tol),
    "--seed", as.character(as.integer(seed))
  )
  if (!is.null(y_col)) args <- c(args, "--y-col", y_col)
  if (!is.null(x_cols)) args <- c(args, "--x-cols", paste(x_cols, collapse = ","))
  if (!is.null(weight_col)) args <- c(args, "--weight-col", weight_col)
  if (!is.null(cluster_col)) args <- c(args, "--cluster-col", cluster_col)
  if (!is.null(group_col)) args <- c(args, "--group-col", group_col)
  if (isTRUE(add_intercept)) args <- c(args, "--add-intercept")
  if (!is.null(tau_vec)) {
    if (length(tau_vec) == 1L) {
      args <- c(args, "--tau", sprintf("%.17g", tau_vec[[1L]]))
    } else {
      args <- c(args, "--taus", paste(sprintf("%.17g", tau_vec), collapse = ","))
    }
  }
  if (!is.null(threads)) args <- c(args, "--threads", as.character(as.integer(threads)))
  if (!isTRUE(preprocess)) args <- c(args, "--no-preprocess")
  if (as.integer(bootstrap_reps) > 0L) {
    args <- c(args, "--bootstrap-reps", as.character(as.integer(bootstrap_reps)))
  }
  if (isTRUE(include_vcov)) args <- c(args, "--vcov")

  out <- suppressWarnings(system2(bin_path, args = args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    msg <- paste(out, collapse = "\n")
    stop(sprintf("qreg-cli exited with status %d: %s", status, msg), call. = FALSE)
  }

  raw_text <- if (file.exists(json_path)) {
    paste(readLines(json_path, warn = FALSE), collapse = "\n")
  } else {
    paste(out, collapse = "\n")
  }
  .qreg_parse_json(raw_text)
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

#' Fit Quantile Regression, Quantile Process & CFM (2013) Decomposition via Rust `qreg-cli`
#'
#' Accepts either an R formula + `data.frame` (`qreg(y ~ x1 + x2, data = df)`)
#' or numeric vector `y` + design matrix `x` (`qreg(y = y, x = X)`). Writes
#' temporary CSV via `data.table::fwrite` (falling back to `utils::write.csv`),
#' invokes the compiled Rust `qreg` binary, and returns a tidy `"qreg_rs"` list.
qreg <- function(
  formula = NULL,
  data = NULL,
  tau = 0.5,
  y = NULL,
  x = NULL,
  weights = NULL,
  cluster = NULL,
  group = NULL,
  se = NULL,
  alpha = 0.05,
  add_intercept = TRUE,
  tol = 1e-10,
  threads = NULL,
  preprocess = TRUE,
  bootstrap_reps = 0L,
  seed = 2026L,
  include_vcov = TRUE,
  binary = NULL
) {
  call_expr <- match.call()
  if (!is.numeric(alpha) || length(alpha) != 1L || alpha <= 0 || alpha >= 1) {
    stop("alpha must be a scalar strictly in (0, 1)", call. = FALSE)
  }

  if (is.null(tau)) {
    tau_vec <- NULL
    is_process <- TRUE
  } else {
    tau_vec <- as.numeric(tau)
    if (length(tau_vec) == 0L || any(!is.finite(tau_vec)) || any(tau_vec <= 0 | tau_vec >= 1)) {
      stop("tau must contain finite values strictly in (0, 1)", call. = FALSE)
    }
    if (length(tau_vec) > 1L && any(diff(tau_vec) <= 0)) {
      stop("tau grid must be strictly increasing", call. = FALSE)
    }
    is_process <- length(tau_vec) > 1L
  }

  # Resolve design matrix X, response y, and auxiliary vectors
  if (!is.null(formula)) {
    if (!inherits(formula, "formula")) {
      stop("formula must be a valid R formula (e.g. y ~ x1 + x2)", call. = FALSE)
    }
    mf_full <- stats::model.frame(formula, data = data, na.action = stats::na.pass)
    n_full <- nrow(mf_full)
    y_raw <- as.numeric(stats::model.response(mf_full))
    y_name <- paste(deparse(formula[[2L]]), collapse = "")
    x_raw <- stats::model.matrix(attr(mf_full, "terms"), data = mf_full)
    x_names <- colnames(x_raw)
    w_raw <- .qreg_resolve_aux_vector(weights, data, n_full, "weights")
    cl_raw <- .qreg_resolve_aux_vector(cluster, data, n_full, "cluster")
    grp_raw <- .qreg_resolve_aux_vector(group, data, n_full, "group")
    cli_add_intercept <- FALSE
  } else {
    if (is.null(y) || is.null(x)) {
      stop("Provide either (formula, data) or (y, x)", call. = FALSE)
    }
    y_raw <- as.numeric(y)
    y_name <- "y"
    x_raw <- if (is.matrix(x)) x else as.matrix(x)
    storage.mode(x_raw) <- "double"
    n_full <- length(y_raw)
    if (nrow(x_raw) != n_full) {
      stop(sprintf("Row mismatch: length(y) = %d vs nrow(x) = %d", n_full, nrow(x_raw)), call. = FALSE)
    }
    x_names <- colnames(x_raw)
    if (is.null(x_names)) {
      x_names <- paste0("x", seq_len(ncol(x_raw)))
    }
    w_raw <- .qreg_resolve_aux_vector(weights, data, n_full, "weights")
    cl_raw <- .qreg_resolve_aux_vector(cluster, data, n_full, "cluster")
    grp_raw <- .qreg_resolve_aux_vector(group, data, n_full, "group")
    cli_add_intercept <- isTRUE(add_intercept)
  }

  # Joint complete-case filtering (handles NA in y, X, weights, cluster, group)
  keep <- is.finite(y_raw) & apply(x_raw, 1L, function(r) all(is.finite(r)))
  if (!is.null(w_raw)) {
    w_raw <- as.numeric(w_raw)
    keep <- keep & is.finite(w_raw)
  }
  if (!is.null(cl_raw)) {
    keep <- keep & !is.na(cl_raw)
  }
  if (!is.null(grp_raw)) {
    keep <- keep & !is.na(grp_raw)
  }

  y_vec <- y_raw[keep]
  x_mat <- x_raw[keep, , drop = FALSE]
  w_vec <- if (!is.null(w_raw)) w_raw[keep] else NULL
  cl_vec <- if (!is.null(cl_raw)) cl_raw[keep] else NULL
  grp_vec <- if (!is.null(grp_raw)) grp_raw[keep] else NULL

  if (!is.null(w_vec) && any(w_vec <= 0)) {
    stop("weights must be strictly positive", call. = FALSE)
  }
  p <- ncol(x_mat)
  if (length(y_vec) <= p) {
    stop(sprintf("Insufficient complete observations: n = %d <= p = %d", length(y_vec), p), call. = FALSE)
  }

  # Build sanitized CSV column table to prevent name collisions / comma issues
  y_col <- "__qreg_y__"
  x_cols <- paste0("__qreg_x", seq_len(p) - 1L, "__")
  df_out <- as.data.frame(x_mat, stringsAsFactors = FALSE)
  names(df_out) <- x_cols
  df_out <- cbind(stats::setNames(list(y_vec), y_col), df_out)

  w_col <- NULL
  cl_col <- NULL
  grp_col <- NULL
  if (!is.null(w_vec)) {
    w_col <- "__qreg_w__"
    df_out[[w_col]] <- w_vec
  }
  if (!is.null(cl_vec)) {
    cl_col <- "__qreg_cl__"
    df_out[[cl_col]] <- if (is.factor(cl_vec)) as.character(cl_vec) else cl_vec
  }
  if (!is.null(grp_vec)) {
    grp_col <- "__qreg_grp__"
    df_out[[grp_col]] <- if (is.factor(grp_vec)) as.character(grp_vec) else grp_vec
  }

  bin_path <- qreg_find_binary(binary)
  tmp_dir <- tempfile("qreg_r_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  csv_path <- file.path(tmp_dir, "input.csv")
  json_path <- file.path(tmp_dir, "output.json")

  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df_out, file = csv_path)
  } else {
    utils::write.csv(df_out, file = csv_path, row.names = FALSE)
  }

  payload <- .qreg_run_cli(
    bin_path = bin_path,
    csv_path = csv_path,
    json_path = json_path,
    y_col = y_col,
    x_cols = x_cols,
    weight_col = w_col,
    cluster_col = cl_col,
    group_col = grp_col,
    add_intercept = cli_add_intercept,
    tau_vec = tau_vec,
    tol = tol,
    threads = threads,
    preprocess = preprocess,
    bootstrap_reps = bootstrap_reps,
    seed = seed,
    include_vcov = include_vcov
  )

  x_name_map <- stats::setNames(x_names, x_cols)
  .qreg_parse_estimate_result(
    payload = payload,
    is_process = is_process,
    se = se,
    alpha = alpha,
    y_name_override = y_name,
    x_name_map = x_name_map,
    call_expr = call_expr
  )
}

#' Stream an existing CSV file directly into Rust `qreg` with zero R copy.
qreg_from_csv <- function(
  csv_path,
  y_col = NULL,
  x_cols = NULL,
  weight_col = NULL,
  cluster_col = NULL,
  group_col = NULL,
  add_intercept = FALSE,
  tau = NULL,
  se = NULL,
  alpha = 0.05,
  tol = 1e-10,
  threads = NULL,
  preprocess = TRUE,
  bootstrap_reps = 0L,
  seed = 2026L,
  include_vcov = TRUE,
  binary = NULL
) {
  call_expr <- match.call()
  src <- normalizePath(path.expand(csv_path), mustWork = TRUE)
  tau_vec <- if (is.null(tau)) NULL else as.numeric(tau)
  is_process <- is.null(tau_vec) || length(tau_vec) > 1L

  bin_path <- qreg_find_binary(binary)
  tmp_dir <- tempfile("qreg_r_csv_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)
  json_path <- file.path(tmp_dir, "output.json")

  payload <- .qreg_run_cli(
    bin_path = bin_path,
    csv_path = src,
    json_path = json_path,
    y_col = y_col,
    x_cols = x_cols,
    weight_col = weight_col,
    cluster_col = cluster_col,
    group_col = group_col,
    add_intercept = add_intercept,
    tau_vec = tau_vec,
    tol = tol,
    threads = threads,
    preprocess = preprocess,
    bootstrap_reps = bootstrap_reps,
    seed = seed,
    include_vcov = include_vcov
  )

  .qreg_parse_estimate_result(
    payload = payload,
    is_process = is_process,
    se = se,
    alpha = alpha,
    call_expr = call_expr
  )
}

# ---------------------------------------------------------------------------
# S3 Methods
# ---------------------------------------------------------------------------

coef.qreg_rs <- function(object, ...) {
  object$coefficients
}

vcov.qreg_rs <- function(object, ...) {
  object$vcov
}

print.qreg_rs <- function(x, tau = NULL, digits = 5L, ...) {
  idx <- if (is.null(tau)) {
    if (length(x$taus) > 1L) which.min(abs(x$taus - 0.5)) else 1L
  } else {
    which.min(abs(x$taus - as.numeric(tau)[[1L]]))
  }
  tau_val <- x$taus[[idx]]
  sub <- x$tidy[abs(x$tidy$tau - tau_val) < 1e-12, , drop = FALSE]
  fs <- x$fit_stats[idx, , drop = FALSE]

  cat(sprintf("qreg-rs Quantile Regression (tau = %g)\n", tau_val))
  cl_str <- if (!is.null(x$n_clusters)) sprintf(" | Clusters = %d", x$n_clusters) else ""
  cat(sprintf(
    "  Dep. var: %s | N = %d | p = %d%s | SE: %s (df = %g)\n",
    x$y_name, x$n_obs, x$n_params, cl_str, x$se_type, x$dof
  ))
  cat(sprintf(
    "  Check loss = %.6f | Pseudo-R1 = %.6f | Powell bw = %.6f | IP iters = %d | Elapsed = %.2f ms\n",
    fs$check_loss, fs$pseudo_r1, fs$powell_bandwidth, fs$iterations, x$elapsed_ms
  ))
  tab <- data.frame(
    Estimate = sub$estimate,
    `Std. Error` = sub$std.error,
    `t value` = sub$statistic,
    `Pr(>|t|)` = sub$p.value,
    check.names = FALSE,
    row.names = sub$term
  )
  print(tab, digits = digits)
  if (length(x$taus) > 1L) {
    cat(sprintf(
      "Quantile process fitted over K = %d quantiles [%g, ..., %g]; crossings = %d.\n",
      length(x$taus), x$taus[[1L]], x$taus[[length(x$taus)]],
      as.integer(x$crossing_diagnostics$total_crossing_pairs)
    ))
  }
  invisible(x)
}

summary.qreg_rs <- function(object, tau = NULL, ...) {
  print.qreg_rs(object, tau = tau, ...)
  if (!is.null(object$wald_slope_equality_90_10)) {
    w <- object$wald_slope_equality_90_10
    cat(sprintf(
      "Wald slope equality (0.90 vs 0.10): chi2(%d) = %.2f (p = %.3e)\n",
      as.integer(w$num_restrictions), as.numeric(w$chi2_stat), as.numeric(w$chi2_pvalue)
    ))
  }
  if (!is.null(object$counterfactual)) {
    cat("\nCFM (2013) Counterfactual Decomposition:\n")
    print(object$counterfactual$table, digits = 5L, row.names = FALSE)
  }
  invisible(object)
}

# ---------------------------------------------------------------------------
# Self-contained runnable example when invoked via `Rscript wrappers/r/qreg.R`
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  set.seed(2026L)
  n <- 2000L
  education <- rnorm(n, mean = 13.5, sd = 2.5)
  experience <- runif(n, min = 0, max = 35)
  union <- rbinom(n, size = 1L, prob = 0.35)
  cluster <- sample.int(40L, size = n, replace = TRUE)
  u <- rnorm(n)
  log_wage <- 1.2 + (0.08 + 0.01 * u) * education + 0.025 * experience +
    (0.18 - 0.06 * u) * union + 0.25 * u
  df <- data.frame(
    log_wage = log_wage,
    education = education,
    experience = experience,
    union = union,
    cluster = cluster
  )

  fit <- qreg(
    log_wage ~ education + experience + union,
    data = df,
    tau = c(0.10, 0.25, 0.50, 0.75, 0.90),
    cluster = "cluster",
    group = "union"
  )
  summary(fit, tau = 0.50)
}
