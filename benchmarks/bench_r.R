#!/usr/bin/env Rscript
# Independent R 4.6.2 benchmark and parity oracle for qreg-rs.
#
# Implements:
#   1. Exact Frisch-Newton primal-dual interior-point quantile regression with
#      Mehrotra predictor-corrector (Portnoy & Koenker 1997, Section 3) matching
#      docs/MATH_SPEC.md (column equilibration, overflow-safe barrier scaling,
#      Cholesky with adaptive modified-Cholesky / QR fallback, tol = 1e-10).
#   2. Independent stats::lm.wfit IRLS cross-check (Huber/epsilon clamp = 1e-6,
#      matching R MASS/statsmodels IRLS behavior) at tau = 0.50 on parity.csv.
#   3. Full 19-quantile process tau in {0.05, ..., 0.95}, Powell (1991) HC and
#      cluster-robust kernel sandwich SEs (Gaussian, Epanechnikov, Uniform),
#      Siddiqui / Koenker-Bassett i.i.d. sparsity SEs, interquantile 90-10
#      difference + joint Wald slope-equality test, and Chernozhukov-Fernandez-Val-
#      Melly (2013) counterfactual distribution decomposition.
#
# Installed packages used ONLY: base, stats, utils, and data.table (if available,
# with utils::read.csv fallback). Zero install.packages(), zero jsonlite.
#
# Writes valid JSON to benchmarks/r_results.json.

options(scipen = 999)

TAUS <- (1:19) * 0.05
IQR_TO_SD <- 2.0 * stats::qnorm(0.75)  # 1.3489795003921634
META_COLS <- c("cluster", "cluster_id", "group", "group_id", "weight", "weights")

# ---------------------------------------------------------------------------
# Base R JSON serializer (zero external dependencies)
# ---------------------------------------------------------------------------

json_array <- function(x) {
  structure(x, class = c("json_array", class(x)))
}

is_json_array <- function(x) {
  inherits(x, "json_array")
}

json_escape_string <- function(s) {
  s <- as.character(s)
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

format_json_num_scalar <- function(x) {
  if (length(x) == 0L || !is.finite(x)) return("null")
  val <- as.numeric(x)
  if (val == 0.0) return("0")
  sprintf("%.17g", val)
}

format_json_int_scalar <- function(x) {
  if (length(x) == 0L || !is.finite(x)) return("null")
  val <- as.numeric(x)
  if (val == 0.0) return("0")
  sprintf("%.0f", val)
}

format_json_num_vec <- function(x) {
  n <- length(x)
  if (n == 0L) return("[]")
  vals <- as.numeric(x)
  out <- character(n)
  bad <- !is.finite(vals)
  zero <- !bad & (vals == 0.0)
  ok <- !bad & !zero
  out[bad] <- "null"
  out[zero] <- "0"
  if (any(ok)) out[ok] <- sprintf("%.17g", vals[ok])
  paste0("[", paste0(out, collapse = ","), "]")
}

format_json_int_vec <- function(x) {
  n <- length(x)
  if (n == 0L) return("[]")
  vals <- as.numeric(x)
  out <- character(n)
  bad <- !is.finite(vals)
  zero <- !bad & (vals == 0.0)
  ok <- !bad & !zero
  out[bad] <- "null"
  out[zero] <- "0"
  if (any(ok)) out[ok] <- sprintf("%.0f", vals[ok])
  paste0("[", paste0(out, collapse = ","), "]")
}

format_json_str_vec <- function(x) {
  n <- length(x)
  if (n == 0L) return("[]")
  out <- character(n)
  na_idx <- is.na(x)
  out[na_idx] <- "null"
  if (any(!na_idx)) {
    out[!na_idx] <- vapply(
      x[!na_idx], json_escape_string, character(1), USE.NAMES = FALSE
    )
  }
  paste0("[", paste0(out, collapse = ","), "]")
}

format_json_bool_vec <- function(x) {
  n <- length(x)
  if (n == 0L) return("[]")
  out <- character(n)
  na_idx <- is.na(x)
  out[na_idx] <- "null"
  out[!na_idx & x] <- "true"
  out[!na_idx & !x] <- "false"
  paste0("[", paste0(out, collapse = ","), "]")
}

to_json <- function(x, indent = 0L) {
  if (is.null(x)) return("null")
  if (is_json_array(x)) {
    raw_x <- unclass(x)
    if (is.list(raw_x)) {
      if (length(raw_x) == 0L) return("[]")
      pad <- strrep(" ", indent + 2L)
      pad_end <- strrep(" ", indent)
      items <- vapply(
        raw_x, function(el) to_json(el, indent + 2L), character(1),
        USE.NAMES = FALSE
      )
      return(paste0("[\n", paste0(pad, items, collapse = ",\n"), "\n", pad_end, "]"))
    }
    if (is.integer(raw_x)) return(format_json_int_vec(raw_x))
    if (is.numeric(raw_x)) return(format_json_num_vec(raw_x))
    if (is.character(raw_x)) return(format_json_str_vec(raw_x))
    if (is.logical(raw_x)) return(format_json_bool_vec(raw_x))
    stop(sprintf("Unsupported json_array element type: %s", paste(class(raw_x), collapse = ",")))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (is.null(nms)) {
      if (length(x) == 0L) return("[]")
      pad <- strrep(" ", indent + 2L)
      pad_end <- strrep(" ", indent)
      items <- vapply(
        x, function(el) to_json(el, indent + 2L), character(1),
        USE.NAMES = FALSE
      )
      return(paste0("[\n", paste0(pad, items, collapse = ",\n"), "\n", pad_end, "]"))
    }
    if (length(x) == 0L) return("{}")
    pad <- strrep(" ", indent + 2L)
    pad_end <- strrep(" ", indent)
    pairs <- character(length(x))
    for (i in seq_along(x)) {
      pairs[i] <- paste0(
        pad, json_escape_string(nms[i]), ": ", to_json(x[[i]], indent + 2L)
      )
    }
    return(paste0("{\n", paste0(pairs, collapse = ",\n"), "\n", pad_end, "}"))
  }
  if (is.logical(x) && length(x) == 1L) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x) && length(x) == 1L) {
    return(format_json_int_scalar(x))
  }
  if (is.numeric(x) && length(x) == 1L) {
    return(format_json_num_scalar(x))
  }
  if (is.character(x) && length(x) == 1L) {
    if (is.na(x)) return("null")
    return(json_escape_string(x))
  }
  if (is.integer(x)) return(format_json_int_vec(x))
  if (is.numeric(x)) return(format_json_num_vec(x))
  if (is.character(x)) return(format_json_str_vec(x))
  if (is.logical(x)) return(format_json_bool_vec(x))
  stop(sprintf("Unsupported type in to_json: %s", paste(class(x), collapse = ",")))
}

# ---------------------------------------------------------------------------
# Data loading (matches qreg-cli & benchmarks/bench_python.py conventions)
# ---------------------------------------------------------------------------

load_dataset <- function(csv_path) {
  if (!file.exists(csv_path)) {
    stop(sprintf("Input CSV not found: %s", csv_path))
  }
  used_dt <- requireNamespace("data.table", quietly = TRUE)
  if (used_dt) {
    df <- data.table::fread(csv_path, data.table = FALSE, showProgress = FALSE)
  } else {
    df <- utils::read.csv(csv_path, check.names = FALSE, stringsAsFactors = FALSE)
  }

  headers <- colnames(df)
  h_lower <- tolower(headers)

  y_col <- NULL
  for (pref in c("log_wage", "y", "target", "outcome")) {
    hits <- which(h_lower == pref)
    if (length(hits) > 0L) {
      y_col <- headers[hits[1L]]
      break
    }
  }
  if (is.null(y_col)) {
    non_meta <- which(!(h_lower %in% c(META_COLS, "id")))
    y_col <- if (length(non_meta) > 0L) headers[non_meta[1L]] else headers[1L]
  }

  cluster_hits <- which(headers != y_col & h_lower %in% c("cluster", "cluster_id"))
  cluster_col <- if (length(cluster_hits) > 0L) headers[cluster_hits[1L]] else NULL

  group_hits <- which(headers != y_col & h_lower %in% c("group", "group_id"))
  group_col <- if (length(group_hits) > 0L) headers[group_hits[1L]] else NULL

  weight_hits <- which(headers != y_col & h_lower %in% c("weight", "weights"))
  weight_col <- if (length(weight_hits) > 0L) headers[weight_hits[1L]] else NULL

  skip <- y_col
  if (!is.null(cluster_col)) skip <- c(skip, cluster_col)
  if (!is.null(group_col)) skip <- c(skip, group_col)
  if (!is.null(weight_col)) skip <- c(skip, weight_col)

  x_cols <- headers[!(headers %in% skip)]
  y <- as.numeric(df[[y_col]])
  X <- as.matrix(df[, x_cols, drop = FALSE])
  storage.mode(X) <- "double"
  dimnames(X) <- NULL

  if (any(!is.finite(y)) || any(!is.finite(X))) {
    stop(sprintf("Non-finite values detected in %s", csv_path))
  }

  clusters <- if (!is.null(cluster_col)) as.integer(df[[cluster_col]]) else NULL
  group <- if (!is.null(group_col)) as.integer(df[[group_col]]) else NULL

  list(
    y = y,
    X = X,
    clusters = clusters,
    group = group,
    y_name = y_col,
    x_names = x_cols,
    reader = if (used_dt) "data.table::fread" else "utils::read.csv"
  )
}

split_for_cfm <- function(y, X, group, x_names) {
  idx0 <- which(group == 0L)
  idx1 <- which(group == 1L)
  if (length(idx0) <= 2L || length(idx1) <= 2L) return(NULL)

  kept <- integer(0)
  kept_intercept <- FALSE
  for (j in seq_len(ncol(X))) {
    col0 <- X[idx0, j]
    col1 <- X[idx1, j]
    const0 <- all(abs(col0 - col0[1L]) <= 1e-12)
    const1 <- all(abs(col1 - col1[1L]) <= 1e-12)
    if (const0 && const1) {
      if (!kept_intercept && abs(col0[1L]) > 1e-12 && abs(col0[1L] - col1[1L]) <= 1e-12) {
        kept <- c(kept, j)
        kept_intercept <- TRUE
      }
    } else if (!const0 && !const1) {
      kept <- c(kept, j)
    }
  }

  if (length(kept) == 0L || length(idx0) <= length(kept) || length(idx1) <= length(kept)) {
    return(NULL)
  }

  list(
    y0 = y[idx0],
    X0 = X[idx0, kept, drop = FALSE],
    y1 = y[idx1],
    X1 = X[idx1, kept, drop = FALSE],
    kept_names = x_names[kept]
  )
}

# ---------------------------------------------------------------------------
# Mathematical helpers matching docs/MATH_SPEC.md & bench_python.py
# ---------------------------------------------------------------------------

type1_quantile <- function(values, tau) {
  n <- length(values)
  rank_idx <- as.integer(ceiling(tau * (1.0 - 1e-14) * n))
  rank_idx <- max(1L, min(n, rank_idx))
  as.numeric(sort.int(values, partial = rank_idx)[rank_idx])
}

check_loss_sum <- function(resid, tau) {
  sum(resid * (tau - (resid < 0.0)))
}

hall_sheather_h <- function(n, tau, alpha = 0.05) {
  z_tau <- stats::qnorm(tau)
  phi_tau <- stats::dnorm(z_tau)
  z_alpha <- stats::qnorm(1.0 - 0.5 * alpha)
  h <- (n^(-1.0 / 3.0)) *
    (z_alpha^(2.0 / 3.0)) *
    (((1.5 * phi_tau * phi_tau) / (2.0 * z_tau * z_tau + 1.0))^(1.0 / 3.0))
  max_h <- 0.99 * min(tau, 1.0 - tau)
  while (h >= max_h || (tau - h) <= 0.0 || (tau + h) >= 1.0) {
    h <- h * 0.5
  }
  h
}

eval_kernel <- function(z, kernel) {
  if (kernel == "gaussian") {
    return(stats::dnorm(z))
  }
  if (kernel == "epanechnikov") {
    w <- numeric(length(z))
    m <- abs(z) <= 1.0
    if (any(m)) w[m] <- 0.75 * (1.0 - z[m] * z[m])
    return(w)
  }
  if (kernel == "uniform") {
    return(0.5 * as.numeric(abs(z) <= 1.0))
  }
  if (kernel == "triangular") {
    return(pmax(0.0, 1.0 - abs(z)))
  }
  stop(sprintf("Unsupported kernel: %s", kernel))
}

powell_bandwidth_hs <- function(resid, tau, alpha = 0.05) {
  n <- length(resid)
  sd_u <- stats::sd(resid)
  r25 <- max(1L, min(n, as.integer(ceiling(0.25 * (1.0 - 1e-14) * n))))
  r75 <- max(1L, min(n, as.integer(ceiling(0.75 * (1.0 - 1e-14) * n))))
  qs <- sort.int(resid, partial = c(r25, r75))
  iqr_sd <- (qs[r75] - qs[r25]) / IQR_TO_SD
  s_hat <- if (is.finite(iqr_sd) && iqr_sd > 0.0) min(sd_u, iqr_sd) else sd_u
  h <- hall_sheather_h(n, tau, alpha)
  s_hat * (stats::qnorm(tau + h) - stats::qnorm(tau - h))
}

powell_bread_inv <- function(X, resid, tau, kernel = "gaussian", alpha = 0.05) {
  c_n <- powell_bandwidth_hs(resid, tau, alpha)
  kw <- eval_kernel(resid / c_n, kernel) / c_n
  sq_kw <- sqrt(pmax(kw, 0.0))
  a_n <- crossprod(X * sq_kw)
  a_inv <- solve(a_n)
  list(a_inv = a_inv, c_n = c_n)
}

cluster_scores <- function(X, resid, tau, clusters, zero_tol = 0.0, dual_a = NULL) {
  if (!is.null(dual_a)) {
    psi <- pmin(pmax(dual_a, tau - 1.0), tau)
  } else if (zero_tol > 0.0) {
    psi <- numeric(length(resid))
    psi[resid < -zero_tol] <- tau - 1.0
    psi[resid > zero_tol] <- tau
  } else {
    psi <- tau - as.numeric(resid < 0.0)
  }
  scores <- rowsum(X * psi, group = clusters, reorder = FALSE, na.rm = FALSE)
  scores_mat <- unname(as.matrix(scores))
  list(scores = scores_mat, g_count = nrow(scores_mat))
}

powell_se <- function(
  X, resid, tau, kernel = "gaussian", small_sample_dof = TRUE,
  clusters = NULL, alpha = 0.05, zero_tol = 0.0, xtx = NULL, dual_a = NULL
) {
  n <- nrow(X)
  p <- ncol(X)
  bread <- powell_bread_inv(X, resid, tau, kernel = kernel, alpha = alpha)
  a_inv <- bread$a_inv
  c_n <- bread$c_n
  if (!is.null(clusters)) {
    cs <- cluster_scores(X, resid, tau, clusters, zero_tol = zero_tol, dual_a = dual_a)
    meat <- crossprod(cs$scores)
    g_count <- cs$g_count
    c_dof <- if (small_sample_dof) (g_count / (g_count - 1.0)) * ((n - 1.0) / (n - p)) else 1.0
    cov <- c_dof * (a_inv %*% meat %*% a_inv)
  } else {
    j_mat <- if (!is.null(xtx)) xtx else crossprod(X)
    c_dof <- if (small_sample_dof) (n / (n - p)) else 1.0
    cov <- c_dof * tau * (1.0 - tau) * (a_inv %*% j_mat %*% a_inv)
  }
  cov <- 0.5 * (cov + t(cov))
  se <- sqrt(pmax(diag(cov), 0.0))
  list(cov = cov, se = unname(as.numeric(se)), c_n = c_n)
}

iid_se <- function(X, resid, tau, small_sample_dof = TRUE, alpha = 0.05, xtx_inv = NULL) {
  n <- nrow(X)
  p <- ncol(X)
  h <- hall_sheather_h(n, tau, alpha)
  nz <- resid[abs(resid) > 1e-10]
  src <- if (length(nz) > p) nz else resid
  s_hat <- (type1_quantile(src, tau + h) - type1_quantile(src, tau - h)) / (2.0 * h)
  c_dof <- if (small_sample_dof) (n / (n - p)) else 1.0
  inv_m <- if (!is.null(xtx_inv)) xtx_inv else solve(crossprod(X))
  cov <- c_dof * (s_hat * s_hat) * tau * (1.0 - tau) * inv_m
  se <- sqrt(pmax(diag(cov), 0.0))
  list(se = unname(as.numeric(se)), h = h)
}

interquantile_and_wald <- function(
  X, b_low, r_low, t_low, b_high, r_high, t_high, clusters, xtx = NULL,
  dual_low = NULL, dual_high = NULL
) {
  n <- nrow(X)
  p <- ncol(X)
  a1_inv <- powell_bread_inv(X, r_low, t_low, kernel = "gaussian")$a_inv
  a2_inv <- powell_bread_inv(X, r_high, t_high, kernel = "gaussian")$a_inv

  if (!is.null(clusters)) {
    cs1 <- cluster_scores(X, r_low, t_low, clusters, dual_a = dual_low)
    cs2 <- cluster_scores(X, r_high, t_high, clusters, dual_a = dual_high)
    s1 <- cs1$scores
    s2 <- cs2$scores
    g_count <- cs1$g_count
    c_dof <- (g_count / (g_count - 1.0)) * ((n - 1.0) / (n - p))
    d_g <- s2 %*% t(a2_inv) - s1 %*% t(a1_inv)
    cov <- c_dof * crossprod(d_g)
    dof <- as.numeric(g_count - 1L)
  } else {
    j_mat <- if (!is.null(xtx)) xtx else crossprod(X)
    c_dof <- n / (n - p)
    v1 <- a1_inv %*% j_mat %*% a1_inv
    v2 <- a2_inv %*% j_mat %*% a2_inv
    c12 <- a1_inv %*% j_mat %*% a2_inv
    s11 <- c_dof * t_low * (1.0 - t_low)
    s22 <- c_dof * t_high * (1.0 - t_high)
    s12 <- c_dof * (t_low - t_low * t_high)
    cov <- s22 * v2 + s11 * v1 - s12 * (c12 + t(c12))
    dof <- as.numeric(n - p)
  }

  cov <- 0.5 * (cov + t(cov))
  diff <- b_high - b_low
  se <- sqrt(pmax(diag(cov), 0.0))
  t_stats <- ifelse(se > 0.0, diff / se, 0.0)
  p_vals <- 2.0 * stats::pt(abs(t_stats), df = dof, lower.tail = FALSE)

  start_col <- if (p > 1L) 2L else 1L
  idx <- start_col:p
  q_rest <- length(idx)
  contrast <- diff[idx]
  v_r <- cov[idx, idx, drop = FALSE]
  chi2_stat <- max(0.0, as.numeric(crossprod(contrast, solve(v_r, contrast))))
  chi2_pv <- stats::pchisq(chi2_stat, df = q_rest, lower.tail = FALSE)
  f_stat <- chi2_stat / as.numeric(q_rest)
  f_pv <- stats::pf(f_stat, df1 = q_rest, df2 = dof, lower.tail = FALSE)

  list(
    interquantile = list(
      tau_low = as.numeric(t_low),
      tau_high = as.numeric(t_high),
      diff = json_array(unname(as.numeric(diff))),
      std_errors = json_array(unname(as.numeric(se))),
      t_stats = json_array(unname(as.numeric(t_stats))),
      p_values = json_array(unname(as.numeric(p_vals)))
    ),
    wald = list(
      num_restrictions = as.integer(q_rest),
      chi2_stat = as.numeric(chi2_stat),
      chi2_pvalue = as.numeric(chi2_pv),
      f_stat = as.numeric(f_stat),
      denom_dof = as.numeric(dof),
      f_pvalue = as.numeric(f_pv)
    )
  )
}

counterfactual_quantiles <- function(beta_mat, X_k, eval_taus) {
  vals <- as.numeric(tcrossprod(X_k, beta_mat))
  total <- length(vals)
  idx <- as.integer(ceiling(eval_taus * (1.0 - 1e-14) * total - 1e-12))
  idx <- pmax(1L, pmin(total, idx))
  u_idx <- sort.int(unique(idx))
  sorted_vals <- sort.int(vals, partial = u_idx)
  as.numeric(sorted_vals[idx])
}

# ---------------------------------------------------------------------------
# Solvers: Portnoy-Koenker (1997) Frisch-Newton + Mehrotra PC & IRLS check
# ---------------------------------------------------------------------------

fit_frisch_newton <- function(y, X, tau, tol = 1e-10, max_iter = 200L) {
  n <- nrow(X)
  p <- ncol(X)
  if (n <= p || p == 0L) {
    stop(sprintf("Insufficient observations: n=%d, p=%d", n, p))
  }
  if (!is.finite(tau) || tau <= 0.0 || tau >= 1.0) {
    stop(sprintf("Invalid quantile tau=%g", tau))
  }

  # Column equilibration (docs/MATH_SPEC.md Section 3.2)
  col_rms <- sqrt(colMeans(X * X))
  scale_c <- ifelse(col_rms > 1e-12, col_rms, 1.0)
  inv_c <- 1.0 / scale_c
  X_eq <- X * rep(inv_c, each = n)

  b <- (1.0 - tau) * colSums(X_eq)
  y_norm <- sqrt(sum(y * y))
  b_norm <- sqrt(sum(b * b))

  # Initialization (docs/MATH_SPEC.md Section 3.5)
  d <- rep.int(1.0 - tau, n)
  s <- rep.int(tau, n)
  fit0 <- stats::lm.fit(X_eq, y)
  beta <- unname(as.numeric(fit0$coefficients))
  if (any(!is.finite(beta))) {
    beta <- unname(as.numeric(qr.coef(qr(X_eq, LAPACK = TRUE), y)))
    beta[!is.finite(beta)] <- 0.0
  }
  r0 <- y - as.numeric(X_eq %*% beta)
  delta0 <- max(1e-2, 0.1 * sqrt(mean(r0 * r0)))
  w <- pmax(r0, 0.0) + delta0
  z <- pmax(-r0, 0.0) + delta0

  beta_damp <- 0.99995
  floor_eps <- 1e-300
  converged <- FALSE
  iters <- 0L
  rel_gap <- Inf

  for (iter in seq_len(max_iter)) {
    iters <- iter
    r_b <- b - as.numeric(crossprod(X_eq, d))
    r_u <- 1.0 - d - s
    r_c <- y - as.numeric(X_eq %*% beta) - w + z

    obj_p <- tau * sum(w) + (1.0 - tau) * sum(z)
    obj_d <- sum(y * (d - (1.0 - tau)))
    gap <- sum(d * z + s * w)
    mu <- gap / (2.0 * n)

    rel_gap <- gap / (1.0 + abs(obj_p) + abs(obj_d))
    rel_p <- sqrt(sum(r_c * r_c)) / (1.0 + y_norm)
    rel_d <- sqrt(sum(r_b * r_b)) / (1.0 + b_norm)

    if (rel_gap < tol && rel_p < tol && rel_d < tol) {
      converged <- TRUE
      break
    }

    # Overflow-safe barrier diagonal Q = d*s / (z*s + w*d) and cancelled ratios q/d, q/s
    denom_q <- z * s + w * d
    inv_den <- ifelse(denom_q > 1e-250 & is.finite(denom_q), 1.0 / denom_q, 0.0)
    q_raw <- d * s * inv_den
    q_cap <- 1e14
    cap_scale <- ifelse(q_raw > q_cap, q_cap / q_raw, 1.0)
    q <- pmin(q_raw, q_cap)
    q_over_d <- s * inv_den * cap_scale
    q_over_s <- d * inv_den * cap_scale

    # Normal matrix M = X_eq^T Q X_eq via BLAS dsyrk
    M <- crossprod(X_eq * sqrt(q))
    R_chol <- tryCatch(chol(M), error = function(e) NULL)
    if (is.null(R_chol)) {
      diag_max <- max(abs(diag(M)), 1.0)
      shift <- 1e-12 * diag_max
      for (kk in 1:9) {
        Ms <- M
        diag(Ms) <- diag(Ms) + shift
        R_chol <- tryCatch(chol(Ms), error = function(e) NULL)
        if (!is.null(R_chol)) break
        shift <- shift * 10.0
      }
    }

    solve_m <- function(rhs) {
      if (!is.null(R_chol)) {
        backsolve(R_chol, backsolve(R_chol, rhs, transpose = TRUE))
      } else {
        qr.solve(M, rhs, tol = 1e-14)
      }
    }

    # 1. Affine-scaling predictor step (overflow/cancellation-safe)
    qv_aff <- q * (r_c - z + w) + q_over_s * (w * r_u)
    rhs_aff <- as.numeric(crossprod(X_eq, qv_aff)) - r_b
    dbeta_aff <- solve_m(rhs_aff)
    x_db_aff <- as.numeric(X_eq %*% dbeta_aff)
    dd_aff <- qv_aff - q * x_db_aff
    ds_aff <- r_u - dd_aff
    common_aff <- -w * (d * z) + z * (-s * w - w * r_u)
    rc_xdb_aff <- r_c - x_db_aff
    dz_aff <- ifelse(
      q >= q_cap,
      (-d * z - z * dd_aff) / d,
      (common_aff - (z * s) * rc_xdb_aff) * inv_den
    )
    dw_aff <- ifelse(
      q >= q_cap,
      (-s * w - w * ds_aff) / s,
      (common_aff + (w * d) * rc_xdb_aff) * inv_den
    )

    neg_dd <- dd_aff < 0.0
    neg_ds <- ds_aff < 0.0
    neg_dz <- dz_aff < 0.0
    neg_dw <- dw_aff < 0.0
    alpha_p_aff <- min(
      1.0,
      if (any(neg_dd)) min(-d[neg_dd] / dd_aff[neg_dd]) else 1.0,
      if (any(neg_ds)) min(-s[neg_ds] / ds_aff[neg_ds]) else 1.0
    )
    alpha_d_aff <- min(
      1.0,
      if (any(neg_dz)) min(-z[neg_dz] / dz_aff[neg_dz]) else 1.0,
      if (any(neg_dw)) min(-w[neg_dw] / dw_aff[neg_dw]) else 1.0
    )

    mu_aff <- sum(
      (d + alpha_p_aff * dd_aff) * (z + alpha_d_aff * dz_aff) +
        (s + alpha_p_aff * ds_aff) * (w + alpha_d_aff * dw_aff)
    ) / (2.0 * n)
    sigma <- if (mu > 0.0) (mu_aff / mu)^3 else 0.0
    if (!is.finite(sigma)) sigma <- 0.1
    sigma <- max(0.0, min(1.0, sigma))

    # 2. Combined predictor-corrector step (reusing M factorization, overflow-safe)
    smu <- sigma * mu
    r_dz_cc <- smu - d * z - dd_aff * dz_aff
    r_sw_cc <- smu - s * w - ds_aff * dw_aff
    qv_cc <- q * r_c + q_over_d * r_dz_cc - q_over_s * (r_sw_cc - w * r_u)
    rhs_cc <- as.numeric(crossprod(X_eq, qv_cc)) - r_b
    dbeta <- solve_m(rhs_cc)
    if (any(!is.finite(dbeta))) {
      dbeta <- dbeta_aff
      dd <- dd_aff
      ds <- ds_aff
      dz <- dz_aff
      dw <- dw_aff
    } else {
      x_db <- as.numeric(X_eq %*% dbeta)
      dd <- qv_cc - q * x_db
      ds <- r_u - dd
      common_cc <- w * r_dz_cc + z * (r_sw_cc - w * r_u)
      rc_xdb <- r_c - x_db
      dz <- ifelse(
        q >= q_cap,
        (r_dz_cc - z * dd) / d,
        (common_cc - (z * s) * rc_xdb) * inv_den
      )
      dw <- ifelse(
        q >= q_cap,
        (r_sw_cc - w * ds) / s,
        (common_cc + (w * d) * rc_xdb) * inv_den
      )
    }

    # 3. Fraction-to-the-boundary step lengths
    neg_dd <- dd < 0.0
    neg_ds <- ds < 0.0
    neg_dz <- dz < 0.0
    neg_dw <- dw < 0.0
    alpha_p <- min(
      1.0,
      beta_damp * min(
        if (any(neg_dd)) min(-d[neg_dd] / dd[neg_dd]) else Inf,
        if (any(neg_ds)) min(-s[neg_ds] / ds[neg_ds]) else Inf
      )
    )
    alpha_d <- min(
      1.0,
      beta_damp * min(
        if (any(neg_dz)) min(-z[neg_dz] / dz[neg_dz]) else Inf,
        if (any(neg_dw)) min(-w[neg_dw] / dw[neg_dw]) else Inf
      )
    )

    d <- pmax(d + alpha_p * dd, floor_eps)
    s <- pmax(s + alpha_p * ds, floor_eps)
    beta <- beta + alpha_d * dbeta
    w <- pmax(w + alpha_d * dw, floor_eps)
    z <- pmax(z + alpha_d * dz, floor_eps)
  }

  beta_orig <- unname(as.numeric(beta * inv_c))
  dual_a <- pmin(pmax(d, 0.0), 1.0) - (1.0 - tau)
  list(
    beta = beta_orig,
    dual_a = dual_a,
    iterations = iters,
    converged = converged,
    rel_gap = rel_gap
  )
}

fit_irls_qreg <- function(y, X, tau, tol = 1e-10, max_iter = 500L, eps = 1e-6) {
  t0 <- proc.time()[["elapsed"]]
  fit0 <- stats::lm.fit(X, y)
  beta <- unname(as.numeric(fit0$coefficients))
  beta[!is.finite(beta)] <- 0.0
  converged <- FALSE
  iters <- 0L
  for (it in seq_len(max_iter)) {
    iters <- it
    resid <- y - as.numeric(X %*% beta)
    w <- ifelse(resid >= 0.0, tau, 1.0 - tau) / pmax(abs(resid), eps)
    fit <- stats::lm.wfit(X, y, w)
    beta_new <- unname(as.numeric(fit$coefficients))
    beta_new[!is.finite(beta_new)] <- 0.0
    step_norm <- sqrt(sum((beta_new - beta)^2))
    denom <- max(1.0, sqrt(sum(beta^2)))
    beta <- beta_new
    if (step_norm / denom < tol) {
      converged <- TRUE
      break
    }
  }
  resid <- y - as.numeric(X %*% beta)
  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
  list(
    beta = beta,
    resid = resid,
    check_loss = check_loss_sum(resid, tau),
    iterations = iters,
    converged = converged,
    elapsed_ms = elapsed_ms
  )
}

# ---------------------------------------------------------------------------
# Pipeline runner (matches python_results.json metric keys identically)
# ---------------------------------------------------------------------------

build_inference_entries <- function(
  y, X, clusters, group, x_names, taus, betas, resids,
  include_full_se_variants, group_fits = NULL, duals = NULL
) {
  k_len <- length(taus)
  xtx <- crossprod(X)
  xtx_inv <- solve(xtx)

  quantiles_out <- vector("list", k_len)
  for (k in seq_len(k_len)) {
    t_f <- as.numeric(taus[k])
    beta <- unname(as.numeric(betas[k, ]))
    resid <- resids[[k]]
    dual_a <- if (!is.null(duals)) duals[[k]] else NULL
    cl_loss <- check_loss_sum(resid, t_f)
    q0 <- type1_quantile(y, t_f)
    null_loss <- check_loss_sum(y - q0, t_f)
    pseudo_r1 <- if (null_loss > 0.0) (1.0 - cl_loss / null_loss) else 0.0

    pg_d <- powell_se(
      X, resid, t_f, kernel = "gaussian", small_sample_dof = TRUE,
      clusters = NULL, xtx = xtx
    )
    pcl_d <- if (!is.null(clusters)) {
      powell_se(
        X, resid, t_f, kernel = "gaussian", small_sample_dof = TRUE,
        clusters = clusters, dual_a = dual_a
      )$se
    } else {
      NULL
    }
    iid_d <- iid_se(X, resid, t_f, small_sample_dof = TRUE, xtx_inv = xtx_inv)$se

    entry <- list(
      tau = t_f,
      coefficients = json_array(beta),
      check_loss = as.numeric(cl_loss),
      null_check_loss = as.numeric(null_loss),
      pseudo_r1 = as.numeric(pseudo_r1),
      powell_gaussian_hs_bandwidth = as.numeric(pg_d$c_n),
      powell_gaussian_hs_se_dof = json_array(pg_d$se),
      powell_cluster_gaussian_hs_se_dof = if (!is.null(pcl_d)) json_array(pcl_d) else NULL,
      iid_se_dof = json_array(iid_d)
    )

    if (include_full_se_variants) {
      pg_a <- powell_se(
        X, resid, t_f, kernel = "gaussian", small_sample_dof = FALSE,
        clusters = NULL, xtx = xtx
      )$se
      pe_d <- powell_se(
        X, resid, t_f, kernel = "epanechnikov", small_sample_dof = TRUE,
        clusters = NULL, xtx = xtx
      )$se
      pu_d <- powell_se(
        X, resid, t_f, kernel = "uniform", small_sample_dof = TRUE,
        clusters = NULL, xtx = xtx
      )$se
      iid_a <- iid_se(X, resid, t_f, small_sample_dof = FALSE, xtx_inv = xtx_inv)$se
      pcl_a <- if (!is.null(clusters)) {
        powell_se(
          X, resid, t_f, kernel = "gaussian", small_sample_dof = FALSE,
          clusters = clusters, dual_a = dual_a
        )$se
      } else {
        NULL
      }
      entry$powell_gaussian_hs_se_asymp <- json_array(pg_a)
      entry$powell_epan_hs_se_dof <- json_array(pe_d)
      entry$powell_uniform_hs_se_dof <- json_array(pu_d)
      entry$iid_se_asymp <- json_array(iid_a)
      entry$powell_cluster_gaussian_hs_se_asymp <- if (!is.null(pcl_a)) json_array(pcl_a) else NULL
    }

    quantiles_out[[k]] <- entry
  }

  i10 <- which.min(abs(taus - 0.10))
  i90 <- which.min(abs(taus - 0.90))
  iq_wald <- interquantile_and_wald(
    X, betas[i10, ], resids[[i10]], taus[i10],
    betas[i90, ], resids[[i90]], taus[i90],
    clusters, xtx = xtx,
    dual_low = if (!is.null(duals)) duals[[i10]] else NULL,
    dual_high = if (!is.null(duals)) duals[[i90]] else NULL
  )

  cfm_res <- NULL
  if (!is.null(group) && !is.null(group_fits)) {
    split <- split_for_cfm(y, X, group, x_names)
    if (!is.null(split)) {
      b0 <- group_fits$b0
      b1 <- group_fits$b1
      q00 <- counterfactual_quantiles(b0, split$X0, taus)
      q11 <- counterfactual_quantiles(b1, split$X1, taus)
      q01 <- counterfactual_quantiles(b0, split$X1, taus)
      emp0 <- vapply(taus, function(t_f) type1_quantile(split$y0, t_f), numeric(1))
      emp1 <- vapply(taus, function(t_f) type1_quantile(split$y1, t_f), numeric(1))
      total_eff <- q11 - q00
      struct_eff <- q11 - q01
      comp_eff <- q01 - q00
      spec_err <- (emp1 - emp0) - total_eff
      g0_losses <- vapply(seq_len(k_len), function(k) {
        check_loss_sum(split$y0 - as.numeric(split$X0 %*% b0[k, ]), taus[k])
      }, numeric(1))
      g1_losses <- vapply(seq_len(k_len), function(k) {
        check_loss_sum(split$y1 - as.numeric(split$X1 %*% b1[k, ]), taus[k])
      }, numeric(1))
      cfm_res <- list(
        n_group0 = as.integer(length(split$y0)),
        n_group1 = as.integer(length(split$y1)),
        covariates = json_array(split$kept_names),
        eval_taus = json_array(as.numeric(taus)),
        total_effect = json_array(total_eff),
        structure_effect = json_array(struct_eff),
        composition_effect = json_array(comp_eff),
        specification_error = json_array(spec_err),
        group0_check_losses = json_array(g0_losses),
        group1_check_losses = json_array(g1_losses)
      )
    }
  }

  list(
    quantiles = json_array(quantiles_out),
    interquantile_90_10 = iq_wald$interquantile,
    wald_slope_equality_90_10 = iq_wald$wald,
    counterfactual_cfm2013 = cfm_res
  )
}

run_fn_once <- function(
  y, X, clusters, group, x_names, y_name, dataset_name, input_path,
  taus, tol, max_iter, include_full_se_variants, run_cfm
) {
  k_len <- length(taus)
  p <- ncol(X)
  n <- length(y)

  t_proc0 <- proc.time()[["elapsed"]]
  betas <- matrix(0.0, nrow = k_len, ncol = p)
  resids <- vector("list", k_len)
  duals <- vector("list", k_len)
  max_iters_used <- 0L
  all_conv <- TRUE
  for (k in seq_len(k_len)) {
    fit <- fit_frisch_newton(y, X, taus[k], tol = tol, max_iter = max_iter)
    betas[k, ] <- fit$beta
    resids[[k]] <- y - as.numeric(X %*% fit$beta)
    duals[[k]] <- fit$dual_a
    if (fit$iterations > max_iters_used) max_iters_used <- fit$iterations
    if (!fit$converged) all_conv <- FALSE
  }
  process_ms <- (proc.time()[["elapsed"]] - t_proc0) * 1000.0

  t_inf0 <- proc.time()[["elapsed"]]
  inf_base <- build_inference_entries(
    y, X, clusters, group, x_names, taus, betas, resids,
    include_full_se_variants = FALSE,
    group_fits = NULL,
    duals = duals
  )
  inference_ms <- (proc.time()[["elapsed"]] - t_inf0) * 1000.0

  # Compute any extra parity-only SE variants outside timed inference_ms (fair 1-to-1 with qreg bench)
  if (include_full_se_variants) {
    xtx_extra <- crossprod(X)
    xtx_inv_extra <- solve(xtx_extra)
    q_list <- unclass(inf_base$quantiles)
    for (k in seq_len(k_len)) {
      t_f <- as.numeric(taus[k])
      resid <- resids[[k]]
      dual_a <- duals[[k]]
      q_list[[k]]$powell_gaussian_hs_se_asymp <- json_array(powell_se(
        X, resid, t_f, kernel = "gaussian", small_sample_dof = FALSE,
        clusters = NULL, xtx = xtx_extra
      )$se)
      q_list[[k]]$powell_epan_hs_se_dof <- json_array(powell_se(
        X, resid, t_f, kernel = "epanechnikov", small_sample_dof = TRUE,
        clusters = NULL, xtx = xtx_extra
      )$se)
      q_list[[k]]$powell_uniform_hs_se_dof <- json_array(powell_se(
        X, resid, t_f, kernel = "uniform", small_sample_dof = TRUE,
        clusters = NULL, xtx = xtx_extra
      )$se)
      q_list[[k]]$iid_se_asymp <- json_array(iid_se(
        X, resid, t_f, small_sample_dof = FALSE, xtx_inv = xtx_inv_extra
      )$se)
      q_list[[k]]$powell_cluster_gaussian_hs_se_asymp <- if (!is.null(clusters)) {
        json_array(powell_se(
          X, resid, t_f, kernel = "gaussian", small_sample_dof = FALSE,
          clusters = clusters, dual_a = dual_a
        )$se)
      } else {
        NULL
      }
    }
    inf_base$quantiles <- json_array(q_list)
  }

  t_cf0 <- proc.time()[["elapsed"]]
  cfm_out <- NULL
  if (run_cfm && !is.null(group)) {
    split <- split_for_cfm(y, X, group, x_names)
    if (!is.null(split)) {
      p_cf <- ncol(split$X0)
      b0 <- matrix(0.0, nrow = k_len, ncol = p_cf)
      b1 <- matrix(0.0, nrow = k_len, ncol = p_cf)
      for (k in seq_len(k_len)) {
        f0 <- fit_frisch_newton(split$y0, split$X0, taus[k], tol = tol, max_iter = max_iter)
        f1 <- fit_frisch_newton(split$y1, split$X1, taus[k], tol = tol, max_iter = max_iter)
        b0[k, ] <- f0$beta
        b1[k, ] <- f1$beta
        if (!f0$converged || !f1$converged) all_conv <- FALSE
      }
      q00 <- counterfactual_quantiles(b0, split$X0, taus)
      q11 <- counterfactual_quantiles(b1, split$X1, taus)
      q01 <- counterfactual_quantiles(b0, split$X1, taus)
      emp0 <- vapply(taus, function(t_f) type1_quantile(split$y0, t_f), numeric(1))
      emp1 <- vapply(taus, function(t_f) type1_quantile(split$y1, t_f), numeric(1))
      total_eff <- q11 - q00
      struct_eff <- q11 - q01
      comp_eff <- q01 - q00
      spec_err <- (emp1 - emp0) - total_eff
      g0_losses <- vapply(seq_len(k_len), function(k) {
        check_loss_sum(split$y0 - as.numeric(split$X0 %*% b0[k, ]), taus[k])
      }, numeric(1))
      g1_losses <- vapply(seq_len(k_len), function(k) {
        check_loss_sum(split$y1 - as.numeric(split$X1 %*% b1[k, ]), taus[k])
      }, numeric(1))
      cfm_out <- list(
        n_group0 = as.integer(length(split$y0)),
        n_group1 = as.integer(length(split$y1)),
        covariates = json_array(split$kept_names),
        eval_taus = json_array(as.numeric(taus)),
        total_effect = json_array(total_eff),
        structure_effect = json_array(struct_eff),
        composition_effect = json_array(comp_eff),
        specification_error = json_array(spec_err),
        group0_check_losses = json_array(g0_losses),
        group1_check_losses = json_array(g1_losses)
      )
    }
  }
  counterfactual_ms <- (proc.time()[["elapsed"]] - t_cf0) * 1000.0
  elapsed_ms <- process_ms + inference_ms + counterfactual_ms
  n_clusters <- if (!is.null(clusters)) as.integer(length(unique(clusters))) else NULL

  list(
    elapsed_ms = as.numeric(elapsed_ms),
    process_ms = as.numeric(process_ms),
    inference_ms = as.numeric(inference_ms),
    counterfactual_ms = as.numeric(counterfactual_ms),
    metrics = list(
      name = dataset_name,
      input = input_path,
      method = "R_Frisch_Newton_Mehrotra_IP",
      n_obs = as.integer(n),
      n_params = as.integer(p),
      n_clusters = n_clusters,
      n_quantiles = as.integer(k_len),
      y_name = y_name,
      x_names = json_array(x_names),
      taus = json_array(as.numeric(taus)),
      p_tol = as.numeric(tol),
      process_ms = as.numeric(process_ms),
      inference_ms = as.numeric(inference_ms),
      counterfactual_ms = as.numeric(counterfactual_ms),
      elapsed_ms = as.numeric(elapsed_ms),
      max_iterations = as.integer(max_iters_used),
      all_converged = all_conv,
      quantiles = inf_base$quantiles,
      interquantile_90_10 = inf_base$interquantile_90_10,
      wald_slope_equality_90_10 = inf_base$wald_slope_equality_90_10,
      counterfactual_cfm2013 = cfm_out
    ),
    betas = betas
  )
}

# ---------------------------------------------------------------------------
# CLI argument parsing (base R only)
# ---------------------------------------------------------------------------

parse_args <- function() {
  raw <- commandArgs(trailingOnly = TRUE)
  if (file.exists("benchmarks/data/parity.csv")) {
    defaults <- list(
      parity_csv = "benchmarks/data/parity.csv",
      scale_csv = "benchmarks/data/scale.csv",
      real_csv = "benchmarks/data/real_cdc_places_acs.csv",
      output = "benchmarks/r_results.json",
      scale_runs = 3L,
      p_tol = 1e-10,
      max_iter = 200L
    )
  } else {
    defaults <- list(
      parity_csv = "data/parity.csv",
      scale_csv = "data/scale.csv",
      real_csv = "data/real_cdc_places_acs.csv",
      output = "r_results.json",
      scale_runs = 3L,
      p_tol = 1e-10,
      max_iter = 200L
    )
  }

  for (arg in raw) {
    if (startsWith(arg, "--parity-csv=")) {
      defaults$parity_csv <- sub("^--parity-csv=", "", arg)
    } else if (startsWith(arg, "--scale-csv=")) {
      defaults$scale_csv <- sub("^--scale-csv=", "", arg)
    } else if (startsWith(arg, "--real-csv=")) {
      defaults$real_csv <- sub("^--real-csv=", "", arg)
    } else if (startsWith(arg, "--output=")) {
      defaults$output <- sub("^--output=", "", arg)
    } else if (startsWith(arg, "--scale-runs=")) {
      defaults$scale_runs <- as.integer(sub("^--scale-runs=", "", arg))
    } else if (startsWith(arg, "--p-tol=")) {
      defaults$p_tol <- as.numeric(sub("^--p-tol=", "", arg))
    } else if (startsWith(arg, "--max-iter=")) {
      defaults$max_iter <- as.integer(sub("^--max-iter=", "", arg))
    }
  }
  defaults
}

# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

main <- function() {
  args <- parse_args()
  t_all0 <- proc.time()[["elapsed"]]

  pkgs_used <- c("base", "stats", "utils")
  if (requireNamespace("data.table", quietly = TRUE)) {
    pkgs_used <- c(pkgs_used, "data.table")
  }

  # 1. Parity dataset (1 full run + stats::lm.wfit IRLS cross-check at tau=0.50)
  t_pl0 <- proc.time()[["elapsed"]]
  parity_data <- load_dataset(args$parity_csv)
  parity_load_ms <- (proc.time()[["elapsed"]] - t_pl0) * 1000.0

  parity_res <- run_fn_once(
    y = parity_data$y,
    X = parity_data$X,
    clusters = parity_data$clusters,
    group = parity_data$group,
    x_names = parity_data$x_names,
    y_name = parity_data$y_name,
    dataset_name = "parity",
    input_path = args$parity_csv,
    taus = TAUS,
    tol = args$p_tol,
    max_iter = args$max_iter,
    include_full_se_variants = TRUE,
    run_cfm = TRUE
  )
  parity_metrics <- parity_res$metrics
  parity_metrics$load_ms <- as.numeric(parity_load_ms)

  i50 <- which.min(abs(TAUS - 0.50))
  irls50 <- fit_irls_qreg(
    parity_data$y, parity_data$X, TAUS[i50],
    tol = args$p_tol, max_iter = 500L, eps = 1e-6
  )
  parity_metrics$irls_tau050_crosscheck <- list(
    tau = as.numeric(TAUS[i50]),
    coefficients = json_array(irls50$beta),
    check_loss = as.numeric(irls50$check_loss),
    max_coef_diff_vs_fn = as.numeric(max(abs(irls50$beta - parity_res$betas[i50, ]))),
    iterations = as.integer(irls50$iterations),
    converged = irls50$converged,
    elapsed_ms = as.numeric(irls50$elapsed_ms)
  )

  # 2. Scale dataset (up to 3 timed runs, capped safely under 60s total)
  t_sl0 <- proc.time()[["elapsed"]]
  scale_data <- load_dataset(args$scale_csv)
  scale_load_ms <- (proc.time()[["elapsed"]] - t_sl0) * 1000.0

  scale_runs_ms <- numeric(0)
  last_scale <- NULL
  n_scale_runs <- max(1L, as.integer(args$scale_runs))
  for (r_idx in seq_len(n_scale_runs)) {
    elapsed_total_s <- proc.time()[["elapsed"]] - t_all0
    if (r_idx > 1L) {
      first_s <- scale_runs_ms[1L] / 1000.0
      if (first_s > 15.0 || (elapsed_total_s + first_s) > 50.0) {
        break
      }
    }
    res <- run_fn_once(
      y = scale_data$y,
      X = scale_data$X,
      clusters = scale_data$clusters,
      group = scale_data$group,
      x_names = scale_data$x_names,
      y_name = scale_data$y_name,
      dataset_name = "scale",
      input_path = args$scale_csv,
      taus = TAUS,
      tol = args$p_tol,
      max_iter = args$max_iter,
      include_full_se_variants = FALSE,
      run_cfm = TRUE
    )
    scale_runs_ms <- c(scale_runs_ms, res$elapsed_ms)
    last_scale <- res
  }
  scale_ms_median <- as.numeric(stats::median(scale_runs_ms))
  scale_metrics <- last_scale$metrics
  scale_metrics$load_ms <- as.numeric(scale_load_ms)

  # 3. Optional real empirical slice if present and within time budget
  real_metrics <- NULL
  if (file.exists(args$real_csv) && (proc.time()[["elapsed"]] - t_all0) < 50.0) {
    t_rl0 <- proc.time()[["elapsed"]]
    real_data <- load_dataset(args$real_csv)
    real_load_ms <- (proc.time()[["elapsed"]] - t_rl0) * 1000.0
    real_res <- run_fn_once(
      y = real_data$y,
      X = real_data$X,
      clusters = real_data$clusters,
      group = real_data$group,
      x_names = real_data$x_names,
      y_name = real_data$y_name,
      dataset_name = "real_cdc_places_acs",
      input_path = args$real_csv,
      taus = TAUS,
      tol = args$p_tol,
      max_iter = args$max_iter,
      include_full_se_variants = TRUE,
      run_cfm = TRUE
    )
    real_metrics <- real_res$metrics
    real_metrics$load_ms <- as.numeric(real_load_ms)
  }

  total_wall_ms <- (proc.time()[["elapsed"]] - t_all0) * 1000.0

  payload <- list(
    engine = "R",
    r_version = R.version.string,
    platform = R.version$platform,
    method = "R_Frisch_Newton_Mehrotra_IP (+ stats_lm_wfit_IRLS_crosscheck)",
    reader = parity_data$reader,
    p_tol = as.numeric(args$p_tol),
    packages_used = json_array(pkgs_used),
    parity_metrics = parity_metrics,
    parity_ms = as.numeric(parity_res$elapsed_ms),
    scale_ms_median = scale_ms_median,
    scale_runs_ms = json_array(as.numeric(scale_runs_ms)),
    scale_n = as.integer(length(scale_data$y)),
    scale_load_ms = as.numeric(scale_load_ms),
    scale_breakdown_ms = list(
      load_ms = as.numeric(scale_load_ms),
      process_ms = as.numeric(last_scale$process_ms),
      inference_ms = as.numeric(last_scale$inference_ms),
      counterfactual_ms = as.numeric(last_scale$counterfactual_ms)
    ),
    scale_metrics = scale_metrics,
    real_metrics = real_metrics,
    total_wall_ms = as.numeric(total_wall_ms)
  )

  out_dir <- dirname(args$output)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }
  json_text <- to_json(payload, indent = 0L)
  writeLines(json_text, con = args$output, useBytes = TRUE)

  cat(sprintf(
    "{\"output\":\"%s\",\"parity_ms\":%.2f,\"scale_ms_median\":%.2f,\"scale_n\":%d,\"scale_runs\":%d,\"total_wall_ms\":%.2f}\n",
    args$output,
    parity_res$elapsed_ms,
    scale_ms_median,
    as.integer(length(scale_data$y)),
    length(scale_runs_ms),
    total_wall_ms
  ))
}

main()
