//! Error types and `Result` alias for `qreg-core`.
//!
//! All fallible operations in `qreg-core` return [`QregResult<T>`] and never panic
//! via `.unwrap()` or `.expect()`.

use std::fmt;

/// Convenience result alias used throughout `qreg-core`.
pub type QregResult<T> = Result<T, QregError>;

/// Structured error type covering input validation, numerical linear algebra,
/// interior-point optimization, inference, and I/O failures.
#[derive(Debug, Clone, PartialEq)]
pub enum QregError {
    /// Quantile level `tau` is non-finite or outside the open interval `(0, 1)`.
    InvalidQuantile {
        /// The invalid quantile value supplied by the caller.
        tau: f64,
    },

    /// A quantile grid was empty or not strictly increasing within `(0, 1)`.
    InvalidQuantileGrid {
        /// Human-readable description of the grid violation.
        reason: String,
    },

    /// Array, vector, or matrix dimensions do not agree.
    DimensionMismatch {
        /// Operation or argument context where the mismatch occurred.
        context: &'static str,
        /// Expected length or dimension.
        expected: usize,
        /// Observed length or dimension.
        got: usize,
    },

    /// Sample size `n` is too small relative to the parameter count `p` (or `p == 0`).
    InsufficientObservations {
        /// Number of observations.
        n: usize,
        /// Number of regressors.
        p: usize,
    },

    /// Fewer clusters than required for cluster-robust inference or resampling.
    InsufficientClusters {
        /// Number of distinct clusters observed.
        clusters: usize,
        /// Minimum number of clusters required.
        min_required: usize,
    },

    /// A `NaN` or infinite (`±Inf`) value was encountered in numeric input.
    NonFiniteInput {
        /// Input field or array name.
        context: &'static str,
        /// Flat index of the offending entry.
        index: usize,
    },

    /// An observation weight was non-finite or not strictly positive.
    InvalidWeight {
        /// Observation index.
        index: usize,
        /// Invalid weight value.
        value: f64,
    },

    /// Design matrix failed numerical full-column-rank check.
    RankDeficient {
        /// Context where rank deficiency was detected.
        context: &'static str,
        /// Estimated numerical rank.
        rank: usize,
        /// Number of columns.
        cols: usize,
    },

    /// Matrix factorization or inversion encountered a singular or non-SPD matrix.
    SingularMatrix {
        /// Context where singularity occurred.
        context: &'static str,
    },

    /// Frisch–Newton interior-point solver did not reach convergence tolerance.
    NonConvergence {
        /// Target quantile level.
        tau: f64,
        /// Number of iterations executed.
        iterations: usize,
        /// Final relative duality gap.
        duality_gap: f64,
    },

    /// Primal LP is unbounded or dual LP is infeasible (e.g., extreme wild cluster perturbation).
    InfeasibleProblem {
        /// Context describing the infeasibility.
        context: &'static str,
    },

    /// A configuration or algorithm hyperparameter failed validation.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Explanation of why the value is invalid.
        reason: String,
    },

    /// Underlying filesystem or stream I/O error.
    IoError {
        /// Error message captured from `std::io::Error`.
        message: String,
    },

    /// Error encountered while parsing a CSV file or table.
    CsvParseError {
        /// 1-indexed line number where parsing failed.
        line: usize,
        /// Description of the parse failure.
        message: String,
    },

    /// Placeholder error returned by scaffolded routines pending Stage 2 implementation.
    NotImplemented {
        /// Name of the unimplemented routine or feature.
        feature: &'static str,
    },
}

impl fmt::Display for QregError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidQuantile { tau } => {
                write!(
                    f,
                    "invalid quantile tau={tau}: must be finite and in (0, 1)"
                )
            }
            Self::InvalidQuantileGrid { reason } => {
                write!(f, "invalid quantile grid: {reason}")
            }
            Self::DimensionMismatch {
                context,
                expected,
                got,
            } => {
                write!(
                    f,
                    "dimension mismatch in {context}: expected {expected}, got {got}"
                )
            }
            Self::InsufficientObservations { n, p } => {
                write!(
                    f,
                    "insufficient observations: n={n}, p={p} (require p >= 1 and n > p)"
                )
            }
            Self::InsufficientClusters {
                clusters,
                min_required,
            } => {
                write!(
                    f,
                    "insufficient clusters: found {clusters}, require at least {min_required}"
                )
            }
            Self::NonFiniteInput { context, index } => {
                write!(f, "non-finite value in {context} at index {index}")
            }
            Self::InvalidWeight { index, value } => {
                write!(
                    f,
                    "invalid observation weight at index {index}: {value} (must be finite and > 0)"
                )
            }
            Self::RankDeficient {
                context,
                rank,
                cols,
            } => {
                write!(
                    f,
                    "rank-deficient matrix in {context}: numerical rank {rank} < {cols} columns"
                )
            }
            Self::SingularMatrix { context } => {
                write!(f, "singular or non-positive-definite matrix in {context}")
            }
            Self::NonConvergence {
                tau,
                iterations,
                duality_gap,
            } => {
                write!(
                    f,
                    "Frisch-Newton solver did not converge at tau={tau} after {iterations} iterations (gap={duality_gap:.3e})"
                )
            }
            Self::InfeasibleProblem { context } => {
                write!(f, "infeasible or unbounded linear program in {context}")
            }
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter '{name}': {reason}")
            }
            Self::IoError { message } => write!(f, "I/O error: {message}"),
            Self::CsvParseError { line, message } => {
                write!(f, "CSV parse error at line {line}: {message}")
            }
            Self::NotImplemented { feature } => {
                write!(f, "feature not yet implemented: {feature}")
            }
        }
    }
}

impl std::error::Error for QregError {}

impl From<std::io::Error> for QregError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError {
            message: err.to_string(),
        }
    }
}
