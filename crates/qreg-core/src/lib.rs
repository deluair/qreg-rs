//! # `qreg-core`
//!
//! Pure base-Rust econometric library for:
//!
//! - **Koenker–Bassett (1978) Quantile Regression** via the **Portnoy–Koenker (1997)**
//!   Frisch–Newton primal-dual interior-point method with Mehrotra predictor-corrector
//!   and optional exact preprocessing (globbing) for large samples ([`solver`]).
//! - **Full Quantile Process** estimation across arbitrary grids $\tau \in \mathcal{T} \subset (0, 1)$
//!   with `std::thread::scope` multi-core execution, crossing diagnostics, monotone
//!   rearrangement, and interquantile range inference ([`process`]).
//! - **Asymptotic and Bootstrap Inference**, including **Powell (1991)** kernel sandwich
//!   covariance (heteroskedastic and cluster-robust with Hall–Sheather, Bofinger, or
//!   Silverman bandwidths), paired (XY) bootstrap, paired cluster bootstrap,
//!   **Feng–He–Hu (2011)** wild bootstrap, and **Hagemann (2017)** wild cluster gradient
//!   bootstrap ([`inference`]).
//! - **Counterfactual Distribution Decomposition** following **Chernozhukov, Fernández-Val &
//!   Melly (2013)** with exact counterfactual quantile inversion, simultaneous uniform
//!   confidence bands, and Kolmogorov–Smirnov / Cramér–von Mises functional hypothesis tests
//!   ([`counterfactual`]).
//!
//! ## Zero External Dependencies
//!
//! `qreg-core` depends exclusively on the Rust standard library (`std`). All linear algebra,
//! special functions, PRNG streams, CSV/JSON serialization, and multi-threaded scheduling are
//! implemented in pure safe Rust with zero `.unwrap()` / `.expect()` calls in library code.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

pub mod counterfactual;
pub mod dgp;
pub mod error;
pub mod inference;
pub mod io;
pub mod linalg;
pub mod process;
pub mod rng;
pub mod solver;

pub use counterfactual::{
    counterfactual_cdf, counterfactual_quantiles, decompose_counterfactual, CounterfactualConfig,
    CounterfactualResult, DecompositionOrder, DistributionEstimate, EffectSeries,
    FunctionalTestResult, QuadratureRule,
};
pub use dgp::{generate_mincer_panel, MincerDgpConfig};
pub use error::{QregError, QregResult};
pub use inference::{
    bootstrap_quantile, bootstrap_quantile_process, iid_covariance, permutation_test_quantile,
    powell_bandwidth, powell_covariance, wald_slope_equality_from_interquantile,
    wald_slope_equality_test, wald_test_linear, BandwidthRule, BootstrapConfig, BootstrapMethod,
    IidConfig, InferenceCache, InferenceResult, KernelType, PermutationConfig, PermutationResult,
    PowellConfig, ProcessInferenceResult, WaldTestResult, WildWeightType,
};
pub use io::{
    load_csv, load_csv_typed, write_csv, CsvCell, CsvTable, Dataset, JsonValue, TypedCsvTable,
};
pub use linalg::{
    CholeskyFactor, CsrMatrix, LdltFactor, LuFactor, Matrix, QrFactor, SymmetricEigen,
};
pub use process::{
    canonical_tau_grid, fit_quantile_process, interquantile_difference,
    rearrange_conditional_quantiles, CrossingDiagnostics, InterquantileResult, ProcessConfig,
    QuantileProcessFit, UniformBand,
};
pub use rng::Rng;
pub use solver::{
    check_loss, check_loss_objective, fit_frisch_newton, fit_frisch_newton_preprocessed,
    fit_quantile, fit_quantile_perturbed, QregFit, SolverConfig,
};
