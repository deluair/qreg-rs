//! Deterministic CPS-style Mincer wage panel data-generating process (DGP) for benchmarking
//! (`N = 50,000, p = 10, 50 clusters`) and cross-package parity verification (`N = 2,000`).

use crate::error::{QregError, QregResult};
use crate::io::Dataset;
use crate::linalg::Matrix;
use crate::rng::Rng;

/// Configuration for generating a synthetic CPS-style Mincer log-wage panel.
#[derive(Debug, Clone, PartialEq)]
pub struct MincerDgpConfig {
    /// Number of worker observations `N` (benchmark default: `50_000`; parity preset: `2_000`).
    pub n_obs: usize,
    /// Number of labor-market / state clusters `G` (default: `50`).
    pub n_clusters: usize,
    /// Deterministic PRNG seed (default: `20_260_501`).
    pub seed: u64,
    /// Cluster random-effect standard deviation `sigma_eta` (default: `0.08`).
    pub cluster_sd: f64,
    /// Base idiosyncratic error scale (default: `0.28`).
    pub noise_sd: f64,
}

impl Default for MincerDgpConfig {
    fn default() -> Self {
        Self {
            n_obs: 50_000,
            n_clusters: 50,
            seed: 20_260_501,
            cluster_sd: 0.08,
            noise_sd: 0.28,
        }
    }
}

impl MincerDgpConfig {
    /// Returns the small `N = 2,000, p = 10, G = 50` parity verification dataset configuration.
    pub fn parity_preset() -> Self {
        Self {
            n_obs: 2_000,
            n_clusters: 50,
            seed: 20_260_501,
            cluster_sd: 0.08,
            noise_sd: 0.28,
        }
    }

    /// Validates DGP configuration parameters.
    pub fn validate(&self) -> QregResult<()> {
        if self.n_obs <= 10 {
            return Err(QregError::InsufficientObservations {
                n: self.n_obs,
                p: 10,
            });
        }
        if self.n_clusters < 2 {
            return Err(QregError::InsufficientClusters {
                clusters: self.n_clusters,
                min_required: 2,
            });
        }
        if !self.cluster_sd.is_finite() || self.cluster_sd < 0.0 {
            return Err(QregError::InvalidParameter {
                name: "cluster_sd",
                reason: format!(
                    "cluster_sd must be finite and >= 0, got {}",
                    self.cluster_sd
                ),
            });
        }
        if !self.noise_sd.is_finite() || self.noise_sd <= 0.0 {
            return Err(QregError::InvalidParameter {
                name: "noise_sd",
                reason: format!("noise_sd must be finite and > 0, got {}", self.noise_sd),
            });
        }
        Ok(())
    }
}

/// Generates a deterministic CPS-style Mincer log-wage panel (`p = 10` regressors including
/// intercept, `G = config.n_clusters` clusters, and `union` as the binary CFM group indicator).
///
/// The location-scale clustered DGP satisfies:
/// `log_wage = x^T beta_loc + sigma(x) * (eta_g + nu_ig)`,
/// where `sigma(x)` increases with `education` (upper-tail inequality widening) and decreases
/// with `union` (union wage compression), and `nu_ig` is a centered skewed heavy-tailed
/// Student-`t(6)` / log-normal mixture.
pub fn generate_mincer_panel(config: &MincerDgpConfig) -> QregResult<Dataset> {
    config.validate()?;
    let n = config.n_obs;
    let g_count = config.n_clusters;
    let p = 10_usize;

    let mut rng = Rng::seed_from_u64(config.seed);

    // Draw cluster-level wage shock eta_g and union propensity shift u_g
    let mut cluster_eta = Vec::with_capacity(g_count);
    let mut cluster_union_shift = Vec::with_capacity(g_count);
    for _ in 0..g_count {
        cluster_eta.push(config.cluster_sd * rng.next_standard_normal());
        cluster_union_shift.push(0.35 * rng.next_standard_normal());
    }

    // Location parameters for the 10 Mincer covariates
    const BETA_LOC: [f64; 10] = [
        1.35,   // intercept
        0.095,  // education
        0.032,  // experience
        -0.055, // experience_sq (experience^2 / 100)
        0.014,  // tenure
        0.14,   // union
        -0.16,  // female
        0.08,   // married
        0.12,   // metro
        0.24,   // fulltime
    ];

    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * p);
    let mut clusters = Vec::with_capacity(n);
    let mut group = Vec::with_capacity(n);

    // Variance normalization constants for the skewed heavy-tailed innovation nu_ig:
    // t(6) has variance 6 / 4 = 1.5; centered exp(0.35*Z) - exp(0.06125) has mean 0
    let inv_sd_t6 = (4.0_f64 / 6.0_f64).sqrt();
    let exp_mean = (0.5_f64 * 0.35 * 0.35).exp();

    for i in 0..n {
        // Balanced cluster assignment across 0..g_count (ensuring every cluster is populated)
        let cl = i % g_count;
        clusters.push(cl);

        // Covariates with realistic CPS marginals and correlations
        let edu_raw = 13.6 + 2.6 * rng.next_standard_normal();
        let education = edu_raw.clamp(8.0, 20.0);

        let exp_raw = 18.0 + 11.0 * rng.next_standard_normal() - 0.35 * (education - 13.6);
        let experience = exp_raw.clamp(0.0, 45.0);
        let experience_sq = (experience * experience) / 100.0;

        let tenure_frac = rng.next_beta(1.8, 3.2)?;
        let tenure = (experience * tenure_frac).clamp(0.0, experience);

        let female = if rng.next_f64() < 0.47 { 1.0 } else { 0.0 };
        let married_logit = -0.3 + 0.045 * experience + 0.05 * (education - 12.0);
        let married = if rng.next_f64() < sigmoid(married_logit) {
            1.0
        } else {
            0.0
        };
        let metro_logit = 0.55 + 0.14 * (education - 12.0);
        let metro = if rng.next_f64() < sigmoid(metro_logit) {
            1.0
        } else {
            0.0
        };
        let fulltime_logit = 1.4 - 0.55 * female + 0.03 * experience + 0.08 * (education - 12.0);
        let fulltime = if rng.next_f64() < sigmoid(fulltime_logit) {
            1.0
        } else {
            0.0
        };

        // Union indicator correlated with tenure, experience, metro, fulltime, and cluster
        let union_logit = -1.65 + 0.055 * tenure + 0.015 * experience - 0.04 * (education - 12.0)
            + 0.25 * metro
            + 0.45 * fulltime
            - 0.20 * female
            + cluster_union_shift[cl];
        let is_union = rng.next_f64() < sigmoid(union_logit);
        let union = if is_union { 1.0 } else { 0.0 };
        group.push(if is_union { 1 } else { 0 });

        let row = [
            1.0,
            education,
            experience,
            experience_sq,
            tenure,
            union,
            female,
            married,
            metro,
            fulltime,
        ];
        x_data.extend_from_slice(&row);

        let mut loc = 0.0_f64;
        for j in 0..p {
            loc += row[j] * BETA_LOC[j];
        }

        // Heteroskedastic scale: education widens dispersion, union compresses dispersion
        let scale_mult =
            (1.0 + 0.045 * (education - 12.0) - 0.24 * union + 0.004 * experience).max(0.20);
        let sigma = config.noise_sd * scale_mult;

        // Skewed heavy-tailed idiosyncratic innovation
        let t6 = rng.next_student_t(6.0)? * inv_sd_t6;
        let logn_skew = (0.35 * rng.next_standard_normal()).exp() - exp_mean;
        let nu = 0.80 * t6 + 0.45 * logn_skew;

        let y_val = loc + scale_mult * cluster_eta[cl] + sigma * nu;
        y.push(y_val);
    }

    let x_names = vec![
        "intercept".to_string(),
        "education".to_string(),
        "experience".to_string(),
        "experience_sq".to_string(),
        "tenure".to_string(),
        "union".to_string(),
        "female".to_string(),
        "married".to_string(),
        "metro".to_string(),
        "fulltime".to_string(),
    ];

    let ds = Dataset {
        y_name: "log_wage".to_string(),
        y,
        x_names,
        x: Matrix::new(n, p, x_data)?,
        weights: None,
        clusters: Some(clusters),
        group: Some(group),
    };
    ds.validate()?;
    Ok(ds)
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
