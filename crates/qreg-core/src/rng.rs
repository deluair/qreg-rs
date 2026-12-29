//! Zero-dependency deterministic pseudo-random number generator (`Xoshiro256**`).
//!
//! Designed for reproducible econometric simulations, Portnoy–Koenker subsampling,
//! permutation tests, and lock-free multi-threaded bootstrap replications via deterministic
//! substream derivation (`SplitMix64` seeding), along with Box–Muller Normal and
//! Marsaglia–Tsang Gamma, Beta, Dirichlet, and Student-`t` samplers.

use crate::error::{QregError, QregResult};

/// Deterministic 256-bit PRNG implementing Blackman & Vigna's (2018) `Xoshiro256**`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: [u64; 4],
}

impl Rng {
    /// Creates a new generator seeded from a 64-bit integer using `SplitMix64`.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut s = seed;
        let mut state = [0_u64; 4];
        for slot in &mut state {
            *slot = splitmix64_next(&mut s);
        }
        Self { state }
    }

    /// Derives an independent deterministic substream for parallel worker `stream_id`.
    pub fn split_stream(&self, stream_id: u64) -> Self {
        let mixed = self.state[0]
            ^ self.state[1].rotate_left(17)
            ^ self.state[2].rotate_left(31)
            ^ self.state[3].rotate_left(47)
            ^ stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::seed_from_u64(mixed)
    }

    /// Generates the next uniform `u64` via the `Xoshiro256**` scrambler.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Generates a uniform IEEE-754 `f64` in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates a uniform integer in `0..bound` without modulo bias.
    pub fn next_usize(&mut self, bound: usize) -> QregResult<usize> {
        if bound == 0 {
            return Err(QregError::InvalidParameter {
                name: "bound",
                reason: "upper bound must be >= 1".to_string(),
            });
        }
        let bound_u64 = bound as u64;
        let threshold = bound_u64.wrapping_neg() % bound_u64;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % bound_u64) as usize);
            }
        }
    }

    /// Generates a Rademacher multiplier `{-1.0, +1.0}` with equal probability `0.5`.
    #[inline]
    pub fn next_rademacher(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Generates a Mammen (1993) two-point wild bootstrap multiplier with mean 0, variance 1,
    /// and third moment 1.
    #[inline]
    pub fn next_mammen(&mut self) -> f64 {
        const SQRT5: f64 = 2.236_067_977_499_79;
        const P_NEG: f64 = (SQRT5 + 1.0) / (2.0 * SQRT5);
        const V_NEG: f64 = (1.0 - SQRT5) * 0.5;
        const V_POS: f64 = (1.0 + SQRT5) * 0.5;
        if self.next_f64() < P_NEG {
            V_NEG
        } else {
            V_POS
        }
    }

    /// Generates a Feng, He & Hu (2011) asymmetric two-point wild quantile bootstrap multiplier:
    /// `-2*tau` with probability `tau` and `2*(1 - tau)` with probability `1 - tau`.
    pub fn next_feng_he_hu(&mut self, tau: f64) -> QregResult<f64> {
        if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
            return Err(QregError::InvalidQuantile { tau });
        }
        if self.next_f64() < tau {
            Ok(-2.0 * tau)
        } else {
            Ok(2.0 * (1.0 - tau))
        }
    }

    /// Generates a standard normal `N(0, 1)` variate via the Box–Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        let u1 = (self.next_f64()).max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Generates a `Gamma(shape, scale)` variate via the Marsaglia–Tsang (2000) rejection method.
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> QregResult<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(QregError::InvalidParameter {
                name: "shape",
                reason: format!("gamma shape must be finite and > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(QregError::InvalidParameter {
                name: "scale",
                reason: format!("gamma scale must be finite and > 0, got {scale}"),
            });
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            return Ok(scale * g * u.powf(1.0 / shape));
        }

        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_base = 1.0 + c * x;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Generates a `Beta(alpha, beta)` variate via two independent Gamma draws.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> QregResult<f64> {
        let g1 = self.next_gamma(alpha, 1.0)?;
        let g2 = self.next_gamma(beta, 1.0)?;
        let total = g1 + g2;
        if total <= 0.0 || !total.is_finite() {
            return Ok(0.5);
        }
        Ok(g1 / total)
    }

    /// Generates a `Dirichlet(alphas)` probability simplex vector.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> QregResult<Vec<f64>> {
        if alphas.is_empty() {
            return Err(QregError::InvalidParameter {
                name: "alphas",
                reason: "Dirichlet parameter vector cannot be empty".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            sum += g;
            draws.push(g);
        }
        if sum <= 0.0 || !sum.is_finite() {
            let inv = 1.0 / (alphas.len() as f64);
            return Ok(vec![inv; alphas.len()]);
        }
        for v in &mut draws {
            *v /= sum;
        }
        Ok(draws)
    }

    /// Generates a Student's `t(df)` variate via `N(0, 1) / sqrt(Chi2(df) / df)`.
    pub fn next_student_t(&mut self, df: f64) -> QregResult<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(QregError::InvalidParameter {
                name: "df",
                reason: format!("Student-t df must be finite and > 0, got {df}"),
            });
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?.max(f64::MIN_POSITIVE);
        Ok(z / (chi2 / df).sqrt())
    }

    /// Shuffles `slice` uniformly in place using the Fisher–Yates algorithm.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) -> QregResult<()> {
        let n = slice.len();
        for i in 0..n.saturating_sub(1) {
            let j = i + self.next_usize(n - i)?;
            slice.swap(i, j);
        }
        Ok(())
    }

    /// Samples `k` indices uniformly without replacement from `0..n` (Fisher–Yates partial shuffle).
    pub fn sample_without_replacement(&mut self, n: usize, k: usize) -> QregResult<Vec<usize>> {
        if k > n {
            return Err(QregError::InvalidParameter {
                name: "k",
                reason: format!("cannot sample k={k} items without replacement from n={n}"),
            });
        }
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.next_usize(n - i)?;
            pool.swap(i, j);
        }
        pool.truncate(k);
        Ok(pool)
    }

    /// Draws `n` indices uniformly with replacement from `0..n` and returns observation
    /// multiplicities `m_i` summing to `n`.
    pub fn sample_multinomial_counts(&mut self, n: usize) -> QregResult<Vec<usize>> {
        if n == 0 {
            return Err(QregError::InsufficientObservations { n: 0, p: 1 });
        }
        let mut counts = vec![0_usize; n];
        self.sample_multinomial_counts_into(n, &mut counts)?;
        Ok(counts)
    }

    /// Fills `counts[..n]` in place with `Multinomial(n; 1/n, ..., 1/n)` draw multiplicities
    /// without heap allocation.
    pub fn sample_multinomial_counts_into(
        &mut self,
        n: usize,
        counts: &mut [usize],
    ) -> QregResult<()> {
        if n == 0 {
            return Err(QregError::InsufficientObservations { n: 0, p: 1 });
        }
        if counts.len() < n {
            return Err(QregError::DimensionMismatch {
                context: "Rng::sample_multinomial_counts_into",
                expected: n,
                got: counts.len(),
            });
        }
        let active = &mut counts[..n];
        active.fill(0);
        for _ in 0..n {
            let idx = self.next_usize(n)?;
            active[idx] += 1;
        }
        Ok(())
    }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
